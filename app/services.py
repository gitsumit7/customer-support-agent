"""Business logic. The LLM never touches the database directly: it can only call these functions,
and every function enforces the company's rules itself (authorization, refund window, limits).
This is the key safety design: the model can *ask* for an action, the code decides if it's allowed.
"""
from datetime import date, datetime, timedelta, timezone

from app import config
from app.database import get_conn, now_iso, row_to_dict


def _today() -> date:
    return datetime.now(timezone.utc).date()


def normalize_order_id(order_id: str) -> str:
    return (order_id or "").strip().lstrip("#").upper().replace(" ", "")


# --------------------------------------------------------------------------- customers & orders

def get_customer(customer_id: str) -> dict | None:
    with get_conn() as conn:
        return row_to_dict(conn.execute("SELECT * FROM customers WHERE customer_id=?", (customer_id,)).fetchone())


def list_customers() -> list[dict]:
    with get_conn() as conn:
        return [dict(r) for r in conn.execute("SELECT customer_id, name, email, tier FROM customers ORDER BY customer_id")]


def _fetch_order(conn, customer_id: str, order_id: str) -> dict | None:
    # Authorization: an order is only visible to the customer who placed it.
    row = conn.execute(
        "SELECT * FROM orders WHERE order_id=? AND customer_id=?", (normalize_order_id(order_id), customer_id)
    ).fetchone()
    return row_to_dict(row)


def list_orders(customer_id: str, limit: int = 10) -> dict:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT order_id, items, total_amount, status, order_date, delivered_date, expected_delivery
               FROM orders WHERE customer_id=? ORDER BY order_date DESC LIMIT ?""",
            (customer_id, limit),
        ).fetchall()
    orders = [row_to_dict(r) for r in rows]
    for o in orders:
        o["items"] = ", ".join(f'{i["name"]} x{i["qty"]}' for i in o["items"])
    return {"count": len(orders), "orders": orders}


def get_order(customer_id: str, order_id: str) -> dict:
    with get_conn() as conn:
        order = _fetch_order(conn, customer_id, order_id)
        if not order:
            return {"found": False, "message": f"No order {normalize_order_id(order_id)} found on this customer's account."}
        refund = conn.execute(
            "SELECT refund_id, amount, status, created_at FROM refunds WHERE order_id=? ORDER BY refund_id DESC LIMIT 1",
            (order["order_id"],),
        ).fetchone()
    order.pop("customer_id", None)
    order["found"] = True
    order["latest_refund"] = dict(refund) if refund else None
    if order["status"] == "delivered" and order["delivered_date"]:
        last_day = date.fromisoformat(order["delivered_date"]) + timedelta(days=config.REFUND_WINDOW_DAYS)
        order["return_window_open"] = _today() <= last_day
        order["return_window_last_day"] = last_day.isoformat()
    if order["expected_delivery"] and order["status"] not in ("delivered", "cancelled"):
        order["is_delayed"] = date.fromisoformat(order["expected_delivery"]) < _today()
    return order


def cancel_order(customer_id: str, order_id: str, reason: str) -> dict:
    with get_conn() as conn:
        order = _fetch_order(conn, customer_id, order_id)
        if not order:
            return {"success": False, "message": f"No order {normalize_order_id(order_id)} found on this account."}
        if order["status"] == "cancelled":
            return {"success": False, "message": "This order is already cancelled."}
        if order["status"] not in config.CANCELLABLE_STATUSES:
            return {"success": False,
                    "message": f"Order is '{order['status']}', so it can no longer be cancelled. "
                               "The customer can refuse delivery or request a return after delivery."}
        conn.execute("UPDATE orders SET status='cancelled' WHERE order_id=?", (order["order_id"],))
        refund_note = "No refund needed for Cash on Delivery."
        if order["payment_method"] != "Cash on Delivery":
            conn.execute(
                """INSERT INTO refunds (order_id, customer_id, amount, reason, status, decided_by, created_at, decided_at)
                   VALUES (?,?,?,?, 'approved', 'auto', ?, ?)""",
                (order["order_id"], customer_id, order["total_amount"], f"Cancellation: {reason}", now_iso(), now_iso()),
            )
            refund_note = f"Full refund of ₹{order['total_amount']:,.0f} initiated to {order['payment_method']}."
    return {"success": True, "order_id": order["order_id"], "message": f"Order cancelled. {refund_note}"}


# --------------------------------------------------------------------------- refunds

def request_refund(customer_id: str, order_id: str, reason: str, amount: float | None = None) -> dict:
    with get_conn() as conn:
        order = _fetch_order(conn, customer_id, order_id)
        if not order:
            return {"success": False, "message": f"No order {normalize_order_id(order_id)} found on this account."}
        oid = order["order_id"]

        existing = conn.execute(
            "SELECT refund_id, status FROM refunds WHERE order_id=? AND status IN ('pending_approval','approved')", (oid,)
        ).fetchone()
        if existing:
            return {"success": False, "refund_id": existing["refund_id"],
                    "message": f"A refund for this order already exists (status: {existing['status']})."}
        if order["status"] == "cancelled":
            return {"success": False, "message": "This order was cancelled; its refund is handled automatically."}
        if order["status"] != "delivered":
            return {"success": False,
                    "message": f"Order is '{order['status']}', not delivered yet. Refunds apply after delivery; "
                               "if it is still Placed/Processing it can be cancelled instead."}

        last_day = date.fromisoformat(order["delivered_date"]) + timedelta(days=config.REFUND_WINDOW_DAYS)
        if _today() > last_day:
            return {"success": False,
                    "message": f"The {config.REFUND_WINDOW_DAYS}-day return window closed on {last_day.isoformat()}. "
                               "Manufacturing defects can still be claimed under brand warranty."}

        amount = float(amount) if amount else float(order["total_amount"])
        if amount <= 0 or amount > order["total_amount"]:
            return {"success": False,
                    "message": f"Invalid refund amount. It must be between ₹1 and the order total ₹{order['total_amount']:,.0f}."}

        if amount <= config.AUTO_REFUND_LIMIT:
            cur = conn.execute(
                """INSERT INTO refunds (order_id, customer_id, amount, reason, status, decided_by, created_at, decided_at)
                   VALUES (?,?,?,?, 'approved', 'auto', ?, ?)""",
                (oid, customer_id, amount, reason, now_iso(), now_iso()),
            )
            conn.execute("UPDATE orders SET status='return_initiated' WHERE order_id=?", (oid,))
            return {"success": True, "status": "approved", "refund_id": cur.lastrowid, "amount": amount,
                    "message": f"Refund of ₹{amount:,.0f} approved. Return pickup will be scheduled within 48 hours; "
                               f"money goes back to {order['payment_method']} after pickup."}

        # Above the limit: human-in-the-loop. Create a pending approval for the support team.
        cur = conn.execute(
            """INSERT INTO refunds (order_id, customer_id, amount, reason, status, created_at)
               VALUES (?,?,?,?, 'pending_approval', ?)""",
            (oid, customer_id, amount, reason, now_iso()),
        )
        refund_id = cur.lastrowid
        conn.execute(
            """INSERT INTO tickets (customer_id, order_id, subject, description, priority, source, created_at)
               VALUES (?,?,?,?, 'medium', 'refund_review', ?)""",
            (customer_id, oid, f"Refund review #{refund_id} for {oid}",
             f"Refund of ₹{amount:,.0f} requested. Reason: {reason}", now_iso()),
        )
    return {"success": True, "status": "pending_approval", "refund_id": refund_id, "amount": amount,
            "message": f"Refund of ₹{amount:,.0f} is above the instant-approval limit, so it has been sent to a "
                       "support specialist for review (usually within 24 hours). The customer will be notified."}


def decide_refund(refund_id: int, decision: str, reviewer: str, note: str = "") -> dict:
    """Called by a human reviewer from the admin console."""
    decision = decision.lower()
    if decision not in ("approve", "reject"):
        return {"success": False, "message": "decision must be 'approve' or 'reject'"}
    with get_conn() as conn:
        refund = row_to_dict(conn.execute("SELECT * FROM refunds WHERE refund_id=?", (refund_id,)).fetchone())
        if not refund:
            return {"success": False, "message": "Refund not found"}
        if refund["status"] != "pending_approval":
            return {"success": False, "message": f"Refund already {refund['status']}"}
        status = "approved" if decision == "approve" else "rejected"
        conn.execute(
            "UPDATE refunds SET status=?, decided_by=?, review_note=?, decided_at=? WHERE refund_id=?",
            (status, reviewer, note, now_iso(), refund_id),
        )
        if status == "approved":
            conn.execute("UPDATE orders SET status='return_initiated' WHERE order_id=?", (refund["order_id"],))
            msg = f"Good news! Your refund of ₹{refund['amount']:,.0f} for order {refund['order_id']} is approved. Return pickup will be scheduled within 48 hours."
        else:
            msg = f"Your refund request for order {refund['order_id']} could not be approved. Reason: {note or 'policy check failed'}."
        conn.execute(
            "UPDATE tickets SET status='resolved' WHERE source='refund_review' AND subject LIKE ?", (f"Refund review #{refund_id} %",)
        )
        conn.execute(
            "INSERT INTO notifications (customer_id, message, created_at) VALUES (?,?,?)",
            (refund["customer_id"], msg, now_iso()),
        )
    return {"success": True, "refund_id": refund_id, "status": status}


def list_refunds(status: str | None = None) -> list[dict]:
    q = """SELECT r.*, c.name AS customer_name FROM refunds r JOIN customers c ON c.customer_id=r.customer_id"""
    args: tuple = ()
    if status:
        q += " WHERE r.status=?"
        args = (status,)
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY r.refund_id DESC", args)]


# --------------------------------------------------------------------------- tickets & escalation

def create_ticket(customer_id: str, subject: str, description: str, priority: str = "medium",
                  order_id: str | None = None, source: str = "agent") -> dict:
    priority = priority if priority in ("low", "medium", "high", "urgent") else "medium"
    oid = normalize_order_id(order_id) if order_id else None
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO tickets (customer_id, order_id, subject, description, priority, source, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (customer_id, oid, subject[:200], description[:2000], priority, source, now_iso()),
        )
    return {"success": True, "ticket_id": cur.lastrowid, "priority": priority,
            "message": f"Ticket #{cur.lastrowid} created with {priority} priority."}


def escalate_to_human(customer_id: str, reason: str, order_id: str | None = None) -> dict:
    hour_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).hour
    online = 8 <= hour_ist < 22
    t = create_ticket(customer_id, "Escalation: customer needs a human agent", reason, "high", order_id, "escalation")
    eta = "A human agent will join this chat in a few minutes." if online else \
        "Human support is available 8 AM–10 PM IST; the team will reply by the next morning."
    return {"success": True, "ticket_id": t["ticket_id"], "agents_online": online,
            "message": f"Escalated to the human support team (ticket #{t['ticket_id']}). {eta}"}


def list_tickets(status: str | None = None) -> list[dict]:
    q = "SELECT t.*, c.name AS customer_name FROM tickets t JOIN customers c ON c.customer_id=t.customer_id"
    args: tuple = ()
    if status:
        q += " WHERE t.status=?"
        args = (status,)
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY t.ticket_id DESC", args)]


def get_notifications(customer_id: str, mark_read: bool = True) -> list[dict]:
    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT id, message, created_at FROM notifications WHERE customer_id=? AND is_read=0 ORDER BY id", (customer_id,))]
        if mark_read and rows:
            conn.execute("UPDATE notifications SET is_read=1 WHERE customer_id=?", (customer_id,))
    return rows


# --------------------------------------------------------------------------- feedback & conversations

def save_feedback(conversation_id: int, customer_id: str, rating: int, comment: str = "") -> dict:
    if rating not in (1, -1):
        return {"success": False, "message": "rating must be 1 or -1"}
    with get_conn() as conn:
        conv = conn.execute("SELECT customer_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not conv or conv["customer_id"] != customer_id:
            return {"success": False, "message": "Conversation not found"}
        conn.execute(
            """INSERT INTO feedback (conversation_id, customer_id, rating, comment, created_at) VALUES (?,?,?,?,?)
               ON CONFLICT(conversation_id) DO UPDATE SET rating=excluded.rating, comment=excluded.comment""",
            (conversation_id, customer_id, rating, comment[:1000], now_iso()),
        )
    return {"success": True}


def list_conversations(limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(
            """SELECT c.id, c.created_at, cu.name AS customer_name, c.intent, c.sentiment, c.user_message,
                      c.agent_reply, c.escalated, c.blocked, c.degraded, c.error, c.latency_ms, f.rating
               FROM conversations c JOIN customers cu ON cu.customer_id=c.customer_id
               LEFT JOIN feedback f ON f.conversation_id=c.id
               ORDER BY c.id DESC LIMIT ?""", (limit,))]


# --------------------------------------------------------------------------- analytics

def metrics() -> dict:
    with get_conn() as conn:
        one = lambda q: conn.execute(q).fetchone()[0]  # noqa: E731
        total = one("SELECT COUNT(*) FROM conversations")
        escalated = one("SELECT COUNT(*) FROM conversations WHERE escalated=1")
        intents = {r[0] or "unknown": r[1] for r in conn.execute(
            "SELECT intent, COUNT(*) FROM conversations GROUP BY intent ORDER BY 2 DESC")}
        tools = {r[0]: r[1] for r in conn.execute(
            "SELECT tool_name, COUNT(*) FROM audit_log GROUP BY tool_name ORDER BY 2 DESC")}
        return {
            "total_messages": total,
            "escalation_rate": round(escalated / total, 3) if total else 0.0,
            "automation_rate": round(1 - escalated / total, 3) if total else 0.0,
            "blocked_messages": one("SELECT COUNT(*) FROM conversations WHERE blocked=1"),
            "degraded_replies": one("SELECT COUNT(*) FROM conversations WHERE degraded=1"),
            "feedback_count": one("SELECT COUNT(*) FROM feedback"),
            "satisfaction_rate": (lambda up, n: round(up / n, 3) if n else None)(
                one("SELECT COUNT(*) FROM feedback WHERE rating=1"), one("SELECT COUNT(*) FROM feedback")),
            "avg_latency_ms": round(one("SELECT COALESCE(AVG(latency_ms),0) FROM conversations")),
            "auto_refunds": one("SELECT COUNT(*) FROM refunds WHERE decided_by='auto'"),
            "pending_approvals": one("SELECT COUNT(*) FROM refunds WHERE status='pending_approval'"),
            "open_tickets": one("SELECT COUNT(*) FROM tickets WHERE status='open'"),
            "intents": intents,
            "tool_usage": tools,
        }
