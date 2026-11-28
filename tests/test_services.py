"""Business-rule tests. These run without any LLM or API key."""
from app import services


def test_customer_cannot_see_other_customers_order():
    # NM2001 belongs to C002; C001 must not see it.
    assert services.get_order("C001", "NM2001")["found"] is False
    assert services.get_order("C002", "NM2001")["found"] is True


def test_order_id_is_normalised():
    assert services.get_order("C001", " #nm1001 ")["found"] is True


def test_small_refund_is_auto_approved():
    r = services.request_refund("C001", "NM1001", "Earbuds not charging")
    assert r["success"] and r["status"] == "approved"
    assert services.get_order("C001", "NM1001")["status"] == "return_initiated"


def test_large_refund_needs_human_approval():
    r = services.request_refund("C001", "NM1002", "Strap broke")
    assert r["success"] and r["status"] == "pending_approval"
    pending = services.list_refunds("pending_approval")
    assert any(p["refund_id"] == r["refund_id"] for p in pending)
    assert any(t["source"] == "refund_review" for t in services.list_tickets("open"))


def test_refund_outside_window_is_rejected():
    r = services.request_refund("C001", "NM1004", "Did not like it")
    assert not r["success"] and "window" in r["message"]


def test_refund_not_allowed_before_delivery():
    r = services.request_refund("C001", "NM1003", "Changed my mind")
    assert not r["success"] and "not delivered" in r["message"]


def test_duplicate_refund_blocked():
    services.request_refund("C001", "NM1001", "Defective")
    r = services.request_refund("C001", "NM1001", "Defective again")
    assert not r["success"] and "already exists" in r["message"]


def test_refund_amount_cannot_exceed_order_total():
    r = services.request_refund("C002", "NM2002", "Damaged", amount=5000)
    assert not r["success"] and "Invalid refund amount" in r["message"]


def test_partial_refund_allowed():
    r = services.request_refund("C002", "NM2002", "One case damaged", amount=199.5)
    assert r["success"] and r["amount"] == 199.5


def test_cancel_processing_order():
    r = services.cancel_order("C002", "NM2001", "Ordered by mistake")
    assert r["success"] and "refund" in r["message"].lower()
    assert services.get_order("C002", "NM2001")["status"] == "cancelled"


def test_cannot_cancel_shipped_order():
    r = services.cancel_order("C002", "NM2003", "Found cheaper")
    assert not r["success"] and "can no longer be cancelled" in r["message"]


def test_human_approval_flow_notifies_customer():
    r = services.request_refund("C003", "NM3002", "Wrong size")
    d = services.decide_refund(r["refund_id"], "approve", reviewer="Asha (L2 support)")
    assert d["success"] and d["status"] == "approved"
    notes = services.get_notifications("C003")
    assert notes and "approved" in notes[0]["message"]
    assert services.get_notifications("C003") == []  # marked as read
    assert services.decide_refund(r["refund_id"], "reject", "x")["success"] is False  # cannot decide twice


def test_escalation_creates_high_priority_ticket():
    r = services.escalate_to_human("C001", "Customer wants a human")
    tickets = services.list_tickets()
    assert any(t["ticket_id"] == r["ticket_id"] and t["priority"] == "high" for t in tickets)


def test_metrics_shape():
    m = services.metrics()
    for key in ("total_messages", "escalation_rate", "auto_refunds", "pending_approvals", "intents"):
        assert key in m
