"""Demo data. Dates are relative to 'today' so refund-window rules always behave the same."""
import json
from datetime import datetime, timedelta, timezone

from app import config
from app.database import get_conn, init_db, now_iso


def _d(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).date().isoformat()


def _f(days_ahead: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days_ahead)).date().isoformat()


CUSTOMERS = [
    ("C001", "Priya Sharma", "priya.sharma@example.com", "+91-90000-00001", "plus"),
    ("C002", "Rahul Verma", "rahul.verma@example.com", "+91-90000-00002", "regular"),
    ("C003", "Ananya Iyer", "ananya.iyer@example.com", "+91-90000-00003", "regular"),
]


def _orders():
    return [
        # order_id, customer, items, total, status, payment, order_date, delivered, courier, tracking, expected
        ("NM1001", "C001", [{"name": "Wireless Earbuds Pro", "qty": 1, "price": 1499}], 1499, "delivered", "UPI",
         _d(6), _d(3), "BlueDart", "BD789456123", None),
        ("NM1002", "C001", [{"name": "FitPulse Smartwatch", "qty": 1, "price": 5999}], 5999, "delivered", "Credit Card",
         _d(5), _d(2), "Delhivery", "DL456123789", None),
        ("NM1003", "C001", [{"name": "Urban Laptop Backpack", "qty": 1, "price": 1299}], 1299, "shipped", "UPI",
         _d(2), None, "Ekart", "EK112233445", _f(2)),
        ("NM1004", "C001", [{"name": "Cotton Kurta Set", "qty": 1, "price": 899}], 899, "delivered", "Cash on Delivery",
         _d(25), _d(20), "Delhivery", "DL998877665", None),
        ("NM2001", "C002", [{"name": "BassBoom Bluetooth Speaker", "qty": 1, "price": 2499}], 2499, "processing", "Debit Card",
         _d(1), None, None, None, _f(4)),
        ("NM2002", "C002", [{"name": "Shockproof Phone Case", "qty": 2, "price": 199.5}], 399, "delivered", "UPI",
         _d(4), _d(1), "Ekart", "EK556677889", None),
        ("NM2003", "C002", [{"name": "NovaBook 14 Laptop", "qty": 1, "price": 54999}], 54999, "out_for_delivery", "EMI",
         _d(3), None, "BlueDart", "BD321654987", _f(0)),
        ("NM3001", "C003", [{"name": "CrispAir Air Fryer 4L", "qty": 1, "price": 4299}], 4299, "placed", "Net Banking",
         _d(0), None, None, None, _f(5)),
        ("NM3002", "C003", [{"name": "StrideMax Running Shoes", "qty": 1, "price": 3199}], 3199, "delivered", "UPI",
         _d(8), _d(5), "Delhivery", "DL135792468", None),
        ("NM3003", "C003", [{"name": "Ceramic Dinner Set", "qty": 1, "price": 1799}], 1799, "cancelled", "UPI",
         _d(10), None, None, None, None),
    ]


def seed(reset: bool = True) -> None:
    if reset and config.DB_PATH.exists():
        config.DB_PATH.unlink()
    init_db()
    with get_conn() as conn:
        for c in CUSTOMERS:
            conn.execute(
                "INSERT OR IGNORE INTO customers (customer_id, name, email, phone, tier, created_at) VALUES (?,?,?,?,?,?)",
                (*c, now_iso()),
            )
        for o in _orders():
            conn.execute(
                """INSERT OR IGNORE INTO orders (order_id, customer_id, items, total_amount, status, payment_method,
                   order_date, delivered_date, courier, tracking_number, expected_delivery)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (o[0], o[1], json.dumps(o[2]), *o[3:]),
            )
        # A refund that already exists (for the cancelled order) so 'duplicate refund' logic can be demoed
        conn.execute(
            """INSERT INTO refunds (order_id, customer_id, amount, reason, status, decided_by, created_at, decided_at)
               VALUES ('NM3003','C003',1799,'Order cancelled by customer','approved','auto',?,?)""",
            (now_iso(), now_iso()),
        )


if __name__ == "__main__":
    seed()
    print(f"Seeded demo database at {config.DB_PATH}")
