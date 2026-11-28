"""SQLite data layer. Swap the connection for Postgres in production; the schema is portable."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id   TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL,
    phone         TEXT,
    tier          TEXT DEFAULT 'regular',          -- regular | plus
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id         TEXT PRIMARY KEY,
    customer_id      TEXT NOT NULL REFERENCES customers(customer_id),
    items            TEXT NOT NULL,                 -- JSON list of {name, qty, price}
    total_amount     REAL NOT NULL,
    status           TEXT NOT NULL,                 -- placed | processing | shipped | out_for_delivery | delivered | cancelled | returned
    payment_method   TEXT NOT NULL,
    order_date       TEXT NOT NULL,
    delivered_date   TEXT,
    courier          TEXT,
    tracking_number  TEXT,
    expected_delivery TEXT
);

CREATE TABLE IF NOT EXISTS refunds (
    refund_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id      TEXT NOT NULL REFERENCES orders(order_id),
    customer_id   TEXT NOT NULL,
    amount        REAL NOT NULL,
    reason        TEXT NOT NULL,
    status        TEXT NOT NULL,                    -- pending_approval | approved | rejected
    decided_by    TEXT,                             -- 'auto' or reviewer name
    review_note   TEXT,
    created_at    TEXT NOT NULL,
    decided_at    TEXT
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id   TEXT NOT NULL,
    order_id      TEXT,
    subject       TEXT NOT NULL,
    description   TEXT NOT NULL,
    priority      TEXT NOT NULL DEFAULT 'medium',   -- low | medium | high | urgent
    status        TEXT NOT NULL DEFAULT 'open',     -- open | in_progress | resolved
    source        TEXT NOT NULL DEFAULT 'agent',    -- agent | escalation | refund_review
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL,
    customer_id   TEXT NOT NULL,
    user_message  TEXT NOT NULL,                    -- stored PII-masked
    agent_reply   TEXT NOT NULL,
    intent        TEXT,
    sentiment     TEXT,
    escalated     INTEGER DEFAULT 0,
    blocked       INTEGER DEFAULT 0,
    degraded      INTEGER DEFAULT 0,               -- answered without the LLM (fallback mode)
    error         TEXT,                            -- LLM error, if any (for debugging)
    latency_ms    INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL UNIQUE REFERENCES conversations(id),
    customer_id      TEXT NOT NULL,
    rating           INTEGER NOT NULL,             -- 1 = thumbs up, -1 = thumbs down
    comment          TEXT,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT,
    customer_id   TEXT,
    tool_name     TEXT NOT NULL,
    arguments     TEXT NOT NULL,
    result        TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id   TEXT NOT NULL,
    message       TEXT NOT NULL,
    is_read       INTEGER DEFAULT 0,
    created_at    TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def get_conn():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Columns added after v1: (table, column, definition). Lets an existing database upgrade in place.
MIGRATIONS = [
    ("conversations", "degraded", "INTEGER DEFAULT 0"),
    ("conversations", "error", "TEXT"),
]


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        for table, column, definition in MIGRATIONS:
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    if "items" in d and isinstance(d["items"], str):
        d["items"] = json.loads(d["items"])
    return d


def log_tool_call(session_id: str | None, customer_id: str, tool_name: str, arguments: dict, result: dict) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_log (session_id, customer_id, tool_name, arguments, result, created_at) VALUES (?,?,?,?,?,?)",
            (session_id, customer_id, tool_name, json.dumps(arguments), json.dumps(result, default=str), now_iso()),
        )


def log_conversation(**kw) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO conversations (session_id, customer_id, user_message, agent_reply, intent, sentiment,
               escalated, blocked, degraded, error, latency_ms, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (kw["session_id"], kw["customer_id"], kw["user_message"], kw["agent_reply"], kw.get("intent"),
             kw.get("sentiment"), int(kw.get("escalated", False)), int(kw.get("blocked", False)),
             int(kw.get("degraded", False)), kw.get("error") or None, kw.get("latency_ms"), now_iso()),
        )
        return cur.lastrowid
