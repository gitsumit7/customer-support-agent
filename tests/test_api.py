"""API tests with FastAPI's TestClient and a fake LLM (run in CI; skipped if fastapi/httpx are missing)."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("langgraph")
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from app.agent import nodes  # noqa: E402


class Fake:
    def __init__(self, reply):
        self.reply = reply

    def bind_tools(self, _):
        return self

    def invoke(self, _):
        return AIMessage(content=self.reply)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(nodes, "get_chat_model", lambda role="main": Fake(
        '{"intent": "greeting", "sentiment": "positive"}' if role == "router" else "Hello! How can I help?"))
    from app.api import app
    with TestClient(app) as c:
        yield c


def test_health_and_customers(client):
    assert client.get("/health").json()["status"] == "ok"
    assert {c["customer_id"] for c in client.get("/customers").json()} == {"C001", "C002", "C003"}
    assert "ok" in client.get("/health/llm").json()


def test_chat_stream_and_feedback(client):
    r = client.post("/chat/stream", json={"customer_id": "C001", "message": "hello", "session_id": "api1"})
    events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "final" and events[-1]["reply"].startswith("Hello")
    cid = events[-1]["conversation_id"]
    assert client.post("/feedback", json={"conversation_id": cid, "customer_id": "C001", "rating": 1}).status_code == 200
    assert client.get("/admin/metrics").json()["satisfaction_rate"] == 1.0


def test_chat_unknown_customer(client):
    assert client.post("/chat", json={"customer_id": "NOPE", "message": "hi"}).status_code == 404


def test_kb_endpoints(client):
    r = client.post("/kb/documents", json={"filename": "sale.md", "content": "# Sale\n\n## Dates\nSale runs 1-7 December."})
    assert r.status_code == 200
    assert any(d["name"] == "sale.md" for d in client.get("/kb/documents").json())
    assert client.post("/kb/documents", json={"filename": "../x.md", "content": "x"}).status_code == 400
    assert client.get("/kb/search", params={"q": "sale dates december"}).json()[0]["source"] == "sale.md"
    assert client.delete("/kb/documents/sale.md").status_code == 200
