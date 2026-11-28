"""Tests for: error diagnosis, schema cleaning, feedback, DB migration, knowledge-base management and Q&A."""
import sqlite3

from langchain_core.messages import AIMessage

from app import config, qa, rag, services
from app.database import init_db, log_conversation
from app.llm import LLMConfigError, check_config, friendly_error
from app.tools import tool_specs


# ---------------------------------------------------------------- LLM error diagnosis
def test_missing_api_key_is_explained(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "LLM_MODEL", "some-model")
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_key_here")
    try:
        check_config()
        raise AssertionError("expected LLMConfigError")
    except LLMConfigError as exc:
        assert "GROQ_API_KEY" in str(exc)


def test_friendly_error_messages():
    assert "Invalid API key" in friendly_error(Exception("Error code: 401 - invalid_api_key"))
    assert "not available" in friendly_error(Exception("The model `x` has been decommissioned"))
    assert "Rate limit" in friendly_error(Exception("Error code: 429 rate_limit_exceeded"))
    assert "Cannot reach" in friendly_error(ConnectionError("Connection timed out"))


def test_tool_schemas_have_no_nullable_anyof():
    text = str(tool_specs())
    assert "anyOf" not in text and "'title'" not in text
    refund = next(s for s in tool_specs() if s["function"]["name"] == "request_refund")
    assert refund["function"]["parameters"]["properties"]["amount"]["type"] == "number"
    assert refund["function"]["parameters"]["required"] == ["order_id", "reason"]


# ---------------------------------------------------------------- feedback + migration
def _conversation(customer="C001"):
    return log_conversation(session_id="s", customer_id=customer, user_message="hi", agent_reply="hello",
                            intent="greeting", sentiment="neutral", latency_ms=100)


def test_feedback_saved_and_updated():
    cid = _conversation()
    assert services.save_feedback(cid, "C001", 1)["success"]
    assert services.save_feedback(cid, "C001", -1)["success"]  # change of mind updates, not duplicates
    m = services.metrics()
    assert m["feedback_count"] == 1 and m["satisfaction_rate"] == 0.0
    assert services.list_conversations()[0]["rating"] == -1


def test_feedback_validation():
    cid = _conversation()
    assert not services.save_feedback(cid, "C001", 5)["success"]
    assert not services.save_feedback(cid, "C002", 1)["success"]  # can't rate someone else's conversation
    assert not services.save_feedback(99999, "C001", 1)["success"]


def test_old_database_is_migrated(tmp_path, monkeypatch):
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as conn:
        conn.execute("""CREATE TABLE conversations (id INTEGER PRIMARY KEY, session_id TEXT, customer_id TEXT,
                        user_message TEXT, agent_reply TEXT, intent TEXT, sentiment TEXT, escalated INTEGER,
                        blocked INTEGER, latency_ms INTEGER, created_at TEXT)""")
    monkeypatch.setattr(config, "DB_PATH", old)
    init_db()
    with sqlite3.connect(old) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(conversations)")}
    assert {"degraded", "error"} <= cols


# ---------------------------------------------------------------- knowledge base management
def test_add_markdown_article_is_searchable_immediately():
    res = rag.save_document("festive_sale.md", "# Festive Sale\n\n## Dates\nThe festive sale runs 1 to 7 December.")
    assert res["success"] and res["chunks"] == 1
    hits = rag.search("when is the festive sale", k=2)
    assert hits[0]["source"] == "festive_sale.md"
    assert any(d["name"] == "festive_sale.md" for d in rag.list_documents())


def test_plain_text_article_is_chunked_by_paragraph():
    body = "\n\n".join(f"Paragraph {i}: " + "gift wrapping details " * 20 for i in range(6))
    res = rag.save_document("gift_wrap.txt", body)
    assert res["success"] and res["chunks"] >= 3


def test_document_name_validation_blocks_path_traversal():
    assert not rag.save_document("../../evil.md", "x")["success"]
    assert not rag.save_document("script.py", "x")["success"]
    assert not rag.save_document("empty.md", "   ")["success"]
    assert not rag.delete_document("../config.py")["success"]


def test_delete_article():
    rag.save_document("temp_note.md", "# Temp\n\n## A\nzebra crossing policy")
    assert rag.delete_document("temp_note.md")["success"]
    assert not any(h["source"] == "temp_note.md" for h in rag.search("zebra crossing", k=4))


# ---------------------------------------------------------------- Q&A with citations
class _FakeLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def invoke(self, _messages):
        if self.error:
            raise self.error
        return AIMessage(content=self.reply)


def test_qa_answer_with_citations(monkeypatch):
    monkeypatch.setattr(qa, "get_chat_model", lambda role="main": _FakeLLM("UPI refunds take 1–3 business days [1]."))
    res = qa.answer_question("How long do UPI refunds take?")
    assert "[1]" in res["answer"] and not res["degraded"]
    assert res["sources"][0]["cited"] is True


def test_qa_falls_back_to_best_passage_when_llm_down(monkeypatch):
    monkeypatch.setattr(qa, "get_chat_model", lambda role="main": _FakeLLM(error=Exception("Error code: 401")))
    res = qa.answer_question("How long do UPI refunds take?")
    assert res["degraded"] and "Invalid API key" in res["error"]
    assert res["sources"] and res["answer"]


def test_qa_no_results():
    res = qa.answer_question("quantum chromodynamics lattice")
    assert res["sources"] == [] and "couldn't find" in res["answer"]
