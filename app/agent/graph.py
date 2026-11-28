"""The agent workflow as a LangGraph state machine.

    START → input_guard ──blocked──────────────────────────────────────────► END
                 │ok
                 ▼
              classify ──human_agent──► escalate ──► output_guard ──► END
                 │
                 ▼
               agent ◄────────► tools          (loop until no tool calls,
                 │                               max MAX_TOOL_ITERATIONS, then escalate)
                 ▼
            output_guard ──► END
"""
import logging
import sqlite3
import time
import uuid
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from app import config, services
from app.agent import nodes
from app.agent.state import SupportState
from app.database import log_conversation
from app.observability import get_callbacks

log = logging.getLogger(__name__)


def _checkpointer():
    """Conversation memory. SQLite-backed (survives restarts) if available, else in-memory."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(config.DATA_DIR / "checkpoints.db", check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        from langgraph.checkpoint.memory import MemorySaver
        log.info("langgraph-checkpoint-sqlite not installed; using in-memory conversation memory.")
        return MemorySaver()


def build_graph(checkpointer=None):
    g = StateGraph(SupportState)
    g.add_node("input_guard", nodes.input_guard)
    g.add_node("classify", nodes.classify)
    g.add_node("agent", nodes.agent)
    g.add_node("tools", nodes.tools)
    g.add_node("escalate", nodes.escalate)
    g.add_node("output_guard", nodes.output_guard)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", nodes.route_after_guard, {"blocked": END, "ok": "classify"})
    g.add_conditional_edges("classify", nodes.route_after_classify, {"escalate": "escalate", "agent": "agent"})
    g.add_conditional_edges("agent", nodes.route_after_agent,
                            {"tools": "tools", "escalate": "escalate", "done": "output_guard"})
    g.add_edge("tools", "agent")
    g.add_edge("escalate", "output_guard")
    g.add_edge("output_guard", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else _checkpointer())


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


TOOL_LABELS = {
    "search_knowledge_base": "📚 Searching help articles",
    "list_my_orders": "📋 Fetching your orders",
    "get_order_details": "📦 Looking up order details",
    "cancel_order": "🚫 Cancelling the order",
    "request_refund": "💸 Checking refund eligibility",
    "create_support_ticket": "🎫 Creating a support ticket",
    "escalate_to_human": "🙋 Connecting you to a human agent",
}


def _status(label: str, node: str) -> dict:
    return {"type": "status", "node": node, "label": label}


def _events_for(node: str, update: dict, seen_actions: int) -> list[dict]:
    """Turn a LangGraph node update into UI-friendly progress events."""
    if node == "input_guard":
        if update.get("blocked"):
            return [_status("🛡️ Blocked by the safety check", node)]
        pii = update.get("pii_found") or []
        return [_status(f"🛡️ Hid sensitive data: {', '.join(sorted(set(pii)))}" if pii else "🛡️ Safety check passed", node)]
    if node == "classify":
        return [_status(f"🧭 Understood: {(update.get('intent') or 'other').replace('_', ' ')} "
                        f"· mood {update.get('sentiment', 'neutral')}", node)]
    if node == "agent":
        if update.get("degraded"):
            return [_status("⚠️ AI service unavailable, answering in limited mode", node)]
        msgs = update.get("messages") or []
        calls = getattr(msgs[-1], "tool_calls", None) if msgs else None
        if calls:
            return [_status("🤔 Plan: " + ", ".join(TOOL_LABELS.get(c["name"], c["name"]).split(" ", 1)[1].lower()
                                                   for c in calls), node)]
        return [_status("✍️ Writing the reply", node)]
    if node in ("tools", "escalate"):
        return [{"type": "tool", "label": TOOL_LABELS.get(a["tool"], a["tool"]), **a}
                for a in (update.get("actions") or [])[seen_actions:]]
    return []


def stream_turn(message: str, customer_id: str, session_id: str | None = None, graph=None):
    """Process one customer message and yield progress events, ending with {"type": "final", ...}."""
    if not services.get_customer(customer_id):
        raise ValueError(f"Unknown customer '{customer_id}'")
    session_id = session_id or str(uuid.uuid4())
    graph = graph or get_graph()
    started = time.perf_counter()

    # Per-turn fields are reset here; 'messages' is appended to the thread's history by the checkpointer.
    turn_input = {
        "messages": [HumanMessage(content=message)],
        "customer_id": customer_id, "session_id": session_id,
        "intent": "", "sentiment": "neutral", "pii_found": [], "iterations": 0,
        "escalated": False, "blocked": False, "actions": [], "sources": [], "error": "", "degraded": False,
    }
    run_config = {"configurable": {"thread_id": f"{customer_id}:{session_id}"},
                  "callbacks": get_callbacks(), "recursion_limit": 40,
                  "metadata": {"customer_id": customer_id, "session_id": session_id}}

    seen_actions = 0
    for chunk in graph.stream(turn_input, config=run_config, stream_mode="updates"):
        for node, update in (chunk or {}).items():
            if not isinstance(update, dict):
                continue
            for event in _events_for(node, update, seen_actions):
                yield event
            if "actions" in update:
                seen_actions = len(update["actions"])

    state = graph.get_state(run_config).values
    final = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
    reply = nodes.text_of(final)
    latency_ms = int((time.perf_counter() - started) * 1000)
    result = {
        "type": "final", "session_id": session_id, "reply": reply,
        "intent": state.get("intent"), "sentiment": state.get("sentiment"),
        "actions": state.get("actions", []), "sources": state.get("sources", []),
        "escalated": state.get("escalated", False), "blocked": state.get("blocked", False),
        "pii_masked": state.get("pii_found", []), "degraded": state.get("degraded", False),
        "error": state.get("error", ""), "latency_ms": latency_ms, "conversation_id": None,
    }
    try:
        result["conversation_id"] = log_conversation(
            session_id=session_id, customer_id=customer_id,
            user_message=nodes.text_of(nodes.last_human(state["messages"])), agent_reply=reply,
            intent=result["intent"], sentiment=result["sentiment"], escalated=result["escalated"],
            blocked=result["blocked"], latency_ms=latency_ms, degraded=result["degraded"], error=result["error"])
    except Exception:
        log.exception("Could not log conversation")
    yield result


def run_turn(message: str, customer_id: str, session_id: str | None = None, graph=None) -> dict:
    """Blocking version of stream_turn. Used by the API /chat, the CLI and the evals."""
    final: dict = {}
    for event in stream_turn(message, customer_id, session_id, graph):
        if event["type"] == "final":
            final = {k: v for k, v in event.items() if k != "type"}
    return final
