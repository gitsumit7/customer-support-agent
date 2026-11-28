"""LangGraph nodes. Each node takes the state and returns a partial state update."""
import json
import logging
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app import config, guardrails, rag, services
from app.agent.prompts import INTENTS, ROUTER_PROMPT, SYSTEM_PROMPT
from app.agent.state import SupportState
from app.llm import friendly_error, get_chat_model
from app.tools import execute_tool, tool_specs

log = logging.getLogger(__name__)
ORDER_ID_RE = re.compile(r"\bNM\d{4}\b", re.I)


# --------------------------------------------------------------------------- helpers

def text_of(message) -> str:
    """Message content as plain text (some providers return a list of content blocks)."""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content or ""


def last_human(messages) -> HumanMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)


def trim_history(messages, limit: int):
    """Keep the last `limit` messages, starting at a human message so tool-call pairs are never split."""
    recent = list(messages[-limit:])
    while recent and not isinstance(recent[0], HumanMessage):
        recent.pop(0)
    return recent


def _today_ist() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%A, %d %B %Y")


def _order_summary(o: dict) -> str:
    items = ", ".join(f'{i["name"]} x{i["qty"]}' for i in o["items"])
    line = f"**Order {o['order_id']}** ({items}, ₹{o['total_amount']:,.0f}) is **{o['status'].replace('_', ' ')}**."
    if o.get("courier"):
        line += f" Courier: {o['courier']}, tracking {o['tracking_number']}."
    if o.get("expected_delivery") and o["status"] not in ("delivered", "cancelled"):
        line += f" Expected delivery: {o['expected_delivery']}."
    if o.get("delivered_date"):
        line += f" Delivered on {o['delivered_date']}."
    if "return_window_open" in o:
        line += (f" Return window open until {o['return_window_last_day']}." if o["return_window_open"]
                 else " The return window has closed.")
    return line


def degraded_answer(customer_id: str, user_text: str, intent: str) -> tuple[str, list[dict]]:
    """Answer WITHOUT the LLM when it is down: deterministic order lookup + knowledge-base retrieval.
    Read-only on purpose: no refunds/cancellations happen in degraded mode."""
    parts, sources = [], []
    match = ORDER_ID_RE.search(user_text or "")
    if match:
        order = services.get_order(customer_id, match.group(0))
        parts.append(_order_summary(order) if order.get("found") else order["message"])
    elif intent in ("order_status", "complaint") or re.search(r"\b(my orders?|deliver|track|where is)\b", user_text or "", re.I):
        orders = services.list_orders(customer_id, 5)["orders"]
        if orders:
            parts.append("Here are your recent orders:\n" + "\n".join(
                f"- **{o['order_id']}** · {o['items']} · {o['status'].replace('_', ' ')}" for o in orders))
    if not parts:
        for hit in rag.search(user_text or "", k=2):
            title, _, body = hit["text"].partition("\n")
            parts.append(f"**{title}**\n\n{body}")
            sources.append({"source": hit["source"], "section": hit["section"]})
    if not parts:
        return guardrails.SAFE_FALLBACK, []
    return ("I'm in limited mode right now, so here is what I found directly:\n\n" + "\n\n".join(parts) +
            "\n\nFor refunds, cancellations or anything else, please try again in a minute or ask for a human agent."), sources


# --------------------------------------------------------------------------- nodes

def input_guard(state: SupportState) -> dict:
    msg = last_human(state["messages"])
    raw = text_of(msg)
    masked, found = guardrails.mask_pii(raw)
    update: dict = {"pii_found": found, "blocked": False}
    if masked != raw:
        # Same id => add_messages REPLACES the original, so raw PII never reaches the LLM or the checkpoint.
        update["messages"] = [HumanMessage(content=masked, id=msg.id)]
    if guardrails.detect_injection(raw):
        update["blocked"] = True
        update["intent"] = "blocked"
        update["messages"] = update.get("messages", []) + [AIMessage(content=guardrails.INJECTION_REPLY)]
    return update


def classify(state: SupportState) -> dict:
    """Cheap/fast router model: intent + sentiment. Used for routing, prompt hints and analytics."""
    messages = state["messages"]
    user_text = text_of(last_human(messages))
    previous = next((text_of(m) for m in reversed(messages[:-1]) if isinstance(m, AIMessage) and text_of(m)), "none")
    prompt = ROUTER_PROMPT.format(intents=json.dumps(INTENTS), previous=previous[:300], message=user_text)
    intent, sentiment = "other", "neutral"
    try:
        raw = text_of(get_chat_model("router").invoke([HumanMessage(content=prompt)]))
        match = re.search(r"\{.*?\}", raw, flags=re.S)
        data = json.loads(match.group(0)) if match else {}
        intent = data.get("intent") if data.get("intent") in INTENTS else "other"
        sentiment = data.get("sentiment") if data.get("sentiment") in ("positive", "neutral", "negative", "angry") else "neutral"
    except Exception as exc:
        log.warning("Router failed (%s); using keyword intent.", friendly_error(exc))
        intent = keyword_intent(user_text)
    return {"intent": intent, "sentiment": sentiment}


def keyword_intent(text: str) -> str:
    """Rule-based intent used when the router model is unavailable."""
    t = (text or "").lower()
    rules = [
        ("human_agent", r"\b(human|real person|live agent|support agent|insaan|manager|call me)\b"),
        ("cancellation", r"\bcancel"),
        ("refund_return", r"\b(refund|return|replace|damaged|broken|defect|toot)"),
        ("payment_issue", r"\b(payment|deducted|emi|wallet|upi|card)\b"),
        ("order_status", r"\b(where|track|deliver|order status|arriv|kab aayega)"),
        ("greeting", r"^(hi|hello|hey|namaste|thanks|thank you)\b"),
    ]
    return next((intent for intent, pattern in rules if re.search(pattern, t)), "policy_question")


def agent(state: SupportState) -> dict:
    """Main reasoning step: the LLM decides to answer or to call tools."""
    customer = services.get_customer(state["customer_id"]) or {}
    system = SYSTEM_PROMPT.format(
        company=config.COMPANY_NAME, today=_today_ist(),
        customer_name=customer.get("name", "the customer"), customer_id=state["customer_id"],
        tier=customer.get("tier", "regular"),
        intent=state.get("intent", "other"), sentiment=state.get("sentiment", "neutral"),
    )
    if state.get("pii_found"):
        system += f"\nNOTE: the customer shared sensitive data ({', '.join(state['pii_found'])}); it was hidden. Remind them never to share it."
    history = trim_history(state["messages"], config.MAX_HISTORY_MESSAGES)
    iterations = state.get("iterations", 0) + 1
    try:
        llm = get_chat_model("main").bind_tools(tool_specs())
        response = llm.invoke([SystemMessage(content=system), *history])
        return {"messages": [response], "iterations": iterations, "error": ""}
    except Exception as exc:
        error = friendly_error(exc)
        log.exception("LLM call failed -> degraded mode. %s", error)
        reply, sources = degraded_answer(state["customer_id"], text_of(last_human(state["messages"])), state.get("intent", ""))
        return {"messages": [AIMessage(content=reply)], "iterations": iterations, "error": error, "degraded": True,
                "sources": list(state.get("sources", [])) + sources}


def tools(state: SupportState) -> dict:
    """Run every tool the model asked for. customer_id comes from the session, not the model."""
    last = state["messages"][-1]
    actions = list(state.get("actions", []))
    sources = list(state.get("sources", []))
    escalated = state.get("escalated", False)
    results = []
    for call in last.tool_calls:
        result = execute_tool(call["name"], call.get("args") or {}, state["customer_id"], state.get("session_id"))
        results.append(ToolMessage(content=json.dumps(result, default=str, ensure_ascii=False),
                                   tool_call_id=call["id"], name=call["name"]))
        actions.append({"tool": call["name"], "args": call.get("args") or {},
                        "ok": "error" not in result and result.get("success", True) is not False,
                        "summary": result.get("message") or result.get("status") or ""})
        if call["name"] == "search_knowledge_base":
            for r in result.get("results", []):
                ref = {"source": r["source"], "section": r["section"]}
                if ref not in sources:
                    sources.append(ref)
        if call["name"] == "escalate_to_human" and result.get("success"):
            escalated = True
    return {"messages": results, "actions": actions, "escalated": escalated, "sources": sources}


def escalate(state: SupportState) -> dict:
    """Direct hand-off (customer asked for a human, or the agent hit its loop limit)."""
    messages: list = []
    last = state["messages"][-1]
    # If we stopped mid tool-loop, answer the pending tool calls so the history stays valid.
    if isinstance(last, AIMessage) and last.tool_calls:
        messages += [ToolMessage(content='{"error": "not executed: step limit reached"}', tool_call_id=c["id"], name=c["name"])
                     for c in last.tool_calls]
    reason = f"Intent: {state.get('intent')}. Customer said: {text_of(last_human(state['messages']))[:500]}"
    result = execute_tool("escalate_to_human", {"reason": reason}, state["customer_id"], state.get("session_id"))
    messages.append(AIMessage(content=f"I understand. I've connected you to our support team. {result.get('message', '')}"))
    actions = list(state.get("actions", [])) + [{"tool": "escalate_to_human", "args": {"reason": reason[:100]},
                                                 "ok": True, "summary": result.get("message", "")}]
    return {"messages": messages, "escalated": True, "actions": actions}


def output_guard(state: SupportState) -> dict:
    last = state["messages"][-1]
    safe = guardrails.check_output(text_of(last))
    if safe != text_of(last):
        return {"messages": [AIMessage(content=safe, id=last.id)]}
    return {}


# --------------------------------------------------------------------------- routing

def route_after_guard(state: SupportState) -> str:
    return "blocked" if state.get("blocked") else "ok"


def route_after_classify(state: SupportState) -> str:
    return "escalate" if state.get("intent") == "human_agent" else "agent"


def route_after_agent(state: SupportState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "escalate" if state.get("iterations", 0) >= config.MAX_TOOL_ITERATIONS else "tools"
    return "done"
