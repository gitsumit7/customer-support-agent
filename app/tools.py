"""Tools the agent can call.

Each tool = a Pydantic argument schema (sent to the LLM) + a service function (run by our code).
`customer_id` is NEVER an argument the model can fill in: it comes from the logged-in session,
so the model cannot read or change another customer's data even if a user asks it to.
"""
import json
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from app import rag, services
from app.database import log_tool_call


class SearchKnowledgeBase(BaseModel):
    """Search NovaMart's policies and FAQs (returns, refunds, shipping, cancellation, payments, warranty,
    account, membership). Use this for any policy or 'how do I' question before answering."""
    query: str = Field(description="A focused search query, e.g. 'refund time for UPI payments'")


class ListMyOrders(BaseModel):
    """List the logged-in customer's recent orders with status. Use when the customer does not give an order ID."""
    limit: int = Field(default=5, ge=1, le=20)


class GetOrderDetails(BaseModel):
    """Get full details of one order: items, status, courier, tracking number, expected delivery,
    whether the return window is open, and any refund on it."""
    order_id: str = Field(description="Order ID such as NM1001")


class CancelOrder(BaseModel):
    """Cancel an order that has not shipped yet (status placed/processing). Only call after the customer
    has clearly confirmed they want to cancel."""
    order_id: str
    reason: str = Field(description="Customer's reason for cancelling")


class RequestRefund(BaseModel):
    """Request a return + refund for a delivered order. The system checks the return window and limits.
    Small refunds are approved instantly; larger ones go to a human reviewer. Only call after the
    customer has clearly asked for a refund/return and given a reason."""
    order_id: str
    reason: str = Field(description="Why the customer wants a refund, e.g. 'item damaged on arrival'")
    amount: Optional[float] = Field(default=None, description="Partial refund amount in INR; omit for full order amount")


class CreateSupportTicket(BaseModel):
    """Create a support ticket for issues you cannot solve with other tools (delayed delivery investigation,
    damaged item with photos, payment deducted but no order, technical problems)."""
    subject: str
    description: str = Field(description="Full details the support team needs")
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    order_id: Optional[str] = None


class EscalateToHuman(BaseModel):
    """Hand the conversation to a human agent. Use when the customer asks for a human, is very upset after
    a failed resolution, raises legal/fraud/safety issues, or when you cannot resolve the issue."""
    reason: str = Field(description="Short summary of the issue and why it needs a human")
    order_id: Optional[str] = None


def _search_kb(customer_id: str, a: SearchKnowledgeBase) -> dict:
    hits = rag.search(a.query)
    if not hits:
        return {"results": [], "message": "No relevant policy found. Do not guess; offer a ticket or human agent."}
    return {"results": [{"source": h["source"], "section": h["section"], "content": h["text"]} for h in hits]}


# name -> (schema, executor)
REGISTRY: dict[str, tuple[type[BaseModel], Callable[[str, BaseModel], dict]]] = {
    "search_knowledge_base": (SearchKnowledgeBase, _search_kb),
    "list_my_orders": (ListMyOrders, lambda cid, a: services.list_orders(cid, a.limit)),
    "get_order_details": (GetOrderDetails, lambda cid, a: services.get_order(cid, a.order_id)),
    "cancel_order": (CancelOrder, lambda cid, a: services.cancel_order(cid, a.order_id, a.reason)),
    "request_refund": (RequestRefund, lambda cid, a: services.request_refund(cid, a.order_id, a.reason, a.amount)),
    "create_support_ticket": (CreateSupportTicket,
                              lambda cid, a: services.create_ticket(cid, a.subject, a.description, a.priority, a.order_id)),
    "escalate_to_human": (EscalateToHuman, lambda cid, a: services.escalate_to_human(cid, a.reason, a.order_id)),
}

# Tools that change data; useful for audit dashboards and evals.
WRITE_TOOLS = {"cancel_order", "request_refund", "create_support_ticket", "escalate_to_human"}


def clean_schema(node):
    """Simplify Pydantic JSON schema for strict providers:
    'anyOf: [X, null]' -> X, drop 'title' and 'default: null'. Some APIs reject the nullable anyOf form."""
    if isinstance(node, list):
        return [clean_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    node = dict(node)
    if "anyOf" in node:
        non_null = [s for s in node["anyOf"] if s.get("type") != "null"]
        if len(non_null) == 1:
            rest = {k: v for k, v in node.items() if k != "anyOf"}
            node = {**rest, **non_null[0]}
    node.pop("title", None)
    if "default" in node and node["default"] is None:
        node.pop("default")
    return {k: (clean_schema(v) if k != "properties" else {p: clean_schema(s) for p, s in v.items()})
            for k, v in node.items()}


def tool_specs() -> list[dict]:
    """OpenAI-style function specs. Accepted by bind_tools() of OpenAI, Groq, Anthropic and Ollama chat models."""
    specs = []
    for name, (schema, _) in REGISTRY.items():
        params = clean_schema(schema.model_json_schema())
        params.pop("description", None)
        specs.append({"type": "function",
                      "function": {"name": name, "description": " ".join((schema.__doc__ or "").split()),
                                   "parameters": params}})
    return specs


def execute_tool(name: str, args: dict, customer_id: str, session_id: str | None = None) -> dict:
    """Validate arguments, run the tool, write an audit-log entry. Never raises."""
    if name not in REGISTRY:
        result = {"error": f"Unknown tool '{name}'"}
    else:
        schema, fn = REGISTRY[name]
        try:
            result = fn(customer_id, schema.model_validate(args or {}))
        except ValidationError as exc:
            result = {"error": "Invalid arguments", "details": json.loads(exc.json())[:3]}
        except Exception as exc:  # a tool failure must not crash the conversation
            result = {"error": f"Tool failed: {type(exc).__name__}", "message": "Apologise and offer a ticket."}
    try:
        log_tool_call(session_id, customer_id, name, args or {}, result)
    except Exception:
        pass
    return result
