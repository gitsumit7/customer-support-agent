from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class SupportState(TypedDict, total=False):
    # Conversation history. add_messages appends new messages and replaces ones with the same id.
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str          # from the authenticated session, never from the model
    session_id: str
    intent: str               # set by the router node
    sentiment: str
    pii_found: list[str]      # which PII types were masked in this turn
    iterations: int           # agent<->tools loops in this turn (safety limit)
    escalated: bool
    blocked: bool             # input guardrail blocked the message
    actions: list[dict]       # tools executed in this turn (returned to the UI / audit)
    sources: list[dict]       # knowledge-base sections used to answer (shown as citations)
    error: str                # developer-facing LLM error for this turn ('' if none)
    degraded: bool            # True when answered without the LLM (fallback mode)
