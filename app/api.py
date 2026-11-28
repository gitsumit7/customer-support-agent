"""REST API. Run: uvicorn app.api:app --reload   (interactive docs at /docs)"""
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import config, qa, rag, services
from app.agent.graph import get_graph, run_turn, stream_turn
from app.database import init_db
from app.llm import health_check

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()   # also upgrades an older database in place
    get_graph()  # build the agent once at startup
    llm = health_check(max_age_s=0)
    if llm["ok"]:
        log.info("LLM ready: %s/%s (%s ms)", llm["provider"], llm["model"], llm["latency_ms"])
    else:
        log.error("LLM NOT READY -> replies will use limited mode. Fix: %s", llm["error"])
    yield


app = FastAPI(title=f"{config.COMPANY_NAME} Customer Support Agent", version="1.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    customer_id: str = Field(examples=["C001"])
    message: str = Field(min_length=1, max_length=2000, examples=["Where is my order NM1003?"])
    session_id: str | None = None


class Decision(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    reviewer: str = Field(min_length=1)
    note: str = ""


class Feedback(BaseModel):
    conversation_id: int
    customer_id: str
    rating: int = Field(description="1 = helpful, -1 = not helpful")
    comment: str = ""


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["How long do UPI refunds take?"])


class Document(BaseModel):
    filename: str = Field(examples=["festive_sale_faq.md"])
    content: str = Field(min_length=1)


# ---------------------------------------------------------------- health

@app.get("/health")
def health():
    return {"status": "ok", "provider": config.LLM_PROVIDER, "model": config.LLM_MODEL}


@app.get("/health/llm")
def health_llm(refresh: bool = False):
    """Makes a tiny real LLM call (cached 60 s) and explains any problem in plain words."""
    return health_check(max_age_s=0 if refresh else 60)


# ---------------------------------------------------------------- customer side

@app.post("/chat")
def chat(req: ChatRequest):
    # In production customer_id comes from the auth token (JWT), not the request body.
    try:
        return run_turn(req.message, req.customer_id, req.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Same as /chat but streams progress events as NDJSON (one JSON object per line):
    {"type":"status"|"tool", "label": ...} ... then {"type":"final", "reply": ..., ...}"""
    if not services.get_customer(req.customer_id):
        raise HTTPException(status_code=404, detail=f"Unknown customer '{req.customer_id}'")

    def events():
        try:
            for event in stream_turn(req.message, req.customer_id, req.session_id):
                yield json.dumps(event, default=str, ensure_ascii=False) + "\n"
        except Exception as exc:  # never break the stream without telling the client
            log.exception("stream failed")
            yield json.dumps({"type": "error", "message": f"{type(exc).__name__}: {exc}"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/feedback")
def feedback(body: Feedback):
    result = services.save_feedback(body.conversation_id, body.customer_id, body.rating, body.comment)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.get("/customers")
def customers():
    return services.list_customers()


@app.get("/customers/{customer_id}/orders")
def customer_orders(customer_id: str):
    return services.list_orders(customer_id, limit=20)


@app.get("/customers/{customer_id}/notifications")
def notifications(customer_id: str):
    return services.get_notifications(customer_id)


# ---------------------------------------------------------------- knowledge base Q&A

@app.post("/kb/ask")
def kb_ask(body: Question):
    return qa.answer_question(body.question)


@app.get("/kb/search")
def kb_search(q: str = Query(min_length=1), k: int = 4):
    return rag.search(q, k=k)


@app.get("/kb/documents")
def kb_documents():
    return rag.list_documents()


@app.post("/kb/documents")
def kb_upload(doc: Document):
    result = rag.save_document(doc.filename, doc.content)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.delete("/kb/documents/{filename}")
def kb_delete(filename: str):
    result = rag.delete_document(filename)
    if not result["success"]:
        raise HTTPException(status_code=404, detail=result["message"])
    return result


# ---------------------------------------------------------------- support-team side (human in the loop)

@app.get("/admin/refunds")
def refunds(status: str | None = Query(default=None, examples=["pending_approval"])):
    return services.list_refunds(status)


@app.post("/admin/refunds/{refund_id}/decision")
def decide(refund_id: int, body: Decision):
    result = services.decide_refund(refund_id, body.decision, body.reviewer, body.note)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.get("/admin/tickets")
def tickets(status: str | None = None):
    return services.list_tickets(status)


@app.get("/admin/conversations")
def conversations(limit: int = 50):
    return services.list_conversations(limit)


@app.get("/admin/metrics")
def metrics():
    return services.metrics()
