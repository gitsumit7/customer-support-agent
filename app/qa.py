"""Knowledge-base Q&A: answer a question only from the company documents, with numbered citations.
Used by the Knowledge Base page (and handy for testing retrieval quality on its own)."""
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app import config, rag
from app.llm import friendly_error, get_chat_model

log = logging.getLogger(__name__)

QA_SYSTEM = """You answer questions for {company} customers using ONLY the numbered context passages.
- Cite the passages you used like [1] or [2] right after the sentence.
- If the answer is not in the context, say you don't have that information and suggest contacting support.
- Be concise (2-6 sentences). Use ₹ for amounts. Reply in the language of the question (English/Hindi/Hinglish)."""


def answer_question(question: str, k: int = 4) -> dict:
    question = (question or "").strip()
    if not question:
        return {"answer": "Please type a question.", "sources": [], "degraded": False, "error": ""}
    hits = rag.search(question, k=k)
    sources = [{"n": i + 1, "source": h["source"], "section": h["section"], "score": h.get("score"),
                "text": h["text"].partition("\n")[2]} for i, h in enumerate(hits)]
    if not hits:
        return {"answer": "I couldn't find anything about this in our help articles. Please contact support.",
                "sources": [], "degraded": False, "error": ""}
    context = "\n\n".join(f"[{s['n']}] ({s['source']} › {s['section']})\n{s['text']}" for s in sources)
    try:
        response = get_chat_model("main").invoke([
            SystemMessage(content=QA_SYSTEM.format(company=config.COMPANY_NAME)),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
        ])
        answer = response.content if isinstance(response.content, str) else str(response.content)
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        for s in sources:
            s["cited"] = s["n"] in cited
        return {"answer": answer, "sources": sources, "degraded": False, "error": ""}
    except Exception as exc:
        error = friendly_error(exc)
        log.warning("Q&A LLM failed, returning best passage: %s", error)
        best = sources[0]
        return {"answer": f"**{best['section']}** [1]\n\n{best['text']}", "sources": sources,
                "degraded": True, "error": error}
