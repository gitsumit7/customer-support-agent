"""Retrieval-Augmented Generation over the company knowledge base.

- Markdown docs are split by '## ' sections, so each chunk is one self-contained policy topic.
- Chunks are embedded into a persistent ChromaDB collection (Chroma's built-in MiniLM embedder,
  no API key needed).
- If ChromaDB is not available, a keyword-overlap retriever is used so the app still works.
"""
import logging
import re
from functools import lru_cache
from pathlib import Path

from app import config

log = logging.getLogger(__name__)
COLLECTION = "knowledge_base"
_STOPWORDS = set("a an the is are was were be to of in on for and or my i me you your it this that with can do does how what when where why will".split())


MAX_CHUNK_CHARS = 900
ALLOWED_DOC = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\- ]{0,80}\.(md|txt)$")
MAX_DOC_BYTES = 200_000


def _split_paragraphs(text: str) -> list[str]:
    """Group paragraphs into ~MAX_CHUNK_CHARS chunks (for docs without '## ' headings)."""
    chunks, current = [], ""
    for para in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        if current and len(current) + len(para) > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_markdown(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", text, flags=re.M)
    doc_title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()
    chunks = []
    sections = re.split(r"^## ", text, flags=re.M)[1:]
    if sections:  # markdown with sections: one chunk per section
        for i, section in enumerate(sections):
            heading, _, body = section.partition("\n")
            body = body.strip()
            if body:
                chunks.append({"id": f"{path.stem}-{i}", "text": f"{doc_title} — {heading.strip()}\n{body}",
                               "source": path.name, "section": heading.strip()})
    else:  # plain text: paragraph-based chunks
        body = re.sub(r"^# .+$", "", text, count=1, flags=re.M)
        for i, part in enumerate(_split_paragraphs(body)):
            chunks.append({"id": f"{path.stem}-{i}", "text": f"{doc_title} — part {i + 1}\n{part}",
                           "source": path.name, "section": f"Part {i + 1}"})
    return chunks


def load_all_chunks() -> list[dict]:
    chunks = []
    for path in sorted(config.KB_DIR.glob("*")):
        if path.suffix in (".md", ".txt"):
            chunks.extend(chunk_markdown(path))
    return chunks


def list_documents() -> list[dict]:
    docs = []
    for path in sorted(config.KB_DIR.glob("*")):
        if path.suffix in (".md", ".txt"):
            docs.append({"name": path.name, "size_bytes": path.stat().st_size, "chunks": len(chunk_markdown(path))})
    return docs


def _reindex() -> str:
    try:
        return f"vector index rebuilt ({ingest()} chunks)"
    except ImportError:
        return "keyword retriever (chromadb not installed) picks up changes automatically"


def save_document(filename: str, content: str) -> dict:
    filename = filename.strip()
    if not ALLOWED_DOC.match(filename):
        return {"success": False, "message": "File name must be letters/numbers/_/- and end with .md or .txt"}
    if not content.strip():
        return {"success": False, "message": "Document is empty"}
    if len(content.encode("utf-8")) > MAX_DOC_BYTES:
        return {"success": False, "message": f"Document is larger than {MAX_DOC_BYTES // 1000} KB"}
    config.KB_DIR.mkdir(parents=True, exist_ok=True)
    path = config.KB_DIR / filename
    path.write_text(content, encoding="utf-8")
    chunks = len(chunk_markdown(path))
    return {"success": True, "name": filename, "chunks": chunks, "index": _reindex()}


def delete_document(filename: str) -> dict:
    path = config.KB_DIR / filename
    if not ALLOWED_DOC.match(filename) or not path.exists():
        return {"success": False, "message": "Document not found"}
    path.unlink()
    return {"success": True, "name": filename, "index": _reindex()}


def _collection():
    import chromadb  # imported lazily so unit tests do not need it

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def ingest() -> int:
    """(Re)build the vector index from data/knowledge_base/*.md. Returns the number of chunks."""
    import chromadb

    chunks = load_all_chunks()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
    )
    _chroma_available.cache_clear()
    return len(chunks)


@lru_cache(maxsize=1)
def _chroma_available() -> bool:
    try:
        return _collection().count() > 0
    except Exception as exc:  # chromadb missing or index not built
        log.warning("Vector store unavailable (%s); using keyword retriever.", exc)
        return False


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9₹]+", text.lower()) if t not in _STOPWORDS and len(t) > 1}


def keyword_search(query: str, k: int) -> list[dict]:
    q = _tokens(query)
    scored = []
    for c in load_all_chunks():
        overlap = len(q & _tokens(c["text"]))
        if overlap:
            scored.append((overlap, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"text": c["text"], "source": c["source"], "section": c["section"], "score": float(s)} for s, c in scored[:k]]


def search(query: str, k: int | None = None) -> list[dict]:
    k = k or config.RAG_TOP_K
    if not _chroma_available():
        return keyword_search(query, k)
    res = _collection().query(query_texts=[query], n_results=k)
    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if dist <= config.RAG_MAX_DISTANCE:
            results.append({"text": doc, "source": meta["source"], "section": meta["section"], "score": round(1 - dist, 3)})
    return results
