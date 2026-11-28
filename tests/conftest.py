import shutil

import pytest

from app import config, rag, seed


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    """Every test gets its own seeded SQLite DB and its own copy of the knowledge base.
    Vector search is switched off so tests are fast, offline and deterministic (keyword retriever)."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    kb_copy = tmp_path / "kb"
    shutil.copytree(config.KB_DIR, kb_copy)
    monkeypatch.setattr(config, "KB_DIR", kb_copy)
    monkeypatch.setattr(rag, "_chroma_available", lambda: False)

    def no_vector_store():
        raise ImportError("vector store disabled in tests")

    monkeypatch.setattr(rag, "ingest", no_vector_store)
    seed.seed(reset=True)
    yield
