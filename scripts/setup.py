"""Create + seed the demo database and build the vector index.
Run: python -m scripts.setup               (resets demo data)
     python -m scripts.setup --if-missing  (only if the DB does not exist yet; used by Docker)"""
import sys

from app import config, rag, seed

if __name__ == "__main__":
    if "--if-missing" in sys.argv and config.DB_PATH.exists():
        print(f"[OK] Database already exists at {config.DB_PATH}; skipping seed.")
    else:
        seed.seed(reset=True)
        print(f"[OK] Demo database ready at {config.DB_PATH}")
    try:
        n = rag.ingest()
        print(f"[OK] Indexed {n} knowledge-base chunks into ChromaDB at {config.CHROMA_DIR}")
    except ImportError:
        print("[WARN] chromadb not installed; the agent will use the keyword retriever instead.")
