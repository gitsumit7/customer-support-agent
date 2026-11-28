"""Central configuration. Every setting can be overridden with an environment variable or .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
KB_DIR = Path(os.getenv("KB_DIR", DATA_DIR / "knowledge_base"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "support.db"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", DATA_DIR / "chroma"))

# ---- LLM ----
# Provider: groq (free tier) | openai | anthropic | ollama (local, free)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
# Main model: does reasoning + tool calling. Router model: cheap/fast, only classifies intent.
DEFAULT_MODELS = {
    "groq": ("openai/gpt-oss-120b", "openai/gpt-oss-20b"),
    "ollama": ("llama3.1", "llama3.1"),
}
_main_default, _router_default = DEFAULT_MODELS.get(LLM_PROVIDER, ("", ""))
LLM_MODEL = os.getenv("LLM_MODEL", _main_default)
ROUTER_MODEL = os.getenv("ROUTER_MODEL", _router_default or LLM_MODEL)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

# ---- Business rules ----
COMPANY_NAME = os.getenv("COMPANY_NAME", "NovaMart")
AUTO_REFUND_LIMIT = float(os.getenv("AUTO_REFUND_LIMIT", "2000"))  # INR; above this a human must approve
REFUND_WINDOW_DAYS = int(os.getenv("REFUND_WINDOW_DAYS", "7"))      # days after delivery
CANCELLABLE_STATUSES = ("placed", "processing")

# ---- Agent safety limits ----
MAX_TOOL_ITERATIONS = int(os.getenv("MAX_TOOL_ITERATIONS", "6"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.9"))  # cosine distance; lower = stricter

# ---- Services ----
API_URL = os.getenv("API_URL", "http://localhost:8000")
LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
