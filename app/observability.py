"""Tracing with Langfuse (free, open source). Enabled automatically when LANGFUSE_* keys are set.
Every LLM call, tool call, token count and latency then shows up in the Langfuse dashboard."""
import logging

from app import config

log = logging.getLogger(__name__)
_handler = None


def get_callbacks() -> list:
    global _handler
    if not config.LANGFUSE_ENABLED:
        return []
    if _handler is None:
        try:
            from langfuse.langchain import CallbackHandler  # Langfuse v3+
        except ImportError:
            try:
                from langfuse.callback import CallbackHandler  # Langfuse v2
            except ImportError:
                log.warning("LANGFUSE keys set but the 'langfuse' package is not installed.")
                return []
        _handler = CallbackHandler()
    return [_handler]
