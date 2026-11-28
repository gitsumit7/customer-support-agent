"""LLM factory: one place to switch providers via .env (LLM_PROVIDER / LLM_MODEL / ROUTER_MODEL).

Also turns raw provider exceptions into clear, fixable messages (friendly_error), because a
silent "sorry, I couldn't process that" is the #1 reason agent demos are hard to debug.
"""
import os
import time
from functools import lru_cache

from app import config

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
PACKAGE = {"groq": "langchain-groq", "openai": "langchain-openai",
           "anthropic": "langchain-anthropic", "ollama": "langchain-ollama"}


class LLMConfigError(RuntimeError):
    """Raised for setup problems (missing key, missing package, missing model name)."""


def check_config() -> None:
    provider = config.LLM_PROVIDER
    if provider not in PACKAGE:
        raise LLMConfigError(f"Unknown LLM_PROVIDER '{provider}'. Use groq | openai | anthropic | ollama.")
    if not config.LLM_MODEL:
        raise LLMConfigError(f"LLM_MODEL is empty. Set it in .env to a current {provider} model that supports tool calling.")
    env = KEY_ENV.get(provider)
    if env:
        key = os.getenv(env, "").strip()
        if not key or key.lower().startswith("your_") or key in ("xxx", "changeme"):
            raise LLMConfigError(f"{env} is missing in .env (still the placeholder?). Add a real key and restart the API.")


@lru_cache(maxsize=4)
def get_chat_model(role: str = "main"):
    check_config()
    model = config.LLM_MODEL if role == "main" else config.ROUTER_MODEL
    provider = config.LLM_PROVIDER
    kwargs = {"model": model, "temperature": config.LLM_TEMPERATURE}
    try:
        if provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(max_retries=2, **kwargs)
        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(max_retries=2, timeout=60, **kwargs)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(max_retries=2, max_tokens=1024, **kwargs)
        from langchain_ollama import ChatOllama
        return ChatOllama(**kwargs)
    except ImportError as exc:
        raise LLMConfigError(f"Package for '{provider}' is not installed: run  pip install {PACKAGE[provider]}  ({exc})")


def friendly_error(exc: Exception) -> str:
    """Map provider/library exceptions to a message that tells the developer what to fix."""
    if isinstance(exc, LLMConfigError):
        return str(exc)
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    provider, model = config.LLM_PROVIDER, config.LLM_MODEL
    if any(s in low for s in ("401", "invalid api key", "invalid_api_key", "authentication", "unauthorized")):
        return f"Invalid API key for {provider}. Check {KEY_ENV.get(provider, 'the API key')} in .env and restart the API."
    if any(s in low for s in ("decommissioned", "model_not_found", "does not exist", "not found", "404", "deprecated")):
        return (f"Model '{model}' is not available on {provider}. Pick a current model from the provider's model list "
                f"and set LLM_MODEL / ROUTER_MODEL in .env.")
    if any(s in low for s in ("429", "rate limit", "rate_limit", "quota")):
        return f"Rate limit or quota reached on {provider}. Wait a minute or use another model/key."
    if any(s in low for s in ("tool", "function", "schema")) and "400" in low:
        return f"The model '{model}' rejected the tool definitions (it may not support tool calling). Try another model. Details: {text[:300]}"
    if any(s in low for s in ("connect", "timeout", "timed out", "proxy", "ssl", "name resolution")):
        return f"Cannot reach the {provider} API (network/proxy/firewall). Details: {text[:200]}"
    return text[:400]


_health_cache: dict = {}


def health_check(max_age_s: int = 60) -> dict:
    """Tiny real LLM call, cached so the UI can poll it cheaply."""
    if _health_cache and time.time() - _health_cache["checked_at"] < max_age_s:
        return _health_cache["result"]
    started = time.perf_counter()
    try:
        out = get_chat_model("main").invoke("Reply with the single word OK.")
        result = {"ok": True, "provider": config.LLM_PROVIDER, "model": config.LLM_MODEL,
                  "latency_ms": int((time.perf_counter() - started) * 1000),
                  "sample": str(getattr(out, "content", ""))[:20]}
    except Exception as exc:
        result = {"ok": False, "provider": config.LLM_PROVIDER, "model": config.LLM_MODEL, "error": friendly_error(exc)}
    _health_cache.update(checked_at=time.time(), result=result)
    return result
