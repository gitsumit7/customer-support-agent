"""Diagnose the LLM setup step by step. Run this first if the bot says it is in 'limited mode'.
Run: python -m scripts.check_llm"""
import time

from app import config
from app.llm import LLMConfigError, check_config, friendly_error, get_chat_model
from app.tools import tool_specs


def step(name, fn):
    started = time.perf_counter()
    try:
        detail = fn()
        print(f"  ✅ {name} ({int((time.perf_counter() - started) * 1000)} ms) {detail or ''}")
        return True
    except Exception as exc:
        print(f"  ❌ {name}\n     → {friendly_error(exc)}")
        return False


if __name__ == "__main__":
    print(f"\nProvider: {config.LLM_PROVIDER} | main model: {config.LLM_MODEL} | router model: {config.ROUTER_MODEL}\n")
    ok = step("Config (.env, API key, model name)", check_config)
    ok = ok and step("Package installed + client created", lambda: get_chat_model("main") and None)
    ok = ok and step("Main model answers", lambda: f"→ {get_chat_model('main').invoke('Say OK').content!r:.40}")
    ok = ok and step("Router model answers", lambda: f"→ {get_chat_model('router').invoke('Say OK').content!r:.40}")

    def tool_call():
        out = get_chat_model("main").bind_tools(tool_specs()).invoke("Where is my order NM1003? Use a tool.")
        if not out.tool_calls:
            raise LLMConfigError(f"Model answered without calling a tool. It may not support tool calling well. Reply: {out.content!r:.120}")
        return f"→ called {out.tool_calls[0]['name']}({out.tool_calls[0]['args']})"

    ok = ok and step("Tool calling works", tool_call)
    print("\nAll good! Restart the API and chat normally.\n" if ok else
          "\nFix the ❌ step above, then run this script again.\n")
