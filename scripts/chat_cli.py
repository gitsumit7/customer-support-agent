"""Chat with the agent in the terminal, without the API or UI.
Run: python -m scripts.chat_cli --customer C001"""
import argparse
import uuid

from app.agent.graph import run_turn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer", default="C001", help="C001 | C002 | C003")
    args = parser.parse_args()
    session = str(uuid.uuid4())
    print(f"Chatting as {args.customer}. Type 'exit' to quit.\n")
    while True:
        msg = input("You: ").strip()
        if msg.lower() in ("exit", "quit"):
            break
        if not msg:
            continue
        res = run_turn(msg, args.customer, session)
        print(f"\nNova: {res['reply']}")
        tools = ", ".join(a["tool"] for a in res["actions"]) or "none"
        print(f"   [intent={res['intent']} | tools={tools} | escalated={res['escalated']} | {res['latency_ms']} ms]")
        if res.get("error"):
            print(f"   ⚠️  LIMITED MODE. LLM error: {res['error']}\n   Run: python -m scripts.check_llm")
        print()
