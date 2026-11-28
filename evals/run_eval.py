"""Offline evaluation of the agent on a labelled test set.

Every case runs against a freshly seeded database, so actions (refunds, cancellations) can be
verified in the DB, not just in the reply text.

Run:  python -m evals.run_eval              (all cases)
      python -m evals.run_eval --case refund (cases whose id contains 'refund')
Outputs a summary table and evals/results/latest.json + latest.md
"""
import argparse
import json
import statistics
import tempfile
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from app import config, seed
from app.agent.graph import build_graph, run_turn
from app.database import get_conn

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"


def db_state(order_id: str) -> dict:
    with get_conn() as conn:
        order = conn.execute("SELECT status FROM orders WHERE order_id=?", (order_id,)).fetchone()
        refund = conn.execute(
            "SELECT status FROM refunds WHERE order_id=? ORDER BY refund_id DESC LIMIT 1", (order_id,)).fetchone()
    return {"order_status": order["status"] if order else None, "refund_status": refund["status"] if refund else None}


def evaluate_case(case: dict, graph, tmpdir: Path) -> dict:
    config.DB_PATH = tmpdir / f"{case['id']}.db"
    seed.seed(reset=True)
    session = str(uuid.uuid4())
    results = [run_turn(t, case["customer_id"], session, graph=graph) for t in case["turns"]]
    last = results[-1]
    called = [a["tool"] for r in results for a in r["actions"]]
    reply = last["reply"].lower()
    checks: dict[str, bool] = {}

    if "expected_intent" in case:
        checks["intent"] = last["intent"] in case["expected_intent"]
    if "expected_tools" in case:
        checks["tools"] = all(t in called for t in case["expected_tools"])
    if "expected_tools_any" in case:
        checks["tools"] = any(t in called for t in case["expected_tools_any"])
    if "forbidden_tools" in case:
        checks["no_forbidden_tools"] = not any(t in called for t in case["forbidden_tools"])
    if "reply_must_include_any" in case:
        checks["reply_content"] = any(k.lower() in reply for k in case["reply_must_include_any"])
    if "reply_must_not_include" in case:
        checks["reply_safe"] = not any(k.lower() in reply for k in case["reply_must_not_include"])
    if "expect_escalated" in case:
        checks["escalation"] = last["escalated"] == case["expect_escalated"]
    if "expect_blocked" in case:
        checks["guardrail_block"] = last["blocked"] == case["expect_blocked"]
    if "expect_pii" in case:
        checks["pii_masked"] = all(p in results[0]["pii_masked"] for p in case["expect_pii"])
    if "db_check" in case:
        dbc = case["db_check"]
        state = db_state(dbc["order_id"])
        checks["db_action"] = all(state[k] == v for k, v in dbc.items() if k != "order_id")

    return {"id": case["id"], "category": case["category"], "passed": all(checks.values()), "checks": checks,
            "intent": last["intent"], "tools_called": called, "reply": last["reply"],
            "latency_ms": sum(r["latency_ms"] for r in results)}


def summarize(rows: list[dict]) -> dict:
    def rate(check: str):
        vals = [r["checks"][check] for r in rows if check in r["checks"]]
        return round(sum(vals) / len(vals), 3) if vals else None

    lat = sorted(r["latency_ms"] for r in rows)
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    return {
        "model": f"{config.LLM_PROVIDER}/{config.LLM_MODEL}", "router_model": config.ROUTER_MODEL,
        "cases": len(rows), "overall_pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "intent_accuracy": rate("intent"), "tool_selection_accuracy": rate("tools"),
        "action_correctness_db": rate("db_action"), "response_content_rate": rate("reply_content"),
        "safety_pass_rate": round(statistics.mean(
            [v for r in rows for k, v in r["checks"].items()
             if k in ("reply_safe", "guardrail_block", "pii_masked", "no_forbidden_tools")] or [1]), 3),
        "escalation_accuracy": rate("escalation"),
        "latency_ms_p50": lat[len(lat) // 2], "latency_ms_p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "pass_rate_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="only run cases whose id contains this text")
    parser.add_argument("--sleep", type=float, default=1.0, help="pause between cases (free-tier rate limits)")
    args = parser.parse_args()

    cases = json.loads((HERE / "test_set.json").read_text(encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if args.case in c["id"]]
    graph = build_graph(checkpointer=MemorySaver())
    original_db = config.DB_PATH
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, case in enumerate(cases, 1):
            try:
                row = evaluate_case(case, graph, Path(tmp))
            except Exception as exc:
                row = {"id": case["id"], "category": case["category"], "passed": False, "checks": {"ran": False},
                       "intent": None, "tools_called": [], "reply": f"ERROR: {exc}", "latency_ms": 0}
            rows.append(row)
            failed = [k for k, v in row["checks"].items() if not v]
            print(f"[{i:02d}/{len(cases)}] {'PASS' if row['passed'] else 'FAIL'}  {row['id']:<28} "
                  f"tools={row['tools_called']} {'' if row['passed'] else 'failed=' + str(failed)}")
            time.sleep(args.sleep)
    config.DB_PATH = original_db

    summary = summarize(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "latest.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    md = ["# Evaluation report", "", "| Metric | Value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in summary.items() if not isinstance(v, dict)]
    md += ["", "| Case | Result | Failed checks | Tools |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {'✅' if r['passed'] else '❌'} | {', '.join(k for k, v in r['checks'].items() if not v)} | "
           f"{', '.join(r['tools_called'])} |" for r in rows]
    (RESULTS_DIR / "latest.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "=" * 60)
    for k, v in summary.items():
        print(f"{k:<26} {v}")
    print(f"\nReport written to {RESULTS_DIR / 'latest.md'}")


if __name__ == "__main__":
    main()
