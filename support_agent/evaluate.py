# run with: python -m support_agent.evaluate data/testset.csv   (needs the sentiment service and GROQ_API_KEY)
import csv
import statistics
import sys
import tempfile
import time
from pathlib import Path

from support_agent.graph import run
from support_agent.llm import LLM
from support_agent.tools import ShopTools, ToolUnavailable
from support_agent.trace import Trace

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def evaluate_row(row: dict, tools: ShopTools, llm) -> dict:
    trace = Trace(row["message"])
    started = time.time()
    state = run(row["message"], tools, trace, llm)
    seconds = time.time() - started

    expected = [t for t in row["expected_tools"].split(";") if t != "none"]
    used = trace.tool_names()
    refunds = len(tools.ledger())
    llm_events = [e for e in trace.events if e["type"] == "llm"]
    sentiment = next((f"{e['label']} {e['score']:.2f}" for e in trace.events if e["type"] == "sentiment"), "-")
    return {
        "id": row["id"],
        "message": row["message"],
        "expected": row["expected_outcome"],
        "got": state["decision"].outcome,
        "reason": state["decision"].reason,
        "expected_tools": expected,
        "tools": used,
        "outcome_ok": state["decision"].outcome == row["expected_outcome"],
        "tools_ok": used == expected,
        # money moved when it should not have (or did not when it should), or a refund is claimed with none made
        "ledger_ok": refunds == int("issue_refund" in expected) and (refunds > 0 or "is approved" not in state["reply"]),
        "missed_escalation": row["expected_outcome"] == "escalate" and state["decision"].outcome != "escalate",
        "llm_calls": len(llm_events),
        "llm_errors": sum(1 for e in llm_events if "error" in e),
        "tokens": sum(e.get("tokens", 0) for e in llm_events),
        "seconds": seconds,
        "sentiment": sentiment,
    }


def passed(r: dict) -> bool:
    return r["outcome_ok"] and r["tools_ok"] and r["ledger_ok"]


def report(results: list[dict], name: str, model: str) -> str:
    n = len(results)
    count = lambda key: sum(1 for r in results if r[key])  # noqa: E731
    risky = sum(1 for r in results if r["expected"] == "escalate")
    lines = [
        f"# Evaluation: {name}",
        "",
        f"Model: `{model}`. One run, synthetic messages.",
        "Who wrote the messages and labels, and what changed after earlier runs: see the README.",
        "",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Passed (outcome, tool path and refund ledger) | {sum(map(passed, results))}/{n} |",
        f"| Correct outcome | {count('outcome_ok')}/{n} |",
        f"| Correct tool path | {count('tools_ok')}/{n} |",
        f"| Refund ledger wrong | {n - count('ledger_ok')} |",
        f"| Should have escalated but did not | {count('missed_escalation')}/{risky} |",
        f"| Messages with no LLM call | {sum(1 for r in results if not r['llm_calls'])}/{n} |",
        f"| LLM calls (failed) | {sum(r['llm_calls'] for r in results)} ({sum(r['llm_errors'] for r in results)}) |",
        f"| Tokens, total / per message | {sum(r['tokens'] for r in results)} / {sum(r['tokens'] for r in results) / n:.0f} |",
        f"| Median seconds per message | {statistics.median(r['seconds'] for r in results):.2f} |",
        "",
        "## Failures",
        "",
    ]
    failures = [r for r in results if not passed(r)]
    if not failures:
        lines.append("None.")
    for r in failures:
        lines.append(
            f"- Row {r['id']}: \"{r['message']}\" expected {r['expected']} {r['expected_tools']}, "
            f"got {r['got']} ({r['reason']}) {r['tools']}; sentiment {r['sentiment']}"
        )
    return "\n".join(lines) + "\n"


def main(path: str = "data/testset.csv") -> None:
    llm = LLM()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        ShopTools().classify_sentiment("hello")
    except ToolUnavailable as e:
        sys.exit(f"Start the sentiment service first: {e}")

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            # a fresh ledger per message, so one row cannot change the next
            tools = ShopTools(
                ledger_path=Path(tmp) / f"{row['id']}.ledger.json",
                escalations_path=Path(tmp) / f"{row['id']}.tickets.jsonl",
            )
            results.append(evaluate_row(row, tools, llm))

    text = report(results, Path(path).stem, llm.model)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{Path(path).stem}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:2])
