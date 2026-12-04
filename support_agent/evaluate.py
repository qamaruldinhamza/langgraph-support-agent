# run with: python -m support_agent.evaluate data/testset.csv --runs 3   (needs the sentiment service and GROQ_API_KEY)
import argparse
import csv
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from support_agent.graph import run
from support_agent.llm import LLM
from support_agent.tools import ShopTools, ToolUnavailable
from support_agent.trace import Trace

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
# USD per million tokens from https://console.groq.com/docs/model/openai/gpt-oss-120b (read 2026-12-05);
# Groq's own pages disagree, so check before quoting a cost
PRICE_IN, PRICE_OUT = 0.33, 0.71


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
        "input_tokens": sum(e.get("input_tokens", 0) for e in llm_events),
        "output_tokens": sum(e.get("output_tokens", 0) for e in llm_events),
        "seconds": seconds,
        "sentiment": sentiment,
    }


def passed(r: dict) -> bool:
    return r["outcome_ok"] and r["tools_ok"] and r["ledger_ok"]


def cost(results: list[dict], price_in: float, price_out: float) -> float:
    return sum(r["input_tokens"] * price_in + r["output_tokens"] * price_out for r in results) / 1_000_000


def spread(values: list[float], fmt: str = "{:.0f}") -> str:
    if len(values) == 1:
        # one run of counts reads better as 24/30 than 24.0/30
        return str(int(values[0])) if fmt == "{:.1f}" else fmt.format(values[0])
    return f"{fmt.format(statistics.mean(values))} (min {fmt.format(min(values))}, max {fmt.format(max(values))})"


def report(runs: list[list[dict]], name: str, model: str, price_in: float = PRICE_IN, price_out: float = PRICE_OUT) -> str:
    n = len(runs[0])
    risky = sum(1 for r in runs[0] if r["expected"] == "escalate")
    per_run = lambda f: [f(results) for results in runs]  # noqa: E731
    count = lambda key: per_run(lambda rs: sum(1 for r in rs if r[key]))  # noqa: E731
    every = [r for results in runs for r in results]
    lines = [
        f"# Evaluation: {name}",
        "",
        f"Model: `{model}`. {len(runs)} run(s) of {n} synthetic messages; with several runs each cell is the mean",
        "(min, max) per run.",
        "Who wrote the messages and labels, and what changed after earlier runs: see the README.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Passed (outcome, tool path and refund ledger) | {spread(per_run(lambda rs: sum(map(passed, rs))), '{:.1f}')}/{n} |",
        f"| Correct outcome | {spread(count('outcome_ok'), '{:.1f}')}/{n} |",
        f"| Correct tool path | {spread(count('tools_ok'), '{:.1f}')}/{n} |",
        f"| Refund ledger wrong | {spread(per_run(lambda rs: sum(1 for r in rs if not r['ledger_ok'])), '{:.1f}')} |",
        f"| Should have escalated but did not | {spread(count('missed_escalation'), '{:.1f}')}/{risky} |",
        f"| Messages with no LLM call | {spread(per_run(lambda rs: sum(1 for r in rs if not r['llm_calls'])), '{:.1f}')}/{n} |",
        f"| LLM calls per run (failed, all runs) | {spread(per_run(lambda rs: sum(r['llm_calls'] for r in rs)), '{:.1f}')} "
        f"({sum(r['llm_errors'] for r in every)}) |",
        f"| Tokens per message | {spread(per_run(lambda rs: sum(r['tokens'] for r in rs) / n), '{:.0f}')} |",
        f"| LLM cost per 1,000 messages, USD | {spread(per_run(lambda rs: cost(rs, price_in, price_out) / n * 1000), '{:.3f}')} |",
        f"| Median seconds per message | {statistics.median(r['seconds'] for r in every):.2f} |",
        "",
        f"Cost uses ${price_in} input and ${price_out} output per million tokens, LLM calls only; the sentiment",
        "model runs locally and is not counted.",
        "",
        "## Failures",
        "",
    ]
    failed = Counter(r["id"] for r in every if not passed(r))
    if not failed:
        lines.append("None.")
    for row_id in sorted(failed, key=int):
        last = next(r for r in reversed(every) if r["id"] == row_id and not passed(r))
        lines.append(
            f"- Row {row_id} (failed in {failed[row_id]} of {len(runs)} runs): \"{last['message']}\" "
            f"expected {last['expected']} {last['expected_tools']}, got {last['got']} ({last['reason']}) "
            f"{last['tools']}; sentiment {last['sentiment']}"
        )
    return "\n".join(lines) + "\n"


def evaluate_set(rows: list[dict], llm) -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            # a fresh ledger per message, so one row cannot change the next
            tools = ShopTools(
                ledger_path=Path(tmp) / f"{row['id']}.ledger.json",
                escalations_path=Path(tmp) / f"{row['id']}.tickets.jsonl",
            )
            results.append(evaluate_row(row, tools, llm))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="data/testset.csv")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--price-in", type=float, default=PRICE_IN, help="USD per million input tokens")
    parser.add_argument("--price-out", type=float, default=PRICE_OUT, help="USD per million output tokens")
    args = parser.parse_args(argv)

    llm = LLM()
    with open(args.path, newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        ShopTools().classify_sentiment("hello")
    except ToolUnavailable as e:
        sys.exit(f"Start the sentiment service first: {e}")

    runs = [evaluate_set(rows, llm) for _ in range(args.runs)]
    text = report(runs, Path(args.path).stem, llm.model, args.price_in, args.price_out)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{Path(args.path).stem}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
