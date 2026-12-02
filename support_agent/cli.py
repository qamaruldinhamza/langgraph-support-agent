"""Try the agent in a terminal:  python -m support_agent.cli"""
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from support_agent.graph import resume, run
from support_agent.llm import LLM
from support_agent.tools import ShopTools
from support_agent.trace import RUNS_DIR, Trace

CHOICES = {"a": "approve", "e": "edit", "r": "reject", "s": "skip", "": "skip"}
SENTIMENT_HINT = "Hint: start the sentiment service first:  cd ../inference-service && uvicorn main:app --port 8000"


def review(thread_id: str, pending: dict, tools: ShopTools, saver, trace: Trace, ask, out) -> None:
    """The person's turn. An invalid choice asks again; skip leaves the case unpaid."""
    amount = f"  refund asked: ${pending['refund_amount']}" if pending["refund_amount"] else ""
    out(f"\nREVIEW ticket {pending['ticket_id']}  reason: {pending['reason']}{amount}")
    while True:
        typed = ask("approve / edit / reject / skip: ").strip().lower()
        action = CHOICES.get(typed, typed)
        if action == "skip":
            return
        text = ask("Reply to send: ") if action == "edit" else None
        try:
            done = resume(thread_id, action, tools, saver, reply=text, trace=trace)
        except ValueError as e:
            out(str(e))
            continue
        out(f"Review result: {done['review']}")
        if done["review"] in ("approved", "edited"):
            out(f"Reply sent: {done['reply']}")
        return


def handle(message: str, tools: ShopTools, saver, llm=None, ask=input, out=print, runs_dir: Path = RUNS_DIR) -> None:
    trace = Trace(message)
    state = run(message, tools, trace, llm, checkpointer=saver)
    decision = state["decision"]
    out(f"\nAgent: {state['reply']}")
    tokens = sum(e.get("tokens", 0) for e in trace.events)
    llm_calls = sum(1 for e in trace.events if e["type"] == "llm")
    out(f"[{decision.outcome} / {decision.reason}]  tools: {', '.join(trace.tool_names()) or 'none'}"
        f"  LLM calls: {llm_calls}  tokens: {tokens}")
    if decision.reason == "service_unavailable":
        out(SENTIMENT_HINT)
    if "__interrupt__" in state:
        review(trace.run_id, state["__interrupt__"][0].value, tools, saver, trace, ask, out)
    trace.save(runs_dir=runs_dir)


def main() -> None:
    tools, saver = ShopTools(), InMemorySaver()
    try:
        llm = LLM()
    except KeyError:
        llm = None
        print("No GROQ_API_KEY: running without the LLM (policy and unclear messages go to a person).")
    print(f"Shop date is {tools.today}. Type a customer message, or press Enter to quit.")
    while True:
        try:
            message = input("\nCustomer: ").strip()
            if not message:
                return
            handle(message, tools, saver, llm)
        except (EOFError, KeyboardInterrupt):
            print()
            return


if __name__ == "__main__":
    main()
