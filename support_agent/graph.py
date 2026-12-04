import re
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from support_agent.budget import RunBudget
from support_agent.checks import decide, needs_order, needs_policy, precheck
from support_agent.intents import Parsed, parse_message
from support_agent.llm import LLM
from support_agent.models import Decision, LookupResult, SentimentResult
from support_agent.templates import HANDOFF, render
from support_agent.tools import ROOT, ShopTools, ToolError, ToolUnavailable
from support_agent.trace import Trace

REVIEWS_PATH = ROOT / "data" / "reviews.sqlite"
STATE_TYPES = [
    ("support_agent.intents", "Parsed"), ("support_agent.models", "Decision"),
    ("support_agent.models", "SentimentResult"), ("support_agent.models", "LookupResult"),
]

# after these the next message is the customer's reply, so the request is remembered
COLLECTING = {"missing_order_id", "missing_email", "order_not_found"}
OWN_ORDER = re.compile(r"\b(my|our|mine)\b", re.IGNORECASE)
# only a plain yes confirms a return; anything longer is read as a new message
WORDS_OF_YES = r"(yes|yeah|yep|sure|ok|okay|please|please do|go ahead)"
YES = re.compile(rf"^\W*{WORDS_OF_YES}(\W+{WORDS_OF_YES})*\W*$", re.IGNORECASE)


class State(TypedDict, total=False):
    message: str
    previous: Parsed
    earlier: str
    earlier_routed: bool
    confirmed: bool
    text: str  # everything the customer said about this request
    parsed: Parsed
    sentiment: SentimentResult
    routed_by_llm: bool
    lookup: LookupResult
    decision: Decision
    refund_id: str
    ticket_id: str
    reply: str
    review: str


def _escalate_with(reason: str) -> dict:
    return {"decision": Decision(outcome="escalate", reason=reason)}


def build_graph(
    tools: ShopTools, trace: Trace, llm: LLM | None = None, budget: RunBudget | None = None, checkpointer=None,
):
    budget = budget or RunBudget()

    def pay(order_id: str, amount: Decimal, approved_by_human: bool = False) -> str | None:
        try:
            result = tools.issue_refund(order_id, amount, approved_by_human=approved_by_human)
        except ToolError as e:
            trace.note("failure", tool="issue_refund", error=str(e))
            return None
        trace.tool("issue_refund", {"order_id": order_id}, result.refund.refund_id)
        # one refund per order: an older refund of another amount must not be reported as this one
        if result.refund.amount != amount:
            trace.note("failure", tool="issue_refund", error="order already has a different refund")
            return None
        return result.refund.refund_id

    # create_escalation is never charged: it is the way out when a limit trips
    def within_budget(name: str, args: dict) -> bool:
        tripped = budget.charge_tool(name, args)
        if tripped:
            trace.note("budget", tripped=tripped)
        return tripped is None

    def read(state: State):
        p, before = parse_message(state["message"]), state.get("previous")
        routed = False
        if before:
            remembered = p.intents == {"unknown"}
            # a remembered LLM guess stays a guess, so it still cannot move money
            routed = remembered and state.get("earlier_routed", False)
            intents = before.intents if remembered else p.intents
            p = p.model_copy(update={
                "order_id": p.order_id or before.order_id,
                "email": p.email or before.email,
                # a confirmed return is a refund request for the same items
                "intents": {"refund"} if state.get("confirmed") else intents,
            })
        text = "\n".join(filter(None, [state.get("earlier"), state["message"]]))
        if not within_budget("classify_sentiment", {"text": state["message"]}):
            return {"parsed": p, "text": text, **_escalate_with("budget_exceeded")}
        try:
            sentiment = tools.classify_sentiment(state["message"])
        except ToolUnavailable as e:
            # without the angry check nothing may be answered or refunded automatically
            trace.note("failure", tool="classify_sentiment", error=str(e))
            return {"parsed": p, "text": text, **_escalate_with("service_unavailable")}
        trace.note("sentiment", label=sentiment.label, score=sentiment.score)
        early = precheck(p.intents, sentiment, p.injection, p.order_id, p.email)
        # the LLM is asked only when this is the one thing stopping the rules:
        # angry or injected messages cost no LLM call
        if llm and early and early.reason == "unknown_intent":
            p, routed = p.model_copy(update={"intents": {llm.route(state["message"])}}), True
        elif llm and early and early.reason == "missing_order_id" and not (
            before or p.email or OWN_ORDER.search(state["message"])
        ):
            # no sign of an actual order: it may be a general question that only sounds like a request
            if llm.route(state["message"]) == "policy":
                p = p.model_copy(update={"intents": {"policy"}})
        return {"parsed": p, "text": text, "sentiment": sentiment, "routed_by_llm": routed}

    def after_read(state: State) -> str:
        if "decision" in state:
            return "escalate"
        p = state["parsed"]
        early = precheck(p.intents, state["sentiment"], p.injection, p.order_id, p.email)
        return "lookup" if early is None and needs_order(p.intents) else "decide"

    def lookup(state: State):
        p = state["parsed"]
        if not within_budget("lookup_order", {"order_id": p.order_id, "email": p.email}):
            return _escalate_with("budget_exceeded")
        result = tools.lookup_order(p.order_id, p.email)
        trace.tool("lookup_order", {"order_id": p.order_id}, "found" if result.found else "not found")
        return {"lookup": result}

    def decide_node(state: State):
        p = state["parsed"]
        decision = decide(
            intents=p.intents, today=tools.today, message=state["text"], order_id=p.order_id,
            email=p.email, lookup=state.get("lookup"), sentiment=state["sentiment"], injection=p.injection,
        )
        # money never moves on an intent the LLM guessed
        if state["routed_by_llm"] and decision.reason == "refund_approved":
            decision = decision.model_copy(update={"outcome": "escalate", "reason": "refund_needs_review"})
        trace.note("decision", outcome=decision.outcome, reason=decision.reason)
        return {"decision": decision}

    def after_decide(state: State) -> str:
        decision = state["decision"]
        if decision.outcome == "escalate":
            return "escalate"
        if decision.reason == "refund_approved":
            return "refund"
        if decision.reason == "policy_question":
            return "policy"
        return "reply"

    def refund(state: State):
        order_id, amount = state["parsed"].order_id, state["decision"].refund_amount
        if not within_budget("issue_refund", {"order_id": order_id, "amount": amount}):
            return _escalate_with("budget_exceeded")
        refund_id = pay(order_id, amount)
        return {"refund_id": refund_id} if refund_id else _escalate_with("refund_failed")

    def policy(state: State):
        if not within_budget("search_policy", {"query": state["text"]}):
            return _escalate_with("budget_exceeded")
        passages = tools.search_policy(state["text"])
        trace.tool("search_policy", {"query": state["text"]}, f"{len(passages)} passages")
        answer = llm.draft(state["text"], passages) if llm else None
        if answer is None:
            return {"decision": Decision(outcome="escalate", reason="policy_question")}
        # "reply" already holds the order answer when the message asked both things
        return {"reply": "\n\n".join(filter(None, [state.get("reply"), answer]))}

    def after_lookup(state: State) -> str:
        return "escalate" if "decision" in state else "decide"

    def after_refund(state: State) -> str:
        return "escalate" if state["decision"].outcome == "escalate" else "reply"

    def after_policy(state: State) -> str:
        return "escalate" if state["decision"].outcome == "escalate" else END

    def after_reply(state: State) -> str:
        decision = state["decision"]
        asked_both = decision.outcome == "answer" and needs_policy(state["parsed"].intents)
        return "policy" if asked_both and decision.reason != "policy_question" else END

    def reply(state: State):
        return {"reply": render(state["decision"], refund_id=state.get("refund_id"))}

    def escalate(state: State):
        order_id, reason = state["parsed"].order_id, state["decision"].reason
        summary = state["text"]
        if budget.tripped:
            reason, summary = "budget_exceeded", f"{summary} [{budget.tripped}]"
        ticket = tools.create_escalation(summary=summary, reason=reason, order_id=order_id)
        trace.tool("create_escalation", {"reason": reason}, ticket.ticket_id)
        return {"ticket_id": ticket.ticket_id, "reply": "\n\n".join(filter(None, [state.get("reply"), HANDOFF]))}

    # kept apart from escalate: a resumed node runs again from the top and must not open a second ticket
    def human_gate(state: State):
        decision = state["decision"]
        answer = interrupt({
            "ticket_id": state["ticket_id"], "reason": decision.reason, "message": state["text"],
            "refund_amount": f"{decision.refund_amount:.2f}" if decision.refund_amount else None,
        })
        action = answer["action"]
        trace.note("human", action=action)
        if action == "edit":
            return {"review": "edited", "reply": answer["reply"]}
        if action == "reject" or decision.refund_amount is None:
            return {"review": "rejected"}
        refund_id = pay(state["parsed"].order_id, decision.refund_amount, approved_by_human=True)
        if refund_id is None:
            return {"review": "failed"}
        approved = decision.model_copy(update={"outcome": "answer", "reason": "refund_approved"})
        return {"review": "approved", "refund_id": refund_id, "reply": render(approved, refund_id=refund_id)}

    graph = StateGraph(State)
    for name, node in [
        ("read", read), ("lookup", lookup), ("decide", decide_node), ("refund", refund),
        ("policy", policy), ("reply", reply), ("escalate", escalate),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", after_read, ["lookup", "decide", "escalate"])
    graph.add_conditional_edges("lookup", after_lookup, ["decide", "escalate"])
    graph.add_conditional_edges("decide", after_decide, ["escalate", "refund", "policy", "reply"])
    graph.add_conditional_edges("refund", after_refund, ["reply", "escalate"])
    graph.add_conditional_edges("policy", after_policy, ["escalate", END])
    graph.add_conditional_edges("reply", after_reply, ["policy", END])
    if checkpointer:
        graph.add_node("human_gate", human_gate)
        graph.add_edge("escalate", "human_gate")
        graph.add_edge("human_gate", END)
    else:
        graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


def _config(thread_id: str) -> dict:
    # recursion_limit is the last safety net; the longest real path is 8 steps
    return {"recursion_limit": 12, "configurable": {"thread_id": thread_id}}


def run(
    message: str, tools: ShopTools, trace: Trace | None = None, llm: LLM | None = None,
    budget: RunBudget | None = None, checkpointer=None, previous: State | None = None,
) -> State:
    trace, budget = trace or Trace(message), budget or RunBudget()
    if llm:
        llm.budget, llm.trace = budget, trace  # one budget and trace per message
    graph = build_graph(tools, trace, llm, budget, checkpointer)
    inputs = {"message": message}
    if previous and "decision" in previous:
        reason = previous["decision"].reason
        confirmed = reason == "return_confirm" and bool(YES.match(message))
        if reason in COLLECTING or confirmed:
            inputs |= {
                "previous": previous["parsed"], "earlier": previous["text"], "confirmed": confirmed,
                "earlier_routed": previous.get("routed_by_llm", False),
            }
    return graph.invoke(inputs, config=_config(trace.run_id))


def open_reviews(path: Path = REVIEWS_PATH) -> SqliteSaver:
    # paused cases survive a restart; the terminal runner and the API share this file
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


def pending_reviews(tools: ShopTools, checkpointer) -> list[tuple[str, dict]]:
    graph = build_graph(tools, Trace("review"), checkpointer=checkpointer)
    threads = dict.fromkeys(c.config["configurable"]["thread_id"] for c in checkpointer.list(None))
    return [
        (thread_id, waiting.value)
        for thread_id in threads
        for task in graph.get_state(_config(thread_id)).tasks
        for waiting in task.interrupts
    ]


def resume(
    thread_id: str, action: str, tools: ShopTools, checkpointer, reply: str | None = None,
    trace: Trace | None = None,
) -> State:
    graph = build_graph(tools, trace or Trace("review"), checkpointer=checkpointer)
    waiting = [i for task in graph.get_state(_config(thread_id)).tasks for i in task.interrupts]
    if not waiting:
        raise ValueError(f"nothing is waiting for review under {thread_id}")
    if action not in {"approve", "edit", "reject"}:
        raise ValueError(f"unknown action {action}")
    if action == "edit" and not (reply and reply.strip()):
        raise ValueError("edit needs the reply text")
    if action == "approve" and waiting[0].value["refund_amount"] is None:
        raise ValueError("there is no refund to approve; use edit or reject")
    return graph.invoke(Command(resume={"action": action, "reply": reply}), config=_config(thread_id))
