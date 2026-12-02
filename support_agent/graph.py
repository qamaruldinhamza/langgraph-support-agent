"""LangGraph wiring. Without an LLM, unknown intents and policy questions go to a person."""
from decimal import Decimal
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from support_agent.budget import RunBudget
from support_agent.checks import decide, needs_order, needs_policy, precheck
from support_agent.intents import Parsed, parse_message
from support_agent.llm import LLM
from support_agent.models import Decision, LookupResult, SentimentResult
from support_agent.templates import HANDOFF, render
from support_agent.tools import ShopTools, ToolError, ToolUnavailable
from support_agent.trace import Trace


class State(TypedDict, total=False):
    message: str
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
    """With a checkpointer, every escalation pauses at the human gate until resume() is called."""
    budget = budget or RunBudget()

    def pay(order_id: str, amount: Decimal, approved_by_human: bool = False) -> str | None:
        """Returns the refund id, or None if this amount was not refunded."""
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
        p = parse_message(state["message"])
        if not within_budget("classify_sentiment", {"text": state["message"]}):
            return {"parsed": p, **_escalate_with("budget_exceeded")}
        try:
            sentiment = tools.classify_sentiment(state["message"])
        except ToolUnavailable as e:
            # without the angry check nothing may be answered or refunded automatically
            trace.note("failure", tool="classify_sentiment", error=str(e))
            return {"parsed": p, **_escalate_with("service_unavailable")}
        trace.note("sentiment", label=sentiment.label, score=sentiment.score)
        early = precheck(p.intents, sentiment, p.injection, p.order_id, p.email)
        routed = False
        # only when "unknown" is the sole reason to escalate: angry or injected messages cost no LLM call
        if llm and early and early.reason == "unknown_intent":
            intent = llm.route(state["message"])
            p, routed = p.model_copy(update={"intents": {intent}}), True
        return {"parsed": p, "sentiment": sentiment, "routed_by_llm": routed}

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
            intents=p.intents, today=tools.today, message=state["message"], order_id=p.order_id,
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
        if not within_budget("search_policy", {"query": state["message"]}):
            return _escalate_with("budget_exceeded")
        passages = tools.search_policy(state["message"])
        trace.tool("search_policy", {"query": state["message"]}, f"{len(passages)} passages")
        answer = llm.draft(state["message"], passages) if llm else None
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
        summary = state["message"]
        if budget.tripped:
            reason, summary = "budget_exceeded", f"{summary} [{budget.tripped}]"
        ticket = tools.create_escalation(summary=summary, reason=reason, order_id=order_id)
        trace.tool("create_escalation", {"reason": reason}, ticket.ticket_id)
        return {"ticket_id": ticket.ticket_id, "reply": "\n\n".join(filter(None, [state.get("reply"), HANDOFF]))}

    # kept apart from escalate: a resumed node runs again from the top and must not open a second ticket
    def human_gate(state: State):
        decision = state["decision"]
        answer = interrupt({
            "ticket_id": state["ticket_id"], "reason": decision.reason, "message": state["message"],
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
    budget: RunBudget | None = None, checkpointer=None,
) -> State:
    """A paused case has "__interrupt__" in the result; its thread id is trace.run_id."""
    trace, budget = trace or Trace(message), budget or RunBudget()
    if llm:
        llm.budget, llm.trace = budget, trace  # one budget and trace per message
    graph = build_graph(tools, trace, llm, budget, checkpointer)
    return graph.invoke({"message": message}, config=_config(trace.run_id))


def resume(
    thread_id: str, action: str, tools: ShopTools, checkpointer, reply: str | None = None,
    trace: Trace | None = None,
) -> State:
    """A person's decision on a paused case: approve (pay the refund), edit (send their text) or reject."""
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
