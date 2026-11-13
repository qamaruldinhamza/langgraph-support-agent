"""LangGraph wiring. Without an LLM, unknown intents and policy questions go to a person."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from support_agent.budget import RunBudget
from support_agent.checks import decide, needs_order, needs_policy, precheck
from support_agent.intents import Parsed, parse_message
from support_agent.llm import LLM
from support_agent.models import Decision, LookupResult, SentimentResult
from support_agent.templates import HANDOFF, render
from support_agent.tools import ShopTools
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


def build_graph(tools: ShopTools, trace: Trace, llm: LLM | None = None):
    def read(state: State):
        sentiment = tools.classify_sentiment(state["message"])
        trace.note("sentiment", label=sentiment.label, score=sentiment.score)
        p = parse_message(state["message"])
        early = precheck(p.intents, sentiment, p.injection, p.order_id, p.email)
        routed = False
        # only when "unknown" is the sole reason to escalate: angry or injected messages cost no LLM call
        if llm and early and early.reason == "unknown_intent":
            intent = llm.route(state["message"])
            p, routed = p.model_copy(update={"intents": {intent}}), True
        return {"parsed": p, "sentiment": sentiment, "routed_by_llm": routed}

    def after_read(state: State) -> str:
        p = state["parsed"]
        early = precheck(p.intents, state["sentiment"], p.injection, p.order_id, p.email)
        return "lookup" if early is None and needs_order(p.intents) else "decide"

    def lookup(state: State):
        p = state["parsed"]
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
        order_id = state["parsed"].order_id
        result = tools.issue_refund(order_id, state["decision"].refund_amount)
        trace.tool("issue_refund", {"order_id": order_id}, result.refund.refund_id)
        return {"refund_id": result.refund.refund_id}

    def policy(state: State):
        passages = tools.search_policy(state["message"])
        trace.tool("search_policy", {"query": state["message"]}, f"{len(passages)} passages")
        answer = llm.draft(state["message"], passages) if llm else None
        if answer is None:
            return {"decision": Decision(outcome="escalate", reason="policy_question")}
        # "reply" already holds the order answer when the message asked both things
        return {"reply": "\n\n".join(filter(None, [state.get("reply"), answer]))}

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
        ticket = tools.create_escalation(summary=state["message"], reason=reason, order_id=order_id)
        trace.tool("create_escalation", {"reason": reason}, ticket.ticket_id)
        return {"ticket_id": ticket.ticket_id, "reply": "\n\n".join(filter(None, [state.get("reply"), HANDOFF]))}

    graph = StateGraph(State)
    for name, node in [
        ("read", read), ("lookup", lookup), ("decide", decide_node), ("refund", refund),
        ("policy", policy), ("reply", reply), ("escalate", escalate),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", after_read, ["lookup", "decide"])
    graph.add_edge("lookup", "decide")
    graph.add_conditional_edges("decide", after_decide, ["escalate", "refund", "policy", "reply"])
    graph.add_edge("refund", "reply")
    graph.add_conditional_edges("policy", after_policy, ["escalate", END])
    graph.add_conditional_edges("reply", after_reply, ["policy", END])
    graph.add_edge("escalate", END)
    return graph.compile()


def run(message: str, tools: ShopTools, trace: Trace | None = None, llm: LLM | None = None) -> State:
    trace = trace or Trace(message)
    if llm:
        llm.budget, llm.trace = RunBudget(), trace  # one budget and trace per message
    return build_graph(tools, trace, llm).invoke({"message": message})
