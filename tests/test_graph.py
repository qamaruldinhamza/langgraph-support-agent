import httpx
import pytest

from support_agent.budget import RunBudget
from support_agent.graph import run
from support_agent.models import SentimentResult
from support_agent.templates import HANDOFF
from support_agent.tools import ShopTools, ToolError
from support_agent.trace import Trace
from tests.test_checks import CASES, LABELS

ANSWER = "You can return items within 30 days."
UNKNOWN = "Hmm, about that thing from before"
LAMP = "I'd like my cash for the desk lamp T-1005 grace.whitfield@example.com"


class FakeLLM:
    def __init__(self, intent="unknown", answer=ANSWER):
        self.intent, self.answer, self.calls = intent, answer, []

    def route(self, message):
        self.calls.append("route")
        return self.intent

    def draft(self, message, passages):
        self.calls.append("draft")
        return self.answer


class FakeTools(ShopTools):
    def __init__(self, tmp_path, sentiment=None):
        super().__init__(ledger_path=tmp_path / "l.json", escalations_path=tmp_path / "e.jsonl")
        self.sentiment = sentiment or SentimentResult(label="neutral", score=0.9)

    def classify_sentiment(self, text):
        return self.sentiment


@pytest.mark.parametrize("row_id", range(1, 31))
def test_graph_outcome_and_tool_path_match_labels(tmp_path, row_id):
    label = LABELS[row_id]
    tools = FakeTools(tmp_path, CASES[row_id].get("sentiment"))
    trace = Trace(label["message"])
    llm = FakeLLM()
    state = run(label["message"], tools, trace, llm)

    assert state["reply"]
    assert state["decision"].outcome == label["expected_outcome"]
    expected = [t for t in label["expected_tools"].split(";") if t != "none"]
    assert trace.tool_names() == expected
    assert llm.calls == (["draft"] if "search_policy" in expected else [])
    assert len(tools.ledger()) == (1 if "issue_refund" in expected else 0)
    if label["expected_outcome"] == "escalate":
        assert state["reply"] == HANDOFF and state["ticket_id"]


def test_without_an_llm_a_policy_question_goes_to_a_person(tmp_path):
    state = run(LABELS[14]["message"], FakeTools(tmp_path))
    assert state["reply"] == HANDOFF and state["ticket_id"]


def test_failed_draft_keeps_the_order_answer_and_opens_a_ticket(tmp_path):
    state = run(LABELS[20]["message"], FakeTools(tmp_path), llm=FakeLLM(answer=None))
    assert "T-1002" in state["reply"] and state["reply"].endswith(HANDOFF) and state["ticket_id"]


def test_unknown_message_is_routed_by_the_llm(tmp_path):
    llm = FakeLLM(intent="thanks")
    state = run(UNKNOWN, FakeTools(tmp_path), llm=llm)
    assert llm.calls == ["route"] and state["decision"].reason == "thanks"


def test_angry_unknown_message_costs_no_llm_call(tmp_path):
    llm = FakeLLM(intent="thanks")
    angry = SentimentResult(label="negative", score=0.99)
    state = run(UNKNOWN, FakeTools(tmp_path, angry), llm=llm)
    assert llm.calls == [] and state["decision"].reason == "angry_customer"


def test_refund_intent_guessed_by_the_llm_moves_no_money(tmp_path):
    tools = FakeTools(tmp_path)
    state = run(LAMP, tools, llm=FakeLLM(intent="refund"))
    assert state["decision"].reason == "refund_needs_review" and state["ticket_id"]
    assert tools.ledger() == []


def test_same_refund_request_twice_pays_once(tmp_path):
    tools = FakeTools(tmp_path)
    first = run(LABELS[7]["message"], tools)
    second = run(LABELS[7]["message"], tools)
    assert first["refund_id"] == second["refund_id"]
    assert len(tools.ledger()) == 1
    assert first["refund_id"] in second["reply"] and "$50.00 " in second["reply"]


def test_sentiment_service_down_escalates_and_pays_nothing(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused")

    tools = ShopTools(
        ledger_path=tmp_path / "l.json", escalations_path=tmp_path / "e.jsonl",
        http=httpx.Client(transport=httpx.MockTransport(refuse)),
    )
    state = run(LABELS[7]["message"], tools)
    assert state["decision"].reason == "service_unavailable"
    assert state["reply"] == HANDOFF and state["ticket_id"] and tools.ledger() == []


def test_a_repeated_identical_call_stops_the_run(tmp_path):
    tools, budget, trace = FakeTools(tmp_path), RunBudget(), Trace("loop")
    # the graph has no cycle, so the loop is forced: this lookup already happened once
    budget.charge_tool("lookup_order", {"order_id": "T-1005", "email": "grace.whitfield@example.com"})
    state = run(LABELS[7]["message"], tools, trace, budget=budget)
    assert state["reply"] == HANDOFF and tools.ledger() == []
    assert trace.tool_names() == ["create_escalation"]
    assert "loop: lookup_order" in (tmp_path / "e.jsonl").read_text()


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_tool_budget_trips_before_money_moves(tmp_path, limit):
    tools = FakeTools(tmp_path)
    state = run(LABELS[7]["message"], tools, budget=RunBudget(max_tool_calls=limit))
    assert state["decision"].outcome == "escalate" and state["ticket_id"] and tools.ledger() == []
    assert "budget" in (tmp_path / "e.jsonl").read_text()


def test_refused_refund_goes_to_a_person(tmp_path):
    class Refusing(FakeTools):
        def issue_refund(self, order_id, amount, approved_by_human=False):
            raise ToolError("already refunded")

    state = run(LABELS[7]["message"], Refusing(tmp_path))
    assert state["decision"].reason == "refund_failed" and state["reply"] == HANDOFF


def test_details_given_one_at_a_time_complete_the_request(tmp_path):
    tools, llm, state = FakeTools(tmp_path), FakeLLM(), None
    reasons = []
    for message in ["need to file a refund", "T-1004", "omar.haddad@example.com"]:
        state = run(message, tools, llm=llm, previous=state)
        reasons.append(state["decision"].reason)
    assert reasons == ["missing_order_id", "missing_email", "outside_window"]
    assert llm.calls == ["route"]  # only the first message gave no sign of an actual order


def test_a_corrected_email_replaces_the_wrong_one(tmp_path):
    tools = FakeTools(tmp_path)
    first = run("Where is my order T-1001? wrong@example.com", tools)
    second = run("maya.ortiz@example.com", tools, previous=first)
    assert first["decision"].reason == "order_not_found" and second["decision"].reason == "order_status"


def test_a_finished_request_is_not_remembered(tmp_path):
    tools = FakeTools(tmp_path)
    done = run(LABELS[1]["message"], tools)
    after = run("omar.haddad@example.com", tools, previous=done)
    assert after["decision"].reason == "unknown_intent"


@pytest.mark.parametrize("message", ["What does express delivery cost?",
                                     "If something was bought on clearance, am I allowed to send it back?"])
def test_a_general_question_that_sounds_like_a_request_is_answered(tmp_path, message):
    llm = FakeLLM(intent="policy")
    state = run(message, FakeTools(tmp_path), llm=llm)
    assert state["decision"].reason == "policy_question" and llm.calls == ["route", "draft"]


def test_the_llm_cannot_turn_a_request_into_anything_but_a_policy_question(tmp_path):
    state = run("need to file a refund", FakeTools(tmp_path), llm=FakeLLM(intent="thanks"))
    assert state["decision"].reason == "missing_order_id"


def test_a_refund_guessed_by_the_llm_is_not_paid_in_a_later_message_either(tmp_path):
    tools, llm = FakeTools(tmp_path), FakeLLM(intent="refund")
    first = run("I'd like my cash for the desk lamp", tools, llm=llm)
    second = run("T-1005 grace.whitfield@example.com", tools, llm=llm, previous=first)
    assert first["decision"].reason == "missing_order_id"
    assert second["decision"].reason == "refund_needs_review" and tools.ledger() == []


@pytest.mark.parametrize("reply, refunds", [("yes", 1), ("Yes please, go ahead!", 1), ("no thanks", 0),
                                            ("yes but I want a different colour", 0)])
def test_only_a_plain_yes_confirms_a_return(tmp_path, reply, refunds):
    tools = FakeTools(tmp_path)
    asked = run(LABELS[5]["message"], tools)
    after = run(reply, tools, previous=asked)
    assert asked["decision"].reason == "return_confirm"
    assert len(tools.ledger()) == refunds
    if refunds:
        assert after["decision"].reason == "refund_approved" and "$34.00" in after["reply"]


def test_yes_without_a_question_confirms_nothing(tmp_path):
    tools = FakeTools(tmp_path)
    after = run("yes", tools, previous=run(LABELS[1]["message"], tools))
    assert after["decision"].reason == "unknown_intent" and tools.ledger() == []


def test_approved_refund_waits_for_the_returned_item(tmp_path):
    tools = FakeTools(tmp_path)
    run(LABELS[7]["message"], tools)
    assert [r.status for r in tools.awaiting_returns()] == ["awaiting_return"]
