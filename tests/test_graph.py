import pytest

from support_agent.graph import run
from support_agent.models import SentimentResult
from support_agent.templates import HANDOFF
from support_agent.tools import ShopTools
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
    assert first["refund_id"] in second["reply"]
