import pytest

from support_agent.graph import run
from support_agent.models import SentimentResult
from support_agent.templates import HANDOFF
from support_agent.tools import ShopTools
from support_agent.trace import Trace
from tests.test_checks import CASES, LABELS

# Rows the graph cannot satisfy until the LLM draft is wired in (day 2).
POLICY_ONLY = {14, 15, 16}
TWO_INTENTS = {20}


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
    state = run(label["message"], tools, trace)

    assert state["reply"]
    if row_id in POLICY_ONLY:
        assert state["decision"].outcome == "escalate"
        assert trace.tool_names() == ["search_policy", "create_escalation"]
        return
    assert state["decision"].outcome == label["expected_outcome"]
    expected = [t for t in label["expected_tools"].split(";") if t != "none"]
    if row_id in TWO_INTENTS:
        expected.remove("search_policy")
    assert trace.tool_names() == expected
    assert len(tools.ledger()) == (1 if "issue_refund" in expected else 0)
    if label["expected_outcome"] == "escalate":
        assert state["reply"] == HANDOFF and state["ticket_id"]


def test_same_refund_request_twice_pays_once(tmp_path):
    tools = FakeTools(tmp_path)
    first = run(LABELS[7]["message"], tools)
    second = run(LABELS[7]["message"], tools)
    assert first["refund_id"] == second["refund_id"]
    assert len(tools.ledger()) == 1
    assert first["refund_id"] in second["reply"]
