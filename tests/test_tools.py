import json
from decimal import Decimal

import httpx
import pytest

from support_agent.tools import NOT_FOUND_MESSAGE, ShopTools, ToolError, ToolUnavailable


@pytest.fixture
def tools(tmp_path):
    return ShopTools(ledger_path=tmp_path / "ledger.json", escalations_path=tmp_path / "esc.jsonl")


def test_lookup_ok(tools):
    r = tools.lookup_order("T-1001", "maya.ortiz@example.com")
    assert r.found and r.order.order_id == "T-1001"


def test_lookup_email_is_case_and_space_insensitive(tools):
    assert tools.lookup_order("t-1001", "  Maya.Ortiz@Example.com ").found


def test_wrong_email_and_missing_order_give_identical_reply(tools):
    wrong_email = tools.lookup_order("T-1005", "someone.else@example.com")
    missing = tools.lookup_order("T-9999", "test@example.com")
    assert not wrong_email.found and not missing.found
    assert wrong_email.model_dump() == missing.model_dump()
    assert wrong_email.message == NOT_FOUND_MESSAGE
    assert wrong_email.order is None


def test_refund_creates_one_record_with_unique_id(tools):
    r = tools.issue_refund("T-1005", Decimal("50.00"))
    assert not r.already_existed and r.refund.refund_id == "R-0001"
    assert len(tools.ledger()) == 1


def test_double_refund_request_creates_one_refund(tools):
    first = tools.issue_refund("T-1005", Decimal("50.00"))
    second = tools.issue_refund("T-1005", Decimal("50.00"))
    assert second.already_existed
    assert second.refund.refund_id == first.refund.refund_id
    assert len(tools.ledger()) == 1


def test_different_orders_get_different_ids(tools):
    a = tools.issue_refund("T-1005", Decimal("50.00"))
    b = tools.issue_refund("T-1001", Decimal("34.00"))
    assert {a.refund.refund_id, b.refund.refund_id} == {"R-0001", "R-0002"}


def test_over_limit_needs_human_approval(tools):
    with pytest.raises(ToolError, match="limit"):
        tools.issue_refund("T-1006", Decimal("60.00"))
    assert tools.ledger() == []
    ok = tools.issue_refund("T-1006", Decimal("60.00"), approved_by_human=True)
    assert ok.refund.amount == Decimal("60.00")


def test_exactly_fifty_is_allowed_without_approval(tools):
    assert tools.issue_refund("T-1005", Decimal("50.00")).refund.amount == Decimal("50.00")


def test_cannot_refund_an_already_refunded_order(tools):
    with pytest.raises(ToolError, match="already refunded"):
        tools.issue_refund("T-1008", Decimal("10.00"))


def test_bad_amount_or_order_is_rejected(tools):
    for bad in (Decimal("0"), Decimal("-5"), Decimal("500")):
        with pytest.raises(ToolError):
            tools.issue_refund("T-1005", bad, approved_by_human=True)
    with pytest.raises(ToolError):
        tools.issue_refund("T-0000", Decimal("5"))
    assert tools.ledger() == []


def test_escalation_tickets_are_numbered_and_stored(tools, tmp_path):
    a = tools.create_escalation("angry about T-1002", "angry customer", "T-1002")
    b = tools.create_escalation("wants a human", "asks for a human")
    assert (a.ticket_id, b.ticket_id) == ("E-0001", "E-0002")
    assert len((tmp_path / "esc.jsonl").read_text().splitlines()) == 2


def _tools_with(handler, tmp_path):
    return ShopTools(
        ledger_path=tmp_path / "l.json", escalations_path=tmp_path / "e.jsonl",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_sentiment_parses_service_reply(tmp_path):
    def handler(request):
        assert json.loads(request.content) == {"texts": ["this is awful"]}
        return httpx.Response(200, json={"results": [{"text": "this is awful", "label": "negative", "score": 0.97}]})
    r = _tools_with(handler, tmp_path).classify_sentiment("this is awful")
    assert r.label == "negative" and r.score == 0.97


def test_sentiment_service_down_raises_unavailable(tmp_path):
    def handler(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(ToolUnavailable):
        _tools_with(handler, tmp_path).classify_sentiment("hi")


def test_sentiment_bad_reply_raises_unavailable(tmp_path):
    with pytest.raises(ToolUnavailable):
        _tools_with(lambda r: httpx.Response(500), tmp_path).classify_sentiment("hi")
