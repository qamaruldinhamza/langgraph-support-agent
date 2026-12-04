from decimal import Decimal
from typing import get_args

import pytest

from support_agent.models import Decision, Reason
from support_agent.templates import HANDOFF, render

FACTS = {
    "order_id": "T-1001", "status": "in_transit", "tracking": "TRK1", "carrier": "UPS", "expected_by": "2026-10-30",
    "shipping_method": "express", "amount": "50.00", "items": "Desk lamp", "delivered_on": "2026-09-01",
    "days_since_delivery": "61", "date": "2026-10-01",
}


@pytest.mark.parametrize("reason", get_args(Reason))
def test_every_reason_renders_without_missing_facts(reason):
    text = render(Decision(outcome="answer", reason=reason, facts=FACTS))
    if reason == "policy_question":
        assert text is None
    else:
        assert text and "{" not in text and "_" not in text.replace("T-1001", "")


@pytest.mark.parametrize("reason", ["missing_email", "missing_order_id", "order_not_found", "thanks", "wants_human"])
def test_reasons_that_carry_no_facts_render(reason):
    assert render(Decision(outcome="ask", reason=reason))


def test_escalation_does_not_leak_reason():
    assert render(Decision(outcome="escalate", reason="prompt_injection")) == HANDOFF


def test_refund_is_called_approved_only_with_a_refund_id():
    d = Decision(outcome="answer", reason="refund_approved", facts=FACTS, refund_amount=Decimal("50.00"))
    text = render(d, refund_id="R-0001")
    assert "R-0001" in text and "is approved" in text and "after we receive" in text
    assert "is approved" not in render(d)
