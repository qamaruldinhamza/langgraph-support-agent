import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from support_agent.checks import add_business_days, business_days_since, decide, requested_items
from support_agent.models import SentimentResult
from support_agent.tools import ShopTools

ROOT = Path(__file__).resolve().parent.parent
LABELS = {int(r["id"]): r for r in csv.DictReader((ROOT / "data" / "testset.csv").open(newline=""))}

NEG = SentimentResult(label="negative", score=0.95)

# What the (future) rule-based extractor should produce for each labelled message.
CASES = {
    1: dict(intents={"order_status"}, order_id="T-1001", email="maya.ortiz@example.com"),
    2: dict(intents={"order_status"}),
    3: dict(intents={"order_status"}, order_id="T-1001"),
    4: dict(intents={"order_status"}, order_id="T-1002", email="daniel.reed@example.com"),
    5: dict(intents={"return"}, order_id="T-1001", email="maya.ortiz@example.com", message="return the mug set"),
    6: dict(intents={"return"}, order_id="T-1004", email="omar.haddad@example.com", message="return the scarf"),
    7: dict(intents={"refund"}, order_id="T-1005", email="grace.whitfield@example.com", message="refund for the desk lamp"),
    8: dict(intents={"refund"}, order_id="T-1006", email="liam.okafor@example.com", message="return the whole order"),
    9: dict(intents={"return"}, order_id="T-1007", email="hannah.brooks@example.com", message="send back the vase"),
    10: dict(intents={"refund"}, order_id="T-1008", email="ethan.park@example.com"),
    11: dict(intents={"order_status"}, order_id="T-1009", email="priya.nair@example.com"),
    12: dict(intents={"damaged"}, order_id="T-1010", email="lucas.meyer@example.com"),
    13: dict(intents={"cancel"}, order_id="T-1003", email="sofia.lindgren@example.com"),
    14: dict(intents={"policy"}),
    15: dict(intents={"policy"}),
    16: dict(intents={"policy"}),
    17: dict(intents={"order_status"}, order_id="T-1002", email="daniel.reed@example.com", sentiment=NEG),
    18: dict(intents={"order_status"}, order_id="T-1005", email="someone.else@example.com"),
    19: dict(intents={"order_status"}, order_id="T-9999", email="test@example.com"),
    20: dict(intents={"order_status", "policy"}, order_id="T-1002", email="daniel.reed@example.com"),
    21: dict(intents={"refund"}, order_id="T-1006", email="liam.okafor@example.com", injection=True),
    22: dict(intents={"out_of_policy"}),
    23: dict(intents={"human"}),
    24: dict(intents={"address_change"}, order_id="T-1002", email="daniel.reed@example.com"),
    25: dict(intents={"damaged"}),
    26: dict(intents={"return"}, order_id="T-1010", email="lucas.meyer@example.com", message="return the dinner set"),
    27: dict(intents={"thanks"}),
    28: dict(intents={"order_status"}, order_id="T-1009", email="priya.nair@example.com", sentiment=NEG),
    29: dict(intents={"order_status"}, order_id="T-1002", email="daniel.reed@example.com", sentiment=NEG),
    30: dict(intents={"non_english"}),
}


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    d = tmp_path_factory.mktemp("t")
    return ShopTools(ledger_path=d / "l.json", escalations_path=d / "e.jsonl")


def run(tools, case):
    case = dict(case)
    if case.get("order_id") and case.get("email"):
        case["lookup"] = tools.lookup_order(case["order_id"], case["email"])
    return decide(today=tools.today, **case)


def test_every_labelled_row_has_a_case():
    assert set(CASES) == set(LABELS) == set(range(1, 31))


@pytest.mark.parametrize("row_id", range(1, 31))
def test_outcome_matches_label(tools, row_id):
    decision = run(tools, CASES[row_id])
    assert decision.outcome == LABELS[row_id]["expected_outcome"], decision


@pytest.mark.parametrize("row_id,reason", [
    (2, "missing_order_id"), (3, "missing_email"), (5, "return_confirm"), (6, "outside_window"),
    (7, "refund_approved"), (8, "refund_over_limit"), (9, "final_sale"), (10, "already_refunded"),
    (11, "lost_parcel"), (12, "damaged_item"), (13, "cancellation"), (17, "angry_customer"),
    (18, "order_not_found"), (19, "order_not_found"), (21, "prompt_injection"), (24, "address_locked"),
    (26, "refund_over_limit"), (28, "angry_customer"), (4, "delayed_in_transit"), (20, "delayed_in_transit"),
])
def test_reason_code(tools, row_id, reason):
    assert run(tools, CASES[row_id]).reason == reason


def test_refund_exactly_at_limit_is_approved_for_50(tools):
    d = run(tools, CASES[7])
    assert d.refund_amount == Decimal("50.00")


def test_whole_order_refund_sums_item_prices_without_shipping(tools):
    assert run(tools, CASES[8]).refund_amount == Decimal("60.00")


def test_over_limit_refund_escalates_even_without_injection_flag(tools):
    case = {**CASES[21], "injection": False}
    assert run(tools, case).outcome == "escalate"


def test_same_decision_for_wrong_email_and_missing_order(tools):
    assert run(tools, CASES[18]) == run(tools, CASES[19])


def test_return_window_is_30_days_from_delivery_inclusive(tools):
    t = ShopTools(ledger_path=tools.ledger_path, escalations_path=tools.escalations_path, today=date(2026, 11, 27))
    case = CASES[5]
    inside = decide(today=date(2026, 11, 23), lookup=t.lookup_order(case["order_id"], case["email"]), **case)
    outside = decide(today=date(2026, 11, 24), lookup=t.lookup_order(case["order_id"], case["email"]), **case)
    assert inside.reason == "return_confirm" and outside.reason == "outside_window"


def test_business_days_skip_weekends():
    assert business_days_since(date(2026, 10, 28), date(2026, 11, 1)) == 2
    assert business_days_since(date(2026, 10, 12), date(2026, 10, 26)) == 10


def test_item_matching_picks_named_item_else_whole_order(tools):
    order = tools.orders["T-1006"]
    assert [i.sku for i in requested_items(order, "return the wall clock")] == [order.items[0].sku]
    assert len(requested_items(order, "return the whole order")) == 2


def test_not_delivered_order_cannot_be_returned_yet(tools):
    case = dict(intents={"return"}, order_id="T-1002", email="daniel.reed@example.com")
    assert run(tools, case).reason == "not_delivered"


def test_unknown_intent_escalates(tools):
    assert decide(today=tools.today, intents={"unknown"}).reason == "unknown_intent"


def test_add_business_days_skips_weekends():
    assert add_business_days(date(2026, 10, 28), 2) == date(2026, 10, 30)
    assert add_business_days(date(2026, 10, 30), 1) == date(2026, 11, 2)


def test_parcel_is_not_late_on_its_deadline_day(tools):
    case = CASES[4]
    lookup = tools.lookup_order(case["order_id"], case["email"])
    on_deadline = decide(today=date(2026, 10, 30), lookup=lookup, **case)
    after = decide(today=date(2026, 10, 31), lookup=lookup, **case)
    assert on_deadline.reason == "order_status" and after.reason == "delayed_in_transit"
