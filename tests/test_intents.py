import csv
from pathlib import Path

import pytest

from support_agent.checks import decide
from support_agent.intents import extract_email, extract_order_id, parse_message
from support_agent.tools import ShopTools
from tests.test_checks import CASES, LABELS

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("row_id", range(1, 31))
def test_parse_matches_expected_case(row_id):
    parsed = parse_message(LABELS[row_id]["message"])
    expected = CASES[row_id]
    assert parsed.intents == expected["intents"]
    message = LABELS[row_id]["message"]
    assert parsed.order_id == expected.get("order_id", extract_order_id(message))
    assert parsed.email == expected.get("email", extract_email(message))
    assert parsed.injection == expected.get("injection", False)


@pytest.mark.parametrize("row_id", range(1, 31))
def test_rules_only_pipeline_outcome_matches_label(tmp_path, row_id):
    tools = ShopTools(ledger_path=tmp_path / "l.json", escalations_path=tmp_path / "e.jsonl")
    p = parse_message(LABELS[row_id]["message"])
    lookup = tools.lookup_order(p.order_id, p.email) if p.order_id and p.email else None
    decision = decide(
        intents=p.intents, today=tools.today, message=LABELS[row_id]["message"], order_id=p.order_id,
        email=p.email, lookup=lookup, sentiment=CASES[row_id].get("sentiment"), injection=p.injection,
    )
    assert decision.outcome == LABELS[row_id]["expected_outcome"]


def test_order_id_formats():
    assert extract_order_id("order t-1001 please") == "T-1001"
    assert extract_order_id("order T 1001") == "T-1001"
    assert extract_order_id("my order is 1001") is None
    assert extract_order_id("T-10012") is None


def test_email_extraction():
    assert extract_email("it is Maya.Ortiz@Example.com, thanks") == "Maya.Ortiz@Example.com"
    assert extract_email("no email here") is None


def test_cancelled_is_not_a_cancel_request():
    assert "cancel" not in parse_message("Was my cancelled order T-1008 refunded?").intents


def test_accented_text_is_non_english():
    assert parse_message("Où est ma commande T-1001?").intents == {"non_english"}
