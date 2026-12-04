from decimal import Decimal

import pytest

from support_agent.graph import open_reviews, resume, run
from support_agent.templates import HANDOFF
from support_agent.trace import Trace
from tests.test_checks import LABELS
from tests.test_graph import FakeTools


def pause(tmp_path, row_id):
    tools, saver, trace = FakeTools(tmp_path), open_reviews(tmp_path / "r.sqlite"), Trace("m")
    state = run(LABELS[row_id]["message"], tools, trace, checkpointer=saver)
    return tools, saver, trace.run_id, state


def tickets(tmp_path):
    return (tmp_path / "e.jsonl").read_text().splitlines()


def test_over_limit_refund_waits_then_pays_once(tmp_path):
    tools, saver, thread, state = pause(tmp_path, 8)
    assert state["__interrupt__"][0].value["refund_amount"] == "60.00"
    assert state["reply"] == HANDOFF and tools.ledger() == []

    done = resume(thread, "approve", tools, saver)
    assert done["review"] == "approved" and done["refund_id"] in done["reply"]
    assert [r.amount for r in tools.ledger()] == [Decimal("60.00")]
    assert len(tickets(tmp_path)) == 1

    with pytest.raises(ValueError, match="nothing is waiting"):
        resume(thread, "approve", tools, saver)
    assert len(tools.ledger()) == 1


@pytest.mark.parametrize("action, reply, expected", [("reject", None, HANDOFF), ("edit", "We will call you.", "We will call you.")])
def test_reject_and_edit_move_no_money(tmp_path, action, reply, expected):
    tools, saver, thread, _ = pause(tmp_path, 8)
    done = resume(thread, action, tools, saver, reply=reply)
    assert done["reply"] == expected and tools.ledger() == []


@pytest.mark.parametrize("row_id, action, match", [(12, "approve", "no refund"), (8, "edit", "reply text"), (8, "pay", "unknown action")])
def test_invalid_review_is_refused_and_the_case_stays_open(tmp_path, row_id, action, match):
    tools, saver, thread, _ = pause(tmp_path, row_id)
    with pytest.raises(ValueError, match=match):
        resume(thread, action, tools, saver)
    assert tools.ledger() == []
    assert resume(thread, "reject", tools, saver)["review"] == "rejected"


def test_an_older_different_refund_is_not_reported_as_this_one(tmp_path):
    tools = FakeTools(tmp_path)
    tools.issue_refund("T-1005", Decimal("10.00"))
    state = run(LABELS[7]["message"], tools)
    assert state["decision"].reason == "refund_failed" and state["reply"] == HANDOFF


def test_a_paused_case_survives_a_restart(tmp_path):
    from support_agent.graph import pending_reviews

    tools = FakeTools(tmp_path)
    run(LABELS[8]["message"], tools, Trace("m"), checkpointer=open_reviews(tmp_path / "r.sqlite"))

    restarted = open_reviews(tmp_path / "r.sqlite")
    [(thread, waiting)] = pending_reviews(tools, restarted)
    assert waiting["refund_amount"] == "60.00"
    assert resume(thread, "approve", tools, restarted)["review"] == "approved"
    assert pending_reviews(tools, restarted) == [] and len(tools.ledger()) == 1
