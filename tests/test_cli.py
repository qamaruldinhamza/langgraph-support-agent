from decimal import Decimal

from langgraph.checkpoint.memory import InMemorySaver

from support_agent.cli import handle
from tests.test_checks import LABELS
from tests.test_graph import FakeTools


def play(tmp_path, row_id, answers):
    tools, lines, replies = FakeTools(tmp_path), [], iter(answers)
    handle(LABELS[row_id]["message"], tools, InMemorySaver(), ask=lambda _: next(replies),
           out=lines.append, runs_dir=tmp_path / "runs")
    assert next(replies, None) is None  # every scripted answer was asked for
    return tools, "\n".join(lines)


def test_approve_pays_the_refund_and_saves_the_trace(tmp_path):
    tools, screen = play(tmp_path, 8, ["a"])
    assert "Review result: approved" in screen and "$60.00" in screen
    assert [r.amount for r in tools.ledger()] == [Decimal("60.00")]
    assert "issue_refund" in next((tmp_path / "runs").iterdir()).read_text()


def test_wrong_choice_asks_again_and_skip_pays_nothing(tmp_path):
    tools, screen = play(tmp_path, 12, ["a", "maybe", "s"])
    assert "no refund to approve" in screen and "unknown action" in screen
    assert tools.ledger() == []


def test_answered_case_asks_the_reviewer_nothing(tmp_path):
    tools, screen = play(tmp_path, 1, [])
    assert "[answer / order_status]" in screen and "REVIEW" not in screen
