from decimal import Decimal


from support_agent.cli import handle
from support_agent.graph import open_reviews
from tests.test_checks import LABELS
from tests.test_graph import FakeTools


def play(tmp_path, row_id, answers):
    tools, lines, replies = FakeTools(tmp_path), [], iter(answers)
    handle(LABELS[row_id]["message"], tools, open_reviews(tmp_path / "r.sqlite"), ask=lambda _: next(replies),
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


def test_waiting_cases_and_approved_refunds_are_shown_at_start(tmp_path):
    from support_agent.cli import review_waiting
    from support_agent.graph import run

    tools = FakeTools(tmp_path)
    run(LABELS[8]["message"], tools, checkpointer=open_reviews(tmp_path / "r.sqlite"))
    lines = []
    review_waiting(tools, open_reviews(tmp_path / "r.sqlite"), ask=lambda _: "a", out=lines.append,
                   runs_dir=tmp_path / "runs")
    screen = "\n".join(lines)
    assert "1 case(s) waiting" in screen and "Review result: approved" in screen
    assert "send the return label" in screen


def test_a_received_return_is_marked_done_at_start(tmp_path):
    from support_agent.cli import review_waiting
    from support_agent.graph import run

    tools = FakeTools(tmp_path)
    run(LABELS[7]["message"], tools)
    lines = []
    review_waiting(tools, open_reviews(tmp_path / "r.sqlite"), ask=lambda _: "y", out=lines.append)
    assert tools.awaiting_returns() == [] and "marked done" in "\n".join(lines)
