from support_agent.evaluate import evaluate_row, passed, report
from tests.test_checks import LABELS
from tests.test_graph import FakeLLM, FakeTools


def test_a_correct_row_passes_and_a_wrong_label_is_reported(tmp_path):
    (tmp_path / "a").mkdir()
    good = evaluate_row(LABELS[7], FakeTools(tmp_path / "a"), FakeLLM())
    wrong_label = {**LABELS[8], "expected_outcome": "answer", "expected_tools": "lookup_order;issue_refund"}
    (tmp_path / "b").mkdir()
    bad = evaluate_row(wrong_label, FakeTools(tmp_path / "b"), FakeLLM())

    assert passed(good) and not passed(bad)
    assert not bad["ledger_ok"]
    text = report([good, bad], "demo", "fake")
    assert "1/2" in text and "Row 8" in text
