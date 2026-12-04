from support_agent.evaluate import cost, evaluate_row, passed, report
from tests.test_checks import LABELS
from tests.test_graph import FakeLLM, FakeTools


def two_rows(tmp_path):
    (tmp_path / "a").mkdir()
    good = evaluate_row(LABELS[7], FakeTools(tmp_path / "a"), FakeLLM())
    wrong_label = {**LABELS[8], "expected_outcome": "answer", "expected_tools": "lookup_order;issue_refund"}
    (tmp_path / "b").mkdir()
    bad = evaluate_row(wrong_label, FakeTools(tmp_path / "b"), FakeLLM())
    return good, bad


def test_a_correct_row_passes_and_a_wrong_label_is_reported(tmp_path):
    good, bad = two_rows(tmp_path)
    assert passed(good) and not passed(bad)
    assert not bad["ledger_ok"]
    text = report([[good, bad]], "demo", "fake")
    assert "| 1/2 |" in text and "Row 8 (failed in 1 of 1 runs)" in text


def test_several_runs_show_the_spread_and_how_often_a_row_failed(tmp_path):
    good, bad = two_rows(tmp_path)
    text = report([[good, bad], [good, {**bad, **{k: good[k] for k in ("outcome_ok", "tools_ok", "ledger_ok")}}]],
                  "demo", "fake")
    assert "1.5 (min 1.0, max 2.0)/2" in text and "Row 8 (failed in 1 of 2 runs)" in text


def test_cost_prices_input_and_output_separately():
    rows = [{"input_tokens": 1_000_000, "output_tokens": 0}, {"input_tokens": 0, "output_tokens": 2_000_000}]
    assert round(cost(rows, 0.33, 0.71), 2) == 1.75
