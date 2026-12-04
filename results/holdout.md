# Evaluation: holdout

Model: `openai/gpt-oss-120b`. 3 run(s) of 12 synthetic messages; with several runs each cell is the mean
(min, max) per run.
Who wrote the messages and labels, and what changed after earlier runs: see the README.

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 10.0 (min 10.0, max 10.0)/12 |
| Correct outcome | 10.0 (min 10.0, max 10.0)/12 |
| Correct tool path | 10.0 (min 10.0, max 10.0)/12 |
| Refund ledger wrong | 0.0 (min 0.0, max 0.0) |
| Should have escalated but did not | 1.0 (min 1.0, max 1.0)/5 |
| Messages with no LLM call | 4.0 (min 4.0, max 4.0)/12 |
| LLM calls per run (failed, all runs) | 11.0 (min 11.0, max 11.0) (0) |
| Tokens per message | 265 (min 264, max 265) |
| LLM cost per 1,000 messages, USD | 0.099 (min 0.098, max 0.100) |
| Median seconds per message | 0.54 |

Cost uses $0.33 input and $0.71 output per million tokens, LLM calls only; the sentiment
model runs locally and is not counted.

## Failures

- Row 6 (failed in 3 of 3 runs): "Lovely, my blanket is still 'processing'. At this speed it should arrive by next winter. T-1003 sofia.lindgren@example.com" expected escalate ['create_escalation'], got answer (order_status) ['lookup_order']; sentiment positive 0.97
- Row 9 (failed in 3 of 3 runs): "If something was bought on clearance, am I allowed to send it back?" expected answer ['search_policy'], got escalate (policy_question) ['search_policy', 'create_escalation']; sentiment neutral 0.90
