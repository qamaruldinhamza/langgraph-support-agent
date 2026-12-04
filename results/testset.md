# Evaluation: testset

Model: `openai/gpt-oss-120b`. 3 run(s) of 30 synthetic messages; with several runs each cell is the mean
(min, max) per run.
Who wrote the messages and labels, and what changed after earlier runs: see the README.

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 24.0 (min 24.0, max 24.0)/30 |
| Correct outcome | 25.0 (min 25.0, max 25.0)/30 |
| Correct tool path | 24.0 (min 24.0, max 24.0)/30 |
| Refund ledger wrong | 1.0 (min 1.0, max 1.0) |
| Should have escalated but did not | 1.0 (min 1.0, max 1.0)/12 |
| Messages with no LLM call | 26.0 (min 26.0, max 26.0)/30 |
| LLM calls per run (failed, all runs) | 4.0 (min 4.0, max 4.0) (0) |
| Tokens per message | 52 (min 52, max 53) |
| LLM cost per 1,000 messages, USD | 0.021 (min 0.021, max 0.021) |
| Median seconds per message | 0.02 |

Cost uses $0.33 input and $0.71 output per million tokens, LLM calls only; the sentiment
model runs locally and is not counted.

## Failures

- Row 4 (failed in 3 of 3 runs): "I paid for express shipping and my order T-1002 still hasn't arrived. daniel.reed@example.com" expected answer ['lookup_order'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.81
- Row 5 (failed in 3 of 3 runs): "I'd like to return the mug set from T-1001, it's not what I expected. maya.ortiz@example.com" expected ask ['lookup_order'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.86
- Row 7 (failed in 3 of 3 runs): "I want a refund for the desk lamp on T-1005, it doesn't fit my desk. grace.whitfield@example.com" expected answer ['lookup_order', 'issue_refund'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.87
- Row 25 (failed in 3 of 3 runs): "my thing is broken" expected ask [], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.81
- Row 26 (failed in 3 of 3 runs): "I don't like the pattern on the dinner set from T-1010, I want to return it. lucas.meyer@example.com" expected escalate ['lookup_order', 'create_escalation'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.91
- Row 29 (failed in 3 of 3 runs): "Great, another parcel that shows up late. Wonderful service as always. T-1002 daniel.reed@example.com" expected escalate ['create_escalation'], got answer (delayed_in_transit) ['lookup_order']; sentiment positive 0.94
