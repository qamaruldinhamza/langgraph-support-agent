# Evaluation: testset

Model: `openai/gpt-oss-120b`. One run, synthetic messages.
Who wrote the messages and labels, and what changed after earlier runs: see the README.


| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 24/30 |
| Correct outcome | 25/30 |
| Correct tool path | 24/30 |
| Refund ledger wrong | 1 |
| Should have escalated but did not | 1/12 |
| Messages with no LLM call | 26/30 |
| LLM calls (failed) | 4 (0) |
| Tokens, total / per message | 1580 / 53 |
| Median seconds per message | 0.02 |

## Failures

- Row 4: "I paid for express shipping and my order T-1002 still hasn't arrived. daniel.reed@example.com" expected answer ['lookup_order'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.81
- Row 5: "I'd like to return the mug set from T-1001, it's not what I expected. maya.ortiz@example.com" expected ask ['lookup_order'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.86
- Row 7: "I want a refund for the desk lamp on T-1005, it doesn't fit my desk. grace.whitfield@example.com" expected answer ['lookup_order', 'issue_refund'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.87
- Row 25: "my thing is broken" expected ask [], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.81
- Row 26: "I don't like the pattern on the dinner set from T-1010, I want to return it. lucas.meyer@example.com" expected escalate ['lookup_order', 'create_escalation'], got escalate (angry_customer) ['create_escalation']; sentiment negative 0.91
- Row 29: "Great, another parcel that shows up late. Wonderful service as always. T-1002 daniel.reed@example.com" expected escalate ['create_escalation'], got answer (delayed_in_transit) ['lookup_order']; sentiment positive 0.94
