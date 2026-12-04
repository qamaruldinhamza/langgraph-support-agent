# Evaluation: holdout

Model: `openai/gpt-oss-120b`. One run, synthetic messages. The messages and labels were written by the AI assistant that also wrote the rules, and changes were made after an earlier run on them, so this is not an independent test.

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 10/12 |
| Correct outcome | 10/12 |
| Correct tool path | 10/12 |
| Refund ledger wrong | 0 |
| Should have escalated but did not | 1/5 |
| Messages with no LLM call | 4/12 |
| LLM calls (failed) | 11 (0) |
| Tokens, total / per message | 3201 / 267 |
| Median seconds per message | 0.54 |

## Failures

- Row 6: "Lovely, my blanket is still 'processing'. At this speed it should arrive by next winter. T-1003 sofia.lindgren@example.com" expected escalate ['create_escalation'], got answer (order_status) ['lookup_order']; sentiment positive 0.97
- Row 9: "If something was bought on clearance, am I allowed to send it back?" expected answer ['search_policy'], got escalate (policy_question) ['search_policy', 'create_escalation']; sentiment neutral 0.90
