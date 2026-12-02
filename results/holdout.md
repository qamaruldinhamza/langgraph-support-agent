# Evaluation: holdout

Model: `openai/gpt-oss-120b`. One run, synthetic messages. The messages and labels were written by the AI assistant that also wrote the rules, after it had seen them fail, so this is not an independent test.

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 8/12 |
| Correct outcome | 9/12 |
| Correct tool path | 8/12 |
| Refund ledger wrong | 0 |
| Should have escalated but did not | 1/5 |
| Messages with no LLM call | 6/12 |
| LLM calls (failed) | 6 (0) |
| Tokens, total / per message | 1461 / 122 |
| Median seconds per message | 0.24 |

## Failures

- Row 6: "Lovely, my blanket is still 'processing'. At this speed it should arrive by next winter. T-1003 sofia.lindgren@example.com" expected escalate ['create_escalation'], got answer (order_status) ['lookup_order']; sentiment positive 0.97
- Row 9: "If something was bought on clearance, am I allowed to send it back?" expected answer ['search_policy'], got ask (missing_order_id) []; sentiment neutral 0.90
- Row 10: "What does express delivery cost?" expected answer ['search_policy'], got ask (missing_order_id) []; sentiment neutral 0.90
- Row 12: "Could you gift wrap my next order and add a handwritten card?" expected escalate ['search_policy', 'create_escalation'], got escalate (unknown_intent) ['create_escalation']; sentiment neutral 0.85
