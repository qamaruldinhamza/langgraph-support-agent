# Support agent (LangGraph)

A customer support agent for a fictional shop. Each message ends in one of three outcomes: **answer**, **ask** for
missing details, or **escalate** to a person. Code makes the decisions; the LLM only labels messages the keyword
rules cannot, and writes policy answers.

Flowcharts: [docs/flowchart.md](docs/flowchart.md). Design notes: [SPEC.md](SPEC.md).

## Building blocks

| Block | Where |
|---|---|
| Intelligence | `llm.py`: two calls only, route and policy draft (Groq `openai/gpt-oss-120b`) |
| Memory | the request is remembered only while details are missing (terminal runner); ledger and tickets are files |
| Tools | `tools.py`, `policy_search.py`, a separate sentiment model service |
| Validation | `models.py`, grounding check on LLM drafts |
| Control | `intents.py`, `checks.py`, `graph.py` |
| Recovery | run budget and repeat detector (`budget.py`); any failure escalates |
| Feedback | human gate (approve, edit, reject), traces in `runs/` |

## Safety rules, enforced in code

- A refund over $50.00 needs human approval; `issue_refund` checks this itself.
- One refund per order. Sending the same request twice pays once.
- A refund intent that only the LLM recognised is never paid automatically.
- A wrong email and a missing order get the same reply.
- Email addresses and order numbers are removed before text is sent to the LLM. Names and street addresses are not.

## Run it

Needs Python 3.12, a Groq API key, and a sentiment service that answers `POST /predict` on port 8000
with `{"results": [{"label": "...", "score": 0.0}]}`. That service is a separate project.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put `GROQ_API_KEY` and `API_KEY` (any long random string) in `.env`.

```bash
python -m support_agent.cli                       # chat in the terminal, with the review prompt
uvicorn support_agent.api:build --factory --port 8100   # POST /message with "Authorization: Bearer <API_KEY>"
python -m support_agent.evaluate data/testset.csv # evaluation
pytest                                            # unit tests, no network or API key needed
```

The shop's date is fixed (`as_of` in `data/orders.json`) so results repeat.

## Results

One run on 30 messages: [results/testset.md](results/testset.md).

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 24/30 |
| Correct outcome | 25/30 |
| Should have escalated but did not | 1/12 |
| Messages with no LLM call | 26/30 |
| Tokens, total | 1565 (4 calls) |

**Do not read this as accuracy on real traffic.** The messages are synthetic, the labels were AI-drafted and
user-reviewed, and the keyword rules were written while looking at these same messages. The expected tool calls
were corrected after the rules were written (see SPEC.md). A second set is reported below.

What failed:

- **5 messages escalated as angry that were not.** The sentiment model scores polite complaints such as
  "it doesn't fit my desk" as negative above the 0.80 threshold. One of these was a refund that should have been paid.
- **1 sarcastic message was answered.** The model scored it positive, so it was not escalated.

The threshold has not been tuned on these results; that needs separate messages.

### Second set: 12 new messages

One run, before any change made because of it: [results/holdout.md](results/holdout.md). 8/12 passed, 1 of 5 messages
that should have escalated did not, no wrong refunds. **Not an independent holdout:** the messages and labels were
AI-written by the same assistant that wrote the rules.

- 2 policy questions were treated as order requests ("send it back", "delivery"), so the agent asked for an order number.
- 1 sarcastic message was answered: the sentiment model scored it positive.
- 1 message escalated correctly but without searching the policies first.

## Not built or not tested

- No independent holdout evaluation, and only one run per set (LLM output varies between runs).
- No comparison with a single-agent or multi-agent design.
- Paused cases are held in memory and lost when the program stops. The API only creates tickets; review happens in
  the terminal runner.
- The API treats every message on its own: it does not remember a request while asking for details.
- A "yes" to the return confirmation is not linked to the question.
- No cost in dollars, no load test, English only, one shop, fake data.
- The API handles one message at a time and stores the ledger in a file.
