# Support agent (LangGraph)

A customer support agent for a fictional shop. Each message ends in one of three outcomes: **answer**, **ask** for
missing details, or **escalate** to a person. Code makes the decisions; the LLM only labels messages the keyword
rules cannot decide, and writes policy answers.

Flowcharts: [docs/flowchart.md](docs/flowchart.md). Design notes: [SPEC.md](SPEC.md).

## Building blocks

| Block | Where |
|---|---|
| Intelligence | `llm.py`: two calls only, route and policy draft (Groq `openai/gpt-oss-120b`) |
| Memory | a request is remembered while the agent asks for details or a return confirmation; paused cases in SQLite; ledger and tickets are files |
| Tools | `tools.py`, `policy_search.py`, a separate sentiment model service |
| Validation | `models.py`, grounding check on LLM drafts |
| Control | `intents.py`, `checks.py`, `graph.py` |
| Recovery | run budget and repeat detector (`budget.py`); any failure escalates |
| Feedback | human gate (approve, edit, reject) with a review queue that survives restarts, traces in `runs/` |

## Safety rules, enforced in code

- A refund over $50.00 needs human approval; `issue_refund` checks this itself.
- One refund per order. Sending the same request twice pays once.
- A refund intent that only the LLM recognised is never paid automatically, also across follow-up messages.
- An approved refund is described as paid after the returned item is received and checked, as the policy says.
  It is recorded as `awaiting_return` until a person marks the item received (terminal runner or API).
- A return is confirmed only by a plain "yes"; any longer reply is treated as a new message.
- A wrong email and a missing order get the same reply.
- Email addresses and order numbers are removed before text is sent to the LLM. Names and street addresses are not.

## Run it

Needs Python 3.12, a Groq API key, and the sentiment service from
[fastapi-model-inference-service](https://github.com/qamaruldinhamza/fastapi-model-inference-service) running on
port 8000. Any service that answers `POST /predict` with `{"results": [{"label": "...", "score": 0.0}]}` works.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put `GROQ_API_KEY` and `API_KEY` (any long random string) in `.env`.

```bash
python -m support_agent.cli                       # chat in the terminal; reviews waiting cases at start
uvicorn support_agent.api:build --factory --port 8100   # POST /message with "Authorization: Bearer <API_KEY>"
python -m support_agent.evaluate data/testset.csv --runs 3  # evaluation
pytest                                            # unit tests, no network or API key needed
```

An API call:

```bash
curl -s localhost:8100/message -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"message": "Where is my order T-1001? maya.ortiz@example.com"}'
```

Send the returned `conversation_id` with the next message to continue the same request.

| Endpoint | What it does |
|---|---|
| `POST /message` | handle a customer message |
| `GET /reviews` | escalated cases waiting for a person |
| `POST /reviews/{case_id}` | `{"action": "approve" \| "edit" \| "reject", "reply": "..."}`; approve pays an over-limit refund |
| `GET /returns` | approved refunds waiting for the returned item |
| `POST /returns/{refund_id}/received` | mark the item received and the refund done |

All need the Bearer key. Waiting cases are stored in `data/reviews.sqlite`, shared with the terminal runner.

The shop's date is fixed (`as_of` in `data/orders.json`) so results repeat.

## Results

Three runs on 30 messages, identical each time: [results/testset.md](results/testset.md).

| Metric | Result |
|---|---|
| Passed (outcome, tool path and refund ledger) | 24/30 |
| Correct outcome | 25/30 |
| Should have escalated but did not | 1/12 |
| Messages with no LLM call | 26/30 |
| Tokens per message | 52 |
| LLM cost per 1,000 messages | $0.021 |

Cost counts only the LLM calls, at $0.33 input and $0.71 output per million tokens from
[Groq's model page](https://console.groq.com/docs/model/openai/gpt-oss-120b) (read 2026-12-05). Other Groq pages list
lower prices, so check before quoting it. The sentiment model runs locally and is not counted.

**Do not read this as accuracy on real traffic.** The messages are synthetic, the labels were AI-drafted and
user-reviewed, and the keyword rules were written while looking at these same messages. The expected tool calls
were corrected after the rules were written (see SPEC.md). A second set is reported below.

What failed:

- **5 messages escalated as angry that were not.** The sentiment model scores polite complaints such as
  "it doesn't fit my desk" as negative above the 0.80 threshold. One of these was a refund that should have been paid.
- **1 sarcastic message was answered.** The model scored it positive, so it was not escalated.

The threshold has not been changed. Lowering how often the agent escalates would also risk answering customers
who really are angry, which the shop's policy sends to a person; over-escalating is the safer failure. Fixing it
needs a better sentiment model or labelled real messages, not a tweak fitted to these 30.

### Second set: 12 new messages

[results/holdout.md](results/holdout.md). **Not an independent holdout:** the messages and labels were AI-written by
the same assistant that wrote the rules. After the first run, two changes were made in response to it, so the second
column is not a fair test either.

| Metric | First run | After the changes (3 runs, identical) |
|---|---|---|
| Passed | 8/12 | 10/12 |
| Should have escalated but did not | 1/5 | 1/5 |
| Wrong refunds | 0 | 0 |
| LLM calls | 6 | 11 |
| Tokens per message | 122 | 265 |
| LLM cost per 1,000 messages | not measured | $0.099 |

The changes: a request with no order number, no email and no "my" is checked by the LLM in case it is a general
question, and the routing prompt now says what a policy question is. Better results cost more than twice the tokens.

Still failing:

- A sarcastic message is answered: the sentiment model scores it positive.
- A clearance-return question is escalated: the keyword search returns the wrong policy passages, and the draft
  step declines to answer from them. This is the first evidence that retrieval needs more than keywords.

## Not built or not tested

- No independent holdout evaluation. Three runs at temperature 0 gave identical results; that says nothing about
  other wording or real traffic.
- No comparison with a single-agent or multi-agent design.
- No real payment: "done" in the ledger stands for the refund being paid.
- No user accounts: anyone with the one API key can review cases and mark returns received.
- API conversations are kept in memory and lost on restart.
- No load test, English only, one shop, fake data.
- The API handles one message at a time and stores the ledger in a file.
