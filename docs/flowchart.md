# Support agent flowchart

Each message ends in one of three outcomes: **answer**, **ask**, or **escalate**.
Code makes every decision. The LLM only labels a message the keyword rules cannot, and writes policy answers.

## 1. Message pipeline

`graph.py` wires these steps together. Without an LLM client, unknown intents and policy questions are escalated.
The human gate pauses a case when the graph is run with a checkpointer. The API is not built yet.

```mermaid
flowchart TD
    M([Customer message]) --> P["Parse: order id, email, intents, injection<br/>intents.py"]
    P --> S["Sentiment<br/>local Phase 1 service"]
    S --> U{"Unknown intent, or a request<br/>with no sign of an order?"}
    U -- yes --> R["LLM route<br/>llm.py"]
    U -- no --> PRE
    R --> PRE{"Can the rules decide<br/>without an order?<br/>checks.py"}
    PRE -- yes --> D
    PRE -- no --> W{Order intent?}
    W -- yes --> L["lookup_order<br/>(order id + email must match)"]
    W -- no --> D
    L --> D["Decision: outcome, reason, facts<br/>checks.py"]
    D --> O{Outcome}
    O -- ask --> T["Template reply<br/>templates.py"]
    O -- answer --> K{Reason}
    O -- escalate --> E["create_escalation<br/>+ handoff reply"]
    T -- "also asked about policy" --> Q
    K -- refund_approved --> F["issue_refund<br/>(once per order)"] --> T
    K -- policy_question --> Q["search_policy"] --> DR["LLM draft<br/>+ grounding check"]
    K -- anything else --> T
    DR -- no grounded answer --> E
    E --> H["Human gate:<br/>approve (pays refund) / edit / reject"]
    T --> Z([Reply])
    DR --> Z
    H --> Z
```

**Safety net:** if the sentiment service, the LLM or a refund fails, or the run budget trips
(too many tool calls, LLM calls or tokens, or the same call twice), the message is escalated.
These paths are left out of the diagram above.

A refund request that only the LLM recognised is never paid automatically: it is escalated as `refund_needs_review`.

## 2. Decision rules (`checks.py`)

Rules are checked from top to bottom; the first match wins. This part is built and tested.

```mermaid
flowchart TD
    A([Parsed message]) --> B{Prompt injection?}
    B -- yes --> X1[escalate: prompt_injection]
    B -- no --> C{"Asks for a human, non-English,<br/>out of policy, or angry<br/>(negative score 0.80 or more)?"}
    C -- yes --> X2[escalate]
    C -- no --> D{Intent unknown?}
    D -- yes --> X3[escalate: unknown_intent]
    D -- no --> E{Order intent?}
    E -- no --> F{Policy question?}
    F -- yes --> A1[answer: policy_question]
    F -- no --> A2[answer: thanks]
    E -- yes --> G{Order id and email given?}
    G -- no --> K1[ask for the missing one]
    G -- yes --> H{Order found for that email?}
    H -- no --> K2[ask: order_not_found]
    H -- yes --> I{Damaged or cancel?}
    I -- yes --> X4[escalate]
    I -- no --> J{Which request?}
    J -- refund or return --> R1
    J -- address change --> AC{Still processing?}
    AC -- yes --> X5[escalate: address_change_request]
    AC -- no --> A3[answer: address_locked]
    J -- order status --> ST{"In transit 10+<br/>business days?"}
    ST -- yes --> X6[escalate: lost_parcel]
    ST -- no --> LATE{Past delivery window?}
    LATE -- yes --> A4[answer: delayed_in_transit]
    LATE -- no --> A5[answer: order_status]

    R1{Still processing?} -- yes --> X7[escalate: cancellation]
    R1 -- no --> R2{Already refunded?}
    R2 -- yes --> A6[answer: already_refunded]
    R2 -- no --> R3{Lost parcel?}
    R3 -- yes --> X6
    R3 -- no --> R4{Delivered?}
    R4 -- no --> A7[answer: not_delivered]
    R4 -- yes --> R5{"Delivered more than<br/>30 days ago?"}
    R5 -- yes --> A8[answer: outside_window]
    R5 -- no --> R6{Only final sale items?}
    R6 -- yes --> A9[answer: final_sale]
    R6 -- no --> R7{"Amount over $50.00?"}
    R7 -- yes --> X8[escalate: refund_over_limit]
    R7 -- no --> R8{Asked for a refund?}
    R8 -- yes --> A10[answer: refund_approved]
    R8 -- "no, return only" --> K3[ask: return_confirm]
```

Delivery window: standard 5 business days, express 2, counted from the ship date.

## Known gaps

- Paused cases are kept in memory (`InMemorySaver`), so they are lost when the program stops.

- The request is remembered only while details are missing (terminal runner, not the API).
- A "yes" reply to `return_confirm` is not linked to the earlier question.
