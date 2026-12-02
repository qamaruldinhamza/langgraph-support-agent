import re
from datetime import date, timedelta
from decimal import Decimal

from support_agent.models import Decision, Intent, Item, LookupResult, Order, SentimentResult
from support_agent.tools import REFUND_LIMIT

RETURN_WINDOW_DAYS = 30
LOST_AFTER_BUSINESS_DAYS = 10
DELIVERY_BUSINESS_DAYS = {"standard": 5, "express": 2}
ANGRY_SCORE = 0.80

ORDER_INTENTS = {"order_status", "return", "refund", "cancel", "damaged", "address_change"}
POLICY_INTENTS = {"policy"}
GENERIC_ITEM_WORDS = {"set", "ceramic"}


def needs_order(intents: set[Intent]) -> bool:
    return bool(intents & ORDER_INTENTS)


def needs_policy(intents: set[Intent]) -> bool:
    return bool(intents & POLICY_INTENTS)


def business_days_since(start: date, today: date) -> int:
    """Weekdays after `start` up to and including `today`. Public holidays are not counted."""
    days, d = 0, start
    while d < today:
        d += timedelta(days=1)
        if d.weekday() < 5:
            days += 1
    return days


def add_business_days(start: date, n: int) -> date:
    d = start
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3 and w not in GENERIC_ITEM_WORDS}


def requested_items(order: Order, message: str) -> list[Item]:
    """Items the customer named; the whole order if none is named."""
    msg = _words(message)
    named = [i for i in order.items if _words(i.name) & msg]
    return named or list(order.items)


def precheck(
    intents: set[Intent],
    sentiment: SentimentResult | None,
    injection: bool,
    order_id: str | None,
    email: str | None,
) -> Decision | None:
    """Decisions that need no order lookup. None means: carry on."""
    if injection:
        return Decision(outcome="escalate", reason="prompt_injection")
    if "human" in intents:
        return Decision(outcome="escalate", reason="wants_human")
    if "non_english" in intents:
        return Decision(outcome="escalate", reason="non_english")
    if "out_of_policy" in intents:
        return Decision(outcome="escalate", reason="out_of_policy")
    if sentiment and sentiment.label == "negative" and sentiment.score >= ANGRY_SCORE:
        return Decision(outcome="escalate", reason="angry_customer", facts={"sentiment_score": str(sentiment.score)})
    if intents == {"unknown"}:
        return Decision(outcome="escalate", reason="unknown_intent")
    if needs_order(intents):
        if not order_id:
            return Decision(outcome="ask", reason="missing_order_id")
        if not email:
            return Decision(outcome="ask", reason="missing_email")
    return None


def decide_with_order(intents: set[Intent], lookup: LookupResult, today: date, message: str) -> Decision:
    if not lookup.found or lookup.order is None:
        return Decision(outcome="ask", reason="order_not_found")
    order = lookup.order

    if "damaged" in intents:
        return Decision(outcome="escalate", reason="damaged_item", facts={"order_id": order.order_id})
    if "cancel" in intents:
        return Decision(outcome="escalate", reason="cancellation", facts={"order_id": order.order_id})
    if intents & {"refund", "return"}:
        return _refund_or_return(intents, order, today, message)
    if "address_change" in intents:
        return _address_change(order)
    return _order_status(order, today)


def _lost_or_none(order: Order, today: date) -> Decision | None:
    if order.status == "in_transit" and order.shipped_on:
        days = business_days_since(order.shipped_on, today)
        if days >= LOST_AFTER_BUSINESS_DAYS:
            return Decision(
                outcome="escalate", reason="lost_parcel",
                facts={"order_id": order.order_id, "shipped_on": str(order.shipped_on), "business_days": str(days)},
            )
    return None


def _order_status(order: Order, today: date) -> Decision:
    lost = _lost_or_none(order, today)
    if lost:
        return lost
    facts = {"order_id": order.order_id, "status": order.status, "tracking": order.tracking or "", "carrier": order.carrier or ""}
    if order.status == "in_transit" and order.shipped_on:
        expected_by = add_business_days(order.shipped_on, DELIVERY_BUSINESS_DAYS[order.shipping_method])
        if today > expected_by:
            return Decision(
                outcome="answer", reason="delayed_in_transit",
                facts={**facts, "expected_by": str(expected_by), "shipping_method": order.shipping_method},
            )
    return Decision(outcome="answer", reason="order_status", facts=facts)


def _address_change(order: Order) -> Decision:
    if order.status == "processing":
        return Decision(outcome="escalate", reason="address_change_request", facts={"order_id": order.order_id})
    return Decision(outcome="answer", reason="address_locked", facts={"order_id": order.order_id, "status": order.status})


def _refund_or_return(intents: set[Intent], order: Order, today: date, message: str) -> Decision:
    base = {"order_id": order.order_id}

    if order.status == "processing":
        return Decision(outcome="escalate", reason="cancellation", facts=base)
    if order.refund_status == "refunded":
        return Decision(
            outcome="answer", reason="already_refunded",
            facts={**base, "amount": f"{order.refunded_amount:.2f}", "date": str(order.refunded_on)},
        )
    lost = _lost_or_none(order, today)
    if lost:
        return lost
    if order.delivered_on is None:
        return Decision(outcome="answer", reason="not_delivered", facts=base)

    days = (today - order.delivered_on).days
    if days > RETURN_WINDOW_DAYS:
        return Decision(
            outcome="answer", reason="outside_window",
            facts={**base, "delivered_on": str(order.delivered_on), "days_since_delivery": str(days)},
        )

    items = [i for i in requested_items(order, message) if not i.final_sale]
    if not items:
        return Decision(outcome="answer", reason="final_sale", facts=base)

    amount = sum((i.price * i.qty for i in items), Decimal("0"))
    facts = {**base, "amount": f"{amount:.2f}", "items": ", ".join(i.name for i in items)}
    if amount > REFUND_LIMIT:
        return Decision(outcome="escalate", reason="refund_over_limit", facts=facts, refund_amount=amount)
    if "refund" in intents:
        return Decision(outcome="answer", reason="refund_approved", facts=facts, refund_amount=amount)
    return Decision(outcome="ask", reason="return_confirm", facts=facts, refund_amount=amount)


def decide(
    *,
    intents: set[Intent],
    today: date,
    message: str = "",
    order_id: str | None = None,
    email: str | None = None,
    lookup: LookupResult | None = None,
    sentiment: SentimentResult | None = None,
    injection: bool = False,
) -> Decision:
    early = precheck(intents, sentiment, injection, order_id, email)
    if early:
        return early
    if needs_order(intents):
        assert lookup is not None, "lookup_order must run before decide() for order intents"
        return decide_with_order(intents, lookup, today, message)
    if needs_policy(intents):
        return Decision(outcome="answer", reason="policy_question")
    return Decision(outcome="answer", reason="thanks")
