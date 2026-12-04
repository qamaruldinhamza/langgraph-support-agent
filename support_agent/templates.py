from support_agent.models import Decision

HANDOFF = "Thanks for your message. A member of our team will reply to you within 1 business day."

# Escalations send this text; the real reason goes into the ticket, not to the customer.
_ESCALATIONS = {
    "prompt_injection", "wants_human", "out_of_policy", "non_english", "angry_customer", "unknown_intent",
    "cancellation", "damaged_item", "lost_parcel", "refund_over_limit", "address_change_request", "refund_needs_review",
    "service_unavailable", "budget_exceeded", "refund_failed",
}

_TEXT = {
    "missing_order_id": "Happy to help. Could you send your order number (it looks like T-1234) and the email you ordered with?",
    "missing_email": "Happy to help. Could you also send the email address you used for that order?",
    "order_not_found": "I couldn't find an order matching that order number and email. Please check both and send them again.",
    "return_confirm": "I can start a return for {items} on order {order_id} (refund ${amount}). Do you want me to go ahead?",
    "outside_window": "Order {order_id} was delivered on {delivered_on}, {days_since_delivery} days ago, which is outside our 30-day return window, so I can't refund it.",
    "final_sale": "The item on order {order_id} was a final sale item, so it can't be returned or refunded.",
    "already_refunded": "Order {order_id} was already refunded (${amount} on {date}). No further refund is possible.",
    "not_delivered": "Order {order_id} hasn't been delivered yet, so a return isn't possible. If you'd like to cancel it, let me know.",
    "order_status": "Order {order_id} is {status}.{tracking_line}",
    "delayed_in_transit": "Order {order_id} is still in transit and is later than expected (it was due by {expected_by} with {shipping_method} shipping).{tracking_line} We're sorry for the delay.",
    "address_locked": "Order {order_id} is already {status}, so the address can no longer be changed.",
    "thanks": "You're welcome! Let us know if you need anything else.",
}


def render(decision: Decision, refund_id: str | None = None) -> str | None:
    reason, facts = decision.reason, dict(decision.facts)
    if reason in _ESCALATIONS:
        return HANDOFF
    if reason == "policy_question":
        return None
    if reason == "refund_approved":
        if not refund_id:
            return "Your refund request is being checked."
        return (
            f"Your refund {refund_id} of ${facts['amount']} for {facts['items']} on order {facts['order_id']} is approved. "
            "It is paid to your original payment method after we receive and check the returned item."
        )
    if facts.get("tracking"):
        facts["tracking_line"] = f" Tracking: {facts['tracking']} ({facts.get('carrier', '')})."
    else:
        facts["tracking_line"] = ""
    facts["status"] = facts.get("status", "").replace("_", " ")
    return _TEXT[reason].format(**facts)
