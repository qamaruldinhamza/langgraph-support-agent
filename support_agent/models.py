# Decimal, not float: the $50.00 limit is inclusive
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

OrderId = Field(pattern=r"^T-\d{4}$")
Money = Field(ge=0)

OrderStatus = Literal["processing", "in_transit", "delivered", "cancelled"]
RefundStatus = Literal["none", "refunded"]

Outcome = Literal["answer", "escalate", "ask"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Item(StrictModel):
    sku: str
    name: str
    qty: int = Field(ge=1)
    price: Decimal = Money
    final_sale: bool


class Order(StrictModel):
    order_id: str = OrderId
    customer_name: str
    customer_email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    status: OrderStatus
    placed_on: date
    shipped_on: date | None
    delivered_on: date | None
    shipping_method: Literal["standard", "express"]
    carrier: str | None
    tracking: str | None
    items: list[Item] = Field(min_length=1)
    shipping_cost: Decimal = Money
    total: Decimal = Money
    refund_status: RefundStatus
    # only T-1008 has these
    refunded_amount: Decimal | None = None
    refunded_on: date | None = None


class RefundRecord(StrictModel):
    refund_id: str = Field(pattern=r"^R-\d{4}$")
    order_id: str = OrderId
    amount: Decimal = Money
    created_on: date
    # policy: paid after the returned item is received and checked; a person sends the return label
    status: Literal["awaiting_return", "done"] = "awaiting_return"


class LookupResult(StrictModel):
    # wrong email and missing order must look identical
    found: bool
    order: Order | None = None
    message: str


class RefundResult(StrictModel):
    refund: RefundRecord
    already_existed: bool


class EscalationTicket(StrictModel):
    ticket_id: str = Field(pattern=r"^E-\d{4}$")
    order_id: str | None = None
    reason: str
    summary: str
    created_on: date


class SentimentResult(StrictModel):
    label: Literal["positive", "neutral", "negative"]
    score: float = Field(ge=0, le=1)


Intent = Literal[
    "order_status", "return", "refund", "cancel", "damaged", "address_change",
    "policy", "human", "thanks", "out_of_policy", "non_english", "unknown",
]

Reason = Literal[
    "prompt_injection", "wants_human", "out_of_policy", "non_english", "angry_customer",
    "unknown_intent", "missing_order_id", "missing_email", "order_not_found",
    "cancellation", "damaged_item", "lost_parcel", "refund_over_limit", "refund_approved",
    "return_confirm", "outside_window", "final_sale", "already_refunded", "not_delivered",
    "order_status", "delayed_in_transit", "address_locked", "address_change_request",
    "policy_question", "thanks", "refund_needs_review",
    "service_unavailable", "budget_exceeded", "refund_failed",
]


class Decision(StrictModel):
    outcome: Outcome
    reason: Reason
    facts: dict[str, str] = Field(default_factory=dict)
    refund_amount: Decimal | None = None
