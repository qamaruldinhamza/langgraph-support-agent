# today defaults to as_of in orders.json so runs are repeatable
import json
import os
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx

from support_agent.models import (
    EscalationTicket, LookupResult, Order, RefundRecord, RefundResult, SentimentResult,
)
from support_agent.policy_search import Passage, search_policy

ROOT = Path(__file__).resolve().parent.parent
REFUND_LIMIT = Decimal("50.00")

NOT_FOUND_MESSAGE = (
    "We could not find an order with that order number and email. "
    "Please check both and try again."
)


class ToolError(Exception):
    pass


class ToolUnavailable(ToolError):
    pass


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class ShopTools:
    def __init__(
        self,
        orders_path: Path = ROOT / "data" / "orders.json",
        ledger_path: Path = ROOT / "data" / "refund_ledger.json",
        escalations_path: Path = ROOT / "data" / "escalations.jsonl",
        sentiment_url: str = "http://127.0.0.1:8000/predict",
        today: date | None = None,
        http: httpx.Client | None = None,
    ):
        raw = json.loads(Path(orders_path).read_text())
        self.orders = {o["order_id"]: Order.model_validate(o) for o in raw["orders"]}
        self.today = today or date.fromisoformat(raw["as_of"])
        self.ledger_path = Path(ledger_path)
        self.escalations_path = Path(escalations_path)
        self.sentiment_url = sentiment_url
        self.http = http or httpx.Client(timeout=10)

    def lookup_order(self, order_id: str, email: str) -> LookupResult:
        order = self.orders.get(order_id.strip().upper())
        if order is None or order.customer_email.lower() != email.strip().lower():
            return LookupResult(found=False, order=None, message=NOT_FOUND_MESSAGE)
        return LookupResult(found=True, order=order, message="ok")

    def search_policy(self, query: str) -> list[Passage]:
        return search_policy(query)

    def _read_ledger(self) -> list[RefundRecord]:
        if not self.ledger_path.exists():
            return []
        return [RefundRecord.model_validate(r) for r in json.loads(self.ledger_path.read_text())]

    def issue_refund(self, order_id: str, amount: Decimal, approved_by_human: bool = False) -> RefundResult:
        # checks the limit here too, so a bug upstream cannot move money
        amount = Decimal(str(amount))
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"unknown order {order_id}")

        ledger = self._read_ledger()
        existing = next((r for r in ledger if r.order_id == order_id), None)
        if existing:
            return RefundResult(refund=existing, already_existed=True)

        if order.refund_status == "refunded":
            raise ToolError(f"{order_id} was already refunded before the ledger existed")
        if amount <= 0 or amount > order.total:
            raise ToolError(f"invalid refund amount {amount} for {order_id}")
        if amount > REFUND_LIMIT and not approved_by_human:
            raise ToolError(f"refund {amount} is over the {REFUND_LIMIT} limit and has no human approval")

        record = RefundRecord(
            refund_id=f"R-{len(ledger) + 1:04d}", order_id=order_id,
            amount=amount, created_on=self.today,
        )
        _write_atomic(
            self.ledger_path,
            json.dumps([r.model_dump(mode="json") for r in [*ledger, record]], indent=2),
        )
        return RefundResult(refund=record, already_existed=False)

    def ledger(self) -> list[RefundRecord]:
        return self._read_ledger()

    def awaiting_returns(self) -> list[RefundRecord]:
        return [r for r in self._read_ledger() if r.status == "awaiting_return"]

    def mark_return_received(self, refund_id: str) -> RefundRecord:
        ledger = self._read_ledger()
        record = next((r for r in ledger if r.refund_id == refund_id), None)
        if record is None:
            raise ToolError(f"unknown refund {refund_id}")
        if record.status != "awaiting_return":
            raise ToolError(f"refund {refund_id} is already done")
        done = record.model_copy(update={"status": "done"})
        _write_atomic(
            self.ledger_path,
            json.dumps([(done if r is record else r).model_dump(mode="json") for r in ledger], indent=2),
        )
        return done

    def create_escalation(self, summary: str, reason: str, order_id: str | None = None) -> EscalationTicket:
        n = 1
        if self.escalations_path.exists():
            n = sum(1 for line in self.escalations_path.read_text().splitlines() if line.strip()) + 1
        ticket = EscalationTicket(
            ticket_id=f"E-{n:04d}", order_id=order_id, reason=reason,
            summary=summary, created_on=self.today,
        )
        with self.escalations_path.open("a") as f:
            f.write(ticket.model_dump_json() + "\n")
        return ticket

    def classify_sentiment(self, text: str) -> SentimentResult:
        try:
            resp = self.http.post(self.sentiment_url, json={"texts": [text]})
            resp.raise_for_status()
            first = resp.json()["results"][0]
            return SentimentResult(label=first["label"], score=first["score"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise ToolUnavailable(f"sentiment service failed: {e}") from e
