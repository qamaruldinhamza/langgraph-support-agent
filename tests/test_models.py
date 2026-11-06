import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from support_agent.models import Order, RefundRecord

DATA = Path(__file__).resolve().parent.parent / "data" / "orders.json"


def load_orders():
    return [Order.model_validate(o) for o in json.loads(DATA.read_text())["orders"]]


def test_all_ten_orders_load():
    orders = load_orders()
    assert len(orders) == 10
    assert len({o.order_id for o in orders}) == 10


def test_refunded_order_has_refund_fields():
    t1008 = next(o for o in load_orders() if o.order_id == "T-1008")
    assert t1008.refund_status == "refunded"
    assert t1008.refunded_amount == Decimal("29.99")
    assert t1008.refunded_on == date(2026, 10, 26)


def test_money_is_exact_decimal():
    t1005 = next(o for o in load_orders() if o.order_id == "T-1005")
    assert t1005.items[0].price == Decimal("50.00")


def test_unknown_field_is_rejected():
    raw = json.loads(DATA.read_text())["orders"][0]
    with pytest.raises(ValidationError):
        Order.model_validate({**raw, "surprise": 1})


def test_bad_order_id_and_status_are_rejected():
    raw = json.loads(DATA.read_text())["orders"][0]
    with pytest.raises(ValidationError):
        Order.model_validate({**raw, "order_id": "1001"})
    with pytest.raises(ValidationError):
        Order.model_validate({**raw, "status": "teleported"})


def test_refund_id_format():
    RefundRecord(refund_id="R-0001", order_id="T-1005", amount=Decimal("50.00"), created_on=date.today())
    with pytest.raises(ValidationError):
        RefundRecord(refund_id="X1", order_id="T-1005", amount=Decimal("50.00"), created_on=date.today())
