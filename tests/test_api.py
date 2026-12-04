import pytest
from fastapi.testclient import TestClient

from support_agent.api import create_app
from tests.test_checks import LABELS
from tests.test_graph import FakeTools

AUTH = {"Authorization": "Bearer test-key"}


def client(tmp_path):
    tools = FakeTools(tmp_path)
    return TestClient(create_app(tools, None, "test-key")), tools


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "test-key"}])
def test_requests_without_the_key_are_refused_and_move_no_money(tmp_path, headers):
    c, tools = client(tmp_path)
    response = c.post("/message", json={"message": LABELS[7]["message"]}, headers=headers)
    assert response.status_code in (401, 403) and tools.ledger() == []


def test_message_returns_the_reply_and_decision(tmp_path):
    c, _ = client(tmp_path)
    body = c.post("/message", json={"message": LABELS[8]["message"]}, headers=AUTH).json()
    assert body["outcome"] == "escalate" and body["reason"] == "refund_over_limit" and body["ticket_id"]


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "x" * 2001}, {"message": "hi", "extra": 1}])
def test_bad_input_is_rejected(tmp_path, payload):
    c, _ = client(tmp_path)
    assert c.post("/message", json=payload, headers=AUTH).status_code == 422


def test_an_empty_key_never_starts_the_app(tmp_path):
    with pytest.raises(ValueError):
        create_app(FakeTools(tmp_path), None, "")


def test_a_conversation_remembers_the_request_while_asking(tmp_path):
    c, _ = client(tmp_path)
    first = c.post("/message", json={"message": "need to file a refund"}, headers=AUTH).json()
    cid = first["conversation_id"]
    c.post("/message", json={"message": "T-1004", "conversation_id": cid}, headers=AUTH)
    last = c.post("/message", json={"message": "omar.haddad@example.com", "conversation_id": cid}, headers=AUTH).json()
    other = c.post("/message", json={"message": "omar.haddad@example.com"}, headers=AUTH).json()
    assert first["reason"] == "missing_order_id" and last["reason"] == "outside_window"
    assert other["reason"] == "unknown_intent"


def test_api_escalations_wait_for_review_in_the_shared_queue(tmp_path):
    from support_agent.graph import open_reviews, pending_reviews

    tools = FakeTools(tmp_path)
    c = TestClient(create_app(tools, None, "test-key", checkpointer=open_reviews(tmp_path / "r.sqlite")))
    body = c.post("/message", json={"message": LABELS[8]["message"]}, headers=AUTH).json()
    assert body["waiting_for_review"] and tools.ledger() == []
    assert len(pending_reviews(tools, open_reviews(tmp_path / "r.sqlite"))) == 1


def queue_client(tmp_path):
    from support_agent.graph import open_reviews

    tools = FakeTools(tmp_path)
    return TestClient(create_app(tools, None, "test-key", checkpointer=open_reviews(tmp_path / "r.sqlite"))), tools


def test_review_endpoints_list_and_approve_a_waiting_case(tmp_path):
    c, tools = queue_client(tmp_path)
    c.post("/message", json={"message": LABELS[8]["message"]}, headers=AUTH)
    [case] = c.get("/reviews", headers=AUTH).json()
    assert case["reason"] == "refund_over_limit" and case["refund_amount"] == "60.00"

    done = c.post(f"/reviews/{case['case_id']}", json={"action": "approve"}, headers=AUTH).json()
    assert done["review"] == "approved" and done["refund_id"] in done["reply"]
    assert c.get("/reviews", headers=AUTH).json() == [] and len(tools.ledger()) == 1
    again = c.post(f"/reviews/{case['case_id']}", json={"action": "approve"}, headers=AUTH)
    assert again.status_code == 404 and len(tools.ledger()) == 1


@pytest.mark.parametrize("body", [{"action": "edit"}, {"action": "approve"}])
def test_invalid_review_is_refused_and_the_case_stays(tmp_path, body):
    c, tools = queue_client(tmp_path)
    c.post("/message", json={"message": LABELS[12]["message"]}, headers=AUTH)  # damaged item: no refund to approve
    [case] = c.get("/reviews", headers=AUTH).json()
    assert c.post(f"/reviews/{case['case_id']}", json=body, headers=AUTH).status_code == 422
    assert len(c.get("/reviews", headers=AUTH).json()) == 1 and tools.ledger() == []


def test_review_endpoints_need_the_key_and_a_queue(tmp_path):
    c, _ = queue_client(tmp_path)
    assert c.get("/reviews").status_code in (401, 403)
    assert c.post("/reviews/x", json={"action": "reject"}).status_code in (401, 403)
    no_queue, _ = client(tmp_path)
    assert no_queue.get("/reviews", headers=AUTH).status_code == 503


def test_returns_are_listed_and_marked_received_once(tmp_path):
    c, tools = client(tmp_path)
    c.post("/message", json={"message": LABELS[7]["message"]}, headers=AUTH)
    [r] = c.get("/returns", headers=AUTH).json()
    assert r["status"] == "awaiting_return"
    assert c.post(f"/returns/{r['refund_id']}/received", headers=AUTH).json()["status"] == "done"
    assert c.get("/returns", headers=AUTH).json() == []
    assert c.post(f"/returns/{r['refund_id']}/received", headers=AUTH).status_code == 409
    assert c.post("/returns/R-9999/received", headers=AUTH).status_code == 404
    assert c.post(f"/returns/{r['refund_id']}/received").status_code in (401, 403)
