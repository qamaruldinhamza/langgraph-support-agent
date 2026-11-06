from support_agent.budget import RunBudget


def test_same_tool_same_args_is_a_loop():
    b = RunBudget()
    assert b.charge_tool("lookup_order", {"order_id": "T-1001"}) is None
    reason = b.charge_tool("lookup_order", {"order_id": "T-1001"})
    assert reason and reason.startswith("loop:")


def test_same_tool_different_args_is_fine():
    b = RunBudget()
    assert b.charge_tool("lookup_order", {"order_id": "T-1001"}) is None
    assert b.charge_tool("lookup_order", {"order_id": "T-1002"}) is None


def test_tool_call_budget():
    b = RunBudget(max_tool_calls=2)
    b.charge_tool("a", {"x": 1}); b.charge_tool("a", {"x": 2})
    assert "tool call budget" in b.charge_tool("a", {"x": 3})


def test_once_tripped_everything_is_blocked():
    b = RunBudget(max_tool_calls=1)
    b.charge_tool("a", {}); b.charge_tool("b", {})
    assert b.charge_llm() == b.tripped


def test_token_budget():
    b = RunBudget(max_tokens=100)
    assert b.charge_llm() is None
    b.record_tokens(150)
    assert "token budget" in b.charge_llm()
