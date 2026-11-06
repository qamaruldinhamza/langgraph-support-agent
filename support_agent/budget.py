import json
from dataclasses import dataclass, field


@dataclass
class RunBudget:
    max_tool_calls: int = 6
    max_llm_calls: int = 8
    max_tokens: int = 20_000

    tool_calls: int = 0
    llm_calls: int = 0
    tokens: int = 0
    seen: set[str] = field(default_factory=set)
    tripped: str | None = None

    def _trip(self, reason: str) -> str:
        if self.tripped is None:
            self.tripped = reason
        return self.tripped

    def charge_tool(self, name: str, args: dict) -> str | None:
        if self.tripped:
            return self.tripped
        key = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
        if key in self.seen:
            return self._trip(f"loop: {name} called twice with the same arguments")
        if self.tool_calls >= self.max_tool_calls:
            return self._trip(f"tool call budget exceeded ({self.max_tool_calls})")
        self.seen.add(key)
        self.tool_calls += 1
        return None

    def charge_llm(self, total_tokens: int = 0) -> str | None:
        if self.tripped:
            return self.tripped
        if self.llm_calls >= self.max_llm_calls:
            return self._trip(f"LLM call budget exceeded ({self.max_llm_calls})")
        if self.tokens >= self.max_tokens:
            return self._trip(f"token budget exceeded ({self.max_tokens})")
        self.llm_calls += 1
        return None

    def record_tokens(self, total_tokens: int) -> None:
        self.tokens += total_tokens

    def snapshot(self) -> dict:
        return {
            "tool_calls": self.tool_calls, "llm_calls": self.llm_calls,
            "tokens": self.tokens, "tripped": self.tripped,
        }
