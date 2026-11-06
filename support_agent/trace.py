import json
import time
import uuid
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


class Trace:
    def __init__(self, message: str):
        self.run_id = uuid.uuid4().hex[:8]
        self.message = message
        self.events: list[dict] = []
        self.started = time.time()

    def tool(self, name: str, args: dict, result_summary: str) -> None:
        self.events.append({"type": "tool", "name": name, "args": args, "result": result_summary})

    def note(self, kind: str, **data) -> None:
        self.events.append({"type": kind, **data})

    def tool_names(self) -> list[str]:
        return [e["name"] for e in self.events if e["type"] == "tool"]

    def save(self, extra: dict | None = None, runs_dir: Path = RUNS_DIR) -> Path:
        runs_dir.mkdir(exist_ok=True)
        path = runs_dir / f"{self.run_id}.json"
        payload = {
            "run_id": self.run_id, "message": self.message,
            "seconds": round(time.time() - self.started, 3),
            "events": self.events, **(extra or {}),
        }
        path.write_text(json.dumps(payload, indent=2, default=str))
        return path
