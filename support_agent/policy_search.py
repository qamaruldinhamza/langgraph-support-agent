import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"

STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "i", "my", "me", "to", "of", "and", "or",
    "for", "in", "on", "it", "you", "your", "can", "how", "what", "when", "we", "if", "at",
    "be", "have", "has", "with", "that", "this", "get", "so", "not", "no", "up", "out",
}


@dataclass(frozen=True)
class Passage:
    source: str
    heading: str
    text: str


def _words(text: str) -> set[str]:
    words: list[Any] = re.findall(r"[a-z0-9$]+", text.lower())
    return {w.rstrip("s") for w in words if w not in STOPWORDS and len(w) > 1}


def load_passages(policy_dir: Path = POLICY_DIR) -> list[Passage]:
    passages = []
    for path in sorted(policy_dir.glob("*.md")):
        title, heading, buf = path.stem, "", []
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                if buf:
                    passages.append(Passage(path.name, heading, "\n".join(buf).strip()))
                heading, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        if buf:
            passages.append(Passage(path.name, heading, "\n".join(buf).strip()))
    return [p for p in passages if p.text]


def search_policy(query: str, top_k: int = 2, passages: list[Passage] | None = None) -> list[Passage]:
    passages = passages if passages is not None else load_passages()
    q = _words(query)
    scored = []
    for p in passages:
        score = len(q & _words(p.heading)) * 2 + len(q & _words(p.text))
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    return [p for _, p in scored[:top_k]]
