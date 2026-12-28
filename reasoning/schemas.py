from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass
class StructuredResult:
    reasoning_steps: list[str]
    answer: str

    @classmethod
    def from_dict(cls, value: Any, max_steps: int = 8) -> "StructuredResult":
        if not isinstance(value, dict):
            raise ValueError("response must be a JSON object")
        steps = value.get("reasoning_steps")
        answer = value.get("answer")
        if not isinstance(steps, list) or not steps or len(steps) > max_steps:
            raise ValueError(f"reasoning_steps must contain 1..{max_steps} items")
        if not all(isinstance(s, str) and s.strip() for s in steps):
            raise ValueError("every reasoning step must be non-empty text")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be non-empty text")
        if len(answer) > 1000 or any(len(s) > 1000 for s in steps):
            raise ValueError("response field exceeds maximum length")
        return cls([s.strip() for s in steps], answer.strip())

    def to_dict(self) -> dict[str, Any]:
        return {"reasoning_steps": self.reasoning_steps, "answer": self.answer}
