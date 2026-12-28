from __future__ import annotations
import json, os, time
from typing import Any
from .guardrails import retry_call, enforce_token_budget

class OpenAIReasoningClient:
    """OpenAI Chat Completions adapter. API key is read only from environment."""
    def __init__(self, model: str | None = None, timeout: float | None = None,
                 max_retries: int | None = None, trace_dir: str = "traces"):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI SDK is missing. Run python -m pip install -r requirements.txt") from exc
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Set it in your shell; do not put it in source.")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = timeout or float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
        self.max_retries = max_retries if max_retries is not None else int(os.getenv("OPENAI_MAX_RETRIES", "2"))
        self.trace_dir = trace_dir
        self.client = OpenAI(api_key=api_key, timeout=self.timeout, max_retries=0)

    def complete_json(self, messages: list[dict[str, str]], temperature: float = 0.0,
                      max_tokens: int = 700, call_type: str = "model") -> dict[str, Any]:
        # Conservative character-based preflight estimate; exact provider token framing varies.
        estimated = sum(len(m.get("content", "")) for m in messages) // 3 + max_tokens
        budget = int(os.getenv("MAX_PROMPT_TOKENS", "6000"))
        enforce_token_budget(estimated, budget)
        started = time.perf_counter()
        retry_events = []
        def on_retry(attempt: int, delay: float, error: str):
            retry_events.append({"attempt": attempt, "delay_seconds": delay, "error": error})
        def invoke():
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=messages,
                max_tokens=max_tokens,
                timeout=self.timeout,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("empty model response")
            return json.loads(content), response
        result, response = retry_call(invoke, self.max_retries + 1, on_retry=on_retry)
        elapsed = time.perf_counter() - started
        trace = {
            "event": "model_call", "call_type": call_type, "model": self.model,
            "temperature": temperature, "prompt_estimate_tokens": estimated,
            "usage": {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                "completion_tokens": getattr(response.usage, "completion_tokens", None),
                "total_tokens": getattr(response.usage, "total_tokens", None),
            },
            "latency_seconds": round(elapsed, 4), "retries": retry_events,
            "status": "success"
        }
        return {"data": result, "trace": trace}
