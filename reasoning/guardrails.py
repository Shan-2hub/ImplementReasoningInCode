from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from typing import Callable, TypeVar
T = TypeVar("T")

class BudgetExceeded(ValueError): pass
class StepLimitExceeded(RuntimeError): pass
class OutputRejected(ValueError): pass

def enforce_token_budget(estimated_tokens: int, limit: int) -> None:
    if isinstance(estimated_tokens, bool) or not isinstance(estimated_tokens, int) or estimated_tokens < 0:
        raise ValueError("estimated_tokens must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if estimated_tokens > limit:
        raise BudgetExceeded(f"BUDGET_REJECTED: {estimated_tokens} > {limit}")

def enforce_step_limit(step: int, limit: int) -> None:
    if step >= limit:
        raise StepLimitExceeded(f"STEP_LIMIT: stopped after max_steps={limit}")

def retry_call(fn: Callable[[], T], max_attempts: int = 3,
               base_delay: float = 0.25, sleep: Callable[[float], None] = time.sleep,
               on_retry: Callable[[int, float, str], None] | None = None) -> T:
    if not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be between 1 and 5")
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            # Retry only transient-looking transport/rate-limit/server failures.
            status = getattr(exc, "status_code", None)
            name = type(exc).__name__.lower()
            transient = status in (408, 409, 429, 500, 502, 503, 504) or any(
                x in name for x in ("timeout", "connection", "ratelimit", "internalserver")
            )
            if not transient or attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            if on_retry:
                on_retry(attempt, delay, type(exc).__name__)
            sleep(delay)
    raise RuntimeError("unreachable retry state")

def quarantine(value: object, reason: str, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    path = directory / "rejected_output.json"
    path.write_text(json.dumps({
        "status": "QUARANTINED", "reason": reason,
        "sha256": digest, "raw_payload_stored": False
    }, indent=2), encoding="utf-8")
    return path
