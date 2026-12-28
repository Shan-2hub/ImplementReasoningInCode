from __future__ import annotations
import json, re, time
from pathlib import Path
from typing import Any, Protocol
from .schemas import StructuredResult
from .guardrails import enforce_step_limit, quarantine, OutputRejected

class ReasoningError(RuntimeError): pass
class ValidationError(ValueError): pass

class JSONModel(Protocol):
    def complete_json(self, messages: list[dict[str, str]], temperature: float = 0.0,
                      max_tokens: int = 700, call_type: str = "model") -> dict[str, Any]: ...

class ReasoningEngine:
    def __init__(self, model: JSONModel, trace_dir: str = "traces",
                 max_reasoning_steps: int = 8, max_react_steps: int = 6):
        self.model = model
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.max_reasoning_steps = max_reasoning_steps
        self.max_react_steps = max_react_steps
        self.events: list[dict[str, Any]] = []

    def _record(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        path = self.trace_dir / "reasoning_trace.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _call(self, messages, temperature=0.0, call_type="model"):
        result = self.model.complete_json(messages, temperature=temperature, call_type=call_type)
        self._record(result["trace"])
        return result["data"]

    def structured(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be non-empty text")
        data = self._call([
            {"role":"system","content":
             "Solve the user's task. Return JSON with exactly reasoning_steps (array of concise, externally checkable rationale statements; do not reveal private hidden chain-of-thought) and answer (string). Keep steps brief and factual."},
            {"role":"user","content":question}
        ], temperature=0.2, call_type="structured_reasoning")
        try:
            parsed = StructuredResult.from_dict(data, self.max_reasoning_steps).to_dict()
        except Exception as exc:
            quarantine(data, str(exc), self.trace_dir / "quarantine")
            raise ValidationError(f"structured output rejected: {exc}") from exc
        self._record({"event":"structured_validation","status":"passed","step_count":len(parsed["reasoning_steps"])})
        return parsed

    def self_consistency(self, question: str, n: int = 5, temperature: float = 0.8) -> dict[str, Any]:
        if n != 5:
            raise ValueError("assessment requires exactly n=5 samples")
        votes: dict[str, int] = {}
        samples = []
        for i in range(n):
            enforce_step_limit(i, n)
            sample = self.structured(question) if temperature == 0 else self._structured_at_temperature(question, temperature)
            answer = sample["answer"].strip()
            key = answer.casefold()
            votes[key] = votes.get(key, 0) + 1
            samples.append({"sample": i+1, "answer": answer, "reasoning_steps": sample["reasoning_steps"]})
        winner_key, winner_count = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[0]
        winner = next(s["answer"] for s in samples if s["answer"].casefold() == winner_key)
        result = {"answer":winner,"confidence":winner_count/n,"votes":votes,"vote_spread":dict(sorted(votes.items(), key=lambda x:(-x[1],x[0]))),
                  "samples":samples,"n":n,"temperature":temperature}
        self._record({"event":"self_consistency","n":n,"temperature":temperature,"votes":votes,"winner":winner,"confidence":winner_count/n})
        return result

    def _structured_at_temperature(self, question: str, temperature: float) -> dict[str, Any]:
        data = self._call([
            {"role":"system","content":"Return JSON with reasoning_steps (array of concise, externally checkable rationale statements; do not reveal private hidden chain-of-thought) and answer (string)."},
            {"role":"user","content":question}
        ], temperature=temperature, call_type="self_consistency_sample")
        try:
            return StructuredResult.from_dict(data, self.max_reasoning_steps).to_dict()
        except Exception as exc:
            quarantine(data, str(exc), self.trace_dir / "quarantine")
            raise ValidationError(f"sample rejected: {exc}") from exc

    @staticmethod
    def calculator(expression: str) -> str:
        # Only integer arithmetic expressions, no names/calls/attributes.
        if not re.fullmatch(r"[0-9+\-*/(). %]+", expression):
            raise ValueError("calculator accepts arithmetic characters only")
        try:
            value = eval(expression, {"__builtins__": {}}, {})
        except Exception as exc:
            raise ValueError("invalid arithmetic expression") from exc
        if not isinstance(value, (int, float)) or abs(value) > 10**12:
            raise ValueError("calculator result out of range")
        return str(value)

    def react(self, question: str) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must be non-empty")
        transcript = []
        for step in range(self.max_react_steps):
            enforce_step_limit(step, self.max_react_steps)
            data = self._call([
                {"role":"system","content":
                 "You are a ReAct agent. Return JSON with thought (brief rationale, not hidden chain-of-thought), action (calculator or finish), action_input (arithmetic expression or final answer), and answer (string; required only for finish). Use calculator for arithmetic. Finish only when you have enough evidence."},
                {"role":"user","content":f"Task: {question}\nPrevious transcript: {json.dumps(transcript)}\nChoose next step."}
            ], temperature=0.0, call_type="react_step")
            thought = data.get("thought")
            action = data.get("action")
            action_input = data.get("action_input", "")
            if not isinstance(thought, str) or not thought.strip() or action not in ("calculator","finish"):
                quarantine(data, "invalid ReAct action schema", self.trace_dir / "quarantine")
                raise ValidationError("invalid ReAct action schema")
            event = {"step":step+1,"thought":thought,"action":action,"action_input":action_input}
            if action == "finish":
                answer = data.get("answer")
                if not isinstance(answer, str) or not answer.strip():
                    raise ValidationError("finish action requires a non-empty answer")
                event["observation"] = "TERMINATED"
                transcript.append(event)
                self._record({"event":"react","transcript":transcript,"status":"terminated"})
                return {"answer":answer,"transcript":transcript,"termination":"finish"}
            observation = self.calculator(action_input)
            event["observation"] = observation
            transcript.append(event)
            self._record({"event":"react_step","step":step+1,"action":action,"observation":observation})
        self._record({"event":"react","status":"step_limit","max_steps":self.max_react_steps})
        raise ReasoningError(f"REACT_STEP_LIMIT: no finish action within {self.max_react_steps} steps")

    def verify(self, question: str, candidate: dict[str, Any]) -> dict[str, Any]:
        # Validate locally before spending a second model call.
        try:
            parsed = StructuredResult.from_dict(candidate, self.max_reasoning_steps).to_dict()
        except Exception as exc:
            quarantine(candidate, str(exc), self.trace_dir / "quarantine")
            raise ValidationError(f"candidate rejected before verification: {exc}") from exc
        data = self._call([
            {"role":"system","content":
             "Act as an independent verifier. Check whether the proposed answer follows from the concise supplied rationale and addresses the question. Return JSON: passed (boolean), reason (short string), unsupported_claims (array of strings). Be strict; do not invent evidence."},
            {"role":"user","content":json.dumps({"question":question,"candidate":parsed})}
        ], temperature=0.0, call_type="independent_verifier")
        passed = data.get("passed")
        reason = data.get("reason")
        unsupported = data.get("unsupported_claims", [])
        if not isinstance(passed, bool) or not isinstance(reason, str) or not isinstance(unsupported, list):
            quarantine(data, "invalid verifier response schema", self.trace_dir / "quarantine")
            raise ValidationError("invalid verifier response schema")
        result = {"passed":passed,"reason":reason,"unsupported_claims":unsupported}
        self._record({"event":"verification_result",**result})
        return result
