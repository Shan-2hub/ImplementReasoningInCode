import pytest
from reasoning.core import ReasoningEngine, ValidationError, ReasoningError
from reasoning.schemas import StructuredResult
from reasoning.guardrails import BudgetExceeded, StepLimitExceeded, enforce_token_budget, enforce_step_limit, retry_call, quarantine
from tests.fakes import FakeModel, structured

def test_structured_success():
    engine = ReasoningEngine(FakeModel([structured()]), trace_dir="traces/test")
    result = engine.structured("What is 40 + 2?")
    assert result["answer"] == "42"
    assert len(result["reasoning_steps"]) == 1

def test_structured_rejects_invalid_shape():
    engine = ReasoningEngine(FakeModel([{"reasoning_steps":"not a list","answer":"42"}]), trace_dir="traces/test")
    with pytest.raises(ValidationError):
        engine.structured("Question?")

def test_schema_rejects_empty_answer():
    with pytest.raises(ValueError):
        StructuredResult.from_dict({"reasoning_steps":["step"],"answer":" "})

def test_self_consistency_majority_vote_and_temperature():
    samples = [structured("42"),structured("42"),structured("43"),structured("42"),structured("43")]
    engine = ReasoningEngine(FakeModel(samples), trace_dir="traces/test")
    result = engine.self_consistency("What is 17 + 25?", n=5, temperature=.8)
    assert result["answer"] == "42"
    assert result["confidence"] == .6
    assert result["votes"] == {"42":3,"43":2}
    assert all(call["temperature"] == .8 for call in engine.model.calls)

def test_self_consistency_requires_five_samples():
    engine = ReasoningEngine(FakeModel([]), trace_dir="traces/test")
    with pytest.raises(ValueError):
        engine.self_consistency("Question", n=3)

def test_react_uses_tool_and_stops_on_finish():
    model = FakeModel([
        {"thought":"Compute the expression using the calculator tool.","action":"calculator","action_input":"(18+6)*3"},
        {"thought":"The tool returned the result needed to answer.","action":"finish","action_input":"","answer":"72"}
    ])
    engine = ReasoningEngine(model, trace_dir="traces/test")
    result = engine.react("Calculate (18 + 6) * 3")
    assert result["answer"] == "72"
    assert result["transcript"][0]["observation"] == "72"
    assert result["termination"] == "finish"

def test_react_rejects_invalid_action():
    engine = ReasoningEngine(FakeModel([{"thought":"x","action":"delete_everything","action_input":""}]), trace_dir="traces/test")
    with pytest.raises(ValidationError):
        engine.react("Do something")

def test_react_fails_at_step_limit():
    repeated = [{"thought":"Need another check.","action":"calculator","action_input":"1+1"}] * 2
    engine = ReasoningEngine(FakeModel(repeated), trace_dir="traces/test", max_react_steps=2)
    with pytest.raises(ReasoningError, match="REACT_STEP_LIMIT"):
        engine.react("Find an answer")

def test_verifier_passes_supported_answer():
    candidate = structured("42")
    engine = ReasoningEngine(FakeModel([{"passed":True,"reason":"The steps support the answer.","unsupported_claims":[]}]), trace_dir="traces/test")
    result = engine.verify("What is 40 + 2?", candidate)
    assert result["passed"] is True

def test_verifier_fails_unsupported_answer():
    engine = ReasoningEngine(FakeModel([{"passed":False,"reason":"The arithmetic does not support 99.","unsupported_claims":["answer 99"]}]), trace_dir="traces/test")
    result = engine.verify("What is 40 + 2?", structured("99"))
    assert result["passed"] is False

def test_verifier_rejects_invalid_candidate_before_model_call():
    model = FakeModel([])
    engine = ReasoningEngine(model, trace_dir="traces/test")
    with pytest.raises(ValidationError):
        engine.verify("Question", {"reasoning_steps":[],"answer":"42"})
    assert len(model.calls) == 0

def test_budget_guard():
    enforce_token_budget(10,10)
    with pytest.raises(BudgetExceeded):
        enforce_token_budget(11,10)

def test_step_limit_guard():
    enforce_step_limit(0,2)
    with pytest.raises(StepLimitExceeded):
        enforce_step_limit(2,2)

def test_retry_retries_transient_and_recovers():
    state = {"n":0}; delays=[]
    class RateLimitError(Exception):
        status_code = 429
    def operation():
        state["n"] += 1
        if state["n"] < 3:
            raise RateLimitError("rate limited")
        return "ok"
    assert retry_call(operation, max_attempts=3, sleep=delays.append) == "ok"
    assert delays == [.25,.5]

def test_quarantine_stores_digest_not_raw_payload(tmp_path):
    p = quarantine({"secret":"not-to-store"}, "invalid schema", tmp_path)
    text = p.read_text()
    assert "not-to-store" not in text
    assert '"raw_payload_stored": false' in text
