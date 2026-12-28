# Topic 3 — Implement Reasoning in Code

**Live project showcase:** https://implement-reasoning-in-code-shan-2hubs-projects.vercel.app

> The hosted page documents the implementation. Run the Python reasoning engine locally using the instructions below; live model calls require your own OpenAI API key.

A practical OpenAI-backed reasoning assessment covering structured outputs, self-consistency, ReAct tool use, independent verification, and a 20-item benchmark.

## What is implemented

1. **Structured reasoning:** JSON `{reasoning_steps: [...], answer: ...}` with strict schema validation and digest-only quarantine on invalid output. Steps are concise, externally checkable rationale summaries, not private hidden chain-of-thought.
2. **Self-consistency:** exactly five independent samples at temperature `0.8`, normalized answer tally, majority winner, confidence and vote spread.
3. **ReAct:** model chooses `calculator` or `finish`; calculator is a restricted arithmetic tool. Every action has an observation and the loop terminates only on `finish` or a hard step cap.
4. **Verifier:** a second independent model call checks a candidate answer against the question and supplied rationale, returning pass/fail, reason and unsupported claims.
5. **Benchmark:** 20 arithmetic/logic questions scored with plain prompting, structured reasoning and self-consistency.

## Setup — Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your own key to `.env`:
```text
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```
Never commit `.env`, paste keys into chat, or include a key in screenshots. The `.env` file is ignored by Git.

## Run each task

```powershell
python scripts/run_structured.py
python scripts/run_self_consistency.py
python scripts/run_react.py
python scripts/run_verifier.py
python scripts/run_benchmark.py
```

Run the full assessment:
```powershell
python scripts/run_all.py
```

Run tests (no API key or network required):
```powershell
python -m pytest -q
```

## Offline test result

Latest package validation: `15 passed in 0.08s` (offline fake-model tests; no API key or network required). The tests cover structured-output success/failure, five-sample voting, ReAct tool/termination behavior, verifier pass/fail, budget and step limits, retry behavior, and digest-only quarantine.

## Guardrails and traces

The OpenAI adapter uses a per-request timeout, bounded exponential retry for transient errors, a conservative prompt-budget preflight, and structured JSON response mode. Core loops have hard step caps. Invalid model outputs are rejected before being returned; quarantine stores only a SHA-256 digest and reason, not raw payload. Keys are read from environment only.

JSONL model/tool traces are written to `traces/reasoning_trace.jsonl`. The benchmark writes `traces/benchmark_results.json`. Each model trace includes call type, model, temperature, estimated prompt tokens, provider-reported usage when available, latency, retry events and status. Do not put personal data in prompts or traces.

## Important evaluation note

Unit tests use a deterministic fake model to verify the program logic without network calls or API charges. The actual assessment scripts use the real OpenAI client and model. A live run requires your own `OPENAI_API_KEY` and will incur provider usage charges. The benchmark's 20 questions invoke one plain call, one structured call and five self-consistency calls per item (140 model calls total), so run it only when ready.

## 300-word reflection

This project makes model reasoning inspectable at the application boundary without treating a free-form explanation as proof that an answer is correct. Structured reasoning asks the model for a JSON object containing a short list of externally checkable rationale statements and a final answer. The schema validator checks the response before the caller can use it. Invalid content is rejected and a digest-only quarantine record is written so the failure can be investigated without retaining potentially sensitive raw output.

Self-consistency runs five independent samples at temperature 0.8. Answers are normalized for case and surrounding whitespace, counted, and ranked. The returned confidence is the winning vote share, not a calibrated probability. The complete vote spread is retained in the trace so a close result can be distinguished from a unanimous one.

The ReAct implementation alternates a concise rationale, a tool action, and an observation. It exposes a restricted arithmetic calculator rather than arbitrary Python execution. The loop stops only when the model selects the explicit finish action, or it fails safely when the configured step limit is reached. The verifier is a separate model call that reviews the question, proposed answer, and supplied rationale. It returns a Boolean decision, a short reason, and any unsupported claims. This is an additional check, not a mathematical proof or guarantee against model error.

The benchmark uses twenty arithmetic and logic questions. It records accuracy for plain prompting, structured reasoning, and self-consistency. Latency and token usage are collected from provider responses where available. Results depend on model version, sampling, and network conditions, so a single run should not be treated as a universal ranking.

Operational controls include request timeouts, bounded retries with exponential backoff, a prompt-budget preflight, loop limits, strict response validation, digest-only quarantine, and environment-based secret handling. Tests use a fake model to exercise success and failure paths without API charges. Live execution remains necessary to produce model-specific benchmark evidence. Future improvements include calibrated confidence, a broader benchmark set, adversarial verifier tests, and richer cost reporting.
