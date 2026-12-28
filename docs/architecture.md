# Architecture

- `reasoning/client.py`: OpenAI Chat Completions adapter, JSON mode, timeout, transient retry, prompt budget preflight, usage/latency trace.
- `reasoning/core.py`: structured response, n=5 self-consistency, ReAct calculator loop, independent verifier.
- `reasoning/schemas.py`: typed response validation.
- `reasoning/guardrails.py`: budget, step limit, retry and digest-only quarantine.
- `reasoning/benchmark.py`: fixed 20-item arithmetic/logic dataset and three-way scoring.
- `scripts/`: one runnable command per task plus combined runner.
- `tests/`: offline deterministic tests using a fake model; no API key required.

The benchmark makes 140 model calls: 20 plain + 20 structured + 100 self-consistency samples. The verifier and ReAct scripts are separate. API costs depend on actual token usage and model pricing.
