Live execution creates `reasoning_trace.jsonl` and `benchmark_results.json`.
The repository starts with no fabricated live model traces. Run the scripts with
your own `OPENAI_API_KEY` to generate provider-backed evidence. Pytest uses a
fake model solely for offline correctness tests.
