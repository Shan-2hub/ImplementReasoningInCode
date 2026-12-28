import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_engine, print_json
from reasoning.benchmark import run_benchmark

def main():
    engine = make_engine()
    print("TASK 1 — STRUCTURED REASONING")
    print_json(engine.structured("A shop sells 3 pens for $6. What is the price of 8 pens at the same rate?"))
    print("\nTASK 2 — SELF-CONSISTENCY")
    print_json(engine.self_consistency("What is 17 + 25?", n=5, temperature=0.8))
    print("\nTASK 3 — REACT")
    print_json(engine.react("Calculate (18 + 6) * 3, then give the result."))
    print("\nTASK 4 — VERIFIER")
    candidate = engine.structured("What is 19 + 23?")
    print_json({"candidate":candidate,"verification":engine.verify("What is 19 + 23?",candidate)})
    print("\nTASK 5 — BENCHMARK (20 questions; 5 samples each for self-consistency)")
    print_json(run_benchmark(engine))
if __name__ == "__main__":
    main()
