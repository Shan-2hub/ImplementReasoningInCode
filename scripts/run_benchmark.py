import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_engine, print_json
from reasoning.benchmark import run_benchmark
engine = make_engine()
print_json(run_benchmark(engine))
