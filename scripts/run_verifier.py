import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_engine, print_json
engine = make_engine()
candidate = engine.structured("What is 19 + 23?")
print("CANDIDATE:")
print_json(candidate)
print("VERIFIER:")
print_json(engine.verify("What is 19 + 23?", candidate))
