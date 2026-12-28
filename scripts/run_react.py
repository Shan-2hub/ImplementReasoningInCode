import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_engine, print_json
engine = make_engine(max_react_steps=6)
print_json(engine.react("Calculate (18 + 6) * 3, then give the result."))
