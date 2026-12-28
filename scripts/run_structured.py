import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_engine, print_json
engine = make_engine()
print_json(engine.structured("A shop sells 3 pens for $6. What is the price of 8 pens at the same rate?"))
