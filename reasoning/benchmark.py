from __future__ import annotations
import json, re, time
from pathlib import Path
from typing import Callable
from .core import ReasoningEngine

ITEMS = [
    ("What is 17 + 25?", "42"),
    ("What is 9 * 8?", "72"),
    ("What is 144 / 12?", "12"),
    ("What is 63 - 28?", "35"),
    ("What is (7 + 5) * 3?", "36"),
    ("What is 15% of 200?", "30"),
    ("If 4 notebooks cost $12, what is the cost of 7 notebooks at the same rate?", "21"),
    ("A train travels 60 km in 1.5 hours. What is its average speed in km/h?", "40"),
    ("What is the next number: 2, 4, 8, 16, ?", "32"),
    ("If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops Lazzies?", "Yes"),
    ("A box has 3 red and 2 blue balls. How many balls are there?", "5"),
    ("What is 5 squared plus 3?", "28"),
    ("If today is Monday, what day is 10 days later?", "Thursday"),
    ("A $80 item is discounted by 25%. What is the sale price?", "60"),
    ("What is the greatest common divisor of 18 and 24?", "6"),
    ("What is 2/3 of  thirty?", "20"),
    ("A rectangle has length 9 and width 4. What is its perimeter?", "26"),
    ("If x + 7 = 19, what is x?", "12"),
    ("How many minutes are in 2.5 hours?", "150"),
    ("A number doubled and then increased by 6 is 20. What is the number?", "7"),
]

def normalize(value: str) -> str:
    value = value.strip().casefold().replace("$", "").replace(",", "")
    value = re.sub(r"\s+", " ", value)
    return value.rstrip(". ")

def run_benchmark(engine: ReasoningEngine, trace_dir: str = "traces") -> dict:
    results = {name: [] for name in ("plain","structured","self_consistency")}
    for idx, (question, expected) in enumerate(ITEMS, 1):
        plain = engine._call([
            {"role":"system","content":"Answer the arithmetic or logic question. Return a JSON object with one string field named answer. Keep the answer concise."},
            {"role":"user","content":question}
        ], temperature=0.0, call_type="benchmark_plain")
        plain_answer = str(plain.get("answer",""))
        structured = engine.structured(question)
        consistent = engine.self_consistency(question, n=5, temperature=0.8)
        for name, answer in (("plain",plain_answer),("structured",structured["answer"]),("self_consistency",consistent["answer"])):
            results[name].append({"item":idx,"question":question,"expected":expected,"answer":answer,
                                  "correct":normalize(answer)==normalize(expected)})
    summary = {}
    for name, rows in results.items():
        correct = sum(r["correct"] for r in rows)
        summary[name] = {"correct":correct,"total":len(rows),"accuracy":round(correct/len(rows),3),"items":rows}
    output = {"benchmark":"20 arithmetic/logic items","model":getattr(engine.model,"model","configured-model"),
              "self_consistency_n":5,"self_consistency_temperature":0.8,"strategies":summary}
    Path(trace_dir).mkdir(parents=True, exist_ok=True)
    Path(trace_dir, "benchmark_results.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    return output
