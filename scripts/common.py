from __future__ import annotations
import json, os
from pathlib import Path
from dotenv import load_dotenv
from reasoning.client import OpenAIReasoningClient
from reasoning.core import ReasoningEngine

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

def make_engine(max_react_steps: int = 6):
    model = OpenAIReasoningClient()
    return ReasoningEngine(model, trace_dir=str(ROOT / "traces"),
                           max_reasoning_steps=int(os.getenv("MAX_REASONING_STEPS","8")),
                           max_react_steps=max_react_steps)

def print_json(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))
