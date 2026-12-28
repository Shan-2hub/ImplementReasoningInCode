from __future__ import annotations
from collections import deque
import json

class FakeModel:
    model = "fake-test-model"
    def __init__(self, responses):
        self.responses = deque(responses)
        self.calls = []
    def complete_json(self, messages, temperature=0.0, max_tokens=700, call_type="model"):
        self.calls.append({"messages":messages,"temperature":temperature,"call_type":call_type})
        value = self.responses.popleft()
        return {"data":value,"trace":{"event":"model_call","call_type":call_type,"status":"success","temperature":temperature}}

def structured(answer="42"):
    return {"reasoning_steps":["Use the stated arithmetic operation."],"answer":answer}
