#!/usr/bin/env python3
"""CPU unit tests for Track C: InterleavedTIRRunner."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_tir import InterleavedTIRRunner


class _MockEngine:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []
        self.last_stats = {}

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        idx = len(self.calls) - 1
        raw, fin = self.turns[idx]
        self.last_stats = {"finish_reason": fin}
        return raw, 20, 85.0, 12.0


def test_tir_executes_python_scratchpad_and_feeds_stdout():
    eng = _MockEngine(
        [
            ("<|content_text|>Let me verify:\n```python\nx = sum(i * i for i in range(1, 5))\nprint(x)", "stop"),
            ("<|content_text|>Verified output is 30.\n#### 30", "stop"),
        ]
    )
    runner = InterleavedTIRRunner(eng, max_tool_turns=2)
    ans, tok, _, _ = runner.generate("Sum of squares 1..4?")
    assert "30" in ans
    assert tok == 40
    assert len(runner.last_trace["tool_calls"]) == 1
    assert runner.last_trace["tool_calls"][0]["ok"] is True
    assert runner.last_trace["tool_calls"][0]["stdout"] == "30"
    assert "[Python Sandbox Output]" in eng.calls[1][0][-1]["content"]
    assert "30" in eng.calls[1][0][-1]["content"]


def test_tir_feeds_traceback_for_self_repair():
    eng = _MockEngine(
        [
            ("<|content_text|>```python\nprint(1 / 0)\n```", "eos"),
            ("<|content_text|>Fixed divisor.\n#### 5", "eos"),
        ]
    )
    runner = InterleavedTIRRunner(eng, max_tool_turns=2)
    ans, _, _, _ = runner.generate("Compute safe value")
    assert "#### 5" in ans
    assert len(runner.last_trace["tool_calls"]) == 1
    assert runner.last_trace["tool_calls"][0]["ok"] is False
    assert "ZeroDivisionError" in eng.calls[1][0][-1]["content"]


def test_tir_passthrough_when_no_python_block():
    eng = _MockEngine([("<|content_text|>Direct answer #### 42", "eos")])
    runner = InterleavedTIRRunner(eng, max_tool_turns=2)
    ans, _, _, _ = runner.generate("What is 6*7?")
    assert "#### 42" in ans
    assert runner.last_trace["tool_calls"] == []
    assert len(eng.calls) == 1


def test_tir_supports_dict_server_adapter():
    class _DictEngine:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "raw_text": "<|content_text|>```python\nx = [1, 2, 3]\nprint(sum(x))\n",
                    "answer": "```python\nx = [1, 2, 3]\nprint(sum(x))\n",
                    "n_tokens": 12,
                    "tok_s": 88.0,
                    "prefill_ms": 10.0,
                    "stats": {"finish_reason": "stop"},
                }
            return {
                "raw_text": "<|content_text|>The sum is 6.",
                "answer": "The sum is 6.",
                "n_tokens": 8,
                "tok_s": 87.0,
                "prefill_ms": 5.0,
                "stats": {"finish_reason": "eos"},
            }

    eng = _DictEngine()
    runner = InterleavedTIRRunner(eng, max_tool_turns=2)
    ans, tot_tok, avg_ts, _ = runner.generate("Trace sum:")
    assert "6" in ans
    assert tot_tok == 20
    assert avg_ts == 87.5
    assert runner.last_trace["tool_calls"][0]["stdout"] == "6"
