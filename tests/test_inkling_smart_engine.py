#!/usr/bin/env python3
"""CPU unit tests for `InklingSmartEngine` sandbox, self-repair, and adaptive consensus."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_smart_engine import (
    InklingSmartEngine,
    classify_smart_route,
    extract_numeric_answer,
    extract_python_blocks,
    run_python_sandbox,
    strip_assert_lines,
)


class _MockGraphEngine:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.last_kwargs = {}

    def generate(self, prompt, **kwargs):
        self.last_kwargs = dict(kwargs)
        txt = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return f"<|message_model|><|content_text|>{txt}<|end_message|>", 20, 90.0, 10.0


def test_sandbox_timeout_and_strip_asserts():
    ok, _, err = run_python_sandbox("while True:\n    pass", timeout=0.3)
    assert not ok and "TimeoutError" in err

    cleaned = strip_assert_lines("def add(a, b):\n    return a + b\n\nassert add(1, 2) == 3\nif __name__ == '__main__':\n    assert add(0, 0) == 0\n")
    assert "assert" not in cleaned and "def add(a, b):" in cleaned


def test_code_self_repair_fixes_bug_on_second_turn():
    bad = "```python\ndef sq(x):\n    return x + 1\nassert sq(3) == 9\n```"
    fixed = "```python\ndef sq(x):\n    return x * x\nassert sq(3) == 9\n```"
    smart = InklingSmartEngine(_MockGraphEngine([bad, fixed]))
    res = smart.solve_code("Write def sq(x):", entry_point="sq", max_repairs=2)
    assert "return x * x" in res and "assert" not in res
    assert smart.last_trace["verified_self"] is True
    assert smart.last_trace["turns"] == 2
    ok, _, _ = run_python_sandbox(res, "assert sq(5) == 25")
    assert ok


def test_math_fast_agree_vs_consensus_recovery():
    # Fast agree on turn 1 -> 1 call only
    agree = "Compute 12 * 13:\n```python\nans = 12 * 13\nprint(ans)\n```\n#### 156"
    mock1 = _MockGraphEngine([agree])
    s1 = InklingSmartEngine(mock1)
    assert s1.solve_math("What is 12*13?") == "#### 156"
    assert mock1.calls == 1 and s1.last_trace["fast_agree"] is True

    # Disagreement on sample 1 -> runs 3 samples, recovers exact Python answer 42
    wrong1 = "Guess 40.\n```python\nprint(42)\n```\n#### 40"
    ok2 = "```python\nprint(42)\n```\n#### 42"
    mock2 = _MockGraphEngine([wrong1, ok2, wrong1])
    s2 = InklingSmartEngine(mock2)
    assert s2.solve_math("Solve:", max_samples=3) == "#### 42"
    assert mock2.calls == 3
    assert extract_numeric_answer("Final: 1,234.00") == "1234"


def test_reasoning_constraint_verification_and_repair():
    bad = "```python\nassert 1 == 2, 'bad constraint'\nprint('FINAL: A,B')\n```"
    fixed = "```python\norder = ['Cache', 'Auth', 'Billing', 'Search', 'Worker']\nassert len(order) == 5\nprint('FINAL:', ', '.join(order))\n```"
    mock = _MockGraphEngine([bad, fixed])
    smart = InklingSmartEngine(mock)
    res = smart.solve_reasoning("Order 5 services:", max_repairs=1)
    assert res == "Cache, Auth, Billing, Search, Worker"
    assert mock.calls == 2
    assert smart.last_trace["verified_self"] is True
    assert smart.last_trace["turns"] == 2
    assert mock.last_kwargs.get("max_thinking_tokens") == max(128, int(768 * 0.55))

    # Unclosed python fence extraction fallback (truncated output)
    blks = extract_python_blocks("Reasoning prose\n```python\ndef f(x):\n    return x + 1")
    assert blks == ["def f(x):\n    return x + 1"]
    assert extract_python_blocks("No code fence at all") == []


def test_code_v2_adversarial_redteam_catches_bug_and_repairs():
    c1_buggy = "```python\ndef safe_div(a, b):\n    return a / b\n```"
    t_adv = (
        "```python\n"
        "def test_1():\n    assert safe_div(10, 2) == 5.0\n"
        "def test_2():\n    assert safe_div(5, 0) is None\n"
        "def test_3():\n    assert safe_div(-6, 3) == -2.0\n"
        "```"
    )
    c1_fixed = "```python\ndef safe_div(a, b):\n    return None if b == 0 else a / b\n```"
    mock = _MockGraphEngine([c1_buggy, t_adv, c1_fixed])
    smart = InklingSmartEngine(mock)
    res = smart.solve_code_v2("Write safe_div(a, b) returning None on zero div:", entry_point="safe_div")
    assert "b == 0" in res
    assert smart.last_trace["mode"] == "code_v2"
    assert smart.last_trace["adv_tests"] == 3
    assert smart.last_trace["c1_score"] == [1, 3]
    assert smart.last_trace["c2_used"] is False


def test_math_v2_dual_sim_disagreement_reconcile():
    sim_a_bad = "```python\nd = 397\nprint('day=397')\nprint('FINAL:', d)\n```"
    sim_b_good = "```python\nd = 355\nprint('day=355')\nprint('FINAL:', d)\n```"
    reconciled = "```python\nd = 355\nprint('verified upfront fee')\nprint('FINAL:', d)\n```"
    mock = _MockGraphEngine([sim_a_bad, sim_b_good, reconciled])
    smart = InklingSmartEngine(mock)
    res = smart.solve_math_v2("Compute breakeven day:")
    assert res == "#### 355"
    assert mock.calls == 3
    assert smart.last_trace["agreed"] is False
    assert smart.last_trace["reconciled"] == "355"


def test_code_v2_falls_back_to_v1_when_adv_suite_empty():
    c1 = "```python\ndef mul(a, b):\n    return a * b\n```"
    bad_adv = "```python\ndef test_1(:\n    broken\n```"  # syntax error -> 0 adv_tests
    v1_bad = "```python\ndef mul(a, b):\n    return a + b\nassert mul(3, 4) == 12\n```"
    v1_fixed = "```python\ndef mul(a, b):\n    return a * b\nassert mul(3, 4) == 12\n```"
    mock = _MockGraphEngine([c1, bad_adv, v1_bad, v1_fixed])
    smart = InklingSmartEngine(mock)
    res = smart.solve_code_v2("Implement def mul(a, b):", entry_point="mul")
    assert "return a * b" in res and "assert" not in res
    assert smart.last_trace["fallback_from_v2"] is True
    assert smart.last_trace["v2_adv_tests"] == 0
    assert smart.last_trace["verified_self"] is True


def test_solve_auto_routing_and_dict_adapter():
    assert classify_smart_route("Implement `def foo(x: int)` in Python") == "code"
    assert classify_smart_route("Trace this Python code:\n```python\nx = [1, 2]\nprint(sum(x))\n```\nWhat is the exact output?") == "tir"
    assert classify_smart_route("Deploy 5 services in slots 1..5 sequentially with constraints:\n1. A before B\n2. C in slot 2") == "reasoning"
    assert classify_smart_route("Calculate the exact maximum integer context L for 3.10 GiB KV cache.") == "math"
    assert classify_smart_route("Summarize what a KV cache is in two sentences.") == "chat"

    class _DictServerAdapter:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt_or_msgs, **kwargs):
            self.calls += 1
            if isinstance(prompt_or_msgs, list):
                if self.calls == 2:
                    return {
                        "raw_text": "<|content_text|>```python\nx = [1, 2]\nprint(sum(x))\n",
                        "answer": "```python\nx = [1, 2]\nprint(sum(x))\n",
                        "n_tokens": 10,
                        "tok_s": 87.0,
                        "prefill_ms": 9.0,
                        "stats": {"finish_reason": "stop"},
                    }
                return {
                    "raw_text": "<|content_text|>Verified output is 3.",
                    "answer": "Verified output is 3.",
                    "n_tokens": 6,
                    "tok_s": 87.0,
                    "prefill_ms": 4.0,
                    "stats": {"finish_reason": "eos"},
                }
            return {"answer": "KV cache stores attention keys and values.", "thinking": ""}

    adapter = _DictServerAdapter()
    smart = InklingSmartEngine(adapter)
    out = smart.solve_auto("Explain KV caching briefly.")
    assert "KV cache stores" in out
    assert smart.last_trace["route"] == "chat"
    assert adapter.calls == 1

    out_tir = smart.solve_auto("Trace this Python code:\n```python\nx = [1, 2]\nprint(sum(x))\n```\nWhat is the exact output?")
    assert "3" in out_tir
    assert smart.last_trace["route"] == "tir"
    assert smart.last_trace["tool_calls"][0]["stdout"] == "3"
