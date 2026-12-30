#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Track C: Interleaved Tool-Integrated Reasoning (`InterleavedTIRRunner`)
=====================================================================
General multi-turn Python scratchpad execution inside `Inkling2GraphEngine`:
  1. Allows Inkling to emit a fenced ```python ... ``` verification script (````\n` stop trigger)
     mid-reasoning whenever tracing code, checking arithmetic, or running self-tests.
  2. Executes the script cleanly via `run_python_sandbox(timeout=2.0)` and feeds real
     `stdout`/`stderr` back into the conversation for verified continuation (`max_tool_turns=2`).
  3. Zero-overhead pass-through when the model solves directly without calling Python.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from chat_inkling2_p2 import parse_inkling_output
from inkling_smart_engine import extract_python_blocks, run_python_sandbox

_TIR_HINT = (
    "\n[Tool Available: Python 3 Sandbox]\n"
    "For tricky stateful code traces, multi-step arithmetic, or testing your code, you may write a "
    "fenced ```python ... ``` verification script that ends with `print(...)` or `assert ...` and "
    "stop right after the closing ``` line to receive `[Python Sandbox Output]` before giving your "
    "final verified answer. If no Python check is needed, answer directly."
)


def _close_fences_if_stopped(text: str) -> str:
    """When `stop_strings=['```\\n']` cuts right before the closing fence, close cleanly for parsing."""
    opens = len(re.findall(r"```(?:python|py)?", text, flags=re.IGNORECASE))
    if opens % 2 == 1:
        return text.rstrip() + "\n```"
    return text


def _should_execute_block(code: str, hit_stop: bool) -> bool:
    if not code or not code.strip():
        return False
    has_solve = "def solve" in code
    has_checks = ("print(" in code) or ("assert " in code)
    if not has_solve:
        # Arithmetic/trace/logic scratchpad (ensure output is observable if single expression)
        return True
    # Only run def solve block if the model explicitly included test/print checks or triggered tool stop
    return has_checks or hit_stop


def _ensure_printable_last_expr(code: str) -> str:
    """If a non-`def solve` scratchpad has no `print(`, print the last bare assignment/expression."""
    if "print(" in code or "assert " in code or "def solve" in code:
        return code
    lines = [ln for ln in code.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return code
    last = lines[-1].strip()
    m_assign = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\+|-|\*|/|//|%|)?=", last)
    if m_assign:
        var = m_assign.group(1)
        return code + f"\nprint({var}!r)"
    if not last.startswith(("for ", "while ", "if ", "def ", "class ", "import ", "from ", "return ")):
        return "\n".join(code.strip().splitlines()[:-1] + [f"print(({last})!r)"])
    return code


class InterleavedTIRRunner:
    """Mid-reasoning Python sandbox loop on top of `Inkling2GraphEngine` (or compatible `.generate()`)."""

    def __init__(self, engine, max_tool_turns: int = 2, sandbox_timeout: float = 2.0):
        self.engine = engine
        self.max_tool_turns = int(max_tool_turns)
        self.sandbox_timeout = float(sandbox_timeout)
        self.last_trace: Dict[str, object] = {}

    def generate(
        self,
        prompt: str,
        reasoning_effort: str = "medium",
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        max_thinking_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Tuple[str, int, float, float]:
        """
        Runs interleaved generation + Python sandbox verification (`max_tool_turns`).
        Returns `(final_answer_text, total_tokens, avg_tok_s, total_prefill_ms)`.
        """
        messages: List[Dict[str, str]] = [{"role": "user", "content": prompt + _TIR_HINT}]
        tot_tok = 0
        tot_pre_ms = 0.0
        speeds: List[float] = []
        tool_calls: List[Dict[str, object]] = []
        last_ans = ""
        last_raw = ""

        for turn in range(self.max_tool_turns + 1):
            is_last = (turn == self.max_tool_turns)
            stops = None if is_last else ["```\n"]
            res = self.engine.generate(
                messages,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                max_thinking_tokens=max_thinking_tokens,
                seed=(None if seed is None else int(seed) + turn * 17),
                stop_strings=stops,
            )
            dict_ans = ""
            if isinstance(res, dict):
                dict_ans = str(res.get("answer") or "")
                raw = str(res.get("raw_text") or res.get("raw") or dict_ans)
                n_tok = int(res.get("n_tokens", 0))
                tok_s = float(res.get("tok_s", 0.0))
                pre_ms = float(res.get("prefill_ms", 0.0))
                last_stats = res.get("stats") or {}
            elif isinstance(res, str):
                raw, n_tok, tok_s, pre_ms = res, 0, 0.0, 0.0
                last_stats = getattr(self.engine, "last_stats", {}) or {}
            else:
                raw, n_tok, tok_s, pre_ms = res
                last_stats = getattr(self.engine, "last_stats", {}) or {}

            tot_tok += int(n_tok)
            tot_pre_ms += float(pre_ms)
            if tok_s > 0:
                speeds.append(float(tok_s))

            last_raw = raw
            _, ans = parse_inkling_output(raw)
            ans_text = ans if ans else (dict_ans or raw)
            hit_stop = (last_stats.get("finish_reason") == "stop") and (not is_last) and ("```python" in ans_text or "```py" in ans_text)
            ans_closed = _close_fences_if_stopped(ans_text) if hit_stop else ans_text
            last_ans = ans_closed

            if is_last:
                break

            blocks = extract_python_blocks(ans_closed)
            if not blocks:
                break

            code = blocks[-1]
            if not _should_execute_block(code, hit_stop=hit_stop):
                break

            exec_code = _ensure_printable_last_expr(code)
            ok, stdout, stderr = run_python_sandbox(exec_code, timeout=self.sandbox_timeout)
            tool_calls.append({"turn": turn, "ok": ok, "stdout": stdout[:400], "stderr": stderr[:400]})

            # If a `def solve` self-check passed AND no stop cut occurred after full prose+code answer, return directly
            if ("def solve" in code) and ok and (not hit_stop) and ("assert " in code):
                break

            obs = f"[Python Sandbox Output]\nreturncode={0 if ok else 1}\nstdout:\n{stdout or '(empty)'}"
            if stderr:
                obs += f"\nstderr:\n{stderr}"
            obs += "\nUse this verified execution result to provide your concise final answer (without emitting another `def solve` error)."

            messages.append({"role": "assistant", "content": ans_closed})
            messages.append({"role": "user", "content": obs})

        avg_ts = (sum(speeds) / len(speeds)) if speeds else 0.0
        self.last_trace = {"tool_calls": tool_calls, "turns": len(tool_calls) + 1, "raw_last": last_raw}
        return last_ans, tot_tok, avg_ts, tot_pre_ms
