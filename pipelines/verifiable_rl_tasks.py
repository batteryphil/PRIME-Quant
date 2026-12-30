#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Deterministic Verifiable RL Task Suite (Train / Dev / Held-Out Eval)
====================================================================
Generates strictly disjoint programmatic tasks across 4 categories:
  1. `math_mod`: Multi-step integer arithmetic & modular reasoning
  2. `logic_trap`: Multi-variant rate/fencepost/asymmetry cognitive pitfalls
  3. `code_trace`: 5-7 line stateful Python execution tracing
  4. `code_write`: Python `def solve(...)` synthesis checked in an isolated subprocess

Every task has a 100% deterministic verifier (`reward in {0.0, 1.0}`).
"""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class VerifiableTask:
    task_id: str
    category: str
    prompt: str
    expected: str
    verify: Callable[[str], bool]


def _extract_last_number(text: str) -> Optional[int]:
    cleaned = text.replace(",", "")
    # Prefer numbers inside \boxed{...} or after "Answer:" / "=" / "is" if present
    m_box = re.findall(r"\\boxed\{(-?\d+)\}", cleaned)
    if m_box:
        try:
            return int(m_box[-1])
        except ValueError:
            pass
    nums = re.findall(r"-?\d+", cleaned)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except ValueError:
        return None


def _verify_int(target: int) -> Callable[[str], bool]:
    def _chk(ans: str) -> bool:
        val = _extract_last_number(ans)
        if val == target:
            return True
        # Also allow exact line match on any line
        for line in reversed(ans.strip().splitlines()):
            v2 = _extract_last_number(line)
            if v2 is not None:
                return v2 == target
        return False
    return _chk


def _verify_py_literal(target_obj) -> Callable[[str], bool]:
    target_repr = repr(target_obj).replace(" ", "")

    def _chk(ans: str) -> bool:
        s = ans.strip()
        # Try fenced code or last bracketed expression
        candidates = re.findall(r"\[[^\]]*\]|\([^\)]*\)", s)
        for c in reversed(candidates):
            try:
                parsed = ast.literal_eval(c)
                if parsed == target_obj:
                    return True
            except Exception:
                pass
            if c.replace(" ", "") == target_repr:
                return True
        return target_repr in s.replace(" ", "")
    return _chk


def _extract_python_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def solve" in b:
            return b
    if blocks:
        return blocks[-1]
    idx = text.find("def solve")
    if idx >= 0:
        return text[idx:]
    return None


def _verify_solve_fn(test_cases: List[tuple]) -> Callable[[str], bool]:
    serialized = json.dumps(test_cases)

    def _chk(ans: str) -> bool:
        code = _extract_python_code(ans)
        if not code or "def solve" not in code:
            return False
        runner = (
            "import json, math, collections, itertools, heapq\n"
            + code
            + "\ncases = json.loads("
            + json.dumps(serialized)
            + ")\nfor args, expected in cases:\n"
            "    res = solve(*args)\n"
            "    assert res == expected, f'{args}: got {res!r}, expected {expected!r}'\n"
            "print('PASS')\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            return proc.returncode == 0 and "PASS" in proc.stdout
        except Exception:
            return False

    return _chk


def _gen_math_tasks(rng: random.Random, n: int, prefix: str) -> List[VerifiableTask]:
    tasks: List[VerifiableTask] = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(120, 480), rng.randint(19, 87)
            c, d = rng.randint(40, 210), rng.randint(13, 59)
            m = rng.choice([7, 9, 11, 13, 17, 19])
            ans = (a * b + c * d) % m
            prompt = (
                f"Compute the exact integer remainder of ({a} * {b} + {c} * {d}) divided by {m}. "
                f"Output the final integer clearly at the end."
            )
        elif kind == 1:
            a, b, c = rng.randint(14, 49), rng.randint(15, 45), rng.randint(11, 35)
            d = rng.randint(100, 350)
            ans = a * b - c * c + d
            prompt = (
                f"Evaluate carefully step by step: ({a} * {b}) - ({c}^2) + {d}. "
                f"Give the exact final integer."
            )
        elif kind == 2:
            base = rng.choice([2, 3, 5, 7])
            exp = rng.randint(11, 23)
            m = rng.choice([11, 13, 17, 19, 23])
            ans = pow(base, exp, m)
            prompt = (
                f"Compute ({base}^{exp}) modulo {m}. State the exact integer remainder at the end."
            )
        else:
            x0 = rng.randint(5, 19)
            k = rng.randint(3, 6)
            step_m = rng.randint(2, 4)
            step_a = rng.randint(3, 11)
            v = x0
            for _ in range(k):
                v = (v * step_m + step_a) % 97
            ans = v
            prompt = (
                f"Start with x = {x0}. Repeat {k} times: replace x with (x * {step_m} + {step_a}) mod 97. "
                f"What is the final value of x?"
            )
        tasks.append(VerifiableTask(f"{prefix}_math_{i}", "math_mod", prompt, str(ans), _verify_int(ans)))
    return tasks


def _gen_logic_tasks(rng: random.Random, n: int, prefix: str) -> List[VerifiableTask]:
    tasks: List[VerifiableTask] = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # Widget/book difference trap with cents or whole dollars
            b = rng.randint(10, 80) * 2
            d = rng.randint(15, 75) * 2
            tot = 2 * b + d
            ans = b
            prompt = (
                f"A notebook and a pen together cost {tot} cents. The notebook costs {d} cents more than the pen. "
                f"Wait — read carefully and compute the exact integer cost of the pen in cents."
            )
        elif kind == 1:
            # Fencepost / saw cuts
            pieces = rng.randint(6, 15)
            sec_per_cut = rng.randint(4, 12)
            # n cuts -> n+1 pieces. Cutting pieces -> pieces-1 cuts.
            cuts1 = pieces - 1
            t1 = cuts1 * sec_per_cut
            pieces2 = rng.randint(pieces + 3, pieces + 12)
            ans = (pieces2 - 1) * sec_per_cut
            prompt = (
                f"A machine takes {t1} seconds to saw a wooden plank into {pieces} equal pieces at a constant time per cut. "
                f"At that exact same rate per cut, how many seconds will it take to saw an identical plank into {pieces2} pieces? Output an integer."
            )
        elif kind == 2:
            # Snail climbing out of well
            up = rng.randint(4, 7)
            down = rng.randint(1, up - 2)
            h = up + (up - down) * rng.randint(3, 8) + rng.randint(0, up - down - 1)
            pos, day = 0, 0
            while True:
                day += 1
                pos += up
                if pos >= h:
                    break
                pos -= down
            ans = day
            prompt = (
                f"A snail climbs up a {h}-meter pole. Each day it climbs {up} meters, and each night it slips back {down} meters. "
                f"On which day number does the snail first reach or pass the top ({h} meters)? Output the integer day."
            )
        else:
            # Rate invariance with doubled quantity and time trap
            m = rng.randint(5, 14)
            t = rng.randint(6, 18)
            mult = rng.randint(2, 5)
            m2 = m * mult
            w2 = m2 * 2
            # m machines make m items in t min -> 1 machine makes 1 item in t min -> m2 machines make w2=2*m2 items in 2*t min!
            ans = 2 * t
            prompt = (
                f"If {m} identical printers print {m} posters in {t} minutes working in parallel, "
                f"how many minutes does it take {m2} printers to print {w2} posters? Output the exact integer number of minutes."
            )
        tasks.append(VerifiableTask(f"{prefix}_logic_{i}", "logic_trap", prompt, str(ans), _verify_int(ans)))
    return tasks


def _gen_trace_tasks(rng: random.Random, n: int, prefix: str) -> List[VerifiableTask]:
    tasks: List[VerifiableTask] = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            nums = [rng.randint(1, 9) for _ in range(5)]
            p1, p2 = rng.randint(10, 25), rng.randint(1, 4)
            code = (
                f"arr = {nums}\n"
                f"out = []\n"
                f"for idx, v in enumerate(arr):\n"
                f"    if (v + idx) % 2 == 0:\n"
                f"        out.append(v * 2)\n"
                f"    else:\n"
                f"        out.insert(0, v + {p2})\n"
                f"out = out[::-1]\n"
                f"out.append({p1} - out.pop(0))\n"
            )
            env: Dict[str, object] = {}
            exec(code, env)
            ans = env["out"]
            prompt = (
                f"Trace this Python code step by step:\n```python\n{code}```\n"
                f"What is the exact value of `out` at the end? Output the Python list `[...]`."
            )
            verify = _verify_py_literal(ans)
        elif kind == 1:
            a0, b0 = rng.randint(3, 15), rng.randint(2, 9)
            k = rng.randint(4, 7)
            c0 = rng.randint(2, 6)
            code = (
                f"x, y = {a0}, {b0}\n"
                f"acc = 0\n"
                f"for i in range(1, {k + 1}):\n"
                f"    x, y = (y ^ (i * {c0})), (x + y) & 31\n"
                f"    if i % 2 == 1:\n"
                f"        acc += x\n"
                f"    else:\n"
                f"        acc -= y\n"
            )
            env = {}
            exec(code, env)
            ans = int(env["acc"])
            prompt = (
                f"Trace this Python code step by step:\n```python\n{code}```\n"
                f"What is the exact integer value of `acc` at the end?"
            )
            verify = _verify_int(ans)
        else:
            vals = [rng.randint(2, 12) for _ in range(6)]
            code = (
                f"d = {{}}\n"
                f"xs = {vals}\n"
                f"for k in xs:\n"
                f"    r = k % 3\n"
                f"    d[r] = d.get(r, 0) + k\n"
                f"res = sum((key + 1) * val for key, val in d.items())\n"
            )
            env = {}
            exec(code, env)
            ans = int(env["res"])
            prompt = (
                f"Trace this Python code step by step:\n```python\n{code}```\n"
                f"What is the exact integer value of `res` at the end?"
            )
            verify = _verify_int(ans)
        tasks.append(VerifiableTask(f"{prefix}_trace_{i}", "code_trace", prompt, str(ans), verify))
    return tasks


def _gen_coding_tasks(rng: random.Random, n: int, prefix: str) -> List[VerifiableTask]:
    templates = [
        {
            "spec": "Write a Python function `def solve(nums: list[int], k: int) -> int:` that returns the maximum sum of any contiguous subarray of length `k` where at least one element in that subarray is odd. Return `0` if no such subarray exists.",
            "ref": lambda nums, k: max((sum(nums[i : i + k]) for i in range(len(nums) - k + 1) if any(x % 2 != 0 for x in nums[i : i + k])), default=0),
            "gen_args": lambda r: ([r.randint(-15, 25) for _ in range(r.randint(5, 10))], r.randint(2, 4)),
        },
        {
            "spec": "Write a Python function `def solve(s: str) -> str:` that compresses consecutive identical characters by emitting each character followed by its count ONLY if the count is > 1 (e.g., `'aaabbc' -> 'a3b2c'`, `'' -> ''`).",
            "ref": lambda s: "".join((ch + (str(cnt) if cnt > 1 else "")) for ch, cnt in _rle(s)),
            "gen_args": lambda r: ("".join(r.choices("abc", k=r.randint(0, 12))),),
        },
        {
            "spec": "Write a Python function `def solve(intervals: list[list[int]]) -> int:` that merges overlapping closed intervals `[start, end]` and returns the total integer length covered (sum of `end - start` over merged intervals; e.g., `[[1, 4], [2, 6]] -> 5`).",
            "ref": lambda ivs: _merged_len(ivs),
            "gen_args": lambda r: ([sorted([a := r.randint(0, 20), a + r.randint(1, 7)]) for _ in range(r.randint(0, 6))],),
        },
        {
            "spec": "Write a Python function `def solve(mat: list[list[int]]) -> int:` that returns the sum of the boundary (outermost perimeter) elements of a non-empty 2D grid without double-counting corners.",
            "ref": lambda mat: _boundary_sum(mat),
            "gen_args": lambda r: ([[r.randint(-10, 20) for _ in range(c)] for _ in range(r.randint(1, 5))],) if (c := r.randint(1, 5)) else None,
        },
        {
            "spec": "Write a Python function `def solve(nums: list[int]) -> list[int]:` that keeps only the first occurrence of each element while moving all zero elements to the end, preserving relative order of non-zero unique elements (keep at most one zero if zeros existed).",
            "ref": lambda nums: (u := list(dict.fromkeys(nums))) and [x for x in u if x != 0] + ([0] if 0 in u else []) if nums else [],
            "gen_args": lambda r: ([r.choice([0, 0, 1, 2, 3, -1, 5]) for _ in range(r.randint(0, 12))],),
        },
        {
            "spec": "Write a Python function `def solve(n: int) -> int:` that returns the smallest integer >= `n` that is strictly palindromic in base 10 AND whose decimal digit sum is even.",
            "ref": lambda n: _next_even_sum_pal(n),
            "gen_args": lambda r: (r.randint(1, 500),),
        },
    ]

    tasks: List[VerifiableTask] = []
    for i in range(n):
        tpl = templates[i % len(templates)]
        cases = []
        for _ in range(5):
            args = tpl["gen_args"](rng)
            cases.append((list(args), tpl["ref"](*args)))
        prompt = f"{tpl['spec']}\nRespond with valid Python code inside a ```python block."
        tasks.append(VerifiableTask(f"{prefix}_code_{i}", "code_write", prompt, str(cases[0][1]), _verify_solve_fn(cases)))
    return tasks


def _rle(s: str):
    if not s:
        return []
    out = []
    cur, cnt = s[0], 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur, cnt = ch, 1
    out.append((cur, cnt))
    return out


def _merged_len(ivs: List[List[int]]) -> int:
    if not ivs:
        return 0
    s = sorted((a, b) for a, b in ivs)
    ca, cb = s[0]
    tot = 0
    for a, b in s[1:]:
        if a <= cb:
            cb = max(cb, b)
        else:
            tot += cb - ca
            ca, cb = a, b
    return tot + (cb - ca)


def _boundary_sum(mat: List[List[int]]) -> int:
    R, C = len(mat), len(mat[0])
    tot = 0
    for r in range(R):
        for c in range(C):
            if r == 0 or r == R - 1 or c == 0 or c == C - 1:
                tot += mat[r][c]
    return tot


def _next_even_sum_pal(n: int) -> int:
    x = max(0, int(n))
    while True:
        sx = str(x)
        if sx == sx[::-1] and sum(int(d) for d in sx) % 2 == 0:
            return x
        x += 1


def build_split(split: str) -> List[VerifiableTask]:
    """Builds strictly disjoint train (64), dev (12), or eval (32) splits."""
    if split == "train":
        rng = random.Random(42)
        per = 16
    elif split == "dev":
        rng = random.Random(1337)
        per = 3
    elif split == "eval":
        rng = random.Random(9999)
        per = 8
    else:
        raise ValueError(f"Unknown split={split!r}")
    tasks = (
        _gen_math_tasks(rng, per, split)
        + _gen_logic_tasks(rng, per, split)
        + _gen_trace_tasks(rng, per, split)
        + _gen_coding_tasks(rng, per, split)
    )
    return tasks
