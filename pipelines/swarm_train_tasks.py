#!/usr/bin/env python3
"""Strictly disjoint Stage-2 training suite for Inkling-SmolSwarm self-distillation.

Zero overlap with:
  - the 16 BBW-Local tasks (`01_ledger_engine` .. `16_plugin_registry`)
  - the held-out Verifiable-20 evaluation split (`seed=20261219`)

Includes:
  - 8 mini-SWE workspace tasks (`SWARM_SWE_TRAIN_TASKS`, 6 deterministic checks each)
  - `build_stage2_reasoning_tasks(seed=4242, per_cat=8, extra_coding=8)` -> 40 tasks
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_py(wd: Path, filename: str, mod_name: str):
    path = wd / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_checks(checks: list[tuple[str, Any]]) -> tuple[int, int, list[dict[str, Any]]]:
    passed = 0
    details: list[dict[str, Any]] = []
    for name, fn in checks:
        try:
            ok = bool(fn())
            err = ""
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
        if ok:
            passed += 1
        details.append({"check": name, "passed": ok, "error": err})
    return passed, len(checks), details


# ---------------------------------------------------------------------------
# 1. sw_lru_ttl
# ---------------------------------------------------------------------------
def _setup_lru_ttl(wd: Path) -> None:
    (wd / "cache.py").write_text(
        "class TTLLRUCache:\n"
        "    def __init__(self, capacity: int, clock=None):\n"
        "        raise NotImplementedError\n"
        "    def put(self, key: str, value, ttl: float | None = None) -> None:\n"
        "        raise NotImplementedError\n"
        "    def get(self, key: str, default=None):\n"
        "        raise NotImplementedError\n"
        "    def __len__(self) -> int:\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from cache import TTLLRUCache\n"
        "t = [0.0]\n"
        "c = TTLLRUCache(2, clock=lambda: t[0])\n"
        "c.put('a', 1, ttl=5.0)\n"
        "assert c.get('a') == 1\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_lru_ttl(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "cache.py", "_sw_cache")

    def c1():
        c = _m().TTLLRUCache(2)
        c.put("a", 1); c.put("b", 2); c.put("c", 3)
        return c.get("a") is None and c.get("b") == 2 and c.get("c") == 3

    def c2():
        c = _m().TTLLRUCache(2)
        c.put("a", 1); c.put("b", 2)
        _ = c.get("a")
        c.put("c", 3)
        return c.get("a") == 1 and c.get("b") is None and c.get("c") == 3

    def c3():
        t = [0.0]
        c = _m().TTLLRUCache(2, clock=lambda: t[0])
        c.put("a", 1, ttl=5.0)
        t[0] = 4.9
        ok1 = c.get("a") == 1
        t[0] = 5.0
        ok2 = c.get("a", "miss") == "miss"
        return ok1 and ok2

    def c4():
        t = [0.0]
        c = _m().TTLLRUCache(2, clock=lambda: t[0])
        c.put("a", 1, ttl=2.0); c.put("b", 2)
        t[0] = 3.0
        c.put("c", 3)  # should purge expired 'a', keeping 'b'
        return c.get("b") == 2 and c.get("c") == 3 and len(c) == 2

    def c5():
        t = [0.0]
        c = _m().TTLLRUCache(2, clock=lambda: t[0])
        c.put("a", 1, ttl=2.0)
        c.put("a", 99, ttl=None)  # overwrite removes expiry
        t[0] = 100.0
        return c.get("a") == 99 and len(c) == 1

    def c6():
        t = [0.0]
        c = _m().TTLLRUCache(3, clock=lambda: t[0])
        c.put("a", 1, ttl=1.0); c.put("b", 2, ttl=10.0)
        t[0] = 2.0
        return len(c) == 1 and c.get("a") is None

    return _run_checks([
        ("evict_lru_basic", c1),
        ("get_promotes_mru", c2),
        ("ttl_boundary_exact", c3),
        ("purge_expired_before_evict", c4),
        ("overwrite_clears_ttl", c5),
        ("len_excludes_expired", c6),
    ])


# ---------------------------------------------------------------------------
# 2. sw_csv_dialect
# ---------------------------------------------------------------------------
def _setup_csv_dialect(wd: Path) -> None:
    (wd / "csv_tool.py").write_text(
        "def parse_csv(text: str, delimiter: str = ',') -> list[list[str]]:\n"
        "    raise NotImplementedError\n"
        "def dump_csv(rows: list[list[str]], delimiter: str = ',') -> str:\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from csv_tool import parse_csv, dump_csv\n"
        "assert parse_csv('a,b\\n1,2\\n') == [['a', 'b'], ['1', '2']]\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_csv_dialect(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "csv_tool.py", "_sw_csv")

    return _run_checks([
        ("basic_rows_crlf", lambda: _m().parse_csv("a,b\r\n1,2\r\n") == [["a", "b"], ["1", "2"]]),
        ("quoted_commas", lambda: _m().parse_csv('a,"b,c",d') == [["a", "b,c", "d"]]),
        ("escaped_double_quotes", lambda: _m().parse_csv('"he said ""hi""",x') == [['he said "hi"', "x"]]),
        ("multiline_quoted_field", lambda: _m().parse_csv('1,"line1\nline2",3\n4,5,6') == [["1", "line1\nline2", "3"], ["4", "5", "6"]]),
        ("empty_fields_and_input", lambda: _m().parse_csv("") == [] and _m().parse_csv(",,\n") == [["", "", ""]]),
        ("roundtrip_custom_delim", lambda: (lambda m: m.parse_csv(m.dump_csv([["a;b", 'c"d', "e\nf"], ["", "z", "1"]], ";"), ";") == [["a;b", 'c"d', "e\nf"], ["", "z", "1"]])(_m())),
    ])


# ---------------------------------------------------------------------------
# 3. sw_interval_sched
# ---------------------------------------------------------------------------
def _setup_interval_sched(wd: Path) -> None:
    (wd / "sched.py").write_text(
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    raise NotImplementedError\n"
        "def max_weight_schedule(jobs: list[tuple[int, int, int]]) -> int:\n"
        "    '''Each job is (start, end, weight). Non-overlapping means prev_end <= next_start.'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from sched import merge_intervals, max_weight_schedule\n"
        "assert merge_intervals([(1, 3), (2, 5)]) == [(1, 5)]\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_interval_sched(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "sched.py", "_sw_sched")

    return _run_checks([
        ("merge_unsorted", lambda: _m().merge_intervals([(5, 8), (1, 3), (2, 4), (10, 12)]) == [(1, 4), (5, 8), (10, 12)]),
        ("merge_touching", lambda: _m().merge_intervals([(1, 2), (2, 3), (3, 5)]) == [(1, 5)]),
        ("merge_empty", lambda: _m().merge_intervals([]) == []),
        ("weighted_basic", lambda: _m().max_weight_schedule([(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)]) == 17),
        ("weighted_touching_allowed", lambda: _m().max_weight_schedule([(0, 2, 3), (2, 4, 4), (4, 6, 5)]) == 12),
        ("weighted_empty_and_zero", lambda: _m().max_weight_schedule([]) == 0 and _m().max_weight_schedule([(1, 5, -3), (2, 3, 0)]) == 0),
    ])


# ---------------------------------------------------------------------------
# 4. sw_ini_config
# ---------------------------------------------------------------------------
def _setup_ini_config(wd: Path) -> None:
    (wd / "ini_cfg.py").write_text(
        "def parse_ini(text: str) -> dict[str, dict[str, object]]:\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from ini_cfg import parse_ini\n"
        "d = parse_ini('[db]\\nhost = localhost\\nport = 5432\\n')\n"
        "assert d['db']['port'] == 5432\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_ini_config(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "ini_cfg.py", "_sw_ini")

    sample = (
        "# top comment\n"
        "[base]\n"
        "root = /opt/app\n"
        "debug = true\n"
        "retries = 3\n"
        "ratio = 0.5\n"
        "[service]\n"
        "data = ${base.root}/data ; inline comment\n"
        "enabled = false\n"
        "name = app\n"
        "label = ${name}-v1\n"
    )

    def c1():
        d = _m().parse_ini(sample)
        return d["base"]["retries"] == 3 and isinstance(d["base"]["retries"], int)

    def c2():
        d = _m().parse_ini(sample)
        return d["base"]["debug"] is True and d["service"]["enabled"] is False

    def c3():
        d = _m().parse_ini(sample)
        return d["base"]["ratio"] == 0.5 and isinstance(d["base"]["ratio"], float)

    def c4():
        d = _m().parse_ini(sample)
        return d["service"]["data"] == "/opt/app/data" and d["service"]["label"] == "app-v1"

    def c5():
        d = _m().parse_ini("[s]\nurl = http://a:80/x\nmsg = hello # not comment? or strip\n")
        return d["s"]["url"] == "http://a:80/x"

    def c6():
        try:
            _m().parse_ini("[s]\na = ${b}\nb = ${a}\n")
            return False
        except ValueError:
            return True

    return _run_checks([
        ("int_coercion", c1),
        ("bool_coercion", c2),
        ("float_coercion", c3),
        ("var_interpolation", c4),
        ("ignores_colons_in_value", c5),
        ("cycle_raises_valueerror", c6),
    ])


# ---------------------------------------------------------------------------
# 5. sw_trie_suggest
# ---------------------------------------------------------------------------
def _setup_trie_suggest(wd: Path) -> None:
    (wd / "trie.py").write_text(
        "class FreqTrie:\n"
        "    def insert(self, word: str, weight: int = 1) -> None:\n"
        "        raise NotImplementedError\n"
        "    def count(self, word: str) -> int:\n"
        "        raise NotImplementedError\n"
        "    def delete(self, word: str) -> bool:\n"
        "        raise NotImplementedError\n"
        "    def suggest(self, prefix: str, k: int = 5) -> list[str]:\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from trie import FreqTrie\n"
        "tr = FreqTrie()\n"
        "tr.insert('apple', 3)\n"
        "assert tr.count('apple') == 3\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_trie_suggest(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "trie.py", "_sw_trie")

    def _build():
        tr = _m().FreqTrie()
        for w, n in [("app", 2), ("apple", 5), ("apply", 5), ("apricot", 4), ("banana", 9)]:
            tr.insert(w, n)
        return tr

    def c1():
        tr = _build()
        tr.insert("app", 4)
        return tr.count("app") == 6 and tr.count("ap") == 0

    def c2():
        tr = _build()
        return tr.suggest("app", 2) == ["apple", "apply"]

    def c3():
        tr = _build()
        return tr.suggest("ap", 10) == ["apple", "apply", "apricot", "app"]

    def c4():
        tr = _build()
        ok1 = tr.delete("apple") is True
        ok2 = tr.delete("apple") is False
        return ok1 and ok2 and tr.count("apple") == 0 and tr.suggest("app", 5) == ["apply", "app"]

    def c5():
        tr = _build()
        return tr.suggest("zzz", 3) == [] and tr.suggest("", 2) == ["banana", "apple"]

    def c6():
        tr = _build()
        return tr.suggest("ap", 0) == [] and tr.delete("nonexistent") is False

    return _run_checks([
        ("accumulate_and_prefix_zero", c1),
        ("tiebreak_alphabetical_topk", c2),
        ("full_prefix_ordering", c3),
        ("delete_and_suggest_updated", c4),
        ("empty_prefix_and_missing", c5),
        ("zero_k_and_missing_delete", c6),
    ])


# ---------------------------------------------------------------------------
# 6. sw_ring_logger
# ---------------------------------------------------------------------------
def _setup_ring_logger(wd: Path) -> None:
    (wd / "ringlog.py").write_text(
        "class RingLogger:\n"
        "    LEVELS = {'DEBUG': 10, 'INFO': 20, 'WARN': 30, 'ERROR': 40}\n"
        "    def __init__(self, capacity: int):\n"
        "        raise NotImplementedError\n"
        "    def log(self, level: str, msg: str, tag: str = 'default', ts: float = 0.0) -> None:\n"
        "        raise NotImplementedError\n"
        "    def query(self, min_level: str = 'DEBUG', tag: str | None = None, since: float | None = None) -> list[dict]:\n"
        "        raise NotImplementedError\n"
        "    def stats(self) -> dict[str, int]:\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from ringlog import RingLogger\n"
        "rl = RingLogger(2)\n"
        "rl.log('INFO', 'hi')\n"
        "assert len(rl.query()) == 1\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_ring_logger(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "ringlog.py", "_sw_ring")

    def c1():
        rl = _m().RingLogger(3)
        for i in range(5):
            rl.log("INFO", f"m{i}", ts=float(i))
        return [r["msg"] for r in rl.query()] == ["m2", "m3", "m4"]

    def c2():
        rl = _m().RingLogger(10)
        rl.log("DEBUG", "d"); rl.log("INFO", "i"); rl.log("WARN", "w"); rl.log("ERROR", "e")
        return [r["msg"] for r in rl.query(min_level="WARN")] == ["w", "e"]

    def c3():
        rl = _m().RingLogger(10)
        rl.log("INFO", "a", tag="db", ts=1.0)
        rl.log("ERROR", "b", tag="auth", ts=2.0)
        rl.log("ERROR", "c", tag="db", ts=3.0)
        return [r["msg"] for r in rl.query(min_level="ERROR", tag="db", since=2.5)] == ["c"]

    def c4():
        rl = _m().RingLogger(2)
        rl.log("INFO", "a"); rl.log("WARN", "b"); rl.log("ERROR", "c")
        st = rl.stats()
        return st.get("WARN") == 1 and st.get("ERROR") == 1 and st.get("INFO", 0) == 0

    def c5():
        rl = _m().RingLogger(2)
        try:
            rl.log("NOPE", "bad")
            return False
        except ValueError:
            return True

    def c6():
        rl = _m().RingLogger(2)
        rl.log("INFO", "a", ts=1.0)
        out = rl.query()
        out[0]["msg"] = "MUTATED"
        return rl.query()[0]["msg"] == "a"

    return _run_checks([
        ("ring_overflow_keeps_latest", c1),
        ("filter_min_level", c2),
        ("filter_combined_tag_since", c3),
        ("stats_reflects_live_buffer", c4),
        ("invalid_level_raises", c5),
        ("query_returns_copies", c6),
    ])


# ---------------------------------------------------------------------------
# 7. sw_topo_build
# ---------------------------------------------------------------------------
def _setup_topo_build(wd: Path) -> None:
    (wd / "planner.py").write_text(
        "def build_order(deps: dict[str, list[str]]) -> list[str]:\n"
        "    '''deps[node] = list of prerequisites that must run before node.\n"
        "    Use lexicographical tie-breaking for deterministic order.\n"
        "    Raise ValueError if a cycle exists (include cycle node names in message).\n"
        "    '''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from planner import build_order\n"
        "assert build_order({'app': ['lib'], 'lib': []}) == ['lib', 'app']\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_topo_build(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "planner.py", "_sw_topo")

    def c1():
        return _m().build_order({"c": ["b", "a"], "b": ["a"], "a": []}) == ["a", "b", "c"]

    def c2():
        return _m().build_order({"d": ["b", "c"], "c": [], "b": [], "a": []}) == ["a", "b", "c", "d"]

    def c3():
        # Implicit dependency node not listed as top-level key
        return _m().build_order({"app": ["core"]}) == ["core", "app"]

    def c4():
        return _m().build_order({}) == []

    def c5():
        try:
            _m().build_order({"a": ["b"], "b": ["c"], "c": ["a"]})
            return False
        except ValueError as exc:
            msg = str(exc)
            return "a" in msg and "b" in msg and "c" in msg

    def c6():
        try:
            _m().build_order({"self": ["self"]})
            return False
        except ValueError as exc:
            return "self" in str(exc)

    return _run_checks([
        ("chain_order", c1),
        ("lex_tie_break", c2),
        ("implicit_prereq", c3),
        ("empty_graph", c4),
        ("cycle_reports_nodes", c5),
        ("self_cycle_raises", c6),
    ])


# ---------------------------------------------------------------------------
# 8. sw_expr_eval
# ---------------------------------------------------------------------------
def _setup_expr_eval(wd: Path) -> None:
    (wd / "expr.py").write_text(
        "def eval_expr(source: str, env: dict[str, float] | None = None) -> float:\n"
        "    '''Safe recursive-descent evaluator supporting + - * / ** (right-assoc), unary + -,\n"
        "    parentheses, float/int literals, and variables from env. Do NOT use eval().'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from expr import eval_expr\n"
        "assert eval_expr('2 + 3 * 4') == 14\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_expr_eval(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "expr.py", "_sw_expr")

    def c1():
        return _m().eval_expr("2 + 3 * (4 - 1)") == 11.0

    def c2():
        return _m().eval_expr("2 ** 3 ** 2") == 512.0

    def c3():
        return _m().eval_expr("-(-5) + +3 * -2") == -1.0

    def c4():
        return abs(_m().eval_expr("(x + y) / 4", {"x": 5.0, "y": 3.0}) - 2.0) < 1e-9

    def c5():
        try:
            _m().eval_expr("10 / (2 - 2)")
            return False
        except ZeroDivisionError:
            return True

    def c6():
        src = (wd / "expr.py").read_text(encoding="utf-8")
        no_eval = "eval(" not in src.replace("def eval_expr(", "")
        try:
            _m().eval_expr("unknown_var + 1", {})
            return False
        except (KeyError, ValueError):
            return no_eval

    return _run_checks([
        ("precedence_and_parens", c1),
        ("power_right_assoc", c2),
        ("unary_plus_minus", c3),
        ("variables_env", c4),
        ("div_by_zero_raises", c5),
        ("no_eval_and_missing_var", c6),
    ])


SWARM_SWE_TRAIN_TASKS: list[dict[str, Any]] = [
    {
        "id": "sw_lru_ttl",
        "title": "TTL-Aware LRU Cache",
        "prompt": (
            "Implement `TTLLRUCache(capacity, clock=None)` in `cache.py` (default `clock=time.monotonic`). "
            "Methods: `put(key, value, ttl=None)`, `get(key, default=None)`, `__len__()`. "
            "Expire keys when `clock() >= expiry` (strictly exact boundary). Purge expired items before LRU eviction "
            "when inserting a new key at capacity; overwriting a key replaces its TTL (`ttl=None` clears expiry). "
            "`get` promotes live keys to MRU; `__len__` returns count of live (non-expired) entries only."
        ),
        "setup": _setup_lru_ttl,
        "grade": _grade_lru_ttl,
    },
    {
        "id": "sw_csv_dialect",
        "title": "RFC-4180 CSV Parser & Serializer",
        "prompt": (
            "Implement `parse_csv(text, delimiter=',') -> list[list[str]]` and `dump_csv(rows, delimiter=',') -> str` "
            "in `csv_tool.py`. Support CRLF/LF newlines, quoted fields containing delimiters/newlines, doubled-quote "
            "escaping (`\"\"`), empty fields, empty input (`[]`), and trailing newline handling."
        ),
        "setup": _setup_csv_dialect,
        "grade": _grade_csv_dialect,
    },
    {
        "id": "sw_interval_sched",
        "title": "Interval Merger & Weighted Scheduler",
        "prompt": (
            "Implement `merge_intervals(intervals)` (merging overlapping and touching `[a, b]` pairs, sorted) and "
            "`max_weight_schedule(jobs)` (each job `(start, end, weight)`, non-overlapping means `prev_end <= next_start`; "
            "ignore negative-weight jobs or skip them optimally) in `sched.py`."
        ),
        "setup": _setup_interval_sched,
        "grade": _grade_interval_sched,
    },
    {
        "id": "sw_ini_config",
        "title": "Typed INI Parser with Interpolation",
        "prompt": (
            "Implement `parse_ini(text) -> dict[str, dict[str, object]]` in `ini_cfg.py`. Support `[section]` headers, "
            "`#`/`;` comment lines and inline ` ;`/` #` comments (do NOT corrupt `http://` values), type coercion "
            "(`true`/`false` bool, int, float, else string), and `${key}` / `${section.key}` interpolation (detecting "
            "cycles by raising `ValueError`)."
        ),
        "setup": _setup_ini_config,
        "grade": _grade_ini_config,
    },
    {
        "id": "sw_trie_suggest",
        "title": "Weighted Prefix Trie",
        "prompt": (
            "Implement `FreqTrie` in `trie.py` with `insert(word, weight=1)` (accumulating weight), `count(word)` "
            "(exact word count, 0 for missing/prefix-only), `delete(word) -> bool` (True iff removed), and "
            "`suggest(prefix, k=5) -> list[str]` sorted by `(-weight, word)`. Handle `k <= 0`, empty prefix, and missing prefixes."
        ),
        "setup": _setup_trie_suggest,
        "grade": _grade_trie_suggest,
    },
    {
        "id": "sw_ring_logger",
        "title": "Bounded Ring-Buffer Logger",
        "prompt": (
            "Implement `RingLogger(capacity)` in `ringlog.py` with `LEVELS = {'DEBUG':10,'INFO':20,'WARN':30,'ERROR':40}`. "
            "`log(level, msg, tag='default', ts=0.0)` validates level (`ValueError` if invalid) and evicts oldest entries "
            "beyond `capacity`. `query(min_level='DEBUG', tag=None, since=None)` returns **copies** of matching dicts "
            "in chronological order. `stats()` counts live buffered entries per level."
        ),
        "setup": _setup_ring_logger,
        "grade": _grade_ring_logger,
    },
    {
        "id": "sw_topo_build",
        "title": "Topological Build Planner",
        "prompt": (
            "Implement `build_order(deps: dict[str, list[str]]) -> list[str]` in `planner.py` where `deps[node]` lists "
            "prerequisites (including implicit nodes not present as top-level keys). Return a deterministic "
            "lexicographically smallest topological order using a min-heap (Kahn's algorithm). On any cycle (including "
            "self-cycle), raise `ValueError` whose message lists the cycle node names."
        ),
        "setup": _setup_topo_build,
        "grade": _grade_topo_build,
    },
    {
        "id": "sw_expr_eval",
        "title": "Safe Arithmetic Expression Evaluator",
        "prompt": (
            "Implement `eval_expr(source, env=None) -> float` in `expr.py` using a recursive-descent parser (do NOT use "
            "`eval()` or `exec()`). Support `+`, `-`, `*`, `/`, right-associative `**`, unary `+`/`-`, parentheses, "
            "int/float literals, and variables from `env` (raise `KeyError` or `ValueError` on unknown variables; "
            "let `ZeroDivisionError` raise on divide by zero)."
        ),
        "setup": _setup_expr_eval,
        "grade": _grade_expr_eval,
    },
]


def build_stage2_reasoning_tasks(seed: int = 4242, per_cat: int = 8, extra_coding: int = 8):
    """Generates strictly disjoint verifiable reasoning/coding tasks for Stage-2 harvest."""
    from train_inkling_smart_rft import _build_extra_algo_coding_tasks
    from verifiable_rl_tasks import (
        _gen_coding_tasks,
        _gen_logic_tasks,
        _gen_math_tasks,
        _gen_trace_tasks,
    )

    rng = random.Random(seed)
    prefix = f"s2_{seed}"
    tasks = (
        _gen_math_tasks(rng, per_cat, prefix)
        + _gen_logic_tasks(rng, per_cat, prefix)
        + _gen_trace_tasks(rng, per_cat, prefix)
        + _gen_coding_tasks(rng, per_cat, prefix)
    )
    if extra_coding > 0:
        tasks += _build_extra_algo_coding_tasks(random.Random(777), extra_coding, f"{prefix}_x")
    return tasks


# ===========================================================================
# Stage-2 v2: 6 Additional Strictly Disjoint Multi-File / Algorithmic SWE Tasks
# ===========================================================================

# 9. sw_mini_orm (2-file: store.py + query.py)
def _setup_mini_orm(wd: Path) -> None:
    (wd / "store.py").write_text(
        "class TableStore:\n"
        "    def __init__(self):\n"
        "        self.tables: dict[str, list[dict]] = {}\n"
        "    def create(self, name: str, rows: list[dict]) -> None:\n"
        "        raise NotImplementedError\n"
        "    def get_rows(self, name: str) -> list[dict]:\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "query.py").write_text(
        "from store import TableStore\n"
        "def run_query(store: TableStore, table: str, *, join=None, where=None, group_by=None, agg=None, order_by=None, desc=False) -> list[dict]:\n"
        "    '''join: tuple(other_table, left_key, right_key, kind) where kind in ('inner','left').\n"
        "    where: callable(row)->bool.\n"
        "    group_by: str column name; agg: dict[out_name, tuple(func, col)] where func in ('count','sum','avg').\n"
        "    '''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from store import TableStore\n"
        "from query import run_query\n"
        "s = TableStore()\n"
        "s.create('u', [{'id': 1, 'name': 'a'}])\n"
        "assert run_query(s, 'u')[0]['name'] == 'a'\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_mini_orm(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _env():
        if str(wd) not in sys.path:
            sys.path.insert(0, str(wd))
        st_m = _load_py(wd, "store.py", "store")
        q_m = _load_py(wd, "query.py", "_sw_orm_query")
        s = st_m.TableStore()
        s.create("users", [{"id": 1, "dept": "eng"}, {"id": 2, "dept": "eng"}, {"id": 3, "dept": "ops"}])
        s.create("orders", [{"oid": 10, "uid": 1, "amt": 50}, {"oid": 11, "uid": 1, "amt": 30}, {"oid": 12, "uid": 2, "amt": 20}])
        return s, q_m

    def c1():
        s, q = _env()
        rows = q.run_query(s, "users", where=lambda r: r["dept"] == "eng", order_by="id", desc=True)
        return [r["id"] for r in rows] == [2, 1]

    def c2():
        s, q = _env()
        rows = q.run_query(s, "users", join=("orders", "id", "uid", "inner"))
        return len(rows) == 3

    def c3():
        s, q = _env()
        rows = q.run_query(s, "users", join=("orders", "id", "uid", "left"), order_by="id")
        return len(rows) == 4 and rows[-1]["id"] == 3 and rows[-1].get("amt") is None

    def c4():
        s, q = _env()
        rows = q.run_query(s, "orders", group_by="uid", agg={"cnt": ("count", "oid"), "tot": ("sum", "amt")}, order_by="uid")
        return rows == [{"uid": 1, "cnt": 2, "tot": 80}, {"uid": 2, "cnt": 1, "tot": 20}]

    def c5():
        s, q = _env()
        rows = q.run_query(s, "orders", group_by="uid", agg={"mean": ("avg", "amt")}, order_by="uid")
        return rows[0]["mean"] == 40.0 and rows[1]["mean"] == 20.0

    def c6():
        s, q = _env()
        g = s.get_rows("users")
        g[0]["dept"] = "MUTATED"
        return s.get_rows("users")[0]["dept"] == "eng"

    return _run_checks([
        ("filter_and_desc_order", c1),
        ("inner_join", c2),
        ("left_join_nulls", c3),
        ("group_by_count_sum", c4),
        ("group_by_avg", c5),
        ("store_returns_copies", c6),
    ])


# 10. sw_glob_matcher (linear-time glob + char class + braces)
def _setup_glob_matcher(wd: Path) -> None:
    (wd / "globber.py").write_text(
        "def glob_match(pattern: str, text: str) -> bool:\n"
        "    '''Full-string linear-time matcher supporting *, ?, [abc], [a-z], [!0-9], and {foo,bar}.'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from globber import glob_match\n"
        "assert glob_match('*.py', 'app.py') is True\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_glob_matcher(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    import time as _time

    def _m():
        return _load_py(wd, "globber.py", "_sw_glob")

    def c5():
        t0 = _time.perf_counter()
        res = _m().glob_match("a*a*a*a*a*a*a*a*a*b", "a" * 60)
        return res is False and (_time.perf_counter() - t0) < 0.25

    return _run_checks([
        ("star_and_qmark", lambda: _m().glob_match("a?c*e", "axcyze") and not _m().glob_match("a?c", "ac")),
        ("char_ranges", lambda: _m().glob_match("[a-c][0-9]", "b7") and not _m().glob_match("[a-c][0-9]", "d7")),
        ("negated_class", lambda: _m().glob_match("[!0-9]x", "ax") and not _m().glob_match("[!0-9]x", "5x")),
        ("brace_expansion", lambda: _m().glob_match("file.{py,rs,go}", "file.rs") and not _m().glob_match("file.{py,rs}", "file.js")),
        ("linear_time_adversarial", c5),
        ("full_string_anchor", lambda: not _m().glob_match("foo", "foobar") and _m().glob_match("", "")),
    ])


# 11. sw_diff_apply (2-file: differ.py + applier.py)
def _setup_diff_apply(wd: Path) -> None:
    (wd / "differ.py").write_text(
        "def make_diff(old_text: str, new_text: str) -> list[dict]:\n"
        "    '''Return minimal list of ops: {'op': 'eq'|'del'|'ins', 'line': str}'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "applier.py").write_text(
        "def apply_diff(old_text: str, ops: list[dict]) -> str:\n"
        "    '''Apply ops from make_diff to old_text; raise ValueError on context/del mismatch.'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from differ import make_diff\n"
        "from applier import apply_diff\n"
        "ops = make_diff('a\\nb\\n', 'a\\nc\\n')\n"
        "assert apply_diff('a\\nb\\n', ops) == 'a\\nc\\n'\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_diff_apply(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _mods():
        return _load_py(wd, "differ.py", "_sw_diff"), _load_py(wd, "applier.py", "_sw_apply")

    def _rt(a, b):
        d, ap = _mods()
        ops = d.make_diff(a, b)
        return ap.apply_diff(a, ops) == b

    def c5():
        d, ap = _mods()
        ops = d.make_diff("x\ny\n", "x\nz\n")
        try:
            ap.apply_diff("WRONG\ny\n", ops)
            return False
        except ValueError:
            return True

    def c6():
        d, ap = _mods()
        ops = d.make_diff("a\nb\nc\nd\n", "a\nb\nX\nd\n")
        return sum(1 for o in ops if o["op"] == "eq") >= 3 and ap.apply_diff("a\nb\nc\nd\n", ops) == "a\nb\nX\nd\n"

    return _run_checks([
        ("roundtrip_basic", lambda: _rt("a\nb\nc\n", "a\nB\nc\n")),
        ("roundtrip_insert_delete", lambda: _rt("1\n2\n3\n", "0\n1\n3\n4\n")),
        ("roundtrip_empty_to_text", lambda: _rt("", "hello\nworld\n")),
        ("roundtrip_text_to_empty", lambda: _rt("a\nb\n", "")),
        ("mismatch_raises_valueerror", c5),
        ("keeps_unchanged_eq_ops", c6),
    ])


# 12. sw_template_eng (single-file tmpl.py)
def _setup_template_eng(wd: Path) -> None:
    (wd / "tmpl.py").write_text(
        "def render_template(source: str, ctx: dict | None = None) -> str:\n"
        "    '''Render {{ var }} (HTML-escaped), {{ var|raw }} (unescaped),\n"
        "    {% if cond %}...{% else %}...{% endif %}, and {% for x in items %}...{% endfor %}.'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from tmpl import render_template\n"
        "assert render_template('Hi {{ name }}!', {'name': 'Ada'}) == 'Hi Ada!'\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_template_eng(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _m():
        return _load_py(wd, "tmpl.py", "_sw_tmpl")

    return _run_checks([
        ("html_autoescape", lambda: _m().render_template("{{ x }}", {"x": "<b>&\"'</b>"}) == "&lt;b&gt;&amp;&quot;&#x27;&lt;/b&gt;"),
        ("raw_filter", lambda: _m().render_template("{{ x|raw }}", {"x": "<b>ok</b>"}) == "<b>ok</b>"),
        ("if_else_truthy_falsy", lambda: _m().render_template("{% if ok %}Y{% else %}N{% endif %}", {"ok": True}) == "Y" and _m().render_template("{% if ok %}Y{% else %}N{% endif %}", {"ok": False}) == "N"),
        ("for_loop", lambda: _m().render_template("{% for i in xs %}[{{ i }}]{% endfor %}", {"xs": [1, 2, 3]}) == "[1][2][3]"),
        ("nested_for_if", lambda: _m().render_template("{% for n in ns %}{% if n %}+{{ n }}{% endif %}{% endfor %}", {"ns": [0, 2, 0, 5]}) == "+2+5"),
        ("missing_var_empty_str", lambda: _m().render_template("a{{ nope }}b", {}) == "ab"),
    ])


# 13. sw_stack_calc (2-file: compiler.py + stackvm.py)
def _setup_stack_calc(wd: Path) -> None:
    (wd / "stackvm.py").write_text(
        "def exec_ops(ops: list[tuple], env: dict[str, int] | None = None) -> int:\n"
        "    '''Execute stack VM ops: ('PUSH', v), ('LOAD', name), ('STORE', name), ('ADD',), ('SUB',), ('MUL',), ('DIV',), ('JMP', idx), ('JZ', idx), ('RET',).'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "compiler.py").write_text(
        "def compile_expr(expr: str) -> list[tuple]:\n"
        "    '''Compile arithmetic expression (+ - * // parens, int literals, var names) into stackvm ops ending with RET.'''\n"
        "    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from compiler import compile_expr\n"
        "from stackvm import exec_ops\n"
        "assert exec_ops(compile_expr('2 + 3 * 4')) == 14\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_stack_calc(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _mods():
        return _load_py(wd, "compiler.py", "_sw_comp"), _load_py(wd, "stackvm.py", "_sw_svm")

    def c4():
        _, vm = _mods()
        ops = [
            ("PUSH", 5), ("STORE", "n"), ("PUSH", 0), ("STORE", "s"),
            ("LOAD", "n"), ("JZ", 15),
            ("LOAD", "s"), ("LOAD", "n"), ("ADD",), ("STORE", "s"),
            ("LOAD", "n"), ("PUSH", 1), ("SUB",), ("STORE", "n"),
            ("JMP", 4),
            ("LOAD", "s"), ("RET",),
        ]
        return vm.exec_ops(ops) == 15

    def c5():
        _, vm = _mods()
        try:
            vm.exec_ops([("PUSH", 1), ("PUSH", 0), ("DIV",), ("RET",)])
            return False
        except ZeroDivisionError:
            return True

    def c6():
        c, vm = _mods()
        ops = c.compile_expr("(x - 2) * (y + 3) // 2")
        return vm.exec_ops(ops, {"x": 8, "y": 1}) == 12

    return _run_checks([
        ("precedence", lambda: (lambda c, v: v.exec_ops(c.compile_expr("2 + 3 * 4 - 1")) == 13)(*_mods())),
        ("parens", lambda: (lambda c, v: v.exec_ops(c.compile_expr("(2 + 3) * (4 - 1)")) == 15)(*_mods())),
        ("vars_env", lambda: (lambda c, v: v.exec_ops(c.compile_expr("a * b + a"), {"a": 4, "b": 5}) == 24)(*_mods())),
        ("vm_loop_sum", c4),
        ("vm_div_zero", c5),
        ("compile_div_parens", c6),
    ])


# 14. sw_rate_router (2-file: limiter.py + dispatch.py)
def _setup_rate_router(wd: Path) -> None:
    (wd / "limiter.py").write_text(
        "class TokenBucket:\n"
        "    def __init__(self, rate: float, capacity: float, clock=None):\n"
        "        raise NotImplementedError\n"
        "    def allow(self, key: str, cost: float = 1.0) -> bool:\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "dispatch.py").write_text(
        "from limiter import TokenBucket\n"
        "class PrefixDispatcher:\n"
        "    def __init__(self, limiter: TokenBucket | None = None):\n"
        "        raise NotImplementedError\n"
        "    def register(self, prefix: str, handler) -> None:\n"
        "        raise NotImplementedError\n"
        "    def handle(self, path: str, client_key: str = 'anon') -> tuple[int, object]:\n"
        "        '''Longest-prefix match. Return (200, handler(path)), (404, None), or (429, None).'''\n"
        "        raise NotImplementedError\n",
        encoding="utf-8",
    )
    (wd / "test_smoke.py").write_text(
        "from limiter import TokenBucket\n"
        "from dispatch import PrefixDispatcher\n"
        "d = PrefixDispatcher(TokenBucket(10, 2, clock=lambda: 0.0))\n"
        "d.register('/api', lambda p: p)\n"
        "assert d.handle('/api/x', 'u1') == (200, '/api/x')\n"
        "print('SMOKE OK')\n",
        encoding="utf-8",
    )


def _grade_rate_router(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    def _mods():
        if str(wd) not in sys.path:
            sys.path.insert(0, str(wd))
        lm = _load_py(wd, "limiter.py", "limiter")
        dp = _load_py(wd, "dispatch.py", "_sw_dispatch")
        return lm, dp

    def c1():
        lm, _ = _mods()
        t = [0.0]
        tb = lm.TokenBucket(1.0, 2.0, clock=lambda: t[0])
        return tb.allow("a") and tb.allow("a") and not tb.allow("a")

    def c2():
        lm, _ = _mods()
        t = [0.0]
        tb = lm.TokenBucket(2.0, 2.0, clock=lambda: t[0])
        assert tb.allow("a", 2.0) and not tb.allow("a")
        t[0] = 0.5
        return tb.allow("a") and not tb.allow("a")

    def c3():
        lm, _ = _mods()
        t = [0.0]
        tb = lm.TokenBucket(1.0, 2.0, clock=lambda: t[0])
        assert tb.allow("a", 2.0)
        return tb.allow("b", 2.0)  # independent keys

    def c4():
        _, dp = _mods()
        d = dp.PrefixDispatcher()
        d.register("/api", lambda p: "root")
        d.register("/api/v2", lambda p: "v2")
        return d.handle("/api/v2/items") == (200, "v2") and d.handle("/api/v1") == (200, "root")

    def c5():
        _, dp = _mods()
        d = dp.PrefixDispatcher()
        d.register("/api", lambda p: "ok")
        return d.handle("/other") == (404, None)

    def c6():
        lm, dp = _mods()
        t = [0.0]
        d = dp.PrefixDispatcher(lm.TokenBucket(1.0, 1.0, clock=lambda: t[0]))
        d.register("/api", lambda p: "ok")
        ok1 = d.handle("/api/1", "c1") == (200, "ok")
        ok2 = d.handle("/api/2", "c1") == (429, None)
        ok3 = d.handle("/api/1", "c2") == (200, "ok")
        return ok1 and ok2 and ok3

    return _run_checks([
        ("bucket_burst_limit", c1),
        ("bucket_refill_rate", c2),
        ("bucket_per_key_isolation", c3),
        ("longest_prefix_match", c4),
        ("missing_route_404", c5),
        ("dispatch_enforces_429", c6),
    ])


SWARM_SWE_V2_EXTRA_TASKS: list[dict[str, Any]] = [
    {
        "id": "sw_mini_orm",
        "title": "Two-File In-Memory Table Store & Query Engine",
        "prompt": (
            "Implement `TableStore` in `store.py` (storing deep/shallow row copies so callers cannot mutate internal state) "
            "and `run_query(store, table, join=None, where=None, group_by=None, agg=None, order_by=None, desc=False)` in `query.py`. "
            "`join` is `(other_table, left_key, right_key, kind)` (`'inner'` or `'left'`; left join keeps unmatched rows with `None` fields). "
            "`agg` is `{out_col: (func, src_col)}` supporting `'count'`, `'sum'`, `'avg'`."
        ),
        "setup": _setup_mini_orm,
        "grade": _grade_mini_orm,
    },
    {
        "id": "sw_glob_matcher",
        "title": "Linear-Time Glob Pattern Matcher",
        "prompt": (
            "Implement `glob_match(pattern, text) -> bool` in `globber.py` (full-string anchored match). "
            "Support `*`, `?`, character classes `[abc]`, ranges `[a-z]`, negated classes `[!0-9]`, and brace alternatives `{py,rs,go}`. "
            "Must run in linear/polynomial time (no exponential backtracking on `a*a*a*...*b` vs 60 `'a'`s)."
        ),
        "setup": _setup_glob_matcher,
        "grade": _grade_glob_matcher,
    },
    {
        "id": "sw_diff_apply",
        "title": "Two-File Line Diff Generator & Strict Applier",
        "prompt": (
            "Implement `make_diff(old_text, new_text) -> list[dict]` in `differ.py` (using LCS/minimal ops of "
            "`{'op': 'eq'|'del'|'ins', 'line': str}` preserving unchanged lines as `'eq'`) and `apply_diff(old_text, ops) -> str` "
            "in `applier.py` (raising `ValueError` on any `'eq'`/`'del'` line mismatch or leftover unconsumed lines)."
        ),
        "setup": _setup_diff_apply,
        "grade": _grade_diff_apply,
    },
    {
        "id": "sw_template_eng",
        "title": "Safe HTML Template Engine",
        "prompt": (
            "Implement `render_template(source, ctx=None) -> str` in `tmpl.py`. Support `{{ var }}` (HTML-escaped with "
            "`html.escape(..., quote=True)`), `{{ var|raw }}` (unescaped), missing vars rendering as `''`, "
            "`{% if cond %}...{% else %}...{% endif %}`, and nested `{% for x in items %}...{% endfor %}`."
        ),
        "setup": _setup_template_eng,
        "grade": _grade_template_eng,
    },
    {
        "id": "sw_stack_calc",
        "title": "Two-File Arithmetic Compiler & Stack VM",
        "prompt": (
            "Implement `exec_ops(ops, env=None) -> int` in `stackvm.py` supporting `PUSH`, `LOAD`, `STORE`, `ADD`, `SUB`, "
            "`MUL`, `DIV` (integer `//`, raising `ZeroDivisionError`), `JMP`, `JZ`, `RET`; and `compile_expr(expr) -> list[tuple]` "
            "in `compiler.py` compiling `+`, `-`, `*`, `//`, parentheses, integer literals, and variable names ending with `('RET',)`."
        ),
        "setup": _setup_stack_calc,
        "grade": _grade_stack_calc,
    },
    {
        "id": "sw_rate_router",
        "title": "Two-File Token-Bucket Rate Limiter & Prefix Dispatcher",
        "prompt": (
            "Implement per-key `TokenBucket(rate, capacity, clock=None)` (`allow(key, cost=1.0) -> bool`) in `limiter.py` "
            "and `PrefixDispatcher(limiter=None)` (`register(prefix, handler)`, `handle(path, client_key='anon') -> (status, result)`) "
            "in `dispatch.py` with longest-prefix matching, `(404, None)` when unmatched, and `(429, None)` when rate-limited."
        ),
        "setup": _setup_rate_router,
        "grade": _grade_rate_router,
    },
]

SWARM_SWE_TRAIN_TASKS.extend(SWARM_SWE_V2_EXTRA_TASKS)

