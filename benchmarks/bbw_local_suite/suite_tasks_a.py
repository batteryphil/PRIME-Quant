"""Tasks 01-08 for the local BBW-style 16-task multi-file SWE benchmark suite.

Each task defines:
  - id: str
  - title: str
  - prompt: str (sent to the coding agent; NEVER contains hidden grading tests)
  - setup(workdir: Path) -> None (writes starter multi-file repo + public smoke test)
  - grade(workdir: Path) -> tuple[int, int, list[dict]] (runs 10 deterministic hidden checks)
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable


def _run_py_check(workdir: Path, code: str, timeout: float = 10.0) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workdir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode == 0:
            return True, (res.stdout.strip() or "ok")[:200]
        err = (res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}")
        return False, err.splitlines()[-1][:240]
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout}s"
    except Exception as exc:
        return False, str(exc)[:200]


def _run_checks(workdir: Path, checks: list[tuple[str, str]], timeout: float = 10.0) -> tuple[int, int, list[dict[str, Any]]]:
    passed = 0
    details: list[dict[str, Any]] = []
    for name, code in checks:
        ok, msg = _run_py_check(workdir, code, timeout=timeout)
        if ok:
            passed += 1
        details.append({"name": name, "passed": ok, "detail": msg})
    return passed, len(checks), details


def _write_files(workdir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# =============================================================================
# Task 01: Multi-file Double-Entry Ledger Engine
# =============================================================================
def _setup_01(wd: Path) -> None:
    _write_files(wd, {
        "models.py": '''from dataclasses import dataclass
from decimal import Decimal

class InsufficientFundsError(ValueError):
    pass

@dataclass(frozen=True)
class Entry:
    tx_id: str
    account: str
    amount: Decimal  # positive=debit/credit signed; sum per tx must be 0
    memo: str = ""
''',
        "ledger.py": '''from decimal import Decimal, ROUND_HALF_UP
from models import Entry, InsufficientFundsError

class Ledger:
    def __init__(self) -> None:
        self._balances: dict[str, Decimal] = {}
        self._txs: dict[str, list[Entry]] = {}
        self._reversed: dict[str, str] = {}

    def open_account(self, name: str, allow_negative: bool = False) -> None:
        # BUG: ignores allow_negative
        self._balances.setdefault(name, Decimal("0.00"))

    def balance(self, name: str) -> Decimal:
        return self._balances.get(name, Decimal("0.00"))

    def post(self, tx_id: str, postings: list[tuple[str, str | Decimal]], memo: str = "") -> None:
        # BUGS: float arithmetic, no rounding quantization, no idempotency check,
        # no rollback on insufficient funds, no zero-sum check
        if not postings:
            raise ValueError("empty postings")
        for acct, amt in postings:
            val = float(amt)
            self._balances[acct] = self._balances.get(acct, 0.0) + val
        self._txs[tx_id] = [Entry(tx_id, a, Decimal(str(v)), memo) for a, v in postings]

    def reverse(self, orig_tx_id: str, rev_tx_id: str) -> bool:
        # BUG: not implemented properly, not idempotent
        if orig_tx_id not in self._txs:
            raise KeyError(orig_tx_id)
        entries = self._txs[orig_tx_id]
        self.post(rev_tx_id, [(e.account, -e.amount) for e in entries], memo=f"REV:{orig_tx_id}")
        return True

    def all_entries(self) -> list[Entry]:
        out = []
        for entries in self._txs.values():
            out.extend(entries)
        return out
''',
        "export.py": '''from ledger import Ledger

def export_csv(ledger: Ledger) -> str:
    # BUG: not properly CSV-escaped, wrong decimal formatting
    lines = ["tx_id,account,amount,memo"]
    for e in ledger.all_entries():
        lines.append(f"{e.tx_id},{e.account},{e.amount},{e.memo}")
    return "\\n".join(lines) + "\\n"
''',
        "test_smoke.py": '''from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("cash", allow_negative=True)
l.open_account("alice")
l.post("tx1", [("cash", "-10.00"), ("alice", "10.00")], "deposit")
assert l.balance("alice") == Decimal("10.00")
print("smoke ok")
''',
    })


def _grade_01(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("decimal_precision", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("a", allow_negative=True); l.open_account("b")
for i in range(100):
    l.post(f"t{i}", [("a", "-0.1"), ("b", "0.1")])
assert l.balance("b") == Decimal("10.00") and l.balance("a") == Decimal("-10.00")
"""),
        ("half_up_rounding", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("a", allow_negative=True); l.open_account("b")
l.post("r1", [("a", "-1.005"), ("b", "1.005")])
assert l.balance("b") == Decimal("1.01") and l.balance("a") == Decimal("-1.01")
"""),
        ("zero_sum_enforced", """
from ledger import Ledger
l = Ledger()
l.open_account("a", allow_negative=True); l.open_account("b")
try:
    l.post("bad", [("a", "-10.00"), ("b", "9.99")])
    raise AssertionError("should fail")
except ValueError:
    pass
assert l.balance("a") == 0 and l.balance("b") == 0
"""),
        ("post_idempotent_same_tx", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("a", allow_negative=True); l.open_account("b")
l.post("dup", [("a", "-5.00"), ("b", "5.00")])
l.post("dup", [("a", "-5.00"), ("b", "5.00")])
assert l.balance("b") == Decimal("5.00")
"""),
        ("post_conflict_same_tx_id", """
from ledger import Ledger
l = Ledger()
l.open_account("a", allow_negative=True); l.open_account("b")
l.post("dup", [("a", "-5.00"), ("b", "5.00")])
try:
    l.post("dup", [("a", "-9.00"), ("b", "9.00")])
    raise AssertionError("should reject conflicting tx_id")
except ValueError:
    pass
"""),
        ("insufficient_funds_raises_and_rolls_back", """
from decimal import Decimal
from ledger import Ledger
from models import InsufficientFundsError
l = Ledger()
l.open_account("alice", allow_negative=False)
l.open_account("bob", allow_negative=False)
l.open_account("bank", allow_negative=True)
l.post("seed", [("bank", "-10.00"), ("alice", "10.00")])
try:
    l.post("over", [("bob", "15.00"), ("alice", "-15.00")])
    raise AssertionError("should raise InsufficientFundsError")
except InsufficientFundsError:
    pass
assert l.balance("alice") == Decimal("10.00") and l.balance("bob") == Decimal("0.00")
"""),
        ("reverse_restores_balances", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("bank", allow_negative=True); l.open_account("alice")
l.post("t1", [("bank", "-20.00"), ("alice", "20.00")])
l.reverse("t1", "r1")
assert l.balance("alice") == Decimal("0.00") and l.balance("bank") == Decimal("0.00")
"""),
        ("reverse_idempotent", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
l.open_account("bank", allow_negative=True); l.open_account("alice")
l.post("t1", [("bank", "-20.00"), ("alice", "20.00")])
l.reverse("t1", "r1")
l.reverse("t1", "r2")
assert l.balance("alice") == Decimal("0.00") and l.balance("bank") == Decimal("0.00")
"""),
        ("multi_leg_transaction", """
from decimal import Decimal
from ledger import Ledger
l = Ledger()
for a in ["bank", "alice", "bob", "fee"]:
    l.open_account(a, allow_negative=(a == "bank"))
l.post("ml", [("bank", "-100.00"), ("alice", "60.00"), ("bob", "35.50"), ("fee", "4.50")])
assert l.balance("alice") == Decimal("60.00") and l.balance("bob") == Decimal("35.50") and l.balance("fee") == Decimal("4.50")
"""),
        ("csv_export_escaped_and_formatted", """
import csv, io
from ledger import Ledger
from export import export_csv
l = Ledger()
l.open_account("bank", allow_negative=True); l.open_account("alice")
l.post("tx1", [("bank", "-10.5"), ("alice", "10.5")], memo='hello, "world"')
rows = list(csv.DictReader(io.StringIO(export_csv(l))))
assert len(rows) == 2
a_row = [r for r in rows if r["account"] == "alice"][0]
assert a_row["amount"] == "10.50" and a_row["memo"] == 'hello, "world"'
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 02: Mini SQL Engine (GROUP BY, HAVING, ORDER BY DESC, LEFT JOIN, NULL)
# =============================================================================
def _setup_02(wd: Path) -> None:
    _write_files(wd, {
        "executor.py": '''"""Mini SQL executor supporting SELECT, FROM, LEFT JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT."""
from __future__ import annotations
import re
from typing import Any

def query(sql: str, tables: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    # Starter: only handles trivial "SELECT * FROM tbl"
    m = re.match(r"^\\s*SELECT\\s+(.+?)\\s+FROM\\s+(\\w+)\\s*;?\\s*$", sql, re.I)
    if not m:
        raise NotImplementedError("Complete SQL query executor")
    cols, tbl = m.group(1).strip(), m.group(2).strip()
    rows = [dict(r) for r in tables.get(tbl, [])]
    if cols == "*":
        return rows
    col_list = [c.strip() for c in cols.split(",")]
    return [{c: r.get(c) for c in col_list} for r in rows]
''',
        "test_smoke.py": '''from executor import query
rows = query("SELECT name FROM users", {"users": [{"name": "Alice"}, {"name": "Bob"}]})
assert rows == [{"name": "Alice"}, {"name": "Bob"}]
print("smoke ok")
''',
    })


def _grade_02(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    data = """
TABLES = {
    "users": [
        {"id": 1, "name": "Alice", "dept": "eng", "salary": 120},
        {"id": 2, "name": "Bob", "dept": "eng", "salary": 100},
        {"id": 3, "name": "Carol", "dept": "sales", "salary": 90},
        {"id": 4, "name": "Dan", "dept": "sales", "salary": None},
        {"id": 5, "name": "Eve", "dept": "ops", "salary": 80},
    ],
    "orders": [
        {"oid": 10, "uid": 1, "amount": 50},
        {"oid": 11, "uid": 1, "amount": 30},
        {"oid": 12, "uid": 3, "amount": 100},
    ],
}
"""
    checks = [
        ("select_where_and", data + """
from executor import query
r = query("SELECT name FROM users WHERE dept = 'eng' AND salary >= 110", TABLES)
assert r == [{"name": "Alice"}]
"""),
        ("where_is_null", data + """
from executor import query
r = query("SELECT name FROM users WHERE salary IS NULL", TABLES)
assert r == [{"name": "Dan"}]
"""),
        ("where_is_not_null", data + """
from executor import query
r = query("SELECT name FROM users WHERE salary IS NOT NULL ORDER BY salary ASC", TABLES)
assert [x["name"] for x in r] == ["Eve", "Carol", "Bob", "Alice"]
"""),
        ("order_by_desc_limit", data + """
from executor import query
r = query("SELECT name FROM users WHERE salary IS NOT NULL ORDER BY salary DESC LIMIT 2", TABLES)
assert [x["name"] for x in r] == ["Alice", "Bob"]
"""),
        ("group_by_count_sum", data + """
from executor import query
r = query("SELECT dept, COUNT(*) AS cnt, SUM(salary) AS total FROM users GROUP BY dept ORDER BY dept ASC", TABLES)
assert r == [
    {"dept": "eng", "cnt": 2, "total": 220},
    {"dept": "ops", "cnt": 1, "total": 80},
    {"dept": "sales", "cnt": 2, "total": 90},
]
"""),
        ("group_by_having", data + """
from executor import query
r = query("SELECT dept, COUNT(*) AS cnt FROM users GROUP BY dept HAVING COUNT(*) >= 2 ORDER BY dept ASC", TABLES)
assert r == [{"dept": "eng", "cnt": 2}, {"dept": "sales", "cnt": 2}]
"""),
        ("group_by_avg_ignores_null", data + """
from executor import query
r = query("SELECT dept, AVG(salary) AS avg_s FROM users GROUP BY dept ORDER BY dept ASC", TABLES)
d = {x["dept"]: x["avg_s"] for x in r}
assert d["eng"] == 110 and d["sales"] == 90 and d["ops"] == 80
"""),
        ("left_join_preserves_unmatched", data + """
from executor import query
r = query("SELECT users.name, orders.amount FROM users LEFT JOIN orders ON users.id = orders.uid ORDER BY users.id ASC", TABLES)
assert len(r) == 6
dan = [x for x in r if x["name"] == "Dan"]
assert len(dan) == 1 and dan[0]["amount"] is None
"""),
        ("left_join_where_null", data + """
from executor import query
r = query("SELECT users.name FROM users LEFT JOIN orders ON users.id = orders.uid WHERE orders.amount IS NULL ORDER BY users.name ASC", TABLES)
assert [x["name"] for x in r] == ["Bob", "Dan", "Eve"]
"""),
        ("select_alias_and_null_order_last", data + """
from executor import query
r = query("SELECT name AS employee, salary FROM users ORDER BY salary DESC", TABLES)
assert r[0]["employee"] == "Alice" and r[-1]["employee"] == "Dan" and r[-1]["salary"] is None
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 03: Thread-Safe Rate Limiter + Circuit Breaker
# =============================================================================
def _setup_03(wd: Path) -> None:
    _write_files(wd, {
        "limiter.py": '''import time

class TokenBucket:
    def __init__(self, rate: float, capacity: float, clock=time.monotonic) -> None:
        self.rate = rate
        self.capacity = capacity
        self.clock = clock
        self.tokens = capacity
        self.last = clock()

    def allow(self, cost: float = 1.0) -> bool:
        # BUG: broken refill + no lock + ignores cost/capacity properly
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * 0.1)
        self.last = now
        self.tokens -= cost
        return False

class SlidingWindowLimiter:
    def __init__(self, max_requests: int, window_sec: float, clock=time.monotonic) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self.clock = clock
        self.hits = []

    def allow(self) -> bool:
        # BUG: never evicts old timestamps and not thread-safe
        self.hits.append(self.clock())
        return False
''',
        "breaker.py": '''import time

class CircuitOpenError(RuntimeError):
    pass

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 10.0, half_open_max_calls: int = 1, clock=time.monotonic) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.clock = clock
        self.state = "closed"
        self.failures = 0

    def call(self, fn, *args, **kwargs):
        # BUG: does not implement open / half-open / recovery / locking
        raise NotImplementedError
''',
        "client.py": '''from limiter import TokenBucket
from breaker import CircuitBreaker

class GuardedClient:
    def __init__(self, limiter, breaker) -> None:
        self.limiter = limiter
        self.breaker = breaker

    def execute(self, fn, *args, **kwargs):
        if not self.limiter.allow():
            raise RuntimeError("rate limited")
        return self.breaker.call(fn, *args, **kwargs)
''',
        "test_smoke.py": '''from limiter import TokenBucket
tb = TokenBucket(rate=1.0, capacity=2.0)
assert tb.allow() and tb.allow() and not tb.allow()
print("smoke ok")
''',
    })


def _grade_03(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("bucket_burst_and_refill", """
from limiter import TokenBucket
t = [0.0]
tb = TokenBucket(rate=2.0, capacity=3.0, clock=lambda: t[0])
assert tb.allow() and tb.allow() and tb.allow() and not tb.allow()
t[0] = 0.5
assert tb.allow() and not tb.allow()
"""),
        ("bucket_caps_at_capacity", """
from limiter import TokenBucket
t = [0.0]
tb = TokenBucket(rate=10.0, capacity=2.0, clock=lambda: t[0])
t[0] = 100.0
assert tb.allow() and tb.allow() and not tb.allow()
"""),
        ("bucket_thread_safe", """
import threading
from limiter import TokenBucket
tb = TokenBucket(rate=0.0, capacity=50.0, clock=lambda: 0.0)
ok = []
lock = threading.Lock()
def w():
    c = sum(1 for _ in range(30) if tb.allow())
    with lock: ok.append(c)
ts = [threading.Thread(target=w) for _ in range(10)]
[x.start() for x in ts]; [x.join() for x in ts]
assert sum(ok) == 50
"""),
        ("sliding_window_evicts", """
from limiter import SlidingWindowLimiter
t = [0.0]
sw = SlidingWindowLimiter(2, 10.0, clock=lambda: t[0])
assert sw.allow()
t[0] = 6.0; assert sw.allow() and not sw.allow()
t[0] = 10.0; assert sw.allow() and not sw.allow()
"""),
        ("sliding_window_thread_safe", """
import threading
from limiter import SlidingWindowLimiter
sw = SlidingWindowLimiter(40, 100.0, clock=lambda: 1.0)
ok = []
lock = threading.Lock()
def w():
    c = sum(1 for _ in range(20) if sw.allow())
    with lock: ok.append(c)
ts = [threading.Thread(target=w) for _ in range(10)]
[x.start() for x in ts]; [x.join() for x in ts]
assert sum(ok) == 40
"""),
        ("breaker_opens_after_threshold", """
from breaker import CircuitBreaker, CircuitOpenError
t = [0.0]
cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0, clock=lambda: t[0])
def boom(): raise ValueError("x")
for _ in range(3):
    try: cb.call(boom)
    except ValueError: pass
assert cb.state == "open"
try:
    cb.call(lambda: 1)
    raise AssertionError("should be open")
except CircuitOpenError:
    pass
"""),
        ("breaker_half_open_recovery", """
from breaker import CircuitBreaker
t = [0.0]
cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0, half_open_max_calls=1, clock=lambda: t[0])
def boom(): raise ValueError("x")
for _ in range(2):
    try: cb.call(boom)
    except ValueError: pass
t[0] = 5.1
assert cb.call(lambda: "ok") == "ok"
assert cb.state == "closed"
"""),
        ("breaker_half_open_failure_reopens", """
from breaker import CircuitBreaker, CircuitOpenError
t = [0.0]
cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0, half_open_max_calls=1, clock=lambda: t[0])
def boom(): raise ValueError("x")
for _ in range(2):
    try: cb.call(boom)
    except ValueError: pass
t[0] = 5.1
try: cb.call(boom)
except ValueError: pass
assert cb.state == "open"
try:
    cb.call(lambda: 1)
    raise AssertionError("must reopen")
except CircuitOpenError:
    pass
"""),
        ("breaker_success_resets_failures", """
from breaker import CircuitBreaker
cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)
def boom(): raise ValueError("x")
for _ in range(2):
    try: cb.call(boom)
    except ValueError: pass
cb.call(lambda: 1)
for _ in range(2):
    try: cb.call(boom)
    except ValueError: pass
assert cb.state == "closed"
"""),
        ("guarded_client_rejects_limit_without_tripping_breaker", """
from limiter import TokenBucket
from breaker import CircuitBreaker
from client import GuardedClient
tb = TokenBucket(rate=0.0, capacity=1.0, clock=lambda: 0.0)
cb = CircuitBreaker(failure_threshold=1, recovery_timeout=10.0, clock=lambda: 0.0)
gc = GuardedClient(tb, cb)
assert gc.execute(lambda: 42) == 42
try: gc.execute(lambda: 1)
except RuntimeError: pass
assert cb.state == "closed"
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 04: Content-Addressed Store & 3-Way Merge
# =============================================================================
def _setup_04(wd: Path) -> None:
    _write_files(wd, {
        "store.py": '''import hashlib
from pathlib import Path

class ObjectStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_blob(self, data: bytes) -> str:
        raise NotImplementedError

    def get_blob(self, oid: str) -> bytes:
        raise NotImplementedError

    def put_tree(self, entries: dict[str, str]) -> str:
        raise NotImplementedError

    def get_tree(self, oid: str) -> dict[str, str]:
        raise NotImplementedError

    def put_commit(self, tree: str, parents: list[str], message: str) -> str:
        raise NotImplementedError

    def get_commit(self, oid: str) -> dict:
        raise NotImplementedError
''',
        "merge.py": '''def three_way_merge(base: str, ours: str, theirs: str) -> tuple[str, bool]:
    """Return (merged_text, has_conflict)."""
    raise NotImplementedError
''',
        "patch.py": '''def apply_unified_patch(original: str, patch_text: str) -> str:
    """Apply a unified diff patch strictly; raise ValueError on context mismatch."""
    raise NotImplementedError
''',
        "test_smoke.py": '''import tempfile
from store import ObjectStore
print("starter loaded")
''',
    })


def _grade_04(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("blob_roundtrip_sha256", """
import tempfile, hashlib
from store import ObjectStore
with tempfile.TemporaryDirectory() as d:
    s = ObjectStore(d)
    oid = s.put_blob(b"hello world")
    assert oid == hashlib.sha256(b"blob:" + b"hello world").hexdigest() or len(oid) == 64
    assert s.get_blob(oid) == b"hello world"
"""),
        ("blob_dedup", """
import tempfile
from store import ObjectStore
with tempfile.TemporaryDirectory() as d:
    s = ObjectStore(d)
    assert s.put_blob(b"same") == s.put_blob(b"same")
    assert s.put_blob(b"same") != s.put_blob(b"diff")
"""),
        ("tree_deterministic_order", """
import tempfile
from store import ObjectStore
with tempfile.TemporaryDirectory() as d:
    s = ObjectStore(d)
    b1, b2 = s.put_blob(b"1"), s.put_blob(b"2")
    t1 = s.put_tree({"a.txt": b1, "b.txt": b2})
    t2 = s.put_tree({"b.txt": b2, "a.txt": b1})
    assert t1 == t2 and s.get_tree(t1) == {"a.txt": b1, "b.txt": b2}
"""),
        ("commit_roundtrip", """
import tempfile
from store import ObjectStore
with tempfile.TemporaryDirectory() as d:
    s = ObjectStore(d)
    t = s.put_tree({"f": s.put_blob(b"x")})
    c1 = s.put_commit(t, [], "init")
    c2 = s.put_commit(t, [c1], "next")
    d2 = s.get_commit(c2)
    assert d2["tree"] == t and d2["parents"] == [c1] and d2["message"] == "next"
"""),
        ("missing_object_raises", """
import tempfile
from store import ObjectStore
with tempfile.TemporaryDirectory() as d:
    s = ObjectStore(d)
    try: s.get_blob("0"*64); raise AssertionError("should fail")
    except (FileNotFoundError, KeyError): pass
"""),
        ("merge_no_conflict", """
from merge import three_way_merge
out, conf = three_way_merge("a\\nb\\nc\\n", "A\\nb\\nc\\n", "a\\nb\\nC\\n")
assert not conf and out == "A\\nb\\nC\\n"
"""),
        ("merge_identical_change", """
from merge import three_way_merge
out, conf = three_way_merge("a\\nb\\nc\\n", "a\\nX\\nc\\n", "a\\nX\\nc\\n")
assert not conf and out == "a\\nX\\nc\\n"
"""),
        ("merge_conflict_markers", """
from merge import three_way_merge
out, conf = three_way_merge("a\\nb\\nc\\n", "a\\nOUR\\nc\\n", "a\\nTHR\\nc\\n")
assert conf and "<<<<<<<" in out and "=======" in out and ">>>>>>>" in out and "OUR" in out and "THR" in out
"""),
        ("patch_apply_clean", """
import difflib
from patch import apply_unified_patch
orig = "line1\\nline2\\nline3\\nline4\\n"
tgt = "line1\\nLINE2\\nline3\\nline4\\nline5\\n"
diff = "".join(difflib.unified_diff(orig.splitlines(True), tgt.splitlines(True), fromfile="a", tofile="b"))
assert apply_unified_patch(orig, diff) == tgt
"""),
        ("patch_context_mismatch_raises", """
import difflib
from patch import apply_unified_patch
orig = "line1\\nline2\\nline3\\n"
tgt = "line1\\nLINE2\\nline3\\n"
diff = "".join(difflib.unified_diff(orig.splitlines(True), tgt.splitlines(True), fromfile="a", tofile="b"))
try:
    apply_unified_patch("line1\\nWRONG\\nline3\\n", diff)
    raise AssertionError("should raise ValueError")
except ValueError:
    pass
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 05: 5-Field Cron Parser & DST-Aware Scheduler
# =============================================================================
def _setup_05(wd: Path) -> None:
    _write_files(wd, {
        "parser.py": '''from dataclasses import dataclass

@dataclass(frozen=True)
class CronSpec:
    minutes: frozenset[int]
    hours: frozenset[int]
    doms: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]  # 0=Sunday .. 6=Saturday
    dom_wildcard: bool
    dow_wildcard: bool

def parse_cron(expr: str) -> CronSpec:
    raise NotImplementedError
''',
        "scheduler.py": '''from datetime import datetime
from zoneinfo import ZoneInfo
from parser import parse_cron

def next_runs(expr: str, start: datetime, n: int, tz_name: str = "UTC") -> list[datetime]:
    """Return next n matching datetimes strictly after start in timezone tz_name."""
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_05(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("parse_star_step", """
from parser import parse_cron
s = parse_cron("*/15 9-17 * * 1-5")
assert s.minutes == frozenset({0,15,30,45})
assert s.hours == frozenset(range(9,18))
assert s.dows == frozenset({1,2,3,4,5})
"""),
        ("parse_lists_and_sun_7", """
from parser import parse_cron
s = parse_cron("5,10,55 0 * 1,6,12 7")
assert s.minutes == frozenset({5,10,55}) and 0 in s.dows and s.months == frozenset({1,6,12})
"""),
        ("parse_range_with_step", """
from parser import parse_cron
s = parse_cron("1-10/3 * * * *")
assert s.minutes == frozenset({1,4,7,10})
"""),
        ("parse_invalid_raises", """
from parser import parse_cron
for bad in ["* * *", "60 * * * *", "* 24 * * *", "*/0 * * * *", "5-2 * * * *"]:
    try: parse_cron(bad); raise AssertionError(f"should fail: {bad}")
    except ValueError: pass
"""),
        ("next_runs_strictly_after", """
from datetime import datetime, timezone
from scheduler import next_runs
r = next_runs("*/15 * * * *", datetime(2026,1,1,12,0,tzinfo=timezone.utc), 3, "UTC")
assert [(x.hour, x.minute) for x in r] == [(12,15),(12,30),(12,45)]
"""),
        ("dst_spring_forward_skips_nonexistent", """
from datetime import datetime
from zoneinfo import ZoneInfo
from scheduler import next_runs
tz = ZoneInfo("America/Chicago")
# 2026-03-08 02:30 does not exist in America/Chicago
r = next_runs("30 2 * * *", datetime(2026,3,8,0,0,tzinfo=tz), 2, "America/Chicago")
assert (r[0].month, r[0].day, r[0].hour, r[0].minute) == (3,9,2,30)
"""),
        ("dst_fall_back_runs_once", """
from datetime import datetime
from zoneinfo import ZoneInfo
from scheduler import next_runs
tz = ZoneInfo("America/Chicago")
# 2026-11-01 01:30 occurs twice (CDT and CST); fire only once per calendar day (fold=0)
r = next_runs("30 1 * * *", datetime(2026,11,1,0,0,tzinfo=tz), 2, "America/Chicago")
assert (r[0].month, r[0].day, r[0].hour, r[0].minute) == (11,1,1,30)
assert (r[1].month, r[1].day, r[1].hour, r[1].minute) == (11,2,1,30)
"""),
        ("leap_year_feb_29", """
from datetime import datetime, timezone
from scheduler import next_runs
r = next_runs("0 0 29 2 *", datetime(2026,1,1,0,0,tzinfo=timezone.utc), 1, "UTC")
assert (r[0].year, r[0].month, r[0].day) == (2028,2,29)
"""),
        ("dom_and_dow_or_semantics", """
from datetime import datetime, timezone
from scheduler import next_runs
# Standard cron: when both dom and dow are restricted, either matches!
r = next_runs("0 9 15 * 1", datetime(2026,6,14,0,0,tzinfo=timezone.utc), 1, "UTC")
assert (r[0].month, r[0].day) == (6,15)
r2 = next_runs("0 9 20 * 1", datetime(2026,6,14,0,0,tzinfo=timezone.utc), 1, "UTC")
assert (r2[0].month, r2[0].day) == (6,15) # Monday
"""),
        ("returns_tz_aware_in_target_tz", """
from datetime import datetime, timezone
from scheduler import next_runs
r = next_runs("0 8 * * *", datetime(2026,5,1,0,0,tzinfo=timezone.utc), 2, "America/Chicago")
assert len(r) == 2 and r[0].tzinfo is not None and r[0].hour == 8
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 06: Content-Length Framed JSON-RPC 2.0 Server
# =============================================================================
def _setup_06(wd: Path) -> None:
    _write_files(wd, {
        "framing.py": '''import json

def encode_message(obj: dict | list) -> bytes:
    # BUG: uses str len instead of UTF-8 byte len!
    body = json.dumps(obj)
    return f"Content-Length: {len(body)}\\r\\n\\r\\n{body}".encode("utf-8")

class StreamDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[dict | list]:
        raise NotImplementedError
''',
        "rpc.py": '''from typing import Any, Callable

class JsonRpcServer:
    def __init__(self) -> None:
        self._methods: dict[str, Callable] = {}

    def register(self, name: str, fn: Callable) -> None:
        self._methods[name] = fn

    def handle_raw(self, payload: Any) -> dict | list | None:
        """Handle a parsed JSON-RPC 2.0 request/notification/batch. Return None for notifications."""
        raise NotImplementedError
''',
        "test_smoke.py": '''from framing import encode_message
assert b"Content-Length:" in encode_message({"a": 1})
print("smoke ok")
''',
    })


def _grade_06(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("utf8_byte_length", """
from framing import encode_message, StreamDecoder
msg = {"jsonrpc": "2.0", "id": 1, "result": "héllo 世界 🚀"}
raw = encode_message(msg)
header, body = raw.split(b"\\r\\n\\r\\n", 1)
assert int(header.decode().split(":")[1].strip()) == len(body)
"""),
        ("split_byte_by_byte", """
from framing import encode_message, StreamDecoder
d = StreamDecoder()
msgs = [{"id": 1, "x": "café"}, {"id": 2, "x": "日本語"}]
raw = encode_message(msgs[0]) + encode_message(msgs[1])
out = []
for i in range(len(raw)):
    out.extend(d.feed(raw[i:i+1]))
assert out == msgs
"""),
        ("multiple_in_one_chunk", """
from framing import encode_message, StreamDecoder
d = StreamDecoder()
raw = encode_message({"a": 1}) + encode_message({"b": 2}) + encode_message({"c": 3})
assert d.feed(raw) == [{"a": 1}, {"b": 2}, {"c": 3}]
"""),
        ("case_insensitive_header", """
import json
from framing import StreamDecoder
body = json.dumps({"ok": True}).encode()
d = StreamDecoder()
raw = f"content-length: {len(body)}\\r\\nX-Custom: 1\\r\\n\\r\\n".encode() + body
assert d.feed(raw) == [{"ok": True}]
"""),
        ("rpc_positional_and_named_params", """
from rpc import JsonRpcServer
s = JsonRpcServer()
s.register("sub", lambda a, b: a - b)
r1 = s.handle_raw({"jsonrpc": "2.0", "id": 1, "method": "sub", "params": [10, 3]})
r2 = s.handle_raw({"jsonrpc": "2.0", "id": 2, "method": "sub", "params": {"b": 3, "a": 10}})
assert r1["result"] == 7 and r2["result"] == 7 and r1["id"] == 1 and r2["id"] == 2
"""),
        ("rpc_notification_returns_none", """
from rpc import JsonRpcServer
s = JsonRpcServer(); seen = []
s.register("ping", lambda x: seen.append(x))
assert s.handle_raw({"jsonrpc": "2.0", "method": "ping", "params": [99]}) is None
assert seen == [99]
"""),
        ("rpc_method_not_found_32601", """
from rpc import JsonRpcServer
s = JsonRpcServer()
r = s.handle_raw({"jsonrpc": "2.0", "id": 5, "method": "nope"})
assert r["error"]["code"] == -32601 and r["id"] == 5
"""),
        ("rpc_invalid_request_32600", """
from rpc import JsonRpcServer
s = JsonRpcServer()
r = s.handle_raw({"foo": "bar"})
assert r["error"]["code"] == -32600
"""),
        ("rpc_invalid_params_32602", """
from rpc import JsonRpcServer
s = JsonRpcServer()
s.register("add", lambda a, b: a + b)
r = s.handle_raw({"jsonrpc": "2.0", "id": 3, "method": "add", "params": [1]})
assert r["error"]["code"] == -32602
"""),
        ("rpc_batch_mixed_with_notification", """
from rpc import JsonRpcServer
s = JsonRpcServer()
s.register("add", lambda a, b: a + b)
out = s.handle_raw([
    {"jsonrpc": "2.0", "id": 1, "method": "add", "params": [2, 3]},
    {"jsonrpc": "2.0", "method": "add", "params": [1, 1]},
    {"jsonrpc": "2.0", "id": 2, "method": "missing"},
])
assert isinstance(out, list) and len(out) == 2
assert out[0]["result"] == 5 and out[1]["error"]["code"] == -32601
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 07: Incremental Build DAG Cache Runner
# =============================================================================
def _setup_07(wd: Path) -> None:
    _write_files(wd, {
        "graph.py": '''class CycleError(ValueError):
    pass

def topo_sort(deps: dict[str, list[str]]) -> list[str]:
    """Return topological order (dependencies before dependents); raise CycleError on cycle."""
    raise NotImplementedError
''',
        "runner.py": '''from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

@dataclass
class TaskSpec:
    name: str
    deps: list[str]
    inputs: list[str]
    outputs: list[str]
    action: Callable[[Path], None]

class BuildRunner:
    def __init__(self, root: str | Path, cache_file: str | Path) -> None:
        self.root = Path(root)
        self.cache_file = Path(cache_file)

    def run(self, tasks: list[TaskSpec]) -> dict[str, str]:
        """Execute DAG incrementally. Return {name: 'ran' | 'cached' | 'skipped'}."""
        raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_07(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("topo_basic", """
from graph import topo_sort
o = topo_sort({"c": ["b"], "b": ["a"], "a": []})
assert o.index("a") < o.index("b") < o.index("c")
"""),
        ("topo_cycle_raises", """
from graph import topo_sort, CycleError
try:
    topo_sort({"a": ["b"], "b": ["c"], "c": ["a"]})
    raise AssertionError("should raise CycleError")
except CycleError:
    pass
"""),
        ("topo_self_cycle", """
from graph import topo_sort, CycleError
try:
    topo_sort({"a": ["a"]})
    raise AssertionError("should raise CycleError")
except CycleError:
    pass
"""),
        ("first_build_runs_all_in_order", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
order = []
with tempfile.TemporaryDirectory() as d:
    r = Path(d)
    (r/"in.txt").write_text("hi")
    br = BuildRunner(r, r/".cache.json")
    tasks = [
        TaskSpec("a", [], ["in.txt"], ["mid.txt"], lambda p: (order.append("a"), (p/"mid.txt").write_text((p/"in.txt").read_text()+"!"))),
        TaskSpec("b", ["a"], ["mid.txt"], ["out.txt"], lambda p: (order.append("b"), (p/"out.txt").write_text((p/"mid.txt").read_text().upper()))),
    ]
    st = br.run(tasks)
    assert st == {"a": "ran", "b": "ran"} and order == ["a", "b"] and (r/"out.txt").read_text() == "HI!"
"""),
        ("second_build_all_cached", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
calls = []
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"in.txt").write_text("hi")
    tasks = [
        TaskSpec("a", [], ["in.txt"], ["mid.txt"], lambda p: (calls.append("a"), (p/"mid.txt").write_text("x"))),
        TaskSpec("b", ["a"], ["mid.txt"], ["out.txt"], lambda p: (calls.append("b"), (p/"out.txt").write_text("y"))),
    ]
    BuildRunner(r, r/".cache.json").run(tasks)
    calls.clear()
    st = BuildRunner(r, r/".cache.json").run(tasks)
    assert st == {"a": "cached", "b": "cached"} and calls == []
"""),
        ("input_change_invalidates_downstream", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"in.txt").write_text("v1"); (r/"other.txt").write_text("o1")
    tasks = [
        TaskSpec("a", [], ["in.txt"], ["mid.txt"], lambda p: (p/"mid.txt").write_text((p/"in.txt").read_text())),
        TaskSpec("b", ["a"], ["mid.txt"], ["out.txt"], lambda p: (p/"out.txt").write_text((p/"mid.txt").read_text().upper())),
        TaskSpec("c", [], ["other.txt"], ["oc.txt"], lambda p: (p/"oc.txt").write_text("ok")),
    ]
    BuildRunner(r, r/".cache.json").run(tasks)
    (r/"in.txt").write_text("v2")
    st = BuildRunner(r, r/".cache.json").run(tasks)
    assert st == {"a": "ran", "b": "ran", "c": "cached"} and (r/"out.txt").read_text() == "V2"
"""),
        ("missing_output_reruns_task", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"in.txt").write_text("v1")
    tasks = [TaskSpec("a", [], ["in.txt"], ["out.txt"], lambda p: (p/"out.txt").write_text("built"))]
    BuildRunner(r, r/".cache.json").run(tasks)
    (r/"out.txt").unlink()
    st = BuildRunner(r, r/".cache.json").run(tasks)
    assert st == {"a": "ran"} and (r/"out.txt").exists()
"""),
        ("failure_skips_dependents_only", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
def boom(p): raise RuntimeError("fail")
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"i.txt").write_text("1")
    tasks = [
        TaskSpec("bad", [], ["i.txt"], ["bad.out"], boom),
        TaskSpec("dep", ["bad"], ["bad.out"], ["dep.out"], lambda p: (p/"dep.out").write_text("x")),
        TaskSpec("indep", [], ["i.txt"], ["ok.out"], lambda p: (p/"ok.out").write_text("ok")),
    ]
    st = BuildRunner(r, r/".cache.json").run(tasks)
    assert st["bad"] == "failed" and st["dep"] == "skipped" and st["indep"] == "ran"
"""),
        ("same_output_skips_downstream_optional_or_runs", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"in.txt").write_text("a")
    tasks = [
        TaskSpec("a", [], ["in.txt"], ["mid.txt"], lambda p: (p/"mid.txt").write_text("CONST")),
        TaskSpec("b", ["a"], ["mid.txt"], ["out.txt"], lambda p: (p/"out.txt").write_text("DONE")),
    ]
    BuildRunner(r, r/".cache.json").run(tasks)
    (r/"in.txt").write_text("b")
    st = BuildRunner(r, r/".cache.json").run(tasks)
    assert st["a"] == "ran" and st["b"] == "cached"
"""),
        ("diamond_dag_runs_once", """
import tempfile
from pathlib import Path
from runner import BuildRunner, TaskSpec
cnt = {"top": 0, "l": 0, "r": 0, "bot": 0}
with tempfile.TemporaryDirectory() as d:
    r = Path(d); (r/"i.txt").write_text("1")
    def mk(n, out):
        def f(p): cnt[n] += 1; (p/out).write_text(str(cnt[n]))
        return f
    tasks = [
        TaskSpec("top", [], ["i.txt"], ["t"], mk("top", "t")),
        TaskSpec("l", ["top"], ["t"], ["l"], mk("l", "l")),
        TaskSpec("r", ["top"], ["t"], ["r"], mk("r", "r")),
        TaskSpec("bot", ["l", "r"], ["l", "r"], ["b"], mk("bot", "b")),
    ]
    BuildRunner(r, r/".cache.json").run(tasks)
    assert cnt == {"top": 1, "l": 1, "r": 1, "bot": 1}
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 08: HTTP/1.1 Router, Middleware & Codec
# =============================================================================
def _setup_08(wd: Path) -> None:
    _write_files(wd, {
        "router.py": '''from dataclasses import dataclass, field
from typing import Any, Callable

@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str] = field(default_factory=dict)
    query: dict[str, list[str]] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

@dataclass
class Response:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

class Router:
    def __init__(self) -> None:
        self._routes = []
        self._middlewares = []

    def add_route(self, method: str, pattern: str, handler: Callable) -> None:
        raise NotImplementedError

    def use(self, mw: Callable) -> None:
        raise NotImplementedError

    def dispatch(self, method: str, raw_target: str, headers: dict[str, str] | None = None, body: bytes = b"") -> Response:
        raise NotImplementedError
''',
        "codec.py": '''def encode_chunked(chunks: list[bytes]) -> bytes:
    raise NotImplementedError

def decode_chunked(raw: bytes) -> bytes:
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_08(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("static_route", """
from router import Router, Response
rt = Router()
rt.add_route("GET", "/health", lambda req: Response(200, {}, b"ok"))
res = rt.dispatch("GET", "/health")
assert res.status == 200 and res.body == b"ok"
"""),
        ("path_params_and_decode", """
from router import Router, Response
rt = Router()
rt.add_route("GET", "/users/:id/posts/:pid", lambda req: Response(200, {}, f"{req.params['id']}:{req.params['pid']}".encode()))
res = rt.dispatch("GET", "/users/alice%20smith/posts/42")
assert res.status == 200 and res.body == b"alice smith:42"
"""),
        ("wildcard_route", """
from router import Router, Response
rt = Router()
rt.add_route("GET", "/static/*path", lambda req: Response(200, {}, req.params["path"].encode()))
res = rt.dispatch("GET", "/static/js/app/main.js")
assert res.status == 200 and res.body == b"js/app/main.js"
"""),
        ("query_parsing", """
import json
from router import Router, Response
rt = Router()
rt.add_route("GET", "/search", lambda req: Response(200, {}, json.dumps(req.query).encode()))
res = rt.dispatch("GET", "/search?tag=a&tag=b&q=hello+world")
q = json.loads(res.body)
assert q["tag"] == ["a", "b"] and q["q"] == ["hello world"]
"""),
        ("404_and_405_allow", """
from router import Router, Response
rt = Router()
rt.add_route("GET", "/items", lambda req: Response(200, {}, b"[]"))
rt.add_route("POST", "/items", lambda req: Response(201, {}, b"ok"))
assert rt.dispatch("GET", "/nope").status == 404
r405 = rt.dispatch("DELETE", "/items")
assert r405.status == 405
allow = {k.lower(): v for k, v in r405.headers.items()}.get("allow", "")
assert "GET" in allow and "POST" in allow
"""),
        ("middleware_onion_order", """
from router import Router, Response
rt = Router()
log = []
def mw1(req, nxt):
    log.append("1>"); r = nxt(req); log.append("<1"); return r
def mw2(req, nxt):
    log.append("2>"); r = nxt(req); log.append("<2"); return r
rt.use(mw1); rt.use(mw2)
rt.add_route("GET", "/x", lambda req: (log.append("H"), Response(200, {}, b"x"))[1])
rt.dispatch("GET", "/x")
assert log == ["1>", "2>", "H", "<2", "<1"]
"""),
        ("middleware_short_circuit", """
from router import Router, Response
rt = Router()
called = []
def auth(req, nxt):
    if req.headers.get("authorization") != "Bearer ok":
        return Response(401, {}, b"unauth")
    return nxt(req)
rt.use(auth)
rt.add_route("GET", "/secret", lambda req: (called.append(1), Response(200, {}, b"hi"))[1])
assert rt.dispatch("GET", "/secret").status == 401 and called == []
assert rt.dispatch("GET", "/secret", {"Authorization": "Bearer ok"}).status == 200
"""),
        ("etag_304_handling", """
from router import Router, Response
rt = Router()
rt.add_route("GET", "/doc", lambda req: Response(200, {"ETag": '"abc"'}, b"hello world"))
r1 = rt.dispatch("GET", "/doc")
etag = {k.lower(): v for k, v in r1.headers.items()}.get("etag", "")
assert etag == '"abc"'
r2 = rt.dispatch("GET", "/doc", {"If-None-Match": '"abc"'})
assert r2.status == 304 and r2.body == b""
"""),
        ("chunked_encode_decode", """
from codec import encode_chunked, decode_chunked
chunks = [b"hello ", b"world!", b""]
enc = encode_chunked(chunks)
assert enc.endswith(b"0\\r\\n\\r\\n")
assert decode_chunked(enc) == b"hello world!"
"""),
        ("chunked_invalid_raises", """
from codec import decode_chunked
try:
    decode_chunked(b"5\\r\\nhi\\r\\n")
    raise AssertionError("truncated chunk should raise ValueError")
except ValueError:
    pass
"""),
    ]
    return _run_checks(wd, checks)


TASKS_A: list[dict[str, Any]] = [
    {
        "id": "01_ledger_engine",
        "title": "Double-Entry Ledger Engine (Decimal, Idempotency, Rollback, CSV)",
        "prompt": (
            "Fix the multi-file double-entry ledger (`models.py`, `ledger.py`, `export.py`).\n"
            "Requirements:\n"
            "1. Use `Decimal` quantized to `0.01` with `ROUND_HALF_UP` (no float arithmetic).\n"
            "2. `open_account(name, allow_negative=False)` must remember `allow_negative`.\n"
            "3. `post(tx_id, postings, memo='')`: enforce non-empty postings and exact zero sum after rounding (else `ValueError`). "
            "If `tx_id` already exists with identical normalized postings, treat as idempotent no-op; if different postings, raise `ValueError`. "
            "Validate atomically that no account with `allow_negative=False` ends up with balance `< 0` (else raise `InsufficientFundsError` leaving all balances unchanged).\n"
            "4. `reverse(orig_tx_id, rev_tx_id)`: reverse an original transaction by posting negated entries; idempotent per `orig_tx_id` (second reverse returns False without changing balances).\n"
            "5. `export_csv(ledger)`: valid RFC-4180 CSV via `csv` module with `0.00`-formatted amounts and header `tx_id,account,amount,memo`."
        ),
        "setup": _setup_01,
        "grade": _grade_01,
    },
    {
        "id": "02_mini_sql",
        "title": "Mini SQL Executor (WHERE, NULL, GROUP BY, HAVING, LEFT JOIN, ORDER BY)",
        "prompt": (
            "Implement `query(sql, tables)` in `executor.py` supporting case-insensitive SQL:\n"
            "- `SELECT col1 [AS alias1], ... | *` including aggregates `COUNT(*)`, `COUNT(col)`, `SUM(col)`, `AVG(col)` (ignoring `None` for col aggregates).\n"
            "- `FROM tbl [LEFT JOIN tbl2 ON tbl.k1 = tbl2.k2]` (preserve unmatched left rows with `None` for right columns; support qualified `tbl.col` names in SELECT/WHERE/ON/ORDER BY and return unqualified column name unless aliased).\n"
            "- `WHERE` with `AND`, `=`, `!=`, `<`, `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`, integer/float/single-quoted string literals.\n"
            "- `GROUP BY col` and `HAVING <agg_or_col> <op> <num>`.\n"
            "- `ORDER BY col [ASC|DESC]` with `None` values sorted LAST regardless of ASC/DESC.\n"
            "- `LIMIT n`."
        ),
        "setup": _setup_02,
        "grade": _grade_02,
    },
    {
        "id": "03_circuit_limiter",
        "title": "Thread-Safe Rate Limiter & Circuit Breaker",
        "prompt": (
            "Fix `limiter.py` and `breaker.py` (keep `client.py` compatible):\n"
            "1. `TokenBucket(rate, capacity, clock)`: thread-safe via `threading.Lock`, refill using `clock()`, cap at `capacity`, return `True` and deduct `cost` if sufficient else `False`.\n"
            "2. `SlidingWindowLimiter(max_requests, window_sec, clock)`: thread-safe, evict timestamps where `now - ts >= window_sec`, allow if count `< max_requests`.\n"
            "3. `CircuitBreaker(failure_threshold, recovery_timeout, half_open_max_calls, clock)`: thread-safe state machine (`'closed'`, `'open'`, `'half_open'`). "
            "Open after `failure_threshold` consecutive exceptions (reset on success in closed state). While `'open'`, raise `CircuitOpenError` until `now - opened_at >= recovery_timeout`, then move to `'half_open'`. "
            "In `'half_open'`, allow up to `half_open_max_calls` trial calls: success closes and resets; failure reopens immediately and resets the recovery timer."
        ),
        "setup": _setup_03,
        "grade": _grade_03,
    },
    {
        "id": "04_mini_git_patch",
        "title": "Content-Addressed Object Store, 3-Way Merge & Unified Patch",
        "prompt": (
            "Implement `store.py`, `merge.py`, and `patch.py`:\n"
            "1. `ObjectStore(root)`: SHA-256 content-addressed disk store (`put_blob`/`get_blob`, deterministic sorted `put_tree`/`get_tree`, `put_commit(tree, parents, message)`/`get_commit`). Raise `FileNotFoundError` or `KeyError` on missing object.\n"
            "2. `three_way_merge(base, ours, theirs) -> (merged_text, has_conflict)`: line-level 3-way merge. Non-overlapping or identical edits merge cleanly; overlapping differing edits emit `<<<<<<< ours`, `=======`, `>>>>>>> theirs` conflict markers and return `has_conflict=True`.\n"
            "3. `apply_unified_patch(original, patch_text) -> str`: apply unified diff hunks (`@@ -l,c +l,c @@`) strictly, raising `ValueError` on context or line-content mismatch."
        ),
        "setup": _setup_04,
        "grade": _grade_04,
    },
    {
        "id": "05_cron_tz",
        "title": "5-Field Cron Parser & DST-Aware Scheduler",
        "prompt": (
            "Implement `parser.py` and `scheduler.py`:\n"
            "1. `parse_cron(expr) -> CronSpec`: 5 fields (`min hour dom month dow`). Support `*`, integers, lists (`,`), ranges (`a-b`), steps (`*/s`, `a-b/s`). Map dow `7` -> `0` (Sunday). Validate bounds (`min 0-59`, `hour 0-23`, `dom 1-31`, `month 1-12`, `dow 0-7`, `step >= 1`, `a <= b`) raising `ValueError` on invalid syntax/range.\n"
            "2. `next_runs(expr, start, n, tz_name='UTC') -> list[datetime]`: return next `n` tz-aware datetimes strictly after `start` in `ZoneInfo(tz_name)`. "
            "Use standard cron semantics: if both `dom` and `dow` are non-wildcard, match if EITHER matches. "
            "Skip nonexistent spring-forward DST local times, fire ambiguous fall-back times only ONCE (`fold=0`), and handle leap years (Feb 29)."
        ),
        "setup": _setup_05,
        "grade": _grade_05,
    },
    {
        "id": "06_jsonrpc_framing",
        "title": "Content-Length Byte-Stream Framing & JSON-RPC 2.0 Server",
        "prompt": (
            "Implement `framing.py` and `rpc.py`:\n"
            "1. `encode_message(obj) -> bytes`: UTF-8 JSON with `Content-Length: <byte_length>\\r\\n\\r\\n<body>` (exact UTF-8 byte length, not char length!).\n"
            "2. `StreamDecoder.feed(chunk: bytes) -> list[dict|list]`: incremental byte-stream parser handling split headers/bodies (even 1 byte at a time), multiple messages per chunk, extra headers, and case-insensitive `content-length`.\n"
            "3. `JsonRpcServer.handle_raw(payload)`: full JSON-RPC 2.0 dispatch supporting positional (`list`) and named (`dict`) params, notifications (no `id` -> return `None`), batch arrays (omit notification responses), and standard error codes (`-32600` invalid request, `-32601` method not found, `-32602` invalid params, `-32603` internal error)."
        ),
        "setup": _setup_06,
        "grade": _grade_06,
    },
    {
        "id": "07_dag_cache",
        "title": "Incremental Build DAG Runner with SHA-256 Cache",
        "prompt": (
            "Implement `graph.py` and `runner.py`:\n"
            "1. `topo_sort(deps: dict[str, list[str]]) -> list[str]`: dependencies before dependents; raise `CycleError` on any cycle including self-cycles.\n"
            "2. `BuildRunner(root, cache_file).run(tasks) -> dict[str, str]`: execute tasks in topo order. Persist JSON cache of input SHA-256 hashes and output SHA-256 hashes. "
            "If task outputs all exist and match cached input+output hashes, mark `'cached'` and skip action. Otherwise run action; on exception mark `'failed'`, propagate `'skipped'` to downstream dependents (leaving independent branches running). Return status dict with `'ran' | 'cached' | 'skipped' | 'failed'`."
        ),
        "setup": _setup_07,
        "grade": _grade_07,
    },
    {
        "id": "08_http_router",
        "title": "HTTP/1.1 Router, Onion Middleware, ETag/304 & Chunked Codec",
        "prompt": (
            "Implement `router.py` and `codec.py`:\n"
            "1. `Router`: `add_route(method, pattern, handler)` supporting static segments, `:param` (URL-decoded), and trailing `*wildcard` capturing remaining path. "
            "`dispatch(method, raw_target, headers=None, body=b'')` parses query string into `dict[str, list[str]]` (`parse_qs`), returns 404 if no path matches, 405 with `Allow` header if path matches other method(s). "
            "Support onion middleware via `use(mw)` where `mw(req, nxt) -> Response` can short-circuit. "
            "On `GET` responses with an `ETag` header, if request `If-None-Match` (case-insensitive header lookup) matches, return `304` with empty body.\n"
            "2. `encode_chunked(chunks)` / `decode_chunked(raw)`: HTTP/1.1 chunked transfer encoding; raise `ValueError` on truncated/malformed chunked data."
        ),
        "setup": _setup_08,
        "grade": _grade_08,
    },
]
