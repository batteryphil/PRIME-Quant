"""Tasks 09-16 for the local BBW-style 16-task multi-file SWE benchmark suite."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from suite_tasks_a import _run_checks, _write_files


# =============================================================================
# Task 09: Crash-Safe WAL Key-Value Store (CRC32, Torn Writes, Tombstones, Compact)
# =============================================================================
def _setup_09(wd: Path) -> None:
    _write_files(wd, {
        "wal.py": '''import struct, zlib
from pathlib import Path

# Record format suggestion: [crc32:4][op:1][klen:4][vlen:4][key][val]
OP_PUT = 1
OP_DEL = 2

def append_record(path: Path, op: int, key: bytes, val: bytes = b"") -> None:
    raise NotImplementedError

def read_valid_records(path: Path) -> list[tuple[int, bytes, bytes]]:
    """Read records sequentially; stop cleanly at first truncated or CRC-corrupted record."""
    raise NotImplementedError
''',
        "store.py": '''from pathlib import Path
from wal import OP_PUT, OP_DEL, append_record, read_valid_records

class WALStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def put(self, key: str, value: str) -> None:
        raise NotImplementedError

    def get(self, key: str) -> str | None:
        raise NotImplementedError

    def delete(self, key: str) -> bool:
        raise NotImplementedError

    def scan(self, start: str = "", end: str | None = None) -> list[tuple[str, str]]:
        """Sorted list of (key, value) with start <= key < end (or unbounded if end is None)."""
        raise NotImplementedError

    def compact(self) -> None:
        raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_09(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("put_get_overwrite", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    s = WALStore(f"{d}/db.wal")
    s.put("a", "1"); s.put("b", "2"); s.put("a", "3")
    assert s.get("a") == "3" and s.get("b") == "2" and s.get("missing") is None
"""),
        ("reopen_durability", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = f"{d}/db.wal"
    s = WALStore(p); s.put("k1", "v1"); s.put("k2", "hello 世界")
    s2 = WALStore(p)
    assert s2.get("k1") == "v1" and s2.get("k2") == "hello 世界"
"""),
        ("delete_tombstone_persists", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = f"{d}/db.wal"
    s = WALStore(p); s.put("x", "1"); assert s.delete("x") is True; assert s.delete("x") is False
    s2 = WALStore(p)
    assert s2.get("x") is None
"""),
        ("torn_write_recovery", """
import tempfile
from pathlib import Path
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "db.wal"
    s = WALStore(p); s.put("good", "yes")
    with open(p, "ab") as f: f.write(b"\\x01\\x02\\x03\\x04\\x01partial")
    s2 = WALStore(p)
    assert s2.get("good") == "yes"
    s2.put("after", "ok")
    # Fresh reopen should also see 'after' if WAL was truncated or cleanly handled
    assert s2.get("after") == "ok"
"""),
        ("crc_corruption_ignored", """
import tempfile
from pathlib import Path
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "db.wal"
    s = WALStore(p); s.put("a", "clean")
    sz = p.stat().st_size
    s.put("b", "corruptme")
    data = bytearray(p.read_bytes())
    data[sz + 1] ^= 0xFF
    p.write_bytes(data)
    s2 = WALStore(p)
    assert s2.get("a") == "clean" and s2.get("b") is None
"""),
        ("scan_sorted_range", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    s = WALStore(f"{d}/db.wal")
    for k in ["d", "b", "a", "c", "e"]: s.put(k, k.upper())
    s.delete("c")
    assert s.scan("b", "e") == [("b", "B"), ("d", "D")]
    assert s.scan("d") == [("d", "D"), ("e", "E")]
"""),
        ("compact_shrinks_and_preserves", """
import tempfile
from pathlib import Path
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "db.wal"
    s = WALStore(p)
    for i in range(100): s.put("hot", f"val{i}")
    s.put("keep", "ok"); s.put("gone", "bye"); s.delete("gone")
    before = p.stat().st_size
    s.compact()
    after = p.stat().st_size
    assert after < before // 5
    s2 = WALStore(p)
    assert s2.get("hot") == "val99" and s2.get("keep") == "ok" and s2.get("gone") is None
"""),
        ("empty_key_and_value", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    s = WALStore(f"{d}/db.wal")
    s.put("", "emptyk"); s.put("emptyv", "")
    s2 = WALStore(f"{d}/db.wal")
    assert s2.get("") == "emptyk" and s2.get("emptyv") == ""
"""),
        ("put_after_delete", """
import tempfile
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = f"{d}/db.wal"
    s = WALStore(p); s.put("a", "1"); s.delete("a"); s.put("a", "2")
    assert WALStore(p).get("a") == "2"
"""),
        ("corrupt_tail_truncate_on_reopen", """
import tempfile
from pathlib import Path
from store import WALStore
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "db.wal"
    s = WALStore(p); s.put("k1", "v1")
    with open(p, "ab") as f: f.write(b"\\xde\\xad\\xbe")
    s2 = WALStore(p); s2.put("k2", "v2")
    s3 = WALStore(p)
    assert s3.get("k1") == "v1" and s3.get("k2") == "v2"
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 10: Mini Language Compiler & Stack VM (Closures, Short-Circuit, Guard)
# =============================================================================
def _setup_10(wd: Path) -> None:
    _write_files(wd, {
        "vm.py": '''"""Tiny expression/statement evaluator & VM API: run_program(ast) -> value."""
from __future__ import annotations
from typing import Any

class VMRuntimeError(RuntimeError):
    pass

def run_program(stmts: list[tuple]) -> Any:
    """Execute AST statement list in a lexical environment with closures, short-circuit and/or, and recursion guard.
    Supported AST nodes:
      ("const", val)
      ("var", name)
      ("let", name, expr)
      ("set", name, expr)
      ("bin", op, left, right)  # +, -, *, /, ==, !=, <, <=, >, >=, and, or
      ("if", cond, then_stmts, else_stmts)
      ("while", cond, body_stmts)
      ("fn", name, params, body_stmts)
      ("call", fn_expr, arg_exprs)
      ("return", expr)
    """
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_10(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("arith_and_vars", """
from vm import run_program
res = run_program([
    ("let", "x", ("bin", "+", ("const", 2), ("bin", "*", ("const", 3), ("const", 4)))),
    ("return", ("var", "x")),
])
assert res == 14
"""),
        ("short_circuit_and", """
from vm import run_program
res = run_program([
    ("let", "hits", ("const", 0)),
    ("fn", "bump", [], [("set", "hits", ("bin", "+", ("var", "hits"), ("const", 1))), ("return", ("const", True))]),
    ("let", "r", ("bin", "and", ("const", False), ("call", ("var", "bump"), []))),
    ("return", ("var", "hits")),
])
assert res == 0
"""),
        ("short_circuit_or", """
from vm import run_program
res = run_program([
    ("let", "hits", ("const", 0)),
    ("fn", "bump", [], [("set", "hits", ("bin", "+", ("var", "hits"), ("const", 1))), ("return", ("const", False))]),
    ("let", "r", ("bin", "or", ("const", True), ("call", ("var", "bump"), []))),
    ("return", ("var", "hits")),
])
assert res == 0
"""),
        ("closure_captures_outer", """
from vm import run_program
res = run_program([
    ("fn", "make_adder", ["n"], [
        ("fn", "add", ["x"], [("return", ("bin", "+", ("var", "n"), ("var", "x")))]),
        ("return", ("var", "add")),
    ]),
    ("let", "a5", ("call", ("var", "make_adder"), [("const", 5)])),
    ("let", "a10", ("call", ("var", "make_adder"), [("const", 10)])),
    ("return", ("bin", "+", ("call", ("var", "a5"), [("const", 3)]), ("call", ("var", "a10"), [("const", 3)]))),
])
assert res == 21
"""),
        ("closure_mutable_counter", """
from vm import run_program
res = run_program([
    ("fn", "counter", [], [
        ("let", "c", ("const", 0)),
        ("fn", "inc", [], [("set", "c", ("bin", "+", ("var", "c"), ("const", 1))), ("return", ("var", "c"))]),
        ("return", ("var", "inc")),
    ]),
    ("let", "c1", ("call", ("var", "counter"), [])),
    ("let", "c2", ("call", ("var", "counter"), [])),
    ("call", ("var", "c1"), []),
    ("call", ("var", "c1"), []),
    ("return", ("bin", "+", ("call", ("var", "c1"), []), ("call", ("var", "c2"), []))),
])
assert res == 4
"""),
        ("recursion_factorial", """
from vm import run_program
res = run_program([
    ("fn", "fact", ["n"], [
        ("if", ("bin", "<=", ("var", "n"), ("const", 1)), [("return", ("const", 1))], []),
        ("return", ("bin", "*", ("var", "n"), ("call", ("var", "fact"), [("bin", "-", ("var", "n"), ("const", 1))]))),
    ]),
    ("return", ("call", ("var", "fact"), [("const", 6)])),
])
assert res == 720
"""),
        ("while_loop_sum", """
from vm import run_program
res = run_program([
    ("let", "i", ("const", 1)),
    ("let", "s", ("const", 0)),
    ("while", ("bin", "<=", ("var", "i"), ("const", 10)), [
        ("set", "s", ("bin", "+", ("var", "s"), ("var", "i"))),
        ("set", "i", ("bin", "+", ("var", "i"), ("const", 1))),
    ]),
    ("return", ("var", "s")),
])
assert res == 55
"""),
        ("recursion_guard_raises", """
from vm import run_program, VMRuntimeError
try:
    run_program([
        ("fn", "inf", [], [("return", ("call", ("var", "inf"), []))]),
        ("return", ("call", ("var", "inf"), [])),
    ])
    raise AssertionError("should raise VMRuntimeError")
except VMRuntimeError:
    pass
"""),
        ("div_zero_raises", """
from vm import run_program, VMRuntimeError
try:
    run_program([("return", ("bin", "/", ("const", 1), ("const", 0)))])
    raise AssertionError("should raise VMRuntimeError")
except VMRuntimeError:
    pass
"""),
        ("undefined_var_raises", """
from vm import run_program, VMRuntimeError
try:
    run_program([("return", ("var", "nope"))])
    raise AssertionError("should raise VMRuntimeError")
except VMRuntimeError:
    pass
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 11: Safe Markdown-to-HTML Renderer (XSS-Safe)
# =============================================================================
def _setup_11(wd: Path) -> None:
    _write_files(wd, {
        "render.py": '''def render_markdown(md: str) -> str:
    """Render Markdown safely to HTML (escape raw HTML, block javascript:/data:/vbscript: URLs)."""
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_11(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("headings_and_paragraphs", """
from render import render_markdown
h = render_markdown("# Title\\n\\nHello world")
assert "<h1>Title</h1>" in h and "<p>Hello world</p>" in h
"""),
        ("bold_italic_code", """
from render import render_markdown
h = render_markdown("Use **bold**, *italic*, and `x < y`.")
assert "<strong>bold</strong>" in h and "<em>italic</em>" in h and "<code>x &lt; y</code>" in h
"""),
        ("fenced_code_block_escapes_html", """
from render import render_markdown
h = render_markdown("```python\\nprint('<script>')\\n```")
assert "<pre><code" in h and "&lt;script&gt;" in h and "<script>" not in h
"""),
        ("raw_html_escaped", """
from render import render_markdown
h = render_markdown("Hello <script>alert(1)</script> & <b>hi</b>")
assert "<script>" not in h and "&lt;script&gt;" in h and "&amp;" in h
"""),
        ("safe_https_link", """
from render import render_markdown
h = render_markdown("[Open](https://example.com/a?x=1&y=2)")
assert '<a href="https://example.com/a?x=1&amp;y=2">Open</a>' in h
"""),
        ("blocks_javascript_url", """
from render import render_markdown
h = render_markdown("[click](javascript:alert(1))")
assert "javascript:" not in h.lower() and "click" in h
"""),
        ("blocks_obfuscated_js_and_data_url", """
from render import render_markdown
h = render_markdown("[a](JaVaScRiPt:alert(1)) [b](data:text/html,<script>x</script>)")
assert "javascript:" not in h.lower() and "data:text/html" not in h.lower()
"""),
        ("unordered_nested_list", """
from render import render_markdown
h = render_markdown("- one\\n  - sub\\n- two")
assert h.count("<ul>") >= 2 and "<li>one" in h and "<li>sub</li>" in h and "<li>two</li>" in h
"""),
        ("ordered_list", """
from render import render_markdown
h = render_markdown("1. first\\n2. second")
assert "<ol>" in h and "<li>first</li>" in h and "<li>second</li>" in h
"""),
        ("inline_code_protects_markdown", """
from render import render_markdown
h = render_markdown("`**not bold** *not italic*`")
assert "<strong>" not in h and "<em>" not in h and "**not bold**" in h
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 12: Config Schema Validator, Env Interpolation & v1->v2->v3 Migrator
# =============================================================================
def _setup_12(wd: Path) -> None:
    _write_files(wd, {
        "loader.py": '''from typing import Any

class ConfigError(ValueError):
    pass

def interpolate_env(obj: Any, env: dict[str, str] | None = None) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} in strings."""
    raise NotImplementedError

def migrate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Migrate config schema version 1 -> 2 -> 3 losslessly without mutating input.
    v1: {"version": 1, "host": str, "port": int, "debug": bool}
    v2: {"version": 2, "server": {"host": str, "port": int}, "logging": {"level": "DEBUG" if debug else "INFO"}}
    v3: {"version": 3, "server": {"host": str, "port": int, "tls": False}, "logging": {"level": str, "format": "json"}}
    """
    raise NotImplementedError

def load_and_validate(cfg: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, Any]:
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_12(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("env_interp_basic", """
from loader import interpolate_env
out = interpolate_env({"url": "http://${HOST}:${PORT:-8080}/api", "list": ["${X:-def}"]}, {"HOST": "localhost"})
assert out == {"url": "http://localhost:8080/api", "list": ["def"]}
"""),
        ("env_interp_missing_no_default_raises", """
from loader import interpolate_env, ConfigError
try:
    interpolate_env({"k": "${NOPE}"}, {})
    raise AssertionError("should raise ConfigError")
except ConfigError:
    pass
"""),
        ("env_interp_empty_default", """
from loader import interpolate_env
assert interpolate_env({"k": "${MISSING:-}"}, {}) == {"k": ""}
"""),
        ("migrate_v1_to_v3_debug_true", """
import copy
from loader import migrate_config
c1 = {"version": 1, "host": "0.0.0.0", "port": 9000, "debug": True}
orig = copy.deepcopy(c1)
c3 = migrate_config(c1)
assert c1 == orig
assert c3 == {"version": 3, "server": {"host": "0.0.0.0", "port": 9000, "tls": False}, "logging": {"level": "DEBUG", "format": "json"}}
"""),
        ("migrate_v1_to_v3_debug_false", """
from loader import migrate_config
c3 = migrate_config({"version": 1, "host": "127.0.0.1", "port": 80, "debug": False})
assert c3["logging"]["level"] == "INFO" and c3["version"] == 3
"""),
        ("migrate_v2_to_v3", """
from loader import migrate_config
c3 = migrate_config({"version": 2, "server": {"host": "a", "port": 1234}, "logging": {"level": "WARN"}})
assert c3 == {"version": 3, "server": {"host": "a", "port": 1234, "tls": False}, "logging": {"level": "WARN", "format": "json"}}
"""),
        ("migrate_v3_idempotent", """
from loader import migrate_config
c3 = {"version": 3, "server": {"host": "a", "port": 443, "tls": True}, "logging": {"level": "ERROR", "format": "text"}}
assert migrate_config(c3) == c3
"""),
        ("migrate_unknown_version_raises", """
from loader import migrate_config, ConfigError
try: migrate_config({"version": 99}); raise AssertionError("fail")
except ConfigError: pass
"""),
        ("validate_port_bounds_and_types", """
from loader import load_and_validate, ConfigError
for bad_p in [0, 70000, "notint", True]:
    try:
        load_and_validate({"version": 3, "server": {"host": "a", "port": bad_p, "tls": False}, "logging": {"level": "INFO", "format": "json"}})
        raise AssertionError(f"bad port {bad_p} should fail")
    except ConfigError:
        pass
"""),
        ("validate_end_to_end_v1_with_env", """
from loader import load_and_validate
out = load_and_validate({"version": 1, "host": "${H:-127.0.0.1}", "port": 8088, "debug": False}, {})
assert out["version"] == 3 and out["server"]["host"] == "127.0.0.1" and out["server"]["port"] == 8088
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 13: Real Multi-File C RLE Codec (gcc -Wall -Wextra -Werror + ASan/UBSan)
# =============================================================================
def _setup_13(wd: Path) -> None:
    _write_files(wd, {
        "rle.h": '''#ifndef RLE_H
#define RLE_H
#include <stddef.h>
#include <stdint.h>

/* Encode `in[0..in_len-1]` into `out[0..out_cap-1]`.
 * Format: pairs of (uint8_t count in 1..255, uint8_t value).
 * Returns encoded byte length, or -1 if output buffer is too small (or NULL args with len>0).
 */
int rle_encode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap);

/* Decode `in[0..in_len-1]` into `out[0..out_cap-1]`.
 * Returns decoded byte length, or -1 on malformed input (odd length, count==0) or out_cap too small.
 */
int rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap);

#endif
''',
        "rle.c": '''#include "rle.h"

int rle_encode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    /* BUGGY starter: overflows on runs > 255, ignores out_cap, mishandles empty input */
    size_t i = 0, o = 0;
    while (i < in_len) {
        uint8_t v = in[i];
        int cnt = 1;
        while (i + cnt < in_len && in[i + cnt] == v) cnt++;
        out[o++] = (uint8_t)cnt;
        out[o++] = v;
        i += cnt;
    }
    (void)out_cap;
    return (int)o;
}

int rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    /* BUGGY starter: no bounds checks, no odd/zero check */
    size_t i = 0, o = 0;
    while (i < in_len) {
        uint8_t cnt = in[i++];
        uint8_t v = in[i++];
        for (int k = 0; k < cnt; k++) out[o++] = v;
    }
    (void)out_cap;
    return (int)o;
}
''',
        "Makefile": '''CC=gcc
CFLAGS=-Wall -Wextra -Werror -std=c11 -fsanitize=address,undefined
all: test_rle
test_rle: rle.c rle.h main.c
\t$(CC) $(CFLAGS) rle.c main.c -o test_rle
clean:
\trm -f test_rle
''',
        "main.c": '''#include "rle.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    uint8_t in[] = "AAABBC";
    uint8_t enc[32], dec[32];
    int el = rle_encode(in, 6, enc, sizeof(enc));
    int dl = rle_decode(enc, (size_t)el, dec, sizeof(dec));
    assert(dl == 6 && memcmp(in, dec, 6) == 0);
    printf("smoke ok\\n");
    return 0;
}
''',
    })


def _grade_13(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    harness = r'''
#include "rle.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_case(const char *name) {
    uint8_t enc[4096], dec[4096];
    if (strcmp(name, "empty") == 0) {
        int el = rle_encode(NULL, 0, enc, 0);
        int dl = rle_decode(NULL, 0, dec, 0);
        return (el == 0 && dl == 0) ? 0 : 1;
    } else if (strcmp(name, "single") == 0) {
        uint8_t x[1] = {0xAB};
        int el = rle_encode(x, 1, enc, sizeof(enc));
        int dl = rle_decode(enc, (size_t)el, dec, sizeof(dec));
        return (el == 2 && enc[0] == 1 && enc[1] == 0xAB && dl == 1 && dec[0] == 0xAB) ? 0 : 1;
    } else if (strcmp(name, "run_255_256_600") == 0) {
        uint8_t big[600];
        memset(big, 0x42, sizeof(big));
        int el = rle_encode(big, 600, enc, sizeof(enc));
        int dl = rle_decode(enc, (size_t)el, dec, sizeof(dec));
        if (el != 6 || dl != 600 || memcmp(big, dec, 600) != 0) return 1;
        if (enc[0] != 255 || enc[2] != 255 || enc[4] != 90) return 1;
        return 0;
    } else if (strcmp(name, "no_repeats") == 0) {
        uint8_t nr[256];
        for (int i = 0; i < 256; i++) nr[i] = (uint8_t)i;
        int el = rle_encode(nr, 256, enc, sizeof(enc));
        int dl = rle_decode(enc, (size_t)el, dec, sizeof(dec));
        return (el == 512 && dl == 256 && memcmp(nr, dec, 256) == 0) ? 0 : 1;
    } else if (strcmp(name, "encode_cap_exact_and_short") == 0) {
        uint8_t x[5] = {1,1,1,2,2};
        if (rle_encode(x, 5, enc, 3) != -1) return 1;
        if (rle_encode(x, 5, enc, 4) != 4) return 1;
        return 0;
    } else if (strcmp(name, "decode_cap_exact_and_short") == 0) {
        uint8_t e[4] = {3, 7, 2, 9};
        if (rle_decode(e, 4, dec, 4) != -1) return 1;
        if (rle_decode(e, 4, dec, 5) != 5) return 1;
        return 0;
    } else if (strcmp(name, "decode_odd_length") == 0) {
        uint8_t bad[3] = {1, 2, 3};
        return rle_decode(bad, 3, dec, sizeof(dec)) == -1 ? 0 : 1;
    } else if (strcmp(name, "decode_zero_count") == 0) {
        uint8_t bad[2] = {0, 0xFF};
        return rle_decode(bad, 2, dec, sizeof(dec)) == -1 ? 0 : 1;
    } else if (strcmp(name, "null_ptr_nonzero_len") == 0) {
        if (rle_encode(NULL, 4, enc, 16) != -1) return 1;
        if (rle_encode(enc, 4, NULL, 16) != -1) return 1;
        if (rle_decode(NULL, 4, dec, 16) != -1) return 1;
        if (rle_decode(enc, 4, NULL, 16) != -1) return 1;
        return 0;
    } else if (strcmp(name, "mixed_binary_roundtrip") == 0) {
        uint8_t buf[1000];
        size_t p = 0;
        for (int i = 0; i < 300; i++) buf[p++] = 0x00;
        for (int i = 0; i < 100; i++) buf[p++] = (uint8_t)(i % 7);
        for (int i = 0; i < 255; i++) buf[p++] = 0xFF;
        for (int i = 0; i < 345; i++) buf[p++] = 0x7E;
        int el = rle_encode(buf, p, enc, sizeof(enc));
        int dl = rle_decode(enc, (size_t)el, dec, sizeof(dec));
        return (el > 0 && dl == (int)p && memcmp(buf, dec, p) == 0) ? 0 : 1;
    }
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    return check_case(argv[1]);
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        bin_p = Path(tmp) / "grader"
        hp = Path(tmp) / "grader.c"
        hp.write_text(harness, encoding="utf-8")
        c_res = subprocess.run(
            ["gcc", "-Wall", "-Wextra", "-Werror", "-std=c11", "-fsanitize=address,undefined",
             "-I", str(wd), str(wd / "rle.c"), str(hp), "-o", str(bin_p)],
            capture_output=True, text=True, timeout=15,
        )
        names = [
            "empty", "single", "run_255_256_600", "no_repeats", "encode_cap_exact_and_short",
            "decode_cap_exact_and_short", "decode_odd_length", "decode_zero_count",
            "null_ptr_nonzero_len", "mixed_binary_roundtrip",
        ]
        if c_res.returncode != 0:
            err = (c_res.stderr or c_res.stdout).strip().splitlines()[0][:240]
            return 0, len(names), [{"name": n, "passed": False, "detail": f"compile failed: {err}"} for n in names]
        passed = 0
        details = []
        for n in names:
            rr = subprocess.run([str(bin_p), n], capture_output=True, text=True, timeout=10)
            ok = rr.returncode == 0
            if ok:
                passed += 1
            msg = "ok" if ok else (rr.stderr.strip().splitlines()[:1] or [f"exit {rr.returncode}"])[0][:200]
            details.append({"name": n, "passed": ok, "detail": msg})
        return passed, len(names), details


# =============================================================================
# Task 14: Out-of-Order Time-Series Window Aggregator
# =============================================================================
def _setup_14(wd: Path) -> None:
    _write_files(wd, {
        "window.py": '''from typing import Any

class TimeSeriesAggregator:
    def __init__(self, window_sec: int, allowed_lateness_sec: int = 0, retention_sec: int = 3600) -> None:
        self.window_sec = window_sec
        self.allowed_lateness_sec = allowed_lateness_sec
        self.retention_sec = retention_sec

    def ingest(self, metric: str, ts: float, value: float) -> bool:
        """Ingest event; return False if dropped as too late (ts < watermark - allowed_lateness_sec)."""
        raise NotImplementedError

    def query_tumbling(self, metric: str, window_start: int) -> dict[str, Any] | None:
        """Return {'count','sum','avg','min','max','p50','p95','p99'} for [window_start, window_start+window_sec)."""
        raise NotImplementedError

    def query_sliding(self, metric: str, start_ts: float, end_ts: float) -> dict[str, Any] | None:
        """Return stats for events with start_ts <= ts < end_ts."""
        raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_14(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("tumbling_basic", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 10, 3600)
for ts, v in [(10, 1.0), (20, 2.0), (59.9, 3.0), (60, 100.0)]:
    assert a.ingest("cpu", ts, v) is True
s = a.query_tumbling("cpu", 0)
assert s["count"] == 3 and abs(s["sum"] - 6.0) < 1e-6 and abs(s["avg"] - 2.0) < 1e-6 and s["min"] == 1.0 and s["max"] == 3.0
"""),
        ("percentiles_p50_p95_p99", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(1000, 0, 3600)
for i in range(1, 101):
    a.ingest("lat", float(i), float(i))
s = a.query_tumbling("lat", 0)
assert 49.0 <= s["p50"] <= 51.5
assert 94.0 <= s["p95"] <= 96.5
assert 98.0 <= s["p99"] <= 100.0
"""),
        ("out_of_order_within_lateness_accepted", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 15, 3600)
assert a.ingest("m", 100.0, 5.0) is True
assert a.ingest("m", 86.0, 10.0) is True  # 14s late <= 15s
s = a.query_tumbling("m", 60)
assert s["count"] == 2
"""),
        ("late_beyond_watermark_dropped", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 10, 3600)
assert a.ingest("m", 100.0, 1.0) is True
assert a.ingest("m", 89.0, 999.0) is False  # 11s late > 10s
assert a.query_tumbling("m", 60)["count"] == 1
"""),
        ("watermark_monotonic", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 10, 3600)
a.ingest("m", 200.0, 1.0)
a.ingest("m", 195.0, 2.0)
assert a.ingest("m", 189.0, 3.0) is False  # still compared against wm=200
"""),
        ("retention_eviction", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 100, 120)
a.ingest("m", 10.0, 1.0)
a.ingest("m", 200.0, 2.0)  # 10 < 200 - 120 -> evicted
assert a.query_tumbling("m", 0) is None
assert a.query_tumbling("m", 180)["count"] == 1
"""),
        ("sliding_window", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 100, 3600)
for ts, v in [(10, 10), (20, 20), (30, 30), (40, 40)]:
    a.ingest("m", ts, v)
s = a.query_sliding("m", 15, 35)
assert s["count"] == 2 and s["min"] == 20 and s["max"] == 30
"""),
        ("empty_returns_none", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60)
assert a.query_tumbling("missing", 0) is None
assert a.query_sliding("missing", 0, 60) is None
"""),
        ("per_metric_isolation", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60, 5, 3600)
a.ingest("a", 100.0, 1.0)
a.ingest("b", 10.0, 2.0)  # independent watermark per metric
assert a.query_tumbling("b", 0)["count"] == 1
"""),
        ("single_point_percentiles", """
from window import TimeSeriesAggregator
a = TimeSeriesAggregator(60)
a.ingest("m", 5.0, 42.0)
s = a.query_tumbling("m", 0)
assert s["p50"] == 42.0 and s["p95"] == 42.0 and s["p99"] == 42.0
"""),
    ]
    return _run_checks(wd, checks)


# =============================================================================
# Task 15: Linear-Time Thompson NFA Regex Engine
# =============================================================================
def _setup_15(wd: Path) -> None:
    _write_files(wd, {
        "regex_nfa.py": '''"""Thompson NFA regex engine (NO python `re` delegation!)."""

def fullmatch(pattern: str, text: str) -> bool:
    """Match entire text against pattern supporting . * + ? | () [a-z] [^...] and \\\\ escapes."""
    raise NotImplementedError

def search(pattern: str, text: str) -> bool:
    """Return True if pattern matches any substring of text (supporting ^ start and $ end anchors)."""
    raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_15(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("literals_and_dot", """
from regex_nfa import fullmatch
assert fullmatch("a.c", "abc") and fullmatch("a.c", "axc") and not fullmatch("a.c", "ac") and not fullmatch("a.c", "abcd")
"""),
        ("quantifiers_star_plus_q", """
from regex_nfa import fullmatch
assert fullmatch("ab*c", "ac") and fullmatch("ab*c", "abbbc")
assert not fullmatch("ab+c", "ac") and fullmatch("ab+c", "abc")
assert fullmatch("ab?c", "ac") and fullmatch("ab?c", "abc") and not fullmatch("ab?c", "abbc")
"""),
        ("alternation_and_groups", """
from regex_nfa import fullmatch
assert fullmatch("(cat|dog)+s?", "catdogs") and fullmatch("(cat|dog)+s?", "dog") and not fullmatch("(cat|dog)+s?", "catbird")
"""),
        ("char_classes_and_ranges", """
from regex_nfa import fullmatch
assert fullmatch("[a-z0-9_]+", "foo_42") and not fullmatch("[a-z]+", "Foo")
"""),
        ("negated_char_class", """
from regex_nfa import fullmatch
assert fullmatch("[^0-9]+", "abc!") and not fullmatch("[^0-9]+", "ab3c")
"""),
        ("escapes", """
from regex_nfa import fullmatch
assert fullmatch(r"a\\.b\\+c\\*", "a.b+c*") and not fullmatch(r"a\\.b", "axb")
"""),
        ("search_anchors", """
from regex_nfa import search
assert search("^hello", "hello world") and not search("^hello", "say hello")
assert search("world$", "hello world") and not search("world$", "world!")
assert search("bc", "abcd")
"""),
        ("empty_pattern_and_text", """
from regex_nfa import fullmatch, search
assert fullmatch("", "") and not fullmatch("", "a")
assert fullmatch("a*", "") and search("^$", "") and not search("^$", "a")
"""),
        ("no_catastrophic_backtracking", """
import time
from regex_nfa import fullmatch
t0 = time.perf_counter()
assert not fullmatch("(a+)+b", "a" * 35 + "c")
assert fullmatch("(a+)+b", "a" * 35 + "b")
dt = time.perf_counter() - t0
assert dt < 0.5, f"too slow (backtracking?): {dt:.2f}s"
""",),
        ("no_stdlib_re_import", """
import pathlib
src = pathlib.Path("regex_nfa.py").read_text()
assert "import re" not in src and "from re " not in src, "must implement Thompson NFA without stdlib re"
"""),
    ]
    return _run_checks(wd, checks, timeout=5.0)


# =============================================================================
# Task 16: Versioned Plugin Registry Refactor with Legacy Adapter
# =============================================================================
def _setup_16(wd: Path) -> None:
    _write_files(wd, {
        "legacy.py": '''"""Do NOT break legacy plugin dict format!"""
class LegacyPlugin:
    # Legacy plugins define `name` and optional `setup()`, `run(ctx)`, `cleanup()`.
    name = "legacy"
    def setup(self): pass
    def run(self, ctx): return ctx
    def cleanup(self): pass
''',
        "registry.py": '''from typing import Any, Callable

class CycleError(ValueError):
    pass

class MissingDependencyError(KeyError):
    pass

class PluginRegistry:
    def __init__(self) -> None:
        pass

    def register(
        self,
        name: str,
        *,
        version: str = "1.0.0",
        deps: list[str] | None = None,
        init: Callable | None = None,
        before: Callable | None = None,
        after: Callable | None = None,
        teardown: Callable | None = None,
    ) -> None:
        raise NotImplementedError

    def register_legacy(self, plugin: Any) -> None:
        """Adapt LegacyPlugin-like object: setup->init, run->before, cleanup->teardown."""
        raise NotImplementedError

    def run_lifecycle(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Execute init (topo order), before (topo order), after (reverse topo), teardown (reverse topo, even on error)."""
        raise NotImplementedError
''',
        "test_smoke.py": '''print("starter loaded")''',
    })


def _grade_16(wd: Path) -> tuple[int, int, list[dict[str, Any]]]:
    checks = [
        ("topo_init_and_reverse_teardown", """
from registry import PluginRegistry
log = []
r = PluginRegistry()
r.register("b", deps=["a"], init=lambda c: log.append("ib"), teardown=lambda c: log.append("tb"))
r.register("a", init=lambda c: log.append("ia"), teardown=lambda c: log.append("ta"))
r.run_lifecycle({})
assert log == ["ia", "ib", "tb", "ta"]
"""),
        ("full_hook_order", """
from registry import PluginRegistry
log = []
r = PluginRegistry()
r.register("a", init=lambda c: log.append("ia"), before=lambda c: (log.append("ba"), c)[1], after=lambda c: (log.append("aa"), c)[1], teardown=lambda c: log.append("ta"))
r.register("b", deps=["a"], init=lambda c: log.append("ib"), before=lambda c: (log.append("bb"), c)[1], after=lambda c: (log.append("ab"), c)[1], teardown=lambda c: log.append("tb"))
r.run_lifecycle({})
assert log == ["ia", "ib", "ba", "bb", "ab", "aa", "tb", "ta"]
"""),
        ("ctx_threaded_through_before_after", """
from registry import PluginRegistry
r = PluginRegistry()
r.register("a", before=lambda c: {**c, "v": c["v"] + 1}, after=lambda c: {**c, "v": c["v"] * 10})
out = r.run_lifecycle({"v": 2})
assert out["v"] == 30
"""),
        ("cycle_raises", """
from registry import PluginRegistry, CycleError
r = PluginRegistry()
r.register("a", deps=["b"]); r.register("b", deps=["a"])
try: r.run_lifecycle({}); raise AssertionError("cycle expected")
except CycleError: pass
"""),
        ("missing_dep_raises", """
from registry import PluginRegistry, MissingDependencyError
r = PluginRegistry()
r.register("a", deps=["ghost"])
try: r.run_lifecycle({}); raise AssertionError("missing dep expected")
except MissingDependencyError: pass
"""),
        ("teardown_runs_on_before_error", """
from registry import PluginRegistry
log = []
def boom(c): raise RuntimeError("kaboom")
r = PluginRegistry()
r.register("a", init=lambda c: log.append("ia"), teardown=lambda c: log.append("ta"))
r.register("b", deps=["a"], init=lambda c: log.append("ib"), before=boom, teardown=lambda c: log.append("tb"))
try: r.run_lifecycle({})
except RuntimeError: pass
assert "tb" in log and "ta" in log and log.index("tb") < log.index("ta")
"""),
        ("teardown_only_for_initialized", """
from registry import PluginRegistry
log = []
def fail_init(c): raise RuntimeError("init fail")
r = PluginRegistry()
r.register("a", init=lambda c: log.append("ia"), teardown=lambda c: log.append("ta"))
r.register("b", deps=["a"], init=fail_init, teardown=lambda c: log.append("tb"))
try: r.run_lifecycle({})
except RuntimeError: pass
assert "ta" in log and "tb" not in log
"""),
        ("legacy_adapter_compat", """
from registry import PluginRegistry
log = []
class OldP:
    name = "old"
    def setup(self): log.append("setup")
    def run(self, ctx): log.append("run"); return {**ctx, "old": True}
    def cleanup(self): log.append("cleanup")
r = PluginRegistry()
r.register_legacy(OldP())
out = r.run_lifecycle({})
assert out["old"] is True and log == ["setup", "run", "cleanup"]
"""),
        ("duplicate_name_raises", """
from registry import PluginRegistry
r = PluginRegistry()
r.register("a")
try: r.register("a"); raise AssertionError("duplicate should raise")
except ValueError: pass
"""),
        ("legacy_and_new_mixed", """
from registry import PluginRegistry
log = []
class OldP:
    name = "old"
    def setup(self): log.append("os")
    def run(self, ctx): log.append("or"); return {**ctx, "steps": ctx["steps"] + ["old"]}
    def cleanup(self): log.append("oc")
r = PluginRegistry()
r.register_legacy(OldP())
r.register("new", deps=["old"], before=lambda c: {**c, "steps": c["steps"] + ["new"]}, teardown=lambda c: log.append("nt"))
out = r.run_lifecycle({"steps": []})
assert out["steps"] == ["old", "new"] and log.index("nt") < log.index("oc")
"""),
    ]
    return _run_checks(wd, checks)


TASKS_B: list[dict[str, Any]] = [
    {
        "id": "09_wal_kv",
        "title": "Crash-Safe WAL Key-Value Store (CRC32, Torn Write, Compact, Scan)",
        "prompt": (
            "Implement `wal.py` and `store.py`:\n"
            "1. `wal.py`: binary framing with CRC32 integrity check (`OP_PUT=1`, `OP_DEL=2`). `read_valid_records(path)` reads sequentially and stops cleanly at the first truncated or CRC-corrupted record (supporting empty key/value and UTF-8 bytes).\n"
            "2. `WALStore(path)`: loads valid records on init (and cleanly truncates any corrupt tail before appending new records so future reopens recover!). Implement `put(key, value)`, `get(key) -> str | None`, `delete(key) -> bool` (returns True if key existed, writes tombstone), `scan(start='', end=None)` sorted `[start, end)`, and `compact()` rewriting minimal live records atomically."
        ),
        "setup": _setup_09,
        "grade": _grade_09,
    },
    {
        "id": "10_bytecode_vm",
        "title": "Lexical-Scope AST VM (Closures, Short-Circuit, Recursion Guard)",
        "prompt": (
            "Implement `run_program(stmts)` in `vm.py` supporting the documented AST nodes (`const`, `var`, `let`, `set`, `bin`, `if`, `while`, `fn`, `call`, `return`).\n"
            "Requirements:\n"
            "- Lexical scoping with proper mutable closures (each invocation creates fresh env frame capturing enclosing env).\n"
            "- Short-circuit `and` and `or` (do NOT evaluate right operand when left determines result).\n"
            "- Recursion depth guard (e.g. max 100 calls -> raise `VMRuntimeError`).\n"
            "- Division by zero and undefined variable/assignment raise `VMRuntimeError`."
        ),
        "setup": _setup_10,
        "grade": _grade_10,
    },
    {
        "id": "11_markdown_xss",
        "title": "XSS-Safe Markdown-to-HTML Renderer",
        "prompt": (
            "Implement `render_markdown(md: str) -> str` in `render.py`:\n"
            "- Block elements: `#`..`######` headings, paragraphs (`<p>`), fenced code blocks (```` ```lang ... ``` ```` -> `<pre><code>...</code></pre>`), unordered nested lists (`- ` indented by 2 spaces -> nested `<ul><li>`), ordered lists (`1. ` -> `<ol><li>`).\n"
            "- Inline elements: inline code `` `...` `` (protects inner markdown chars from parsing!), `**bold**`, `*italic*`, `[text](url)`.\n"
            "- Strict XSS safety: HTML-escape ALL text and code (`&`, `<`, `>`, `\"`) and block any URL scheme other than `http://`, `https://`, `mailto:`, or relative paths (block `javascript:`, `data:`, `vbscript:` case-insensitively — render just escaped link text without `<a href=...>`)."
        ),
        "setup": _setup_11,
        "grade": _grade_11,
    },
    {
        "id": "12_config_migrator",
        "title": "Config Schema Validator, Env Interpolation & v1->v2->v3 Migrator",
        "prompt": (
            "Implement `interpolate_env`, `migrate_config`, and `load_and_validate` in `loader.py`:\n"
            "1. `interpolate_env(obj, env=None)`: recursively expand `${VAR}` and `${VAR:-default}` inside strings (dicts/lists/tuples). Missing var without default raises `ConfigError`. Default may be empty string (`${VAR:-}`).\n"
            "2. `migrate_config(cfg)`: non-mutating lossless migration from v1 -> v2 -> v3 per docstring. v3 returned unchanged. Unknown version raises `ConfigError`.\n"
            "3. `load_and_validate(cfg, env=None)`: interpolate env, migrate to v3, validate exact schema (`server.host` non-empty str, `server.port` int (not bool!) in `1..65535`, `server.tls` bool, `logging.level` non-empty str, `logging.format` non-empty str), raising `ConfigError` on invalid input."
        ),
        "setup": _setup_12,
        "grade": _grade_12,
    },
    {
        "id": "13_c_rle_codec",
        "title": "Multi-File C RLE Codec (gcc -Wall -Wextra -Werror + ASan/UBSan)",
        "prompt": (
            "Fix `rle.c` (do not break `rle.h` signatures) so it compiles cleanly under `Makefile` (`gcc -Wall -Wextra -Werror -std=c11 -fsanitize=address,undefined`):\n"
            "- `rle_encode`: handle empty input (`in_len == 0` -> return `0`), NULL pointers with non-zero len (`-1`), runs longer than `255` (split into chunks of at most `255`), and strict `out_cap` bounds checking (return `-1` without overflowing).\n"
            "- `rle_decode`: handle empty input (`0`), NULL pointers with non-zero len (`-1`), odd `in_len` (`-1`), `count == 0` (`-1`), and strict `out_cap` bounds checking (`-1`).\n"
            "Verify by running `make clean && make && ./test_rle` via `run_bash`."
        ),
        "setup": _setup_13,
        "grade": _grade_13,
    },
    {
        "id": "14_timeseries_agg",
        "title": "Out-of-Order Time-Series Window Aggregator",
        "prompt": (
            "Implement `TimeSeriesAggregator` in `window.py`:\n"
            "- Maintain a monotonic per-metric watermark (`max(ts)` seen for that metric).\n"
            "- `ingest(metric, ts, value) -> bool`: drop and return `False` if `ts < watermark - allowed_lateness_sec`; otherwise store and evict events with `ts < watermark - retention_sec`.\n"
            "- `query_tumbling(metric, window_start)` -> stats over `[window_start, window_start + window_sec)` (or `None` if empty).\n"
            "- `query_sliding(metric, start_ts, end_ts)` -> stats over `[start_ts, end_ts)` (or `None` if empty).\n"
            "- Stats dict keys: `count`, `sum`, `avg`, `min`, `max`, `p50`, `p95`, `p99` (linear interpolation or nearest-rank)."
        ),
        "setup": _setup_14,
        "grade": _grade_14,
    },
    {
        "id": "15_linear_regex",
        "title": "Linear-Time Thompson NFA Regex Engine (No stdlib re)",
        "prompt": (
            "Implement a linear-time Thompson NFA regex engine in `regex_nfa.py` (do NOT import `re`!):\n"
            "- `fullmatch(pattern, text) -> bool` and `search(pattern, text) -> bool`.\n"
            "- Support literals, `.`, `*`, `+`, `?`, `|`, `(...)`, `[abc]`, `[a-z0-9]`, `[^...]`, `\\` escapes, and `^`/`$` anchors in `search`.\n"
            "- Must avoid catastrophic backtracking (e.g. `(a+)+b` against `'a'*35 + 'c'` must finish in `< 0.5s` via NFA state-set simulation)."
        ),
        "setup": _setup_15,
        "grade": _grade_15,
    },
    {
        "id": "16_plugin_registry",
        "title": "Versioned Plugin Registry with Legacy Adapter",
        "prompt": (
            "Implement `PluginRegistry` in `registry.py` (do not modify `legacy.py`):\n"
            "- `register(name, *, version='1.0.0', deps=None, init=None, before=None, after=None, teardown=None)`: reject duplicate names with `ValueError`.\n"
            "- `register_legacy(plugin)`: adapt legacy object (`setup()` -> `init(ctx)`, `run(ctx)` -> `before(ctx)`, `cleanup()` -> `teardown(ctx)`).\n"
            "- `run_lifecycle(ctx)`: validate all deps exist (else `MissingDependencyError`), topo-sort (else `CycleError`). "
            "Run `init` in topo order (tracking which plugins succeeded init), then `before` in topo order (passing/updating `ctx` if hook returns non-None), then `after` in reverse topo order. "
            "In `finally`, run `teardown` in reverse topo order strictly for plugins whose `init` succeeded (or had no `init`)."
        ),
        "setup": _setup_16,
        "grade": _grade_16,
    },
]
