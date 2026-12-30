#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant Local Offload MCP Server (Stdio JSON-RPC 2.0)
=========================================================
Zero-dependency, zero-VRAM (<25ms startup) Stdio MCP server exposing Phil's local
`PRIME-Quant Inkling-2-Mini` engine (`96%` HumanEval, `96%` GSM8K, `100K+` VAULT O(1)
context, `90–126 tok/s`) to Google Antigravity to slash cloud token usage by 70–95%.

All GPU inference is routed to the single shared local daemon (`prime_quant_server.py`
on `http://127.0.0.1:8088`), which auto-starts on demand, lazy-loads weights on first
inference, and auto-unloads VRAM back to 0 MB after inactivity or on `local_release_gpu`.
"""

from __future__ import annotations

import ast
import difflib
import fcntl
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_HOST = os.environ.get("PRIME_QUANT_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("PRIME_QUANT_PORT", "8088"))
SERVER_URL = os.environ.get("PRIME_QUANT_SERVER_URL", f"http://{SERVER_HOST}:{SERVER_PORT}")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(SCRIPT_DIR, "prime_quant_server.py")
VENV_PYTHON = os.environ.get(
    "PRIME_QUANT_VENV_PYTHON",
    str(Path.home() / ".gemini/antigravity/scratch/venv/bin/python"),
)
DAEMON_LOG_PATH = os.environ.get("PRIME_QUANT_DAEMON_LOG", "/tmp/prime_quant_daemon.log")
AUTOSTART_LOCK_PATH = "/tmp/prime_quant_server_autostart.lock"

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "venv",
    ".venv",
    "dist",
    "build",
    "target",
    ".next",
    ".cache",
}

TEXT_EXTENSIONS = {
    ".py", ".pyi", ".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".hip",
    ".rs", ".go", ".java", ".kt", ".swift", ".dart", ".rb", ".php",
    ".sh", ".bash", ".zsh", ".fish", ".ps1",
    ".md", ".rst", ".txt", ".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".sql", ".graphql", ".proto", ".xml", ".html", ".css", ".scss",
    ".dockerfile", ".mk", ".cmake", ".log", ".csv", ".tsv",
}


# =============================================================================
# HTTP CLIENT + AUTO-START SHARED DAEMON
# =============================================================================

def _http_json(
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    timeout: float = 180.0,
) -> Tuple[int, Dict[str, Any]]:
    url = SERVER_URL.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except Exception:
            payload = {"detail": raw}
        return err.code, payload


def _daemon_is_up() -> bool:
    try:
        code, _ = _http_json("GET", "/health", timeout=3.0)
        return code == 200
    except Exception:
        return False


def ensure_daemon_running(wait_sec: float = 12.0) -> None:
    if _daemon_is_up():
        return
    py_exe = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
    with open(AUTOSTART_LOCK_PATH, "w", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        if _daemon_is_up():
            return
        # Prefer the supervised systemd --user unit so production flags
        # (--vault-budget 12288, --idle-unload-sec 1200, --external-vram-guard-mb 5000, KAN bridge) stay intact.
        started_via_systemd = False
        try:
            chk = subprocess.run(
                ["systemctl", "--user", "cat", "prime-quant-server.service"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            if chk.returncode == 0:
                res = subprocess.run(
                    ["systemctl", "--user", "start", "prime-quant-server.service"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8.0,
                )
                started_via_systemd = res.returncode == 0
        except Exception:
            started_via_systemd = False

        if not started_via_systemd:
            env = os.environ.copy()
            env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("CONV_RAG_REPO", str(Path.home() / ".gemini/antigravity/scratch/conversation-rag"))
            env.setdefault("CONV_RAG_DATA_DIR", str(Path.home() / ".gemini/antigravity/plugin_data/conversation-rag"))
            log_fp = open(DAEMON_LOG_PATH, "a", encoding="utf-8")
            try:
                subprocess.Popen(
                    [
                        py_exe,
                        SERVER_SCRIPT,
                        "--host",
                        SERVER_HOST,
                        "--port",
                        str(SERVER_PORT),
                        "--idle-unload-sec",
                        os.environ.get("PRIME_QUANT_IDLE_UNLOAD_SEC", "1200"),
                        "--external-vram-guard-mb",
                        os.environ.get("PRIME_QUANT_EXTERNAL_VRAM_GUARD_MB", "5000"),
                        "--vault-budget",
                        os.environ.get("PRIME_QUANT_VAULT_BUDGET", "12288"),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log_fp,
                    stderr=log_fp,
                    start_new_session=True,
                    env=env,
                )
            finally:
                log_fp.close()

        deadline = time.time() + wait_sec
        while time.time() < deadline:
            if _daemon_is_up():
                return
            time.sleep(0.15)
    raise RuntimeError(
        f"PRIME-Quant local daemon failed to start at {SERVER_URL}. Check {DAEMON_LOG_PATH}."
    )


def call_distill(
    system: str,
    prompt: str,
    *,
    max_output_tokens: int = 768,
    reasoning_effort: str = "minimal",
    temperature: float = 0.0,
    repeat_penalty: float = 1.05,
    max_thinking_tokens: int = 512,
    min_answer_tokens: int = 256,
    model: Optional[str] = None,
    use_rag: Any = False,
    rag_top_k: int = 6,
    rag_query: Optional[str] = None,
    allow_fast_fallback: Optional[bool] = None,
    savings_mode: str = "compress",
    smart_mode: Optional[str] = None,
    swarm_agents: Optional[int] = None,
    swarm_max_rounds: Optional[int] = None,
    swarm_timeout: Optional[float] = None,
    swarm_workspace: Optional[str] = None,
) -> Dict[str, Any]:
    ensure_daemon_running()
    payload: Dict[str, Any] = {
        "system": system,
        "prompt": prompt,
        "model": model,
        "max_output_tokens": max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "repeat_penalty": float(repeat_penalty),
        "max_thinking_tokens": max_thinking_tokens,
        "min_answer_tokens": min_answer_tokens,
        "savings_mode": savings_mode,
    }
    if smart_mode is not None:
        payload["smart_mode"] = smart_mode
    if swarm_agents is not None:
        payload["swarm_agents"] = int(swarm_agents)
    if swarm_max_rounds is not None:
        payload["swarm_max_rounds"] = int(swarm_max_rounds)
    if swarm_timeout is not None:
        payload["swarm_timeout"] = float(swarm_timeout)
    if swarm_workspace:
        payload["swarm_workspace"] = str(swarm_workspace)
    if allow_fast_fallback is not None:
        payload["allow_fast_fallback"] = bool(allow_fast_fallback)
    if use_rag not in (False, None, ""):
        payload["use_rag"] = use_rag
        payload["rag_top_k"] = int(rag_top_k)
        if rag_query:
            payload["rag_query"] = rag_query
    is_swarm_call = (
        str(smart_mode or "").strip().lower() == "swarm"
        or "swarm" in str(model or "").lower()
    )
    req_timeout = 600.0 if is_swarm_call else 300.0
    code, res = _http_json(
        "POST",
        "/distill",
        payload,
        timeout=req_timeout,
    )
    if code != 200:
        detail = res.get("detail") or res.get("error") or f"HTTP {code}"
        raise RuntimeError(f"PRIME-Quant local server error ({code}): {detail}")
    return res


# =============================================================================
# FILE READING, AST OUTLINE & SMART-WINDOW SLICER (0 MB VRAM, <5ms CPU)
# =============================================================================

_STOP_WORDS = frozenset(
    {
        "what", "where", "when", "which", "does", "this", "that", "with", "from",
        "into", "about", "have", "show", "find", "explain", "codebase", "files", "file",
        "exact", "line", "lines", "range", "ranges", "number", "numbers", "list", "map",
        "summarize", "summary", "complete", "section", "sections", "provide", "return",
        "citing", "cite", "all", "the", "and", "for", "are", "how", "any", "each",
        "key", "logic", "code", "function", "functions", "class", "classes", "method",
        "methods", "parameters", "params", "called", "defined", "used", "using",
        "handling", "handler", "handlers", "check", "checks", "only", "also", "then",
    }
)


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _extract_question_terms(question: str) -> List[str]:
    """Extract high-signal identifiers, routes (/api/...), and case-insensitive keywords from a question."""
    raw_terms: List[str] = []
    # 1. Exact API routes / slash commands like /api/gpu/status or /v1/chat/completions
    for m in re.findall(r"(?:/[A-Za-z0-9_.-]+){1,5}", question):
        if len(m) >= 3:
            raw_terms.append(m)
    # 2. Exact identifiers (snake_case, camelCase, hyphen-names, #ids)
    for m in re.findall(r"[A-Za-z_][A-Za-z0-9_-]{2,}", question):
        low = m.lower()
        if low in _STOP_WORDS:
            continue
        raw_terms.append(m)
        # Also split camelCase / snake_case into meaningful sub-parts (e.g. refreshGpu -> refresh, gpu)
        parts = re.split(r"[_-]+|(?<=[a-z])(?=[A-Z])", m)
        if len(parts) > 1:
            for p in parts:
                if len(p) >= 3 and p.lower() not in _STOP_WORDS:
                    raw_terms.append(p)
    # Deduplicate preserving order (case-insensitive)
    seen: set[str] = set()
    out: List[str] = []
    for t in raw_terms:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out[:24]


def _extract_rich_outline(path: Path, lines: List[str]) -> List[Dict[str, Any]]:
    """
    Fast (<3ms CPU) structural symbol & landmark extractor with 100% exact 1-indexed Lstart-Lend.
    Supports Python (real AST), HTML/JS/TS, C/C++/HIP/Rust/Go, Shell, and Markdown.
    """
    ext = path.suffix.lower()
    entries: List[Dict[str, Any]] = []

    if ext in (".py", ".pyi"):
        src = "\n".join(lines)
        try:
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = min([node.lineno] + [getattr(d, "lineno", node.lineno) for d in node.decorator_list])
                    end = getattr(node, "end_lineno", node.lineno)
                    decs = []
                    for d in node.decorator_list:
                        d_line = lines[d.lineno - 1].strip() if 1 <= d.lineno <= len(lines) else ""
                        if d_line:
                            decs.append(d_line[:70])
                    dec_prefix = f" [{' '.join(decs)}]" if decs else ""
                    args_s = ", ".join(a.arg for a in node.args.args[:6])
                    entries.append(
                        {
                            "start": start,
                            "end": end,
                            "kind": "def",
                            "name": node.name,
                            "sig": f"def {node.name}({args_s}){dec_prefix}",
                        }
                    )
                elif isinstance(node, ast.ClassDef):
                    start = min([node.lineno] + [getattr(d, "lineno", node.lineno) for d in node.decorator_list])
                    end = getattr(node, "end_lineno", node.lineno)
                    entries.append(
                        {
                            "start": start,
                            "end": end,
                            "kind": "class",
                            "name": node.name,
                            "sig": f"class {node.name}",
                        }
                    )
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            s0 = min([sub.lineno] + [getattr(d, "lineno", sub.lineno) for d in sub.decorator_list])
                            s1 = getattr(sub, "end_lineno", sub.lineno)
                            entries.append(
                                {
                                    "start": s0,
                                    "end": s1,
                                    "kind": "method",
                                    "name": f"{node.name}.{sub.name}",
                                    "sig": f"  .{sub.name}()",
                                }
                            )
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name) and (tgt.id.isupper() or (getattr(node, "end_lineno", node.lineno) - node.lineno >= 4)):
                            entries.append(
                                {
                                    "start": node.lineno,
                                    "end": getattr(node, "end_lineno", node.lineno),
                                    "kind": "const",
                                    "name": tgt.id,
                                    "sig": f"{tgt.id} = ...",
                                }
                            )
            return entries
        except SyntaxError:
            pass  # Fall through to regex extractor

    if ext in (".html", ".htm", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
        js_fn_re = re.compile(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(|"
            r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>|"
            r"class\s+([A-Za-z_$][A-Za-z0-9_$]*))"
        )
        html_lm_re = re.compile(
            r"<(header|nav|main|section|select|script|style)\b([^>]{0,90})>",
            re.IGNORECASE,
        )
        event_re = re.compile(r"(?:addEventListener\(\s*['\"]([^'\"]+)['\"]|setInterval\(\s*([A-Za-z0-9_$.]+)|data-slash=['\"]([^'\"]+)['\"])")
        for idx, ln in enumerate(lines, start=1):
            m = js_fn_re.match(ln)
            if m:
                nm = m.group(1) or m.group(2) or m.group(3)
                entries.append({"start": idx, "end": min(len(lines), idx + 25), "kind": "fn", "name": nm, "sig": ln.strip()[:90]})
                continue
            hm = html_lm_re.search(ln)
            if hm:
                tag = hm.group(1).lower()
                attrs = hm.group(2).strip()
                if tag in ("script", "header", "nav", "main", "section", "select") or "id=" in attrs:
                    entries.append({"start": idx, "end": min(len(lines), idx + 15), "kind": "html", "name": f"<{tag}> {attrs[:40]}", "sig": f"<{tag} {attrs[:65]}>"})
                    continue
            em = event_re.search(ln)
            if em:
                lbl = em.group(1) or em.group(2) or em.group(3)
                entries.append({"start": idx, "end": min(len(lines), idx + 12), "kind": "event", "name": lbl, "sig": ln.strip()[:90]})
        return entries

    if ext in (".md", ".rst", ".txt"):
        for idx, ln in enumerate(lines, start=1):
            if re.match(r"^#{1,4}\s+\S", ln):
                entries.append({"start": idx, "end": min(len(lines), idx + 25), "kind": "heading", "name": ln.strip("# ").strip(), "sig": ln.strip()[:90]})
        return entries

    # Generic code regex (C/C++/HIP/CUDA/Rust/Go/Shell/etc.)
    gen_re = re.compile(
        r"^\s*(?:(?:static|inline|extern|pub|async|__global__|__device__|__host__)\s+)*"
        r"(?:def|class|struct|enum|fn|func|interface|type|void|int|float|double|bool|auto|template)\s+([A-Za-z_][A-Za-z0-9_:]*)"
    )
    for idx, ln in enumerate(lines, start=1):
        m = gen_re.match(ln)
        if m:
            entries.append({"start": idx, "end": min(len(lines), idx + 30), "kind": "sym", "name": m.group(1), "sig": ln.strip()[:90]})
    return entries


def _read_numbered_file(
    path_str: str,
    *,
    max_chars: int = 80000,
    start_line: int = 1,
    end_line: Optional[int] = None,
) -> Tuple[str, int, int, bool]:
    p = Path(path_str).expanduser()
    if not p.exists():
        return f"[FILE NOT FOUND: {path_str}]", 0, 0, False
    if p.is_dir():
        return f"[PATH IS A DIRECTORY: {path_str}]", 0, 0, False
    if _is_binary_file(p):
        return f"[BINARY FILE SKIPPED: {path_str}]", 0, 0, False

    raw_text = p.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_lines = len(lines)
    s_idx = max(1, int(start_line))
    e_idx = total_lines if end_line is None else min(total_lines, int(end_line))

    numbered: List[str] = []
    used_chars = 0
    truncated = False
    for ln in range(s_idx, e_idx + 1):
        entry = f"{ln}|{lines[ln - 1]}"
        if used_chars + len(entry) + 1 > max_chars:
            truncated = True
            break
        numbered.append(entry)
        used_chars += len(entry) + 1

    shown_end = s_idx + max(0, len(numbered) - 1)
    header = f"=== FILE: {p} (lines {s_idx}-{shown_end} of {total_lines}) ==="
    if truncated:
        numbered.append(f"... [TRUNCATED at {max_chars} chars; {total_lines} total lines]")
    footer = f"=== END FILE: {p.name} ({total_lines} lines) ==="
    return header + "\n" + "\n".join(numbered) + "\n" + footer, len(raw_text), total_lines, truncated


def _build_smart_file_context(
    path_str: str,
    question: str,
    *,
    char_budget: int = 26000,
    start_line: int = 1,
    end_line: Optional[int] = None,
    force_full: bool = False,
) -> Tuple[str, int, int, str]:
    """
    Build a high-precision, exact-line-numbered context block for a file that ALWAYS fits
    cleanly within Inkling's exact_full VAULT window (zero middle eviction, 5-10x faster prefill!).

    - Small/medium files (or force_full=True): sends 100% of requested lines + compact AST outline.
    - Large files: sends COMPLETE structural outline (exact Lstart-Lend for every symbol) +
      merged, diversity-guaranteed code windows around every question-relevant symbol/route/hit.
    """
    p = Path(path_str).expanduser()
    if not p.exists():
        return f"[FILE NOT FOUND: {path_str}]", 0, 0, "missing"
    if p.is_dir():
        return f"[PATH IS A DIRECTORY: {path_str}]", 0, 0, "dir"
    if _is_binary_file(p):
        return f"[BINARY FILE SKIPPED: {path_str}]", 0, 0, "binary"

    raw_text = p.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_lines = len(lines)
    s_idx = max(1, int(start_line))
    e_idx = total_lines if end_line is None else min(total_lines, int(end_line))

    outline = _extract_rich_outline(p, lines)

    def _fmt_range(a: int, b: int) -> str:
        a = max(1, a)
        b = min(total_lines, b)
        return "\n".join(f"{ln}|{lines[ln - 1]}" for ln in range(a, b + 1))

    # Build exact outline string
    outline_lines: List[str] = []
    for e in outline:
        if e["end"] > e["start"] and e["kind"] in ("def", "class", "method", "const"):
            loc = f"L{e['start']}-L{e['end']}"
        else:
            loc = f"L{e['start']}"
        outline_lines.append(f"  {loc}: {e['sig']}")

    # Fast path: entire requested slice fits inside char_budget (zero windowing needed!)
    slice_est_chars = sum(len(lines[ln - 1]) + 6 for ln in range(s_idx, e_idx + 1))
    if force_full or slice_est_chars <= char_budget:
        body = _fmt_range(s_idx, e_idx)
        if len(body) > char_budget and not force_full:
            pass  # Fall through to smart_window
        else:
            out_parts = [f"=== FILE: {p} (FULL lines {s_idx}-{e_idx} of {total_lines}) ==="]
            if outline_lines and total_lines > 120:
                out_parts.append("EXACT SYMBOL OUTLINE:\n" + "\n".join(outline_lines[:90]))
            out_parts.append(body)
            out_parts.append(f"=== END FILE: {p.name} ({total_lines} lines) ===")
            return "\n".join(out_parts), len(raw_text), total_lines, "full"

    # Smart-window path: keep 100% exact outline + targeted merged windows fitting strictly in char_budget
    outline_cap = max(2600, int(char_budget * 0.35))
    outline_block = ""
    if outline_lines:
        kept_ol: List[str] = []
        used_ol = 0
        for ol in outline_lines:
            if used_ol + len(ol) + 1 > outline_cap:
                kept_ol.append(f"  ... ({len(outline_lines) - len(kept_ol)} more symbols omitted)")
                break
            kept_ol.append(ol)
            used_ol += len(ol) + 1
        outline_block = f"EXACT SYMBOL OUTLINE ({p.name}, {total_lines} lines):\n" + "\n".join(kept_ol)

    terms = _extract_question_terms(question)
    terms_low = [t.lower() for t in terms]

    # Candidate windows: (score, matched_term_keys, start_line, end_line)
    candidates: List[Tuple[float, set[str], int, int]] = []

    # 1. Score outline entries against query terms (exact symbol & route matches get top priority!)
    for e in outline:
        hay = (e["name"] + " " + e["sig"]).lower()
        matched = {t for t in terms_low if t in hay}
        if matched:
            sc = 30.0 * len(matched) + (15.0 if any(t == e["name"].lower() for t in matched) else 0.0)
            s0 = max(s_idx, e["start"])
            e0 = min(e_idx, e["end"])
            if e0 - s0 > 105:
                # Include head (70 lines) + tail (25 lines) of huge functions so both setup and return/errors are seen
                candidates.append((sc, matched, s0, min(e_idx, s0 + 70)))
                candidates.append((sc * 0.85, matched, max(s0 + 71, e0 - 25), e0))
            else:
                candidates.append((sc, matched, s0, min(e_idx, max(s0 + 18, e0))))

    # 2. Scan raw lines case-insensitively for direct keyword / route / identifier hits
    if terms_low:
        term_hit_counts: Dict[str, int] = {}
        for ln in range(s_idx, e_idx + 1):
            ln_low = lines[ln - 1].lower()
            matched = {t for t in terms_low if t in ln_low}
            if not matched:
                continue
            # Cap per-term raw line hits so very common terms don't flood candidates
            kept_m = set()
            for t in matched:
                cnt = term_hit_counts.get(t, 0)
                if cnt < 10:
                    term_hit_counts[t] = cnt + 1
                    kept_m.add(t)
            if kept_m:
                sc = 12.0 * len(kept_m) + (8.0 if any("/" in t or "_" in t for t in kept_m) else 0.0)
                candidates.append((sc, kept_m, max(s_idx, ln - 8), min(e_idx, ln + 20)))

    # 3. Always add file header (imports/constants) as baseline context
    candidates.append((6.0, {"__head__"}, s_idx, min(e_idx, s_idx + 38)))

    # 4. If few/no matches (broad summary request), sample evenly across top-level outline or file thirds
    if len(candidates) <= 2:
        step = max(1, (e_idx - s_idx) // 5)
        for anchor in range(s_idx, e_idx + 1, step):
            candidates.append((5.0, {f"__slice_{anchor}"}, anchor, min(e_idx, anchor + 45)))

    # Select windows with PER-TERM DIVERSITY FIRST so bottom-of-file matches are never starved!
    code_budget = max(3500, char_budget - len(outline_block) - 500)
    selected: List[Tuple[int, int]] = []
    used_chars = 0

    def _try_add(a: int, b: int) -> bool:
        nonlocal used_chars
        a = max(s_idx, a)
        b = min(e_idx, b)
        if a > b:
            return False
        # Compute only newly added lines not already covered by selected windows
        new_lines = 0
        new_chars = 48
        for ln in range(a, b + 1):
            if not any(sa <= ln <= sb for sa, sb in selected):
                new_lines += 1
                new_chars += len(lines[ln - 1]) + 7
        if new_lines == 0:
            return True
        if used_chars + new_chars > code_budget:
            # Trim window end if partial fit still gives >= 12 lines
            trimmed_b = a - 1
            acc = 48
            for ln in range(a, b + 1):
                if any(sa <= ln <= sb for sa, sb in selected):
                    trimmed_b = ln
                    continue
                c = len(lines[ln - 1]) + 7
                if used_chars + acc + c > code_budget:
                    break
                acc += c
                trimmed_b = ln
            if trimmed_b - a >= 10:
                selected.append((a, trimmed_b))
                used_chars += acc
                return True
            return False
        selected.append((a, b))
        used_chars += new_chars
        return True

    # Round-robin best candidate per matched query term first
    by_term: Dict[str, List[Tuple[float, int, int]]] = {}
    for sc, mset, a, b in candidates:
        for t in mset:
            if not t.startswith("__"):
                by_term.setdefault(t, []).append((sc, a, b))
    for t_list in by_term.values():
        t_list.sort(key=lambda x: -x[0])

    # Sort terms by rarity (fewer hits = more specific identifier like refreshGpu or visibilitychange!)
    ordered_terms = sorted(by_term.keys(), key=lambda t: (len(by_term[t]), -len(t)))
    for t in ordered_terms:
        sc, a, b = by_term[t][0]
        _try_add(a, b)

    # Fill remaining budget by descending relevance score
    candidates.sort(key=lambda x: (-x[0], x[2]))
    for sc, _mset, a, b in candidates:
        if used_chars >= code_budget - 200:
            break
        _try_add(a, b)

    # Merge overlapping or adjacent windows (gap <= 5 lines) and sort ascending
    selected.sort()
    merged: List[Tuple[int, int]] = []
    for a, b in selected:
        if merged and a <= merged[-1][1] + 5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    covered = sum(b - a + 1 for a, b in merged)
    out_parts = [
        f"=== FILE: {p} (SMART-WINDOWED: {len(merged)} exact excerpts covering {covered}/{total_lines} lines + complete symbol outline) ==="
    ]
    if outline_block:
        out_parts.append(outline_block)
    for a, b in merged:
        out_parts.append(f"--- EXCERPT {p.name}:L{a}-L{b} ---")
        out_parts.append(_fmt_range(a, b))
    out_parts.append(f"=== END FILE: {p.name} ({total_lines} lines) ===")
    return "\n".join(out_parts), len(raw_text), total_lines, "smart_window"


def _discover_files(
    directory: str,
    *,
    file_glob: str = "*",
    max_files: int = 20,
    query_terms: Optional[List[str]] = None,
) -> List[Path]:
    root = Path(directory).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    terms = [t.lower() for t in (query_terms or []) if t and len(t.strip()) >= 2]
    candidates: List[Tuple[int, int, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in filenames:
            if fname.startswith(".") and fname not in (".env.example", ".gitignore"):
                continue
            fpath = Path(dirpath) / fname
            rel = str(fpath.relative_to(root))
            if file_glob and file_glob != "*":
                if not (fnmatch.fnmatch(fname, file_glob) or fnmatch.fnmatch(rel, file_glob)):
                    continue
            else:
                ext = fpath.suffix.lower()
                if ext and ext not in TEXT_EXTENSIONS:
                    continue
            try:
                sz = fpath.stat().st_size
            except OSError:
                continue
            if sz == 0 or sz > 2_000_000:
                continue
            if _is_binary_file(fpath):
                continue

            score = 0
            if terms:
                rel_low = rel.lower()
                for t in terms:
                    if t in rel_low:
                        score += 10
                try:
                    content_low = fpath.read_text(encoding="utf-8", errors="ignore").lower()
                    for t in terms:
                        c = content_low.count(t)
                        if c > 0:
                            score += min(c, 15)
                except OSError:
                    pass
            candidates.append((score, -sz, fpath))

    if terms:
        candidates.sort(key=lambda x: (-x[0], x[1], str(x[2])))
    else:
        candidates.sort(key=lambda x: (str(x[2]),))
    return [c[2] for c in candidates[: max(1, int(max_files))]]


def _footer(res: Dict[str, Any], raw_chars: int, mode: str = "compress", slice_mode: str = "") -> str:
    p_toks = res.get("prompt_tokens", 0)
    ans = res.get("answer", "")
    ans_toks = max(1, len(ans) // 4)
    raw_toks_est = max(p_toks, raw_chars // 4)
    in_saved = max(0, raw_toks_est - ans_toks)
    out_saved = int(res.get("cloud_output_tokens_saved_est", ans_toks if mode == "draft" else 0))
    saved = in_saved + out_saved
    tok_s = res.get("tok_s", 0.0)
    prefill_ms = res.get("prefill_ms")
    pre_s = f" | prefill {prefill_ms/1000.0:.1f}s" if isinstance(prefill_ms, (int, float)) and prefill_ms > 0 else ""
    spec = res.get("spec_avg_tokens_per_verify", 0.0)
    spec_s = f" | spec {spec:.2f}t/v" if spec and spec > 0 else ""
    mode_s = f" [{slice_mode}]" if slice_mode else ""
    rag = res.get("rag") or {}
    rag_s = ""
    if rag.get("used"):
        gb_n = int(rag.get("gbrain_facts_count", 0))
        rh_n = int(rag.get("hits_count", 0))
        gb_tag = f"gbrain +{gb_n}f " if gb_n else ""
        rag_s = f" | {gb_tag}RAG +{rh_n}h ({rag.get('retrieval_ms', 0.0):.0f}ms)"
    smart = res.get("smart") or {}
    smart_s = ""
    if smart.get("route"):
        tc_raw = smart.get("tool_calls")
        tc = len(tc_raw) if isinstance(tc_raw, list) else int(tc_raw or 0)
        smart_s = f" | smart={smart['route']}" + (f"+tir({tc})" if tc > 0 else "")
    save_detail = (
        f"est. ~{saved:,} cloud toks saved ({in_saved:,} in + {out_saved:,} out)"
        if out_saved > 0
        else f"est. ~{saved:,} cloud toks saved"
    )
    return (
        f"\n\n---\n"
        f"[PRIME-Quant local ({res.get('checkpoint', 'inkling-2-mini')}){mode_s} | "
        f"read {raw_chars:,} chars ({p_toks:,} local toks) -> returned ~{ans_toks:,} toks | "
        f"{save_detail} | {tok_s:.1f} tok/s{pre_s}{spec_s}{smart_s}{rag_s}]"
    )


# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

def _extract_symbol_index(path_str: str, question: str) -> str:
    """Backwards-compatible outline helper backed by AST/structural _extract_rich_outline."""
    p = Path(path_str).expanduser()
    if not p.exists() or p.is_dir() or _is_binary_file(p):
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    entries = _extract_rich_outline(p, lines)
    if not entries:
        return ""
    out = [
        f"{p.name}:L{e['start']}" + (f"-L{e['end']}" if e["end"] > e["start"] and e["kind"] in ("def", "class", "method") else "") + f": {e['sig']}"
        for e in entries[:80]
    ]
    return f"SYMBOL OUTLINE ({p} — {len(lines)} lines):\n" + "\n".join(out)


def tool_local_distill_files(args: Dict[str, Any]) -> str:
    paths = args.get("paths") or []
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        raise ValueError("paths must contain at least one file path")
    question = str(args.get("question") or "Summarize the architecture, key symbols, and logic with exact line numbers.")
    full_file = bool(args.get("full_file", False))
    start_line = int(args.get("start_line", 1) or 1)
    end_line = int(args["end_line"]) if args.get("end_line") is not None else None
    max_output_tokens = int(args.get("max_output_tokens", 896))
    reasoning_effort = str(args.get("reasoning_effort", "minimal"))

    # Keep smart-sliced prompts around ~5.5K-6.5K local toks (exact_full attention, ~10-12s prefill, 0 eviction!)
    default_total = 220000 if full_file else 16500
    max_total_chars = int(args.get("max_total_chars", default_total))
    per_file_default = int(args.get("max_chars_per_file", 160000 if full_file else max(5000, max_total_chars // max(1, len(paths)))))

    blocks: List[str] = []
    toc_lines: List[str] = []
    modes_seen: List[str] = []
    total_raw_chars = 0
    budget_left = max_total_chars
    n_files = len(paths)
    for idx, p in enumerate(paths):
        if budget_left <= 800:
            blocks.append(f"[SKIPPED DUE TO TOTAL CHAR CAP: {p}]")
            continue
        rem_files = max(1, n_files - idx)
        per_cap = min(per_file_default, max(3500, budget_left // rem_files) if not full_file else budget_left)
        txt, raw_len, n_lines, smode = _build_smart_file_context(
            str(p),
            question,
            char_budget=per_cap,
            start_line=start_line if n_files == 1 else 1,
            end_line=end_line if n_files == 1 else None,
            force_full=full_file,
        )
        blocks.append(txt)
        toc_lines.append(f"- {p} ({n_lines} lines, {smode})")
        modes_seen.append(smode)
        total_raw_chars += raw_len
        budget_left -= len(txt)

    system = (
        "You are a precision local code & document distiller assisting a senior coding agent. "
        "Every line is prefixed `N|code` using exact 1-indexed line numbers from the source file, and the "
        "`EXACT SYMBOL OUTLINE` lists real AST/structural `Lstart-Lend` ranges. "
        "Cite exact `filename:Lstart-Lend` ranges and exact symbol names directly from the provided outline and excerpts. "
        "Never invent unseen lines; be crisp, complete, and structured."
    )
    toc_block = ("\n\n=== FILES SCANNED ===\n" + "\n".join(toc_lines)) if toc_lines else ""
    prompt = (
        "\n\n".join(blocks) + toc_block + "\n\n"
        f"QUESTION / FOCUS (cite exact `filename:Lstart-Lend` line numbers concisely):\n{question}"
    )
    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        max_thinking_tokens=192 if reasoning_effort == "minimal" else (384 if reasoning_effort != "none" else 1),
        savings_mode="compress",
    )
    smode_tag = "smart_window" if "smart_window" in modes_seen else (modes_seen[0] if modes_seen else "full")
    return res["answer"] + _footer(res, total_raw_chars, mode="compress", slice_mode=smode_tag)


def tool_local_triage_log(args: Dict[str, Any]) -> str:
    log_path = args.get("log_path")
    log_text = args.get("log_text")
    focus = str(args.get("focus") or "Identify root causes, failing tests/commands, exact file:line tracebacks, and minimal fix hints.")
    max_output_tokens = int(args.get("max_output_tokens", 640))
    reasoning_effort = str(args.get("reasoning_effort", "minimal"))
    model = args.get("model")
    allow_fast_fallback = bool(args.get("allow_fast_fallback", True))

    raw = ""
    source_label = "inline log"
    if log_path:
        p = Path(str(log_path)).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Log file not found: {log_path}")
        raw = p.read_text(encoding="utf-8", errors="replace")
        source_label = str(p)
    elif log_text:
        raw = str(log_text)
    else:
        raise ValueError("Provide either log_path or log_text")

    raw_chars = len(raw)
    # Keep log triage cleanly under ~6.5K tokens when huge by keeping head + matched error lines + tail
    if len(raw) > 20000:
        lines = raw.splitlines()
        err_re = re.compile(r"(error|exception|traceback|failed|failure|fatal|assert|panic|segfault|oom|killed|warning:)", re.IGNORECASE)
        err_hits = [f"L{i}: {ln}" for i, ln in enumerate(lines, start=1) if err_re.search(ln)][:70]
        head = "\n".join(lines[:35])
        tail = "\n".join(lines[-110:])
        err_blk = ("\n\n=== MATCHED ERROR/WARNING LINES ===\n" + "\n".join(err_hits)) if err_hits else ""
        trimmed = f"=== LOG HEAD (L1-L35) ===\n{head}{err_blk}\n\n=== LOG TAIL (last 110 lines of {len(lines)}) ===\n{tail}"
        if len(trimmed) > 20000:
            trimmed = trimmed[:6000] + "\n...[trimmed]...\n" + trimmed[-13500:]
    else:
        trimmed = raw

    system = (
        "You are a precision build/test log triage specialist. Compress verbose logs into:\n"
        "1. Overall status (PASS/FAIL + counts if present)\n"
        "2. Root cause(s) with exact error types/messages\n"
        "3. Exact file:line locations from tracebacks/diagnostics\n"
        "4. Minimal actionable next step\n"
        "Omit passing noise and repetitive progress bars."
    )
    prompt = f"SOURCE: {source_label}\n\nLOG CONTENT:\n{trimmed}\n\nFOCUS:\n{focus}"
    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        max_thinking_tokens=160 if reasoning_effort == "minimal" else (320 if reasoning_effort != "none" else 1),
        model=model,
        allow_fast_fallback=allow_fast_fallback,
    )
    return res["answer"] + _footer(res, raw_chars, slice_mode="log_triage")


def tool_local_codebase_qa(args: Dict[str, Any]) -> str:
    directory = str(args.get("directory") or ".")
    question = str(args.get("question") or "Map the key modules, entrypoints, and data flow.")
    file_glob = str(args.get("glob") or "*")
    max_files = int(args.get("max_files", 16))
    query_terms = args.get("query_terms") or []
    max_output_tokens = int(args.get("max_output_tokens", 1024))
    model = args.get("model")
    allow_fast_fallback = bool(args.get("allow_fast_fallback", True))
    reasoning_effort = str(args.get("reasoning_effort", "low"))

    if not query_terms:
        query_terms = _extract_question_terms(question)[:10]

    files = _discover_files(directory, file_glob=file_glob, max_files=max_files, query_terms=query_terms)
    if not files:
        return f"No matching text files found under {directory} (glob={file_glob!r})."

    # Keep total multi-file payload around ~18,000 chars (~6K local tokens -> exact_full, 0 eviction, ~12-18s!)
    total_budget = 18000
    blocks: List[str] = []
    total_raw_chars = 0
    budget_left = total_budget
    n_files = len(files)
    for idx, fp in enumerate(files):
        if budget_left < 1500:
            break
        rem = max(1, n_files - idx)
        # Give top-ranked files slightly larger slices
        share = int(budget_left / rem * (1.35 if idx < 3 and rem > 2 else 1.0))
        per_cap = max(2200, min(14000, share, budget_left))
        txt, raw_len, _n_lines, _smode = _build_smart_file_context(
            str(fp),
            question,
            char_budget=per_cap,
        )
        blocks.append(txt)
        total_raw_chars += raw_len
        budget_left -= len(txt)

    system = (
        "You are a precision local codebase analyst. Every line uses exact `N|code` 1-indexed line numbers "
        "and each file includes its `EXACT SYMBOL OUTLINE` (`Lstart-Lend`). Answer the question accurately, "
        "giving exact `path:Lstart-Lend` citations and exact symbol names so the calling agent can jump straight "
        "to the lines it needs to edit."
    )
    file_list_str = "\n".join(f"- {f}" for f in files)
    prompt = (
        f"DIRECTORY: {directory}\nSCANNED FILES ({len(files)}):\n{file_list_str}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQUESTION (cite exact `path:Lstart-Lend`):\n{question}"
    )
    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        max_thinking_tokens=384,
        model=model,
        allow_fast_fallback=allow_fast_fallback,
        use_rag=args.get("use_rag", False),
        rag_top_k=int(args.get("rag_top_k", 5)),
        rag_query=args.get("rag_query") or question,
    )
    return res["answer"] + _footer(res, total_raw_chars, slice_mode="smart_window")


_DRAFT_ALLOWED_ROOTS = (
    (Path.home() / ".gemini/antigravity/scratch").resolve(),
    (Path.home() / ".gemini/antigravity/brain").resolve(),
    Path("/data").resolve(),
    Path("/tmp").resolve(),
)
_DRAFT_FORBIDDEN_NAMES = frozenset(
    {".env", "token", "stored_tokens", "web-token", ".git-credentials", "id_rsa", "id_ed25519", "authorized_keys"}
)
_DRAFT_FORBIDDEN_DIRS = frozenset({".git", ".ssh"})


def _validate_draft_write_path(raw_path: str, overwrite: bool = False) -> Path:
    p = Path(raw_path).expanduser().resolve()
    if not any(p == root or root in p.parents for root in _DRAFT_ALLOWED_ROOTS):
        raise ValueError(
            f"Refusing to write draft outside allowed dev roots (scratch, brain, /data, /tmp): {p}"
        )
    if p.name.lower() in _DRAFT_FORBIDDEN_NAMES or any(part in _DRAFT_FORBIDDEN_DIRS for part in p.parts):
        raise ValueError(f"Refusing to write to protected/secret path: {p}")
    if p.exists() and not overwrite:
        raise FileExistsError(f"Target already exists: {p} (pass overwrite=True to replace)")
    return p


def _extract_code_from_draft(raw_answer: str) -> str:
    """Extract the primary fenced code block from model output, or fall back to raw text."""
    blocks = re.findall(r"```[a-zA-Z0-9_+.-]*\n([\s\S]*?)```", raw_answer)
    if blocks:
        code = max(blocks, key=len)
    else:
        code = raw_answer.strip()
        # Strip accidental leading/trailing fence lines
        code = re.sub(r"^```[a-zA-Z0-9_+.-]*\s*\n?", "", code)
        code = re.sub(r"\n?```\s*$", "", code)
    return code.rstrip() + "\n"


def _verify_written_file(path: Path) -> Tuple[bool, str]:
    """Run fast, zero-VRAM deterministic syntax verification matching the file extension."""
    ext = path.suffix.lower()
    try:
        if ext in (".py", ".pyi"):
            import py_compile
            src = path.read_text(encoding="utf-8", errors="replace")
            ast.parse(src, filename=str(path))
            py_compile.compile(str(path), doraise=True)
            return True, "ast.parse + py_compile PASS"
        if ext == ".json":
            json.loads(path.read_text(encoding="utf-8"))
            return True, "json.loads PASS"
        if ext in (".sh", ".bash"):
            res = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, timeout=5)
            return (res.returncode == 0), ("bash -n PASS" if res.returncode == 0 else (res.stderr or res.stdout).strip()[:300])
        if ext in (".js", ".mjs", ".cjs", ".html", ".htm"):
            import shutil as _shutil
            node_candidates = [_shutil.which("node") or "", "/usr/bin/node", "/usr/local/bin/node"]
            node_bin = next((n for n in node_candidates if n and os.path.exists(n)), None)
            if not node_bin:
                return True, "skipped (node not found)"
            if ext in (".js", ".mjs", ".cjs"):
                res = subprocess.run([node_bin, "--check", str(path)], capture_output=True, text=True, timeout=5)
                return (res.returncode == 0), ("node --check PASS" if res.returncode == 0 else (res.stderr or res.stdout).strip()[:300])
            html = path.read_text(encoding="utf-8", errors="replace")
            scripts = [
                m.group(1)
                for m in re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
                if m.group(1).strip()
            ]
            for idx, sc in enumerate(scripts):
                tmp_js = Path(f"/tmp/_pq_draft_chk_{os.getpid()}_{idx}.js")
                try:
                    tmp_js.write_text(sc, encoding="utf-8")
                    res = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True, timeout=5)
                    if res.returncode != 0:
                        return False, f"inline <script #{idx+1}> error: {(res.stderr or res.stdout).strip()[:300]}"
                finally:
                    tmp_js.unlink(missing_ok=True)
            return True, f"HTML inline JS PASS ({len(scripts)} script block(s))"
        return True, f"no syntax checker for '{ext or 'plain'}' (written cleanly)"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def tool_local_draft_code(args: Dict[str, Any]) -> str:
    instruction = str(args.get("instruction") or "").strip()
    if not instruction:
        raise ValueError("instruction is required")
    context_files = args.get("context_files") or []
    if isinstance(context_files, str):
        context_files = [context_files]
    target_file = args.get("target_file")
    write_to_path = args.get("write_to_path")
    overwrite = bool(args.get("overwrite", False))
    output_format = str(args.get("output_format") or "code").lower()
    max_output_tokens = int(args.get("max_output_tokens", 3072))
    reasoning_effort = str(args.get("reasoning_effort", "low"))

    dest_path: Optional[Path] = None
    if write_to_path:
        if output_format == "diff":
            raise ValueError("write_to_path cannot be combined with output_format='diff'")
        dest_path = _validate_draft_write_path(str(write_to_path), overwrite=overwrite)

    all_paths: List[str] = []
    if target_file and Path(str(target_file)).expanduser().exists():
        all_paths.append(str(target_file))
    for p in context_files:
        ps = str(p)
        if ps not in all_paths:
            all_paths.append(ps)

    blocks: List[str] = []
    total_raw_chars = 0
    budget_left = 28000
    for p in all_paths:
        if budget_left <= 1500:
            break
        is_target = bool(target_file and p == str(target_file))
        cap = min(18000 if is_target else 9000, budget_left)
        txt, raw_len, _n_lines, _smode = _build_smart_file_context(p, instruction, char_budget=cap)
        blocks.append(txt)
        total_raw_chars += raw_len
        budget_left -= len(txt)

    if output_format == "diff":
        fmt_instr = "Return ONLY a clean unified diff (`---`/`+++`/`@@`) with no extra prose."
    else:
        fmt_instr = "Output ONLY clean, complete, drop-in, production-ready code inside a single fenced code block — no preamble or commentary."

    system = (
        "You are a non-interactive local code generator with NO filesystem or shell tools. "
        "NEVER say 'Let me check the file' or ask to inspect anything else — everything you need is in the "
        "specification and reference context below (even if the target endpoint/function does not exist yet, "
        "generate the requested code directly against the specified contract). "
        "Match the codebase's exact imports, types, and conventions. "
        + fmt_instr
    )
    ctx_section = ("REFERENCE CONTEXT (read-only excerpts):\n\n" + "\n\n".join(blocks) + "\n\n") if blocks else ""
    tgt_label = str(write_to_path or target_file or "")
    tgt_section = f"TARGET FILE: {tgt_label}\n" if tgt_label else ""
    prompt = f"{ctx_section}{tgt_section}SPECIFICATION (generate the complete code directly now — no tools available):\n{instruction}"

    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        max_thinking_tokens=256 if reasoning_effort != "none" else 1,
        min_answer_tokens=min(512, max_output_tokens),
        use_rag=args.get("use_rag", False),
        rag_top_k=int(args.get("rag_top_k", 5)),
        rag_query=args.get("rag_query") or instruction[:400],
        savings_mode="draft",
        smart_mode=args.get("smart_mode"),
    )

    if dest_path is None:
        return res["answer"] + _footer(res, total_raw_chars, mode="draft", slice_mode="smart_window")

    code = _extract_code_from_draft(res["answer"])
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(code, encoding="utf-8")
    written_lines = code.splitlines()
    syn_ok, syn_detail = _verify_written_file(dest_path)
    outline = _extract_rich_outline(dest_path, written_lines)
    outline_lines = [
        f"  L{e['start']}" + (f"-L{e['end']}" if e["end"] > e["start"] and e["kind"] in ("def", "class", "method", "const") else "") + f": {e['sig']}"
        for e in outline[:50]
    ]
    draft_toks_est = max(1, len(code) // 4)
    receipt_parts = [
        f"WRITTEN DIRECTLY TO DISK: `{dest_path}` ({len(written_lines)} lines, {len(code):,} bytes, ~{draft_toks_est:,} code toks @ $0 cloud output tokens)",
        f"SYNTAX_CHECK: {'PASS' if syn_ok else 'FAIL'} — {syn_detail}",
    ]
    if outline_lines:
        receipt_parts.append("EXACT SYMBOL OUTLINE:\n" + "\n".join(outline_lines))
    head_preview = "\n".join(f"{i}|{written_lines[i-1]}" for i in range(1, min(len(written_lines), 12) + 1))
    receipt_parts.append(f"HEAD PREVIEW (L1-L{min(len(written_lines), 12)}):\n{head_preview}")
    if len(written_lines) > 20:
        t0 = max(13, len(written_lines) - 7)
        tail_preview = "\n".join(f"{i}|{written_lines[i-1]}" for i in range(t0, len(written_lines) + 1))
        receipt_parts.append(f"TAIL PREVIEW (L{t0}-L{len(written_lines)}):\n{tail_preview}")
    if not syn_ok:
        receipt_parts.append("ACTION: Inspect the failing line with a targeted read_file slice and fix with edit_file.")

    # Override answer for accurate cloud output-token savings footer
    res_for_footer = dict(res)
    res_for_footer["answer"] = "\n".join(receipt_parts)
    res_for_footer["cloud_output_tokens_saved_est"] = draft_toks_est
    return "\n\n".join(receipt_parts) + _footer(res_for_footer, total_raw_chars, mode="draft", slice_mode="direct_write")


def tool_local_extract_json(args: Dict[str, Any]) -> str:
    schema_hint = str(args.get("schema_hint") or "").strip()
    if not schema_hint:
        raise ValueError("schema_hint is required")
    file_path = args.get("file_path")
    text = args.get("text")
    max_output_tokens = int(args.get("max_output_tokens", 1024))
    model = args.get("model")
    allow_fast_fallback = bool(args.get("allow_fast_fallback", True))

    if file_path:
        p = Path(str(file_path)).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        source_text = p.read_text(encoding="utf-8", errors="replace")[:200000]
    elif text is not None:
        source_text = str(text)[:200000]
    else:
        raise ValueError("Provide either file_path or text")

    system = (
        "You are a strict JSON extractor. Output ONLY valid JSON matching the requested schema. "
        "No markdown fences, no commentary, no trailing commas."
    )
    prompt = f"SOURCE DATA:\n{source_text}\n\nSCHEMA / FIELDS TO EXTRACT (output valid JSON only):\n{schema_hint}"
    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort="none",
        temperature=0.0,
        max_thinking_tokens=1,
        model=model,
        allow_fast_fallback=allow_fast_fallback,
        savings_mode="draft",
    )
    ans = res["answer"].strip()
    # Strip markdown fences if model emitted them
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", ans, flags=re.DOTALL | re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
    try:
        parsed = json.loads(ans)
        ans = json.dumps(parsed, indent=2, ensure_ascii=False)
    except Exception:
        pass
    return ans + _footer(res, len(source_text), mode="draft")


def tool_local_ask(args: Dict[str, Any]) -> str:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    system = str(args.get("system") or "Be concise, accurate, and direct.")
    max_output_tokens = int(args.get("max_output_tokens", 1536))
    reasoning_effort = str(args.get("reasoning_effort", "low"))
    temperature = float(args.get("temperature", 0.0))
    model = args.get("model")
    smart_mode = str(args.get("smart_mode", "auto") or "auto").strip().lower()
    if not model and smart_mode in ("auto", "swarm"):
        model = "prime-quant/inkling-2-mini-swarm"
    use_rag = args.get("use_rag", "auto")
    rag_top_k = int(args.get("rag_top_k", 6))
    rag_query = args.get("rag_query")

    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_thinking_tokens=384 if reasoning_effort != "none" else 1,
        model=model,
        use_rag=use_rag,
        rag_top_k=rag_top_k,
        rag_query=rag_query,
        savings_mode="draft",
        smart_mode=smart_mode,
    )
    sw = res.get("swarm")
    sw_note = ""
    if isinstance(sw, dict):
        sw_note = (
            f"\n[swarm: {sw.get('agents', 4)} agents | {sw.get('domain', 'reasoning')} | "
            f"R{sw.get('rounds', 0)} | turns={sw.get('total_turns', 0)} | "
            f"tools={sw.get('tool_calls_total', 0)} | board={sw.get('board_messages', 0)} | "
            f"{sw.get('wall_sec', 0)}s]"
        )
    return res["answer"] + sw_note + _footer(res, len(prompt), mode="draft")


def tool_local_swarm(args: Dict[str, Any]) -> str:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    workspace_dir = str(args.get("workspace_dir") or "").strip() or None
    agents = max(1, min(4, int(args.get("agents", 4))))
    max_rounds = max(1, int(args.get("max_rounds", 4)))
    timeout_sec = float(args.get("timeout_sec", 0.0))
    use_rag = args.get("use_rag", "auto")
    rag_top_k = int(args.get("rag_top_k", 6))
    rag_query = args.get("rag_query")
    max_output_tokens = int(args.get("max_output_tokens", 2048))

    res = call_distill(
        "",
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort="minimal",
        temperature=0.0,
        max_thinking_tokens=1024,
        model="prime-quant/inkling-2-mini-swarm",
        use_rag=use_rag,
        rag_top_k=rag_top_k,
        rag_query=rag_query,
        savings_mode="chat_offload",
        smart_mode="swarm",
        swarm_agents=agents,
        swarm_max_rounds=max_rounds,
        swarm_timeout=timeout_sec,
        swarm_workspace=workspace_dir,
    )
    sw = res.get("swarm") or {}
    sw_note = (
        f"\n[swarm: {sw.get('agents', agents)} agents | {sw.get('domain', 'reasoning')} | "
        f"completed={sw.get('completed', False)} | R{sw.get('rounds', 0)} | "
        f"turns={sw.get('total_turns', 0)} | tools={sw.get('tool_calls_total', 0)} | "
        f"board={sw.get('board_messages', 0)} | {sw.get('wall_sec', 0)}s]"
    )
    return (res.get("answer") or "") + sw_note + _footer(res, len(prompt), mode="draft")


def tool_local_gpu_status(_args: Dict[str, Any]) -> str:
    if not _daemon_is_up():
        return json.dumps(
            {
                "daemon_running": False,
                "server_url": SERVER_URL,
                "loaded": False,
                "vram_allocated_mb": 0.0,
                "note": "Daemon is idle/stopped (0 MB VRAM). It auto-starts on the next local_* inference call.",
            },
            indent=2,
        )
    code, res = _http_json("GET", "/health", timeout=3.0)
    res["daemon_running"] = code == 200
    res["server_url"] = SERVER_URL
    return json.dumps(res, indent=2)


def tool_local_release_gpu(_args: Dict[str, Any]) -> str:
    if not _daemon_is_up():
        return json.dumps(
            {
                "ok": True,
                "daemon_running": False,
                "was_loaded": False,
                "note": "Daemon not running; RX 9060 XT VRAM is already free.",
            },
            indent=2,
        )
    code, res = _http_json("POST", "/gpu/unload", {}, timeout=10.0)
    if code != 200:
        raise RuntimeError(f"Failed to unload GPU: HTTP {code} {res}")
    return json.dumps(res, indent=2)


_SAFE_GIT_REF_RE = re.compile(r"^[A-Za-z0-9_./~^@-]+$")


def tool_local_review_diff(args: Dict[str, Any]) -> str:
    repo_raw = str(args.get("repo_path") or "").strip()
    if not repo_raw:
        raise ValueError("repo_path is required")
    repo = Path(repo_raw).expanduser().resolve()
    if not any(repo == root or root in repo.parents for root in _DRAFT_ALLOWED_ROOTS):
        raise ValueError(f"Refusing to review repo outside allowed dev roots: {repo}")
    if not repo.is_dir() or not (repo / ".git").exists():
        raise FileNotFoundError(f"Not a git repository: {repo}")

    staged = bool(args.get("staged", False))
    base_ref = str(args.get("base_ref") or "").strip()
    if base_ref and (not _SAFE_GIT_REF_RE.match(base_ref) or base_ref.startswith("-")):
        raise ValueError(f"Invalid git base_ref: {base_ref!r}")
    focus = str(args.get("focus") or "Bugs, regressions, edge cases, ROCm/VRAM hazards, secret/credential leaks, and missing tests.")
    model = args.get("model")
    max_output_tokens = int(args.get("max_output_tokens", 768))

    status_out = subprocess.run(
        ["git", "-C", str(repo), "status", "--short"],
        capture_output=True, text=True, timeout=10,
    ).stdout.strip()

    diff_mode = "working tree"
    diff_cmd = ["git", "-C", str(repo), "diff", "--no-color"]
    if staged:
        diff_mode = "staged (--cached)"
        diff_cmd.append("--cached")
    elif base_ref:
        diff_mode = f"ref {base_ref}"
        diff_cmd.append(base_ref)

    diff_out = subprocess.run(diff_cmd, capture_output=True, text=True, timeout=15)
    if diff_out.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff_out.stderr.strip()}")
    diff_txt = diff_out.stdout

    if not diff_txt.strip() and not staged and not base_ref:
        cached = subprocess.run(
            ["git", "-C", str(repo), "diff", "--no-color", "--cached"],
            capture_output=True, text=True, timeout=15,
        ).stdout
        if cached.strip():
            diff_mode = "staged (--cached)"
            diff_txt = cached
        else:
            last_commit = subprocess.run(
                ["git", "-C", str(repo), "diff", "--no-color", "HEAD~1", "HEAD"],
                capture_output=True, text=True, timeout=15,
            ).stdout
            if last_commit.strip():
                diff_mode = "HEAD~1..HEAD"
                diff_txt = last_commit

    if not diff_txt.strip():
        return f"No diff to review in `{repo}` (status: {status_out or 'clean'})."

    stat_cmd = ["git", "-C", str(repo), "diff", "--stat"]
    if diff_mode == "staged (--cached)":
        stat_cmd.append("--cached")
    elif diff_mode == "HEAD~1..HEAD":
        stat_cmd.extend(["HEAD~1", "HEAD"])
    elif base_ref:
        stat_cmd.append(base_ref)
    stat_txt = subprocess.run(stat_cmd, capture_output=True, text=True, timeout=10).stdout.strip()

    raw_chars = len(diff_txt)
    if len(diff_txt) > 17500:
        diff_txt = diff_txt[:14000] + f"\n\n... [{len(diff_txt) - 17000:,} middle diff chars omitted] ...\n\n" + diff_txt[-3000:]

    system = (
        "You are a senior code reviewer auditing a git diff. Report ONLY concrete, high-signal findings:\n"
        "- Bugs, logic errors, silent fallbacks, or regressions with exact `file:line` references\n"
        "- Unhandled edge cases, security/credential leaks, or ROCm/GPU VRAM hazards\n"
        "- Missing or broken tests\n"
        "If clean, say `NO_BLOCKING_ISSUES` and note any minor observations concisely."
    )
    prompt = (
        f"REPO: {repo}\nDIFF SCOPE: {diff_mode}\n"
        f"GIT STATUS:\n{status_out or '(clean)'}\n\n"
        f"DIFF STAT:\n{stat_txt}\n\n"
        f"UNIFIED DIFF:\n{diff_txt}\n\n"
        f"REVIEW FOCUS:\n{focus}"
    )
    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort="low",
        max_thinking_tokens=384,
        model=model,
        savings_mode="compress",
    )
    return f"DIFF REVIEW ({repo.name} | {diff_mode}):\n\n" + res["answer"] + _footer(res, raw_chars, slice_mode="git_diff")


def tool_local_patch_file(args: Dict[str, Any]) -> str:
    raw_path = str(args.get("path") or "").strip()
    instructions = str(args.get("instructions") or "").strip()
    if not raw_path or not instructions:
        raise ValueError("path and instructions are required")

    dest_path = _validate_draft_write_path(raw_path, overwrite=True)
    if not dest_path.is_file():
        raise FileNotFoundError(f"Target file does not exist (use local_draft_code to create new files): {dest_path}")

    orig_text = dest_path.read_text(encoding="utf-8", errors="replace")
    orig_lines = orig_text.splitlines(keepends=True)
    n_lines = len(orig_lines)

    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        if n_lines > 300:
            raise ValueError(
                f"{dest_path.name} has {n_lines} lines (>300). Pass start_line and end_line for safe surgical patching."
            )
        s_idx, e_idx = 1, max(1, n_lines)
    else:
        s_idx = max(1, int(start_line or 1))
        e_idx = min(max(1, n_lines), int(end_line or n_lines))
        if e_idx < s_idx:
            raise ValueError(f"Invalid line range: {s_idx}..{e_idx}")
        if (e_idx - s_idx + 1) > 300:
            raise ValueError(f"Target slice {s_idx}..{e_idx} exceeds 300-line patch cap.")

    target_slice = "".join(orig_lines[s_idx - 1 : e_idx])
    ctx_before = "".join(f"{i}|{orig_lines[i - 1]}" for i in range(max(1, s_idx - 20), s_idx))
    ctx_after = "".join(f"{i}|{orig_lines[i - 1]}" for i in range(e_idx + 1, min(n_lines, e_idx + 20) + 1))

    dry_run = bool(args.get("dry_run", False))
    verify_cmd = str(args.get("verify_cmd") or "").strip()
    rollback_on_verify_fail = bool(args.get("rollback_on_verify_fail", True))
    model = args.get("model")
    max_output_tokens = int(args.get("max_output_tokens", 2048))

    system = (
        "You are a surgical code patching engine. Return ONLY the complete replacement text for TARGET_SLICE "
        "inside ONE fenced code block (```lang ... ```). Preserve exact indentation and all unrelated lines "
        "in TARGET_SLICE. Do NOT include context lines before or after TARGET_SLICE, and do NOT emit prose."
    )
    prompt = (
        f"FILE: {dest_path} (lines {s_idx}-{e_idx} of {n_lines})\n\n"
        + (f"CONTEXT BEFORE (read-only):\n{ctx_before}\n" if ctx_before else "")
        + f"TARGET_SLICE (L{s_idx}-L{e_idx} — emit full replacement for ONLY this slice):\n"
        + f"```\n{target_slice}\n```\n\n"
        + (f"CONTEXT AFTER (read-only):\n{ctx_after}\n" if ctx_after else "")
        + f"PATCH INSTRUCTIONS:\n{instructions}"
    )

    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort="low",
        temperature=0.0,
        max_thinking_tokens=384,
        min_answer_tokens=min(256, max_output_tokens),
        model=model,
        savings_mode="draft",
    )

    patched_slice = _extract_code_from_draft(res["answer"])
    if target_slice and not target_slice.endswith("\n"):
        patched_slice = patched_slice.rstrip("\n")
    new_lines = orig_lines[: s_idx - 1] + patched_slice.splitlines(keepends=True) + orig_lines[e_idx:]
    new_text = "".join(new_lines)

    diff_lines = list(
        difflib.unified_diff(
            orig_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{dest_path.name}",
            tofile=f"b/{dest_path.name}",
            lineterm="",
        )
    )
    diff_preview = "\n".join(diff_lines[:70]) + ("\n... [diff truncated]" if len(diff_lines) > 70 else "")
    if not diff_lines:
        return f"NO_CHANGE: `{dest_path}` L{s_idx}-L{e_idx} unchanged." + _footer(res, len(target_slice), mode="draft")

    if dry_run:
        return (
            f"DRY_RUN DIFF (not written): `{dest_path}` L{s_idx}-L{e_idx}\n```diff\n{diff_preview}\n```"
            + _footer(res, len(target_slice), mode="draft", slice_mode="dry_run_patch")
        )

    tmp_path = dest_path.with_name(f".{dest_path.name}.pqtmp.{os.getpid()}")
    tmp_path.write_text(new_text, encoding="utf-8")
    os.replace(tmp_path, dest_path)

    syn_ok, syn_detail = _verify_written_file(dest_path)
    if not syn_ok:
        dest_path.write_text(orig_text, encoding="utf-8")
        return (
            f"PATCH ROLLED BACK (`{dest_path}`): syntax check failed ({syn_detail}).\n"
            f"```diff\n{diff_preview}\n```"
            + _footer(res, len(target_slice), mode="draft", slice_mode="patch_rollback")
        )

    verify_status = "not requested"
    if verify_cmd:
        v_env = os.environ.copy()
        v_env["HIP_VISIBLE_DEVICES"] = ""
        v_env["CUDA_VISIBLE_DEVICES"] = ""
        v_proc = subprocess.run(
            ["bash", "-c", verify_cmd],
            cwd=str(dest_path.parent),
            capture_output=True,
            text=True,
            env=v_env,
            timeout=60,
        )
        v_tail = ((v_proc.stdout or "") + "\n" + (v_proc.stderr or "")).strip().splitlines()[-8:]
        v_tail_str = " | ".join(v_tail)[:300]
        if v_proc.returncode == 0:
            verify_status = f"PASS (rc=0): {v_tail_str}"
        else:
            if rollback_on_verify_fail:
                dest_path.write_text(orig_text, encoding="utf-8")
                return (
                    f"PATCH ROLLED BACK (`{dest_path}`): verify_cmd failed (rc={v_proc.returncode}): {v_tail_str}\n"
                    f"```diff\n{diff_preview}\n```"
                    + _footer(res, len(target_slice), mode="draft", slice_mode="patch_rollback")
                )
            verify_status = f"FAIL (rc={v_proc.returncode}): {v_tail_str}"

    res_for_footer = dict(res)
    res_for_footer["cloud_output_tokens_saved_est"] = max(1, len(patched_slice) // 4)
    return (
        f"PATCHED ON DISK: `{dest_path}` (L{s_idx}-L{e_idx})\n"
        f"SYNTAX_CHECK: PASS ({syn_detail})\n"
        f"VERIFY_CMD: {verify_status}\n"
        f"```diff\n{diff_preview}\n```"
        + _footer(res_for_footer, len(target_slice), mode="draft", slice_mode="patch_write")
    )


# =============================================================================
# MCP TOOL SCHEMA REGISTRY
# =============================================================================

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "local_distill_files",
        "description": (
            "Read one or more large local files on the local RX 9060 XT via PRIME-Quant Inkling-2-Mini "
            "using AST/structural outline + smart targeted windowing (0 cloud tokens, exact_full attention, "
            "no VAULT middle eviction) and return a compact summary with exact file:Lstart-Lend citations. "
            "Use BEFORE view_file on files > 220 lines or when inspecting multiple files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Absolute or workspace file paths to read locally.",
                },
                "question": {
                    "type": "string",
                    "description": "Specific question or extraction focus.",
                },
                "start_line": {"type": "integer", "description": "Optional 1-indexed start line (single-file mode)."},
                "end_line": {"type": "integer", "description": "Optional 1-indexed end line (single-file mode)."},
                "full_file": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to bypass smart windowing and scan entire huge files via VAULT.",
                },
                "max_chars_per_file": {"type": "integer", "default": 16500},
                "max_output_tokens": {"type": "integer", "default": 896},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low", "medium"],
                    "default": "minimal",
                },
            },
            "required": ["paths", "question"],
        },
    },
    {
        "name": "local_triage_log",
        "description": (
            "Analyze a verbose pytest, build, compiler, benchmark, or runtime log locally on RX 9060 XT "
            "and return only the status, root causes, exact traceback file:line references, and fix hints."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_path": {"type": "string", "description": "Path to a log file on disk."},
                "log_text": {"type": "string", "description": "Raw log text (alternative to log_path)."},
                "focus": {"type": "string", "description": "Optional specific error/symptom to focus on."},
                "model": {"type": "string", "description": "Optional local model (e.g. 'prime-quant/nanbeige-3b' for fast ~3 GB triage)."},
                "allow_fast_fallback": {"type": "boolean", "default": True},
                "max_output_tokens": {"type": "integer", "default": 640},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low"],
                    "default": "minimal",
                },
            },
        },
    },
    {
        "name": "local_codebase_qa",
        "description": (
            "Scan up to N source files in a local directory on RX 9060 XT without pulling them into "
            "cloud context. Returns an architecture/symbol map with exact file:line pointers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Root directory to search locally."},
                "question": {"type": "string", "description": "What you want to find or understand."},
                "glob": {"type": "string", "default": "*", "description": "Optional filename/path glob (e.g. '*.py')."},
                "max_files": {"type": "integer", "default": 16},
                "query_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional keywords to prioritize matching files.",
                },
                "max_output_tokens": {"type": "integer", "default": 896},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["minimal", "low", "medium"],
                    "default": "low",
                },
                "use_rag": {
                    "type": "string",
                    "enum": ["false", "auto", "true"],
                    "default": "false",
                    "description": "Optionally inject cross-conversation memory ('auto' = similarity-gated, 'true' = always).",
                },
                "rag_top_k": {"type": "integer", "default": 5},
                "rag_query": {"type": "string", "description": "Optional override query for cross-conversation memory lookup."},
            },
            "required": ["directory", "question"],
        },
    },
    {
        "name": "local_draft_code",
        "description": (
            "Draft unit tests, docstrings, boilerplate, type annotations, or mechanical refactors locally "
            "using PRIME-Quant Inkling-2-Mini (96% HumanEval @ 105–125 tok/s, 0 cloud output tokens). "
            "Pass `write_to_path` to write the drafted code directly to disk (safe dev roots only), "
            "run automatic zero-VRAM syntax verification (ast/py_compile/node/bash), and return only a "
            "compact symbol-outline receipt — saving both cloud input AND cloud output tokens."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Detailed specification of code/diff to draft."},
                "target_file": {"type": "string", "description": "Optional target file to read as primary context."},
                "write_to_path": {
                    "type": "string",
                    "description": "Optional absolute path (under scratch, brain, /data, or /tmp) to write drafted code directly to disk with automatic syntax check and compact receipt return.",
                },
                "overwrite": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow replacing an existing file at write_to_path (default false for safety).",
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional reference files read locally.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["code", "diff"],
                    "default": "code",
                },
                "max_output_tokens": {"type": "integer", "default": 3072},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low", "medium"],
                    "default": "low",
                },
                "smart_mode": {
                    "type": "string",
                    "enum": ["auto", "tir", "code", "math", "reasoning", "chat", "off"],
                    "description": "Optional SmartEngine+TIR override (leave unset to keep clean single-pass code/diff output).",
                },
                "use_rag": {
                    "type": "string",
                    "enum": ["false", "auto", "true"],
                    "default": "false",
                    "description": "Optionally inject past-conversation design decisions ('auto' or 'true').",
                },
                "rag_top_k": {"type": "integer", "default": 5},
                "rag_query": {"type": "string", "description": "Optional override query for cross-conversation memory lookup."},
            },
            "required": ["instruction"],
        },
    },
    {
        "name": "local_extract_json",
        "description": (
            "Extract structured JSON from a local file or raw text at ~115–126 tok/s on RX 9060 XT "
            "with 0 cloud tokens. Automatically validates/formats JSON."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "schema_hint": {"type": "string", "description": "Target JSON keys/structure to extract."},
                "file_path": {"type": "string", "description": "Path to file to extract from."},
                "text": {"type": "string", "description": "Inline text (alternative to file_path)."},
                "max_output_tokens": {"type": "integer", "default": 1024},
                "model": {"type": "string", "description": "Optional local model (e.g. 'prime-quant/nanbeige-3b' for fast extraction)."},
                "allow_fast_fallback": {"type": "boolean", "default": True},
            },
            "required": ["schema_hint"],
        },
    },
    {
        "name": "local_ask",
        "description": (
            "Run a general-purpose local prompt on PRIME-Quant Inkling-2-Mini (regex, bash commands, "
            "git commit messages, doc compression, quick math/algorithm verification, or recalling past work) at $0 cost. "
            "Defaults to similarity-gated use_rag='auto' so cross-conversation memory is injected automatically when relevant."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "system": {"type": "string"},
                "max_output_tokens": {"type": "integer", "default": 1536},
                "reasoning_effort": {
                    "type": "string",
                    "enum": ["none", "minimal", "low", "medium"],
                    "default": "low",
                },
                "temperature": {"type": "number", "default": 0.0},
                "model": {
                    "type": "string",
                    "description": "Optional alias: defaults to 'prime-quant/inkling-2-mini-swarm' (4-agent SmolSwarm off 1 GPU copy) when smart_mode is 'auto'/'swarm'. Pass 'prime-quant/inkling-2-mini' (solo Smart+TIR), 'prime-quant/inkling-2-mini-tir', 'prime-quant/inkling-2-mini-rag', or 'prime-quant/nanbeige-3b' for single-agent mode.",
                },
                "smart_mode": {
                    "type": "string",
                    "enum": ["auto", "swarm", "tir", "code", "math", "reasoning", "chat", "off"],
                    "default": "auto",
                    "description": "Routing mode (default 'auto' uses 4-agent SmolSwarm when model is omitted; pass 'off' or explicit solo model for fast single-pass).",
                },
                "use_rag": {
                    "type": "string",
                    "enum": ["auto", "true", "false"],
                    "default": "auto",
                    "description": "Cross-conversation memory injection: 'auto' (default, injects only if cosine >= 0.42), 'true' (always), or 'false' (off).",
                },
                "rag_top_k": {"type": "integer", "default": 6},
                "rag_query": {"type": "string", "description": "Optional override query for cross-conversation memory lookup."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "local_swarm",
        "description": (
            "Run a 4-agent decentralized SmolSwarm team (architect, builder_a, builder_b, verifier) "
            "off the single loaded local Inkling-2-Mini GPU weight copy (0 MB extra VRAM). "
            "Supports Python verification sandbox (default) or path-jailed workspace coding via workspace_dir."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Task or coding objective for the 4-agent swarm."},
                "workspace_dir": {"type": "string", "description": "Optional directory path to enable path-jailed workspace tools."},
                "agents": {"type": "integer", "default": 4},
                "max_rounds": {"type": "integer", "default": 4},
                "timeout_sec": {"type": "number", "default": 0.0, "description": "Per-task timeout in seconds (0 = no timeout)."},
                "max_output_tokens": {"type": "integer", "default": 2048},
                "use_rag": {
                    "type": "string",
                    "enum": ["auto", "true", "false"],
                    "default": "auto",
                },
                "rag_top_k": {"type": "integer", "default": 6},
                "rag_query": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "local_gpu_status",
        "description": (
            "Check local PRIME-Quant daemon status, RX 9060 XT VRAM usage, idle auto-unload countdown, "
            "and cumulative estimated cloud tokens saved. Instant (<5ms), never loads weights."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "local_release_gpu",
        "description": (
            "Immediately unload PRIME-Quant Inkling-2-Mini from RX 9060 XT VRAM back to 0 MB. "
            "Call before running PyTorch/ROCm training, benchmarks, or quantization jobs."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "local_review_diff",
        "description": (
            "Run a zero-cloud-token pre-commit review of a git repo's working tree, staged, or base_ref diff "
            "via local Inkling-2-Mini. Reports concrete file:line bugs, regressions, edge cases, and VRAM/security hazards."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Absolute path to the git repository."},
                "staged": {"type": "boolean", "default": False, "description": "Review staged (--cached) diff."},
                "base_ref": {"type": "string", "description": "Optional git ref (e.g. 'HEAD~1') to diff against."},
                "focus": {"type": "string", "description": "Optional specific review focus."},
                "model": {"type": "string", "description": "Optional local model alias."},
                "max_output_tokens": {"type": "integer", "default": 768},
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "local_patch_file",
        "description": (
            "Apply a bounded surgical edit to an existing file via local Inkling-2-Mini ($0 cloud output tokens), "
            "automatically run syntax checks + optional CPU-masked verify_cmd (rolling back on failure), "
            "and return only a compact unified diff + verification receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to an existing file inside scratch/brain/data/tmp."},
                "instructions": {"type": "string", "description": "Exact patch instructions for the target slice."},
                "start_line": {"type": "integer", "description": "1-indexed start line (required if file >300 lines)."},
                "end_line": {"type": "integer", "description": "1-indexed end line (required if file >300 lines)."},
                "verify_cmd": {"type": "string", "description": "Optional CPU-masked verification command (e.g. 'pytest -q ...')."},
                "rollback_on_verify_fail": {"type": "boolean", "default": True},
                "dry_run": {"type": "boolean", "default": False, "description": "Preview unified diff without writing to disk."},
                "model": {"type": "string", "description": "Optional local model alias."},
                "max_output_tokens": {"type": "integer", "default": 2048},
            },
            "required": ["path", "instructions"],
        },
    },
]

TOOL_HANDLERS = {
    "local_distill_files": tool_local_distill_files,
    "local_triage_log": tool_local_triage_log,
    "local_codebase_qa": tool_local_codebase_qa,
    "local_draft_code": tool_local_draft_code,
    "local_extract_json": tool_local_extract_json,
    "local_ask": tool_local_ask,
    "local_swarm": tool_local_swarm,
    "local_gpu_status": tool_local_gpu_status,
    "local_release_gpu": tool_local_release_gpu,
    "local_review_diff": tool_local_review_diff,
    "local_patch_file": tool_local_patch_file,
}


# =============================================================================
# STDIO JSON-RPC 2.0 MCP LOOP
# =============================================================================

def _write_msg(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_rpc_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    # Notifications have no id and require no reply
    if req_id is None:
        return None

    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "prime-quant-local", "version": "1.0.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name!r}"},
            }
        try:
            text_out = handler(arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error in {name}: {type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )
            continue

        resp = handle_rpc_request(msg)
        if resp is not None:
            _write_msg(resp)


if __name__ == "__main__":
    main()
