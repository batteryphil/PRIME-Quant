#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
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
    "/home/phil/.gemini/antigravity/scratch/venv/bin/python",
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
        env = os.environ.copy()
        env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        log_fp = open(DAEMON_LOG_PATH, "a", encoding="utf-8")
        try:
            subprocess.Popen(
                [py_exe, SERVER_SCRIPT, "--host", SERVER_HOST, "--port", str(SERVER_PORT)],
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
    max_thinking_tokens: int = 512,
    min_answer_tokens: int = 256,
    model: Optional[str] = None,
    use_rag: Any = False,
    rag_top_k: int = 6,
    rag_query: Optional[str] = None,
    savings_mode: str = "compress",
) -> Dict[str, Any]:
    ensure_daemon_running()
    payload: Dict[str, Any] = {
        "system": system,
        "prompt": prompt,
        "model": model,
        "max_output_tokens": max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "max_thinking_tokens": max_thinking_tokens,
        "min_answer_tokens": min_answer_tokens,
        "savings_mode": savings_mode,
    }
    if use_rag not in (False, None, ""):
        payload["use_rag"] = use_rag
        payload["rag_top_k"] = int(rag_top_k)
        if rag_query:
            payload["rag_query"] = rag_query
    code, res = _http_json(
        "POST",
        "/distill",
        payload,
        timeout=300.0,
    )
    if code != 200:
        detail = res.get("detail") or res.get("error") or f"HTTP {code}"
        raise RuntimeError(f"PRIME-Quant local server error ({code}): {detail}")
    return res


# =============================================================================
# FILE READING & FORMATTING HELPERS
# =============================================================================

def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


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
        entry = f"L{ln}: {lines[ln - 1]}"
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


def _footer(res: Dict[str, Any], raw_chars: int, mode: str = "compress") -> str:
    p_toks = res.get("prompt_tokens", 0)
    ans = res.get("answer", "")
    ans_toks = max(1, len(ans) // 4)
    in_saved = int(res.get("cloud_input_tokens_saved_est", max(0, p_toks - ans_toks)))
    out_saved = int(res.get("cloud_output_tokens_saved_est", ans_toks if mode == "draft" else 0))
    saved = int(res.get("cloud_tokens_saved_est", in_saved + out_saved))
    tok_s = res.get("tok_s", 0.0)
    spec = res.get("spec_avg_tokens_per_verify", 0.0)
    spec_s = f" | spec {spec:.2f}t/v" if spec and spec > 0 else ""
    rag = res.get("rag") or {}
    rag_s = ""
    if rag.get("used"):
        gb_n = int(rag.get("gbrain_facts_count", 0))
        rh_n = int(rag.get("hits_count", 0))
        gb_tag = f"gbrain +{gb_n}f " if gb_n else ""
        rag_s = f" | {gb_tag}RAG +{rh_n}h ({rag.get('retrieval_ms', 0.0):.0f}ms)"
    save_detail = (
        f"est. ~{saved:,} cloud toks saved ({in_saved:,} in + {out_saved:,} out)"
        if out_saved > 0
        else f"est. ~{saved:,} cloud toks saved"
    )
    return (
        f"\n\n---\n"
        f"[PRIME-Quant local ({res.get('checkpoint', 'inkling-2-mini')}) | "
        f"read {raw_chars:,} chars ({p_toks:,} local toks) -> returned ~{ans_toks:,} toks | "
        f"{save_detail} | {tok_s:.1f} tok/s{spec_s}{rag_s}]"
    )


# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

def _extract_symbol_index(path_str: str, question: str) -> str:
    """Fast (<2ms) deterministic outline + question-matched line index for large files."""
    p = Path(path_str).expanduser()
    if not p.exists() or p.is_dir() or _is_binary_file(p):
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) <= 250:
        return ""
    sym_re = re.compile(r"^\s*(?:async\s+)?(?:def|class|struct|fn|func|interface|type)\s+[A-Za-z_][A-Za-z0-9_]*")
    syms: List[str] = []
    for idx, ln in enumerate(lines, start=1):
        if sym_re.match(ln):
            syms.append(f"{p.name}:L{idx}: {ln.strip()[:100]}")
            if len(syms) >= 60:
                break
    # Also find exact lines matching rare identifier keywords from the question
    stop = {"what", "where", "when", "which", "exact", "line", "lines", "range", "class", "list", "show", "find", "file", "parameters", "params", "replayed", "called", "defined"}
    q_terms = [t for t in dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", question)) if t.lower() not in stop]
    hits: List[str] = []
    if q_terms:
        for idx, ln in enumerate(lines, start=1):
            if any(t in ln for t in q_terms):
                hits.append(f"{p.name}:L{idx}: {ln.strip()[:120]}")
                if len(hits) >= 40:
                    break
    parts: List[str] = []
    if syms:
        parts.append(f"SYMBOL OUTLINE ({p} — {len(lines)} lines):\n" + "\n".join(syms))
    if hits:
        parts.append(f"MATCHED LINES IN {p.name} ({', '.join(q_terms[:8])}):\n" + "\n".join(hits))
    return "\n\n".join(parts)


def tool_local_distill_files(args: Dict[str, Any]) -> str:
    paths = args.get("paths") or []
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        raise ValueError("paths must contain at least one file path")
    question = str(args.get("question") or "Summarize the architecture, key symbols, and logic with exact line numbers.")
    max_chars_per_file = int(args.get("max_chars_per_file", 160000))
    max_total_chars = int(args.get("max_total_chars", 280000))
    max_output_tokens = int(args.get("max_output_tokens", 768))
    reasoning_effort = str(args.get("reasoning_effort", "minimal"))

    blocks: List[str] = []
    indexes: List[str] = []
    toc_lines: List[str] = []
    total_raw_chars = 0
    budget_left = max_total_chars
    for p in paths:
        if budget_left <= 500:
            blocks.append(f"[SKIPPED DUE TO TOTAL CHAR CAP: {p}]")
            continue
        per_cap = min(max_chars_per_file, budget_left)
        txt, raw_len, n_lines, _trunc = _read_numbered_file(str(p), max_chars=per_cap)
        blocks.append(txt)
        toc_lines.append(f"- {p} ({n_lines} lines)")
        idx_txt = _extract_symbol_index(str(p), question)
        if idx_txt:
            indexes.append(idx_txt)
        total_raw_chars += raw_len
        budget_left -= len(txt)

    system = (
        "You are a precision local code & document distiller assisting a senior coding agent. "
        "Your job is to compress large files into a dense, accurate brief so the caller does NOT "
        "need to read the raw files. Always cite exact `filename:Lstart-Lend` line numbers and exact "
        "symbol names matching the file they actually appear in. Never mix filenames across files. Be terse and structured."
    )
    toc_block = ("\n\n=== FILES PROVIDED ===\n" + "\n".join(toc_lines)) if toc_lines else ""
    index_block = ("\n\n=== QUICK INDEX ===\n" + "\n\n".join(indexes)) if indexes else ""
    # Place TOC + QUICK INDEX + QUESTION at the VERY END so VAULT O(1) shingle recall matches exact file & symbols!
    prompt = (
        "FILES:\n\n" + "\n\n".join(blocks) + toc_block + index_block + "\n\n"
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
    return res["answer"] + _footer(res, total_raw_chars, mode="compress")


def tool_local_triage_log(args: Dict[str, Any]) -> str:
    log_path = args.get("log_path")
    log_text = args.get("log_text")
    focus = str(args.get("focus") or "Identify root causes, failing tests/commands, exact file:line tracebacks, and minimal fix hints.")
    max_output_tokens = int(args.get("max_output_tokens", 640))
    reasoning_effort = str(args.get("reasoning_effort", "minimal"))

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
    if len(raw) > 220000:
        head = raw[:40000]
        tail = raw[-140000:]
        trimmed = head + f"\n\n... [{len(raw) - 180000:,} middle chars omitted] ...\n\n" + tail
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
        max_thinking_tokens=192 if reasoning_effort == "minimal" else (384 if reasoning_effort != "none" else 1),
    )
    return res["answer"] + _footer(res, raw_chars)


def tool_local_codebase_qa(args: Dict[str, Any]) -> str:
    directory = str(args.get("directory") or ".")
    question = str(args.get("question") or "Map the key modules, entrypoints, and data flow.")
    file_glob = str(args.get("glob") or "*")
    max_files = int(args.get("max_files", 16))
    query_terms = args.get("query_terms") or []
    max_output_tokens = int(args.get("max_output_tokens", 896))
    reasoning_effort = str(args.get("reasoning_effort", "low"))

    if not query_terms:
        stop = {
            "what", "where", "when", "which", "does", "this", "that", "with", "from",
            "into", "about", "have", "show", "find", "explain", "codebase", "files", "file",
        }
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", question)
        query_terms = [t for t in dict.fromkeys(toks) if t.lower() not in stop][:8]

    files = _discover_files(directory, file_glob=file_glob, max_files=max_files, query_terms=query_terms)
    if not files:
        return f"No matching text files found under {directory} (glob={file_glob!r})."

    per_file_cap = max(8000, min(40000, 240000 // max(1, len(files))))
    blocks: List[str] = []
    total_raw_chars = 0
    for fp in files:
        txt, raw_len, _n_lines, _trunc = _read_numbered_file(str(fp), max_chars=per_file_cap)
        blocks.append(txt)
        total_raw_chars += raw_len

    system = (
        "You are a local codebase analyst. Answer the question accurately from the provided "
        "numbered source files. Always give exact `path:Lstart-Lend` citations and exact symbol "
        "names so the calling agent can jump straight to the lines it needs to edit."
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
        use_rag=args.get("use_rag", False),
        rag_top_k=int(args.get("rag_top_k", 5)),
        rag_query=args.get("rag_query") or question,
    )
    return res["answer"] + _footer(res, total_raw_chars)


def tool_local_draft_code(args: Dict[str, Any]) -> str:
    instruction = str(args.get("instruction") or "").strip()
    if not instruction:
        raise ValueError("instruction is required")
    context_files = args.get("context_files") or []
    if isinstance(context_files, str):
        context_files = [context_files]
    target_file = args.get("target_file")
    output_format = str(args.get("output_format") or "code").lower()
    max_output_tokens = int(args.get("max_output_tokens", 3072))
    reasoning_effort = str(args.get("reasoning_effort", "low"))

    all_paths: List[str] = []
    if target_file:
        all_paths.append(str(target_file))
    for p in context_files:
        ps = str(p)
        if ps not in all_paths:
            all_paths.append(ps)

    blocks: List[str] = []
    total_raw_chars = 0
    budget_left = 120000
    for p in all_paths:
        if budget_left <= 1000:
            break
        is_target = bool(target_file and p == str(target_file))
        cap = min(45000 if is_target else 18000, budget_left)
        txt, raw_len, _n_lines, trunc = _read_numbered_file(p, max_chars=cap)
        if not is_target and trunc:
            sym = _extract_symbol_index(p, instruction)
            if sym:
                txt = sym + "\n\n" + txt
        blocks.append(txt)
        total_raw_chars += raw_len
        budget_left -= len(txt)

    if output_format == "diff":
        fmt_instr = "Return ONLY a clean unified diff (`---`/`+++`/`@@`) with no extra prose."
    else:
        fmt_instr = "Return clean, drop-in, production-ready code with minimal explanation."

    system = (
        "You are a fast, bug-free local software engineer drafting code/tests/refactors for review. "
        "Match the existing codebase's exact imports, types, conventions, and edge-case handling. "
        + fmt_instr
    )
    ctx_section = ("CONTEXT FILES:\n\n" + "\n\n".join(blocks) + "\n\n") if blocks else ""
    tgt_section = f"TARGET FILE: {target_file}\n" if target_file else ""
    prompt = f"{ctx_section}{tgt_section}TASK:\n{instruction}"

    res = call_distill(
        system,
        prompt,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        max_thinking_tokens=384 if reasoning_effort != "none" else 1,
        min_answer_tokens=min(1024, max_output_tokens),
        use_rag=args.get("use_rag", False),
        rag_top_k=int(args.get("rag_top_k", 5)),
        rag_query=args.get("rag_query") or instruction[:400],
        savings_mode="draft",
    )
    return res["answer"] + _footer(res, total_raw_chars, mode="draft")


def tool_local_extract_json(args: Dict[str, Any]) -> str:
    schema_hint = str(args.get("schema_hint") or "").strip()
    if not schema_hint:
        raise ValueError("schema_hint is required")
    file_path = args.get("file_path")
    text = args.get("text")
    max_output_tokens = int(args.get("max_output_tokens", 1024))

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
    )
    return res["answer"] + _footer(res, len(prompt), mode="draft")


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


# =============================================================================
# MCP TOOL SCHEMA REGISTRY
# =============================================================================

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "local_distill_files",
        "description": (
            "Read one or more large local files on the local RX 9060 XT via PRIME-Quant Inkling-2-Mini "
            "(100K+ VAULT context, 0 cloud tokens) and return a compact summary with exact file:line citations. "
            "Use BEFORE view_file on files > 400 lines or when inspecting multiple files."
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
                "max_chars_per_file": {"type": "integer", "default": 80000},
                "max_output_tokens": {"type": "integer", "default": 768},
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
            "using PRIME-Quant Inkling-2-Mini (96% HumanEval @ 105–120 tok/s, 0 cloud output tokens). "
            "Read-only: returns drafted code or unified diff for review."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Detailed specification of code/diff to draft."},
                "target_file": {"type": "string", "description": "Optional target file to read as primary context."},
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
                    "description": "Optional alias: 'maxcomp' (8.8 GB default), 'looptop8' (10.9 GB), or 'prime-quant/inkling-2-mini-rag'.",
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
]

TOOL_HANDLERS = {
    "local_distill_files": tool_local_distill_files,
    "local_triage_log": tool_local_triage_log,
    "local_codebase_qa": tool_local_codebase_qa,
    "local_draft_code": tool_local_draft_code,
    "local_extract_json": tool_local_extract_json,
    "local_ask": tool_local_ask,
    "local_gpu_status": tool_local_gpu_status,
    "local_release_gpu": tool_local_release_gpu,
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
