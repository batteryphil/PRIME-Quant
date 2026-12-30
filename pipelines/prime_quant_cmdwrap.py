#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant Command Output-Overflow Wrapper
===========================================
Wraps verbose shell commands (invoked automatically by Antigravity's `PreToolUse`
hook or directly from the CLI):
  - Fast path (`<= 100` lines AND `<= 8500` bytes): prints raw output verbatim with
    zero overhead and zero GPU usage.
  - Overflow path (`> 100` lines OR `> 8500` bytes): streams the full raw log to
    `/tmp/prime_quant_cmdlogs/`, distills it locally via `PRIME-Quant Inkling-2-Mini`
    on `http://127.0.0.1:8088/distill` (falling back deterministically if GPU is busy),
    appends the last 15 verbatim lines + raw log path, and exits with the exact
    original exit code.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Tuple

SERVER_URL = os.environ.get("PRIME_QUANT_SERVER_URL", "http://127.0.0.1:8088")
LOG_DIR = Path(os.environ.get("PRIME_QUANT_CMDLOG_DIR", "/tmp/prime_quant_cmdlogs"))
MAX_KEPT_LOGS = 50
EXTERNAL_VRAM_GUARD_MB = int(os.environ.get("PRIME_QUANT_EXTERNAL_VRAM_GUARD_MB", "5000"))

ERROR_LINE_RE = re.compile(
    r"(error|exception|traceback|failed|failure|fatal|assert|panic|segfault|oom|killed|warning:)",
    re.IGNORECASE,
)


def _sysfs_vram_used_mb() -> Optional[float]:
    best_used: Optional[float] = None
    best_total: Optional[float] = None
    for total_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        used_path = total_path.replace("mem_info_vram_total", "mem_info_vram_used")
        try:
            tot = int(open(total_path, "r", encoding="utf-8").read().strip())
            usd = int(open(used_path, "r", encoding="utf-8").read().strip())
            if best_total is None or tot > best_total:
                best_total = tot
                best_used = usd / (1024.0 * 1024.0)
        except OSError:
            continue
    return best_used


def _save_raw_log(raw_text: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"cmd_{ts}_{os.getpid()}.log"
    log_path.write_text(raw_text, encoding="utf-8", errors="replace")
    # Prune oldest logs to keep /tmp clean
    try:
        files = sorted(LOG_DIR.glob("cmd_*.log"), key=lambda p: p.stat().st_mtime)
        for old in files[:-MAX_KEPT_LOGS]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    return log_path


def _try_local_distill(
    cmd: str,
    returncode: int,
    raw_text: str,
    *,
    auto_start: bool = True,
) -> Optional[Tuple[str, float, int]]:
    # Check if daemon is already running; if not, only auto-start when GPU is free
    daemon_up = False
    try:
        with urllib.request.urlopen(SERVER_URL.rstrip("/") + "/health", timeout=3.0) as r:
            daemon_up = r.status == 200
    except Exception:
        daemon_up = False

    if not daemon_up:
        if not auto_start:
            return None
        vram_used = _sysfs_vram_used_mb()
        if vram_used is not None and vram_used > EXTERNAL_VRAM_GUARD_MB:
            return None
        # Auto-start via shared helper in prime_quant_mcp
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            import prime_quant_mcp
            prime_quant_mcp.ensure_daemon_running(wait_sec=10.0)
        except Exception:
            return None

    trimmed = raw_text
    if len(trimmed) > 180000:
        trimmed = (
            trimmed[:35000]
            + f"\n\n... [{len(trimmed) - 155000:,} middle chars omitted] ...\n\n"
            + trimmed[-120000:]
        )

    system = (
        "You are an ultra-concise terminal output compressor for a coding agent. "
        "Extract ONLY: (1) pass/fail status & key counts/metrics, (2) root cause & exact error messages, "
        "(3) exact file:line locations from tracebacks or compiler diagnostics, and (4) any critical warnings. "
        "Keep under 220 words. Never fabricate lines."
    )
    prompt = f"COMMAND: {cmd}\nEXIT CODE: {returncode}\n\nRAW OUTPUT:\n{trimmed}"
    body = json.dumps(
        {
            "system": system,
            "prompt": prompt,
            "max_output_tokens": 384,
            "reasoning_effort": "minimal",
            "temperature": 0.0,
            "repeat_penalty": 1.05,
            "max_thinking_tokens": 160,
            "min_answer_tokens": 192,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        SERVER_URL.rstrip("/") + "/distill",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90.0) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            ans = str(data.get("answer") or "").strip()
            if not ans:
                return None
            return ans, float(data.get("tok_s", 0.0)), int(data.get("cloud_tokens_saved_est", 0))
    except Exception:
        return None


def _deterministic_fallback(lines: List[str]) -> str:
    head = lines[:15]
    err_hits: List[str] = []
    for idx, ln in enumerate(lines[15:-20], start=16):
        if ERROR_LINE_RE.search(ln):
            err_hits.append(f"L{idx}: {ln}")
            if len(err_hits) >= 25:
                break
    parts = ["--- HEAD (first 15 lines) ---", "\n".join(head)]
    if err_hits:
        parts.append("--- MATCHED ERROR/WARNING LINES ---")
        parts.append("\n".join(err_hits))
    return "\n".join(parts)


def _open_live_log() -> Tuple[Path, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"cmd_{ts}_{os.getpid()}.log"
    try:
        files = sorted(LOG_DIR.glob("cmd_*.log"), key=lambda p: p.stat().st_mtime)
        for old in files[: max(0, len(files) - MAX_KEPT_LOGS + 1)]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    fp = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    return log_path, fp


def run_wrapped_command(
    cmd: str,
    *,
    max_lines: int = 100,
    max_bytes: int = 8500,
    no_gpu_distill: bool = False,
    auto_start: bool = True,
) -> int:
    log_path, live_fp = _open_live_log()
    chunks: List[str] = []
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            live_fp.write(line)
        proc.wait()
    finally:
        live_fp.close()

    raw = "".join(chunks)
    lines = raw.splitlines()
    raw_bytes = len(raw.encode("utf-8", errors="replace"))

    if len(lines) <= max_lines and raw_bytes <= max_bytes:
        log_path.unlink(missing_ok=True)
        if raw:
            sys.stdout.write(raw)
            if not raw.endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.flush()
        return proc.returncode

    tail_str = "\n".join(lines[-15:])

    distilled = None
    if not no_gpu_distill:
        distilled = _try_local_distill(cmd, proc.returncode, raw, auto_start=auto_start)

    out_parts = [
        f"[PRIME-Quant Log Guard | exit={proc.returncode} | raw={len(lines):,} lines / {raw_bytes:,} bytes | full log: {log_path}]"
    ]
    if distilled is not None:
        summary, tok_s, saved_est = distilled
        out_parts.append(f"=== LOCAL INKLING-2 DISTILL ({tok_s:.1f} tok/s | est. ~{saved_est:,} cloud toks saved) ===")
        out_parts.append(summary)
    else:
        out_parts.append("=== DETERMINISTIC CONDENSED VIEW (local GPU busy/offline) ===")
        out_parts.append(_deterministic_fallback(lines))

    out_parts.append("=== LAST 15 LINES (verbatim) ===")
    out_parts.append(tail_str)
    sys.stdout.write("\n".join(out_parts) + "\n")
    sys.stdout.flush()
    return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description="PRIME-Quant smart log-overflow wrapper")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--cmd-b64", type=str, help="Base64-encoded bash command to execute")
    grp.add_argument("--cmd", type=str, help="Raw bash command string to execute")
    ap.add_argument("--max-lines", type=int, default=int(os.environ.get("PRIME_QUANT_WRAP_MAX_LINES", "100")))
    ap.add_argument("--max-bytes", type=int, default=int(os.environ.get("PRIME_QUANT_WRAP_MAX_BYTES", "8500")))
    ap.add_argument("--no-gpu-distill", action="store_true")
    ap.add_argument("--no-autostart", action="store_true")
    args = ap.parse_args()

    cmd = base64.b64decode(args.cmd_b64).decode("utf-8") if args.cmd_b64 else args.cmd
    rc = run_wrapped_command(
        cmd,
        max_lines=args.max_lines,
        max_bytes=args.max_bytes,
        no_gpu_distill=args.no_gpu_distill,
        auto_start=not args.no_autostart,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
