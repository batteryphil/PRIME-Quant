#!/usr/bin/env python3
"""Audit-grade local Bob-Bench-Wide-style agentic coding harness for PRIME-Quant Inkling-2-Mini.

Drives an OpenAI-compatible `/v1/chat/completions` server (default http://127.0.0.1:8088/v1)
with native tool-calling (`read_file`, `write_file`, `edit_file`, `run_bash`), zero cloud help,
zero access to hidden grading checks, continuous sysfs VRAM sampling, and full JSON transcripts.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from suite_tasks import ALL_TASKS, TASK_BY_ID  # noqa: E402

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace (relative path).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file inside the workspace (relative path).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring inside an existing file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command inside the workspace (15s timeout).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent working inside a small project workspace.\n"
    "Use the provided tools (`read_file`, `write_file`, `edit_file`, `run_bash`) to inspect the files, "
    "implement the complete solution cleanly, and verify it with `run_bash` (e.g. `python3 test_smoke.py` "
    "or writing quick edge-case checks, and `make clean && make && ./test_rle` for C tasks).\n"
    "When all requirements are implemented and verified, give a brief final summary without calling more tools."
)

SMART_HARNESS_SYSTEM_PROMPT = (
    "You are an expert software engineer. You will be given a task description and all starter workspace files.\n"
    "Implement the complete, bug-free solution covering all requirements and edge cases.\n"
    "Output EVERY created or modified file in FULL (no patches, diffs, or omissions) using this exact format:\n\n"
    "### FILE: relative/path/to/file.ext\n"
    "```lang\n"
    "<complete file contents>\n"
    "```\n\n"
    "Do not modify Makefile or test_smoke.py unless explicitly asked."
)


def _guess_lang(rel_path: str) -> str:
    suf = Path(rel_path).suffix.lower()
    return {
        ".py": "python",
        ".c": "c",
        ".h": "c",
        ".js": "javascript",
        ".ts": "typescript",
        ".json": "json",
        ".md": "markdown",
    }.get(suf, "")


_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:#{1,6}[ \t]+|\*{0,2})FILE:[ \t]*`?([^\n`*]+?)`?\*{0,2}[ \t]*\n"
    r"[ \t]*```[A-Za-z0-9_+-]*[ \t]*\n(.*?)\n[ \t]*```",
    re.DOTALL | re.IGNORECASE,
)

_FENCE_ONLY_RE = re.compile(
    r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)\n[ \t]*```",
    re.DOTALL,
)


def _normalize_rel_path(raw: str) -> str:
    p = raw.strip().strip("`").strip("\"'").strip()
    if p.startswith("./"):
        p = p[2:]
    return p


def _parse_file_blocks(text: str, valid_files: list[str]) -> list[tuple[str, str]]:
    """Extract (relative_path, content) pairs from model output, deduped keeping last."""
    found: dict[str, str] = {}
    valid_set = set(valid_files)
    by_base = {Path(f).name: f for f in valid_files}

    saw_explicit_header = False
    for m in _FILE_BLOCK_RE.finditer(text or ""):
        saw_explicit_header = True
        rel = _normalize_rel_path(m.group(1))
        if not rel or ".." in Path(rel).parts:
            continue
        found[rel] = m.group(2)

    if not found and not saw_explicit_header:
        # Fallback: fenced code block whose first line names a starter file (e.g. `# foo.py` or `// rle.c`)
        for m in _FENCE_ONLY_RE.finditer(text or ""):
            lang = (m.group(1) or "").strip().lower()
            body = m.group(2)
            lines = body.splitlines()
            if not lines:
                continue
            first = lines[0].strip()
            rel = ""
            cm = re.match(r"^(?:#|//|/\*)\s*(?:file:\s*)?([^\s*]+)\s*(?:\*/)?$", first, re.IGNORECASE)
            if cm:
                cand = _normalize_rel_path(cm.group(1))
                if cand in valid_set:
                    rel = cand
                elif Path(cand).name in by_base:
                    rel = by_base[Path(cand).name]
            if rel:
                found[rel] = body
            elif len(valid_files) == 1 and lang in ("python", "py", "c"):
                found[valid_files[0]] = body

    return list(found.items())


def _run_public_smoke(workdir: Path) -> tuple[bool, str]:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(workdir)

    outputs: list[str] = []
    ok = True

    def _run_cmd(cmd: str) -> tuple[int, str]:
        try:
            res = subprocess.run(
                ["bash", "-c", cmd],
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            out = (res.stdout + ("\nSTDERR:\n" + res.stderr if res.stderr else "")).strip()
            if len(out) > 4000:
                out = out[:2000] + "\n...[truncated]...\n" + out[-1800:]
            return res.returncode, out
        except subprocess.TimeoutExpired:
            return 124, "ERROR: smoke command timed out after 15s"

    if (workdir / "Makefile").exists():
        rc, out = _run_cmd("make clean && make && ./test_rle")
        outputs.append(f"$ make clean && make && ./test_rle\nEXIT {rc}\n{out}")
        ok = (rc == 0)
    else:
        py_files = sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*.py"))
        if py_files:
            quoted = " ".join(f"'{f}'" for f in py_files)
            rc, out = _run_cmd(f"python3 -m py_compile {quoted}")
            if rc != 0:
                ok = False
                outputs.append(f"$ python3 -m py_compile {quoted}\nEXIT {rc}\n{out}")
        if ok and (workdir / "test_smoke.py").exists():
            rc, out = _run_cmd("python3 test_smoke.py")
            outputs.append(f"$ python3 test_smoke.py\nEXIT {rc}\n{out}")
            ok = (rc == 0)
        elif ok:
            outputs.append("py_compile OK (no test_smoke.py)")

    return ok, "\n\n".join(outputs).strip()


class VRAMMonitor:
    def __init__(self, interval_sec: float = 2.0) -> None:
        self.interval_sec = interval_sec
        self.peak_bytes = 0
        self.samples_mb: list[float] = []
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self._paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))

    def _read_bytes(self) -> int:
        best = 0
        for p in self._paths:
            try:
                val = int(Path(p).read_text().strip())
                if val > best:
                    best = val
            except Exception:
                pass
        return best

    def _loop(self) -> None:
        while not self._stop.is_set():
            b = self._read_bytes()
            if b > self.peak_bytes:
                self.peak_bytes = b
            self.samples_mb.append(round(b / (1024.0 * 1024.0), 1))
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        b = self._read_bytes()
        self.peak_bytes = max(self.peak_bytes, b)
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=3.0)
        return {
            "peak_vram_mib": round(self.peak_bytes / (1024.0 * 1024.0), 1),
            "sample_count": len(self.samples_mb),
            "max_sample_mib": max(self.samples_mb) if self.samples_mb else 0.0,
        }


def _safe_resolve(workdir: Path, rel_path: str) -> Path:
    root = workdir.resolve()
    cand = (root / rel_path.lstrip("/")).resolve()
    if root != cand and root not in cand.parents:
        raise ValueError(f"path escapes workspace: {rel_path}")
    return cand


def _exec_tool(workdir: Path, name: str, args: dict[str, Any]) -> str:
    try:
        if name == "read_file":
            p = _safe_resolve(workdir, str(args.get("path", "")))
            if not p.exists():
                return f"ERROR: file not found: {args.get('path')}"
            txt = p.read_text(encoding="utf-8", errors="replace")
            return txt[:12000]
        if name == "write_file":
            p = _safe_resolve(workdir, str(args.get("path", "")))
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            p.write_text(content, encoding="utf-8")
            return f"OK: wrote {len(content)} chars to {args.get('path')}"
        if name == "edit_file":
            p = _safe_resolve(workdir, str(args.get("path", "")))
            if not p.exists():
                return f"ERROR: file not found: {args.get('path')}"
            old_t = str(args.get("old_text", ""))
            new_t = str(args.get("new_text", ""))
            txt = p.read_text(encoding="utf-8")
            if old_t not in txt:
                return f"ERROR: old_text not found in {args.get('path')}"
            cnt = txt.count(old_t)
            p.write_text(txt.replace(old_t, new_t, 1), encoding="utf-8")
            return f"OK: replaced 1/{cnt} occurrence in {args.get('path')}"
        if name == "run_bash":
            cmd = str(args.get("command", ""))
            env = dict(os.environ)
            env["HIP_VISIBLE_DEVICES"] = ""
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = str(workdir)
            res = subprocess.run(
                ["bash", "-c", cmd],
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            out = (res.stdout + ("\nSTDERR:\n" + res.stderr if res.stderr else "")).strip()
            if len(out) > 8000:
                out = out[:4000] + "\n...[truncated]...\n" + out[-3800:]
            return f"EXIT {res.returncode}\n{out}"
        return f"ERROR: unknown tool {name}"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 15s"
    except Exception as exc:
        return f"ERROR: {exc}"


def _chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_task(task: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"bbw_{task['id']}_") as td:
        wd = Path(td)
        task["setup"](wd)
        file_list = sorted(str(p.relative_to(wd)) for p in wd.rglob("*") if p.is_file())

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task: {task['title']}\n"
                    f"Workspace files: {', '.join(file_list)}\n\n"
                    f"{task['prompt']}"
                ),
            },
        ]

        t0 = time.perf_counter()
        timed_out = False
        error_msg: str | None = None
        turns = 0
        tool_calls_total = 0
        json_parse_errors = 0
        prompt_tokens = 0
        completion_tokens = 0
        gen_time_sec = 0.0
        qa_gate_triggered = False

        while turns < args.max_turns:
            elapsed = time.perf_counter() - t0
            remaining = args.task_timeout - elapsed
            if remaining <= 2.0:
                timed_out = True
                break
            turns += 1
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
                "max_thinking_tokens": args.max_thinking_tokens,
                "smart_mode": args.smart_mode,
                "stream": False,
            }
            req_t0 = time.perf_counter()
            try:
                resp = _chat_completion(args.base_url, args.api_key, payload, timeout_sec=max(10.0, remaining))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if "timed out" in str(exc).lower() or (time.perf_counter() - t0) >= args.task_timeout - 1.0:
                    timed_out = True
                else:
                    error_msg = f"HTTP error: {exc}"
                break
            req_dt = time.perf_counter() - req_t0
            gen_time_sec += req_dt

            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)

            choice = resp["choices"][0]
            msg = choice["message"]
            tcs = msg.get("tool_calls") or []
            assistant_rec: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            if msg.get("reasoning_content"):
                assistant_rec["reasoning_content"] = msg["reasoning_content"]
            if tcs:
                assistant_rec["tool_calls"] = tcs
            messages.append(assistant_rec)

            if not tcs:
                if args.mode == "smart_qa_tools" and (not qa_gate_triggered):
                    rem_after = args.task_timeout - (time.perf_counter() - t0)
                    if rem_after > 25.0 and turns < args.max_turns:
                        qa_gate_triggered = True
                        if (wd / "Makefile").exists():
                            qa_prompt = (
                                "Now switch roles to a strict adversarial QA engineer using ONLY the public task requirements above.\n"
                                "Write and run a quick extra C edge-case test (without breaking `rle.h` or `Makefile`), checking "
                                "boundary lengths, empty inputs, binary bytes (0x00, 0xFF), worst-case non-repeating runs, and "
                                "exact buffer capacity under `make clean && make && ./test_rle` (ASan/UBSan). Fix any bugs you "
                                "find in `rle.c`, re-run `make clean && make && ./test_rle`, remove any temporary test files you "
                                "created, and give a brief final summary."
                            )
                        else:
                            qa_prompt = (
                                "Now switch roles to a strict adversarial QA engineer using ONLY the public task requirements above.\n"
                                "Write a thorough temporary edge-case test script `_qa_check.py` using `write_file` and run it with "
                                "`run_bash` (`python3 _qa_check.py`). Probe subtle boundaries, empty/zero/invalid inputs, error handling, "
                                "mutation/aliasing, ordering, and every requirement in the prompt. If any test fails, fix the root cause "
                                "in the workspace source files and re-run `python3 _qa_check.py` (and `test_smoke.py` if present) until green. "
                                "Finally remove `_qa_check.py` and give a brief final summary."
                            )
                        messages.append({"role": "user", "content": qa_prompt})
                        continue
                break

            for tc in tcs:
                tool_calls_total += 1
                fn = tc.get("function") or {}
                tname = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception as exc:
                    json_parse_errors += 1
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id", f"call_{tool_calls_total}")),
                        "name": tname,
                        "content": f"ERROR: invalid JSON arguments ({exc}); raw={str(raw_args)[:200]}",
                    })
                    continue
                result_txt = _exec_tool(wd, tname, targs)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id", f"call_{tool_calls_total}")),
                    "name": tname,
                    "content": result_txt,
                })

        qa_tmp = wd / "_qa_check.py"
        if qa_tmp.exists():
            try:
                qa_tmp.unlink()
            except OSError:
                pass
        wall_sec = time.perf_counter() - t0
        passed, total, details = task["grade"](wd)
        raw_score = passed
        final_score = max(0, passed - (5 if timed_out else 0))

        return {
            "id": task["id"],
            "title": task["title"],
            "mode": args.mode,
            "qa_gate_triggered": qa_gate_triggered,
            "raw_score": raw_score,
            "final_score": final_score,
            "max_score": total,
            "timed_out": timed_out,
            "error": error_msg,
            "wall_sec": round(wall_sec, 2),
            "gen_time_sec": round(gen_time_sec, 2),
            "turns": turns,
            "tool_calls": tool_calls_total,
            "json_parse_errors": json_parse_errors,
            "parsed_file_blocks": 0,
            "parse_failed": False,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "eff_tps": round(completion_tokens / max(gen_time_sec, 1e-6), 2),
            "grading_details": details,
            "transcript": messages,
        }


def run_task_smol_swarm(task: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Run a workspace task through 4 decentralized Inkling-SmolSwarm peer agents on a shared board."""
    pipelines_dir = HERE.parent.parent / "pipelines"
    if str(pipelines_dir) not in sys.path:
        sys.path.insert(0, str(pipelines_dir))
    from inkling_swarm import SmolSwarmRunner, append_trace_jsonl, build_agent_specs  # noqa: E402

    with tempfile.TemporaryDirectory(prefix=f"bbw_swarm_{task['id']}_") as td:
        wd = Path(td)
        task["setup"](wd)
        file_list = sorted(str(p.relative_to(wd)) for p in wd.rglob("*") if p.is_file())
        task_prompt = (
            f"Task: {task['title']}\n"
            f"Workspace files: {', '.join(file_list)}\n\n"
            f"{task['prompt']}"
        )

        def _exec_cb(name: str, tool_args: dict[str, Any]) -> str:
            return _exec_tool(wd, name, tool_args)

        agents = build_agent_specs(args.swarm_agents, args.agent_temps)
        runner = SmolSwarmRunner(
            domain="workspace",
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_thinking_tokens=args.max_thinking_tokens,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            smart_mode=args.smart_mode,
            task_timeout=args.task_timeout,
            max_rounds=args.swarm_max_rounds,
            agents=agents,
            exec_workspace_tool=_exec_cb,
            chat_fn=_chat_completion,
            workdir=wd,
        )
        sw = runner.run(task_prompt, task_meta={"id": task["id"], "title": task["title"]})

        # Clean up temporary swarm/qa test scripts before grading.
        for pat in ("_swarm_test*.py", "_qa_check.py"):
            for tmp_p in wd.glob(pat):
                try:
                    tmp_p.unlink()
                except OSError:
                    pass

        passed, total, details = task["grade"](wd)
        raw_score = passed
        final_score = max(0, passed - (5 if sw["timed_out"] else 0))

        if getattr(args, "swarm_trace_jsonl", ""):
            append_trace_jsonl(
                args.swarm_trace_jsonl,
                {
                    "source": args.arm_name,
                    "task_id": task["id"],
                    "title": task["title"],
                    "raw_score": raw_score,
                    "final_score": final_score,
                    "max_score": total,
                    "passed": raw_score == total,
                    "prompt": task_prompt,
                    **sw,
                },
            )

        return {
            "id": task["id"],
            "title": task["title"],
            "mode": args.mode,
            "qa_gate_triggered": False,
            "raw_score": raw_score,
            "final_score": final_score,
            "max_score": total,
            "timed_out": sw["timed_out"],
            "error": sw["error"],
            "wall_sec": sw["wall_sec"],
            "gen_time_sec": sw["gen_time_sec"],
            "turns": sw["total_turns"],
            "tool_calls": sw["tool_calls_total"],
            "json_parse_errors": sw["json_parse_errors"],
            "parsed_file_blocks": 0,
            "parse_failed": False,
            "prompt_tokens": sw["prompt_tokens"],
            "completion_tokens": sw["completion_tokens"],
            "eff_tps": round(sw["completion_tokens"] / max(sw["gen_time_sec"], 1e-6), 2),
            "swarm_rounds": sw["rounds"],
            "swarm_board_count": len(sw["board_messages"]),
            "swarm_completed": sw["completed"],
            "swarm_deadlock_nudges": sw["deadlock_nudges"],
            "grading_details": details,
            "transcript": {
                "board_messages": sw["board_messages"],
                "done_summaries": sw["done_summaries"],
                "agent_trajectories": sw["agent_trajectories"],
            },
        }


def run_task_smart_harness(task: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Run a task through InklingSmartEngine + InterleavedTIRRunner (no OpenAI `tools`)."""
    with tempfile.TemporaryDirectory(prefix=f"bbw_smart_{task['id']}_") as td:
        wd = Path(td)
        task["setup"](wd)
        file_list = sorted(str(p.relative_to(wd)) for p in wd.rglob("*") if p.is_file())
        file_sections = []
        for rel in file_list:
            body = (wd / rel).read_text(encoding="utf-8", errors="replace")
            lang = _guess_lang(rel)
            file_sections.append(f"### FILE: {rel}\n```{lang}\n{body}\n```")

        user_initial = (
            f"Task: {task['title']}\n"
            f"Workspace files: {', '.join(file_list)}\n\n"
            f"{task['prompt']}\n\n"
            f"## Starter Workspace Files\n\n"
            + "\n\n".join(file_sections)
            + "\n\nReturn EVERY created or modified file in FULL using `### FILE: <relative_path>` followed by a fenced code block."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SMART_HARNESS_SYSTEM_PROMPT},
            {"role": "user", "content": user_initial},
        ]

        t0 = time.perf_counter()
        timed_out = False
        error_msg: str | None = None
        turns = 0
        max_attempts = 1 + max(0, int(args.smart_repair_turns))
        prompt_tokens = 0
        completion_tokens = 0
        gen_time_sec = 0.0
        total_parsed_blocks = 0
        written_files: set[str] = set()
        smoke_history: list[dict[str, Any]] = []
        smart_meta_list: list[dict[str, Any]] = []

        while turns < max_attempts:
            elapsed = time.perf_counter() - t0
            remaining = args.task_timeout - elapsed
            if remaining <= 4.0:
                timed_out = True
                break
            turns += 1
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
                "max_thinking_tokens": args.max_thinking_tokens,
                "smart_mode": args.smart_mode,
                "stream": False,
            }
            req_t0 = time.perf_counter()
            try:
                resp = _chat_completion(args.base_url, args.api_key, payload, timeout_sec=max(10.0, remaining))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if "timed out" in str(exc).lower() or (time.perf_counter() - t0) >= args.task_timeout - 1.0:
                    timed_out = True
                else:
                    error_msg = f"HTTP error: {exc}"
                break
            req_dt = time.perf_counter() - req_t0
            gen_time_sec += req_dt

            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            if resp.get("prime_quant"):
                smart_meta_list.append(resp["prime_quant"])

            choice = resp["choices"][0]
            msg = choice["message"]
            content = str(msg.get("content") or "")
            assistant_rec: dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("reasoning_content"):
                assistant_rec["reasoning_content"] = msg["reasoning_content"]
            messages.append(assistant_rec)

            blocks = _parse_file_blocks(content, file_list)
            total_parsed_blocks += len(blocks)
            if not blocks:
                smoke_history.append({"turn": turns, "parsed_files": [], "smoke_ok": False, "output": "NO_FILE_BLOCKS_PARSED"})
                if turns < max_attempts and (args.task_timeout - (time.perf_counter() - t0)) > 8.0:
                    messages.append({
                        "role": "user",
                        "content": (
                            "Could not parse any files from your response. Please output every created or modified file "
                            "in FULL using this exact format:\n\n"
                            "### FILE: relative/path.py\n```python\n<full contents>\n```"
                        ),
                    })
                continue

            turn_written: list[str] = []
            for rel, body in blocks:
                try:
                    dst = _safe_resolve(wd, rel)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(body.rstrip("\n") + "\n", encoding="utf-8")
                    written_files.add(rel)
                    turn_written.append(rel)
                except Exception as exc:
                    turn_written.append(f"ERROR({rel}): {exc}")

            smoke_ok, smoke_out = _run_public_smoke(wd)
            smoke_history.append({
                "turn": turns,
                "parsed_files": turn_written,
                "smoke_ok": smoke_ok,
                "output": smoke_out,
            })
            if smoke_ok:
                break

            if turns < max_attempts and (args.task_timeout - (time.perf_counter() - t0)) > 8.0:
                messages.append({
                    "role": "user",
                    "content": (
                        "Public smoke check FAILED:\n\n"
                        f"```\n{smoke_out}\n```\n\n"
                        "Fix the issue and output the complete updated file(s) using `### FILE: <relative_path>` fenced blocks."
                    ),
                })

        wall_sec = time.perf_counter() - t0
        passed, total, details = task["grade"](wd)
        raw_score = passed
        final_score = max(0, passed - (5 if timed_out else 0))
        parse_failed = (len(written_files) == 0)

        return {
            "id": task["id"],
            "title": task["title"],
            "mode": "smart_harness",
            "raw_score": raw_score,
            "final_score": final_score,
            "max_score": total,
            "timed_out": timed_out,
            "error": error_msg,
            "wall_sec": round(wall_sec, 2),
            "gen_time_sec": round(gen_time_sec, 2),
            "turns": turns,
            "tool_calls": 0,
            "json_parse_errors": 0,
            "parsed_file_blocks": total_parsed_blocks,
            "files_written": sorted(written_files),
            "parse_failed": parse_failed,
            "smoke_history": smoke_history,
            "prime_quant_meta": smart_meta_list,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "eff_tps": round(completion_tokens / max(gen_time_sec, 1e-6), 2),
            "grading_details": details,
            "transcript": messages,
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm-name", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    p.add_argument("--api-key", default="local")
    p.add_argument("--model", default="prime-quant/inkling-2-mini")
    p.add_argument("--reasoning-effort", default="minimal")
    p.add_argument("--max-thinking-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--mode", choices=("tools", "smart_harness", "smart_qa_tools", "smol_swarm"), default="tools")
    p.add_argument("--smart-mode", default="off")
    p.add_argument("--smart-repair-turns", type=int, default=3)
    p.add_argument("--task-timeout", type=float, default=180.0)
    p.add_argument("--max-turns", type=int, default=24)
    p.add_argument("--swarm-agents", type=int, default=4)
    p.add_argument("--agent-temps", default="0.0,0.2,0.3,0.0")
    p.add_argument("--swarm-max-rounds", type=int, default=6)
    p.add_argument("--swarm-trace-jsonl", default="")
    p.add_argument("--tasks", default="", help="Comma-separated task IDs (empty = all 16)")
    p.add_argument("--out-root", type=Path, default=Path("/data/prime_quant_models/benchmarks/bbw_local_results"))
    args = p.parse_args()

    if args.tasks.strip():
        selected = [TASK_BY_ID[x.strip()] for x in args.tasks.split(",") if x.strip()]
    else:
        selected = ALL_TASKS

    arm_dir = args.out_root / args.arm_name
    tr_dir = arm_dir / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)

    vmon = VRAMMonitor(interval_sec=2.0)
    vmon.start()
    t_suite = time.perf_counter()
    results = []

    print(f"=== BBW-Local Arm: {args.arm_name} ({len(selected)} tasks) ===", flush=True)
    print(f"    mode={args.mode} model={args.model} effort={args.reasoning_effort} temp={args.temperature} "
          f"top_p={args.top_p} top_k={args.top_k} smart_mode={args.smart_mode} timeout={args.task_timeout}s", flush=True)

    for task in selected:
        if args.mode == "smart_harness":
            r = run_task_smart_harness(task, args)
        elif args.mode == "smol_swarm":
            r = run_task_smol_swarm(task, args)
        else:
            r = run_task(task, args)
        (tr_dir / f"{task['id']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        r_short = {k: v for k, v in r.items() if k != "transcript"}
        results.append(r_short)
        to_tag = " [TIMEOUT -5]" if r["timed_out"] else ""
        extra = f"files={len(r.get('files_written', []))}{' [PARSE_FAIL]' if r.get('parse_failed') else ''}" if args.mode == "smart_harness" else f"tools={r['tool_calls']:2d}"
        print(f"  {task['id']:22s} | raw={r['raw_score']:2d}/{r['max_score']} final={r['final_score']:2d}/{r['max_score']}{to_tag} | "
              f"t={r['wall_sec']:5.1f}s turns={r['turns']:2d} {extra} tok={r['completion_tokens']:4d} ({r['eff_tps']:5.1f} tok/s)", flush=True)

    suite_sec = time.perf_counter() - t_suite
    vram_info = vmon.stop()
    tot_max = sum(r["max_score"] for r in results)
    tot_raw = sum(r["raw_score"] for r in results)
    tot_final = sum(r["final_score"] for r in results)
    tot_gen_s = sum(r["gen_time_sec"] for r in results)
    tot_comp = sum(r["completion_tokens"] for r in results)
    tot_prompt = sum(r["prompt_tokens"] for r in results)

    summary = {
        "arm_name": args.arm_name,
        "config": {
            "model": args.model,
            "base_url": args.base_url,
            "reasoning_effort": args.reasoning_effort,
            "max_thinking_tokens": args.max_thinking_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "max_tokens": args.max_tokens,
            "mode": args.mode,
            "smart_mode": args.smart_mode,
            "smart_repair_turns": args.smart_repair_turns,
            "task_timeout_sec": args.task_timeout,
            "max_turns": args.max_turns,
        },
        "task_count": len(results),
        "raw_score_pct": round(100.0 * tot_raw / max(tot_max, 1), 2),
        "final_score_pct": round(100.0 * tot_final / max(tot_max, 1), 2),
        "raw_points": tot_raw,
        "final_points": tot_final,
        "max_points": tot_max,
        "full_10_of_10": sum(1 for r in results if r["final_score"] == r["max_score"]),
        "zero_scores": sum(1 for r in results if r["final_score"] == 0),
        "timeouts": sum(1 for r in results if r["timed_out"]),
        "json_parse_errors": sum(r["json_parse_errors"] for r in results),
        "parse_failures": sum(1 for r in results if r.get("parse_failed")),
        "wall_sec": round(suite_sec, 2),
        "wall_min": round(suite_sec / 60.0, 2),
        "prompt_tokens": tot_prompt,
        "completion_tokens": tot_comp,
        "eff_gen_tps": round(tot_comp / max(tot_gen_s, 1e-6), 2),
        "vram": vram_info,
        "tasks": results,
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE {args.arm_name} | final={summary['final_score_pct']:.2f}% (raw={summary['raw_score_pct']:.2f}%) | "
          f"full={summary['full_10_of_10']}/{len(results)} to={summary['timeouts']} zero={summary['zero_scores']} | "
          f"wall={summary['wall_min']:.2f}m | eff_tps={summary['eff_gen_tps']:.1f} | peak_vram={vram_info['peak_vram_mib']:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
