#!/usr/bin/env python3
"""Inkling-SmolSwarm: 1-copy Inkling-2-Mini x 4-agent shared-board collaboration engine.

Inspired by HuggingFace's SmolSwarm (`post` / `read` / `wait` + execution sandbox), adapted
for a single loaded PRIME-Quant Inkling-2-Mini (`p3_loop12` + KAN 0.75) instance running on
a 16 GB GPU via OpenAI-compatible `/v1/chat/completions` (sequential round-robin scheduling,
0 MB extra weight VRAM).

Also exports structured JSONL team traces ready for Stage-2 self-distillation SFT.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VALID_BOARD_KINDS = ("plan", "claim", "finding", "patch", "verify", "done", "system", "update")
MAX_BOARD_MSG_CHARS = 1200
SHARED_PREFIX_MARKER = "\n\n--- AGENT ROLE ---\n"


@dataclasses.dataclass
class BoardMessage:
    id: int
    ts: float
    round_idx: int
    agent_id: str
    role: str
    kind: str
    text: str

    def format_line(self) -> str:
        return f"[#{self.id} | R{self.round_idx} | {self.agent_id} ({self.role}) | {self.kind}] {self.text}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class MessageBoard:
    """Shared in-memory message board for decentralized peer coordination (0 MB VRAM)."""

    def __init__(self, max_msg_chars: int = MAX_BOARD_MSG_CHARS) -> None:
        self._lock = threading.Lock()
        self._max_msg_chars = max_msg_chars
        self._messages: list[BoardMessage] = []
        self._last_read_id: dict[str, int] = {}
        self._waiting: dict[str, bool] = {}

    def register_agent(self, agent_id: str) -> None:
        with self._lock:
            self._last_read_id.setdefault(agent_id, 0)
            self._waiting.setdefault(agent_id, False)

    def set_waiting(self, agent_id: str, waiting: bool) -> None:
        with self._lock:
            self._waiting[agent_id] = waiting

    def is_waiting(self, agent_id: str) -> bool:
        with self._lock:
            return self._waiting.get(agent_id, False)

    def post(
        self,
        agent_id: str,
        role: str,
        text: str,
        kind: str = "update",
        round_idx: int = 0,
    ) -> str:
        clean = str(text or "").strip()
        if not clean:
            return "ERROR: board_post text must not be empty."
        if len(clean) > self._max_msg_chars:
            clean = clean[: self._max_msg_chars - 16].rstrip() + " ...[truncated]"
        k = str(kind or "update").strip().lower()
        if k not in VALID_BOARD_KINDS:
            k = "update"
        with self._lock:
            msg_id = len(self._messages) + 1
            msg = BoardMessage(
                id=msg_id,
                ts=round(time.time(), 3),
                round_idx=int(round_idx),
                agent_id=agent_id,
                role=role,
                kind=k,
                text=clean,
            )
            self._messages.append(msg)
            self._last_read_id[agent_id] = msg_id
            self._waiting[agent_id] = False
            for other_id in list(self._waiting.keys()):
                if other_id != agent_id:
                    self._waiting[other_id] = False
        return f"Posted board message #{msg_id}."

    def read(self, agent_id: str, unread_only: bool = True, max_chars: int = 4000) -> str:
        with self._lock:
            cursor = self._last_read_id.get(agent_id, 0)
            if unread_only:
                selected = [m for m in self._messages if m.id > cursor]
            else:
                selected = list(self._messages)
            if self._messages:
                self._last_read_id[agent_id] = self._messages[-1].id
            if not selected:
                return "No unread messages on the board." if unread_only else "Board is empty."
            lines = [m.format_line() for m in selected]
        out = "\n".join(lines)
        if len(out) > max_chars:
            out = "...[older messages truncated]\n" + out[-(max_chars - 32) :]
        return out

    def unread_count(self, agent_id: str) -> int:
        with self._lock:
            cursor = self._last_read_id.get(agent_id, 0)
            return sum(1 for m in self._messages if m.id > cursor)

    def unread_digest(self, agent_id: str, max_chars: int = 1800) -> str:
        with self._lock:
            cursor = self._last_read_id.get(agent_id, 0)
            selected = [m for m in self._messages if m.id > cursor]
            if not selected:
                return ""
            self._last_read_id[agent_id] = self._messages[-1].id
            lines = [m.format_line() for m in selected]
        out = "\n".join(lines)
        if len(out) > max_chars:
            out = "...[older unread truncated]\n" + out[-(max_chars - 32) :]
        return out

    def last_messages(self, n: int = 6) -> list[BoardMessage]:
        with self._lock:
            return list(self._messages[-n:])

    def to_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [m.to_dict() for m in self._messages]


def python_exec(
    code: str,
    workdir: Path | str | None = None,
    timeout_sec: float = 10.0,
) -> str:
    """Execute Python code in an isolated CPU-only subprocess."""
    src = str(code or "")
    if not src.strip():
        return "ERROR: python_exec code must not be empty."
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cwd = str(workdir) if workdir is not None else None
    if cwd is not None:
        env["PYTHONPATH"] = cwd
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", src],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        parts = []
        if proc.stdout:
            parts.append(proc.stdout.rstrip())
        if proc.stderr:
            parts.append("STDERR:\n" + proc.stderr.rstrip())
        out = "\n".join(parts).strip()
        if len(out) > 4000:
            out = out[:2000] + "\n...[truncated]...\n" + out[-1800:]
        return f"EXIT {proc.returncode}\n{out}" if out else f"EXIT {proc.returncode}"
    except subprocess.TimeoutExpired:
        return f"ERROR: python_exec timed out after {timeout_sec:.1f}s"
    except Exception as exc:
        return f"ERROR: {exc}"


def make_workspace_executor(
    workdir: Path | str,
    *,
    bash_timeout_sec: float = 30.0,
    max_output_chars: int = 12000,
) -> Callable[[str, dict[str, Any]], str]:
    """Build a path-jailed workspace tool executor for `read_file`/`write_file`/`edit_file`/`run_bash`."""
    root = Path(workdir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Workspace directory does not exist: {root}")

    def _safe_path(raw_path: str) -> Path:
        p = Path(str(raw_path or "").strip())
        cand = (root / p).resolve() if not p.is_absolute() else p.resolve()
        try:
            cand.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes workspace root ({root}): {raw_path}") from exc
        return cand

    def _trunc(text: str) -> str:
        if len(text) <= max_output_chars:
            return text
        return text[: max_output_chars - 24].rstrip() + "\n...[output truncated]"

    def _exec(tool_name: str, args: dict[str, Any]) -> str:
        try:
            if tool_name == "read_file":
                target = _safe_path(str(args.get("path", "")))
                if not target.exists():
                    return f"ERROR: file not found: {args.get('path')}"
                if target.is_dir():
                    entries = sorted(x.name + ("/" if x.is_dir() else "") for x in target.iterdir())
                    return "\n".join(entries) or "(empty directory)"
                return _trunc(target.read_text(encoding="utf-8", errors="replace"))

            if tool_name == "write_file":
                target = _safe_path(str(args.get("path", "")))
                content = str(args.get("content", ""))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                rel = target.relative_to(root)
                return f"WROTE {rel} ({len(content)} chars)"

            if tool_name == "edit_file":
                target = _safe_path(str(args.get("path", "")))
                if not target.is_file():
                    return f"ERROR: file not found: {args.get('path')}"
                old_text = str(args.get("old_text", ""))
                new_text = str(args.get("new_text", ""))
                if not old_text:
                    return "ERROR: old_text must not be empty."
                text = target.read_text(encoding="utf-8", errors="replace")
                count = text.count(old_text)
                if count == 0:
                    return f"ERROR: old_text not found in {args.get('path')}"
                if count > 1:
                    return f"ERROR: old_text matched {count} times in {args.get('path')}; provide more context."
                target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
                rel = target.relative_to(root)
                return f"EDITED {rel} (1 replacement)"

            if tool_name == "run_bash":
                cmd = str(args.get("command", "")).strip()
                if not cmd:
                    return "ERROR: command must not be empty."
                env = os.environ.copy()
                env.setdefault("HIP_VISIBLE_DEVICES", "")
                env.setdefault("CUDA_VISIBLE_DEVICES", "")
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                proc = subprocess.run(
                    ["bash", "-lc", cmd],
                    cwd=str(root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=bash_timeout_sec,
                )
                out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
                out = _trunc(out.strip())
                return f"EXIT {proc.returncode}\n{out}" if out else f"EXIT {proc.returncode}"

            return f"ERROR: unknown workspace tool: {tool_name}"
        except subprocess.TimeoutExpired:
            return f"ERROR: run_bash timed out after {bash_timeout_sec:.1f}s"
        except Exception as exc:
            return f"ERROR: {exc}"

    return _exec


@dataclasses.dataclass
class AgentSpec:
    agent_id: str
    role: str
    temperature: float
    focus_workspace: str
    focus_reasoning: str


DEFAULT_SWARM_AGENTS: tuple[AgentSpec, ...] = (
    AgentSpec(
        agent_id="agent_1",
        role="architect",
        temperature=0.0,
        focus_workspace=(
            "You are `agent_1` (architect). Start by inspecting the workspace files (`read_file` / `run_bash`), "
            "then post a compact requirements checklist and clear subtask split for `builder_a`, `builder_b`, "
            "and `verifier` via `board_post` (`kind=\"plan\"`). On later rounds, integrate, fill gaps, or patch "
            "remaining issues instead of rewriting working code."
        ),
        focus_reasoning=(
            "You are `agent_1` (architect). Break the problem into a crisp plan and post it (`kind=\"plan\"`), "
            "then work out a direct solution and check it with `python_exec`. Keep board posts concise and factual."
        ),
    ),
    AgentSpec(
        agent_id="agent_2",
        role="builder_a",
        temperature=0.2,
        focus_workspace=(
            "You are `agent_2` (builder_a). Read the board first, claim the core module/part A (`kind=\"claim\"`), "
            "and implement it cleanly in concise edits (`write_file` / `edit_file`) — avoid giant single-shot dumps "
            "that risk truncation. Post what you implemented (`kind=\"patch\"`). Do not redo work already completed."
        ),
        focus_reasoning=(
            "You are `agent_2` (builder_a). Read the board, solve the problem using a clean direct method, "
            "verify your calculation or code with `python_exec`, and post your verified result (`kind=\"finding\"`)."
        ),
    ),
    AgentSpec(
        agent_id="agent_3",
        role="builder_b",
        temperature=0.3,
        focus_workspace=(
            "You are `agent_3` (builder_b). Read the board and workspace, claim the remaining components or subtle "
            "edge cases (`kind=\"claim\"`), implement/refine them cleanly, and run quick checks via `run_bash`. "
            "Post concise status and findings (`kind=\"patch\"` / `kind=\"finding\"`). Avoid redundant rewrites."
        ),
        focus_reasoning=(
            "You are `agent_3` (builder_b). Read the board and try an independent approach or stress-test edge "
            "cases with `python_exec`. Post any discrepancies or independent confirmation (`kind=\"finding\"`)."
        ),
    ),
    AgentSpec(
        agent_id="agent_4",
        role="verifier",
        temperature=0.0,
        focus_workspace=(
            "You are `agent_4` (verifier). Independently test the implementation against every public requirement "
            "by running existing smoke tests plus your own temporary `_swarm_test.py` (or C test checks for C tasks). "
            "If anything fails, post exact failing outputs (`kind=\"verify\"`) or fix small bugs directly. "
            "Remove temporary `_swarm_test*.py` files only when done, and call `board_done` ONLY after tests pass."
        ),
        focus_reasoning=(
            "You are `agent_4` (verifier). Read teammate findings on the board, independently verify every step and "
            "edge case with `python_exec`, resolve disagreements, and call `board_done` with the exact final answer "
            "ONLY after `python_exec` confirms it."
        ),
    ),
)


BOARD_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "board_post",
            "description": "Post a concise message to the shared team message board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["plan", "claim", "finding", "patch", "verify", "update"],
                    },
                    "text": {"type": "string"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "board_read",
            "description": "Read messages from the shared team board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "unread_only": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "board_wait",
            "description": "Yield your turn until a teammate posts a new update.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "board_done",
            "description": "Signal that your verification/solution is complete with a concise final answer or summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "final_answer": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]

WORKSPACE_TOOLS_SCHEMA: list[dict[str, Any]] = [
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
] + BOARD_TOOLS_SCHEMA

REASONING_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": "Execute Python code in an isolated CPU sandbox (10s timeout) to compute or verify.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
] + BOARD_TOOLS_SCHEMA

SOLO_REASONING_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": "Execute Python code in an isolated CPU sandbox (10s timeout) to compute or verify.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
]


def _default_chat_completion(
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


def parse_agent_temps(spec_str: str, n_agents: int) -> list[float]:
    parts = [p.strip() for p in str(spec_str or "").split(",") if p.strip()]
    if not parts:
        defaults = [a.temperature for a in DEFAULT_SWARM_AGENTS]
        return [defaults[i % len(defaults)] for i in range(n_agents)]
    vals = [float(p) for p in parts]
    return [vals[i % len(vals)] for i in range(n_agents)]


def build_agent_specs(n_agents: int = 4, agent_temps: str = "0.0,0.2,0.3,0.0") -> list[AgentSpec]:
    n = max(1, min(int(n_agents), len(DEFAULT_SWARM_AGENTS)))
    temps = parse_agent_temps(agent_temps, n)
    out: list[AgentSpec] = []
    for i in range(n):
        base = DEFAULT_SWARM_AGENTS[i]
        out.append(
            AgentSpec(
                agent_id=base.agent_id,
                role=base.role,
                temperature=temps[i],
                focus_workspace=base.focus_workspace,
                focus_reasoning=base.focus_reasoning,
            )
        )
    return out


def _normalize_answer_key(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    s_compact = re.sub(r"\s+", " ", s)
    return s_compact.lower()


def _extract_reasoning_answer(
    done_summaries: dict[str, dict[str, str]],
    board: MessageBoard,
    fallback_texts: list[str],
) -> str:
    # Prefer verifier's explicit final_answer / summary if present.
    for preferred in ("agent_4",):
        if preferred in done_summaries:
            fa = done_summaries[preferred].get("final_answer", "").strip()
            if fa:
                return fa
            sm = done_summaries[preferred].get("summary", "").strip()
            if sm:
                return sm
    # Majority vote across any done final_answers.
    votes: dict[str, tuple[int, str]] = {}
    for rec in done_summaries.values():
        fa = rec.get("final_answer", "").strip() or rec.get("summary", "").strip()
        key = _normalize_answer_key(fa)
        if not key:
            continue
        cnt, orig = votes.get(key, (0, fa))
        votes[key] = (cnt + 1, orig)
    if votes:
        return max(votes.values(), key=lambda x: x[0])[1]
    # Fallback to most recent finding/done/verify board message.
    for m in reversed(board.last_messages(20)):
        if m.kind in ("done", "verify", "finding") and m.text.strip():
            return m.text.strip()
    for txt in reversed(fallback_texts):
        if txt.strip():
            return txt.strip()
    return ""


def append_trace_jsonl(path: Path | str, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class SmolSwarmRunner:
    """Sequential round-robin 4-agent collaborative runner over a single OpenAI endpoint."""

    def __init__(
        self,
        *,
        domain: str = "workspace",
        base_url: str = "http://127.0.0.1:8088/v1",
        api_key: str = "local",
        model: str = "prime-quant/inkling-2-mini",
        reasoning_effort: str = "minimal",
        max_thinking_tokens: int = 1024,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        smart_mode: str = "off",
        task_timeout: float = 180.0,
        max_rounds: int = 6,
        max_tool_steps_per_turn: int = 4,
        agents: list[AgentSpec] | None = None,
        exec_workspace_tool: Callable[[str, dict[str, Any]], str] | None = None,
        chat_fn: Callable[[str, str, dict[str, Any], float], dict[str, Any]] | None = None,
        workdir: Path | str | None = None,
    ) -> None:
        if domain not in ("workspace", "reasoning"):
            raise ValueError(f"Unsupported domain: {domain!r}")
        if domain == "workspace" and exec_workspace_tool is None:
            raise ValueError("domain='workspace' requires exec_workspace_tool callback")
        self.domain = domain
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_thinking_tokens = max_thinking_tokens
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.smart_mode = smart_mode
        self.task_timeout = float(task_timeout)
        self.max_rounds = int(max_rounds)
        self.max_tool_steps_per_turn = int(max_tool_steps_per_turn)
        self.agents = list(agents) if agents is not None else build_agent_specs()
        self.exec_workspace_tool = exec_workspace_tool
        self.chat_fn = chat_fn or _default_chat_completion
        self.workdir = workdir

    def _shared_system_prompt(self) -> str:
        """Byte-identical system prompt across all 4 agents so KV prefix caching hits 100%."""
        if self.domain == "workspace":
            return (
                "You are part of a 4-agent decentralized software engineering swarm sharing ONE local workspace "
                "and ONE shared message board (no central orchestrator).\n"
                "Rules:\n"
                "- Coordinate concisely using `board_post`, `board_read`, `board_wait`, `board_done`.\n"
                "- Keep each `board_post` short (<120 words), concrete, and non-redundant.\n"
                "- Prefer clean modular `write_file` / `edit_file` calls; never dump huge essays.\n"
                "- Always create/update source files using `write_file` or `edit_file` (NEVER `cat`/heredoc via `run_bash` and NEVER dump raw source code into plain text replies). Reserve `run_bash` strictly for short test/build commands.\n"
                "- Use `board_wait` if teammates are actively building the piece you need.\n"
                "- Call `board_done` only once the solution is implemented AND verified."
            )
        return (
            "You are part of a 4-agent decentralized problem-solving swarm sharing ONE message board "
            "and a CPU Python sandbox (`python_exec`) with no central orchestrator.\n"
            "Rules:\n"
            "- Coordinate concisely using `board_post`, `board_read`, `board_wait`, `board_done`.\n"
            "- Keep each `board_post` short (<120 words), exact, and factual.\n"
            "- Always verify non-trivial calculations or code with `python_exec` before claiming done.\n"
            "- When calling `board_done`, put the exact final answer (number, literal, or ```python code block) "
            "in `final_answer`."
        )

    def _agent_role_suffix(self, agent: AgentSpec) -> str:
        return agent.focus_workspace if self.domain == "workspace" else agent.focus_reasoning

    def _tools_schema(self) -> list[dict[str, Any]]:
        return WORKSPACE_TOOLS_SCHEMA if self.domain == "workspace" else REASONING_TOOLS_SCHEMA

    def run(self, task_prompt: str, task_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        board = MessageBoard()
        agent_messages: dict[str, list[dict[str, Any]]] = {}
        shared_sys = self._shared_system_prompt()
        for ag in self.agents:
            board.register_agent(ag.agent_id)
            agent_messages[ag.agent_id] = [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"{task_prompt}{SHARED_PREFIX_MARKER}{self._agent_role_suffix(ag)}"},
            ]

        t0 = time.perf_counter()
        timed_out = False
        error_msg: str | None = None
        completed = False
        rounds_run = 0
        total_turns = 0
        tool_calls_total = 0
        json_parse_errors = 0
        prompt_tokens = 0
        completion_tokens = 0
        gen_time_sec = 0.0
        bash_pass_seen = False
        python_exec_seen: dict[str, bool] = {ag.agent_id: False for ag in self.agents}
        done_summaries: dict[str, dict[str, str]] = {}
        fallback_texts: list[str] = []
        deadlock_nudges = 0
        nudge_agent_id: str | None = None
        tools_schema = self._tools_schema()

        for round_idx in range(1, self.max_rounds + 1):
            if completed or timed_out or error_msg:
                break
            rounds_run = round_idx

            for ag in self.agents:
                if completed or timed_out or error_msg:
                    break
                if self.task_timeout > 0:
                    remaining = self.task_timeout - (time.perf_counter() - t0)
                    if remaining <= 3.0:
                        timed_out = True
                        break
                    req_timeout = max(10.0, remaining)
                else:
                    req_timeout = 600.0

                # Skip waiting agents if nothing new is on the board (unless nudged by deadlock breaker).
                unread = board.unread_count(ag.agent_id)
                if board.is_waiting(ag.agent_id) and unread == 0 and nudge_agent_id != ag.agent_id:
                    continue

                msgs = agent_messages[ag.agent_id]
                digest = board.unread_digest(ag.agent_id)
                if nudge_agent_id == ag.agent_id:
                    nudge_agent_id = None
                    board.set_waiting(ag.agent_id, False)
                    nudge_txt = (
                        "[SYSTEM] All agents were waiting with no new posts. "
                        "Take one concrete step now: inspect/verify the current state, patch any missing requirement, "
                        "or call `board_done` if everything is already verified."
                    )
                    if digest:
                        nudge_txt = f"[BOARD UPDATES]\n{digest}\n\n{nudge_txt}"
                    msgs.append({"role": "user", "content": nudge_txt})
                elif digest:
                    msgs.append({"role": "user", "content": f"[BOARD UPDATES]\n{digest}\n\nProceed with your role (`{ag.role}`)."})
                elif round_idx > 1 and msgs[-1].get("role") == "assistant":
                    msgs.append({"role": "user", "content": f"[ROUND {round_idx}] Continue your role (`{ag.role}`). Yield with `board_wait` if nothing remains for you."})

                # Up to `max_tool_steps_per_turn` LLM steps per agent visit so one agent doesn't hog wall clock.
                for _step in range(self.max_tool_steps_per_turn):
                    if self.task_timeout > 0:
                        remaining = self.task_timeout - (time.perf_counter() - t0)
                        if remaining <= 3.0:
                            timed_out = True
                            break
                        req_timeout = max(10.0, remaining)
                    else:
                        req_timeout = 600.0
                    total_turns += 1
                    payload: dict[str, Any] = {
                        "model": self.model,
                        "messages": msgs,
                        "tools": tools_schema,
                        "temperature": ag.temperature,
                        "top_p": self.top_p,
                        "top_k": self.top_k,
                        "min_p": self.min_p,
                        "max_tokens": self.max_tokens,
                        "reasoning_effort": self.reasoning_effort,
                        "max_thinking_tokens": self.max_thinking_tokens,
                        "smart_mode": self.smart_mode,
                        "stream": False,
                    }
                    req_t0 = time.perf_counter()
                    try:
                        resp = self.chat_fn(self.base_url, self.api_key, payload, req_timeout)
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        if self.task_timeout > 0 and (
                            "timed out" in str(exc).lower()
                            or (time.perf_counter() - t0) >= self.task_timeout - 1.5
                        ):
                            timed_out = True
                        else:
                            error_msg = f"HTTP error: {exc}"
                        break
                    except Exception as exc:
                        error_msg = f"Client error: {exc}"
                        break
                    gen_time_sec += time.perf_counter() - req_t0

                    usage = resp.get("usage") or {}
                    prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    completion_tokens += int(usage.get("completion_tokens") or 0)

                    choice = resp["choices"][0]
                    msg = choice["message"]
                    tcs = msg.get("tool_calls") or []
                    content_txt = msg.get("content") or ""
                    assistant_rec: dict[str, Any] = {"role": "assistant", "content": content_txt}
                    if msg.get("reasoning_content"):
                        assistant_rec["reasoning_content"] = msg["reasoning_content"]
                    if tcs:
                        assistant_rec["tool_calls"] = tcs
                    msgs.append(assistant_rec)
                    if content_txt.strip():
                        fallback_texts.append(content_txt)

                    if not tcs:
                        # No tool calls -> yield turn cleanly.
                        break

                    should_yield = False
                    for tc in tcs:
                        tool_calls_total += 1
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name", ""))
                        raw_args = fn.get("arguments", "{}")
                        tc_id = str(tc.get("id", f"call_{tool_calls_total}"))
                        try:
                            targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception as exc:
                            json_parse_errors += 1
                            msgs.append({
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": tname,
                                "content": f"ERROR: invalid JSON arguments ({exc}); raw={str(raw_args)[:200]}",
                            })
                            continue

                        if tname == "board_post":
                            res_txt = board.post(
                                ag.agent_id,
                                ag.role,
                                str(targs.get("text", "")),
                                kind=str(targs.get("kind", "update")),
                                round_idx=round_idx,
                            )
                        elif tname == "board_read":
                            unread_only = bool(targs.get("unread_only", True))
                            res_txt = board.read(ag.agent_id, unread_only=unread_only)
                        elif tname == "board_wait":
                            board.set_waiting(ag.agent_id, True)
                            reason = str(targs.get("reason", "")).strip()
                            res_txt = f"Waiting for teammate updates.{f' ({reason})' if reason else ''}"
                            should_yield = True
                        elif tname == "board_done":
                            summary = str(targs.get("summary", "")).strip()
                            final_ans = str(targs.get("final_answer", "")).strip()
                            done_summaries[ag.agent_id] = {
                                "role": ag.role,
                                "summary": summary,
                                "final_answer": final_ans,
                            }
                            post_body = summary + (f"\nFINAL_ANSWER: {final_ans}" if final_ans else "")
                            board.post(ag.agent_id, ag.role, post_body or "done", kind="done", round_idx=round_idx)
                            res_txt = "Recorded board_done."
                            should_yield = True
                            if self._check_consensus(done_summaries, bash_pass_seen, python_exec_seen):
                                completed = True
                        elif tname == "python_exec" and self.domain == "reasoning":
                            res_txt = python_exec(str(targs.get("code", "")), workdir=self.workdir, timeout_sec=10.0)
                            if res_txt.startswith("EXIT 0"):
                                python_exec_seen[ag.agent_id] = True
                        elif self.domain == "workspace" and tname in ("read_file", "write_file", "edit_file", "run_bash"):
                            assert self.exec_workspace_tool is not None
                            res_txt = self.exec_workspace_tool(tname, targs)
                            if tname in ("write_file", "edit_file") and res_txt.startswith("OK:"):
                                mod_path = str(targs.get("path", ""))
                                board.post(
                                    ag.agent_id,
                                    ag.role,
                                    f"[SYSTEM] {ag.agent_id} ({ag.role}) modified `{mod_path}`.",
                                    kind="system",
                                    round_idx=round_idx,
                                )
                            elif tname == "run_bash" and res_txt.startswith("EXIT 0"):
                                bash_pass_seen = True
                        else:
                            res_txt = f"ERROR: unknown tool {tname}"

                        msgs.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tname,
                            "content": res_txt,
                        })

                    if completed or should_yield:
                        break

            # Deadlock breaker at end of round: if every agent is waiting with 0 unread messages.
            if not completed and not timed_out and not error_msg:
                all_waiting = all(
                    board.is_waiting(ag.agent_id) and board.unread_count(ag.agent_id) == 0
                    for ag in self.agents
                )
                if all_waiting:
                    deadlock_nudges += 1
                    has_work = any(
                        m.kind in ("patch", "finding", "system", "verify", "done")
                        for m in board.last_messages(50)
                    )
                    if has_work and len(self.agents) >= 4:
                        nudge_agent_id = self.agents[-1].agent_id  # verifier
                    else:
                        nudge_agent_id = self.agents[0].agent_id  # architect
                    board.set_waiting(nudge_agent_id, False)

        wall_sec = time.perf_counter() - t0
        final_answer = _extract_reasoning_answer(done_summaries, board, fallback_texts)

        return {
            "task_meta": task_meta or {},
            "domain": self.domain,
            "completed": completed,
            "timed_out": timed_out,
            "error": error_msg,
            "rounds": rounds_run,
            "total_turns": total_turns,
            "tool_calls_total": tool_calls_total,
            "json_parse_errors": json_parse_errors,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "gen_time_sec": round(gen_time_sec, 2),
            "wall_sec": round(wall_sec, 2),
            "deadlock_nudges": deadlock_nudges,
            "board_messages": board.to_list(),
            "done_summaries": done_summaries,
            "agent_trajectories": agent_messages,
            "final_answer": final_answer,
        }

    def _check_consensus(
        self,
        done_summaries: dict[str, dict[str, str]],
        bash_pass_seen: bool,
        python_exec_seen: dict[str, bool],
    ) -> bool:
        verifier_id = self.agents[-1].agent_id if self.agents else "agent_4"
        if self.domain == "workspace":
            if verifier_id in done_summaries:
                return True
            if len(done_summaries) >= 2 and bash_pass_seen:
                return True
            return False
        # Reasoning domain
        if verifier_id in done_summaries and python_exec_seen.get(verifier_id, False):
            return True
        if len(done_summaries) >= 2:
            keys = [
                _normalize_answer_key(v.get("final_answer", "") or v.get("summary", ""))
                for v in done_summaries.values()
            ]
            keys = [k for k in keys if k]
            for k in set(keys):
                if keys.count(k) >= 2:
                    return True
        return False


def run_solo_reasoning(
    task_prompt: str,
    *,
    base_url: str = "http://127.0.0.1:8088/v1",
    api_key: str = "local",
    model: str = "prime-quant/inkling-2-mini",
    reasoning_effort: str = "minimal",
    max_thinking_tokens: int = 1024,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    smart_mode: str = "off",
    task_timeout: float = 120.0,
    max_turns: int = 8,
    chat_fn: Callable[[str, str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Single-agent baseline with `python_exec` for apples-to-apples Benchmark B comparison."""
    fn_chat = chat_fn or _default_chat_completion
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a precise problem-solving assistant with a CPU Python sandbox (`python_exec`).\n"
                "Verify calculations or code with `python_exec` when helpful, then give your concise final answer "
                "(exact integer, Python literal, or ```python code block as requested) with no extra tool calls."
            ),
        },
        {"role": "user", "content": task_prompt},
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
    final_answer = ""

    while turns < max_turns:
        if task_timeout > 0:
            remaining = task_timeout - (time.perf_counter() - t0)
            if remaining <= 3.0:
                timed_out = True
                break
            req_timeout = max(10.0, remaining)
        else:
            req_timeout = 600.0
        turns += 1
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": SOLO_REASONING_TOOLS_SCHEMA,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "max_thinking_tokens": max_thinking_tokens,
            "smart_mode": smart_mode,
            "stream": False,
        }
        req_t0 = time.perf_counter()
        try:
            resp = fn_chat(base_url, api_key, payload, req_timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if task_timeout > 0 and (
                "timed out" in str(exc).lower()
                or (time.perf_counter() - t0) >= task_timeout - 1.5
            ):
                timed_out = True
            else:
                error_msg = f"HTTP error: {exc}"
            break
        gen_time_sec += time.perf_counter() - req_t0

        usage = resp.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        content_txt = msg.get("content") or ""
        rec: dict[str, Any] = {"role": "assistant", "content": content_txt}
        if msg.get("reasoning_content"):
            rec["reasoning_content"] = msg["reasoning_content"]
        if tcs:
            rec["tool_calls"] = tcs
        messages.append(rec)

        if not tcs:
            final_answer = content_txt.strip()
            break

        for tc in tcs:
            tool_calls_total += 1
            fn = tc.get("function") or {}
            tname = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            tc_id = str(tc.get("id", f"call_{tool_calls_total}"))
            try:
                targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception as exc:
                json_parse_errors += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": tname,
                    "content": f"ERROR: invalid JSON arguments ({exc})",
                })
                continue
            if tname == "python_exec":
                res_txt = python_exec(str(targs.get("code", "")), timeout_sec=10.0)
            else:
                res_txt = f"ERROR: unknown tool {tname}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": tname,
                "content": res_txt,
            })

    wall_sec = time.perf_counter() - t0
    return {
        "completed": (not timed_out) and (error_msg is None),
        "timed_out": timed_out,
        "error": error_msg,
        "total_turns": turns,
        "tool_calls_total": tool_calls_total,
        "json_parse_errors": json_parse_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "gen_time_sec": round(gen_time_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "final_answer": final_answer,
        "transcript": messages,
    }


def _run_verifiable_benchmark(args: argparse.Namespace) -> None:
    import random
    from verifiable_rl_tasks import (
        _gen_coding_tasks,
        _gen_logic_tasks,
        _gen_math_tasks,
        _gen_trace_tasks,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "verifiable_swarm_traces.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    rng = random.Random(args.seed)
    per = args.per_category
    prefix = f"sw{args.seed}"
    tasks = (
        _gen_math_tasks(rng, per, prefix)
        + _gen_logic_tasks(rng, per, prefix)
        + _gen_trace_tasks(rng, per, prefix)
        + _gen_coding_tasks(rng, per, prefix)
    )
    agents = build_agent_specs(args.swarm_agents, args.agent_temps)

    solo_results = []
    swarm_results = []
    print(f"=== Inkling-SmolSwarm Verifiable Benchmark ({len(tasks)} tasks, seed={args.seed}) ===", flush=True)
    print(f"    model={args.model} effort={args.reasoning_effort} agents={len(agents)} temps={args.agent_temps}", flush=True)

    for task in tasks:
        # 1. Solo baseline
        solo = run_solo_reasoning(
            task.prompt,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_thinking_tokens=args.max_thinking_tokens,
            max_tokens=args.max_tokens,
            temperature=0.0,
            smart_mode=args.smart_mode,
            task_timeout=args.solo_timeout,
            max_turns=8,
        )
        solo_ok = False
        try:
            solo_ok = bool(task.verify(solo["final_answer"]))
        except Exception:
            solo_ok = False
        solo_rec = {
            "task_id": task.task_id,
            "category": task.category,
            "expected": task.expected,
            "passed": solo_ok,
            "final_answer": solo["final_answer"][:400],
            "timed_out": solo["timed_out"],
            "error": solo["error"],
            "turns": solo["total_turns"],
            "tool_calls": solo["tool_calls_total"],
            "prompt_tokens": solo["prompt_tokens"],
            "completion_tokens": solo["completion_tokens"],
            "wall_sec": solo["wall_sec"],
            "gen_time_sec": solo["gen_time_sec"],
        }
        solo_results.append(solo_rec)

        # 2. 4-agent Inkling-SmolSwarm
        runner = SmolSwarmRunner(
            domain="reasoning",
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_thinking_tokens=args.max_thinking_tokens,
            max_tokens=args.max_tokens,
            smart_mode=args.smart_mode,
            task_timeout=args.task_timeout,
            max_rounds=args.swarm_max_rounds,
            agents=agents,
        )
        sw = runner.run(task.prompt, task_meta={"task_id": task.task_id, "category": task.category})
        sw_ok = False
        try:
            sw_ok = bool(task.verify(sw["final_answer"]))
        except Exception:
            sw_ok = False
        # Also append Stage-2 JSONL trace with ground-truth label
        append_trace_jsonl(
            trace_path,
            {
                "source": "verifiable_20",
                "task_id": task.task_id,
                "category": task.category,
                "expected": task.expected,
                "passed": sw_ok,
                "solo_passed": solo_ok,
                "prompt": task.prompt,
                **sw,
            },
        )
        sw_rec = {
            "task_id": task.task_id,
            "category": task.category,
            "expected": task.expected,
            "passed": sw_ok,
            "final_answer": sw["final_answer"][:400],
            "completed": sw["completed"],
            "timed_out": sw["timed_out"],
            "error": sw["error"],
            "rounds": sw["rounds"],
            "turns": sw["total_turns"],
            "tool_calls": sw["tool_calls_total"],
            "board_count": len(sw["board_messages"]),
            "deadlock_nudges": sw["deadlock_nudges"],
            "prompt_tokens": sw["prompt_tokens"],
            "completion_tokens": sw["completion_tokens"],
            "wall_sec": sw["wall_sec"],
            "gen_time_sec": sw["gen_time_sec"],
        }
        swarm_results.append(sw_rec)
        print(
            f"  {task.task_id:18s} ({task.category:10s}) | "
            f"solo={'PASS' if solo_ok else 'FAIL'} ({solo['completion_tokens']:4d}t {solo['wall_sec']:4.1f}s) | "
            f"swarm={'PASS' if sw_ok else 'FAIL'} ({sw['completion_tokens']:4d}t {sw['wall_sec']:5.1f}s "
            f"R{sw['rounds']} b={len(sw['board_messages'])}{' TO' if sw['timed_out'] else ''})",
            flush=True,
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_cat: dict[str, dict[str, int]] = {}
        for r in rows:
            c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
            c["total"] += 1
            if r["passed"]:
                c["passed"] += 1
        passed = sum(1 for r in rows if r["passed"])
        tot = len(rows)
        return {
            "passed": passed,
            "total": tot,
            "pass_pct": round(100.0 * passed / max(tot, 1), 2),
            "by_category": by_cat,
            "timeouts": sum(1 for r in rows if r["timed_out"]),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows),
            "wall_sec": round(sum(r["wall_sec"] for r in rows), 2),
            "gen_time_sec": round(sum(r["gen_time_sec"] for r in rows), 2),
        }

    summary = {
        "seed": args.seed,
        "per_category": per,
        "config": {
            "base_url": args.base_url,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            "smart_mode": args.smart_mode,
            "solo_timeout": args.solo_timeout,
            "swarm_timeout": args.task_timeout,
            "swarm_agents": args.swarm_agents,
            "agent_temps": args.agent_temps,
            "swarm_max_rounds": args.swarm_max_rounds,
        },
        "solo": _agg(solo_results),
        "swarm": _agg(swarm_results),
        "solo_tasks": solo_results,
        "swarm_tasks": swarm_results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tok_mult = summary["swarm"]["completion_tokens"] / max(summary["solo"]["completion_tokens"], 1)
    print(
        f"\nDONE verifiable_{len(tasks)} | "
        f"solo={summary['solo']['passed']}/{len(tasks)} ({summary['solo']['pass_pct']:.1f}%, {summary['solo']['completion_tokens']} tok, {summary['solo']['wall_sec']:.1f}s) | "
        f"swarm={summary['swarm']['passed']}/{len(tasks)} ({summary['swarm']['pass_pct']:.1f}%, {summary['swarm']['completion_tokens']} tok, {summary['swarm']['wall_sec']:.1f}s, {tok_mult:.2f}x tok)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Inkling-SmolSwarm 4-agent shared-board runner.")
    p.add_argument("--benchmark", choices=("verifiable",), default="verifiable")
    p.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    p.add_argument("--api-key", default="local")
    p.add_argument("--model", default="prime-quant/inkling-2-mini")
    p.add_argument("--reasoning-effort", default="minimal")
    p.add_argument("--max-thinking-tokens", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--smart-mode", default="off")
    p.add_argument("--solo-timeout", type=float, default=90.0)
    p.add_argument("--task-timeout", type=float, default=180.0)
    p.add_argument("--swarm-agents", type=int, default=4)
    p.add_argument("--agent-temps", default="0.0,0.2,0.3,0.0")
    p.add_argument("--swarm-max-rounds", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--per-category", type=int, default=5)
    p.add_argument("--out-dir", default="/data/prime_quant_models/benchmarks/inkling_swarm/verifiable_20")
    args = p.parse_args()
    if args.benchmark == "verifiable":
        _run_verifiable_benchmark(args)


if __name__ == "__main__":
    main()
