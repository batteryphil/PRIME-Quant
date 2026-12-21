#!/usr/bin/env python3
"""Offline CPU-only unit tests for Inkling-SmolSwarm (no GPU / no live LLM required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINES_DIR = REPO_ROOT / "pipelines"
BBW_DIR = REPO_ROOT / "benchmarks" / "bbw_local_suite"
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

from inkling_swarm import (  # noqa: E402
    MessageBoard,
    SmolSwarmRunner,
    append_trace_jsonl,
    build_agent_specs,
    python_exec,
)


def _start_mock_openai_server(handler_fn: Callable[[dict[str, Any]], dict[str, Any]]):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            resp = handler_fn(payload)
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def _tool_resp(name: str, args: dict[str, Any], call_id: str = "tc_1", content: str = "") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    }


def _text_resp(text: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 10},
    }


def test_message_board_lifecycle() -> None:
    board = MessageBoard(max_msg_chars=60)
    board.register_agent("agent_1")
    board.register_agent("agent_2")
    board.set_waiting("agent_2", True)
    assert board.is_waiting("agent_2") is True

    # Length capping & wake-up on post
    res = board.post("agent_1", "architect", "A" * 200, kind="plan", round_idx=1)
    assert res == "Posted board message #1."
    assert board.is_waiting("agent_2") is False
    stored = board.to_list()[0]
    assert len(stored["text"]) <= 60
    assert stored["text"].endswith("[truncated]")

    # Unread count, cursor advancement, and unread_only=False
    assert board.unread_count("agent_1") == 0
    assert board.unread_count("agent_2") == 1
    unread_txt = board.read("agent_2", unread_only=True)
    assert "#1" in unread_txt
    assert board.unread_count("agent_2") == 0
    assert "No unread" in board.read("agent_2", unread_only=True)
    full_txt = board.read("agent_2", unread_only=False)
    assert "#1" in full_txt

    # Unread digest advances cursor
    board.post("agent_2", "builder_a", "hello team", kind="finding", round_idx=1)
    assert board.unread_count("agent_1") == 1
    digest = board.unread_digest("agent_1")
    assert "hello team" in digest
    assert board.unread_count("agent_1") == 0

    # Empty post error
    assert board.post("agent_1", "architect", "   ").startswith("ERROR:")


def test_python_exec_capture_and_timeout() -> None:
    ok = python_exec("print(6 * 7)")
    assert ok.startswith("EXIT 0")
    assert "42" in ok

    err = python_exec("raise ValueError('boom')")
    assert not err.startswith("EXIT 0")
    assert "ValueError: boom" in err

    to = python_exec("import time; time.sleep(5)", timeout_sec=0.3)
    assert "timed out" in to.lower()


def test_workspace_swarm_end_to_end_and_broadcast() -> None:
    def mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"] + "\n" + (payload["messages"][1]["content"] if len(payload["messages"]) > 1 else "")
        # Determine how many tool responses this agent has seen so far
        tool_cnt = sum(1 for m in payload["messages"] if m["role"] == "tool")

        if "agent_1" in sys_txt:
            if tool_cnt == 0:
                return _tool_resp("board_post", {"kind": "plan", "text": "Implement add(a,b) in app.py and test."})
            return _tool_resp("board_wait", {"reason": "waiting for builders"})

        if "agent_2" in sys_txt:
            if tool_cnt == 0:
                return _tool_resp("write_file", {"path": "app.py", "content": "def add(a, b):\n    return a + b\n"})
            return _tool_resp("board_wait", {"reason": "done writing app.py"})

        if "agent_3" in sys_txt:
            if tool_cnt == 0:
                return _tool_resp("board_read", {"unread_only": True})
            return _tool_resp("board_wait", {"reason": "app.py already written"})

        if "agent_4" in sys_txt:
            if tool_cnt == 0:
                return _tool_resp(
                    "write_file",
                    {"path": "_swarm_test.py", "content": "from app import add\nassert add(2, 3) == 5\nprint('OK')\n"},
                )
            if tool_cnt == 1:
                return _tool_resp("run_bash", {"command": "python3 _swarm_test.py"})
            return _tool_resp("board_done", {"summary": "Tests passed (add(2,3)==5)."})
        return _text_resp("noop")

    srv, base_url = _start_mock_openai_server(mock_handler)
    try:
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)

            def exec_cb(name: str, args: dict[str, Any]) -> str:
                if name == "write_file":
                    p = wd / args["path"]
                    p.write_text(args["content"], encoding="utf-8")
                    return f"OK: wrote {len(args['content'])} chars to {args['path']}"
                if name == "run_bash":
                    proc = subprocess.run(
                        ["bash", "-c", args["command"]],
                        cwd=str(wd),
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                    )
                    return f"EXIT {proc.returncode}\n{proc.stdout.strip()}"
                return f"ERROR: unexpected {name}"

            runner = SmolSwarmRunner(
                domain="workspace",
                base_url=base_url,
                task_timeout=30.0,
                max_rounds=3,
                agents=build_agent_specs(4, "0.0,0.0,0.0,0.0"),
                exec_workspace_tool=exec_cb,
                workdir=wd,
            )
            res = runner.run("Implement add(a,b) in app.py")
            assert res["completed"] is True
            assert res["timed_out"] is False
            assert (wd / "app.py").exists()
            assert (wd / "_swarm_test.py").exists()
            # Verify auto-broadcast of modified file happened on the board
            sys_msgs = [m for m in res["board_messages"] if m["kind"] == "system"]
            assert any("app.py" in m["text"] for m in sys_msgs)
            assert res["prompt_tokens"] > 0
            assert res["completion_tokens"] > 0
    finally:
        srv.shutdown()


def test_reasoning_swarm_deadlock_breaker_and_jsonl() -> None:
    def mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"] + "\n" + (payload["messages"][1]["content"] if len(payload["messages"]) > 1 else "")
        all_user_txt = "\n".join(m["content"] for m in payload["messages"] if m["role"] == "user")
        nudged = "All agents were waiting" in all_user_txt
        tool_cnt = sum(1 for m in payload["messages"] if m["role"] == "tool")

        # Round 1: every agent waits -> triggers deadlock breaker for Round 2
        if not nudged and tool_cnt == 0:
            return _tool_resp("board_wait", {"reason": "initial wait"})

        # Deadlock breaker wakes agent_1 (no work posted yet) -> posts answer; next round verifier checks & finishes
        if "agent_1" in sys_txt:
            if nudged and tool_cnt == 1:
                return _tool_resp("board_post", {"kind": "finding", "text": "Answer should be 144."})
            return _tool_resp("board_wait", {"reason": "posted finding"})

        if "agent_4" in sys_txt:
            if tool_cnt == 1:
                return _tool_resp("python_exec", {"code": "print(12 * 12)"})
            if tool_cnt == 2:
                return _tool_resp("board_done", {"summary": "Verified 12*12=144.", "final_answer": "144"})

        return _tool_resp("board_wait", {"reason": "still waiting"})

    srv, base_url = _start_mock_openai_server(mock_handler)
    try:
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "traces.jsonl"
            runner = SmolSwarmRunner(
                domain="reasoning",
                base_url=base_url,
                task_timeout=30.0,
                max_rounds=5,
                agents=build_agent_specs(4, "0.0,0.2,0.3,0.0"),
            )
            res = runner.run("Compute 12 * 12.", task_meta={"task_id": "t_144"})
            assert res["deadlock_nudges"] >= 1
            assert res["completed"] is True
            assert res["final_answer"] == "144"

            append_trace_jsonl(trace_file, {"task_id": "t_144", "passed": True, **res})
            lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 1
            rec = json.loads(lines[0])
            assert rec["task_id"] == "t_144"
            assert rec["final_answer"] == "144"
    finally:
        srv.shutdown()


def test_run_bbw_local_help_and_py_compile() -> None:
    proc = subprocess.run(
        [sys.executable, str(BBW_DIR / "run_bbw_local.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode == 0
    assert "smol_swarm" in proc.stdout
    assert "--swarm-agents" in proc.stdout
    assert "--agent-temps" in proc.stdout
    assert "--swarm-max-rounds" in proc.stdout
    assert "--swarm-trace-jsonl" in proc.stdout


def test_no_timeout_mode() -> None:
    seen_timeouts: list[float] = []

    def fake_chat(base_url: str, api_key: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        seen_timeouts.append(timeout_sec)
        sys_txt = payload["messages"][0]["content"] + "\n" + (payload["messages"][1]["content"] if len(payload["messages"]) > 1 else "")
        usr_txt = payload["messages"][1]["content"] if len(payload["messages"]) > 1 else ""
        full_ctx = sys_txt + "\n" + usr_txt
        tool_cnt = sum(1 for m in payload["messages"] if m["role"] == "tool")
        if "agent_4" in full_ctx:
            if tool_cnt == 0:
                return _tool_resp("python_exec", {"code": "print(9)"})
            return _tool_resp("board_done", {"summary": "done", "final_answer": "9"})
        return _tool_resp("board_wait", {"reason": "defer"})

    runner = SmolSwarmRunner(
        domain="reasoning",
        task_timeout=0,
        max_rounds=2,
        agents=build_agent_specs(4, "0.0,0.0,0.0,0.0"),
        chat_fn=fake_chat,
    )
    res = runner.run("Return 9.")
    assert res["completed"] is True
    assert res["timed_out"] is False
    assert res["final_answer"] == "9"
    assert all(t == 600.0 for t in seen_timeouts)


def test_make_workspace_executor_and_path_jail() -> None:
    from inkling_swarm import make_workspace_executor

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        ex = make_workspace_executor(ws)

        # Write, read, edit, run_bash
        assert ex("write_file", {"path": "hello.py", "content": "x = 1\n"}).startswith("WROTE hello.py")
        assert ex("read_file", {"path": "hello.py"}) == "x = 1\n"
        assert ex("edit_file", {"path": "hello.py", "old_text": "x = 1", "new_text": "x = 42"}).startswith("EDITED hello.py")
        assert ex("read_file", {"path": "hello.py"}) == "x = 42\n"
        assert "EXIT 0" in ex("run_bash", {"command": "python3 -c 'import hello; print(hello.x)'"})
        assert "42" in ex("run_bash", {"command": "python3 -c 'import hello; print(hello.x)'"})

        # Path jail blocks escapes outside workspace root
        assert "escapes workspace root" in ex("read_file", {"path": "../secret.txt"})
        assert "escapes workspace root" in ex("write_file", {"path": "/tmp/evil.txt", "content": "no"})
        assert "escapes workspace root" in ex("edit_file", {"path": "../secret.txt", "old_text": "a", "new_text": "b"})


def test_is_swarm_inkling_model() -> None:
    from prime_quant_server import is_swarm_inkling_model

    assert is_swarm_inkling_model("prime-quant/inkling-2-mini-swarm") is True
    assert is_swarm_inkling_model("prime-quant/inkling-2-mini-swarm-rag") is True
    assert is_swarm_inkling_model("inkling-2-mini-swarm") is True
    assert is_swarm_inkling_model("prime-quant/inkling-2-mini") is False
    assert is_swarm_inkling_model("prime-quant/inkling-2-mini-smart") is False
    assert is_swarm_inkling_model("prime-quant/nanbeige-3b") is False
    assert is_swarm_inkling_model(None) is False


def test_shared_prefix_across_all_4_agents() -> None:
    seen_prompts: list[tuple[str, str]] = []

    def fake_chat(base_url: str, api_key: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        seen_prompts.append((sys_txt, usr_txt))
        return _tool_resp("board_wait", {"reason": "done"})

    runner = SmolSwarmRunner(
        domain="reasoning",
        task_timeout=0,
        max_rounds=1,
        agents=build_agent_specs(4, "0.0,0.0,0.0,0.0"),
        chat_fn=fake_chat,
    )
    runner.run("Compute 42 * 7.")
    assert len(seen_prompts) == 4
    # System prompt must be 100% byte-identical across all 4 agents
    sys_set = {s for s, _ in seen_prompts}
    assert len(sys_set) == 1
    # User prompt must share identical task prefix before the role marker
    marker = "--- AGENT ROLE ---"
    prefixes = {u.split(marker, 1)[0] for _, u in seen_prompts}
    assert len(prefixes) == 1
    assert all(marker in u for _, u in seen_prompts)
    # Each agent still gets its own unique role assignment
    roles = [u.split(marker, 1)[1] for _, u in seen_prompts]
    assert len(set(roles)) == 4
