#!/usr/bin/env python3
"""Offline CPU-only unit tests for Stage-2 SmolSwarm self-distillation pipeline."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINES_DIR = REPO_ROOT / "pipelines"
BBW_DIR = REPO_ROOT / "benchmarks" / "bbw_local_suite"
for d in (str(PIPELINES_DIR), str(BBW_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from harvest_swarm_traces import curate_sft_examples  # noqa: E402
from inkling_swarm import REASONING_TOOLS_SCHEMA  # noqa: E402
from suite_tasks import TASK_BY_ID  # noqa: E402
from swarm_train_tasks import SWARM_SWE_TRAIN_TASKS  # noqa: E402
from train_inkling_swarm_sft import MODEL_DIR, tokenize_turn_pair  # noqa: E402


def test_swe_train_tasks_disjoint_and_starters_fail() -> None:
    assert len(SWARM_SWE_TRAIN_TASKS) == 14
    ids = {t["id"] for t in SWARM_SWE_TRAIN_TASKS}
    assert len(ids) == 14
    # Strictly disjoint from BBW-Local 16 tasks
    assert ids.isdisjoint(set(TASK_BY_ID.keys()))

    for t in SWARM_SWE_TRAIN_TASKS:
        with tempfile.TemporaryDirectory(prefix=f"sw_chk_{t['id']}_") as td:
            wd = Path(td)
            t["setup"](wd)
            passed, total, details = t["grade"](wd)
            assert total == 6, f"{t['id']} expected 6 checks, got {total}"
            assert passed <= 2, f"{t['id']} starter passed too many checks: {passed}/{total} ({details})"


def test_curate_sft_examples_filters_cleanly() -> None:
    raw = [
        {
            "task_id": "t_pass",
            "domain": "reasoning",
            "passed": True,
            "agent_trajectories": {
                "agent_1": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "compute 2+2"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "board_post", "arguments": '{"kind":"plan","text":"check 2+2"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "board_post", "content": "Posted #1"},
                    # Empty assistant message -> must be dropped
                    {"role": "assistant", "content": ""},
                    # Malformed JSON args -> must be dropped
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c2", "type": "function", "function": {"name": "python_exec", "arguments": "{bad json"}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c2", "name": "python_exec", "content": "ERROR: invalid JSON arguments"},
                    # Oversized runaway turn -> must be dropped
                    {"role": "assistant", "content": "x" * 5000},
                    # Clean board_done -> must be kept and ranked highest
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {"name": "board_done", "arguments": '{"summary":"2+2=4","final_answer":"4"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c3", "name": "board_done", "content": "Recorded board_done."},
                ]
            },
        },
        {
            "task_id": "t_fail",
            "domain": "reasoning",
            "passed": False,
            "agent_trajectories": {
                "agent_1": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "bad"},
                    {"role": "assistant", "content": "wrong answer"},
                ]
            },
        },
    ]
    curated, stats = curate_sft_examples(raw, max_turn_chars=3200, min_turns_target=1)
    assert stats["passing_reasoning_tasks"] == 1
    assert stats["total_curated_turns"] == 2
    assert all(c["task_id"] == "t_pass" for c in curated)
    # board_done turn should rank ahead of board_post
    assert "board_done" in curated[0]["tool_names"]
    assert "board_post" in curated[1]["tool_names"]


def test_curate_sft_v2_hygiene_drops_heredoc_and_text_dumps() -> None:
    import json

    raw = [
        {
            "task_id": "sw_hygiene",
            "domain": "workspace",
            "raw_score": 6,
            "max_score": 6,
            "timed_out": False,
            "agent_trajectories": {
                "agent_1": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "implement module"},
                    # Huge run_bash heredoc -> MUST BE DROPPED
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "b1",
                                "type": "function",
                                "function": {"name": "run_bash", "arguments": json.dumps({"command": "cat <<EOF > a.py\n" + ("x=1\n" * 200) + "EOF"})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "b1", "name": "run_bash", "content": "EXIT 0"},
                    # Huge plain text code dump -> MUST BE DROPPED
                    {"role": "assistant", "content": "def foo():\n" + ("    return 1\n" * 60)},
                    # Clean edit_file -> MUST BE KEPT & RANKED TOP
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "e1",
                                "type": "function",
                                "function": {"name": "edit_file", "arguments": json.dumps({"path": "a.py", "old_text": "pass", "new_text": "return 1"})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "e1", "name": "edit_file", "content": "OK: replaced 1/1"},
                    # Clean write_file -> MUST BE KEPT
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "b.py", "content": "def g(): return 2\n"})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "w1", "name": "write_file", "content": "OK: wrote 18 chars"},
                    # 3 short run_bash calls -> at most 2 kept
                    *[
                        x
                        for i in range(3)
                        for x in (
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": f"r{i}", "type": "function", "function": {"name": "run_bash", "arguments": json.dumps({"command": f"python3 -c 'print({i})'"})}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": f"r{i}", "name": "run_bash", "content": f"EXIT 0\n{i}"},
                        )
                    ],
                ]
            },
        }
    ]
    curated, stats = curate_sft_examples(raw, min_turns_target=1)
    assert stats["tool_counts"]["edit_file"] == 1
    assert stats["tool_counts"]["write_file"] == 1
    assert stats["tool_counts"]["run_bash"] == 2
    assert "<text>" not in stats["tool_counts"]
    assert "edit_file" in curated[0]["tool_names"]


def test_tokenizer_chat_template_alignment() -> None:
    if not Path(MODEL_DIR).exists():
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    prefix = [
        {"role": "system", "content": "You are a teammate."},
        {"role": "user", "content": "Compute 12 * 12."},
    ]
    turns = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "board_post", "arguments": {"kind": "plan", "text": "Verify 12*12."}},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc2",
                    "type": "function",
                    "function": {"name": "python_exec", "arguments": {"code": "print(12 * 12)"}},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc3",
                    "type": "function",
                    "function": {"name": "board_done", "arguments": {"summary": "Verified 144.", "final_answer": "144"}},
                }
            ],
        },
    ]
    for assistant_msg in turns:
        pair = tokenize_turn_pair(
            tok,
            prefix,
            assistant_msg,
            tools_schema=REASONING_TOOLS_SCHEMA,
            reasoning_effort="minimal",
            max_seq_len=1280,
        )
        assert pair is not None, f"Failed alignment for {assistant_msg}"
        full_ids, p_len = pair
        assert p_len > 10
        assert len(full_ids) - p_len >= 4


def test_prime_quant_server_help_shows_native_delta() -> None:
    proc = subprocess.run(
        [sys.executable, str(PIPELINES_DIR / "prime_quant_server.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode == 0
    assert "--native-delta" in proc.stdout
    assert "--native-delta-scale" in proc.stdout


def test_frozen_packed_expert_group_grad_parity() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch
    import torch.nn.functional as F
    import inkling_grad_utils as igu

    torch.manual_seed(0)
    num_e, rows, in_dim = 4, 6, 8
    cnts = (2, 3)
    e_t = torch.tensor([1, 3], dtype=torch.long)
    w_all = torch.randn(num_e, rows, in_dim, dtype=torch.float32)
    q_dummy = torch.zeros((num_e, rows, in_dim), dtype=torch.uint8)
    d_dummy = torch.zeros((num_e, rows, 1), dtype=torch.float16)

    orig_unpack = igu._unpack_packed_2d_fast

    def _fake_unpack(q_b, d_b, fmt, r_tot, pcols, gs, dt):
        return w_all.index_select(0, e_t).reshape(r_tot, in_dim).to(dt)

    igu._unpack_packed_2d_fast = _fake_unpack
    try:
        x1 = torch.randn(sum(cnts), in_dim, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        grad_target = torch.randn(sum(cnts), rows, dtype=torch.float32)

        y_custom = igu._FrozenPackedExpertGroupFn.apply(
            x1, q_dummy, d_dummy, e_t, cnts, "mock", rows, in_dim, 32, in_dim
        )
        (y_custom * grad_target).sum().backward()

        w_sel = w_all.index_select(0, e_t)
        ref_chunks = [F.linear(x2[0:2], w_sel[0]), F.linear(x2[2:5], w_sel[1])]
        y_ref = torch.cat(ref_chunks, dim=0)
        (y_ref * grad_target).sum().backward()

        assert torch.allclose(y_custom, y_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    finally:
        igu._unpack_packed_2d_fast = orig_unpack
