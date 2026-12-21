#!/usr/bin/env python3
"""Stage-2 SmolSwarm Self-Distillation Harvester & Curator for Inkling-2-Mini.

Drives the single running `prime-quant-server` (p3_loop12 + KAN 0.75) across the strictly
disjoint Stage-2 suite (`40` verifiable reasoning/coding tasks + `8` mini-SWE workspace
tasks), logs every team run to `stage2_raw_harvest.jsonl`, and curates concise, high-signal
assistant turns from PASSING trajectories into `stage2_curated_turns.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BBW_DIR = HERE.parent / "benchmarks" / "bbw_local_suite"
if str(BBW_DIR) not in sys.path:
    sys.path.insert(0, str(BBW_DIR))

from inkling_swarm import (  # noqa: E402
    REASONING_TOOLS_SCHEMA,
    WORKSPACE_TOOLS_SCHEMA,
    SmolSwarmRunner,
    append_trace_jsonl,
    build_agent_specs,
)
from swarm_train_tasks import SWARM_SWE_TRAIN_TASKS, build_stage2_reasoning_tasks  # noqa: E402


def _exec_workspace_tool(wd: Path, name: str, args: dict[str, Any]) -> str:
    """Safe workspace tool executor reusing `run_bbw_local._exec_tool`."""
    from run_bbw_local import _exec_tool  # noqa: E402

    return _exec_tool(wd, name, args)


def _turn_tool_names(msg: dict[str, Any]) -> list[str]:
    names = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n = str(fn.get("name", "")).strip()
        if n:
            names.append(n)
    return names


def _is_valid_tool_call_msg(msg: dict[str, Any]) -> bool:
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except Exception:
                return False
            if not isinstance(parsed, dict):
                return False
        elif not isinstance(raw_args, dict):
            return False
    return True


def _completion_chars(msg: dict[str, Any]) -> int:
    total = len(str(msg.get("content") or ""))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        total += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))
    return total


def _has_bad_hygiene(msg: dict[str, Any], max_bash_cmd_chars: int = 500, max_plain_text_chars: int = 400) -> bool:
    """Reject `run_bash` heredoc hacks (>500c commands) and raw-code plain-text dumps (>400c)."""
    tcs = msg.get("tool_calls") or []
    content = str(msg.get("content") or "").strip()
    if not tcs and len(content) > max_plain_text_chars:
        return True
    for tc in tcs:
        fn = tc.get("function") or {}
        if str(fn.get("name", "")).strip() == "run_bash":
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                return True
            cmd = str(parsed.get("command", ""))
            if len(cmd) > max_bash_cmd_chars:
                return True
    return False


def _turn_priority_score(msg: dict[str, Any], tnames: list[str], c_chars: int) -> float:
    """Score assistant turn quality: prioritize clean write_file/edit_file, concise teamwork, verification."""
    score = 0.0
    if "edit_file" in tnames:
        score += 3.5
    if "write_file" in tnames:
        score += 3.0 if c_chars <= 3200 else 1.5
    if "board_done" in tnames:
        score += 3.0
    if "python_exec" in tnames:
        score += 2.5
    if "run_bash" in tnames:
        score += 1.8 if c_chars <= 300 else 0.3
    if "board_post" in tnames:
        score += 2.2 if c_chars <= 400 else 0.5
    if "board_wait" in tnames:
        score += 2.0
    # Mild conciseness bonus
    if c_chars <= 600:
        score += 1.0
    elif c_chars > 3000:
        score -= 0.3
    return score


def curate_sft_examples(
    raw_records: list[dict[str, Any]],
    *,
    max_turn_chars: int = 3800,
    min_turns_target: int = 100,
    allow_near_pass_swe: bool = True,
    max_bash_cmd_chars: int = 500,
    max_plain_text_chars: int = 400,
    max_bash_per_task: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter strictly to winning trajectories and extract crisp high-signal assistant turns."""

    def _extract_from(recs: list[dict[str, Any]], strict_swe: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in recs:
            domain = str(rec.get("domain", "reasoning"))
            task_id = str(rec.get("task_id", "unknown"))
            bash_kept_for_task = 0
            if domain == "workspace":
                raw_sc = int(rec.get("raw_score", 0))
                max_sc = int(rec.get("max_score", 1))
                timed_out = bool(rec.get("timed_out", False))
                if strict_swe:
                    if not (raw_sc == max_sc and not timed_out):
                        continue
                else:
                    if raw_sc < max(1, max_sc - 1):
                        continue
            else:
                if not bool(rec.get("passed", False)):
                    continue

            trajs: dict[str, list[dict[str, Any]]] = rec.get("agent_trajectories") or {}
            tools_schema = WORKSPACE_TOOLS_SCHEMA if domain == "workspace" else REASONING_TOOLS_SCHEMA
            for ag_id, msgs in trajs.items():
                if not isinstance(msgs, list) or len(msgs) < 3:
                    continue
                for idx, msg in enumerate(msgs):
                    if msg.get("role") != "assistant":
                        continue
                    content = str(msg.get("content") or "").strip()
                    tcs = msg.get("tool_calls") or []
                    if not content and not tcs:
                        continue
                    if not _is_valid_tool_call_msg(msg):
                        continue
                    if _has_bad_hygiene(msg, max_bash_cmd_chars=max_bash_cmd_chars, max_plain_text_chars=max_plain_text_chars):
                        continue
                    c_chars = _completion_chars(msg)
                    if c_chars == 0 or c_chars > max_turn_chars:
                        continue
                    tnames = _turn_tool_names(msg)
                    if "run_bash" in tnames and max_bash_per_task > 0:
                        if bash_kept_for_task >= max_bash_per_task:
                            continue
                        bash_kept_for_task += 1
                    # Strip any `reasoning_content` if empty so template stays clean.
                    clean_msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if tcs:
                        clean_msg["tool_calls"] = tcs
                    # Also check the immediate following tool outputs did not report JSON parse error.
                    bad_next = False
                    for nxt in msgs[idx + 1 : idx + 1 + len(tcs)]:
                        if nxt.get("role") == "tool" and "invalid JSON arguments" in str(nxt.get("content", "")):
                            bad_next = True
                            break
                    if bad_next:
                        continue

                    out.append({
                        "task_id": task_id,
                        "domain": domain,
                        "agent_id": ag_id,
                        "prefix_messages": msgs[:idx],
                        "assistant_msg": clean_msg,
                        "tools_schema": tools_schema,
                        "tool_names": tnames,
                        "completion_chars": c_chars,
                        "priority": round(_turn_priority_score(clean_msg, tnames, c_chars), 2),
                        "swe_strict": strict_swe if domain == "workspace" else True,
                    })
        return out

    curated = _extract_from(raw_records, strict_swe=True)
    used_near_pass_swe = False
    if allow_near_pass_swe and len(curated) < min_turns_target:
        # Add near-pass SWE turns (raw >= max-1) transparently if needed.
        seen_keys = {(c["task_id"], c["agent_id"], len(c["prefix_messages"])) for c in curated}
        extra = _extract_from(
            [r for r in raw_records if r.get("domain") == "workspace"],
            strict_swe=False,
        )
        added = 0
        for item in extra:
            k = (item["task_id"], item["agent_id"], len(item["prefix_messages"]))
            if k not in seen_keys:
                curated.append(item)
                seen_keys.add(k)
                added += 1
        if added > 0:
            used_near_pass_swe = True

    # Sort high-signal turns first (deterministic tie-break by shorter completion).
    curated.sort(key=lambda x: (-x["priority"], x["completion_chars"], x["task_id"]))

    by_domain = Counter(c["domain"] for c in curated)
    by_tool = Counter(t for c in curated for t in (c["tool_names"] or ["<text>"]))
    passing_reasoning = sum(1 for r in raw_records if r.get("domain") != "workspace" and r.get("passed"))
    passing_swe_strict = sum(
        1 for r in raw_records
        if r.get("domain") == "workspace" and int(r.get("raw_score", 0)) == int(r.get("max_score", 1)) and not r.get("timed_out")
    )
    chars_list = [c["completion_chars"] for c in curated]
    stats = {
        "total_raw_runs": len(raw_records),
        "passing_reasoning_tasks": passing_reasoning,
        "passing_swe_strict_tasks": passing_swe_strict,
        "used_near_pass_swe_fallback": used_near_pass_swe,
        "total_curated_turns": len(curated),
        "turns_by_domain": dict(by_domain),
        "tool_counts": dict(by_tool.most_common()),
        "median_turn_chars": round(statistics.median(chars_list), 1) if chars_list else 0.0,
    }
    return curated, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Harvest disjoint SmolSwarm traces for Stage-2 self-distillation.")
    p.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    p.add_argument("--api-key", default="local")
    p.add_argument("--model", default="prime-quant/inkling-2-mini")
    p.add_argument("--reasoning-effort", default="minimal")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--max-tool-steps-per-turn", type=int, default=3)
    p.add_argument("--agent-temps", default="0.0,0.2,0.3,0.0")
    p.add_argument("--reasoning-per-cat", type=int, default=8)
    p.add_argument("--extra-coding", type=int, default=8)
    p.add_argument("--reasoning-seed", type=int, default=4242)
    p.add_argument("--reasoning-timeout", type=float, default=120.0)
    p.add_argument("--reasoning-max-tokens", type=int, default=2048)
    p.add_argument("--swe-timeout", type=float, default=240.0)
    p.add_argument("--swe-max-tokens", type=int, default=4096)
    p.add_argument("--skip-swe", action="store_true")
    p.add_argument("--swe-only", action="store_true", help="Skip reasoning harvest and run only mini-SWE tasks.")
    p.add_argument("--task-ids", default="", help="Comma-separated SWE task IDs to harvest (empty = all SWE tasks).")
    p.add_argument("--raw-out", default="", help="Optional custom raw harvest JSONL filename inside out-dir.")
    p.add_argument("--extra-raw-jsonl", default="", help="Comma-separated additional raw JSONL files to include during curation.")
    p.add_argument("--curated-out", default="", help="Optional custom curated turns JSONL filename inside out-dir.")
    p.add_argument("--stats-out", default="", help="Optional custom stats JSON filename inside out-dir.")
    p.add_argument("--curate-only", action="store_true")
    p.add_argument("--out-dir", default="/data/prime_quant_models/benchmarks/inkling_swarm")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / (args.raw_out or "stage2_raw_harvest.jsonl")
    curated_path = out_dir / (args.curated_out or "stage2_curated_turns.jsonl")
    stats_path = out_dir / (args.stats_out or "stage2_harvest_stats.json")

    agents = build_agent_specs(4, args.agent_temps)
    t_start = time.perf_counter()

    selected_swe = list(SWARM_SWE_TRAIN_TASKS)
    if args.task_ids.strip():
        wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
        selected_swe = [t for t in SWARM_SWE_TRAIN_TASKS if t["id"] in wanted]

    if not args.curate_only:
        if raw_path.exists():
            raw_path.unlink()

        if not args.swe_only:
            reasoning_tasks = build_stage2_reasoning_tasks(
                seed=args.reasoning_seed,
                per_cat=args.reasoning_per_cat,
                extra_coding=args.extra_coding,
            )
            print(f"=== Stage-2 Harvest: {len(reasoning_tasks)} reasoning/coding + {0 if args.skip_swe else len(selected_swe)} mini-SWE ===", flush=True)
            print(f"    base_url={args.base_url} model={args.model} effort={args.reasoning_effort} max_rounds={args.max_rounds}", flush=True)

            pass_r = 0
            for i, task in enumerate(reasoning_tasks, 1):
                runner = SmolSwarmRunner(
                    domain="reasoning",
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    max_tokens=args.reasoning_max_tokens,
                    task_timeout=args.reasoning_timeout,
                    max_rounds=args.max_rounds,
                    max_tool_steps_per_turn=args.max_tool_steps_per_turn,
                    agents=agents,
                )
                sw = runner.run(task.prompt, task_meta={"task_id": task.task_id, "category": task.category})
                try:
                    ok = bool(task.verify(sw["final_answer"]))
                except Exception:
                    ok = False
                if ok:
                    pass_r += 1
                rec = {
                    "source": "stage2_reasoning",
                    "task_id": task.task_id,
                    "category": task.category,
                    "expected": task.expected,
                    "passed": ok,
                    "prompt": task.prompt,
                    **sw,
                }
                append_trace_jsonl(raw_path, rec)
                print(
                    f"  [R {i:2d}/{len(reasoning_tasks)}] {task.task_id:18s} ({task.category:10s}) | "
                    f"{'PASS' if ok else 'FAIL'} | R{sw['rounds']} t={sw['wall_sec']:5.1f}s "
                    f"tok={sw['completion_tokens']:4d} b={len(sw['board_messages'])}{' TO' if sw['timed_out'] else ''}",
                    flush=True,
                )

            print(f"--- Reasoning harvest subtotal: {pass_r}/{len(reasoning_tasks)} PASS ---", flush=True)
        else:
            print(f"=== Stage-2 SWE-Only Harvest: {len(selected_swe)} mini-SWE tasks ===", flush=True)
            print(f"    base_url={args.base_url} model={args.model} effort={args.reasoning_effort} max_rounds={args.max_rounds} raw_out={raw_path}", flush=True)

        if not args.skip_swe:
            pass_s = 0
            for i, task in enumerate(selected_swe, 1):
                with tempfile.TemporaryDirectory(prefix=f"sw_s2_{task['id']}_") as td:
                    wd = Path(td)
                    task["setup"](wd)
                    files = sorted(str(p.relative_to(wd)) for p in wd.rglob("*") if p.is_file())
                    task_prompt = (
                        f"Task: {task['title']}\n"
                        f"Workspace files: {', '.join(files)}\n\n"
                        f"{task['prompt']}"
                    )
                    runner = SmolSwarmRunner(
                        domain="workspace",
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        reasoning_effort=args.reasoning_effort,
                        max_tokens=args.swe_max_tokens,
                        task_timeout=args.swe_timeout,
                        max_rounds=args.max_rounds,
                        max_tool_steps_per_turn=args.max_tool_steps_per_turn,
                        agents=agents,
                        exec_workspace_tool=lambda n, a, _wd=wd: _exec_workspace_tool(_wd, n, a),
                        workdir=wd,
                    )
                    sw = runner.run(task_prompt, task_meta={"task_id": task["id"], "title": task["title"]})
                    for pat in ("_swarm_test*.py", "_qa_check.py"):
                        for tp in wd.glob(pat):
                            try:
                                tp.unlink()
                            except OSError:
                                pass
                    raw_sc, max_sc, details = task["grade"](wd)
                    ok = (raw_sc == max_sc) and (not sw["timed_out"])
                    if ok:
                        pass_s += 1
                    rec = {
                        "source": "stage2_swe",
                        "task_id": task["id"],
                        "title": task["title"],
                        "raw_score": raw_sc,
                        "max_score": max_sc,
                        "passed": ok,
                        "grading_details": details,
                        "prompt": task_prompt,
                        **sw,
                    }
                    append_trace_jsonl(raw_path, rec)
                    print(
                        f"  [W {i:2d}/{len(selected_swe)}] {task['id']:18s} | "
                        f"raw={raw_sc}/{max_sc} {'PASS' if ok else 'PART/FAIL'} | R{sw['rounds']} "
                        f"t={sw['wall_sec']:5.1f}s tok={sw['completion_tokens']:4d} b={len(sw['board_messages'])}{' TO' if sw['timed_out'] else ''}",
                        flush=True,
                    )
            print(f"--- Mini-SWE harvest subtotal: {pass_s}/{len(selected_swe)} strict PASS ---", flush=True)

    raw_paths = [raw_path]
    if args.extra_raw_jsonl.strip():
        for ep in args.extra_raw_jsonl.split(","):
            ep = ep.strip()
            if ep:
                raw_paths.append(Path(ep))
    raw_records = []
    for rp in raw_paths:
        if rp.exists():
            raw_records.extend(json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip())
    curated, stats = curate_sft_examples(raw_records)
    stats["harvest_wall_sec"] = round(time.perf_counter() - t_start, 2)

    if curated_path.exists():
        curated_path.unlink()
    for item in curated:
        append_trace_jsonl(curated_path, item)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\nDONE HARVEST & CURATION ({stats['harvest_wall_sec']:.1f}s) -> {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
