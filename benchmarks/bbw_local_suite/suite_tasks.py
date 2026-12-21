"""Unified registry of the 16 local BBW-style multi-file SWE tasks."""

from __future__ import annotations

from suite_tasks_a import TASKS_A
from suite_tasks_b import TASKS_B

ALL_TASKS = TASKS_A + TASKS_B
TASK_BY_ID = {t["id"]: t for t in ALL_TASKS}

if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    print(f"Verifying {len(ALL_TASKS)} starter workspaces fail hidden graders cleanly...")
    total_base = 0
    total_max = 0
    all_ok = True
    for t in ALL_TASKS:
        with tempfile.TemporaryDirectory(prefix=f"bbw_chk_{t['id']}_") as td:
            wd = Path(td)
            t["setup"](wd)
            passed, total, details = t["grade"](wd)
            total_base += passed
            total_max += total
            flag = "OK" if passed <= 3 else "WARN(too high baseline)"
            if passed > 3:
                all_ok = False
            print(f"  {t['id']:22s} | starter={passed:2d}/{total} | {flag}")
    print(f"Baseline starter score: {total_base}/{total_max} ({100.0 * total_base / max(total_max, 1):.1f}%) | status={'PASS' if all_ok else 'CHECK'}")
