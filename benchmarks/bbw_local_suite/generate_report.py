#!/usr/bin/env python3
"""Generate audit REPORT.md, dark-theme Pareto chart, and reproducible 16GB Pi config."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_ROOT = Path("/data/prime_quant_models/benchmarks/bbw_local_results")
ARMS = [
    ("inkling_p3_minimal_greedy", "PRIME-Quant Inkling-2-Mini 3-bit (minimal, temp=0.0)", "#00d4ff"),
    ("inkling_p3_minimal_bob_sampling", "PRIME-Quant Inkling-2-Mini 3-bit (minimal, Bob card temp=1.0)", "#b14dff"),
    ("inkling_p3_low_think", "PRIME-Quant Inkling-2-Mini 3-bit (low think 1024, temp=0.0)", "#3fb950"),
    ("inkling_p3_smart_qa_harness", "PRIME-Quant Inkling-2-Mini 3-bit + Workspace Smart-QA Harness", "#ffa657"),
]


def main() -> None:
    loaded = []
    for key, label, color in ARMS:
        p = RESULTS_ROOT / key / "summary.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            d["_label"] = label
            d["_color"] = color
            loaded.append(d)
    if not loaded:
        raise SystemExit(f"No summary.json found in {RESULTS_ROOT}")

    # 1. Dark-theme Pareto chart (matches Unbiased Bob BBW aesthetic)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    for d in loaded:
        x = d["wall_min"]
        y = d["final_score_pct"]
        ax.scatter(x, y, s=260, color=d["_color"], edgecolor="#0d1117", linewidth=2.2, zorder=5)
        ax.annotate(
            f"{d['arm_name']}\n{y:.1f}% ({d['full_10_of_10']}/{d['task_count']} full) · {x:.1f}m · {d['eff_gen_tps']:.1f} tok/s",
            (x, y),
            xytext=(10, -6 if y > 85 else 10),
            textcoords="offset points",
            fontsize=9.5,
            color=d["_color"],
            fontweight="bold",
        )
    ax.set_title(
        "Local 16-Task Multi-File SWE Proxy (BBW-Style) — PRIME-Quant Inkling-2-Mini (3-bit, 12.2 GB VRAM)",
        fontsize=12.5, fontweight="bold", pad=14, color="#e6edf3",
    )
    ax.set_xlabel("Suite Wall-Clock Time (minutes, lower is faster)", fontsize=11, color="#c9d1d9")
    ax.set_ylabel("Final Score (% of 160 checks, -5 per 180s timeout)", fontsize=11, color="#c9d1d9")
    ax.set_ylim(0, 108)
    ax.grid(True, color="#30363d", linewidth=0.8, alpha=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#30363d")
    ax.text(
        0.015, 0.03,
        "RX 9060 XT (16 GB, 0 GB RAM offload) · Arms 1-3: pure model (smart_mode=off) · Arm 4: workspace Smart-QA harness · Uncontaminated local proxy (NOT Bob's private 86-task BBW)",
        transform=ax.transAxes, fontsize=8.0, color="#8b949e",
    )
    chart_path = RESULTS_ROOT / "pareto_local_suite.png"
    plt.tight_layout()
    plt.savefig(chart_path, dpi=140, facecolor="#0d1117")
    plt.close(fig)

    # 2. Drop-in Pi models.json for PRIME-Quant Inkling-2-Mini (16 GB VRAM)
    pi_cfg = {
        "providers": {
            "prime-quant": {
                "baseUrl": "http://127.0.0.1:8088/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": True,
                    "supportsUsageInStreaming": True,
                    "maxTokensField": "max_tokens",
                    "thinkingFormat": "qwen",
                },
                "models": [
                    {
                        "id": "prime-quant/inkling-2-mini",
                        "name": "PRIME-Quant Inkling-2-Mini 3-bit p3_loop12 + KAN (12 GB VRAM)",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": 131072,
                        "maxTokens": 16384,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        }
    }
    (RESULTS_ROOT / "pi-models-prime-quant.json").write_text(json.dumps(pi_cfg, indent=2), encoding="utf-8")

    # 3. REPRODUCE_16GB.md
    repro = """# Reproducing PRIME-Quant Inkling-2-Mini (3-bit, 16 GB VRAM / 0 GB RAM)

Hardware tested: Single **AMD Radeon RX 9060 XT (16 GB VRAM, ROCm 7.2)**, **0 GB RAM offload**.

## Start the OpenAI-Compatible Server (with native `tool_calls` + `VAULT` KV)
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \\
python pipelines/prime_quant_server.py \\
  --host 127.0.0.1 --port 8088 \\
  --idle-unload-sec 1200 \\
  --vault-budget 12288 \\
  --kan-bridge /data/prime_quant_models/inkling2_kan_bridge_reasoning.pt \\
  --kan-scale 0.75
```
- **Model checkpoint:** `inkling2_mini_p3_loop12.safetensors` (`11.97 GB` resident, `12.53 GB` peak allocated with KAN + KV on our run).
- **Recommended Pi harness config:** See `pi-models-prime-quant.json` in this directory (`api: "openai-completions"`, `baseUrl: "http://127.0.0.1:8088/v1"`).
- **Recommended sampling note for 3-bit `p3_loop12`:** Greedy `temperature=0.0` outperformed wide-open `temp=1.0, top_p=1.0, top_k=0, min_p=0.0` on our 16-task agentic suite (`78.12%` vs `71.88%` final, identical `81.25%` raw, `6.8m` faster with fewer timeout retries). Set `maxTokens: 16384` in Pi (see `pi-models-prime-quant.json`) to avoid clipping large single-file writes.
- **Verify tool-calling + run the 16-task local audit suite:**
```bash
python benchmarks/bbw_local_suite/run_bbw_local.py \\
  --arm-name inkling_p3_minimal_greedy \\
  --reasoning-effort minimal --temperature 0.0 --smart-mode off --max-tokens 4096
```
"""
    (RESULTS_ROOT / "REPRODUCE_16GB.md").write_text(repro, encoding="utf-8")

    # 4. Full Audit REPORT.md
    lines = [
        "# Local BBW-Style Agentic Coding Audit — PRIME-Quant Inkling-2-Mini (3-bit, 16 GB VRAM)",
        "",
        "> **Scope & Integrity Notice:** This is our independent **16-task, 160-check** multi-file software-engineering benchmark (including a real multi-file C project compiled with `gcc -Wall -Wextra -Werror -fsanitize=address,undefined`). **It is NOT Unbiased Bob's private 86-task Bob-Bench Wide (`BBW`).** Full per-task JSON transcripts and raw `summary.json` files are saved alongside this report for full auditability.",
        "",
        "- **Starter workspace baseline (untouched):** `5/160` (`3.1%`)",
        "- **Hardware:** Single **16 GB AMD Radeon RX 9060 XT (ROCm 7.2)**, **0 GB RAM offload**",
        "- **Engine:** `prime-quant-server.service` (`inkling2_mini_p3_loop12.safetensors` + `KAN bridge 0.75` + `VAULT` KV)",
        "- **Arms 1–3 (Pure Model):** Native OpenAI `/v1/chat/completions` tool-calling (`read_file`, `write_file`, `edit_file`, `run_bash`), `smart_mode=off`, `180s` per-task timeout (`-5` penalty floored at `0`), max `24` turns.",
        "- **Arm 4 (Custom Workspace Smart-QA Harness):** Identical Arm 1 author (`model=prime-quant/inkling-2-mini`, `reasoning_effort=minimal`, `temp=0.0`, `smart_mode=off`, native `tool_calls`) plus a 1-shot `InklingSmartEngine`-style adversarial Red-Team QA + auto-repair gate (`--mode smart_qa_tools`) triggered when the author stops with `>25s` left, inside the same `180s` wall-clock timeout and `4096` single-turn token cap.",
        "",
        f"## Summary Table ({len(loaded)} Arms)",
        "",
        "| Arm | Mode | Final Score | Raw Score | Full (`10/10`) | Zero | Timeouts | Wall Time | Eff. tok/s | Parse Err | Peak VRAM (sysfs) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in loaded:
        mode = d.get("config", {}).get("mode", "tools")
        pe = d.get("parse_failures", 0) if mode == "smart_harness" else d.get("json_parse_errors", 0)
        lines.append(
            f"| `{d['arm_name']}` | `{mode}` | **{d['final_score_pct']:.2f}%** ({d['final_points']}/{d['max_points']}) | "
            f"{d['raw_score_pct']:.2f}% | {d['full_10_of_10']}/{d['task_count']} | {d['zero_scores']} | "
            f"{d['timeouts']} | {d['wall_min']:.2f}m | {d['eff_gen_tps']:.1f} | {pe} | "
            f"{d['vram']['peak_vram_mib']:.0f} MiB |"
        )

    lines += [
        "",
        "## Per-Task Breakdown (Score / 10)",
        "",
        "| Task ID | " + " | ".join(f"`{d['arm_name']}`" for d in loaded) + " |",
        "|---|" + "|".join("---:" for _ in loaded) + "|",
    ]
    task_ids = [t["id"] for t in loaded[0]["tasks"]]
    by_arm = [{t["id"]: t for t in d["tasks"]} for d in loaded]
    for tid in task_ids:
        cells = []
        for mp in by_arm:
            r = mp.get(tid)
            if not r:
                cells.append("—")
            else:
                mark = " (TO)" if r["timed_out"] else ""
                cells.append(f"{r['final_score']}/10{mark} · {r['wall_sec']:.0f}s")
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Context: Unbiased Bob's Published BBW Reference Points (`unbiasedbob.com/bbw/`, 86 Private Tasks)",
        "",
        "*(Different task set — shown strictly for VRAM-envelope & throughput context, NOT as an apples-to-apples score comparison!)*",
        "",
        "| Bracket | Model | BBW Score | Time | Speed | Peak VRAM |",
        "|---|---|---:|---:|---:|---:|",
        "| 24 GB | Inkling 2 Mini UD-Q4_K_XL +DSpark (`maya-ik2`, minimal `0.1`) | `93.98%` | `3.11h` | `116.6 tok/s` | `21.6 GB` |",
        "| 24 GB | Inkling 2 Mini UD-IQ4_XS +DSpark (`llama.cpp`, medium) | `86.14%` | `8.42h` | `37.8 tok/s` | `22.1 GB` |",
        "| 16 GB (+RAM) | UnbiasedStrata Flash-Next IQ3_XXS +MTP | `92.38%` | `6.74h` | `62.5 tok/s` | `16 GB` + RAM |",
        "| 16 GB (0 RAM) | Swift 1.5 Qwen3.8-27B GSQ-RCO IQ3_S +MTP | `87.78%` | `5.53h` | `52.3 tok/s` | `<= 16 GB` |",
        "| 16 GB (0 RAM) | Qwen3.6-27B UD-IQ3_XXS +MTP | `87.77%` | `5.80h` | `62.9 tok/s` | `15.0 GB` |",
        "",
        "## Audit Notes",
        "",
        "1. **Strict `max_tokens=4096` lock:** All 4 arms kept `--max-tokens 4096` identical for exact scientific parity. Transcript inspection showed `02_mini_sql` (and `15_linear_regex` on minimal arms) truncated mid-`write_file` at the `4096` single-turn cap before closing `</tool_call>`; `pi-models-prime-quant.json` configures `maxTokens: 16384` for real Pi coding sessions.",
        "2. **Greedy `temp=0.0` vs Bob's `temp=1.0` card at 3-bit:** On 3-bit `p3_loop12`, Arm 1 (`temp=0.0`) and Arm 2 (`temp=1.0, top_p=1.0, top_k=0, min_p=0.0`) tied on raw checks passed (`130/160` = `81.25%`), but greedy `temp=0.0` won decisively on final score (`78.12%` vs `71.88%`) and wall time (`19.23m` vs `26.03m`) by avoiding tail-sampling detours and `-5` timeout penalties.",
        "3. **Why Arm 4 uses `--mode smart_qa_tools` instead of server-side `smart_mode=\"code\"`:** An initial probe of `prime-quant/inkling-2-mini-tir` with `smart_mode=\"code\"` timed out on `01_ledger_engine` (`180.1s`, `0/10`) because server-side `InklingSmartEngine.solve_code_v2` overrides prompts to emit a single standalone ` ```python ` block (incompatible with multi-file/C repos) and executes up to 6 sequential full-length LLM calls per HTTP request. Adapting the same Red-Team QA + auto-repair gate natively onto multi-file tool calling (`smart_qa_tools`) keeps it inside the exact `180s` budget.",
        "",
        "## Artifacts in This Directory",
        "- `pareto_local_suite.png` — Dark-theme score vs. wall-clock chart",
        "- `pi-models-prime-quant.json` — Drop-in Pi coding-agent provider config",
        "- `REPRODUCE_16GB.md` — Exact launch & rerun instructions",
        "- `<arm_name>/summary.json` & `<arm_name>/transcripts/<task_id>.json` — Full raw audit logs",
        "",
    ]
    (RESULTS_ROOT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {RESULTS_ROOT}/REPORT.md, pareto_local_suite.png, pi-models-prime-quant.json, REPRODUCE_16GB.md")


if __name__ == "__main__":
    main()
