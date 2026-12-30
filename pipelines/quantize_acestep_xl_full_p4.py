#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
100% Full-Prime-Quant (V3_P4_0) Builder for ACE-Step v1.5 XL Turbo (4.17B Music DiT + CondEnc + Qwen3)
=======================================================================================================
Compresses all 643 heavy weight matrices across:
  - Stage A: Qwen3-Embedding-0.6B `text_encoder` (196 Linears + [151669, 1024] embed_tokens = 197/197 P4_0, exact H_128 GQA)
  - Stage B: `AceStepConditionEncoder` (87/87 Linears P4_0, exact H_128 GQA on 8 lyric + 4 timbre layers)
  - Stage C: `AceStepTransformer1DModel` 4.17B Music DiT (359/359 Linears P4_0, exact H_128 GQA on all 32 self+cross attn blocks,
             4,096-timestep Kronecker PRIMAL on `time_embed` + `time_embed_r` with t=0 anchor, and Co-Adapted `condition_embedder` PRIMAL).
Shrinks 11.11 GB BF16 -> ~3.4 GB total (including BF16 AutoencoderOobleck VAE) so 8-16 GB GPUs run 100% GPU-resident with zero CPU offload.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (  # noqa: E402
    FastKroneckerP4Module,
    PrimeLiveModule,
    apply_mha_vo_hadamard,
    get_submod,
    gptq_quantize_prime,
    load_prime_safetensors,
    pack_p4_u8,
    quantize_pack_prime_fast,
    save_prime_safetensors,
    set_submod,
)

CALIB_SONGS = [
    ("Upbeat synthwave rock track with punchy analog drums, driving bass, shimmering neon arpeggios, energetic male vocals",
     "[verse]\nDriving through the neon rain tonight\nCity glowing bright in electric light\n[chorus]\nTurning up the sound until the dawn\nChasing every star until the night is gone"),
    ("Intimate acoustic folk ballad with warm fingerpicked steel-string guitar, soft cello, clear female vocal",
     "[verse]\nMorning coffee by the cedar window sill\nQuiet fog is drifting down the valley hill\n[chorus]\nHold on to the golden light before it fades away"),
    ("Epic orchestral cinematic score with soaring brass, taiko percussion, pulsing sub bass, dramatic choir, instrumental",
     "[instrumental]"),
    ("Lo-fi chillhop beat with dusty Rhodes electric piano, vinyl crackle, mellow upright bass, relaxed snare groove",
     "[instrumental]"),
    ("Classic blues rock jam with gritty tube electric guitar solo, Hammond B3 organ, live room drums, soulful male vocal",
     "[verse]\nMidnight train is rolling down the iron track\nGot my old guitar slung heavy on my back"),
    ("High energy cyberpunk drum and bass with crisp breakbeats, acid 303 synth lead, deep Reese bassline",
     "[instrumental]"),
    ("Melodic indie pop anthem with bright jangly guitars, tight tambourine, layered harmonies, catchy female chorus",
     "[verse]\nPaper lanterns floating over summer rooftops\n[chorus]\nWe are dancing when the city heartbeat stops"),
    ("Smooth jazz quartet with warm tenor saxophone, brushed ride cymbal, walking double bass, grand piano comping",
     "[instrumental]"),
]


def snr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    a, b = ref.detach().float(), est.detach().float()
    sig = float(a.pow(2).mean().item())
    err = float((a - b).pow(2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


def _pack_linear_p4(m: nn.Linear, device: str, use_gptq: bool = False, H_in: torch.Tensor | None = None) -> tuple[PrimeLiveModule, float]:
    if use_gptq:
        q_i8, dc, w_hat = gptq_quantize_prime(
            m.weight.data.float(), m.weight.shape[1], fmt="p4_0", group_size=32, H_in=H_in, device=device
        )
        qp = pack_p4_u8(q_i8)
        snr = snr_db(m.weight.data.float().cpu(), w_hat.float().cpu())
    else:
        qp, dc, sig_sq, err_sq = quantize_pack_prime_fast(
            m.weight.data, m.weight.shape[1], fmt="p4_0", group_size=32, device=device
        )
        snr = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
    bt = m.bias.detach().to(torch.bfloat16) if m.bias is not None else None
    lm = PrimeLiveModule(
        op_kind="linear",
        fmt="p4_0",
        orig_shape=tuple(m.weight.shape),
        cols=m.weight.shape[1],
        tap_perm=False,
        q_pack=qp,
        d_f16=dc,
        bias=bt,
        compute_dtype=torch.bfloat16,
    )
    return lm, snr


def build_text_encoder_p4(model_path: str, out_te: str, device: str = "cuda") -> Dict[str, Any]:
    from transformers import AutoConfig, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    t0 = time.perf_counter()
    print("[Stage A] Quantizing Qwen3-Embedding-0.6B text_encoder (197/197 V3_P4_0 + exact H_128 GQA)...", flush=True)
    cfg = AutoConfig.from_pretrained(model_path, subfolder="text_encoder", local_files_only=True)
    te = Qwen3Model.from_pretrained(model_path, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()

    # Quantize [151669, 1024] embed_tokens -> V3_P4_0
    ew = te.embed_tokens.weight.data
    qp_e, dc_e, _, _ = quantize_pack_prime_fast(ew, ew.shape[1], fmt="p4_0", group_size=32, device=device)
    te.embed_tokens = PrimeLiveModule(
        op_kind="embedding",
        fmt="p4_0",
        orig_shape=tuple(ew.shape),
        cols=ew.shape[1],
        tap_perm=False,
        q_pack=qp_e,
        d_f16=dc_e,
        compute_dtype=torch.bfloat16,
    )

    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    h_dim = int(cfg.head_dim)
    w_snrs: List[float] = []
    for bi, blk in enumerate(te.layers):
        sa = blk.self_attn
        if bi == 0:
            with torch.no_grad():
                x = torch.randn(1, 16, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                pos = torch.arange(16, device=device).unsqueeze(0)
                pe = te.rotary_emb(x, pos)
                y0 = blk(x, position_embeddings=pe)
                if isinstance(y0, tuple):
                    y0 = y0[0]
                apply_mha_vo_hadamard(sa.v_proj, sa.o_proj, num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)
                y1 = blk(x, position_embeddings=pe)
                if isinstance(y1, tuple):
                    y1 = y1[0]
                rsnr = snr_db(y0, y1)
                print(f"  [Verify H_128 Qwen3 Block 0] Exact GQA rotation invariance SNR={rsnr:.1f} dB", flush=True)
                assert rsnr > 35.0, f"Qwen3 H_128 mismatch: {rsnr}"
        else:
            apply_mha_vo_hadamard(sa.v_proj, sa.o_proj, num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                w_snrs.append(snr)
                set_submod(blk, mn, lm)

    te_cpu = te.to("cpu")
    f_bytes = save_prime_safetensors(
        te_cpu, out_te, extra_meta={"model": "ACE-Step-Qwen3-0.6B-Full-P4-H128", "quant_tier": "100pct_197_of_197_V3_P4_0", "license": "mit"}
    )
    del te, te_cpu
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        tv = Qwen3Model(cfg)
    tv.rotary_emb = Qwen3RotaryEmbedding(config=cfg)
    st = load_prime_safetensors(tv, out_te, device="cpu", compute_dtype=torch.bfloat16)
    print(f"[Stage A Done] {out_te} ({round(f_bytes / 1e6, 2)} MB, {st['modules_4bit']}/197 P4_0, mean SNR={np.mean(w_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!", flush=True)
    return {**st, "file_mb": round(f_bytes / 1e6, 2), "mean_weight_snr_db": round(float(np.mean(w_snrs)), 2)}


def build_condition_encoder_p4(model_path: str, out_ce: str, device: str = "cuda") -> Dict[str, Any]:
    from diffusers import AceStepConditionEncoder

    t0 = time.perf_counter()
    print("\n[Stage B] Quantizing AceStepConditionEncoder (87/87 V3_P4_0 + exact H_128 GQA)...", flush=True)
    ce = AceStepConditionEncoder.from_pretrained(
        model_path, subfolder="condition_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    cfg = ce.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    h_dim = int(cfg.head_dim)

    w_snrs: List[float] = []
    # Exact GQA H_128 across lyric_encoder & timbre_encoder layers
    for sub_name, enc in [("lyric_encoder", ce.lyric_encoder), ("timbre_encoder", ce.timbre_encoder)]:
        for bi, blk in enumerate(enc.layers):
            sa = blk.self_attn
            if sub_name == "lyric_encoder" and bi == 0:
                with torch.no_grad():
                    x = torch.randn(1, 16, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                    from diffusers.models.transformers.ace_step_transformer import _ace_step_rotary_freqs
                    pe = _ace_step_rotary_freqs(16, h_dim, cfg.rope_theta, torch.device(device), torch.bfloat16)
                    y0 = blk(x, position_embeddings=pe)
                    apply_mha_vo_hadamard(sa.to_v, sa.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)
                    y1 = blk(x, position_embeddings=pe)
                    rsnr = snr_db(y0, y1)
                    print(f"  [Verify H_128 CondEnc lyric[0]] Exact GQA rotation invariance SNR={rsnr:.1f} dB", flush=True)
                    assert rsnr > 35.0, f"CondEnc H_128 mismatch: {rsnr}"
            else:
                apply_mha_vo_hadamard(sa.to_v, sa.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)

    for mn, m in list(ce.named_modules()):
        if isinstance(m, nn.Linear):
            lm, snr = _pack_linear_p4(m, device, use_gptq=(mn in ("text_projector", "lyric_encoder.embed_tokens")))
            w_snrs.append(snr)
            set_submod(ce, mn, lm)

    ce_cpu = ce.to("cpu")
    f_bytes = save_prime_safetensors(
        ce_cpu, out_ce, extra_meta={"model": "ACE-Step-ConditionEncoder-Full-P4-H128", "quant_tier": "100pct_87_of_87_V3_P4_0", "license": "mit"}
    )
    del ce, ce_cpu
    gc.collect()
    torch.cuda.empty_cache()

    ce_cfg = AceStepConditionEncoder.load_config(model_path, subfolder="condition_encoder", local_files_only=True)
    with torch.device("meta"):
        cv = AceStepConditionEncoder.from_config(ce_cfg)
    st = load_prime_safetensors(cv, out_ce, device="cpu", compute_dtype=torch.bfloat16)
    print(f"[Stage B Done] {out_ce} ({round(f_bytes / 1e6, 2)} MB, {st['modules_4bit']}/87 P4_0, mean SNR={np.mean(w_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!", flush=True)
    return {**st, "file_mb": round(f_bytes / 1e6, 2), "mean_weight_snr_db": round(float(np.mean(w_snrs)), 2)}


def _calibrate_ace_time_embed(te_mod: nn.Module, t_tr: torch.Tensor, t_vl: torch.Tensor, device: str, anchor_n: int = 0) -> tuple[nn.Module, float]:
    te_t = copy.deepcopy(te_mod).to(device, dtype=torch.float32).eval()
    te_s = copy.deepcopy(te_t)
    with torch.no_grad():
        tp_in = te_t.time_proj_sin(t_tr).float() if hasattr(te_t, "time_proj_sin") else None
        # Inspect exact forward directly by passing t_tr through te_t
        temb_ref, proj_ref = te_t(t_tr)
        temb_vl, proj_vl = te_t(t_vl)
        # Capture inputs to linear_1, linear_2, time_proj via lightweight hooks
        ins: Dict[str, torch.Tensor] = {}
        hs = []
        for nm in ("linear_1", "linear_2", "time_proj"):
            sub = get_submod(te_t, nm)
            hs.append(sub.register_forward_hook(lambda m, i, o, nm=nm: ins.__setitem__(nm, i[0].detach().float())))
        te_t(t_tr)
        for h in hs:
            h.remove()

    for mpath in ("linear_1", "linear_2", "time_proj"):
        ms = get_submod(te_s, mpath)
        hx = ins[mpath]
        hm = (hx.T @ hx) / float(hx.shape[0])
        qc, dc, _ = gptq_quantize_prime(ms.weight.data.float(), ms.weight.shape[1], fmt="p4_0", group_size=32, H_in=hm, device=device)
        set_submod(te_s, mpath, FastKroneckerP4Module(ms, qc.to(device), dc.to(device), compute_dtype=torch.float32).to(device))

    pmods = [te_s.linear_1, te_s.linear_2, te_s.time_proj]
    opt = torch.optim.AdamW([{"params": [m.log_mul for m in pmods], "lr": 5e-3, "weight_decay": 5e-3}])
    with torch.no_grad():
        _, pv0 = te_s(t_vl)
        best_v = float(((pv0 - proj_vl).pow(2).mean() / proj_vl.pow(2).mean()).item())
    best_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in pmods]
    for stp in range(1, 61):
        vg = 0.25 if stp > 6 else 0.0
        for m in pmods:
            m.vote_gain = vg
        opt.zero_grad(set_to_none=True)
        tb_s, pr_s = te_s(t_tr)
        loss = ((pr_s - proj_ref).pow(2).mean() / proj_ref.pow(2).mean()) + 0.5 * ((tb_s - temb_ref).pow(2).mean() / temb_ref.pow(2).mean())
        if anchor_n > 0:
            loss = loss + 2.0 * ((pr_s[:anchor_n] - proj_ref[:anchor_n]).pow(2).mean() / proj_ref.pow(2).mean())
        loss.backward()
        opt.step()
        if stp > 6:
            for m in pmods:
                m.apply_flips(22, 16)
        if stp in (20, 40, 60):
            with torch.no_grad():
                _, pv = te_s(t_vl)
                vl = float(((pv - proj_vl).pow(2).mean() / proj_vl.pow(2).mean()).item())
            if vl < best_v:
                best_v = vl
                best_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in pmods]
    with torch.no_grad():
        for m, (qc, lmc) in zip(pmods, best_st):
            m.q.copy_(qc.to(device))
            m.log_mul.copy_(lmc.to(device))
    for mpath in ("linear_1", "linear_2", "time_proj"):
        _, _, lm = get_submod(te_s, mpath).to_live_module(device)
        lm.compute_dtype = torch.bfloat16
        set_submod(te_s, mpath, lm)
    with torch.no_grad():
        _, pv_fin = te_s(t_vl.to(torch.bfloat16))
        snr = round(snr_db(proj_vl, pv_fin), 2)
    del te_t
    return te_s.to(torch.bfloat16), snr


def build_acestep_dit_p4(model_path: str, out_te: str, out_ce: str, out_dit: str, device: str = "cuda") -> Dict[str, Any]:
    from diffusers import AceStepConditionEncoder, AceStepPipeline, AceStepTransformer1DModel
    from diffusers.models.transformers.ace_step_transformer import _ace_step_rotary_freqs
    from transformers import AutoConfig, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    t0 = time.perf_counter()
    print("\n[Stage C] Collecting Teacher vs. Full-P4 conditioning embeddings & quantizing 4.17B Music DiT...", flush=True)
    n_tr = 6

    def _collect_conds(pipe_obj):
        outs, msks = [], []
        timbre_fix_frame = math.ceil(30 * pipe_obj.latents_per_second)
        refer_ac = pipe_obj.condition_encoder.silence_latent[:, :timbre_fix_frame, :].to(device=device, dtype=torch.bfloat16).contiguous()
        refer_ord = torch.zeros(1, device=device, dtype=torch.long)
        with torch.no_grad():
            for pr, lyr in CALIB_SONGS:
                th, tm, lh, lm = pipe_obj.encode_prompt(prompt=pr, lyrics=lyr, device=torch.device(device))
                ehs, mask = pipe_obj.condition_encoder(
                    text_hidden_states=th.to(torch.bfloat16),
                    text_attention_mask=tm,
                    lyric_hidden_states=lh.to(torch.bfloat16),
                    lyric_attention_mask=lm,
                    refer_audio_acoustic_hidden_states_packed=refer_ac,
                    refer_audio_order_mask=refer_ord,
                )
                outs.append(ehs.float().cpu())
                msks.append(mask.bool().cpu())
        return outs, msks

    # 1. Collect Teacher vs. Student encoder_hidden_states from AceStepPipeline
    pipe_t = AceStepPipeline.from_pretrained(model_path, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
    t_conds, t_masks = _collect_conds(pipe_t)
    del pipe_t
    gc.collect()
    torch.cuda.empty_cache()

    te_cfg = AutoConfig.from_pretrained(model_path, subfolder="text_encoder", local_files_only=True)
    with torch.device("meta"):
        te_s = Qwen3Model(te_cfg)
    te_s.rotary_emb = Qwen3RotaryEmbedding(config=te_cfg)
    load_prime_safetensors(te_s, out_te, device=device, compute_dtype=torch.bfloat16)
    te_s.rotary_emb = te_s.rotary_emb.to(device)
    te_s.eval()

    ce_cfg = AceStepConditionEncoder.load_config(model_path, subfolder="condition_encoder", local_files_only=True)
    with torch.device("meta"):
        ce_s = AceStepConditionEncoder.from_config(ce_cfg)
    load_prime_safetensors(ce_s, out_ce, device=device, compute_dtype=torch.bfloat16)
    ce_s.eval()

    pipe_s = AceStepPipeline.from_pretrained(
        model_path, text_encoder=te_s, condition_encoder=ce_s, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    s_conds, _ = _collect_conds(pipe_s)
    del pipe_s, te_s, ce_s
    gc.collect()
    torch.cuda.empty_cache()

    cond_raw_snrs = [snr_db(a[m], b[m]) for a, b, m in zip(t_conds, s_conds, t_masks)]
    cond_raw_cos = [float(F.cosine_similarity(a[m], b[m], dim=-1).mean().item()) for a, b, m in zip(t_conds, s_conds, t_masks)]
    print(f"  [Text+CondEnc Full-P4 End-to-End Parity] Mean SNR={np.mean(cond_raw_snrs):.2f} dB | Cosine={np.mean(cond_raw_cos):.4f}", flush=True)

    # 2. Load 4.17B Music DiT on CPU and quantize layer-by-layer on GPU (<3 GB peak!)
    dit = AceStepTransformer1DModel.from_pretrained(
        model_path, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    cfg = dit.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    h_dim = int(cfg.head_dim)

    # 3. PRIMAL on `time_embed` (t in [0, 1]) & `time_embed_r` (t - r anchored at 0.0!)
    t_tr = torch.linspace(0.0, 1.0, 4096, device=device)
    t_vl = torch.linspace(0.002, 0.998, 512, device=device)
    dit.time_embed, te_snr = _calibrate_ace_time_embed(dit.time_embed, t_tr, t_vl, device, anchor_n=0)
    dit.time_embed = dit.time_embed.to("cpu")

    tr_tr = torch.cat([torch.zeros(1024, device=device), torch.linspace(0.001, 1.0, 3072, device=device)])
    tr_vl = torch.cat([torch.zeros(128, device=device), torch.linspace(0.002, 0.998, 384, device=device)])
    dit.time_embed_r, ter_snr = _calibrate_ace_time_embed(dit.time_embed_r, tr_tr, tr_vl, device, anchor_n=1024)
    dit.time_embed_r = dit.time_embed_r.to("cpu")

    # 4. Co-Adapted `condition_embedder` PRIMAL
    ce_t = copy.deepcopy(dit.condition_embedder).to(device, dtype=torch.float32).eval()
    tx_t = torch.cat([a[m] for a, m in zip(t_conds[:n_tr], t_masks[:n_tr])], dim=0).to(device)
    tx_s = torch.cat([b[m] for b, m in zip(s_conds[:n_tr], t_masks[:n_tr])], dim=0).to(device)
    vx_t = torch.cat([a[m] for a, m in zip(t_conds[n_tr:], t_masks[n_tr:])], dim=0).to(device)
    vx_s = torch.cat([b[m] for b, m in zip(s_conds[n_tr:], t_masks[n_tr:])], dim=0).to(device)
    with torch.no_grad():
        yo_tr = ce_t(tx_t).float()
        yo_vl = ce_t(vx_t).float()
        h_ce = (tx_s.T @ tx_s) / float(tx_s.shape[0])
    qc_c, dc_c, _ = gptq_quantize_prime(ce_t.weight.data.float(), ce_t.weight.shape[1], fmt="p4_0", group_size=32, H_in=h_ce, device=device)
    cmod = FastKroneckerP4Module(ce_t, qc_c.to(device), dc_c.to(device), compute_dtype=torch.bfloat16).to(device)
    opt_c = torch.optim.AdamW([{"params": [cmod.log_mul], "lr": 4e-3, "weight_decay": 2e-2}])
    with torch.no_grad():
        best_cv = float(((cmod(vx_s).float() - yo_vl).pow(2).mean() / yo_vl.pow(2).mean()).item())
    best_cs = (cmod.q.detach().cpu().clone(), cmod.log_mul.detach().cpu().clone())
    for stp in range(1, 61):
        cmod.vote_gain = 0.22 if stp > 6 else 0.0
        opt_c.zero_grad(set_to_none=True)
        yc = cmod(tx_s).float()
        loss_c = ((yc - yo_tr).pow(2).mean() / yo_tr.pow(2).mean()) + 0.3 * (1.0 - F.cosine_similarity(yc, yo_tr, dim=-1).mean())
        loss_c.backward()
        opt_c.step()
        if stp > 6:
            cmod.apply_flips(24, 12)
        if stp in (20, 40, 60):
            with torch.no_grad():
                vl = float(((cmod(vx_s).float() - yo_vl).pow(2).mean() / yo_vl.pow(2).mean()).item())
            if vl < best_cv:
                best_cv = vl
                best_cs = (cmod.q.detach().cpu().clone(), cmod.log_mul.detach().cpu().clone())
    with torch.no_grad():
        cmod.q.copy_(best_cs[0].to(device))
        cmod.log_mul.copy_(best_cs[1].to(device))
        ce_snr = round(snr_db(yo_vl, cmod(vx_s).float()), 2)
    _, _, lm_ce = cmod.to_live_module(device)
    dit.condition_embedder = lm_ce.to("cpu")
    print(f"  [Cond PRIMAL] time_embed={te_snr} dB | time_embed_r={ter_snr} dB | Co-Adapted condition_embedder={ce_snr} dB", flush=True)
    del ce_t, cmod, tx_t, tx_s, vx_t, vx_s
    torch.cuda.empty_cache()

    # 5. All 32 Music DiT Blocks: Exact GQA H_128 on self_attn & cross_attn + Isotropic V3_P4_0
    blk_snrs: List[float] = []
    for bi in range(len(dit.layers)):
        blk = dit.layers[bi].to(device, dtype=torch.bfloat16).eval()
        if bi == 0:
            with torch.no_grad():
                xh = torch.randn(1, 24, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                xe = torch.randn(1, 16, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                tb = torch.randn(1, 6, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                pe = _ace_step_rotary_freqs(24, h_dim, cfg.rope_theta, torch.device(device), torch.bfloat16)
                y0 = blk(xh, position_embeddings=pe, temb=tb, encoder_hidden_states=xe)
                apply_mha_vo_hadamard(blk.self_attn.to_v, blk.self_attn.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)
                apply_mha_vo_hadamard(blk.cross_attn.to_v, blk.cross_attn.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)
                y1 = blk(xh, position_embeddings=pe, temb=tb, encoder_hidden_states=xe)
                rsnr = snr_db(y0, y1)
                print(f"  [Verify H_128 Music DiT Block 0] Exact GQA rotation invariance SNR={rsnr:.1f} dB", flush=True)
                assert rsnr > 35.0, f"Music DiT H_128 mismatch: {rsnr}"
        else:
            apply_mha_vo_hadamard(blk.self_attn.to_v, blk.self_attn.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)
            apply_mha_vo_hadamard(blk.cross_attn.to_v, blk.cross_attn.to_out[0], num_heads=n_q, head_dim=h_dim, num_kv_heads=n_kv)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                blk_snrs.append(snr)
                set_submod(blk, mn, lm)
        dit.layers[bi] = blk.to("cpu")
        del blk
        torch.cuda.empty_cache()
        if (bi + 1) % 8 == 0 or bi == len(dit.layers) - 1:
            print(f"  [Music DiT Blocks 0..{bi:2d}] Mean SNR={np.mean(blk_snrs):.2f} dB (min={np.min(blk_snrs):.2f} dB)", flush=True)

    f_bytes = save_prime_safetensors(
        dit,
        out_dit,
        extra_meta={"model": "ACE-Step-1.5-XL-Turbo-DiT-Full-P4-H128-CondPRIMAL", "quant_tier": "359_of_359_Linears_V3_P4_0", "license": "mit"},
    )
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    dit_cfg = AceStepTransformer1DModel.load_config(model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dv = AceStepTransformer1DModel.from_config(dit_cfg)
    st = load_prime_safetensors(dv, out_dit, device="cpu", compute_dtype=torch.bfloat16)
    print(
        f"[Stage C Done] {out_dit} ({round(f_bytes / 1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB, "
        f"{st['modules_4bit']}/359 P4_0, mean block SNR={np.mean(blk_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )
    return {
        **st,
        "file_mb": round(f_bytes / 1e6, 2),
        "cond_end2end_snr_db": round(float(np.mean(cond_raw_snrs)), 2),
        "cond_end2end_cosine": round(float(np.mean(cond_raw_cos)), 4),
        "time_embed_snr_db": te_snr,
        "time_embed_r_snr_db": ter_snr,
        "condition_embedder_snr_db": ce_snr,
        "mean_block_snr_db": round(float(np.mean(blk_snrs)), 2),
        "min_block_snr_db": round(float(np.min(blk_snrs)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="100% Full-Prime-Quant (V3_P4_0) Builder for ACE-Step v1.5 XL Turbo")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-encoders", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    te_out = os.path.join(args.out_dir, "acestep_qwen3_text_enc_full_p4.safetensors")
    ce_out = os.path.join(args.out_dir, "acestep_cond_enc_full_p4.safetensors")
    dit_out = os.path.join(args.out_dir, "acestep_xl_turbo_dit_full_p4.safetensors")

    if args.skip_encoders and os.path.isfile(te_out) and os.path.isfile(ce_out):
        rep_a = {"reused": True, "file_mb": round(os.path.getsize(te_out) / 1e6, 2)}
        rep_b = {"reused": True, "file_mb": round(os.path.getsize(ce_out) / 1e6, 2)}
    else:
        rep_a = build_text_encoder_p4(args.model_path, te_out, device=args.device)
        rep_b = build_condition_encoder_p4(args.model_path, ce_out, device=args.device)
    rep_c = build_acestep_dit_p4(args.model_path, te_out, ce_out, dit_out, device=args.device)

    rep_p = os.path.join(args.out_dir, "prime_quant_acestep_report.json")
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump({"text_encoder_p4": rep_a, "condition_encoder_p4": rep_b, "music_dit_p4": rep_c}, f, indent=2)
    print(f"Saved report -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
