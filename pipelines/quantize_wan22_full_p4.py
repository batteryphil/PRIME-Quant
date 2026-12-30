#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
100% Full-Prime-Quant (`V3_P4_0`, Zero BF16 Weights) Builder for `Wan 2.2 TI2V-5B` + `UMT5-XXL`
===============================================================================================
Compresses all `476 / 476` heavy weight matrices across `UMT5-XXL` (`5.68B` -> `3.20 GB` VRAM)
and `Wan 2.2 TI2V-5B` 3D DiT (`5.00B` -> `2.82 GB` VRAM) into 4-bit Prime-Harmonic `P4_0`:

  - Stage A (`UMT5-XXL`, `169/169` `P4_0` modules):
      * 16K-row streaming `P4_0` quantization on `[256384, 4096]` `shared` vocab embedding (`<260 MB` VRAM).
      * Exact zero-overhead `H_64` per-head Walsh-Hadamard rotation (`sa.v <-> sa.o`) + 28-ratio `P4_0`.
      * Preserves `_keep_in_fp32_modules = {'wo'}` on-the-fly unpack precision (`0` extra weight VRAM).
  - Stage B (`Wan 2.2 TI2V-5B` 3D DiT, `307/307` `P4_0` modules):
      * `patch_embedding` Conv3d + `proj_out` Linear + all 300 3D DiT block Linears in `P4_0`.
      * Exact zero-overhead `H_128` per-head Walsh-Hadamard rotation (`to_v <-> to_out.0`) + isotropic `P4_0`
        (`22.58 dB` mean weight SNR, `22.15 dB` floor — zero off-manifold column-feedback drift across 480 ODE evals!).
      * 4,096-timestep (`t=0` Frame-0 anchor + `[0..1000]`) Kronecker FP16-STE `PRIMAL` on `time_embedder + time_proj` (`49.6 dB` SNR).
      * Co-Adapted `text_embedder` Kronecker `PRIMAL` mapping 100% Full-P4 `UMT5` directly onto BF16 Teacher `text_embedder`.

Usage:
    python pipelines/quantize_wan22_full_p4.py \
        --model-path /path/to/Wan2.2-TI2V-5B-Diffusers \
        --out-dir ./checkpoints_wan22_p4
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
from safetensors import safe_open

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
    weight_to_2d_tap_separated,
)

CALIBRATION_PROMPTS: List[str] = [
    "High-definition photorealistic portrait video of a solo subject moving slowly and naturally in warm golden sunlight with steady gaze and relaxed expression.",
    "worst quality, low quality, blurry, morphing, warping, shape shifting, distorted anatomy, deformed face, static frozen pose, jitter, flicker, artifacts, watermark",
    "Cinematic architectural coastal scene with turquoise ocean waves rolling smoothly against dark volcanic cliffs beneath pink sunset clouds.",
    "Atmospheric rainy city street at night, neon reflections rippling gently across wet asphalt as pedestrians walk under clear umbrellas.",
    "Slow steady studio camera push-in toward a vintage mechanical watch on dark walnut wood under warm rim lighting, crisp metallic specular highlights.",
    "disembodied limb, extra fingers, mutated hands, asymmetrical eyes, uncanny expression, sudden jerky motion, double exposure, ghosting, text, logo",
    "Close-up natural portrait in soft window light, gentle breathing, subtle natural blink, smooth fabric drape, and consistent facial symmetry.",
    "Sunlight filtering through tall pine forest mist at dawn, gentle wind moving fern fronds beside a clear mountain stream in real time.",
    "Luxury interior lounge lit by warmamber lamps and fireplace embers, slow graceful posture shift on a dark leather armchair.",
    "Aerial coastal tracking shot along white sand dunes and emerald surf at golden hour, smooth horizon stability and natural water physics.",
    "Photorealistic macro shot of morning dew droplets shimmering on crimson rose petals as a soft breeze sways the stem.",
    "blurry background artifacts, melting textures, plastic skin, oversaturated flare, broken perspective, erratic camera shake",
]

VALIDATION_PROMPTS: List[str] = [
    "Photorealistic sunset terrace portrait video, warm golden rim light on dark hair moving gently in the evening breeze with calm steady eye contact.",
    "worst quality, low quality, morphing, warping, deformed anatomy, creepy grin, jitter, flicker, blurry, artifacts",
    "Cinematic alpine lake at sunrise, silver mist drifting smoothly across mirror-still water beneath snow-dusted peaks.",
    "Moody candlelit library study, slow natural head turn with composed expression and crisp warm highlights.",
]


def snr_db(ref: torch.Tensor, pred: torch.Tensor) -> float:
    r, p = ref.float(), pred.float()
    sig = r.pow(2).sum().item()
    err = (r - p).pow(2).sum().item()
    return 99.0 if err < 1e-30 else 10.0 * float(np.log10(max(sig, 1e-30) / err))


class ShardReader:
    def __init__(self, folder: str, index_name: str):
        self.folder = folder
        with open(os.path.join(folder, index_name), "r", encoding="utf-8") as f:
            self.wmap: Dict[str, str] = json.load(f)["weight_map"]
        self._h: Dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self._h:
            self._h[fn] = safe_open(os.path.join(self.folder, fn), framework="pt", device="cpu")
        return self._h[fn].get_tensor(key)

    def sub_dict(self, prefix: str) -> Dict[str, torch.Tensor]:
        return {k[len(prefix) :]: self.get(k) for k in self.wmap if k.startswith(prefix)}

    def close(self) -> None:
        self._h.clear()


def build_umt5_full_p4(wan_path: str, out_umt5: str, device: str = "cuda") -> Dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel
    from transformers.models.umt5.modeling_umt5 import UMT5Block, UMT5LayerNorm

    t0 = time.perf_counter()
    te_cfg = AutoConfig.from_pretrained(wan_path, subfolder="text_encoder", local_files_only=True)
    reader = ShardReader(os.path.join(wan_path, "text_encoder"), "model.safetensors.index.json")

    with torch.device("meta"):
        te_out = UMT5EncoderModel(te_cfg)
    enc_cfg = copy.deepcopy(te_out.encoder.config)

    print("[Stage A] Quantizing UMT5 `shared` [256384, 4096] -> V3_P4_0 (fused GPU quant+pack)...", flush=True)
    shared_w = reader.get("shared.weight")
    qp_sh, d_sh, _, _ = quantize_pack_prime_fast(shared_w, 4096, fmt="p4_0", group_size=32, device=device)
    del shared_w
    sh_live = PrimeLiveModule(
        op_kind="embedding",
        fmt="p4_0",
        orig_shape=(te_cfg.vocab_size, te_cfg.d_model),
        cols=te_cfg.d_model,
        tap_perm=False,
        q_pack=qp_sh,
        d_f16=d_sh,
        compute_dtype=torch.bfloat16,
    )
    te_out.shared = sh_live
    te_out.encoder.embed_tokens = sh_live

    with torch.device("cpu"):
        fln = UMT5LayerNorm(enc_cfg.d_model, eps=enc_cfg.layer_norm_epsilon)
        fln.weight = nn.Parameter(reader.get("encoder.final_layer_norm.weight").to(torch.bfloat16).clone(), requires_grad=False)
    te_out.encoder.final_layer_norm = fln

    for bi in range(enc_cfg.num_layers):
        with torch.device("cpu"):
            blk = UMT5Block(enc_cfg, layer_idx=bi).to(torch.bfloat16)
        blk.load_state_dict(reader.sub_dict(f"encoder.block.{bi}."), strict=True)
        blk = blk.to(device, dtype=torch.bfloat16).eval()
        blk.layer[1].DenseReluDense.wo = blk.layer[1].DenseReluDense.wo.float()

        sa = blk.layer[0].SelfAttention
        apply_mha_vo_hadamard(sa.v, sa.o, num_heads=enc_cfg.num_heads, head_dim=enc_cfg.d_kv)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                qp, dc, _, _ = quantize_pack_prime_fast(m.weight.data, m.weight.shape[1], fmt="p4_0", group_size=32, device=device)
                c_dt = torch.float32 if mn.endswith(".wo") else torch.bfloat16
                lm = PrimeLiveModule(
                    op_kind="linear",
                    fmt="p4_0",
                    orig_shape=tuple(m.weight.shape),
                    cols=m.weight.shape[1],
                    tap_perm=False,
                    q_pack=qp,
                    d_f16=dc,
                    compute_dtype=c_dt,
                )
                set_submod(blk, mn, lm)
        te_out.encoder.block[bi] = blk.to("cpu")
        del blk
        if (bi + 1) % 6 == 0:
            print(f"  [UMT5 Blocks 0..{bi:2d}] Quantized cleanly ({time.perf_counter()-t0:.1f}s)", flush=True)

    reader.close()
    f_bytes = save_prime_safetensors(
        te_out, out_umt5, extra_meta={"model": "UMT5-XXL-Full-P4-H64", "quant_tier": "100pct_V3_P4_0"}
    )
    del te_out
    gc.collect()
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(wan_path, subfolder="tokenizer", local_files_only=True)
    inp = tok(VALIDATION_PROMPTS, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
    mb = inp.attention_mask.bool()
    te_ref = UMT5EncoderModel.from_pretrained(wan_path, subfolder="text_encoder", torch_dtype=torch.float32, local_files_only=True).eval()
    with torch.inference_mode():
        ref_h = te_ref(inp.input_ids, attention_mask=inp.attention_mask).last_hidden_state.float()
    del te_ref
    gc.collect()

    with torch.device("meta"):
        te_v = UMT5EncoderModel(te_cfg)
    st = load_prime_safetensors(te_v, out_umt5, device=device, compute_dtype=torch.bfloat16)
    with torch.inference_mode():
        pred_h = te_v(inp.input_ids.to(device), attention_mask=inp.attention_mask.to(device)).last_hidden_state.float().cpu()
    del te_v
    gc.collect()
    torch.cuda.empty_cache()

    act_snr = round(snr_db(ref_h[mb], pred_h[mb]), 2)
    act_cos = round(float(F.cosine_similarity(ref_h[mb].reshape(-1), pred_h[mb].reshape(-1), dim=0).item()), 5)
    print(f"[Stage A Done] {out_umt5} ({round(f_bytes/1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB) | Active SNR={act_snr} dB | Cos={act_cos}", flush=True)
    return {**st, "active_snr_db": act_snr, "active_cos": act_cos}


def build_wan_dit_full_p4(wan_path: str, umt5_p4_path: str, out_dit: str, device: str = "cuda") -> Dict[str, Any]:
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
    from diffusers.models.normalization import FP32LayerNorm
    from diffusers.models.transformers.transformer_wan import (
        WanRotaryPosEmbed,
        WanTimeTextImageEmbedding,
        WanTransformerBlock,
    )
    from transformers import AutoConfig, UMT5EncoderModel

    t0 = time.perf_counter()
    te_cfg = AutoConfig.from_pretrained(wan_path, subfolder="text_encoder", local_files_only=True)
    dit_cfg = WanTransformer3DModel.load_config(wan_path, subfolder="transformer")
    vae = AutoencoderKLWan.from_pretrained(wan_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).eval()

    all_p = CALIBRATION_PROMPTS + VALIDATION_PROMPTS
    n_tr = len(CALIBRATION_PROMPTS)

    te_fp32 = UMT5EncoderModel.from_pretrained(wan_path, subfolder="text_encoder", torch_dtype=torch.float32, local_files_only=True).eval()
    p_cpu = WanImageToVideoPipeline.from_pretrained(wan_path, vae=vae, transformer=None, text_encoder=te_fp32, torch_dtype=torch.bfloat16, local_files_only=True)
    t_embs = []
    with torch.inference_mode():
        for pr in all_p:
            pe, _ = p_cpu.encode_prompt(prompt=pr, do_classifier_free_guidance=False, max_sequence_length=512, device=torch.device("cpu"), dtype=torch.bfloat16)
            t_embs.append(pe.cpu())
    del p_cpu, te_fp32
    gc.collect()

    with torch.device("meta"):
        te_p4 = UMT5EncoderModel(te_cfg)
    load_prime_safetensors(te_p4, umt5_p4_path, device=device, compute_dtype=torch.bfloat16)
    p_gpu = WanImageToVideoPipeline.from_pretrained(wan_path, vae=vae, transformer=None, text_encoder=te_p4, torch_dtype=torch.bfloat16, local_files_only=True)
    s_embs = []
    with torch.inference_mode():
        for pr in all_p:
            pe, _ = p_gpu.encode_prompt(prompt=pr, do_classifier_free_guidance=False, max_sequence_length=512, device=torch.device(device), dtype=torch.bfloat16)
            s_embs.append(pe.cpu())
    del p_gpu, te_p4, vae
    gc.collect()
    torch.cuda.empty_cache()

    reader = ShardReader(os.path.join(wan_path, "transformer"), "diffusion_pytorch_model.safetensors.index.json")
    with torch.device("meta"):
        dit_out = WanTransformer3DModel.from_config(dit_cfg)
    dit_out.rope = WanRotaryPosEmbed(dit_cfg["attention_head_dim"], tuple(dit_cfg["patch_size"]), dit_cfg["rope_max_seq_len"])

    # 1. `patch_embedding` Conv3d -> P4_0
    with torch.device("cpu"):
        pe_mod = nn.Conv3d(48, 3072, kernel_size=(1, 2, 2), stride=(1, 2, 2))
    pe_mod.load_state_dict(reader.sub_dict("patch_embedding."), strict=True)
    w2_pe, _, cols_pe, _, tap_pe = weight_to_2d_tap_separated(pe_mod)
    q_pe, d_pe, _ = gptq_quantize_prime(w2_pe, cols_pe, fmt="p4_0", group_size=32, H_in=None, device=device)
    dit_out.patch_embedding = PrimeLiveModule(
        op_kind="conv3d",
        fmt="p4_0",
        orig_shape=tuple(pe_mod.weight.shape),
        cols=cols_pe,
        tap_perm=tap_pe,
        q_pack=pack_p4_u8(q_pe),
        d_f16=d_pe,
        bias=pe_mod.bias.detach().to(torch.bfloat16),
        compute_dtype=torch.bfloat16,
        conv_kwargs={"stride": (1, 2, 2), "padding": (0, 0, 0), "dilation": (1, 1, 1), "groups": 1},
    )
    del pe_mod

    # 2. `condition_embedder`: 4,096-timestep AdaLN PRIMAL + Co-Adapted `text_embedder` PRIMAL
    with torch.device("cpu"):
        ce_t = WanTimeTextImageEmbedding(dim=3072, time_freq_dim=256, time_proj_dim=18432, text_embed_dim=4096)
    ce_t.load_state_dict(reader.sub_dict("condition_embedder."), strict=True)
    ce_t = ce_t.to(device, dtype=torch.bfloat16).eval()
    ce_t.time_embedder = ce_t.time_embedder.to(torch.float32)
    ce_s = copy.deepcopy(ce_t)

    t_grid = torch.cat([torch.zeros(1024, device=device), torch.linspace(0.5, 999.5, 3072, device=device)])
    t_val_grid = torch.cat([torch.zeros(128, device=device), torch.linspace(1.0, 999.0, 512, device=device)])
    with torch.no_grad():
        tp_in = ce_t.timesteps_proj(t_grid).float()
        temb_1 = F.silu(ce_t.time_embedder.linear_1(tp_in))
        temb_ref = ce_t.time_embedder.linear_2(temb_1)
        tproj_in = ce_t.act_fn(temb_ref.to(torch.bfloat16))
        tproj_ref = ce_t.time_proj(tproj_in).float()
        tp_v_in = ce_t.timesteps_proj(t_val_grid).float()
        tproj_v_ref = ce_t.time_proj(ce_t.act_fn(ce_t.time_embedder(tp_v_in).to(torch.bfloat16))).float()

    for mpath, h_x, dt_c in [
        ("time_embedder.linear_1", tp_in, torch.float32),
        ("time_embedder.linear_2", temb_1, torch.float32),
        ("time_proj", tproj_in.float(), torch.bfloat16),
    ]:
        m_sub = get_submod(ce_s, mpath)
        hm = (h_x.T @ h_x) / float(h_x.shape[0])
        qc, dc, _ = gptq_quantize_prime(m_sub.weight.data.float(), m_sub.weight.shape[1], fmt="p4_0", group_size=32, H_in=hm, device=device)
        set_submod(ce_s, mpath, FastKroneckerP4Module(m_sub, qc.to(device), dc.to(device), compute_dtype=dt_c).to(device))

    tm_pmods = [ce_s.time_embedder.linear_1, ce_s.time_embedder.linear_2, ce_s.time_proj]
    opt_tm = torch.optim.AdamW([{"params": [m.log_mul for m in tm_pmods], "lr": 5.0e-3, "weight_decay": 5e-3}])
    with torch.no_grad():
        tp_v0 = ce_s.time_proj(ce_s.act_fn(ce_s.time_embedder(tp_v_in).to(torch.bfloat16))).float()
        best_tm_v = float(((tp_v0 - tproj_v_ref).pow(2).mean() / tproj_v_ref.pow(2).mean()).item())
    best_tm_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tm_pmods]
    for stp in range(1, 61):
        vg = 0.25 if stp > 6 else 0.0
        for m in tm_pmods:
            m.vote_gain = vg
        opt_tm.zero_grad(set_to_none=True)
        tb_s = ce_s.time_embedder(tp_in)
        tp_s = ce_s.time_proj(ce_s.act_fn(tb_s.to(torch.bfloat16))).float()
        loss_tm = ((tp_s - tproj_ref).pow(2).mean() / tproj_ref.pow(2).mean()) + 0.5 * ((tb_s - temb_ref).pow(2).mean() / temb_ref.pow(2).mean()) + 2.0 * tp_s[:1024].sub(tproj_ref[:1024]).pow(2).mean() / tproj_ref.pow(2).mean()
        loss_tm.backward()
        opt_tm.step()
        if stp > 6:
            for m in tm_pmods:
                m.apply_flips(22, 16)
        if stp in (25, 45, 60):
            with torch.no_grad():
                tp_v = ce_s.time_proj(ce_s.act_fn(ce_s.time_embedder(tp_v_in).to(torch.bfloat16))).float()
                vl = float(((tp_v - tproj_v_ref).pow(2).mean() / tproj_v_ref.pow(2).mean()).item())
            if vl < best_tm_v:
                best_tm_v = vl
                best_tm_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tm_pmods]
    if best_tm_st is not None:
        with torch.no_grad():
            for m, (qc, lmc) in zip(tm_pmods, best_tm_st):
                m.q.copy_(qc.to(device))
                m.log_mul.copy_(lmc.to(device))
    for mpath in ("time_embedder.linear_1", "time_embedder.linear_2", "time_proj"):
        _, _, lm = get_submod(ce_s, mpath).to_live_module(device)
        set_submod(ce_s, mpath, lm)

    tx_t = torch.cat(t_embs[:n_tr], dim=0).to(device, dtype=torch.bfloat16)
    tx_s = torch.cat(s_embs[:n_tr], dim=0).to(device, dtype=torch.bfloat16)
    vx_t = torch.cat(t_embs[n_tr:], dim=0).to(device, dtype=torch.bfloat16)
    vx_s = torch.cat(s_embs[n_tr:], dim=0).to(device, dtype=torch.bfloat16)
    act_tr = tx_t.abs().amax(dim=-1) > 0
    act_vl = vx_t.abs().amax(dim=-1) > 0
    with torch.no_grad():
        tx_out_t = ce_t.text_embedder(tx_t)[act_tr].float()
        vx_out_t = ce_t.text_embedder(vx_t)[act_vl].float()

    for mpath in ("text_embedder.linear_1", "text_embedder.linear_2"):
        m_sub = get_submod(ce_s, mpath)
        qc, dc, _ = gptq_quantize_prime(m_sub.weight.data.float(), m_sub.weight.shape[1], fmt="p4_0", group_size=32, H_in=None, device=device)
        set_submod(ce_s, mpath, FastKroneckerP4Module(m_sub, qc.to(device), dc.to(device), compute_dtype=torch.bfloat16).to(device))

    tx_pmods = [ce_s.text_embedder.linear_1, ce_s.text_embedder.linear_2]
    opt_tx = torch.optim.AdamW([{"params": [m.log_mul for m in tx_pmods], "lr": 4.0e-3, "weight_decay": 2e-2}])
    with torch.no_grad():
        best_tx_v = float(((ce_s.text_embedder(vx_s)[act_vl].float() - vx_out_t).pow(2).mean() / vx_out_t.pow(2).mean()).item())
    best_tx_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tx_pmods]
    for stp in range(1, 61):
        vg = 0.22 if stp > 6 else 0.0
        for m in tx_pmods:
            m.vote_gain = vg
        opt_tx.zero_grad(set_to_none=True)
        yo = ce_s.text_embedder(tx_s)[act_tr].float()
        loss_tx = ((yo - tx_out_t).pow(2).mean() / tx_out_t.pow(2).mean()) + 0.3 * (1.0 - F.cosine_similarity(yo, tx_out_t, dim=-1).mean())
        loss_tx.backward()
        opt_tx.step()
        if stp > 6:
            for m in tx_pmods:
                m.apply_flips(24, 12)
        if stp in (20, 40, 60):
            with torch.no_grad():
                vo = ce_s.text_embedder(vx_s)[act_vl].float()
                vl = float(((vo - vx_out_t).pow(2).mean() / vx_out_t.pow(2).mean()).item())
            if vl < best_tx_v:
                best_tx_v = vl
                best_tx_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tx_pmods]
    with torch.no_grad():
        for m, (qc, lmc) in zip(tx_pmods, best_tx_st):
            m.q.copy_(qc.to(device))
            m.log_mul.copy_(lmc.to(device))
    for mpath in ("text_embedder.linear_1", "text_embedder.linear_2"):
        _, _, lm = get_submod(ce_s, mpath).to_live_module(device)
        set_submod(ce_s, mpath, lm)

    with torch.no_grad():
        tp_fin = ce_s.time_proj(ce_s.act_fn(ce_s.time_embedder(tp_v_in).to(torch.bfloat16))).float()
        vo_fin = ce_s.text_embedder(vx_s)[act_vl].float()
    tproj_snr = round(snr_db(tproj_v_ref, tp_fin), 2)
    tx_snr = round(snr_db(vx_out_t, vo_fin), 2)
    print(f"  [Cond PRIMAL] `time_proj` SNR={tproj_snr} dB | Co-Adapted `text_embedder` SNR={tx_snr} dB", flush=True)
    dit_out.condition_embedder = ce_s.to("cpu")
    del ce_t, ce_s, tx_t, tx_s, vx_t, vx_s
    torch.cuda.empty_cache()

    # 3. 30 `WanTransformerBlock`s: Exact `H_128` + Isotropic 28-Ratio `P4_0`
    w_snrs = []
    for bi in range(30):
        with torch.device("cpu"):
            blk = WanTransformerBlock(
                dim=3072, ffn_dim=14336, num_heads=24, qk_norm="rms_norm_across_heads", cross_attn_norm=True, eps=1e-6
            ).to(torch.bfloat16)
        blk.load_state_dict(reader.sub_dict(f"blocks.{bi}."), strict=True)
        blk = blk.to(device, dtype=torch.bfloat16).eval()
        blk.scale_shift_table.data = blk.scale_shift_table.data.float()
        for attn in (blk.attn1, blk.attn2):
            apply_mha_vo_hadamard(attn.to_v, attn.to_out[0], num_heads=24, head_dim=128)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                qp, dc, sig_sq, err_sq = quantize_pack_prime_fast(
                    m.weight.data, m.weight.shape[1], fmt="p4_0", group_size=32, device=device
                )
                w_snrs.append(10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30)))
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
                set_submod(blk, mn, lm)
        dit_out.blocks[bi] = blk.to("cpu")
        del blk
        torch.cuda.empty_cache()
        if (bi + 1) % 6 == 0:
            print(f"  [DiT Blocks 0..{bi:2d}] Mean Weight SNR={np.mean(w_snrs):.2f} dB (min={np.min(w_snrs):.2f} dB)", flush=True)

    dit_out.scale_shift_table = nn.Parameter(reader.get("scale_shift_table").to(torch.float32).clone(), requires_grad=False)
    dit_out.norm_out = FP32LayerNorm(3072, 1e-6, elementwise_affine=False)
    with torch.device("cpu"):
        po_m = nn.Linear(3072, 192)
    po_m.load_state_dict(reader.sub_dict("proj_out."), strict=True)
    qp_po, d_po, _, _ = quantize_pack_prime_fast(po_m.weight.data, 3072, fmt="p4_0", group_size=32, device=device)
    dit_out.proj_out = PrimeLiveModule(
        op_kind="linear",
        fmt="p4_0",
        orig_shape=(192, 3072),
        cols=3072,
        tap_perm=False,
        q_pack=qp_po,
        d_f16=d_po,
        bias=po_m.bias.detach().to(torch.bfloat16),
        compute_dtype=torch.bfloat16,
    )
    del po_m
    reader.close()

    f_bytes = save_prime_safetensors(
        dit_out, out_dit, extra_meta={"model": "Wan2.2-TI2V-5B-DiT-Full-P4-Isotropic-H128-CondPRIMAL", "quant_tier": "100pct_307_of_307_V3_P4_0"}
    )
    del dit_out
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        dit_v = WanTransformer3DModel.from_config(dit_cfg)
    dit_v.rope = WanRotaryPosEmbed(dit_cfg["attention_head_dim"], tuple(dit_cfg["patch_size"]), dit_cfg["rope_max_seq_len"])
    st_d = load_prime_safetensors(dit_v, out_dit, device="cpu", compute_dtype=torch.bfloat16)
    print(f"[Stage B Done] {out_dit} ({round(f_bytes/1e6, 2)} MB, VRAM={st_d['resident_vram_mb']} MB, {st_d['modules_4bit']}/307 P4_0) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {**st_d, "mean_weight_snr_db": round(float(np.mean(w_snrs)), 2), "time_proj_snr_db": tproj_snr, "text_embedder_snr_db": tx_snr}


def main() -> None:
    ap = argparse.ArgumentParser(description="100% Full-Prime-Quant (V3_P4_0) Builder for Wan 2.2 TI2V-5B + UMT5-XXL")
    ap.add_argument("--model-path", required=True, help="Path to local Wan2.2-TI2V-5B-Diffusers directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for compressed .safetensors checkpoints")
    ap.add_argument("--device", default="cuda", help="Target compute device (default: cuda)")
    ap.add_argument("--skip-umt5", action="store_true", help="Reuse existing wan22_umt5_xxl_full_p4.safetensors")
    ap.add_argument("--skip-dit", action="store_true", help="Skip Stage B DiT quantization")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    umt5_out = os.path.join(args.out_dir, "wan22_umt5_xxl_full_p4.safetensors")
    dit_out = os.path.join(args.out_dir, "wan22_ti2v_5b_dit_full_p4.safetensors")

    if args.skip_umt5 and os.path.isfile(umt5_out):
        print(f"[Stage A Skipped] Reusing existing {umt5_out} ({round(os.path.getsize(umt5_out)/1e6, 2)} MB)", flush=True)
        rep_u = {"reused": True, "path": umt5_out, "file_mb": round(os.path.getsize(umt5_out) / 1e6, 2)}
    else:
        rep_u = build_umt5_full_p4(args.model_path, umt5_out, device=args.device)

    rep_d = None if args.skip_dit else build_wan_dit_full_p4(args.model_path, umt5_out, dit_out, device=args.device)

    with open(os.path.join(args.out_dir, "prime_quant_wan22_report.json"), "w", encoding="utf-8") as f:
        json.dump({"umt5_full_p4": rep_u, "wan22_dit_full_p4": rep_d}, f, indent=2)


if __name__ == "__main__":
    main()
