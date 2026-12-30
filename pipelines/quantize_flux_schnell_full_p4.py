#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
100% Full-Prime-Quant (`V3_P4_0`, Zero BF16 Linear Weights) Builder for
`FLUX.1-schnell` (12B MMDiT) + `T5-XXL` (4.76B) — Apache-2.0
=======================================================================
Compresses all `671 / 671` heavy weight matrices across `T5-XXL` (`9.52 GB` -> `~2.45 GB`)
and `FLUX.1-schnell` 12B MMDiT (`23.80 GB` -> `~6.72 GB`) into 4-bit Prime-Harmonic `P4_0`:

  - Stage A (`T5-XXL`, `169 / 169` `P4_0` modules):
      * Streaming `P4_0` on `[32128, 4096]` `shared` vocab embedding.
      * Exact zero-overhead `H_64` per-head Walsh-Hadamard rotation (`SelfAttention.v <-> SelfAttention.o`) + `P4_0`.
      * Preserves FP32 on-the-fly unpack precision on `wo` (`0` extra weight VRAM).
  - Stage B (`FLUX.1-schnell` 12B MMDiT, `502 / 502` `P4_0` modules):
      * Exact zero-overhead `H_128` joint-attention Walsh-Hadamard rotation on all 19 dual-stream blocks
        (`to_v`, `add_v_proj` <-> `to_out.0`, `to_add_out`) AND all 38 single-stream blocks
        (`attn.to_v` <-> `proj_out[:, :3072]`) — mathematically verified exact before quantization!
      * Dense-schedule `PRIMAL` calibration on `time_text_embed` (heavily weighting FLUX.1-schnell's
        4-step sigmas `[1000, 750, 500, 250]` + `[1..1000]` + real CLIP pooled embeddings).
      * Co-Adapted Kronecker `PRIMAL` on `context_embedder` mapping 100% Full-P4 `T5-XXL` directly
        onto the BF16 Teacher `context_embedder` outputs.
      * Streams every block from safetensors shards (`<2 GB` peak quantization VRAM!).

Usage:
    python pipelines/quantize_flux_schnell_full_p4.py \
        --model-path /path/to/unsloth--FLUX.1-schnell \
        --out-dir /data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant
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
    build_hadamard_f64,
    get_submod,
    gptq_quantize_prime,
    load_prime_safetensors,
    quantize_pack_prime_fast,
    save_prime_safetensors,
    set_submod,
)

CALIBRATION_PROMPTS: List[str] = [
    "Photorealistic close-up portrait of a weathered sailor in golden hour light, sharp skin pores, natural iris reflections, 85mm lens.",
    "A glowing neon sign reading 'PRIME-QUANT' mounted on a wet brick alleyway wall at night, crisp typography, puddles reflecting magenta and cyan.",
    "Grand Gothic stone cathedral interior with vaulted arches, stained glass light beams cutting through incense dust, architectural photography.",
    "Macro wildlife photograph of an emerald hummingbird hovering beside a bright hibiscus blossom, razor-sharp feathers and water droplets.",
    "A master watchmaker's hands holding fine brass tweezers assembling tiny mechanical watch gears on a walnut desk, warm overhead lamp.",
    "Cinematic wide shot of a six-wheeled planetary exploration rover climbing a red Martian ridge under a dusty amber sky.",
    "Studio product photography of a matte black espresso machine next to a ceramic latte cup on marble countertop, soft diffused lighting.",
    "Autumn mountain valley with a winding turquoise river, golden aspens, snow-dusted granite peaks, crisp dramatic clouds, National Geographic style.",
    "Oil painting of a wooden tall ship battling towering dark blue ocean waves under storm lightning, rich impasto brushwork.",
    "Minimalist modern Scandinavian living room with oak floors, floor-to-ceiling windows overlooking a pine forest, natural morning sunlight.",
    "Vibrant street food market in Osaka at dusk, steam rising from sizzling grills, crisp Japanese paper lanterns, candid documentary photography.",
    "High-fashion editorial shot in a sunlit concrete gallery, flowing cobalt silk coat, crisp shadows and fabric texture, medium format film.",
]

VALIDATION_PROMPTS: List[str] = [
    "Photorealistic portrait of a young woman smiling naturally in soft overcast window light, crisp eyes, fine hair strands, 50mm f/1.8.",
    "A vintage roadside diner sign spelling 'OPEN 24 HOURS' glowing under a twilight desert sky, ultra sharp letters and chrome trim.",
    "Detailed botanical illustration of wild lavender and honeybees on textured cream watercolor paper, clean fine ink outlines.",
    "Aerial photograph of turquoise coral reefs surrounding a white sand island at noon, crystal clear water caustics.",
]


def snr_db(ref: torch.Tensor, pred: torch.Tensor) -> float:
    r, p = ref.float(), pred.float()
    sig = r.pow(2).sum().item()
    err = (r - p).pow(2).sum().item()
    return 99.0 if err < 1e-30 else 10.0 * float(np.log10(max(sig, 1e-30) / err))


class ShardReader:
    def __init__(self, folder: str, index_name: str):
        self.folder = folder
        idx_path = os.path.join(folder, index_name)
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.wmap: Dict[str, str] = json.load(f)["weight_map"]
        else:
            # Single safetensors file fallback
            sf_files = [fn for fn in os.listdir(folder) if fn.endswith(".safetensors")]
            assert sf_files, f"No safetensors found in {folder}"
            fn = sf_files[0]
            with safe_open(os.path.join(folder, fn), framework="pt", device="cpu") as f:
                self.wmap = {k: fn for k in f.keys()}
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


def apply_flux_dual_vo_hadamard(attn: nn.Module, num_heads: int = 24, head_dim: int = 128) -> None:
    """
    Exact FP64 per-head Walsh-Hadamard rotation for FLUX Joint Attention:
    Because image values (`to_v`) and text values (`add_v_proj`) concatenate along sequence
    before multi-head attention and split after attention into `to_out[0]` and `to_add_out`,
    applying the identical `H_128` to BOTH value projections (rows+bias) and BOTH output
    projections (cols) cancels identically (`H_128^T H_128 = I`) with zero runtime overhead!
    """
    apply_mha_vo_hadamard(attn.to_v, attn.to_out[0], num_heads=num_heads, head_dim=head_dim)
    apply_mha_vo_hadamard(attn.add_v_proj, attn.to_add_out, num_heads=num_heads, head_dim=head_dim)


def apply_flux_single_vo_hadamard(blk: nn.Module, num_heads: int = 24, head_dim: int = 128) -> None:
    """
    Exact FP64 per-head Walsh-Hadamard rotation for FLUX Single-Stream blocks:
    `proj_out` consumes `cat([attn_output (3072), mlp_hidden_states (12288)], dim=-1)`,
    so rotating `attn.to_v` rows+bias by `H_128` and the first `3072` input columns of
    `proj_out` by `H_128` cancels identically with zero runtime overhead!
    """
    dim = num_heads * head_dim
    v_proj = blk.attn.to_v
    o_proj = blk.proj_out
    dev = v_proj.weight.device
    hd = build_hadamard_f64(head_dim, device=dev)

    wv = v_proj.weight.data.double().view(num_heads, head_dim, -1)
    v_proj.weight.data.copy_(
        torch.einsum("ij,hjk->hik", hd, wv).reshape(dim, -1).to(v_proj.weight.dtype)
    )
    if v_proj.bias is not None:
        bv = v_proj.bias.data.double().view(num_heads, head_dim)
        v_proj.bias.data.copy_((bv @ hd.t()).reshape(-1).to(v_proj.bias.dtype))

    wo_attn = o_proj.weight.data[:, :dim].double().view(-1, num_heads, head_dim)
    o_proj.weight.data[:, :dim].copy_(
        torch.einsum("ohj,ij->ohi", wo_attn, hd).reshape(-1, dim).to(o_proj.weight.dtype)
    )


def build_t5_xxl_full_p4(flux_path: str, out_t5: str, device: str = "cuda") -> Dict[str, Any]:
    from transformers import T5Config, T5EncoderModel
    from transformers.models.t5.modeling_t5 import T5Block, T5LayerNorm

    t0 = time.perf_counter()
    te_cfg = T5Config.from_pretrained(flux_path, subfolder="text_encoder_2", local_files_only=True)
    reader = ShardReader(os.path.join(flux_path, "text_encoder_2"), "model.safetensors.index.json")

    with torch.device("meta"):
        te_out = T5EncoderModel(te_cfg)
    enc_cfg = copy.deepcopy(te_out.encoder.config)

    print(f"[Stage A] Quantizing T5-XXL `shared` [{te_cfg.vocab_size}, {te_cfg.d_model}] -> V3_P4_0...", flush=True)
    shared_w = reader.get("shared.weight")
    qp_sh, d_sh, _, _ = quantize_pack_prime_fast(shared_w, te_cfg.d_model, fmt="p4_0", group_size=32, device=device)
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
        fln = T5LayerNorm(te_cfg.d_model, eps=te_cfg.layer_norm_epsilon)
    fln.load_state_dict(reader.sub_dict("encoder.final_layer_norm."), strict=True)
    te_out.encoder.final_layer_norm = fln.to(torch.bfloat16)

    w_snrs: List[float] = []
    for bi in range(te_cfg.num_layers):
        with torch.device("cpu"):
            blk = T5Block(enc_cfg, has_relative_attention_bias=(bi == 0)).to(torch.bfloat16)
        blk.load_state_dict(reader.sub_dict(f"encoder.block.{bi}."), strict=True)
        blk = blk.to(device, dtype=torch.bfloat16).eval()

        sa = blk.layer[0].SelfAttention
        apply_mha_vo_hadamard(sa.v, sa.o, num_heads=te_cfg.num_heads, head_dim=te_cfg.d_kv)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                qp, dc, sig_sq, err_sq = quantize_pack_prime_fast(
                    m.weight.data, m.weight.shape[1], fmt="p4_0", group_size=32, device=device
                )
                w_snrs.append(10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30)))
                c_dt = torch.float32 if mn.endswith(".wo") else torch.bfloat16
                lm = PrimeLiveModule(
                    op_kind="linear",
                    fmt="p4_0",
                    orig_shape=tuple(m.weight.shape),
                    cols=m.weight.shape[1],
                    tap_perm=False,
                    q_pack=qp,
                    d_f16=dc,
                    bias=None,
                    compute_dtype=c_dt,
                )
                set_submod(blk, mn, lm)
        te_out.encoder.block[bi] = blk.to("cpu")
        del blk
        torch.cuda.empty_cache()
        if (bi + 1) % 6 == 0:
            print(f"  [T5-XXL Blocks 0..{bi:2d}] Mean Weight SNR={np.mean(w_snrs):.2f} dB (min={np.min(w_snrs):.2f} dB)", flush=True)

    reader.close()
    f_bytes = save_prime_safetensors(
        te_out,
        out_t5,
        extra_meta={"model": "T5-XXL-FLUX-Full-P4-H64", "quant_tier": "100pct_169_of_169_V3_P4_0", "license": "apache-2.0"},
    )
    del te_out
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        te_v = T5EncoderModel(te_cfg)
    st = load_prime_safetensors(te_v, out_t5, device="cpu", compute_dtype=torch.bfloat16)
    print(
        f"[Stage A Done] {out_t5} ({round(f_bytes / 1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB, "
        f"{st['modules_4bit']}/169 P4_0, mean SNR={np.mean(w_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )
    return {**st, "file_mb": round(f_bytes / 1e6, 2), "mean_weight_snr_db": round(float(np.mean(w_snrs)), 2)}


def _pack_linear_p4(m: nn.Linear, device: str, use_gptq: bool = False, H_in: torch.Tensor | None = None) -> tuple[PrimeLiveModule, float]:
    if use_gptq:
        q_i8, dc, w_hat = gptq_quantize_prime(
            m.weight.data.float(), m.weight.shape[1], fmt="p4_0", group_size=32, H_in=H_in, device=device
        )
        from prime_quant import pack_p4_u8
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


def build_flux_dit_full_p4(flux_path: str, out_t5: str, out_dit: str, device: str = "cuda") -> Dict[str, Any]:
    from diffusers import FluxTransformer2DModel
    from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings, FluxPosEmbed
    from diffusers.models.normalization import AdaLayerNormContinuous
    from diffusers.models.transformers.transformer_flux import FluxSingleTransformerBlock, FluxTransformerBlock
    from transformers import CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

    t0 = time.perf_counter()
    print("\n[Stage B] Collecting Teacher vs. Full-P4 T5-XXL + CLIP embeddings for Co-Adapted PRIMAL...", flush=True)
    all_prompts = CALIBRATION_PROMPTS + VALIDATION_PROMPTS
    n_tr = len(CALIBRATION_PROMPTS)

    # 1a. CLIP pooled embeddings (tiny 246 MB model)
    clip_tok = CLIPTokenizer.from_pretrained(flux_path, subfolder="tokenizer", local_files_only=True)
    clip_enc = CLIPTextModel.from_pretrained(
        flux_path, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    pooled_list = []
    with torch.no_grad():
        for p in all_prompts:
            inp = clip_tok(p, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
            po = clip_enc(**inp).pooler_output.float().cpu()
            pooled_list.append(po)
    del clip_enc
    torch.cuda.empty_cache()

    # 1b. BF16 Teacher T5-XXL embeddings
    t5_tok = T5TokenizerFast.from_pretrained(flux_path, subfolder="tokenizer_2", local_files_only=True)
    t5_cfg = T5Config.from_pretrained(flux_path, subfolder="text_encoder_2", local_files_only=True)
    t5_t = T5EncoderModel.from_pretrained(
        flux_path, subfolder="text_encoder_2", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    t_embs, masks = [], []
    with torch.no_grad():
        for p in all_prompts:
            inp = t5_tok(p, padding="max_length", max_length=256, truncation=True, return_tensors="pt").to(device)
            t_embs.append(t5_t(inp.input_ids)[0].float().cpu())
            masks.append(inp.attention_mask.bool().cpu())
    del t5_t
    gc.collect()
    torch.cuda.empty_cache()

    # 1c. Full-P4 Student T5-XXL embeddings
    with torch.device("meta"):
        t5_s = T5EncoderModel(t5_cfg)
    load_prime_safetensors(t5_s, out_t5, device=device, compute_dtype=torch.bfloat16)
    t5_s.eval()
    s_embs = []
    with torch.no_grad():
        for p in all_prompts:
            inp = t5_tok(p, padding="max_length", max_length=256, truncation=True, return_tensors="pt").to(device)
            s_embs.append(t5_s(inp.input_ids)[0].float().cpu())
    del t5_s
    gc.collect()
    torch.cuda.empty_cache()

    t5_emb_snr = round(snr_db(torch.cat(t_embs, dim=0), torch.cat(s_embs, dim=0)), 2)
    print(f"  [T5-XXL Full-P4 End-to-End Embedding SNR vs BF16] {t5_emb_snr} dB", flush=True)

    # 2. Construct meta FluxTransformer2DModel & shard reader
    dit_cfg = FluxTransformer2DModel.load_config(flux_path, subfolder="transformer", local_files_only=True)
    reader = ShardReader(os.path.join(flux_path, "transformer"), "diffusion_pytorch_model.safetensors.index.json")

    with torch.device("meta"):
        dit_out = FluxTransformer2DModel.from_config(dit_cfg)
    dit_out.pos_embed = FluxPosEmbed(theta=10000, axes_dim=tuple(dit_cfg.get("axes_dims_rope", (16, 56, 56))))

    dim = int(dit_cfg["num_attention_heads"]) * int(dit_cfg["attention_head_dim"])  # 24 * 128 = 3072
    n_heads = int(dit_cfg["num_attention_heads"])
    head_dim = int(dit_cfg["attention_head_dim"])

    # 3. `time_text_embed` PRIMAL Calibration (dense FLUX.1-schnell schedule + CLIP pooled embeddings)
    print("  [Cond PRIMAL] Calibrating `time_text_embed` (timestep + CLIP pooled embedder)...", flush=True)
    with torch.device("cpu"):
        tte_t = CombinedTimestepTextProjEmbeddings(
            embedding_dim=dim, pooled_projection_dim=int(dit_cfg["pooled_projection_dim"])
        )
    tte_t.load_state_dict(reader.sub_dict("time_text_embed."), strict=True)
    tte_t = tte_t.to(device, dtype=torch.float32).eval()
    tte_s = copy.deepcopy(tte_t)

    # Emphasize FLUX.1-schnell's exact 4-step sigmas (1000, 750, 500, 250) + full [1..1000] coverage
    t_exact = torch.tensor([1000.0, 750.0, 500.0, 250.0, 900.0, 666.7, 333.3, 125.0], device=device).repeat(128)
    t_dense = torch.linspace(1.0, 1000.0, 2048, device=device)
    t_tr = torch.cat([t_exact, t_dense], dim=0)
    t_vl = torch.linspace(5.0, 995.0, 512, device=device)

    p_tr_base = torch.cat(pooled_list[:n_tr], dim=0).to(device)
    p_vl_base = torch.cat(pooled_list[n_tr:], dim=0).to(device)
    # Mix real CLIP embeddings + smooth convex combinations so text_embedder generalizes cleanly
    rng = torch.Generator(device=device).manual_seed(42)
    idx1 = torch.randint(0, p_tr_base.shape[0], (t_tr.shape[0],), generator=rng, device=device)
    idx2 = torch.randint(0, p_tr_base.shape[0], (t_tr.shape[0],), generator=rng, device=device)
    alpha = torch.rand((t_tr.shape[0], 1), generator=rng, device=device)
    p_tr = alpha * p_tr_base[idx1] + (1.0 - alpha) * p_tr_base[idx2]

    idxv = torch.randint(0, p_vl_base.shape[0], (t_vl.shape[0],), generator=rng, device=device)
    p_vl = p_vl_base[idxv]

    with torch.no_grad():
        tp_tr = tte_t.time_proj(t_tr).float()
        tm1_tr = F.silu(tte_t.timestep_embedder.linear_1(tp_tr))
        tm_ref_tr = tte_t.timestep_embedder.linear_2(tm1_tr)
        tx1_tr = F.silu(tte_t.text_embedder.linear_1(p_tr))
        tx_ref_tr = tte_t.text_embedder.linear_2(tx1_tr)
        comb_ref_tr = tm_ref_tr + tx_ref_tr
        comb_ref_vl = tte_t(t_vl, p_vl).float()

    for mpath, h_x in [
        ("timestep_embedder.linear_1", tp_tr),
        ("timestep_embedder.linear_2", tm1_tr),
        ("text_embedder.linear_1", p_tr),
        ("text_embedder.linear_2", tx1_tr),
    ]:
        m_sub = get_submod(tte_s, mpath)
        hm = (h_x.T @ h_x) / float(h_x.shape[0])
        qc, dc, _ = gptq_quantize_prime(m_sub.weight.data.float(), m_sub.weight.shape[1], fmt="p4_0", group_size=32, H_in=hm, device=device)
        set_submod(tte_s, mpath, FastKroneckerP4Module(m_sub, qc.to(device), dc.to(device), compute_dtype=torch.bfloat16).to(device))

    tte_pmods = [
        tte_s.timestep_embedder.linear_1,
        tte_s.timestep_embedder.linear_2,
        tte_s.text_embedder.linear_1,
        tte_s.text_embedder.linear_2,
    ]
    opt_tte = torch.optim.AdamW([{"params": [m.log_mul for m in tte_pmods], "lr": 5.0e-3, "weight_decay": 5e-3}])
    with torch.no_grad():
        best_tte_v = float(((tte_s(t_vl, p_vl).float() - comb_ref_vl).pow(2).mean() / comb_ref_vl.pow(2).mean()).item())
    best_tte_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tte_pmods]
    for stp in range(1, 61):
        vg = 0.25 if stp > 6 else 0.0
        for m in tte_pmods:
            m.vote_gain = vg
        opt_tte.zero_grad(set_to_none=True)
        out_s = tte_s(t_tr, p_tr).float()
        loss_tte = (out_s - comb_ref_tr).pow(2).mean() / comb_ref_tr.pow(2).mean()
        loss_tte.backward()
        opt_tte.step()
        if stp > 6:
            for m in tte_pmods:
                m.apply_flips(22, 16)
        if stp in (25, 45, 60):
            with torch.no_grad():
                vl = float(((tte_s(t_vl, p_vl).float() - comb_ref_vl).pow(2).mean() / comb_ref_vl.pow(2).mean()).item())
            if vl < best_tte_v:
                best_tte_v = vl
                best_tte_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in tte_pmods]
    with torch.no_grad():
        for m, (qc, lmc) in zip(tte_pmods, best_tte_st):
            m.q.copy_(qc.to(device))
            m.log_mul.copy_(lmc.to(device))
    for mpath in ("timestep_embedder.linear_1", "timestep_embedder.linear_2", "text_embedder.linear_1", "text_embedder.linear_2"):
        _, _, lm = get_submod(tte_s, mpath).to_live_module(device)
        set_submod(tte_s, mpath, lm)
    with torch.no_grad():
        tte_snr = round(snr_db(comb_ref_vl, tte_s(t_vl, p_vl).float()), 2)
    dit_out.time_text_embed = tte_s.to("cpu")
    del tte_t, tte_s

    # 4. Co-Adapted `context_embedder` PRIMAL (maps Full-P4 T5-XXL -> BF16 Teacher `context_embedder`!)
    with torch.device("cpu"):
        ctx_t = nn.Linear(int(dit_cfg["joint_attention_dim"]), dim)
    ctx_t.load_state_dict(reader.sub_dict("context_embedder."), strict=True)
    ctx_t = ctx_t.to(device, dtype=torch.float32).eval()
    tx_t = torch.cat(t_embs[:n_tr], dim=0).to(device)
    tx_s = torch.cat(s_embs[:n_tr], dim=0).to(device)
    vx_t = torch.cat(t_embs[n_tr:], dim=0).to(device)
    vx_s = torch.cat(s_embs[n_tr:], dim=0).to(device)
    m_tr = torch.cat(masks[:n_tr], dim=0).to(device)
    m_vl = torch.cat(masks[n_tr:], dim=0).to(device)

    with torch.no_grad():
        ctx_all_tr = ctx_t(tx_t).float()
        ctx_all_vl = ctx_t(vx_t).float()
        ctx_out_tr = ctx_all_tr[m_tr]
        ctx_out_vl = ctx_all_vl[m_vl]
        ctx_pad_tr = ctx_all_tr[~m_tr]
        ctx_pad_vl = ctx_all_vl[~m_vl]
        x_flat = tx_s.reshape(-1, tx_s.shape[-1])
        h_ctx = (x_flat.T @ x_flat) / float(x_flat.shape[0])

    qc_c, dc_c, _ = gptq_quantize_prime(ctx_t.weight.data.float(), ctx_t.weight.shape[1], fmt="p4_0", group_size=32, H_in=h_ctx, device=device)
    ctx_pmod = FastKroneckerP4Module(ctx_t, qc_c.to(device), dc_c.to(device), compute_dtype=torch.bfloat16).to(device)
    opt_ctx = torch.optim.AdamW([{"params": [ctx_pmod.log_mul], "lr": 4.0e-3, "weight_decay": 2e-2}])
    with torch.no_grad():
        vo0 = ctx_pmod(vx_s).float()
        best_ctx_v = float(((vo0[m_vl] - ctx_out_vl).pow(2).mean() / ctx_out_vl.pow(2).mean()).item()) + 0.35 * float(((vo0[~m_vl] - ctx_pad_vl).pow(2).mean() / ctx_pad_vl.pow(2).mean()).item())
    best_ctx_st = (ctx_pmod.q.detach().cpu().clone(), ctx_pmod.log_mul.detach().cpu().clone())
    for stp in range(1, 61):
        ctx_pmod.vote_gain = 0.22 if stp > 6 else 0.0
        opt_ctx.zero_grad(set_to_none=True)
        ya = ctx_pmod(tx_s).float()
        yo = ya[m_tr]
        yp = ya[~m_tr]
        loss_ctx = (
            ((yo - ctx_out_tr).pow(2).mean() / ctx_out_tr.pow(2).mean())
            + 0.35 * ((yp - ctx_pad_tr).pow(2).mean() / ctx_pad_tr.pow(2).mean())
            + 0.3 * (1.0 - F.cosine_similarity(yo, ctx_out_tr, dim=-1).mean())
        )
        loss_ctx.backward()
        opt_ctx.step()
        if stp > 6:
            ctx_pmod.apply_flips(24, 12)
        if stp in (20, 40, 60):
            with torch.no_grad():
                vo = ctx_pmod(vx_s).float()
                vl = float(((vo[m_vl] - ctx_out_vl).pow(2).mean() / ctx_out_vl.pow(2).mean()).item()) + 0.35 * float(((vo[~m_vl] - ctx_pad_vl).pow(2).mean() / ctx_pad_vl.pow(2).mean()).item())
            if vl < best_ctx_v:
                best_ctx_v = vl
                best_ctx_st = (ctx_pmod.q.detach().cpu().clone(), ctx_pmod.log_mul.detach().cpu().clone())
    with torch.no_grad():
        ctx_pmod.q.copy_(best_ctx_st[0].to(device))
        ctx_pmod.log_mul.copy_(best_ctx_st[1].to(device))
        vo_fin = ctx_pmod(vx_s).float()
        ctx_snr = round(snr_db(ctx_out_vl, vo_fin[m_vl]), 2)
        ctx_all_snr = round(snr_db(ctx_all_vl, vo_fin), 2)
    _, _, lm_ctx = ctx_pmod.to_live_module(device)
    dit_out.context_embedder = lm_ctx.to("cpu")
    print(f"  [Cond PRIMAL] `time_text_embed` SNR={tte_snr} dB | Co-Adapted `context_embedder` act_SNR={ctx_snr} dB (all_SNR={ctx_all_snr} dB)", flush=True)
    del ctx_t, ctx_pmod, tx_t, tx_s, vx_t, vx_s
    torch.cuda.empty_cache()

    # 5. `x_embedder`, `norm_out`, `proj_out`
    with torch.device("cpu"):
        xe = nn.Linear(int(dit_cfg["in_channels"]), dim)
    xe.load_state_dict(reader.sub_dict("x_embedder."), strict=True)
    dit_out.x_embedder, xe_snr = _pack_linear_p4(xe.to(device), device, use_gptq=True)
    dit_out.x_embedder = dit_out.x_embedder.to("cpu")
    del xe

    with torch.device("cpu"):
        nout = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6)
    nout.load_state_dict(reader.sub_dict("norm_out."), strict=True)
    nout.linear, nout_snr = _pack_linear_p4(nout.linear.to(device), device, use_gptq=True)
    dit_out.norm_out = nout.to("cpu")
    del nout

    with torch.device("cpu"):
        out_ch = int(dit_cfg.get("out_channels") or dit_cfg["in_channels"])
        pout = nn.Linear(dim, int(dit_cfg["patch_size"]) * int(dit_cfg["patch_size"]) * out_ch)
    pout.load_state_dict(reader.sub_dict("proj_out."), strict=True)
    dit_out.proj_out, pout_snr = _pack_linear_p4(pout.to(device), device, use_gptq=True)
    dit_out.proj_out = dit_out.proj_out.to("cpu")
    del pout
    print(f"  [IO Heads] x_embedder={xe_snr:.2f} dB | norm_out={nout_snr:.2f} dB | proj_out={pout_snr:.2f} dB", flush=True)

    # 6. 19 Dual-Stream `FluxTransformerBlock`s: Exact Joint-Attention `H_128` + `V3_P4_0`
    dual_snrs: List[float] = []
    for bi in range(int(dit_cfg["num_layers"])):
        with torch.device("cpu"):
            blk = FluxTransformerBlock(dim=dim, num_attention_heads=n_heads, attention_head_dim=head_dim).to(torch.bfloat16)
        blk.load_state_dict(reader.sub_dict(f"transformer_blocks.{bi}."), strict=True)
        blk = blk.to(device, dtype=torch.bfloat16).eval()

        # Verify exactness of joint-attention H_128 rotation on block 0!
        if bi == 0:
            with torch.no_grad():
                xh = torch.randn(1, 16, dim, device=device, dtype=torch.bfloat16)
                xe_h = torch.randn(1, 8, dim, device=device, dtype=torch.bfloat16)
                te_h = torch.randn(1, dim, device=device, dtype=torch.bfloat16)
                e0, h0 = blk(xh, xe_h, te_h)
                apply_flux_dual_vo_hadamard(blk.attn, num_heads=n_heads, head_dim=head_dim)
                e1, h1 = blk(xh, xe_h, te_h)
                rot_snr_h = snr_db(h0, h1)
                rot_snr_e = snr_db(e0, e1)
                print(f"  [Verify H_128 Dual Block 0] Exact rotation invariance SNR: img={rot_snr_h:.1f} dB, txt={rot_snr_e:.1f} dB", flush=True)
                assert rot_snr_h > 35.0 and rot_snr_e > 35.0, f"Dual H_128 mismatch: {rot_snr_h}, {rot_snr_e}"
        else:
            apply_flux_dual_vo_hadamard(blk.attn, num_heads=n_heads, head_dim=head_dim)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                dual_snrs.append(snr)
                set_submod(blk, mn, lm)
        dit_out.transformer_blocks[bi] = blk.to("cpu")
        del blk
        torch.cuda.empty_cache()
        if (bi + 1) % 5 == 0 or bi == int(dit_cfg["num_layers"]) - 1:
            print(f"  [Dual Blocks 0..{bi:2d}] Mean SNR={np.mean(dual_snrs):.2f} dB (min={np.min(dual_snrs):.2f} dB)", flush=True)

    # 7. 38 Single-Stream `FluxSingleTransformerBlock`s: Exact `H_128` + `V3_P4_0`
    single_snrs: List[float] = []
    for bi in range(int(dit_cfg["num_single_layers"])):
        with torch.device("cpu"):
            blk = FluxSingleTransformerBlock(dim=dim, num_attention_heads=n_heads, attention_head_dim=head_dim).to(torch.bfloat16)
        blk.load_state_dict(reader.sub_dict(f"single_transformer_blocks.{bi}."), strict=True)
        blk = blk.to(device, dtype=torch.bfloat16).eval()

        # Verify exactness of single-stream H_128 rotation on block 0!
        if bi == 0:
            with torch.no_grad():
                xh = torch.randn(1, 16, dim, device=device, dtype=torch.bfloat16)
                xe_h = torch.randn(1, 8, dim, device=device, dtype=torch.bfloat16)
                te_h = torch.randn(1, dim, device=device, dtype=torch.bfloat16)
                e0, h0 = blk(xh, xe_h, te_h)
                apply_flux_single_vo_hadamard(blk, num_heads=n_heads, head_dim=head_dim)
                e1, h1 = blk(xh, xe_h, te_h)
                rot_snr_h = snr_db(h0, h1)
                rot_snr_e = snr_db(e0, e1)
                print(f"  [Verify H_128 Single Block 0] Exact rotation invariance SNR: img={rot_snr_h:.1f} dB, txt={rot_snr_e:.1f} dB", flush=True)
                assert rot_snr_h > 35.0 and rot_snr_e > 35.0, f"Single H_128 mismatch: {rot_snr_h}, {rot_snr_e}"
        else:
            apply_flux_single_vo_hadamard(blk, num_heads=n_heads, head_dim=head_dim)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                single_snrs.append(snr)
                set_submod(blk, mn, lm)
        dit_out.single_transformer_blocks[bi] = blk.to("cpu")
        del blk
        torch.cuda.empty_cache()
        if (bi + 1) % 10 == 0 or bi == int(dit_cfg["num_single_layers"]) - 1:
            print(f"  [Single Blocks 0..{bi:2d}] Mean SNR={np.mean(single_snrs):.2f} dB (min={np.min(single_snrs):.2f} dB)", flush=True)

    reader.close()

    f_bytes = save_prime_safetensors(
        dit_out,
        out_dit,
        extra_meta={
            "model": "FLUX.1-schnell-12B-MMDiT-Full-P4-H128-CondPRIMAL",
            "quant_tier": "100pct_502_of_502_V3_P4_0",
            "license": "apache-2.0",
        },
    )
    del dit_out
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        dit_v = FluxTransformer2DModel.from_config(dit_cfg)
    dit_v.pos_embed = FluxPosEmbed(theta=10000, axes_dim=tuple(dit_cfg.get("axes_dims_rope", (16, 56, 56))))
    st_d = load_prime_safetensors(dit_v, out_dit, device="cpu", compute_dtype=torch.bfloat16)
    all_snrs = dual_snrs + single_snrs
    print(
        f"[Stage B Done] {out_dit} ({round(f_bytes / 1e6, 2)} MB, VRAM={st_d['resident_vram_mb']} MB, "
        f"{st_d['modules_4bit']}/502 P4_0, mean block SNR={np.mean(all_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )
    return {
        **st_d,
        "file_mb": round(f_bytes / 1e6, 2),
        "t5_end2end_emb_snr_db": t5_emb_snr,
        "time_text_embed_snr_db": tte_snr,
        "context_embedder_snr_db": ctx_snr,
        "mean_dual_block_snr_db": round(float(np.mean(dual_snrs)), 2),
        "mean_single_block_snr_db": round(float(np.mean(single_snrs)), 2),
        "min_block_snr_db": round(float(np.min(all_snrs)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="100% Full-Prime-Quant (V3_P4_0) Builder for FLUX.1-schnell + T5-XXL")
    ap.add_argument("--model-path", required=True, help="Path to local FLUX.1-schnell Diffusers directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for compressed .safetensors checkpoints")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-t5", action="store_true", help="Reuse existing flux_schnell_t5_xxl_full_p4.safetensors")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t5_out = os.path.join(args.out_dir, "flux_schnell_t5_xxl_full_p4.safetensors")
    dit_out = os.path.join(args.out_dir, "flux_schnell_dit_full_p4.safetensors")

    if args.skip_t5 and os.path.isfile(t5_out):
        print(f"[Stage A Skipped] Reusing existing {t5_out} ({round(os.path.getsize(t5_out)/1e6, 2)} MB)", flush=True)
        rep_t5 = {"reused": True, "path": t5_out, "file_mb": round(os.path.getsize(t5_out) / 1e6, 2)}
    else:
        rep_t5 = build_t5_xxl_full_p4(args.model_path, t5_out, device=args.device)
    rep_dit = build_flux_dit_full_p4(args.model_path, t5_out, dit_out, device=args.device)

    rep_path = os.path.join(args.out_dir, "prime_quant_flux_schnell_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump({"t5_xxl_full_p4": rep_t5, "flux_schnell_dit_full_p4": rep_dit}, f, indent=2)
    print(f"Saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
