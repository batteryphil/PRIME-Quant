# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Open-Channel pure-recurrence adapter math adapted from Jason Titus (sliderforthewin/Looped-Qwen4-35B-A3B, MIT License).
"""
Pure-Recurrence Loop Adapter (`T = 1 | 2 | 3` + optional `LoopCD-Hidden`) for Qwen4-35B-A3B
==========================================================================================
Runs Prelude layers `0..11` once, loops middle layers `12..27` (`4 x [3 GDN + 1 QSA]`)
for `T` passes using the zero-LoRA Open-Channel v4 `delta_rms_match` workspace entry
and boundary cross-pass mixers (`L15, 19, 23, 27`), then runs Coda `28..39` once.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn

DEFAULT_LOOP_HF_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
DEFAULT_LOOP_SUBDIR = "mlx/default_t3"


def resolve_loop_adapter_paths(adapter_source: Optional[str], model_dir: str) -> tuple[Path, Path]:
    """Resolve `(loop_adapter_mlx.safetensors, loop_adapter_mlx.json)` from local dir or HF Hub."""
    candidates = []
    if adapter_source:
        p = Path(adapter_source).expanduser()
        if p.is_dir():
            candidates.extend([p, p / "loop_adapter", p / "mlx" / "default_t3"])
    md = Path(model_dir)
    candidates.extend([md / "loop_adapter", md / "mlx" / "default_t3", md])

    for cand in candidates:
        st_p = cand / "loop_adapter_mlx.safetensors"
        js_p = cand / "loop_adapter_mlx.json"
        if st_p.is_file() and js_p.is_file():
            return st_p, js_p

    repo_id = adapter_source if (adapter_source and "/" in adapter_source and not Path(adapter_source).exists()) else DEFAULT_LOOP_HF_REPO
    from huggingface_hub import hf_hub_download

    st_p = Path(hf_hub_download(repo_id=repo_id, filename=f"{DEFAULT_LOOP_SUBDIR}/loop_adapter_mlx.safetensors"))
    js_p = Path(hf_hub_download(repo_id=repo_id, filename=f"{DEFAULT_LOOP_SUBDIR}/loop_adapter_mlx.json"))
    return st_p, js_p


class PrimeQwen4LoopAdapter(nn.Module):
    """Device-safe PyTorch runtime for `Looped-Qwen4-35B-A3B` Open-Channel `v4` sidecars."""

    def __init__(self, weights: Dict[str, torch.Tensor], meta: Dict[str, Any]) -> None:
        super().__init__()
        self.meta = dict(meta)
        self.num_passes = int(meta.get("num_passes", 3))
        self.core_start = int(meta.get("core_start", 12))
        self.core_end = int(meta.get("core_end", 28))
        self.hc_count = int(meta.get("hc_count", 4))
        self.hidden_size = int(meta.get("hidden_size", 2048))
        self.mixer_layers = {int(x) for x in meta.get("mixer_layers", (15, 19, 23, 27))}
        self.mixer_source = str(meta.get("mixer_source", "core_exit"))
        self.s_hat_mode = str(meta.get("s_hat_mode", "rms_match"))
        self.delta_rms_match = bool(meta.get("delta_rms_match", True))
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "first"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "per_stream"))
        self.eps = 1e-6

        self._cpu_weights: Dict[str, torch.Tensor] = {k: v.detach().cpu().contiguous() for k, v in weights.items()}
        self._dev_cache: Dict[tuple[str, str], torch.Tensor] = {}

    @classmethod
    def from_pretrained(cls, adapter_source: Optional[str], model_dir: str) -> "PrimeQwen4LoopAdapter":
        from safetensors.torch import load_file

        st_path, json_path = resolve_loop_adapter_paths(adapter_source, model_dir)
        meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
        weights = load_file(str(st_path), device="cpu")
        return cls(weights, meta)

    def _w(self, key: str, device: torch.device) -> torch.Tensor:
        dkey = (key, str(device))
        t = self._dev_cache.get(dkey)
        if t is None:
            t = self._cpu_weights[key].to(device=device)
            self._dev_cache[dkey] = t
        return t

    def _has(self, key: str) -> bool:
        return key in self._cpu_weights

    def _rms_norm_one_plus(self, x4_f32: torch.Tensor, w_zero_centered: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(torch.mean(x4_f32 * x4_f32, dim=-1, keepdim=True) + self.eps)
        return x4_f32 * inv_rms * (1.0 + w_zero_centered.float())

    def _rms_match(self, src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        s_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + self.eps)
        r_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + self.eps)
        return src * (r_rms / s_rms)

    @torch.no_grad()
    def apply_workspace_entry(self, pass_idx: int, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        dev = s_prev.device
        a_dev = anchor if anchor.device == dev else anchor.to(dev)
        prefix = a_dev.shape[:-1]
        af = a_dev.float().reshape(*prefix, self.hc_count, self.hidden_size)
        sf = s_prev.float().reshape(*prefix, self.hc_count, self.hidden_size)

        ns = self._rms_norm_one_plus(sf, self._w("workspace_entry.norm_s.weight", dev))
        na = self._rms_norm_one_plus(af, self._w("workspace_entry.norm_a.weight", dev))
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + self.eps)
        else:
            s_hat = self._rms_match(ns, af)

        entry_a = self._w("workspace_entry.entry_a_t", dev)
        entry_b = self._w("workspace_entry.entry_b_t", dev)
        cat_in = torch.cat(
            [ns.reshape(*prefix, self.hc_count * self.hidden_size), na.reshape(*prefix, self.hc_count * self.hidden_size)],
            dim=-1,
        ).to(entry_a.dtype)
        delta4 = ((cat_in @ entry_a) @ entry_b).float().reshape(*prefix, self.hc_count, self.hidden_size)

        gs_tanh = self._w(f"pass.{pass_idx}.workspace_entry.gs_tanh", dev).float()
        gm_tanh_k = f"pass.{pass_idx}.workspace_entry.gm_tanh"
        if self.delta_rms_match:
            if self._has(gm_tanh_k):
                gm = self._w(gm_tanh_k, dev).float()
            else:
                gm = self._w(f"pass.{pass_idx}.workspace_entry.gm", dev).float()
                if not self.sushi_compat:
                    gm = torch.tanh(gm)
            delta4 = self._rms_match(delta4, af)
        else:
            gm = self._w(f"pass.{pass_idx}.workspace_entry.gm", dev).float()

        out4 = af + gs_tanh * (s_hat - af) + gm * delta4
        return out4.reshape(*prefix, self.hc_count * self.hidden_size).to(a_dev.dtype)

    @torch.no_grad()
    def apply_mixer(self, pass_idx: int, layer_idx: int, h_cur: torch.Tensor, m_source: torch.Tensor) -> torch.Tensor:
        if layer_idx not in self.mixer_layers:
            return h_cur
        dev = h_cur.device
        m_dev = m_source if m_source.device == dev else m_source.to(dev)
        prefix = h_cur.shape[:-1]
        m4 = m_dev.float().reshape(*prefix, self.hc_count, self.hidden_size)
        u_flat = self._rms_norm_one_plus(m4, self._w(f"mixer.{layer_idx}.norm.weight", dev)).reshape(
            *prefix, self.hc_count * self.hidden_size
        )
        a_t = self._w(f"mixer.{layer_idx}.mix_a_t", dev)
        b_t = self._w(f"mixer.{layer_idx}.mix_b_t", dev)
        delta4 = ((u_flat.to(a_t.dtype) @ a_t) @ b_t).float().reshape(*prefix, self.hc_count, self.hidden_size)

        x4 = h_cur.float().reshape(*prefix, self.hc_count, self.hidden_size)
        opdk_tanh_k = f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa_tanh"
        gam_tanh_k = f"pass.{pass_idx}.mixer.{layer_idx}.gamma_tanh"
        if self.delta_rms_match:
            if self._has(opdk_tanh_k) and self._has(gam_tanh_k):
                one_plus_dk = self._w(opdk_tanh_k, dev).float()
                gamma = self._w(gam_tanh_k, dev).float()
            else:
                one_plus_dk = self._w(f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa", dev).float()
                gamma = self._w(f"pass.{pass_idx}.mixer.{layer_idx}.gamma", dev).float()
                if not self.sushi_compat:
                    one_plus_dk = 1.0 + torch.tanh(one_plus_dk - 1.0)
                    gamma = torch.tanh(gamma)
            delta4 = self._rms_match(delta4, x4)
        else:
            one_plus_dk = self._w(f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa", dev).float()
            gamma = self._w(f"pass.{pass_idx}.mixer.{layer_idx}.gamma", dev).float()

        out4 = one_plus_dk * x4 + gamma * delta4
        return out4.reshape(*prefix, self.hc_count * self.hidden_size).to(h_cur.dtype)

    @torch.no_grad()
    def apply_loop_cd(self, s_final: torch.Tensor, s_ref: torch.Tensor, omega: float = 0.0, num_passes: int = 3) -> torch.Tensor:
        eff_omega = float(omega)
        if eff_omega == 0.0 or num_passes < 2:
            return s_final
        dev = s_final.device
        r_dev = s_ref if s_ref.device == dev else s_ref.to(dev)
        prefix = s_final.shape[:-1]
        if self.loop_cd_rms_mode == "global":
            mf = s_final.float()
            rf = r_dev.float()
            return self._rms_match(mf + eff_omega * (mf - rf), mf).to(s_final.dtype)
        mf4 = s_final.float().reshape(*prefix, self.hc_count, self.hidden_size)
        rf4 = r_dev.float().reshape(*prefix, self.hc_count, self.hidden_size)
        ext4 = self._rms_match(mf4 + eff_omega * (mf4 - rf4), mf4)
        return ext4.reshape(*prefix, self.hc_count * self.hidden_size).to(s_final.dtype)


def install_qwen4_loop(
    model: nn.Module,
    model_dir: str,
    adapter_source: Optional[str] = None,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
) -> Optional[PrimeQwen4LoopAdapter]:
    """Install Open-Channel pure-recurrence looping (`T=1|2|3`) on `model.model.language_model`."""
    T = int(num_passes)
    if T <= 1:
        return None

    lm = model.model.language_model
    adapter = PrimeQwen4LoopAdapter.from_pretrained(adapter_source, model_dir)
    if T > adapter.num_passes:
        raise ValueError(f"Requested num_passes={T} exceeds adapter trained passes={adapter.num_passes}")

    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import MoeModelOutputWithPast
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    lm._prime_loop_adapter = adapter
    lm._prime_loop_passes = T
    lm._prime_loop_cd_omega = float(loop_cd_omega)

    def looped_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self.config.ple_layer_ids and ple_input_ids is None:
            ple_input_ids = input_ids if input_ids is not None else self.reverse_embedding(inputs_embeds)

        use_c = self.config.use_cache if use_cache is None else bool(use_cache)
        if use_c and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.shape[0] == 4:
            position_ids = position_ids[1:]
        elif position_ids.shape[0] == 1:
            position_ids = position_ids.expand(3, -1, -1)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
            }
            causal_mask_mapping = {
                "indexed_attention": create_compression_mask(**mask_kwargs, **kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        conv_mask = causal_mask_mapping.get("linear_attention")
        if self.config.ple_layer_ids and conv_mask is not None:
            eos_token_id = self.config.eos_token_id
            eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_token_id)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)

        ad = self._prime_loop_adapter
        n_pass = self._prime_loop_passes
        omega = self._prime_loop_cd_omega
        cs, ce = ad.core_start, ad.core_end

        extra_caches = None
        if cache is not None:
            extra_caches = getattr(cache, "_prime_loop_caches", None)
            if extra_caches is None or len(extra_caches) != (n_pass - 1):
                extra_caches = [DynamicCache(config=self.config) for _ in range(n_pass - 1)]
                cache._prime_loop_caches = extra_caches

        def _run_layer(lid: int, h_in: torch.Tensor, c_obj: Optional[Any]) -> torch.Tensor:
            return self.layers[lid](
                h_in,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping["indexed_attention"],
                conv_mask=conv_mask,
                cache=c_obj,
                ple_input_ids=ple_input_ids,
                **kwargs,
            )

        # 1. Prelude once (L0..core_start-1)
        for lid in range(0, cs):
            hidden_states = _run_layer(lid, hidden_states, cache)

        anchor = hidden_states

        # 2. Core Pass 0 (L_core_start..core_end-1)
        for lid in range(cs, ce):
            hidden_states = _run_layer(lid, hidden_states, cache)
        s_0 = hidden_states
        s_prev = s_0
        s_penult = s_0

        # 3. Extra recurrence passes p = 1 .. T - 1
        for p_idx in range(1, n_pass):
            h_p = ad.apply_workspace_entry(p_idx, anchor, s_prev)
            c_p = extra_caches[p_idx - 1] if extra_caches is not None else None
            for lid in range(cs, ce):
                h_p = ad.apply_mixer(p_idx, lid, h_p, s_prev)
                h_p = _run_layer(lid, h_p, c_p)
            s_penult = s_prev
            s_prev = h_p

        s_ref = s_0 if ad.loop_cd_ref == "first" else s_penult
        hidden_states = ad.apply_loop_cd(s_prev, s_ref, omega=omega, num_passes=n_pass)

        # 4. Coda once (L_core_end..num_hidden_layers-1)
        for lid in range(ce, self.config.num_hidden_layers):
            hidden_states = _run_layer(lid, hidden_states, cache)

        hidden_states = self.hyper_connection_mixer(hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    lm.forward = types.MethodType(looped_forward, lm)
    return adapter
