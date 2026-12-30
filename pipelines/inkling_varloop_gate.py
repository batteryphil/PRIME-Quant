#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
RLF Variable-Loop Residual Refiner & Dynamic Exit Gate (`RLFVarLoopGate`)
=========================================================================
Turns Inkling-2-Mini's fixed 3-pass cyclic core (`L6..L17`) into a variable-depth
(`P in {2, 3, 4, 5}`) residual refinement & adaptive halting system (`~2.5–3.7M`
BF16 parameters, <8 MB VRAM):
  - Keeps native Passes 1..3 bit-exact at initialization (`up_proj = 0`, `alpha = 0`).
  - Pass-4+ message-space translator (`msg_proj`) adapts readout-phase `h_prev` into
    `L6..L17` message space on extra passes (`P >= 4`).
  - Distilled `P=2` early-exit adapter (`p2_norm`, `p2_down`, `p2_up`, `p2_halt_proj`)
    enables skipping Pass 3 on easy tokens (`~115 tok/s` when exited early).
  - Learns per-token halting gates `p_halt(P=2)` and `p_halt(P=3..)` so easy tokens
    exit at `P=2` while hard tokens spend extra loop depth (`P=4`).
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

from inkling_grad_utils import _call_layer_maybe_ckpt, capture_original_inkling_ops, native_autograd_ops


class RLFVarLoopGate(nn.Module):
    """Zero-init Residual Variable-Loop Refiner + Message-Space Translator + P=2 Early-Exit Adapter."""

    def __init__(
        self,
        hidden_size: int = 2304,
        bottleneck: int = 256,
        extra_passes: int = 2,
        use_msg_proj: bool = True,
        enable_p2_exit: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.extra_passes = int(extra_passes)
        self.use_msg_proj = bool(use_msg_proj)
        self.enable_p2_exit = bool(enable_p2_exit)

        self.norms = nn.ModuleList(
            [mik.Inkling2LoopRMSNorm(self.hidden_size, eps=1e-6) for _ in range(self.extra_passes)]
        )
        self.downs = nn.ModuleList(
            [nn.Linear(self.hidden_size, self.bottleneck, bias=False) for _ in range(self.extra_passes)]
        )
        self.ups = nn.ModuleList(
            [nn.Linear(self.bottleneck, self.hidden_size, bias=False) for _ in range(self.extra_passes)]
        )
        self.alphas = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(self.extra_passes)]
        )
        self.token_gates = nn.ModuleList(
            [nn.Linear(self.hidden_size, 1, bias=True) for _ in range(self.extra_passes)]
        )
        self.halt_norm = mik.Inkling2LoopRMSNorm(self.hidden_size, eps=1e-6)
        self.halt_projs = nn.ModuleList(
            [nn.Linear(self.hidden_size, 1, bias=True) for _ in range(self.extra_passes)]
        )

        if self.use_msg_proj:
            self.msg_norms = nn.ModuleList(
                [mik.Inkling2LoopRMSNorm(self.hidden_size, eps=1e-6) for _ in range(self.extra_passes)]
            )
            self.msg_downs = nn.ModuleList(
                [nn.Linear(self.hidden_size, self.bottleneck, bias=False) for _ in range(self.extra_passes)]
            )
            self.msg_ups = nn.ModuleList(
                [nn.Linear(self.bottleneck, self.hidden_size, bias=False) for _ in range(self.extra_passes)]
            )

        if self.enable_p2_exit:
            self.p2_norm = mik.Inkling2LoopRMSNorm(self.hidden_size, eps=1e-6)
            self.p2_down = nn.Linear(self.hidden_size, self.bottleneck, bias=False)
            self.p2_up = nn.Linear(self.bottleneck, self.hidden_size, bias=False)
            self.p2_halt_norm = mik.Inkling2LoopRMSNorm(self.hidden_size, eps=1e-6)
            self.p2_halt_proj = nn.Linear(self.hidden_size, 1, bias=True)

        self.reset_zero_init()

    def reset_zero_init(self) -> None:
        for k in range(self.extra_passes):
            nn.init.normal_(self.downs[k].weight, std=0.02)
            nn.init.zeros_(self.ups[k].weight)
            self.alphas[k].data.zero_()
            nn.init.normal_(self.token_gates[k].weight, std=0.01)
            nn.init.zeros_(self.token_gates[k].bias)
            nn.init.normal_(self.halt_projs[k].weight, std=0.01)
            nn.init.zeros_(self.halt_projs[k].bias)
            if self.use_msg_proj:
                nn.init.normal_(self.msg_downs[k].weight, std=0.02)
                nn.init.zeros_(self.msg_ups[k].weight)
        if self.enable_p2_exit:
            nn.init.normal_(self.p2_down.weight, std=0.02)
            nn.init.zeros_(self.p2_up.weight)
            nn.init.normal_(self.p2_halt_proj.weight, std=0.01)
            nn.init.zeros_(self.p2_halt_proj.bias)

    def _rms(self, norm_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
        w = norm_mod.weight.to(x.dtype)
        eps = float(getattr(norm_mod, "variance_epsilon", 1e-6))
        return F.rms_norm(x, (self.hidden_size,), w, eps)

    def adapt_msg(self, k: int, h_prev: torch.Tensor) -> torch.Tensor:
        """Translates readout-phase `h_prev` into `L6..L17` message geometry on extra pass `k`."""
        if not self.use_msg_proj:
            return h_prev
        w_dt = self.msg_downs[k].weight.dtype
        h_n = self._rms(self.msg_norms[k], h_prev.to(w_dt))
        delta = self.msg_ups[k](F.silu(self.msg_downs[k](h_n))).to(h_prev.dtype)
        return h_prev + delta

    def apply_p2_exit(self, h_2: torch.Tensor) -> torch.Tensor:
        """Zero-init residual adapter mapping Pass-2 hidden states toward Pass-3 readout geometry."""
        if not self.enable_p2_exit:
            return h_2
        w_dt = self.p2_down.weight.dtype
        h_n = self._rms(self.p2_norm, h_2.to(w_dt))
        delta = self.p2_up(F.silu(self.p2_down(h_n))).to(h_2.dtype)
        return h_2 + delta

    def p2_halt_logit(self, h_2: torch.Tensor) -> torch.Tensor:
        """Returns scalar halt logits `[..., 1]` at exit of Pass 2 (`p_halt_p2 = sigmoid`)."""
        if not self.enable_p2_exit:
            return torch.full((*h_2.shape[:-1], 1), -20.0, device=h_2.device, dtype=torch.float32)
        w_dt = self.p2_halt_proj.weight.dtype
        return self.p2_halt_proj(self._rms(self.p2_halt_norm, h_2.to(w_dt))).float()

    def apply_step(
        self,
        k: int,
        h_prev: torch.Tensor,
        bs_prev: torch.Tensor,
        h_core: torch.Tensor,
        bs_core: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Damped residual update anchored to `h_prev`. Strictly identity when zero-initialized."""
        w_dt = self.downs[k].weight.dtype
        h_norm = self._rms(self.norms[k], h_prev.to(w_dt))
        c_norm = self._rms(self.norms[k], h_core.to(w_dt))
        blend = (torch.tanh(self.alphas[k]) * torch.sigmoid(self.token_gates[k](h_norm))).to(h_prev.dtype)
        corr = self.ups[k](F.silu(self.downs[k](c_norm))).to(h_prev.dtype)
        h_next = h_prev + blend * (h_core - h_prev) + corr
        bs_next = bs_prev + blend.unsqueeze(-2) * (bs_core - bs_prev)
        return h_next, bs_next

    @torch.no_grad()
    def apply_step_flat(
        self,
        k: int,
        h_prev: torch.Tensor,
        bs_prev_flat: torch.Tensor,
        h_core: torch.Tensor,
        bs_core_flat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """2D-buffer variant matching `fast_text_model_fwd`'s `[n_blocks, H]` block-state scratchpad."""
        w_dt = self.downs[k].weight.dtype
        h_norm = self._rms(self.norms[k], h_prev.to(w_dt))
        c_norm = self._rms(self.norms[k], h_core.to(w_dt))
        blend = (torch.tanh(self.alphas[k]) * torch.sigmoid(self.token_gates[k](h_norm))).to(h_prev.dtype)
        corr = self.ups[k](F.silu(self.downs[k](c_norm))).to(h_prev.dtype)
        h_next = h_prev + blend * (h_core - h_prev) + corr
        bs_next = bs_prev_flat + blend.view(1, 1) * (bs_core_flat - bs_prev_flat)
        return h_next, bs_next

    def halt_logit(self, step_idx: int, h_state: torch.Tensor) -> torch.Tensor:
        """Returns scalar halt logits `[..., 1]` at exit of Pass `3 + step_idx` (`p_halt = sigmoid`)."""
        w_dt = self.halt_projs[step_idx].weight.dtype
        return self.halt_projs[step_idx](self._rms(self.halt_norm, h_state.to(w_dt))).float()


def save_varloop_gate(path: str, gate: RLFVarLoopGate, meta: Optional[dict] = None) -> None:
    torch.save(
        {
            "config": {
                "hidden_size": gate.hidden_size,
                "bottleneck": gate.bottleneck,
                "extra_passes": gate.extra_passes,
                "use_msg_proj": gate.use_msg_proj,
                "enable_p2_exit": gate.enable_p2_exit,
            },
            "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in gate.state_dict().items()},
            "meta": dict(meta or {}),
        },
        path,
    )


def load_varloop_gate(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> Tuple[RLFVarLoopGate, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"])
    cfg.setdefault("use_msg_proj", False)
    cfg.setdefault("enable_p2_exit", False)
    gate = RLFVarLoopGate(**cfg)
    gate.load_state_dict(ckpt["state_dict"], strict=True)
    gate.to(device=device, dtype=dtype)
    return gate, dict(ckpt.get("meta") or {})


def _run_coda(
    lm,
    h_in: torch.Tensor,
    bs_in: torch.Tensor,
    causal_mask_mapping: dict,
    relative_distance_mapping: dict,
    position_ids: torch.LongTensor,
    out_dtype: torch.dtype,
    checkpoint: bool = True,
    cache=None,
) -> torch.Tensor:
    loop_end = int(lm.config.loop_layer_index_end)
    h, bs = h_in, bs_in
    for dl in lm.layers[loop_end:]:
        nh = _call_layer_maybe_ckpt(
            dl, h, bs, None,
            causal_mask_mapping, relative_distance_mapping, cache, position_ids, 0,
            checkpoint=checkpoint, extra_kwargs={},
        )
        if dl.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        h = nh
    h_final = lm.final_input(bs, h)[0]
    return lm.norm(h_final).to(out_dtype)


def forward_varloop_training(
    model: mik.Inkling2LoopForConditionalGeneration,
    gate: RLFVarLoopGate,
    input_ids: torch.LongTensor,
    checkpoint_extra: bool = True,
    logits_slice: Optional[slice] = None,
    return_p2: bool = False,
):
    """
    Memory-efficient training forward for `RLFVarLoopGate`:
      - Runs `L0..L5` + native Passes `1..3` + base `P=3` coda inside `torch.no_grad()`.
      - Optionally trains `p2_exit` (`apply_p2_exit` + `L18..L23` coda) and `p2_halt_proj` when `return_p2=True`.
      - Runs extra passes `k=0..extra_passes-1` (`P=4..`) with `gate.adapt_msg` +
        checkpointed `L6..L17` + `gate.apply_step` + coda `L18..L23`.
    Returns `(h_final_p3, extra_finals, halt_logits)` or, when `return_p2=True`,
    `(h_final_p2, h_final_p3, extra_finals, p2_halt_logits, halt_logits)`.
    """
    capture_original_inkling_ops()
    lm = model.model.language_model
    with native_autograd_ops():
        inputs_embeds = lm.embed_tokens(input_ids).detach()
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": mik.create_causal_mask(**mask_kwargs),
            "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        loop_start = int(lm.config.loop_layer_index_start)
        loop_end = int(lm.config.loop_layer_index_end)

        # Frozen Passes 0..3 (`no_grad`)
        with torch.no_grad():
            h = inputs_embeds
            bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
            for dl in lm.layers[:loop_start]:
                nh = dl(
                    h, bs,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None, position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

            pre_h, pre_bs = h, bs
            num_pre = pre_bs.shape[-2]

            # Pass 1
            for dl in lm.layers[loop_start:loop_end]:
                nh = dl(
                    h, bs,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None, position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

            # Passes 2..3
            native_passes = int(getattr(lm.config, "loop_num_passes", 3))
            h_2_raw, bs_2_raw = h, bs
            for loop_idx in range(1, native_passes):
                prev_bs = bs[..., num_pre + 1 :, :]
                prev_h = h
                h, bs = pre_h, pre_bs
                for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                    messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                    nh = dl(
                        h, bs, messages,
                        attention_mask=causal_mask_mapping[dl.attention_type],
                        relative_distance=relative_distance_mapping[dl.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=None, position_ids=position_ids,
                    )
                    if dl.is_block_boundary:
                        bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                    h = nh
                if loop_idx == 1:
                    h_2_raw, bs_2_raw = h, bs

            h_final_p3 = _run_coda(
                lm, h, bs, causal_mask_mapping, relative_distance_mapping, position_ids, inputs_embeds.dtype, checkpoint=False
            )

        h_final_p2 = None
        p2_halt_logits = None
        if return_p2:
            p2_halt_logits = gate.p2_halt_logit(h_2_raw.detach())
            h_2_in = h_2_raw.detach().requires_grad_(torch.is_grad_enabled())
            h_p2_adapted = gate.apply_p2_exit(h_2_in)
            h_final_p2 = _run_coda(
                lm, h_p2_adapted, bs_2_raw.detach(), causal_mask_mapping, relative_distance_mapping, position_ids,
                inputs_embeds.dtype, checkpoint=checkpoint_extra,
            )

        pre_h = pre_h.detach().requires_grad_(torch.is_grad_enabled())
        pre_bs = pre_bs.detach()
        h_cur = h.detach().requires_grad_(torch.is_grad_enabled())
        bs_cur = bs.detach().requires_grad_(torch.is_grad_enabled())

        extra_finals: List[torch.Tensor] = []
        halt_logits: List[torch.Tensor] = []

        for k in range(gate.extra_passes):
            halt_logits.append(gate.halt_logit(k, h_cur.detach()))

            prev_bs = bs_cur[..., num_pre + 1 :, :]
            prev_h = gate.adapt_msg(k, h_cur)
            hc, bc = pre_h, pre_bs
            for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                nh = _call_layer_maybe_ckpt(
                    dl, hc, bc, messages,
                    causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                    checkpoint=checkpoint_extra, extra_kwargs={},
                )
                if dl.is_block_boundary:
                    bc = torch.cat([bc, hc.unsqueeze(-2)], dim=-2)
                hc = nh

            h_cur, bs_cur = gate.apply_step(k, h_cur, bs_cur, hc, bc)
            hf_k = _run_coda(
                lm, h_cur, bs_cur, causal_mask_mapping, relative_distance_mapping, position_ids,
                inputs_embeds.dtype, checkpoint=checkpoint_extra,
            )
            extra_finals.append(hf_k)

        if logits_slice is not None:
            h_final_p3 = h_final_p3[:, logits_slice, :]
            extra_finals = [ef[:, logits_slice, :] for ef in extra_finals]
            halt_logits = [hl[:, logits_slice, :] for hl in halt_logits]
            if return_p2:
                h_final_p2 = h_final_p2[:, logits_slice, :]
                p2_halt_logits = p2_halt_logits[:, logits_slice, :]

        if return_p2:
            return h_final_p2, h_final_p3, extra_finals, p2_halt_logits, halt_logits
        return h_final_p3, extra_finals, halt_logits


def _copy_cache_step(cache, src_idx: int, dst_idx: int, pos: int) -> None:
    """Copies single-token KV + short-conv states cleanly from `src_idx` to `dst_idx` on static/dynamic cache layers."""
    if cache is None or src_idx >= len(cache.layers) or dst_idx >= len(cache.layers):
        return
    src_l = cache.layers[src_idx]
    dst_l = cache.layers[dst_idx]
    for attr in ("keys", "values", "key_cache", "value_cache"):
        st = getattr(src_l, attr, None)
        dt = getattr(dst_l, attr, None)
        if isinstance(st, torch.Tensor) and isinstance(dt, torch.Tensor) and st.ndim >= 3 and st.shape[-2] > pos:
            dt[..., pos : pos + 1, :].copy_(st[..., pos : pos + 1, :])
    for attr in ("conv_state", "conv_states", "q_conv_state", "k_conv_state", "v_conv_state"):
        st = getattr(src_l, attr, None)
        dt = getattr(dst_l, attr, None)
        if isinstance(st, torch.Tensor) and isinstance(dt, torch.Tensor):
            dt.copy_(st)
    if hasattr(cache, "get_conv_state"):
        for si in range(4):
            try:
                cs_s = cache.get_conv_state(src_idx, state_idx=si)
                cs_d = cache.get_conv_state(dst_idx, state_idx=si)
                if isinstance(cs_s, torch.Tensor) and isinstance(cs_d, torch.Tensor):
                    cs_d.copy_(cs_s)
            except Exception:
                pass


@torch.no_grad()
def prefill_with_varloop_gate(
    lm,
    gate: RLFVarLoopGate,
    mode: str,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    **kwargs,
):
    """
    Runs `T > 1` prompt prefill through native `L0..L5` + Passes `1..3` + `gate` extra passes (`4..5`) + `L18..L23` coda,
    populating all `24 + (3 + extra_passes - 1) * 12 = 72` cache layers cleanly for `T=1` fast decode.
    """
    if inputs_embeds is None:
        inputs_embeds = lm.embed_tokens(input_ids)
    if position_ids is None:
        past_seen = cache.get_seq_length() if cache is not None else 0
        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)
    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": mik.create_causal_mask(**mask_kwargs),
            "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
        }
    relative_distance_mapping = {
        "full_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }

    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)
    num_loop_layers = loop_end - loop_start
    native_passes = int(getattr(lm.config, "loop_num_passes", 3))
    max_total_passes = 2 if mode == "p2_exit" else (native_passes if mode == "p3" else native_passes + gate.extra_passes)

    if cache is not None and len(cache.layers) == int(lm.config.num_hidden_layers):
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (max_total_passes - 1)]

    h = inputs_embeds
    bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    for dl in lm.layers[:loop_start]:
        nh = dl(
            h, bs,
            attention_mask=causal_mask_mapping[dl.attention_type],
            relative_distance=relative_distance_mapping[dl.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=cache, position_ids=position_ids,
        )
        if dl.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        h = nh

    pre_h, pre_bs = h, bs
    num_pre = pre_bs.shape[-2]

    for dl in lm.layers[loop_start:loop_end]:
        nh = dl(
            h, bs,
            attention_mask=causal_mask_mapping[dl.attention_type],
            relative_distance=relative_distance_mapping[dl.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=cache, position_ids=position_ids,
        )
        if dl.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        h = nh

    for loop_idx in range(1, native_passes):
        prev_bs = bs[..., num_pre + 1 :, :]
        prev_h = h
        h, bs = pre_h, pre_bs
        c_off = int(lm.config.num_hidden_layers) + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
            messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
            nh = dl(
                h, bs, messages,
                attention_mask=causal_mask_mapping[dl.attention_type],
                relative_distance=relative_distance_mapping[dl.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache, cache_offset=c_off, position_ids=position_ids,
            )
            if dl.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh
        if loop_idx == 1 and mode == "p2_exit":
            h = gate.apply_p2_exit(h)
            break

    # Extra passes (P=4, P=5)
    target_ex = 0 if mode in ("p2_exit", "p3") else (1 if mode == "p4" else gate.extra_passes)
    for k in range(gate.extra_passes):
        if k >= target_ex:
            break
        prev_bs = bs[..., num_pre + 1 :, :]
        prev_h = h
        prev_h_msg = gate.adapt_msg(k, prev_h)
        hc, bc = pre_h, pre_bs
        c_off = int(lm.config.num_hidden_layers) + (native_passes + k - 1) * num_loop_layers - loop_start
        for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
            messages = lm.message_input(prev_bs, prev_h_msg, loop_layer_idx)
            nh = dl(
                hc, bc, messages,
                attention_mask=causal_mask_mapping[dl.attention_type],
                relative_distance=relative_distance_mapping[dl.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache, cache_offset=c_off, position_ids=position_ids,
            )
            if dl.is_block_boundary:
                bc = torch.cat([bc, hc.unsqueeze(-2)], dim=-2)
            hc = nh
        h, bs = gate.apply_step(k, h, bs, hc, bc)

    h_final = _run_coda(
        lm, h, bs, causal_mask_mapping, relative_distance_mapping, position_ids,
        inputs_embeds.dtype, checkpoint=False, cache=cache,
    )
    return mik.MoeModelOutputWithPast(last_hidden_state=h_final, cache=cache)


class VarLoopGenerateWrapper:
    """
    Exact variable-loop causal generation engine (`mode in {'p3', 'p4', 'p5', 'adaptive'}`).
    Handles KV alignment across adaptive exit passes via single-slot pass-KV carry-forward.
    """

    def __init__(self, model, tokenizer, gate: Optional[RLFVarLoopGate] = None, max_cache_len: int = 2048):
        self.model = model
        self.tokenizer = tokenizer
        self.gate = gate
        self.max_cache_len = int(max_cache_len)
        self.device = next(model.parameters()).device
        self.last_stats: Dict[str, object] = {}

    @torch.no_grad()
    def _forward_step(
        self,
        input_ids: torch.LongTensor,
        cache,
        pos_start: int,
        mode: str,
        halt_threshold: float,
    ) -> Tuple[torch.Tensor, int]:
        lm = self.model.model.language_model
        loop_start = int(lm.config.loop_layer_index_start)
        loop_end = int(lm.config.loop_layer_index_end)
        num_loop_layers = loop_end - loop_start
        native_passes = int(getattr(lm.config, "loop_num_passes", 3))
        extra = self.gate.extra_passes if (self.gate is not None and mode != "p3") else 0

        inputs_embeds = lm.embed_tokens(input_ids)
        T = int(inputs_embeds.shape[1])
        position_ids = torch.arange(pos_start, pos_start + T, device=inputs_embeds.device).unsqueeze(0)
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": mik.create_causal_mask(**mask_kwargs),
            "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }

        if cache is not None and len(cache.layers) == int(lm.config.num_hidden_layers):
            max_total_passes = native_passes + (self.gate.extra_passes if self.gate is not None else 0)
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (max_total_passes - 1)]

        h = inputs_embeds
        bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
        for dl in lm.layers[:loop_start]:
            nh = dl(
                h, bs,
                attention_mask=causal_mask_mapping[dl.attention_type],
                relative_distance=relative_distance_mapping[dl.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache, position_ids=position_ids,
            )
            if dl.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh

        pre_h, pre_bs = h, bs
        num_pre = pre_bs.shape[-2]

        # Pass 1
        for dl in lm.layers[loop_start:loop_end]:
            nh = dl(
                h, bs,
                attention_mask=causal_mask_mapping[dl.attention_type],
                relative_distance=relative_distance_mapping[dl.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache, position_ids=position_ids,
            )
            if dl.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh

        # Passes 2..3
        for loop_idx in range(1, native_passes):
            prev_bs = bs[..., num_pre + 1 :, :]
            prev_h = h
            h, bs = pre_h, pre_bs
            cache_offset = int(lm.config.num_hidden_layers) + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                nh = dl(
                    h, bs, messages,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache, cache_offset=cache_offset, position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

        used_passes = native_passes
        if extra > 0 and self.gate is not None:
            target_extra = 1 if mode == "p4" else extra
            for k in range(extra):
                should_halt = False
                if mode == "adaptive" and T == 1:
                    p_halt = float(torch.sigmoid(self.gate.halt_logit(k, h[:, -1:, :])).item())
                    if p_halt >= halt_threshold:
                        should_halt = True
                elif k >= target_extra:
                    should_halt = True

                if should_halt:
                    # Copy previous pass's token-pos KV slot forward cleanly so later tokens can loop deeper
                    if T == 1 and cache is not None:
                        src_base = int(lm.config.num_hidden_layers) + (native_passes + k - 2) * num_loop_layers
                        for rem_k in range(k, extra):
                            dst_base = int(lm.config.num_hidden_layers) + (native_passes + rem_k - 1) * num_loop_layers
                            for li in range(num_loop_layers):
                                _copy_cache_step(cache, src_base + li, dst_base + li, pos_start)
                    break

                prev_bs = bs[..., num_pre + 1 :, :]
                prev_h = h
                hc, bc = pre_h, pre_bs
                cache_offset = int(lm.config.num_hidden_layers) + (native_passes + k - 1) * num_loop_layers - loop_start
                for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                    messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                    nh = dl(
                        hc, bc, messages,
                        attention_mask=causal_mask_mapping[dl.attention_type],
                        relative_distance=relative_distance_mapping[dl.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=cache, cache_offset=cache_offset, position_ids=position_ids,
                    )
                    if dl.is_block_boundary:
                        bc = torch.cat([bc, hc.unsqueeze(-2)], dim=-2)
                    hc = nh
                h, bs = self.gate.apply_step(k, h, bs, hc, bc)
                used_passes += 1

        # Post-loop coda
        h_final = _run_coda(
            lm, h, bs, causal_mask_mapping, relative_distance_mapping, position_ids,
            inputs_embeds.dtype, checkpoint=False, cache=cache,
        )
        logits = self.model.logit_softcap(self.model.lm_head(h_final[:, -1:, :]).float())
        return logits, used_passes

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        mode: str = "adaptive",
        halt_threshold: float = 0.5,
        reasoning_effort: str = "medium",
        max_new_tokens: int = 560,
        max_thinking_tokens: int = 280,
    ) -> Tuple[str, Dict[str, object]]:
        capture_original_inkling_ops()
        from transformers import StaticCache

        messages = [{"role": "user", "content": prompt}]
        inp = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            reasoning_effort=reasoning_effort, return_dict=True, return_tensors="pt",
        )
        input_ids = inp["input_ids"].to(self.device)
        prompt_len = int(input_ids.shape[1])

        orig_np = int(self.model.model.language_model.config.loop_num_passes)
        extra_n = self.gate.extra_passes if (self.gate is not None and mode != "p3") else 0
        self.model.model.language_model.config.loop_num_passes = orig_np + extra_n
        try:
            cache = StaticCache(config=self.model.config.text_config, max_cache_len=self.max_cache_len)
        finally:
            self.model.model.language_model.config.loop_num_passes = orig_np

        exit_counts = {3: 0, 4: 0, 5: 0}
        gen_ids: List[int] = []
        eos_id = int(getattr(self.tokenizer, "eos_token_id", 200006) or 200006)
        tok_think = int(self.tokenizer.convert_tokens_to_ids("<|content_thinking|>"))
        tok_end_msg = int(self.tokenizer.convert_tokens_to_ids("<|end_message|>"))
        tok_model = int(self.tokenizer.convert_tokens_to_ids("<|message_model|>"))
        tok_text = int(self.tokenizer.convert_tokens_to_ids("<|content_text|>"))

        with native_autograd_ops():
            logits, _ = self._forward_step(input_ids, cache, 0, mode, halt_threshold)
            nxt = int(logits[:, -1, :].argmax(dim=-1).item())
            gen_ids.append(nxt)

            in_thinking = (nxt == tok_think)
            think_cnt = 0
            think_closed = False
            forced_q: List[int] = []

            t0 = time.time()
            pos = prompt_len
            max_gen = min(int(max_new_tokens), self.max_cache_len - prompt_len - 2)
            for _ in range(1, max_gen):
                if nxt == eos_id:
                    break
                cur_t = torch.tensor([[nxt]], device=self.device, dtype=torch.long)
                logits, used_p = self._forward_step(cur_t, cache, pos, mode, halt_threshold)
                exit_counts[used_p] = exit_counts.get(used_p, 0) + 1
                pos += 1

                if forced_q:
                    nxt = forced_q.pop(0)
                else:
                    nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                    if in_thinking:
                        think_cnt += 1
                        if nxt in (tok_end_msg, tok_text):
                            in_thinking = False
                        elif max_thinking_tokens > 0 and think_cnt >= max_thinking_tokens and not think_closed:
                            think_closed = True
                            in_thinking = False
                            forced_q = [tok_model, tok_text]
                            nxt = tok_end_msg
                    elif nxt == tok_think:
                        in_thinking = True

                gen_ids.append(nxt)

        dt = max(1e-6, time.time() - t0)
        tot_steps = max(1, sum(exit_counts.values()))
        mean_loops = sum(p * c for p, c in exit_counts.items()) / float(tot_steps)
        stats = {
            "mode": mode,
            "mean_loops": round(mean_loops, 3),
            "exit_counts": exit_counts,
            "n_tokens": len(gen_ids),
            "tok_s": round(len(gen_ids) / dt, 2),
        }
        self.last_stats = stats
        del cache
        return self.tokenizer.decode(gen_ids, skip_special_tokens=False), stats
