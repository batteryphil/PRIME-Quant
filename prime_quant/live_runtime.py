# Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
"""
True In-VRAM Compressed PyTorch + Triton Runtime (`PrimeLiveModule`)
====================================================================
Keeps weights permanently compressed in GPU VRAM (`2.50 bpw` `Q2_G32` / `P2_G32` or `4.50 bpw` `P4_G32`)
and dequantizes on-the-fly per layer forward pass with zero persistent `FP16`/`BF16` weight copy!
Supports `linear`, `embedding`, `conv2d`, and `conv3d`, plus `<1.5s` `torch.device("meta")`
SafeTensors v2 serialization and loading.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .codebooks import P2_LUT_LIST, P4_LUT_LIST, pack_p2_u8, pack_p4_u8, pack_q2_g32

_BYTE_LUT_CACHE: Dict[Tuple[torch.device, torch.dtype, str], torch.Tensor] = {}
_TRITON_LUT_CACHE: Dict[Tuple[torch.device, str], torch.Tensor] = {}

try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _unpack_p4_g32_triton(
        qp_ptr,
        df_ptr,
        lut_ptr,
        out_ptr,
        n_blocks,
        BLOCK_B: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(df_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs16 = _tl.arange(0, 16)
        byte_idx = b[:, None] * 16 + offs16[None, :]
        packed = _tl.load(qp_ptr + byte_idx, mask=b_mask[:, None], other=0).to(_tl.int32)
        v_lo = _tl.load(lut_ptr + (packed & 0x0F)) * scale[:, None]
        v_hi = _tl.load(lut_ptr + ((packed >> 4) & 0x0F)) * scale[:, None]
        v_full = _tl.interleave(v_lo, v_hi).to(out_ptr.dtype.element_ty)
        offs32 = _tl.arange(0, 32)
        out_idx = b[:, None] * 32 + offs32[None, :]
        _tl.store(out_ptr + out_idx, v_full, mask=b_mask[:, None])

    @_triton.jit
    def _unpack_q2_g32_triton(
        qp_ptr,
        df_ptr,
        out_ptr,
        n_blocks,
        BLOCK_B: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(df_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs8 = _tl.arange(0, 8)
        byte_idx = b[:, None] * 8 + offs8[None, :]
        packed = _tl.load(qp_ptr + byte_idx, mask=b_mask[:, None], other=0).to(_tl.int32)
        c0 = ((packed & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c1 = (((packed >> 2) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c2 = (((packed >> 4) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c3 = (((packed >> 6) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        ce = _tl.interleave(c0, c2)
        co = _tl.interleave(c1, c3)
        v_full = _tl.interleave(ce, co).to(out_ptr.dtype.element_ty)
        offs32 = _tl.arange(0, 32)
        out_idx = b[:, None] * 32 + offs32[None, :]
        _tl.store(out_ptr + out_idx, v_full, mask=b_mask[:, None])

    @_triton.jit
    def _dequant_p4_i8_triton(
        q_ptr,
        d_ptr,
        lut_ptr,
        out_ptr,
        n_blocks,
        BLOCK_B: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(d_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs32 = _tl.arange(0, 32)
        idx = b[:, None] * 32 + offs32[None, :]
        qi = _tl.load(q_ptr + idx, mask=b_mask[:, None], other=8).to(_tl.int32)
        v_full = (_tl.load(lut_ptr + qi) * scale[:, None]).to(out_ptr.dtype.element_ty)
        _tl.store(out_ptr + idx, v_full, mask=b_mask[:, None])

    _HAS_TRITON_UNPACK = True
except Exception:
    _HAS_TRITON_UNPACK = False


def _get_triton_lut(device: torch.device, fmt: str = "p4_0") -> torch.Tensor:
    key = (device, fmt)
    lut = _TRITON_LUT_CACHE.get(key)
    if lut is None:
        vals = P4_LUT_LIST if fmt == "p4_0" else P2_LUT_LIST
        lut = torch.tensor(vals, device=device, dtype=torch.float32).contiguous()
        _TRITON_LUT_CACHE[key] = lut
    return lut


def dequant_p4_i8_fast(q_i8: torch.Tensor, d_f32: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Fast Triton `int8` `P4_0` -> `target_dtype` unpacker (`~0.5 ms` on `[14336, 3072]`) for STE & GPTQ."""
    rows, pcols = q_i8.shape
    if (
        _HAS_TRITON_UNPACK
        and q_i8.is_cuda
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (pcols & 31) == 0
    ):
        out = torch.empty((rows, pcols), device=q_i8.device, dtype=target_dtype)
        nb = rows * (pcols // 32)
        grid = (_triton.cdiv(nb, 32),)
        _dequant_p4_i8_triton[grid](
            q_i8, d_f32.contiguous(), _get_triton_lut(q_i8.device, "p4_0"), out, nb, BLOCK_B=32
        )
        return out
    lut = _get_triton_lut(q_i8.device, "p4_0")
    return (lut[q_i8.long()].view(rows, pcols // 32, 32) * d_f32.float().unsqueeze(-1)).view(rows, pcols).to(target_dtype)


def _get_byte_lut(device: torch.device, dtype: torch.dtype, fmt: str) -> torch.Tensor:
    key = (device, dtype, fmt)
    lut = _BYTE_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(256, dtype=torch.int32)
        if fmt == "q2_0":
            c0 = (idx & 0x03) - 2
            c1 = ((idx >> 2) & 0x03) - 2
            c2 = ((idx >> 4) & 0x03) - 2
            c3 = ((idx >> 6) & 0x03) - 2
            lut = torch.stack([c0, c1, c2, c3], dim=-1).to(device=device, dtype=dtype).contiguous()
        elif fmt == "p2_0":
            p2_t = torch.tensor(P2_LUT_LIST, dtype=torch.float32)
            lut = torch.stack(
                [p2_t[idx & 0x03], p2_t[(idx >> 2) & 0x03], p2_t[(idx >> 4) & 0x03], p2_t[(idx >> 6) & 0x03]], dim=-1
            ).to(device=device, dtype=dtype).contiguous()
        else:
            p4_t = torch.tensor(P4_LUT_LIST, dtype=torch.float32)
            lut = torch.stack([p4_t[idx & 0x0F], p4_t[(idx >> 4) & 0x0F]], dim=-1).to(device=device, dtype=dtype).contiguous()
        _BYTE_LUT_CACHE[key] = lut
    return lut


def weight_to_2d_tap_separated(mod: nn.Module, G: int = 32) -> Tuple[torch.Tensor, int, int, Tuple[int, ...], bool]:
    """
    Maps `Linear`, `Embedding`, `Conv2d`, or `Conv3d` weights to `[rows, pcols]` (`pcols % G == 0`),
    isolating spatial/temporal `Conv2d`/`Conv3d` kernel taps `(kT, kH, kW)` into separate rows so
    that every `G`-element quantization block lies strictly along `C_in` without cross-tap bleeding.
    """
    w = mod.weight.detach().float()
    orig_shape = tuple(w.shape)
    if isinstance(mod, (nn.Linear, nn.Embedding)):
        rows, cols = w.shape
        tap_perm = False
        w2 = w
    elif isinstance(mod, (nn.Conv2d, nn.Conv3d)):
        spatial_prod = 1
        for d in orig_shape[2:]:
            spatial_prod *= d
        if spatial_prod > 1 and orig_shape[1] >= G and (orig_shape[1] % G == 0):
            perm = [0] + list(range(2, len(orig_shape))) + [1]
            w_p = w.permute(*perm).contiguous()
            cols = orig_shape[1]
            rows = w.numel() // cols
            w2 = w_p.view(rows, cols)
            tap_perm = True
        else:
            rows = orig_shape[0]
            cols = w.numel() // rows
            w2 = w.reshape(rows, cols)
            tap_perm = False
    else:
        raise TypeError(f"Unsupported module type: {type(mod)}")

    pad_c = (G - (cols % G)) % G
    if pad_c > 0:
        w2 = F.pad(w2, (0, pad_c), value=0.0)
    return w2, rows, cols, orig_shape, tap_perm


def reconstruct_from_2d(w2: torch.Tensor, orig_shape: Tuple[int, ...], tap_perm: bool, dtype: torch.dtype) -> torch.Tensor:
    if not tap_perm:
        return w2.reshape(orig_shape).to(dtype)
    c_out = orig_shape[0]
    c_in = orig_shape[1]
    sp = orig_shape[2:]
    w_p = w2.view(c_out, *sp, c_in)
    inv_perm = [0, len(orig_shape) - 1] + list(range(1, len(orig_shape) - 1))
    return w_p.permute(*inv_perm).contiguous().to(dtype)


class PrimeLiveModule(nn.Module):
    """
    In-VRAM compressed module (`p4_0`, `p2_0`, or `q2_0`, `G=32`) supporting `linear`, `embedding`,
    `conv2d`, and `conv3d` with on-the-fly Triton unpacking and `_keep_in_fp32_modules` protection.
    """

    def __init__(
        self,
        op_kind: str,
        fmt: str,
        orig_shape: Tuple[int, ...],
        cols: int,
        tap_perm: bool,
        q_pack: torch.Tensor,
        d_f16: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        conv_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        assert fmt in ("p4_0", "p2_0", "q2_0")
        self.op_kind = op_kind
        self.fmt = fmt
        self.orig_shape = orig_shape
        self.rows = q_pack.shape[0]
        self.cols = cols
        self.pcols = q_pack.shape[1] * (4 if fmt in ("q2_0", "p2_0") else 2)
        assert d_f16.ndim == 2 and d_f16.shape[0] == self.rows and (self.pcols % d_f16.shape[1] == 0)
        self.group_size = self.pcols // d_f16.shape[1]
        self.tap_perm = tap_perm
        self.compute_dtype = compute_dtype
        self.conv_kwargs = conv_kwargs or {}

        if op_kind == "linear":
            self.in_features = orig_shape[1]
            self.out_features = orig_shape[0]
        elif op_kind == "embedding":
            self.num_embeddings = orig_shape[0]
            self.embedding_dim = orig_shape[1]
        else:
            self.out_channels = orig_shape[0]
            self.in_channels = orig_shape[1] * self.conv_kwargs.get("groups", 1)
            self.kernel_size = orig_shape[2:]
            self.stride = self.conv_kwargs.get("stride", 1)
            self.padding = self.conv_kwargs.get("padding", 0)
            self.dilation = self.conv_kwargs.get("dilation", 1)
            self.groups = self.conv_kwargs.get("groups", 1)

        self.register_buffer("q_pack", q_pack.to(torch.uint8).contiguous())
        self.register_buffer("d_f16", d_f16.to(torch.float16).contiguous())
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)
        if bias is not None:
            self.register_buffer("bias", bias.to(compute_dtype).contiguous())
        else:
            self.bias = None

    def _apply(self, fn, recurse=True):
        # Preserve exact FP16 scale mantissa and FP32-protected bias across dtype casts
        # (e.g., `model.to(torch.bfloat16)`), while still honoring device transfers.
        orig_d = self.d_f16
        orig_bias = self.bias
        super()._apply(fn, recurse=recurse)
        target_dev = self.q_pack.device
        if not orig_d.is_meta and not self.d_f16.is_meta:
            if self.d_f16.dtype != torch.float16:
                self.d_f16 = orig_d if orig_d.device == target_dev else orig_d.to(device=target_dev, dtype=torch.float16)
        elif self.d_f16.dtype != torch.float16:
            self.d_f16 = self.d_f16.to(torch.float16)
        if self.compute_dtype == torch.float32:
            if self._dtype_anchor.dtype != torch.float32:
                self._dtype_anchor = nn.Parameter(
                    torch.empty(0, device=target_dev, dtype=torch.float32), requires_grad=False
                )
            if orig_bias is not None and not orig_bias.is_meta and not self.bias.is_meta:
                if self.bias.dtype != torch.float32:
                    self.bias = orig_bias if orig_bias.device == target_dev else orig_bias.to(device=target_dev, dtype=torch.float32)
            elif self.bias is not None and self.bias.dtype != torch.float32:
                self.bias = self.bias.to(torch.float32)
        return self

    @property
    def weight(self) -> torch.Tensor:
        return self._dtype_anchor

    def unpack_weight(self, target_dtype: torch.dtype) -> torch.Tensor:
        qp = self.q_pack
        G = self.group_size
        if (
            _HAS_TRITON_UNPACK
            and qp.is_cuda
            and G == 32
            and self.fmt in ("p4_0", "q2_0")
            and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.pcols & 31) == 0
        ):
            w2 = torch.empty((self.rows, self.pcols), device=qp.device, dtype=target_dtype)
            n_blocks = self.rows * (self.pcols // 32)
            grid = (_triton.cdiv(n_blocks, 32),)
            if self.fmt == "p4_0":
                _unpack_p4_g32_triton[grid](qp, self.d_f16, _get_triton_lut(qp.device, "p4_0"), w2, n_blocks, BLOCK_B=32)
            else:
                _unpack_q2_g32_triton[grid](qp, self.d_f16, w2, n_blocks, BLOCK_B=32)
            if self.pcols > self.cols:
                w2 = w2[:, : self.cols]
            return reconstruct_from_2d(w2, self.orig_shape, self.tap_perm, target_dtype)

        df = self.d_f16.float().unsqueeze(-1)
        lut = _get_byte_lut(qp.device, torch.float32, self.fmt)
        cv = F.embedding(qp.to(torch.int32), lut).view(self.rows, self.pcols // G, G)
        w2 = (cv * df).to(target_dtype).view(self.rows, self.pcols)
        if self.pcols > self.cols:
            w2 = w2[:, : self.cols]
        return reconstruct_from_2d(w2, self.orig_shape, self.tap_perm, target_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.op_kind == "embedding":
            flat = x.reshape(-1)
            n_sel = int(flat.numel())
            qp_s = self.q_pack.index_select(0, flat)
            df_s = self.d_f16.index_select(0, flat)
            dt_e = self.compute_dtype
            G = self.group_size
            if (
                _HAS_TRITON_UNPACK
                and qp_s.is_cuda
                and G == 32
                and self.fmt in ("p4_0", "q2_0")
                and dt_e in (torch.bfloat16, torch.float16, torch.float32)
                and (self.pcols & 31) == 0
            ):
                w2 = torch.empty((n_sel, self.pcols), device=qp_s.device, dtype=dt_e)
                nb = n_sel * (self.pcols // 32)
                grid = (_triton.cdiv(nb, 32),)
                if self.fmt == "p4_0":
                    _unpack_p4_g32_triton[grid](qp_s, df_s, _get_triton_lut(qp_s.device, "p4_0"), w2, nb, BLOCK_B=32)
                else:
                    _unpack_q2_g32_triton[grid](qp_s, df_s, w2, nb, BLOCK_B=32)
            else:
                lut = _get_byte_lut(qp_s.device, torch.float32, self.fmt)
                cv = F.embedding(qp_s.to(torch.int32), lut).view(n_sel, self.pcols // G, G)
                w2 = (cv * df_s.float().unsqueeze(-1)).to(dt_e).view(n_sel, self.pcols)
            if self.pcols > self.cols:
                w2 = w2[:, : self.cols]
            return w2.view(*x.shape, self.cols)

        dt = x.dtype
        w = self.unpack_weight(dt)
        b = (self.bias if self.bias.dtype == dt else self.bias.to(dt)) if self.bias is not None else None
        if self.op_kind == "linear":
            return F.linear(x, w, b)
        if self.op_kind == "conv2d":
            return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        return F.conv3d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


def get_submod(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def set_submod(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_mod
    else:
        setattr(parent, last, new_mod)


def _parse_tuple_or_int(s: str):
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        return tuple(int(x.strip()) for x in s[1:-1].split(",") if x.strip())
    return int(s)


@torch.no_grad()
def save_prime_safetensors(
    model: nn.Module,
    out_path: str,
    q_specs: Optional[Dict[str, Tuple[str, bool, torch.Tensor, torch.Tensor]]] = None,
    extra_meta: Optional[Dict[str, str]] = None,
) -> int:
    """
    Serializes a model whose quantized layers are either already `PrimeLiveModule`s or specified
    in `q_specs: module_name -> (fmt, tap_perm, q_codes_cpu, d_fp16_cpu)` into SafeTensors v2.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    meta: Dict[str, str] = {"vault_visual_version": "2.0"}
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})

    q_names: List[str] = []
    if q_specs:
        for mname, (fmt, tap_perm, q_c, d_c) in q_specs.items():
            q_names.append(mname)
            mod = get_submod(model, mname)
            orig_shape = getattr(mod, "orig_shape", None) or tuple(mod.weight.shape)
            cols = getattr(mod, "cols", orig_shape[1] if tap_perm else int(mod.weight.numel() // orig_shape[0]))
            if isinstance(mod, PrimeLiveModule):
                op_kind = mod.op_kind
            elif isinstance(mod, nn.Embedding):
                op_kind = "embedding"
            elif isinstance(mod, nn.Linear):
                op_kind = "linear"
            elif isinstance(mod, nn.Conv2d):
                op_kind = "conv2d"
            else:
                op_kind = "conv3d"
            conv_kw = f"{mod.stride}|{mod.padding}|{mod.dilation}|{mod.groups}" if op_kind in ("conv2d", "conv3d") else ""
            meta[f"mod:{mname}"] = f"{op_kind};{fmt};{int(tap_perm)};{cols};{','.join(map(str, orig_shape))};{conv_kw}"
            if fmt == "q2_0":
                tensors[f"{mname}.__q"] = pack_q2_g32(q_c)
            elif fmt == "p2_0":
                tensors[f"{mname}.__q"] = pack_p2_u8(q_c)
            else:
                tensors[f"{mname}.__q"] = pack_p4_u8(q_c)
            tensors[f"{mname}.__d"] = d_c.detach().cpu().to(torch.float16).contiguous()
            bias_t = mod.bias.detach().cpu() if getattr(mod, "bias", None) is not None and mod.bias is not None else None
            if bias_t is not None:
                if bias_t.dtype == torch.float32 and getattr(mod, "compute_dtype", None) != torch.float32:
                    bias_t = bias_t.to(torch.bfloat16)
                tensors[f"{mname}.__b"] = bias_t.contiguous()
    else:
        for mname, mod in model.named_modules():
            if isinstance(mod, PrimeLiveModule):
                q_names.append(mname)
                conv_kw = f"{mod.stride}|{mod.padding}|{mod.dilation}|{mod.groups}" if mod.op_kind in ("conv2d", "conv3d") else ""
                meta[f"mod:{mname}"] = f"{mod.op_kind};{mod.fmt};{int(mod.tap_perm)};{mod.cols};{','.join(map(str, mod.orig_shape))};{conv_kw}"
                tensors[f"{mname}.__q"] = mod.q_pack.detach().cpu().contiguous()
                tensors[f"{mname}.__d"] = mod.d_f16.detach().cpu().to(torch.float16).contiguous()
                if mod.bias is not None:
                    bt = mod.bias.detach().cpu()
                    if bt.dtype == torch.float32 and mod.compute_dtype != torch.float32:
                        bt = bt.to(torch.bfloat16)
                    tensors[f"{mname}.__b"] = bt.contiguous()

    keep_fp32_set = set(getattr(model, "_keep_in_fp32_modules", None) or ())
    q_pfxs = tuple(f"{m}." for m in q_names)
    seen_ptrs = set()
    for pname, p in model.named_parameters():
        if pname.startswith(q_pfxs) or pname.endswith("._dtype_anchor") or p.numel() == 0:
            continue
        if p.data_ptr() in seen_ptrs:
            meta[f"tied:{pname}"] = "1"
            continue
        seen_ptrs.add(p.data_ptr())
        t = p.detach().cpu()
        is_fp32_prot = any(seg in keep_fp32_set for seg in pname.split("."))
        if is_fp32_prot:
            tensors[pname] = t.to(torch.float32 if t.dtype in (torch.float16, torch.bfloat16) else t.dtype).contiguous()
        elif t.dtype == torch.bfloat16:
            tensors[pname] = t.contiguous()
        elif t.is_floating_point() and float(t.abs().max().item()) <= 60000.0:
            tensors[pname] = t.to(torch.float16).contiguous()
        else:
            tensors[pname] = t.contiguous()

    save_file(tensors, out_path, metadata=meta)
    return os.path.getsize(out_path)


@torch.no_grad()
def load_prime_safetensors(
    skeleton_model: nn.Module,
    safetensors_path: str,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """
    Hydrates a `torch.device("meta")` or CPU `skeleton_model` with in-VRAM `PrimeLiveModule`s
    in `<1.5s`, honoring `_keep_in_fp32_modules` and tied `shared <-> encoder.embed_tokens`.
    """
    keep_fp32_set = set(getattr(skeleton_model, "_keep_in_fp32_modules", None) or ())
    n_2bit, n_4bit = 0, 0
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())

        for mk, mval in sorted(meta.items()):
            if not mk.startswith("mod:"):
                continue
            mname = mk[4:]
            op_kind, fmt, tap_s, cols_s, shape_s, conv_s = mval.split(";", 5)
            tap_perm = bool(int(tap_s))
            cols = int(cols_s)
            orig_shape = tuple(int(x) for x in shape_s.split(","))
            conv_kw = {}
            if conv_s:
                st_s, pa_s, di_s, gr_s = conv_s.split("|")
                conv_kw = {
                    "stride": _parse_tuple_or_int(st_s),
                    "padding": _parse_tuple_or_int(pa_s),
                    "dilation": _parse_tuple_or_int(di_s),
                    "groups": int(gr_s),
                }
            qp = f.get_tensor(f"{mname}.__q").to(device)
            df = f.get_tensor(f"{mname}.__d").to(device)
            bt = f.get_tensor(f"{mname}.__b").to(device) if f"{mname}.__b" in keys else None
            is_fp32_mod = any(seg in keep_fp32_set for seg in mname.split("."))
            eff_dt = torch.float32 if is_fp32_mod else compute_dtype

            live_mod = PrimeLiveModule(
                op_kind=op_kind,
                fmt=fmt,
                orig_shape=orig_shape,
                cols=cols,
                tap_perm=tap_perm,
                q_pack=qp,
                d_f16=df,
                bias=bt,
                compute_dtype=eff_dt,
                conv_kwargs=conv_kw,
            ).to(device)
            set_submod(skeleton_model, mname, live_mod)
            if fmt in ("q2_0", "p2_0"):
                n_2bit += 1
            else:
                n_4bit += 1

        for k in keys:
            if k.endswith((".__q", ".__d", ".__b")):
                continue
            parts = k.split(".")
            parent = get_submod(skeleton_model, ".".join(parts[:-1])) if len(parts) > 1 else skeleton_model
            leaf = parts[-1]
            if hasattr(parent, "_parameters") and leaf in parent._parameters and parent._parameters[leaf] is not None:
                p_tgt = parent._parameters[leaf]
                t_src = f.get_tensor(k)
                is_fp32_prot = any(seg in keep_fp32_set for seg in k.split("."))
                tgt_dt = (
                    (torch.float32 if t_src.dtype in (torch.float16, torch.bfloat16) else t_src.dtype)
                    if is_fp32_prot
                    else (compute_dtype if p_tgt.is_floating_point() else p_tgt.dtype)
                )
                parent._parameters[leaf] = nn.Parameter(t_src.to(device=device, dtype=tgt_dt), requires_grad=False)

        if hasattr(skeleton_model, "tie_weights"):
            try:
                skeleton_model.tie_weights()
            except Exception:
                pass
        if (
            hasattr(skeleton_model, "shared")
            and hasattr(skeleton_model, "encoder")
            and hasattr(skeleton_model.encoder, "embed_tokens")
            and isinstance(skeleton_model.shared, PrimeLiveModule)
        ):
            skeleton_model.encoder.embed_tokens = skeleton_model.shared

        vault_mods = {m for m in skeleton_model.modules() if isinstance(m, PrimeLiveModule)}
        moved_ptrs: Dict[Tuple[int, bool], nn.Parameter] = {}
        for sub_path, sub in skeleton_model.named_modules():
            if sub in vault_mods:
                continue
            for pname, p in sub._parameters.items():
                if p is not None and not p.is_meta:
                    full_n = f"{sub_path}.{pname}" if sub_path else pname
                    is_fp32_prot = any(seg in keep_fp32_set for seg in full_n.split("."))
                    pkey = (p.data_ptr(), is_fp32_prot)
                    if pkey not in moved_ptrs:
                        tgt_dt = (
                            (torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype)
                            if is_fp32_prot
                            else (compute_dtype if p.is_floating_point() else p.dtype)
                        )
                        moved_ptrs[pkey] = nn.Parameter(p.data.to(device=device, dtype=tgt_dt), requires_grad=p.requires_grad)
                    sub._parameters[pname] = moved_ptrs[pkey]
            for bname, b in sub._buffers.items():
                if b is not None and not b.is_meta:
                    full_bn = f"{sub_path}.{bname}" if sub_path else bname
                    is_fp32_prot = any(seg in keep_fp32_set for seg in full_bn.split("."))
                    tgt_bdt = (
                        (torch.float32 if b.dtype in (torch.float16, torch.bfloat16) else b.dtype)
                        if is_fp32_prot
                        else (compute_dtype if b.is_floating_point() else b.dtype)
                    )
                    sub._buffers[bname] = b.to(device=device, dtype=tgt_bdt)

    skeleton_model.eval()
    vram_bytes = sum(b.numel() * b.element_size() for b in skeleton_model.buffers()) + sum(
        p.numel() * p.element_size() for p in skeleton_model.parameters()
    )
    return {
        "modules_2bit": n_2bit,
        "modules_4bit": n_4bit,
        "resident_vram_mb": round(vram_bytes / 1e6, 2),
        "file_mb": round(os.path.getsize(safetensors_path) / 1e6, 2),
    }
