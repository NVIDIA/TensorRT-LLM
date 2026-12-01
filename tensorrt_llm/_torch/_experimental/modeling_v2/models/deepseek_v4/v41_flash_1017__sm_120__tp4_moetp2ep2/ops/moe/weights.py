# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time views of the routed experts and the shared expert for the decode kernels of this package.

Created once per layer after the weights are loaded (eager, never while capturing); the entry points only read
them.

Routed experts (``RoutedExpertWeights``): the kernels read TensorRT-LLM's own stacked MXFP4 storage in place:
  * ``w3_w1_weight`` viewed as uint8 [E, 2I, H/2] (w3 = up rows 0..I-1, then w1 = gate rows I..2I-1; E2M1 low
    nibble = even k, the engine's convention) and ``w2_weight`` as uint8 [E, H, I/2]: no weight copy, the
    kernels take the expert stride (2I rows) and the w1 / w3 row offsets;
  * the UE8M0 scales either from the routed-MoE ports' ONE shared raw copy (``scale_layout="raw"``:
    weights_raw_scales.moe_fp4_weights, the engine's [E, rows, K/32] layout and access pattern, which is what the
    engine measured; 101.25 MiB per layer, shared with the prefill path) or read in place in TensorRT-LLM's
    per-expert 128x4 swizzle (``scale_layout="swizzled"``: no copy; address math in helpers.sf_off; same products,
    tested bitwise against "raw"; not measured on the GPU yet).
Shared expert (``SharedTPWeights``): row / column views of GatedMLP's FP8 gate_up / down weights plus their block
scales as raw 32x32 UE8M0 bytes (ops/linear/weights.raw32_from_block128: each 128x128 power-of-two scale of
TensorRT-LLM's load-time requant repeated over its sixteen 32x32 blocks, 11.25 KiB + 5.6 KiB per layer), so the
engine's 576-column slices are scale-aligned exactly as in the engine and the kernels compute on the live weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from . import weights_raw_scales as _wrs

# The +6 exponent shift of the E2M1 -> E4M3 widening is exact only for scale bytes <= 248 (scales <= 2^121).
MAX_WEIGHT_SCALE_BYTE = 248


def _limit(swiglu_limit) -> float:
    """SwiGLU clamp as the kernels take it: <= 0 (None / inf) = no clamp."""
    if swiglu_limit is None:
        return 0.0
    v = float(swiglu_limit)
    return 0.0 if v == float("inf") else v


@dataclass
class RoutedExpertWeights:
    """One rank's routed experts as the decode kernels read them (see the module note).

    w13 uint8 [E, 2I, H/2] (w3 rows at w3_row0, w1 rows at w1_row0), s13 its UE8M0 scales (raw [E, 2I, H/32] or
    the swizzled flat bytes); w2 uint8 [E, H, I/2], s2 its scales. Local expert j is global expert e0 + j.
    limit: SwiGLU clamp (<= 0: none)."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    n_inter: int
    hidden: int
    num_local: int
    e0: int
    w1_row0: int
    w3_row0: int
    sf_swizzled: bool
    limit: float
    _desc: Dict[Tuple, object] = field(default_factory=dict, repr=False)

    @property
    def w13_rows(self) -> int:
        return self.w13.shape[1]

    @classmethod
    def from_module(cls, module, *, swiglu_limit: Optional[float], scale_layout: str = "raw",
                    check: bool = True) -> Optional["RoutedExpertWeights"]:
        """From the W4A8 MXFP4 x MXFP8 CUTLASS leaf (``ConfigurableMoE.backend``: owns w3_w1_weight & co,
        expert_size_per_partition, intermediate_size_per_partition, hidden_size, slot_start) after load_weights.
        "raw" takes (building on first use) the shared raw scale copy of weights_raw_scales.moe_fp4_weights; None
        while capturing when that copy does not exist yet. check: every scale byte <= MAX_WEIGHT_SCALE_BYTE
        (one device max + sync per tensor)."""
        assert scale_layout in ("raw", "swizzled"), scale_layout
        e = int(module.expert_size_per_partition)
        inter = int(module.intermediate_size_per_partition)
        hidden = int(module.hidden_size)
        w13 = module.w3_w1_weight.view(torch.uint8)
        w2 = module.w2_weight.view(torch.uint8)
        assert w13.shape == (e, 2 * inter, hidden // 2), (tuple(w13.shape), e, inter, hidden)
        assert w2.shape == (e, hidden, inter // 2), (tuple(w2.shape), e, inter, hidden)
        if scale_layout == "raw":
            mw = _wrs.moe_fp4_weights(module)
            if mw is None:
                return None
            s13, s2 = mw.s13, mw.s2
        else:
            s13 = module.w3_w1_weight_scale.contiguous().view(torch.uint8).reshape(-1)
            s2 = module.w2_weight_scale.contiguous().view(torch.uint8).reshape(-1)
            assert s13.numel() == e * _wrs._round_up(2 * inter, 128) * _wrs._round_up(hidden // 32, 4)
            assert s2.numel() == e * _wrs._round_up(hidden, 128) * _wrs._round_up(inter // 32, 4)
        out = cls(w13=w13, s13=s13, w2=w2, s2=s2, n_inter=inter, hidden=hidden, num_local=e,
                  e0=int(module.slot_start), w1_row0=inter, w3_row0=0, sf_swizzled=scale_layout == "swizzled",
                  limit=_limit(swiglu_limit))
        if check:
            out.check_scale_range()
        return out

    @classmethod
    def from_raw(cls, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor, w2: torch.Tensor,
                 s2: torch.Tensor, *, e0: int, limit: float, swizzle: bool = False) -> "RoutedExpertWeights":
        """From per-expert stacks in the checkpoint's / engine's layout (w1 / w3 [E, I, H/2], s1 / s3 [E, I, H/32],
        w2 [E, H, I/2], s2 [E, H, I/32]): builds TensorRT-LLM's stacked [w3; w1] (a copy). swizzle: store the
        scales 128x4-swizzled (weights_raw_scales.swizzle_128x4) to exercise the in-place path. Tests only."""
        u8 = lambda t: t.view(torch.uint8)  # noqa: E731
        w13 = torch.cat([u8(w3), u8(w1)], dim=1).contiguous()
        s13 = torch.cat([u8(s3), u8(s1)], dim=1).contiguous()
        w2_, s2_ = u8(w2).contiguous(), u8(s2).contiguous()
        e, n = w1.shape[0], w1.shape[1]
        if swizzle:
            s13 = _wrs.swizzle_128x4(s13).reshape(-1)
            s2_ = _wrs.swizzle_128x4(s2_).reshape(-1)
        return cls(w13=w13, s13=s13, w2=w2_, s2=s2_, n_inter=n, hidden=w2.shape[1], num_local=e, e0=int(e0),
                   w1_row0=n, w3_row0=0, sf_swizzled=swizzle, limit=_limit(limit))

    def check_scale_range(self) -> None:
        for s in (self.s13, self.s2):
            mx = int(s.max())
            if mx > MAX_WEIGHT_SCALE_BYTE:
                raise ValueError(f"MXFP4 weight scale byte {mx} > {MAX_WEIGHT_SCALE_BYTE}: the E2M1 -> E4M3 "
                                 "widening (+6 exponent) would overflow")

    def tma_desc(self, which: str, bn: int, bk: int):
        """Host TensorDescriptor over the stored [E * rows, K/2] bytes (block [bn, bk/2]), cached per tile, or
        None when Triton has no host tensor descriptors."""
        key = (which, bn, bk)
        d = self._desc.get(key)
        if d is None:
            try:
                from triton.tools.tensor_descriptor import TensorDescriptor
            except ImportError:
                return None
            w = self.w13 if which == "w13" else self.w2
            e, rows, kh = w.shape
            d = TensorDescriptor.from_tensor(w.reshape(e * rows, kh), [bn, bk // 2])
            self._desc[key] = d
        return d


# ---- shared expert ---------------------------------------------------------------------------------------

@dataclass
class SharedTPWeights:
    """One rank's 1/world slice of the shared expert (intermediate columns [c0, c0 + q) of its stored shard).

    w_gu [2I_s, H] E4M3: gate rows [0, I_s) then up rows [I_s, 2I_s) (TensorRT-LLM GatedMLP gate_up_proj; I_s its
    intermediate width), s_gu [2I_s/32, H/32] raw UE8M0; w_dn [H, I_s] E4M3, s_dn [H/32, I_s/32] raw UE8M0."""

    w_gu: torch.Tensor
    s_gu: torch.Tensor
    w_dn: torch.Tensor
    s_dn: torch.Tensor
    inter_shard: int
    c0: int
    q: int
    limit: float

    @classmethod
    def from_gated_mlp(cls, gate_up_weight: torch.Tensor, gate_up_scale: torch.Tensor, down_weight: torch.Tensor,
                       down_scale: torch.Tensor, *, part_index: int, parts: int,
                       swiglu_limit: Optional[float]) -> "SharedTPWeights":
        """From GatedMLP(FP8_BLOCK_SCALES) parameters after load (gate_up_proj.weight / .weight_scale,
        down_proj.weight / .weight_scale: FP32 128x128 power-of-two grid or SM120's packed UE8M0 int32 layout).
        The rank holding column shard s as row part p (_v4.shared_expert_row_split_layout) computes the p-th of
        ``parts`` equal column slices of its shard: TP4 (shard 1152, parts 2) -> 576 columns, rank r -> global
        intermediate columns 1152 * (r % 2) + 576 * (r // 2), each computed exactly once over the 4 ranks."""
        from ..linear.weights import block128_table, raw32_from_block128
        two_i, h = gate_up_weight.shape
        n_out, i_s = down_weight.shape
        assert two_i == 2 * i_s and n_out == h, (tuple(gate_up_weight.shape), tuple(down_weight.shape))
        assert gate_up_weight.dtype == torch.float8_e4m3fn and down_weight.dtype == torch.float8_e4m3fn
        assert gate_up_weight.is_contiguous() and down_weight.is_contiguous()
        q = i_s // parts
        assert i_s % parts == 0 and q % 64 == 0, (i_s, parts)
        s_gu = raw32_from_block128(block128_table(gate_up_scale, two_i, h), two_i, h)
        s_dn = raw32_from_block128(block128_table(down_scale, n_out, i_s), n_out, i_s)
        return cls(w_gu=gate_up_weight, s_gu=s_gu, w_dn=down_weight, s_dn=s_dn, inter_shard=i_s,
                   c0=part_index * q, q=q, limit=_limit(swiglu_limit))

    @classmethod
    def from_checkpoint(cls, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor,
                        w2: torch.Tensor, s2: torch.Tensor, *, rank: int, world: int,
                        limit: float) -> "SharedTPWeights":
        """From the checkpoint's full FP8 shared expert (w1 / w3 [I, H], w2 [H, I], 32x32 UE8M0 scales): the
        engine's slices (rank r computes columns [r * I/world, (r + 1) * I/world)). Builds a stacked gate_up copy.
        Tests only."""
        i = w1.shape[0]
        q = i // world
        assert i % world == 0 and q % 64 == 0
        u8 = lambda t: t.view(torch.uint8)  # noqa: E731
        w_gu = torch.cat([w1, w3], dim=0).contiguous()
        s_gu = torch.cat([u8(s1), u8(s3)], dim=0).contiguous()
        return cls(w_gu=w_gu, s_gu=s_gu, w_dn=w2.contiguous(), s_dn=u8(s2).contiguous(), inter_shard=i,
                   c0=rank * q, q=q, limit=_limit(limit))

    def slices(self) -> tuple:
        """(w1_r, s1_r, w3_r, s3_r, w2_r, s2_r): contiguous row views of gate / up (+ scale rows), strided K-column
        views of down (+ scale columns). No copies."""
        c0, q, i_s = self.c0, self.q, self.inter_shard
        b0, qb, ib = c0 // 32, q // 32, i_s // 32
        return (self.w_gu[c0:c0 + q], self.s_gu[b0:b0 + qb],
                self.w_gu[i_s + c0:i_s + c0 + q], self.s_gu[ib + b0:ib + b0 + qb],
                self.w_dn[:, c0:c0 + q], self.s_dn[:, b0:b0 + qb])
