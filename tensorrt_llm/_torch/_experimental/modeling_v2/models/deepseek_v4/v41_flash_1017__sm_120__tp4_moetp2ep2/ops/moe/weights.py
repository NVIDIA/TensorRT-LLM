# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time views of the routed experts and the shared expert for the czie-ported MoE kernels of this package
(decode: ``RoutedExpertWeights``; prefill: ``MoeFp4Weights``; shared expert: ``SharedTPWeights``).

The routed-expert operands are views of TensorRT-LLM's own storage, weights AND scales: the ports allocate no
device memory for them. (The first port kept a raw ``[E, N, K/32]`` copy of the expert scales, 101.25 MiB per MoE
layer and rank; the kernels now read the swizzled scales in place and that copy is gone.)

TensorRT-LLM's W4A8 MXFP4 x MXFP8 CUTLASS layer (``W4A8MXFP4MXFP8CutlassFusedMoEMethod``,
``moe/fused_moe/quantization.py`` ``MXFP4WeightCutlassFusedMoEMethod.load_expert_*``) stores:

* ``w3_w1_weight`` int64 ``[E, 2I, H/16]`` -> uint8 ``[E, 2I, H/2]``: per expert the I rows of w3 (up), then the I
  rows of w1 (gate), packed E2M1, low nibble = even k (czie's bytes); ``w2_weight`` int64 ``[E, H, I/16]`` -> uint8
  ``[E, H, I/2]``.
* ``w3_w1_weight_scale`` int32 ``[E, 2I, H/128]`` and ``w2_weight_scale`` int32 ``[E, H, I/128]``: UE8M0 bytes. Each
  expert's ``[rows, cols]`` byte matrix (cols = K/32) is interleaved on its own by
  ``torch.ops.trtllm.block_scale_interleave`` (``cpp/tensorrt_llm/thop/fp4Op.cpp`` ``BlockScaleInterleave`` ->
  ``thop/fp8Op.h`` ``computeSFIndex`` = ``cpp/tensorrt_llm/kernels/quantization.cuh`` ``get_sf_out_offset_128x4``):
  rows padded to 128, cols to 4, one ``rows_p * cols_p``-byte block per expert, byte (r, c) of an expert at::

      (r // 128) * (cols_p * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4

  i.e. 512-byte atoms of 128 rows x 4 columns, row-tile-major (every column group of rows 0..127, then rows
  128..255, ...). The loader pads the weights to rows % 128 == 0 and K % 128 == 0 (``weight_alignment`` 128), so
  there are no padding bytes in practice (this target: 2I = 2304, H/32 = 160; H = 5120, I/32 = 36).

The kernels address those bytes directly: ``helpers.sf_off`` / ``helpers.sf_kstep`` (Triton decode and prefill) and
``sf128x4Word`` in ``csrc/czieMoeMxPrefill.cu`` (native prefill). Because a row tile is contiguous, rows
``[r0, r1)`` of an expert with ``r0 % 128 == 0`` are themselves the 128x4 block of those rows: the w3 / w1 scale
operands are plain slices of the fused block (``scale_rows``).

Scale operands of the routed-MoE kernels: either *swizzled* uint8 ``[E, B]`` (2-D; B = round_up(N, 128) *
round_up(K/32, 4) bytes per expert block, ``stride(0)`` = the expert stride in bytes; what the model passes) or
*raw* uint8 ``[E, N, K/32]`` (3-D; the checkpoint's / czie's layout, built only by tests and the references).

``swizzled_offset`` is the address formula in torch; ``swizzle_128x4`` / ``unswizzle_128x4`` are the pure index
permutations (tests and references only: they allocate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

# The +6 exponent shift of the E2M1 -> E4M3 widening is exact only for scale bytes <= 248 (scales <= 2^121).
MAX_WEIGHT_SCALE_BYTE = 248


def _limit(swiglu_limit) -> float:
    """SwiGLU clamp as the kernels take it: <= 0 (None / inf) = no clamp."""
    if swiglu_limit is None:
        return 0.0
    v = float(swiglu_limit)
    return 0.0 if v == float("inf") else v


# ---- TensorRT-LLM's 128x4 scale swizzle -------------------------------------------------------------------

def round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


def swizzled_offset(r: torch.Tensor, c: torch.Tensor, cols: int) -> torch.Tensor:
    """Byte offset of scale (r, c) inside one expert's 128x4-swizzled block (cols = unpadded K/32): the formula of
    get_sf_out_offset_128x4, and of helpers.sf_off(SWZ=True) / czieMoeMxPrefill.cu sf128x4Word."""
    cols_p = round_up(cols, 4)
    return (r // 128) * (cols_p * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


def unswizzle_128x4(sf: torch.Tensor, batch: int, rows: int, cols: int) -> torch.Tensor:
    """128x4-swizzled UE8M0 bytes (any dtype / shape holding ``batch * rows_p * cols_p`` bytes, one block per batch
    entry) -> raw uint8 ``[batch, rows, cols]`` (a new tensor; tests and references only). Pure index permutation."""
    rows_p, cols_p = round_up(rows, 128), round_up(cols, 4)
    flat = sf.contiguous().view(torch.uint8).reshape(-1)
    assert flat.numel() == batch * rows_p * cols_p, (flat.numel(), batch, rows_p, cols_p)
    # [b, row tile, col tile, r % 32, (r % 128) // 32, c % 4] -> [b, row tile, (r % 128) // 32, r % 32, col tile, c % 4]
    v = flat.view(batch, rows_p // 128, cols_p // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    raw = v.reshape(batch, rows_p, cols_p)
    if rows_p != rows or cols_p != cols:
        raw = raw[:, :rows, :cols]
    return raw.contiguous()


def swizzle_128x4(raw: torch.Tensor) -> torch.Tensor:
    """Raw uint8 ``[batch, rows, cols]`` -> swizzled uint8 ``[batch, rows_p * cols_p]`` (zero padding): the pure-torch
    ``block_scale_interleave`` of every batch entry (tests and references only)."""
    batch, rows, cols = raw.shape
    rows_p, cols_p = round_up(rows, 128), round_up(cols, 4)
    pad = torch.zeros(batch, rows_p, cols_p, dtype=torch.uint8, device=raw.device)
    pad[:, :rows, :cols] = raw.view(torch.uint8)
    v = pad.view(batch, rows_p // 128, 4, 32, cols_p // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return v.reshape(batch, rows_p * cols_p).contiguous()


def swizzled_scales(sf: torch.Tensor, batch: int, rows: int, cols: int) -> torch.Tensor:
    """TensorRT-LLM's stored scale parameter (contiguous, any dtype, ``batch`` 128x4 blocks of a [rows, cols] byte
    matrix) as the kernels' swizzled operand: a uint8 ``[batch, rows_p * cols_p]`` VIEW (no copy)."""
    assert sf.is_contiguous(), "expert scales must be contiguous"
    flat = sf.view(torch.uint8).reshape(-1)
    nb = round_up(rows, 128) * round_up(cols, 4)
    assert flat.numel() == batch * nb, (flat.numel(), batch, rows, cols)
    return flat.view(batch, nb)


def scale_rows(s: torch.Tensor, r0: int, r1: int, cols: int) -> torch.Tensor:
    """Rows [r0, r1) of every expert of a swizzled ``[E, B]`` operand (cols = K/32): a view whose expert blocks are
    the 128x4 blocks of those rows. Row tiles are contiguous, so this needs r0 and r1 on row-tile boundaries."""
    cols_p = round_up(cols, 4)
    assert s.dim() == 2 and r0 % 128 == 0 and r1 % 128 == 0 and 0 <= r0 < r1 and r1 * cols_p <= s.shape[1], \
        (tuple(s.shape), r0, r1, cols)
    return s[:, r0 * cols_p:r1 * cols_p]


# ---- routed experts, decode ------------------------------------------------------------------------------

@dataclass
class RoutedExpertWeights:
    """One rank's routed experts as the decode kernels read them (see the module note).

    w13 uint8 [E, 2I, H/2] (w3 rows at w3_row0, w1 rows at w1_row0), s13 its UE8M0 scales; w2 uint8 [E, H, I/2], s2
    its scales. Scales swizzled uint8 [E, B] (sf_swizzled, the model's: views of TensorRT-LLM's parameters) or raw
    [E, rows, K/32] (tests). Local expert j is global expert e0 + j. limit: SwiGLU clamp (<= 0: none)."""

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
    def from_module(cls, module, *, swiglu_limit: Optional[float], check: bool = True) -> "RoutedExpertWeights":
        """From the W4A8 MXFP4 x MXFP8 CUTLASS leaf (``ConfigurableMoE.backend``: owns w3_w1_weight & co,
        expert_size_per_partition, intermediate_size_per_partition, hidden_size, slot_start) after load_weights.
        Weights and scales are views of the module's parameters (no device memory). check: every scale byte <=
        MAX_WEIGHT_SCALE_BYTE (one device max + sync per tensor)."""
        e = int(module.expert_size_per_partition)
        inter = int(module.intermediate_size_per_partition)
        hidden = int(module.hidden_size)
        w13 = module.w3_w1_weight.view(torch.uint8)
        w2 = module.w2_weight.view(torch.uint8)
        assert w13.shape == (e, 2 * inter, hidden // 2), (tuple(w13.shape), e, inter, hidden)
        assert w2.shape == (e, hidden, inter // 2), (tuple(w2.shape), e, inter, hidden)
        s13 = swizzled_scales(module.w3_w1_weight_scale, e, 2 * inter, hidden // 32)
        s2 = swizzled_scales(module.w2_weight_scale, e, hidden, inter // 32)
        out = cls(w13=w13, s13=s13, w2=w2, s2=s2, n_inter=inter, hidden=hidden, num_local=e,
                  e0=int(module.slot_start), w1_row0=inter, w3_row0=0, sf_swizzled=True, limit=_limit(swiglu_limit))
        if check:
            out.check_scale_range()
        return out

    @classmethod
    def from_raw(cls, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor, w2: torch.Tensor,
                 s2: torch.Tensor, *, e0: int, limit: float, swizzle: bool = True) -> "RoutedExpertWeights":
        """From per-expert stacks in the checkpoint's / engine's layout (w1 / w3 [E, I, H/2], s1 / s3 [E, I, H/32],
        w2 [E, H, I/2], s2 [E, H, I/32]): builds TensorRT-LLM's stacked [w3; w1] (a copy). swizzle: store the
        scales as TensorRT-LLM does (swizzle_128x4, the served layout); False keeps them raw (the reference
        addressing the swizzled path is checked against). Tests only."""
        u8 = lambda t: t.view(torch.uint8)  # noqa: E731
        w13 = torch.cat([u8(w3), u8(w1)], dim=1).contiguous()
        s13 = torch.cat([u8(s3), u8(s1)], dim=1).contiguous()
        w2_, s2_ = u8(w2).contiguous(), u8(s2).contiguous()
        e, n = w1.shape[0], w1.shape[1]
        if swizzle:
            s13 = swizzle_128x4(s13)
            s2_ = swizzle_128x4(s2_)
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


# ---- routed experts, prefill -----------------------------------------------------------------------------

_PREFILL_ATTR = "_czie_moe_fp4_weights"


@dataclass(frozen=True)
class MoeFp4Weights:
    """One layer's routed experts as the prefill kernels (prefill_mx, prefill_native) take them: views only.

    w1 / w3 uint8 [E, I, H/2] and w2 uint8 [E, H, I/2] are views of the module's weight storage (w1 / w3 row slices
    of ``w3_w1_weight``: not contiguous, expert stride 2I rows). s1 / s3 swizzled uint8 [E, I * H/32] are row-tile
    slices of ``s13`` = ``w3_w1_weight_scale`` as swizzled [E, 2I * H/32] (expert stride 2I * H/32 bytes); s2 =
    ``w2_weight_scale`` as swizzled [E, H * I/32]. ``e0`` = first global expert id of this rank (``slot_start``),
    ``n_local`` = E. The pointers are static for the module's life, which the native kernels' TMA descriptor cache
    relies on."""

    w1: torch.Tensor
    w3: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s3: torch.Tensor
    s2: torch.Tensor
    s13: torch.Tensor
    e0: int
    n_local: int
    inter: int
    hidden: int
    src_key: tuple


def _src_key(module) -> tuple:
    return (module.w3_w1_weight.data_ptr(), module.w2_weight.data_ptr(), module.w3_w1_weight_scale.data_ptr(),
            module.w2_weight_scale.data_ptr())


def build_moe_fp4_weights(module) -> MoeFp4Weights:
    """The prefill views of a W4A8 MXFP4 x MXFP8 CUTLASS MoE leaf (``module``: the object owning ``w3_w1_weight`` &
    co, i.e. ``ConfigurableMoE.backend``). No device memory. Not cached: use ``moe_fp4_weights``."""
    e = int(module.expert_size_per_partition)
    inter = int(module.intermediate_size_per_partition)
    hidden = int(module.hidden_size)
    w13 = module.w3_w1_weight.view(torch.uint8)
    w2 = module.w2_weight.view(torch.uint8)
    assert w13.shape == (e, 2 * inter, hidden // 2), (tuple(w13.shape), e, inter, hidden)
    assert w2.shape == (e, hidden, inter // 2), (tuple(w2.shape), e, inter, hidden)
    assert hidden % 128 == 0 and inter % 128 == 0, (hidden, inter)  # w1 / w3 scale rows start on a row tile
    s13 = swizzled_scales(module.w3_w1_weight_scale, e, 2 * inter, hidden // 32)
    s2 = swizzled_scales(module.w2_weight_scale, e, hidden, inter // 32)
    return MoeFp4Weights(
        w1=w13[:, inter:], w3=w13[:, :inter], w2=w2,
        s1=scale_rows(s13, inter, 2 * inter, hidden // 32), s3=scale_rows(s13, 0, inter, hidden // 32), s2=s2,
        s13=s13, e0=int(module.slot_start), n_local=e, inter=inter, hidden=hidden, src_key=_src_key(module))


def moe_fp4_weights(module, create: bool = True) -> Optional[MoeFp4Weights]:
    """The layer's cached ``MoeFp4Weights`` (built on first use when ``create``; views only, so building is legal
    at any time, also while capturing). None when absent and not creatable, or stale (the module's storage
    moved) and not creatable."""
    cached = getattr(module, _PREFILL_ATTR, None)
    if cached is not None and cached.src_key == _src_key(module):
        return cached
    if not create:
        return None
    built = build_moe_fp4_weights(module)
    setattr(module, _PREFILL_ATTR, built)
    return built


def invalidate(module) -> None:
    """Drop the cached prefill views (call after any in-place weight / scale update of the layer)."""
    if hasattr(module, _PREFILL_ATTR):
        delattr(module, _PREFILL_ATTR)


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
