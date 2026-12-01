# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' MXFP4 weights in the layout czie's MoE kernels read, shared by every czie-ported
routed-MoE path (decode and prefill). ONE helper, ONE cached copy per layer.

TensorRT-LLM stores a W4A8 MXFP4 x MXFP8 CUTLASS layer (``W4A8MXFP4MXFP8CutlassFusedMoEMethod``) as

* ``w3_w1_weight`` int64 ``[E, 2I, H/16]``: per expert the I rows of w3 (up) and then the I rows of w1 (gate),
  packed E2M1, low nibble = even k. Viewed as uint8 ``[E, 2I, H/2]`` these are the same bytes czie stores
  for its ``w3`` / ``w1`` ``[E, I, H/2]``, so the weights are used in place as row-slice views (no copy).
* ``w2_weight`` int64 ``[E, H, I/16]`` -> uint8 ``[E, H, I/2]``: czie's ``w2``, used in place.
* ``w3_w1_weight_scale`` int32 ``[E, 2I, H/128]`` and ``w2_weight_scale`` int32 ``[E, H, I/128]``: UE8M0
  bytes, each expert's ``[rows, cols]`` byte matrix in the 128x4 swizzle of ``block_scale_interleave``
  (rows padded to 128, cols to 4; byte (r, c) at
  ``(r // 128) * (cols_p * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4``).

czie's kernels read raw row-major UE8M0 scales ``[E, N, K/32]``, so this module keeps ONE raw copy of both
scale tensors per layer:

* ``s13`` uint8 ``[E, 2I, H/32]`` (rows as ``w3_w1_weight``: w3 rows ``[0, I)``, w1 rows ``[I, 2I)``),
  with views ``s3 = s13[:, :I]`` and ``s1 = s13[:, I:]``;
* ``s2`` uint8 ``[E, H, I/32]``.

Memory (DeepSeek-V4.1-Flash, this target: E = 192 local experts, I = 1152 per rank, H = 5120):
``s13`` 192 * 2304 * 160 B = 67.5 MiB, ``s2`` 192 * 5120 * 36 B = 33.75 MiB, i.e. **101.25 MiB per MoE layer**
on every rank (the swizzled originals stay: CUTLASS and the FlashInfer decode chain still read them).

When it must run: after the layer's weights and scales are loaded AND interleaved (TRT-LLM swizzles the
scales inside ``load_expert_w*_weight_scale_mxfp4``, i.e. during ``load_weights``), and BEFORE the KV-cache
memory is sized and before any CUDA-graph capture, so the copy is ordinary (non-graph-pool) memory that the
memory profiler sees. The model's ``post_load_weights`` is the place (INTEGRATION_PREFILL.md). Any later
in-place weight update (weight reload, online EPLB) must call ``invalidate`` and rebuild.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

_CACHE_ATTR = "_czie_moe_fp4_weights"


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


def swizzled_offset(r: torch.Tensor, c: torch.Tensor, cols: int) -> torch.Tensor:
    """Byte offset of raw scale (r, c) inside one expert's 128x4-swizzled block (cols = unpadded K/32)."""
    cols_p = _round_up(cols, 4)
    return (r // 128) * (cols_p * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


def unswizzle_128x4(sf: torch.Tensor, batch: int, rows: int, cols: int) -> torch.Tensor:
    """128x4-swizzled UE8M0 bytes (any dtype / shape holding ``batch * rows_p * cols_p`` bytes per the
    ``block_scale_interleave`` layout, one block per batch entry) -> raw uint8 ``[batch, rows, cols]``,
    contiguous. Pure index permutation: every byte is copied unchanged."""
    rows_p, cols_p = _round_up(rows, 128), _round_up(cols, 4)
    flat = sf.contiguous().view(torch.uint8).reshape(-1)
    assert flat.numel() == batch * rows_p * cols_p, (flat.numel(), batch, rows_p, cols_p)
    # [b, row tile, col tile, r % 32, (r % 128) // 32, c % 4] -> [b, row tile, (r % 128) // 32, r % 32, col tile, c % 4]
    v = flat.view(batch, rows_p // 128, cols_p // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    raw = v.reshape(batch, rows_p, cols_p)
    if rows_p != rows or cols_p != cols:
        raw = raw[:, :rows, :cols]
    return raw.contiguous()


def swizzle_128x4(raw: torch.Tensor) -> torch.Tensor:
    """Inverse of ``unswizzle_128x4`` (raw uint8 ``[batch, rows, cols]`` -> flat swizzled bytes, zero padding);
    the pure-torch reference of ``block_scale_interleave`` for tests."""
    batch, rows, cols = raw.shape
    rows_p, cols_p = _round_up(rows, 128), _round_up(cols, 4)
    pad = torch.zeros(batch, rows_p, cols_p, dtype=torch.uint8, device=raw.device)
    pad[:, :rows, :cols] = raw.view(torch.uint8)
    v = pad.view(batch, rows_p // 128, 4, 32, cols_p // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return v.reshape(batch, rows_p * cols_p).contiguous()


@dataclass(frozen=True)
class MoeFp4Weights:
    """One layer's routed experts in czie's operand layout (all uint8).

    w1 / w3 [E, I, H/2] and w2 [E, H, I/2] are views of the module's own weight storage (w1 / w3 are
    row slices of ``w3_w1_weight``: not contiguous, expert stride 2I rows). s1 / s3 [E, I, H/32] are row
    slices of the raw copy ``s13``; ``s2`` [E, H, I/32] is contiguous. ``e0`` = first global expert id of
    this rank (``slot_start``), ``n_local`` = E. The weight pointers are static for the module's life, which
    the native kernels' TMA descriptor cache relies on."""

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

    @property
    def extra_bytes(self) -> int:
        """Device bytes this copy adds (the raw scales; the weights are views)."""
        return self.s13.numel() + self.s2.numel()


def _src_key(module) -> tuple:
    return (module.w3_w1_weight.data_ptr(), module.w2_weight.data_ptr(), module.w3_w1_weight_scale.data_ptr(),
            module.w2_weight_scale.data_ptr())


def build_moe_fp4_weights(module) -> MoeFp4Weights:
    """Build (allocate) the raw-scale copy and the weight views of a W4A8 MXFP4 x MXFP8 CUTLASS MoE leaf
    (``module``: the object owning ``w3_w1_weight`` & co, i.e. ``ConfigurableMoE.backend``). Not cached:
    use ``moe_fp4_weights``."""
    e = int(module.expert_size_per_partition)
    inter = int(module.intermediate_size_per_partition)
    hidden = int(module.hidden_size)
    w13 = module.w3_w1_weight.view(torch.uint8)
    w2 = module.w2_weight.view(torch.uint8)
    assert w13.shape == (e, 2 * inter, hidden // 2), (tuple(w13.shape), e, inter, hidden)
    assert w2.shape == (e, hidden, inter // 2), (tuple(w2.shape), e, inter, hidden)
    assert hidden % 32 == 0 and inter % 32 == 0
    s13 = unswizzle_128x4(module.w3_w1_weight_scale, e, 2 * inter, hidden // 32)
    s2 = unswizzle_128x4(module.w2_weight_scale, e, hidden, inter // 32)
    return MoeFp4Weights(
        w1=w13[:, inter:], w3=w13[:, :inter], w2=w2,
        s1=s13[:, inter:], s3=s13[:, :inter], s2=s2, s13=s13,
        e0=int(module.slot_start), n_local=e, inter=inter, hidden=hidden, src_key=_src_key(module))


def moe_fp4_weights(module, create: bool = True) -> Optional[MoeFp4Weights]:
    """The layer's cached ``MoeFp4Weights``; built on first use when ``create`` (never while a CUDA graph is
    being captured: the copy must not land in a graph pool). None when absent and not creatable."""
    cached = getattr(module, _CACHE_ATTR, None)
    if cached is not None and cached.src_key == _src_key(module):
        return cached
    if not create or _capturing():
        return None
    built = build_moe_fp4_weights(module)
    setattr(module, _CACHE_ATTR, built)
    return built


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def invalidate(module) -> None:
    """Drop the cached copy (call after any in-place weight / scale update of the layer)."""
    if hasattr(module, _CACHE_ATTR):
        delattr(module, _CACHE_ATTR)
