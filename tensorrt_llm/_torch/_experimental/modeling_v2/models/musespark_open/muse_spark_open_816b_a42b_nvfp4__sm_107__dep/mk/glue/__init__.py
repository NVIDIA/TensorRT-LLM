# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The glue region's ops (``glue.cu``): the draft head's shard top-k and the drafter block fix-up.

* ``ShardTopK`` (class V): the TEP target's ``draft_shard_topk`` int32 layout (``[M, chunks *
  top_k]``, chunk ``c``'s keys largest first, ``EMPTY_KEY`` padding) by an exact per-warp threshold
  select (``glue.cu``: bit searches, no data-dependent window). A
  key holds its column in its low 16 bits, so the keys of a row are unique and the top ``top_k``
  of a chunk are one sequence: the output words are the TEP op's on every input. Calls the
  kernel does not take (the all-reduce halves layout, another chunk width, a chunk shorter than
  ``top_k``) run the op it stands in for.
* ``Fixup`` (class N): ``modeling_dflash.block_upper_triangle_fixup`` in one launch (BF16 MMA
  scores with FP32 accumulators instead of the built-in TF32 einsum; the probabilities and ``P V`` rounded to BF16 as
  the built-in einsum's output; the LSE merge with torch.lerp's formula). Calls outside the
  kernel's shapes run the built-in function.

Both launch on the current stream (capturable; the library is built before any capture).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch

from .. import build as _build

SOURCE = Path(__file__).resolve().parent / "glue.cu"
REGION = "glue"

#: Columns per program of the shard top-k (the TEP op's ``CHUNK``) and its largest ``top_k``
#: (the kernel's threshold is the top_k-th largest of 32 lane maxima).
CHUNK = 4096
MAX_TOP_K = 32
#: The kernel's path counters (``glue.cu`` ``TkStat``): items ranked directly, after the slot
#: search, after the whole-chunk search; items on the element-wise (L2 re-read) path.
TOPK_STATS = ("rank", "slots", "chunk", "exact")
#: The empty-slot key, the 16-bit key range of the canonical-key table.
EMPTY_KEY = -(2**31)
CANON_ENTRIES = 1 << 16
FULL_BAND = (0, CANON_ENTRIES - 1)

#: The fix-up kernel's head width and largest block.
FIXUP_HEAD_DIM = 128
FIXUP_MAX_BLOCK = 16

_I64x4 = ctypes.c_int64 * 4
_I64x3 = ctypes.c_int64 * 3


def library(mode: str = "lean") -> ctypes.CDLL:
    """The glue library of compile ``mode`` (built on first use, or loaded prebuilt)."""
    lib = _build.load_library(REGION, [SOURCE], mode)
    if not getattr(lib, "_dep_mk_glue_typed", False):
        lib.depMkShardTopk.restype = ctypes.c_int
        lib.depMkShardTopk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.depMkFixup.restype = ctypes.c_int
        lib.depMkFixup.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib._dep_mk_glue_typed = True
    return lib


class ShardTopK:
    """``draft_shard_topk``'s int32 keys from the exact threshold-select kernel; ``fallback`` (the
    TEP op) runs every call the kernel does not take. ``stats``: None, or an int32 CUDA tensor of
    ``len(TOPK_STATS)`` counters the kernel adds its path counts to (for tests)."""

    def __init__(self, lib: ctypes.CDLL, fallback: Callable, pdl: bool = True) -> None:
        self.lib = lib
        self.fallback = fallback
        self.pdl = pdl
        self.declined = 0
        self.stats: Optional[torch.Tensor] = None

    @staticmethod
    def takes(
        logits: torch.Tensor,
        top_k: int,
        chunk: int,
        rank: Optional[int],
        canon: Optional[torch.Tensor],
        canon_band: Tuple[int, int],
    ) -> Optional[str]:
        """Why the kernel does not take a call, or None."""
        if rank is not None:
            return "the all-reduce halves layout"
        if logits.dtype != torch.bfloat16 or logits.dim() != 2 or not logits.is_cuda:
            return "logits are not 2-D BF16 on the device"
        if logits.stride(-1) != 1 or (logits.stride(0) * 2) % 16 or logits.data_ptr() % 16:
            return "logits rows are not 16-byte aligned with unit column stride"
        rows, shard = logits.shape
        if shard > 65536 or rows == 0:
            return "shard outside the 16-bit column field"
        if chunk != CHUNK or not 1 <= top_k <= MAX_TOP_K:
            return f"chunk {chunk} / top_k {top_k}"
        tail = shard % CHUNK
        if 0 < tail < top_k or shard < top_k:
            return "a chunk shorter than top_k"
        if canon is not None:
            lo, hi = canon_band
            if (
                canon.dtype != torch.int32
                or canon.numel() != CANON_ENTRIES
                or not canon.is_contiguous()
                or canon.device != logits.device
            ):
                return "canon is not a [65536] int32 table"
            if not 0 <= lo <= hi < CANON_ENTRIES:
                return "canon_band"
        return None

    def __call__(
        self,
        logits: torch.Tensor,
        top_k: int = 16,
        chunk: int = CHUNK,
        num_warps: int = 32,
        rank: Optional[int] = None,
        num_ranks: int = 1,
        canon: Optional[torch.Tensor] = None,
        canon_band: Tuple[int, int] = FULL_BAND,
    ) -> torch.Tensor:
        reason = self.takes(logits, top_k, chunk, rank, canon, canon_band)
        if reason is not None:
            self.declined += 1
            kwargs = dict(rank=rank, num_ranks=num_ranks, canon_band=canon_band)
            if canon is not None:
                kwargs["canon"] = canon
            return self.fallback(logits, top_k, chunk, num_warps, **kwargs)
        rows, shard = logits.shape
        chunks = -(-shard // chunk)
        keys = torch.empty((rows, chunks * top_k), dtype=torch.int32, device=logits.device)
        lo, hi = canon_band
        rc = self.lib.depMkShardTopk(
            logits.data_ptr(),
            logits.stride(0),
            rows,
            shard,
            keys.data_ptr(),
            keys.stride(0),
            None if canon is None else canon.data_ptr(),
            lo,
            hi,
            top_k,
            None if self.stats is None else self.stats.data_ptr(),
            int(self.pdl),
            torch.cuda.current_stream(logits.device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"depMkShardTopk: CUDA error {rc}")
        return keys


def _vec_ok(t: torch.Tensor) -> bool:
    """Unit last stride, 16-byte aligned base and 8-element aligned strides (16-byte lane loads)."""
    return t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])


class Fixup:
    """``block_upper_triangle_fixup`` in one launch (class N); ``fallback`` runs every call the
    kernel does not take."""

    def __init__(self, lib: ctypes.CDLL, fallback: Callable, pdl: bool = True) -> None:
        self.lib = lib
        self.fallback = fallback
        self.pdl = pdl
        self.declined = 0

    @staticmethod
    def takes(out, lse_log2, q, k, v, later) -> Optional[str]:
        """Why the kernel does not take a call, or None."""
        if out.dim() != 5 or q.shape != out.shape or k.dim() != 4 or v.shape != k.shape:
            return "shapes"
        B, S, H, G, D = out.shape
        if D != FIXUP_HEAD_DIM or not 1 <= S <= FIXUP_MAX_BLOCK or tuple(k.shape) != (B, S, H, D):
            return f"head width {D} / block {S}"
        if B * H * G == 0:
            return "empty"
        if tuple(lse_log2.shape) != (B, S, H, G) or lse_log2.dtype != torch.float32:
            return "lse"
        if any(t.dtype != torch.bfloat16 for t in (out, q, k, v)):
            return "dtype"
        if not all(t.is_cuda for t in (out, lse_log2, q, k, v, later)):
            return "device"
        if not all(_vec_ok(t) for t in (out, q, k, v)):
            return "layout"
        if later.dtype != torch.bool or tuple(later.shape) != (S, S):
            return "mask"
        return None

    def __call__(self, out, lse_log2, q, k, v, scale, later):
        reason = self.takes(out, lse_log2, q, k, v, later)
        if reason is not None:
            self.declined += 1
            return self.fallback(out, lse_log2, q, k, v, scale, later)
        B, S, H, G, D = out.shape
        res = torch.empty((B, S, H, G, D), dtype=out.dtype, device=out.device)
        mask = later.contiguous()
        rc = self.lib.depMkFixup(
            out.data_ptr(),
            _I64x4(*out.stride()[:4]),
            lse_log2.data_ptr(),
            _I64x4(*lse_log2.stride()),
            q.data_ptr(),
            _I64x4(*q.stride()[:4]),
            k.data_ptr(),
            _I64x3(*k.stride()[:3]),
            v.data_ptr(),
            _I64x3(*v.stride()[:3]),
            mask.data_ptr(),
            res.data_ptr(),
            B,
            S,
            H,
            G,
            float(scale),
            int(self.pdl),
            torch.cuda.current_stream(out.device).cuda_stream,
        )
        if rc != 0:
            raise RuntimeError(f"depMkFixup: CUDA error {rc}")
        return res


def fixup_reference(out, lse_log2, q, k, v, scale, later):
    """``block_upper_triangle_fixup``'s eager computation (no compile), for tests."""
    import math

    scores = torch.einsum("bihgd,bjhd->bihgj", q.float(), k.float()) * scale
    scores = scores.masked_fill(~later[:, None, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1).nan_to_num().to(v.dtype)
    out_later = torch.einsum("bihgj,bjhd->bihgd", probs, v)
    weight = torch.sigmoid(scores.logsumexp(-1) - lse_log2.float() * math.log(2.0))
    return torch.lerp(out.float(), out_later.float(), weight.unsqueeze(-1)).to(out.dtype)


def shard_topk_reference(logits, top_k=16, chunk=CHUNK, canon=None, canon_band=FULL_BAND):
    """The int32 keys from torch ops (``draft_shard_topk``'s reference, int32 layout)."""
    rows, shard = logits.shape
    b = logits.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    key16 = torch.where((b & 0x8000) != 0, b ^ 0xFFFF, b ^ 0x8000)
    nan = ((b & 0x7F80) == 0x7F80) & ((b & 0x7F) != 0)
    key16 = torch.where(nan, torch.full_like(key16, 0xFFFF), key16)
    if canon is not None:
        lo, hi = canon_band
        far = (key16 < lo) | (key16 > hi)
        key16 = torch.where(far, canon[key16.long()], key16)
    local = torch.arange(shard, device=logits.device, dtype=torch.int64)
    key32 = (key16.to(torch.int64) << 16) | (0xFFFF - local)
    out = []
    for start in range(0, shard, chunk):
        part = key32[:, start : start + chunk]
        kk = min(top_k, part.shape[1])
        best = torch.topk(part, kk, dim=-1).values ^ 0x80000000
        best = torch.where(best >= 2**31, best - 2**32, best)
        if kk < top_k:
            pad = torch.full((rows, top_k - kk), EMPTY_KEY, dtype=torch.int64, device=logits.device)
            best = torch.cat([best, pad], dim=-1)
        out.append(best)
    return torch.cat(out, dim=-1).to(torch.int32)
