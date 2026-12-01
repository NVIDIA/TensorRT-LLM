# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact radix top-k of the CSA2 indexer tail: ``native_ops.dsv41_index_select`` (csrc/dsv41IndexSelect.cu).

Ported from cz-inference-engine 04989526 (recipes/deepseek_v41/kernels/index_select.cu / .py, served as
``dsv41.index_select`` "cuda"). Over BF16 scores [m, c] (-inf = masked) it selects, per row, every score whose
radix key ``x ^ (sign ? 0xFFFF : 0x8000)`` (NaN -> 0xFFFF) is above the k-th largest key T plus the lowest-index
columns with key == T: ATen's top-k rule, so the set is czie's ``topk(k).indices.sort()`` bit for bit.

Output (TensorRT-LLM's CSA2 ``finalize_selection_`` contract): int32 [m, k], the selected columns in ascending
order, each mapped through ``positions`` when given, then ``-1`` for every selected -inf column (only when a row
has fewer than k finite scores). With ``positions`` that ascend in column order (dense logical columns, or the
published CSA2 candidates: ascending blocks, -1 tail), the row is ascending logical positions then -1 padding.

Launch plan (czie's measured classes, SM120): decode rows (m <= 64) wider than 16384 columns split over a 2-CTA
cluster; 1024 threads for prefill slices wider than 24576 columns, else 512. Here, additionally, a slice that does
not fit the 88 KiB shared-memory budget doubles the cluster (up to 8) before falling back to the global re-read
kernel (czie fell back directly; the wider clusters are not measured).
"""

from __future__ import annotations

from typing import Optional

import torch

SMEM_MAX = 88 * 1024
DEC_MAX_M = 64
MAX_CLUSTER = 8

_UNSET = object()
_OP = _UNSET


def native_op():
    """``native_ops.dsv41_index_select``, or ``None`` when this installation does not carry it."""
    global _OP
    if _OP is _UNSET:
        op = None
        try:
            from ...native import native_ops

            op = getattr(native_ops, "dsv41_index_select", None)
        except Exception:  # noqa: BLE001 - no target library here: callers keep their path
            op = None
        if op is not None:
            from . import fakes  # noqa: F401  (registers the fake once the op is known to exist)
        _OP = op
    return _OP


def _slice(c: int, cluster: int) -> int:
    return (-(-c // cluster) + 7) // 8 * 8


def plan(m: int, c: int) -> tuple[int, int]:
    """(cluster, threads) of a [m, c] select (host ints)."""
    cluster = 2 if m <= DEC_MAX_M and c > 16384 else 1
    while cluster < MAX_CLUSTER and _slice(c, cluster) * 2 > SMEM_MAX:
        cluster *= 2
    threads = 1024 if m > DEC_MAX_M and c // cluster > 24576 else 512
    return cluster, threads


def supported(score: torch.Tensor, out: torch.Tensor, positions: Optional[torch.Tensor] = None,
              lens: Optional[torch.Tensor] = None) -> bool:
    """Host-metadata check of ``index_select``'s operands (no device sync)."""
    if score.dim() != 2 or out.dim() != 2 or not score.is_cuda:
        return False
    m, c = score.shape
    k = out.shape[1]
    if score.dtype != torch.bfloat16 or (c > 1 and score.stride(1) != 1):
        return False
    if out.dtype != torch.int32 or out.shape[0] != m or (k > 1 and out.stride(1) != 1) or out.device != score.device:
        return False
    if not (0 < k <= c < (1 << 30)) or m >= 65536:
        return False
    if positions is not None and (
        positions.dtype != torch.int32 or positions.dim() != 2 or positions.shape[1] != c or positions.shape[0] == 0
        or (c > 1 and positions.stride(1) != 1)
    ):
        return False
    if lens is not None and (lens.dtype != torch.int64 or lens.shape[0] != m or lens.numel() != m):
        return False
    return True


def index_select(
    score: torch.Tensor,
    out: torch.Tensor,
    *,
    positions: Optional[torch.Tensor] = None,
    pos_row0: int = 0,
    lens: Optional[torch.Tensor] = None,
    pdl: bool = False,
) -> Optional[torch.Tensor]:
    """Write the exact top-``out.shape[1]`` selection of ``score`` rows into ``out``; ``None`` when not applicable.

    ``positions`` int32 [P, c]: row r emits ``positions[min(pos_row0 + r, P - 1)]``'s entries (rows past P - 1
    repeat the last one, matching the row-parallel padding). ``lens`` int64 [m]: columns >= lens[r] are masked.
    ``pdl`` launches the PDL twin (512-thread classes) with the programmatic edge to the previous kernel.
    """
    op = native_op()
    if op is None or not supported(score, out, positions, lens):
        return None
    if score.shape[0] == 0:
        return out
    cluster, threads = plan(score.shape[0], score.shape[1])
    op(score, out, lens, positions, int(pos_row0), cluster, threads, bool(pdl))
    return out


def warmup(device: torch.device, widths=(16, 30000), rows=(1, 128), top_k: int = 8) -> bool:
    """Set each launched class's shared-memory attribute outside graph capture (tiny zero inputs, output
    discarded), as czie's ``warm_index_select`` does. Returns False when the op is not available."""
    if native_op() is None:
        return False
    for m in rows:
        for c in widths:
            if c < top_k:
                continue
            score = torch.zeros((m, c), dtype=torch.bfloat16, device=device)
            out = torch.empty((m, top_k), dtype=torch.int32, device=device)
            index_select(score, out)
            if plan(m, c)[1] == 512:
                index_select(score, out, pdl=True)
    torch.cuda.synchronize(device)
    return True
