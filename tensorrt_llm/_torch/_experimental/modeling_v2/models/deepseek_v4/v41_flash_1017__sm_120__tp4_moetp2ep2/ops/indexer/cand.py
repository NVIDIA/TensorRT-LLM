# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compacted-candidate FP4 prefill scores: ``native_ops.dsv41_index_scores_cand`` (csrc/dsv41IndexCand.cu).

Ported from cz-inference-engine 217fcdc4 (idea 742: recipes/deepseek_v41/kernels/index_cand.cu / .py, the model's
``_prefill_scores`` gate, served as ``dsv41.index_scores_cand_fp4`` "cuda" from ``c_end >= 28672``). At a candidate
consumer's prefill the CSA2 chunk runner scores the request's whole key prefix and then gathers each query's
candidate columns (``prefill_shared_select`` with ``candidate_columns``). This kernel scores only the 8-key blocks
that hold a candidate of the row and writes -inf elsewhere, so the columns the gather reads carry the same bits
as ``scores.prefill_scores`` and the others are never decoded or multiplied.

Arithmetic per (row, key): czie's, and the same as ``scores.prefill_scores``: FP32 mma chain over the 128 dims of
the decoded BF16 rows, ``bf16`` -> relu -> ``* w`` rounded once to BF16 -> FP32 head sum in head order ->
``bf16``. The kernel multiplies by BF16 weights (one ``mul.rn.bf16x2``). This target's index weights are
``bf16(projection) * 2^-6`` (``_index_weight_scale = 128^-0.5 * 32^-0.5``) in FP32, so they are BF16 values and
the cast here is exact; the FP32 product of two BF16 values is exact too, so its single BF16 rounding is the
Triton kernel's ``(s * w).to(bf16)``.

Served range (czie's stage-0 crossover, experiments/czeo/idx_cand_s0.md, job 4996): the compacted kernel's time
follows the candidate columns (about 16384 per row), the dense kernel's the prefix width: 0.70x czie's dense
kernel at width 34816 (m 512..2048, density 0.47), 1.2-1.4x at 4096 / 17408 (density 0.75-0.94), crossover
near 24k. Served from ``CAND_MIN_KEYS = 28672`` key columns, czie's ``IDX_PREFILL_CAND_MIN_C`` (env setting
``DSV41_IDX_PREFILL_CAND`` defaults on there; a module constant here).
"""

from __future__ import annotations

from typing import Optional

import torch

from . import scores as _scores

CAND_MIN_KEYS = 28672
HEADS = (8, 16, 32)
NBC = 512

_UNSET = object()
_OP = _UNSET


def native_op():
    """``native_ops.dsv41_index_scores_cand``, or ``None`` when this installation does not carry it."""
    global _OP
    if _OP is _UNSET:
        op = None
        try:
            from ...native import native_ops

            op = getattr(native_ops, "dsv41_index_scores_cand", None)
        except Exception:  # noqa: BLE001 - no target library here: callers keep their path
            op = None
        if op is not None:
            from . import fakes  # noqa: F401  (registers the fakes once the ops are known to exist)
        _OP = op
    return _OP


def candidate_mask(
    candidate_columns: torch.Tensor,
    keys: int,
    visible: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """bool [n, keys]: column j of row r is set iff j is one of the row's candidate columns (entries outside
    ``[0, keys)`` are ignored), ``positions[j] >= 0`` (backed; all columns without ``positions``) and
    ``positions[j] < visible[r]`` (``j < visible[r]`` without ``positions``): the columns whose stock score is
    finite and that the candidate gather reads. Rows are 8-byte aligned (pitch rounded up to 8 bytes) so the
    kernel's compaction takes its 8-byte mask loads."""
    n = candidate_columns.shape[0]
    device = candidate_columns.device
    cols = candidate_columns.long()
    # One spare column absorbs every out-of-range entry (scatter of the same value: deterministic).
    pitch = (keys + 1 + 7) // 8 * 8
    full = torch.zeros((n, pitch), dtype=torch.bool, device=device)
    full.scatter_(1, torch.where((cols >= 0) & (cols < keys), cols, keys), torch.ones_like(cols, dtype=torch.bool))
    mask = full[:, :keys]
    lp = positions.long() if positions is not None else torch.arange(keys, device=device)
    valid = lp[None, :] < visible.long()[:, None]
    if positions is not None:
        valid &= (lp >= 0)[None, :]
    mask &= valid
    return mask


def prefill_candidate_scores(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    visible: torch.Tensor,
    candidate_columns: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    min_keys: int = CAND_MIN_KEYS,
) -> Optional[torch.Tensor]:
    """BF16 ``[n, C]`` prefill scores at each row's valid candidate columns, -inf elsewhere, or ``None``.

    Operands as ``scores.prefill_scores`` takes them (packed queries int8 [n, H, 64] + UE8M0, FP32/BF16 weights
    [n, H], the gathered prefix ``k_data`` [C, 64] + ``k_scale`` int32 [C] / [C, 1] / uint8 [C, 4], ``visible``
    [n], ``positions`` the shared logical position per column ([C] or an expanded [n, C] view; -1 = unbacked)),
    plus ``candidate_columns`` int32/int64 [n, cw] (-1 / out-of-range entries ignored). Every column the stock path
    scores finite and the row lists as a candidate carries ``prefill_scores``' bits. ``None`` (nothing launched)
    below ``min_keys`` columns, for other head counts / dtypes / layouts, or without the native op.
    """
    if not q_data.is_cuda or q_data.dim() != 3 or q_data.shape[2] != _scores.INDEX_CODE_BYTES:
        return None
    if q_data.dtype not in (torch.int8, torch.uint8) or k_data.dtype not in (torch.int8, torch.uint8):
        return None
    n, heads = q_data.shape[0], q_data.shape[1]
    keys = k_data.shape[0] if k_data.dim() == 2 else -1
    if keys < max(1, int(min_keys)) or n <= 0 or n >= 65536 or heads not in HEADS:
        return None
    if k_data.shape[1] != _scores.INDEX_CODE_BYTES or keys >= (1 << 30):
        return None
    if weights.shape != (n, heads) or weights.dtype not in (torch.float32, torch.bfloat16):
        return None
    if visible.shape != (n,) or visible.dtype not in (torch.int32, torch.int64):
        return None
    if (candidate_columns.dim() != 2 or candidate_columns.shape[0] != n
            or candidate_columns.dtype not in (torch.int32, torch.int64)):
        return None
    shared = None
    if positions is not None:
        if positions.dim() == 2:
            if positions.shape[1] != keys or (positions.shape[0] > 1 and positions.stride(0) != 0):
                return None
            positions = positions[0]
        if positions.shape != (keys,) or positions.dtype not in (torch.int32, torch.int64):
            return None
        shared = positions
    if not _scores.triton_available():
        return None
    op = native_op()
    if op is None:
        return None
    words = _scores._scale_words(q_scale, n * heads)
    kwords = _scores._scale_words(k_scale, keys)
    if words is None or kwords is None:
        return None
    k_data = k_data.contiguous().view(torch.uint8)
    if k_data.data_ptr() % 16 != 0:
        k_data = k_data.clone()
    q_data = q_data.contiguous().view(torch.uint8)
    if _scores._align(q_data, _scores.INDEX_CODE_BYTES) < 4:
        q_data = q_data.clone()
    q = _scores._unpack(q_data, words, n * heads, _scores.dec_mode(q_data.device)).view(n, heads,
                                                                                         _scores.INDEX_DIM)
    mask = candidate_mask(candidate_columns, keys, visible, shared)
    out = torch.empty((n, keys), dtype=torch.bfloat16, device=q_data.device)
    # Exact: this target's weights are BF16 values (bf16 projection * 2^-6), see the module docstring.
    w = weights.to(torch.bfloat16).contiguous()
    op(q, k_data, kwords, w, mask, out, NBC)
    return out
