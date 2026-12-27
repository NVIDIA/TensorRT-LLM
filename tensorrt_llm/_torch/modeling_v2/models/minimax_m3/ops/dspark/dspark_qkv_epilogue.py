# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's q | k | v projection with the q / k norm + RoPE + K / V append in its epilogue
(`ops/gemm/m31_mx_gemv_qk_norm_rope`), routed on a ModelCore's MXFP8 drafter GEMV.

A ModelCore that routes its drafter linears to its own MXFP8 GEMV (each projection carries `_m31_mxdraft = (codes,
scales, served rows)`) passes that GEMV's op module (`get_config`, `_CONTIG`, `_NACC`) to `route_mx_qk_norm_rope`.
The epilogue GEMV is compiled for the row counts at which it sums exactly the partials the ModelCore's GEMV does, so
its outputs are the same bits. `qkv_norm_rope_append` is then `DFlashWorker.enable_fused_qkv_norm_rope_append`'s op.
"""

from __future__ import annotations

from types import ModuleType

import torch

from ..gemm import m31_mx_gemv_qk_norm_rope as _qkv_epi
from .dspark_qk_norm_rope import _plain_rmsnorm


def split4_contig(gemv: ModuleType, n: int, k: int, m: int) -> bool:
    """Whether `gemv` (a ModelCore's MXFP8 GEMV op module) sums an [M, K] x [N, K]^T call with the same partials as
    the epilogue GEMV: split 4, contiguous k-tile ranges, one accumulator."""
    cfg = gemv.get_config(n, k, m)
    return (
        cfg is not None
        and cfg[0] == 4
        and (bool(cfg[2]) if len(cfg) > 2 else gemv._CONTIG)
        and (int(cfg[3]) if len(cfg) > 3 else gemv._NACC) == 1
    )


def route_mx_qk_norm_rope(draft_model, gemv: ModuleType) -> int:
    """For each drafter qkv_proj routed to `gemv` (its `_m31_mxdraft` set), compile the epilogue GEMV at the row
    counts where it sums exactly what `gemv` does and record them (`_m31_qk_epi`). Called at load, outside capture.
    Returns how many projections are ready."""
    n_ready = 0
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        attn = getattr(layer, "self_attn", None)
        lin = getattr(attn, "qkv_proj", None)
        rec = getattr(lin, "_m31_mxdraft", None)
        if rec is None or getattr(lin, "_m31_qk_epi", None) is not None:
            continue
        w8, sf, rows = rec
        n, k = w8.shape
        served = tuple(
            m
            for m in rows
            if split4_contig(gemv, n, k, m)
            and _qkv_epi.precompile(w8, sf, m, attn.q_size, attn.kv_size)
        )
        if served:
            lin._m31_qk_epi = served
            n_ready += 1
    return n_ready


def qkv_norm_rope_append(qkv_proj, x, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox,
                         paged_kv_cache, batch_indices, append_positions, kv_indices, kv_indptr):  # fmt: skip
    """The drafter's `qkv_proj(x)` followed by the q / k norm + RoPE and the K / V append, as one epilogue GEMV
    launch. Returns (qkv, q, k) with the same bits (and the same cache writes), or None (nothing launched) where it
    does not reproduce them; the caller then runs the stock path."""
    served = getattr(qkv_proj, "_m31_qk_epi", None)
    if (
        served is None
        or not is_neox
        or head_dim != 128
        or not isinstance(x, torch.Tensor)
        or x.dim() != 2
        or x.shape[0] not in served
        or not _plain_rmsnorm(q_norm)
        or not _plain_rmsnorm(k_norm)
        or float(q_norm.variance_epsilon) != float(k_norm.variance_epsilon)
        or getattr(qkv_proj, "bias", None) is not None
    ):
        return None
    w8, sf, _ = qkv_proj._m31_mxdraft
    return _qkv_epi.m31_mx_gemv_qk_norm_rope(
        x, w8, sf, q_size, kv_size, float(q_norm.variance_epsilon), q_norm.weight, k_norm.weight, positions,
        cos_sin_cache, (paged_kv_cache, batch_indices, append_positions, kv_indices, kv_indptr),
    )  # fmt: skip
