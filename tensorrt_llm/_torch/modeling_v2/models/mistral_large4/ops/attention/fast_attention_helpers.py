# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shape-aware SM103 indexer tile and column-width helpers for Mistral Large 4."""

from __future__ import annotations

import math

import torch

_SM_COUNT = 152


def effective_gen_col_width(step: dict, ctx: int, num_gens: int, max_ctx_len: int) -> int:
    """Return a tight 256-aligned generation KV column width in eager steps.

    Keeps the static ``max_ctx_len`` cap during CUDA-graph capture or when host KV
    lengths are unavailable.
    """
    if torch.cuda.is_current_stream_capturing():
        return max_ctx_len
    kv_lens_host = step.get("kv_lens_host")
    if kv_lens_host is None or num_gens <= 0:
        return max_ctx_len
    gen_lens = kv_lens_host[ctx : ctx + num_gens]
    if gen_lens.numel() == 0:
        return max_ctx_len
    max_gen_kv = int(gen_lens.max().item())
    return min(max_ctx_len, max(256, ((max_gen_kv + 255) // 256) * 256))


def optimal_gvr_prefill_tile(
    tc_rows: int,
    n_kv: int,
    logits_budget: int,
    sm_count: int = _SM_COUNT,
) -> int:
    """Pick the largest prefill MQA+TopK tile within budget, snapping to SM waves if lossless."""
    max_t = max(1, min(tc_rows, logits_budget // max(n_kv, 1)))
    if max_t >= tc_rows or sm_count <= 0:
        return max_t
    n_passes = math.ceil(tc_rows / max_t)
    t_wave = (max_t // sm_count) * sm_count
    if t_wave >= sm_count and math.ceil(tc_rows / t_wave) == n_passes:
        return t_wave
    return max_t
