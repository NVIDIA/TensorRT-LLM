# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103 fused top-10 router (padded to TOP_K_PAD=12) and host-sync-free RunnerSort512Kernel.

This module provides two complementary components for Mistral 5 Flash (512 experts, top-10):

1. :func:`fused_sigmoid_logit_bias_router`: Computes top-10 expert selection with logit-space
   (or score-space) bias and normalized FP32 sigmoid weights scaled by ``routed_scale``, writing
   16-byte-aligned padded tensors ``topk_ids_pad [M, 12]`` (int32, slots 10..11 = ``-1``) and
   ``topk_weights_pad [M, 12]`` (fp32, slots 10..11 = ``0.0``). Also provides
   :func:`pad_topk_to_12` for callers that already computed unpadded ``[M, top_k]`` routing.
2. :class:`RunnerSort512Kernel` / :func:`run_runner_sort_512`: Deterministic, host-sync-free,
   CUDA-graph-safe single-launch expert-permutation sort over ``E <= 512`` experts with
   ``TOP_K_PAD = 12`` (3 ``int4`` vectors = 48 B per token). Supports ``1 <= M <= 16384``
   tokens (one CTA up to 256 rows, cluster of 2..16 CTAs above 256 rows) and arbitrary
   power-of-two tile sizes ``tile in [8, 256]``.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Int32, Int64

    from .ptx_helpers import (
        bar_sync_named,
        cluster_arrive_relaxed,
        cluster_wait_acquire,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
        ldg_v4_or_neg,
        lds_b32,
        lds_b32_or_zero,
        lds_v4_b32,
        lds_v4_b32_if,
        lds_words_if,
        mbar_init_expect,
        mbarrier_test_wait_acquire_cluster,
        popc_i32,
        red_shared_or,
        select_min,
        shfl_idx_i32,
        st_async_b32,
        stg_b32,
        stg_b32_if,
        stg_v4,
        stg_v4_if,
        sts_b32,
        sts_b32_if,
        sts_neg16,
        sts_words_if,
        sts_zero16,
        warp_inclusive_sum,
        warp_scan_ballot,
    )

    _HAS_CUTEDSL = True
except ImportError:
    cuda = None
    cutlass = None
    cute = None
    utils = None
    Int32 = None
    Int64 = None
    _HAS_CUTEDSL = False


#: Total routed experts in Mistral 5 Flash.
NUM_EXPERTS = 512
#: Active experts selected per token in Mistral 5 Flash.
TOP_K_ACTUAL = 10
#: Padded top-k width = 12 (3 x 16B int4 loads per token = 48 B, 100% coalesced).
TOP_K_PAD = 12
#: Number of 16-byte int4 vectors per token row.
_ITEMS_PER_TOKEN = TOP_K_PAD // 4  # 3

#: Largest row count served by a single RunnerSort512 launch.
CLUSTER_MAX_ROWS = 16384
#: Largest local expert count served.
MAX_LOCAL = 512
#: One-CTA row threshold.
_ONE_CTA_ROWS = 256
#: Target rows per CTA in multi-CTA cluster mode.
_CLUSTER_CTA_ROWS = 256
_MAX_CLUSTER = 16
#: One-CTA staged p2t buffer capacity in rows.
_STAGE_ROWS = 16384
#: Shared-memory table bound per CTA (bytes) for mask + prefix arrays.
_MAX_TABLE_BYTES = 160 * 1024
_THREADS = 1024
#: In-flight 16B p2t copies per thread during staged global store.
_COPY_UNROLL = 4


# ---------------------------------------------------------------------------
# Fused ML5 Sigmoid + Bias Top-10 Router (writing TOP_K_PAD=12 outputs)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _fused_ml5_router_512_top10_kernel(
        logits_ptr,
        bias_ptr,
        ids_pad_ptr,
        weights_pad_ptr,
        routed_scale,
        stride_m,
        NUM_E: tl.constexpr,
        BIAS_IN_SCORE_SPACE: tl.constexpr,
        TOP_K_PAD_C: tl.constexpr = 12,
    ):
        """One CTA per token: compute sigmoid + bias top-10 over 512 experts, pad to 12."""
        tok = tl.program_id(0)
        offs = tl.arange(0, NUM_E)
        row_ptr = logits_ptr + tok.to(tl.int64) * stride_m
        logit = tl.load(row_ptr + offs).to(tl.float32)
        bias = tl.load(bias_ptr + offs).to(tl.float32)
        prob = tl.sigmoid(logit)
        key = prob + bias if BIAS_IN_SCORE_SPACE else logit + bias

        # Iteratively extract top-10 in descending key order (lowest expert index wins ties,
        # matching PyTorch's deterministic tie-breaking on torch.topk).
        neg_inf = float("-inf")
        ids_out = ids_pad_ptr + tok.to(tl.int64) * TOP_K_PAD_C
        w_out = weights_pad_ptr + tok.to(tl.int64) * TOP_K_PAD_C

        # Accumulate selected probabilities and write raw probs first; normalize after 10 rounds.
        # Keep key masked so already-picked experts are excluded.
        sum_prob = 0.0
        # Store into registers via small unrolled loop (10 scalars).
        w0 = 0.0
        w1 = 0.0
        w2 = 0.0
        w3 = 0.0
        w4 = 0.0
        w5 = 0.0
        w6 = 0.0
        w7 = 0.0
        w8 = 0.0
        w9 = 0.0
        i0 = -1
        i1 = -1
        i2 = -1
        i3 = -1
        i4 = -1
        i5 = -1
        i6 = -1
        i7 = -1
        i8 = -1
        i9 = -1

        for k in tl.static_range(10):
            idx = tl.argmax(key, axis=0)
            p_sel = tl.sum(tl.where(offs == idx, prob, 0.0), axis=0)
            key = tl.where(offs == idx, neg_inf, key)
            sum_prob += p_sel
            if k == 0:
                i0 = idx
                w0 = p_sel
            elif k == 1:
                i1 = idx
                w1 = p_sel
            elif k == 2:
                i2 = idx
                w2 = p_sel
            elif k == 3:
                i3 = idx
                w3 = p_sel
            elif k == 4:
                i4 = idx
                w4 = p_sel
            elif k == 5:
                i5 = idx
                w5 = p_sel
            elif k == 6:
                i6 = idx
                w6 = p_sel
            elif k == 7:
                i7 = idx
                w7 = p_sel
            elif k == 8:
                i8 = idx
                w8 = p_sel
            else:
                i9 = idx
                w9 = p_sel

        denom = tl.maximum(sum_prob, 1e-20)
        inv_denom = routed_scale / denom

        tl.store(ids_out + 0, i0.to(tl.int32))
        tl.store(ids_out + 1, i1.to(tl.int32))
        tl.store(ids_out + 2, i2.to(tl.int32))
        tl.store(ids_out + 3, i3.to(tl.int32))
        tl.store(ids_out + 4, i4.to(tl.int32))
        tl.store(ids_out + 5, i5.to(tl.int32))
        tl.store(ids_out + 6, i6.to(tl.int32))
        tl.store(ids_out + 7, i7.to(tl.int32))
        tl.store(ids_out + 8, i8.to(tl.int32))
        tl.store(ids_out + 9, i9.to(tl.int32))
        tl.store(ids_out + 10, tl.full([], -1, tl.int32))
        tl.store(ids_out + 11, tl.full([], -1, tl.int32))

        tl.store(w_out + 0, (w0 * inv_denom).to(tl.float32))
        tl.store(w_out + 1, (w1 * inv_denom).to(tl.float32))
        tl.store(w_out + 2, (w2 * inv_denom).to(tl.float32))
        tl.store(w_out + 3, (w3 * inv_denom).to(tl.float32))
        tl.store(w_out + 4, (w4 * inv_denom).to(tl.float32))
        tl.store(w_out + 5, (w5 * inv_denom).to(tl.float32))
        tl.store(w_out + 6, (w6 * inv_denom).to(tl.float32))
        tl.store(w_out + 7, (w7 * inv_denom).to(tl.float32))
        tl.store(w_out + 8, (w8 * inv_denom).to(tl.float32))
        tl.store(w_out + 9, (w9 * inv_denom).to(tl.float32))
        tl.store(w_out + 10, tl.full([], 0.0, tl.float32))
        tl.store(w_out + 11, tl.full([], 0.0, tl.float32))

    @triton.jit
    def _pad_topk_to_12_kernel(
        ids_src_ptr,
        w_src_ptr,
        ids_dst_ptr,
        w_dst_ptr,
        num_tokens,
        stride_id_m,
        stride_w_m,
        TOP_K_IN: tl.constexpr,
        BLOCK_M: tl.constexpr,
        TOP_K_PAD_C: tl.constexpr = 12,
    ):
        """Copy arbitrary ``[M, K <= 12]`` ids & scales into 16B-aligned ``[M, 12]`` padded buffers."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < num_tokens
        cols = tl.arange(0, 16)
        col_out_mask = cols < TOP_K_PAD_C
        col_in_mask = cols < TOP_K_IN

        in_mask = row_mask[:, None] & col_in_mask[None, :]
        out_mask = row_mask[:, None] & col_out_mask[None, :]

        ids_vals = tl.load(
            ids_src_ptr + rows[:, None].to(tl.int64) * stride_id_m + cols[None, :],
            mask=in_mask,
            other=-1,
        ).to(tl.int32)
        w_vals = tl.load(
            w_src_ptr + rows[:, None].to(tl.int64) * stride_w_m + cols[None, :],
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)

        tl.store(
            ids_dst_ptr + rows[:, None].to(tl.int64) * TOP_K_PAD_C + cols[None, :],
            ids_vals,
            mask=out_mask,
        )
        tl.store(
            w_dst_ptr + rows[:, None].to(tl.int64) * TOP_K_PAD_C + cols[None, :],
            w_vals,
            mask=out_mask,
        )


def _validate_pad_outputs(
    ids_pad: torch.Tensor,
    weights_pad: torch.Tensor,
    num_tokens: int,
    device: torch.device,
) -> None:
    """Validate caller-supplied padded ``[M, TOP_K_PAD]`` routing output buffers."""
    expected_shape = (num_tokens, TOP_K_PAD)
    if ids_pad.shape != expected_shape or not ids_pad.is_contiguous():
        raise ValueError(
            f"out_ids_pad must be contiguous with shape {expected_shape}, "
            f"got shape {tuple(ids_pad.shape)}, stride {ids_pad.stride()}"
        )
    if weights_pad.shape != expected_shape or not weights_pad.is_contiguous():
        raise ValueError(
            f"out_weights_pad must be contiguous with shape {expected_shape}, "
            f"got shape {tuple(weights_pad.shape)}, stride {weights_pad.stride()}"
        )
    if ids_pad.dtype != torch.int32 or ids_pad.device != device:
        raise ValueError(
            f"out_ids_pad must be int32 on {device}, got {ids_pad.dtype} on {ids_pad.device}"
        )
    if weights_pad.dtype != torch.float32 or weights_pad.device != device:
        raise ValueError(
            f"out_weights_pad must be float32 on {device}, "
            f"got {weights_pad.dtype} on {weights_pad.device}"
        )


def fused_sigmoid_logit_bias_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = TOP_K_ACTUAL,
    routed_scale: float = 3.16,
    bias_space: str = "logit",
    out_ids_pad: Optional[torch.Tensor] = None,
    out_weights_pad: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ML5 router writing padded ``[M, 12]`` int32 ids (sentinel -1) & FP32 weights (0.0).

    When ``logits`` is on CUDA with ``num_experts == 512`` and ``topk == 10`` and Triton is
    available, runs the single-launch fused Triton kernel. Otherwise falls back to exact
    PyTorch selection + padding to ``TOP_K_PAD = 12``.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [M, E], got shape {tuple(logits.shape)}")
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unsupported router bias_space={bias_space!r}.")
    if not 1 <= topk <= TOP_K_PAD:
        raise ValueError(f"topk must be in [1, {TOP_K_PAD}], got {topk}")

    num_tokens, num_experts = logits.shape
    device = logits.device
    ids_pad = (
        out_ids_pad
        if out_ids_pad is not None
        else torch.empty((num_tokens, TOP_K_PAD), dtype=torch.int32, device=device)
    )
    weights_pad = (
        out_weights_pad
        if out_weights_pad is not None
        else torch.empty((num_tokens, TOP_K_PAD), dtype=torch.float32, device=device)
    )
    if out_ids_pad is not None or out_weights_pad is not None:
        _validate_pad_outputs(ids_pad, weights_pad, num_tokens, device)
    if num_tokens == 0:
        return ids_pad, weights_pad

    if (
        logits.is_cuda
        and _HAS_TRITON
        and num_experts == NUM_EXPERTS
        and topk == TOP_K_ACTUAL
        and logits.stride(1) == 1
        and bias.is_contiguous()
    ):
        _fused_ml5_router_512_top10_kernel[(num_tokens,)](
            logits,
            bias,
            ids_pad,
            weights_pad,
            float(routed_scale),
            logits.stride(0),
            NUM_E=NUM_EXPERTS,
            BIAS_IN_SCORE_SPACE=(bias_space == "score"),
            TOP_K_PAD_C=TOP_K_PAD,
            num_warps=4,
        )
        return ids_pad, weights_pad

    # Exact PyTorch fallback (CPU or non-512 / non-10 shapes in unit tests).
    logits_f = logits.float()
    probs = torch.sigmoid(logits_f)
    selection_keys = (probs if bias_space == "score" else logits_f) + bias.float()
    _, indices = torch.topk(selection_keys, k=topk, dim=-1)
    selected_probs = probs.gather(dim=-1, index=indices)
    denom = selected_probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    weights = (selected_probs / denom) * float(routed_scale)

    ids_pad[:, :topk].copy_(indices.to(torch.int32))
    weights_pad[:, :topk].copy_(weights.to(torch.float32))
    if topk < TOP_K_PAD:
        ids_pad[:, topk:].fill_(-1)
        weights_pad[:, topk:].zero_()
    return ids_pad, weights_pad


def pad_topk_to_12(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out_ids_pad: Optional[torch.Tensor] = None,
    out_weights_pad: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad ``[M, top_k]`` (``top_k <= 12``) routing tensors to 16B-aligned ``[M, 12]`` buffers.

    Zero-copy fast path when inputs are already contiguous ``[M, 12]`` with matching dtypes
    (int32 ids, fp32 weights) and 16-byte aligned base pointers (unless explicit outputs are passed).
    """
    if topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("topk_ids and topk_weights must be 2D [M, top_k]")
    if topk_ids.shape != topk_weights.shape:
        raise ValueError(
            f"Shape mismatch: topk_ids {tuple(topk_ids.shape)} vs topk_weights {tuple(topk_weights.shape)}"
        )
    num_tokens, top_k = topk_ids.shape
    if not 1 <= top_k <= TOP_K_PAD:
        raise ValueError(f"top_k must be in [1, {TOP_K_PAD}], got {top_k}")

    if (
        out_ids_pad is None
        and out_weights_pad is None
        and top_k == TOP_K_PAD
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.data_ptr() % 16 == 0
        and topk_weights.data_ptr() % 16 == 0
    ):
        return topk_ids, topk_weights

    device = topk_ids.device
    ids_pad = (
        out_ids_pad
        if out_ids_pad is not None
        else torch.empty((num_tokens, TOP_K_PAD), dtype=torch.int32, device=device)
    )
    weights_pad = (
        out_weights_pad
        if out_weights_pad is not None
        else torch.empty((num_tokens, TOP_K_PAD), dtype=torch.float32, device=device)
    )
    if out_ids_pad is not None or out_weights_pad is not None:
        _validate_pad_outputs(ids_pad, weights_pad, num_tokens, device)
    if num_tokens == 0:
        return ids_pad, weights_pad

    if topk_ids.is_cuda and _HAS_TRITON and topk_ids.stride(1) == 1 and topk_weights.stride(1) == 1:
        block_m = 32
        grid = ((num_tokens + block_m - 1) // block_m,)
        _pad_topk_to_12_kernel[grid](
            topk_ids,
            topk_weights,
            ids_pad,
            weights_pad,
            num_tokens,
            topk_ids.stride(0),
            topk_weights.stride(0),
            TOP_K_IN=top_k,
            BLOCK_M=block_m,
            TOP_K_PAD_C=TOP_K_PAD,
            num_warps=4,
        )
        return ids_pad, weights_pad

    ids_pad[:, :top_k].copy_(topk_ids.to(torch.int32))
    weights_pad[:, :top_k].copy_(topk_weights.to(torch.float32))
    if top_k < TOP_K_PAD:
        ids_pad[:, top_k:].fill_(-1)
        weights_pad[:, top_k:].zero_()
    return ids_pad, weights_pad


# ---------------------------------------------------------------------------
# Host planning helpers & pure-PyTorch reference for RunnerSort512
# ---------------------------------------------------------------------------


def max_tiles_for(rows: int, local_num: int, tile: int, top_k_actual: int = TOP_K_ACTUAL) -> int:
    """Upper bound on the number of non-empty ``tile``-row tiles produced by RunnerSort512.

    At most ``expanded = rows * top_k_actual`` token-expert assignments can hit local experts
    (since slots ``top_k_actual..TOP_K_PAD-1`` carry sentinel ``-1``). In the worst case,
    ``filled = min(NUM_EXPERTS, local_num, expanded)`` experts each get 1 row (1 tile), and
    every remaining ``tile`` assignments add at most 1 more tile.
    """
    expanded = rows * top_k_actual
    filled = min(NUM_EXPERTS, local_num, expanded)
    return filled + (expanded - filled) // tile


def _pow2_at_least(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


def plan_sort(rows: int, local_num: int, tile: int = 8) -> tuple[int, int, int, int, int]:
    """Return ``(ctas, words, local_cap, per_cta, stage_rows)`` for ``RunnerSort512Kernel``."""
    if not 1 <= rows <= CLUSTER_MAX_ROWS:
        raise ValueError(f"rows={rows} must be in [1, {CLUSTER_MAX_ROWS}]")
    if not 1 <= local_num <= MAX_LOCAL:
        raise ValueError(f"local_num={local_num} must be in [1, {MAX_LOCAL}]")
    if tile < 8 or tile > 256 or (tile & (tile - 1)) != 0:
        raise ValueError(f"tile={tile} must be a power of two in [8, 256]")

    lcap = max(64, _pow2_at_least(local_num))
    ctas = 1
    if rows > _ONE_CTA_ROWS:
        ctas = 2
        while rows > _CLUSTER_CTA_ROWS * ctas and ctas < _MAX_CLUSTER:
            ctas *= 2
    per_cta = -(-rows // ctas)
    words = _pow2_at_least(-(-per_cta // 32))
    if 8 * lcap * words > _MAX_TABLE_BYTES:
        raise ValueError(
            f"{local_num} local experts over {rows} rows exceed the {_MAX_TABLE_BYTES}-byte shared tables"
        )
    stage = 0
    if ctas == 1 and max_tiles_for(rows, local_num, tile, TOP_K_PAD) * tile <= _STAGE_ROWS:
        stage = _STAGE_ROWS
    return ctas, words, lcap, per_cta, stage


def runner_sort_512_ref(
    topk_ids_pad: torch.Tensor,
    local_offset: int,
    local_num: int,
    tile: int,
    *,
    expanded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for :func:`runner_sort_512` (local experts ascending, tokens ascending).

    When ``expanded=True``, ``p2t`` stores expanded slot indices ``(token << 4) | slot`` (for
    ``slot in 0..9``), allowing zero-division decode in FC1 (``tok = x >> 4``) and FC2 push
    epilogues (``tok = x >> 4``, ``slot = x & 15``).

    Precondition: each token row in ``topk_ids_pad`` must contain distinct valid expert IDs
    (guaranteed by ``torch.topk`` / :func:`fused_sigmoid_logit_bias_router`; sentinel ``-1``
    may repeat). :class:`RunnerSort512Kernel` represents each ``(local_expert, token)`` hit as
    a single bit in a shared bitmask via ``red.shared.or``, so duplicate expert IDs within one
    token are unsupported and would diverge from this reference.
    """
    rows, k_pad = topk_ids_pad.shape
    if k_pad != TOP_K_PAD:
        raise ValueError(f"Expected topk_ids_pad width {TOP_K_PAD}, got {k_pad}")
    dev = topk_ids_pad.device
    ids_cpu = topk_ids_pad.detach().cpu().to(torch.int64)
    max_tiles = max_tiles_for(rows, local_num, tile, TOP_K_PAD)

    e2p = torch.full((rows * TOP_K_PAD,), -1, dtype=torch.int32)
    p2t = torch.full((max_tiles * tile,), -1, dtype=torch.int32)
    t2e = torch.zeros((max_tiles,), dtype=torch.int32)
    t2l = torch.zeros((max_tiles,), dtype=torch.int32)

    tile_cursor = 0
    for local_e in range(local_num):
        global_e = local_offset + local_e
        # Collect (token, slot) in ascending token order (and ascending slot order within token).
        hits: list[tuple[int, int]] = []
        for t in range(rows):
            for s in range(TOP_K_PAD):
                if int(ids_cpu[t, s].item()) == global_e:
                    hits.append((t, s))
        cnt = len(hits)
        if cnt == 0:
            continue
        first_row = tile_cursor * tile
        n_e_tiles = (cnt + tile - 1) // tile
        for tk in range(n_e_tiles):
            t2e[tile_cursor + tk] = local_e
            t2l[tile_cursor + tk] = min((tile_cursor + tk + 1) * tile, first_row + cnt)
        for pos, (t, s) in enumerate(hits):
            perm = first_row + pos
            e2p[t * TOP_K_PAD + s] = perm
            p2t[perm] = ((t << 4) | s) if expanded else t
        tile_cursor += n_e_tiles

    total = torch.tensor([tile_cursor * tile], dtype=torch.int32)
    nt = torch.tensor([tile_cursor], dtype=torch.int32)
    return (
        e2p.to(dev),
        p2t.to(dev),
        total.to(dev),
        t2e.to(dev),
        t2l.to(dev),
        nt.to(dev),
    )


# ---------------------------------------------------------------------------
# CuTe-DSL RunnerSort512Kernel (E <= 512, TOP_K_PAD = 12 = 3 x int4)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    class RunnerSort512Kernel:
        """Deterministic, host-sync-free SM103 MoE permutation sort for E <= 512, TOP_K_PAD = 12.

        Input ``topk_ids_pad`` int32 ``[M, 12]`` (16-byte aligned; slots 10..11 hold sentinel
        ``-1``). Each token occupies 3 contiguous 16-byte ``int4`` items (48 bytes).

        Precondition: valid local expert IDs within each token row must be distinct (as produced
        by ``torch.topk`` / :func:`fused_sigmoid_logit_bias_router`; sentinel ``-1`` may repeat).
        The kernel tracks ``(local_expert, token)`` hits in a single-bit shared bitmask via
        ``red.shared.or``, so duplicate valid expert IDs within a single token are unsupported.

        Outputs (int32):
        - ``e2p [M * 12]``: ``token * 12 + slot -> permuted_row`` (``-1`` for sentinel or remote EP).
        - ``p2t [max_tiles * tile]``: ``permuted_row -> token`` (``-1`` on tile padding rows).
        - ``total [1]``: ``num_tiles * tile``.
        - ``t2e [max_tiles]``: ``tile -> local_expert``.
        - ``t2l [max_tiles]``: ``tile -> exclusive permuted-row limit``.
        - ``nt [1]``: ``num_tiles``.
        """

        def __init__(
            self,
            ctas: int,
            words: int,
            local_cap: int,
            threads: int,
            stage_rows: int = 0,
            early_release: bool = False,
            fast: bool = False,
            expanded: bool = False,
        ):
            assert ctas in (1, 2, 4, 8, 16)
            assert stage_rows % 4 == 0 and (stage_rows == 0 or ctas == 1)
            assert words in (1, 2, 4, 8, 16, 32)
            assert local_cap & (local_cap - 1) == 0 and 64 <= local_cap <= threads
            assert threads % 32 == 0
            self.ctas = ctas
            self.words = words
            self.words_log2 = words.bit_length() - 1
            self.local_cap = local_cap
            self.threads = threads
            self.stage_rows = stage_rows
            self.early_release = early_release
            self.expanded = bool(expanded)
            # A CTA owns <= 32 * words tokens, each having 3 int4 items -> 96 * words int4 items.
            self.items = (_ITEMS_PER_TOKEN * 32 * words + threads - 1) // threads
            self.expert_warps = local_cap // 32
            # Fast one-CTA layout: 3 * words working warps (1 int4 item per thread!).
            self.fast = fast and ctas == 1 and stage_rows > 0
            if self.fast:
                self.fast_warps = _ITEMS_PER_TOKEN * words
                assert self.fast_warps * 32 <= threads
                # Choose E_T = largest power of two <= min(local_cap, fast_warps * 32).
                # Since fast_warps = 3 * words (3, 6, 12, 24), largest pow2 <= 3 * words is 2 * words.
                max_ew = 1 << ((self.fast_warps).bit_length() - 1)
                self.fast_ewarps = min(local_cap // 32, max_ew)
                e_t = self.fast_ewarps * 32
                self.fast_ept = local_cap // e_t
                self.fast_ewarp_log2 = (32 * self.fast_ept).bit_length() - 1
                # Each expert receives at most 32 * words rows -> at most 4 * words tiles (tile >= 8).
                self.fast_bits = (self.fast_ept * 4 * words).bit_length()
                self.fast_wbits = (128 * self.fast_ept * words).bit_length()

        @cute.jit
        def __call__(
            self,
            m: Int32,
            per_cta: Int32,
            grid: Int32,
            ids_addr: Int64,
            e2p_addr: Int64,
            p2t_addr: Int64,
            total_addr: Int64,
            t2e_addr: Int64,
            t2l_addr: Int64,
            nt_addr: Int64,
            local_offset: Int32,
            local_num: Int32,
            tile_log2: Int32,
            stream: cuda.CUstream,
        ):
            lcap = self.local_cap
            cells = lcap * self.words

            @cute.struct
            class SharedStorage:
                mask: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, cells], 16]
                pre: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, cells], 16]
                cnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.ctas * lcap], 16]
                base: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, lcap], 16]
                first: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, lcap], 16]
                tot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, lcap], 16]
                stage: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, max(4, self.stage_rows)], 16
                ]
                wsum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
                flag: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            self.shared_storage = SharedStorage
            kernel = self.kernel(
                m,
                per_cta,
                grid,
                ids_addr,
                e2p_addr,
                p2t_addr,
                total_addr,
                t2e_addr,
                t2l_addr,
                nt_addr,
                local_offset,
                local_num,
                tile_log2,
            )
            if cutlass.const_expr(self.ctas > 1):
                kernel.launch(
                    grid=(self.ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    cluster=(self.ctas, 1, 1),
                    smem=self.shared_storage.size_in_bytes(),
                    stream=stream,
                    use_pdl=True,
                )
            else:
                kernel.launch(
                    grid=(1, 1, 1),
                    block=(self.threads, 1, 1),
                    smem=self.shared_storage.size_in_bytes(),
                    stream=stream,
                    use_pdl=True,
                )

        @cute.kernel
        def kernel(
            self,
            m: Int32,
            per_cta: Int32,
            grid: Int32,
            ids_addr: Int64,
            e2p_addr: Int64,
            p2t_addr: Int64,
            total_addr: Int64,
            t2e_addr: Int64,
            t2l_addr: Int64,
            nt_addr: Int64,
            local_offset: Int32,
            local_num: Int32,
            tile_log2: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            mask_s = storage.mask.data_ptr().toint()
            pre_s = storage.pre.data_ptr().toint()
            cnt_s = storage.cnt.data_ptr().toint()
            base_s = storage.base.data_ptr().toint()
            first_s = storage.first.data_ptr().toint()
            tot_s = storage.tot.data_ptr().toint()
            stage_s = storage.stage.data_ptr().toint()
            wsum_s = storage.wsum.data_ptr().toint()
            flag_s = storage.flag.data_ptr().toint()

            if cutlass.const_expr(self.fast):
                self.one_cta(
                    tidx,
                    warp,
                    lane,
                    m,
                    grid,
                    ids_addr,
                    e2p_addr,
                    p2t_addr,
                    total_addr,
                    t2e_addr,
                    t2l_addr,
                    nt_addr,
                    local_offset,
                    local_num,
                    tile_log2,
                    mask_s,
                    pre_s,
                    first_s,
                    stage_s,
                    wsum_s,
                )
            else:
                self.general(
                    tidx,
                    warp,
                    lane,
                    cta,
                    m,
                    per_cta,
                    grid,
                    ids_addr,
                    e2p_addr,
                    p2t_addr,
                    total_addr,
                    t2e_addr,
                    t2l_addr,
                    nt_addr,
                    local_offset,
                    local_num,
                    tile_log2,
                    mask_s,
                    pre_s,
                    cnt_s,
                    base_s,
                    first_s,
                    tot_s,
                    stage_s,
                    wsum_s,
                    flag_s,
                )

        @cute.jit
        def general(
            self,
            tidx: Int32,
            warp: Int32,
            lane: Int32,
            cta: Int32,
            m: Int32,
            per_cta: Int32,
            grid: Int32,
            ids_addr: Int64,
            e2p_addr: Int64,
            p2t_addr: Int64,
            total_addr: Int64,
            t2e_addr: Int64,
            t2l_addr: Int64,
            nt_addr: Int64,
            local_offset: Int32,
            local_num: Int32,
            tile_log2: Int32,
            mask_s: Int32,
            pre_s: Int32,
            cnt_s: Int32,
            base_s: Int32,
            first_s: Int32,
            tot_s: Int32,
            stage_s: Int32,
            wsum_s: Int32,
            flag_s: Int32,
        ):
            lcap = self.local_cap
            W = self.words
            for i in cutlass.range(tidx, lcap * W // 4, self.threads, unroll=1):
                sts_zero16(mask_s + i * 16)
            if cutlass.const_expr(self.stage_rows > 0):
                for i in cutlass.range(tidx, grid, self.threads, unroll=1):
                    sts_neg16(stage_s + i * 16)
            if cutlass.const_expr(self.ctas > 1):
                if tidx == 0:
                    mbar_init_expect(flag_s, Int32(1), local_num * (self.ctas * 4))
                cluster_arrive_relaxed()
            griddepcontrol_wait()
            if cutlass.const_expr(self.early_release):
                griddepcontrol_launch_dependents()

            t_begin = cta * per_cta
            t_end = select_min(t_begin + per_cta, m)
            n3 = (t_end - t_begin) * _ITEMS_PER_TOKEN
            ids_cta = ids_addr + Int64(t_begin) * Int64(TOP_K_PAD * 4)
            cute.arch.barrier()

            # Load 3 int4 items per token (12 int32 slots, slots 10..11 are -1).
            raws = []
            for q in cutlass.range_constexpr(self.items):
                i3 = tidx + q * self.threads
                raws.append(ldg_v4_or_neg(n3 - i3, ids_cta + Int64(i3 * 16)))
            locs = []
            for q in cutlass.range_constexpr(self.items):
                i3 = tidx + q * self.threads
                raw = raws[q]
                tl = i3 // _ITEMS_PER_TOKEN
                bit = Int32(1) << (tl & 31)
                word = tl >> 5
                item = []
                for j in cutlass.range_constexpr(4):
                    v = raw[j] - local_offset
                    v = cutlass.select_((v >= 0) & (v < local_num), v, Int32(-1))
                    if v >= 0:
                        red_shared_or(mask_s + ((v << self.words_log2) + word) * 4, bit)
                    item.append(v)
                locs.append(item)
            cute.arch.barrier()

            e = tidx
            eok = e < local_num
            cnt = Int32(0)
            if eok:
                words_e = []
                for w in cutlass.range_constexpr(W):
                    words_e.append(lds_b32(mask_s + ((e << self.words_log2) + w) * 4))
                for w in cutlass.range_constexpr(W):
                    if cutlass.const_expr(W > 1):
                        sts_b32(pre_s + ((e << self.words_log2) + w) * 4, cnt)
                    cnt = cnt + popc_i32(words_e[w])
            tot = cnt
            before = Int32(0)
            if cutlass.const_expr(self.ctas > 1):
                cluster_wait_acquire()
                if eok:
                    for d in cutlass.range_constexpr(self.ctas):
                        st_async_b32(cnt_s + (cta * lcap + e) * 4, Int32(d), cnt, flag_s)
                done = mbarrier_test_wait_acquire_cluster(flag_s, Int32(0))
                while done == 0:
                    done = mbarrier_test_wait_acquire_cluster(flag_s, Int32(0))
                ok = Int32(cutlass.select_(eok, Int32(1), Int32(0)))
                tot = Int32(0)
                for c in cutlass.range_constexpr(self.ctas):
                    v = lds_b32_or_zero(ok, cnt_s + (c * lcap + e) * 4)
                    tot = tot + v
                    before = before + cutlass.select_(Int32(c) < cta, v, Int32(0))
            num_tiles = self.expert_scan(
                tidx,
                warp,
                lane,
                cta,
                tot,
                before,
                base_s,
                first_s,
                tot_s,
                wsum_s,
                total_addr,
                t2e_addr,
                t2l_addr,
                nt_addr,
                local_num,
                tile_log2,
            )

            # Write e2p (16-byte coalesced) and p2t rows.
            for q in cutlass.range_constexpr(self.items):
                i3 = tidx + q * self.threads
                tl = i3 // _ITEMS_PER_TOKEN
                slot_base = (i3 - tl * _ITEMS_PER_TOKEN) << 2
                below = (Int32(1) << (tl & 31)) - 1
                word = tl >> 5
                outs = []
                for j in cutlass.range_constexpr(4):
                    v = locs[q][j]
                    perm = Int32(-1)
                    if v >= 0:
                        cell = (v << self.words_log2) + word
                        perm = lds_b32(base_s + v * 4) + popc_i32(
                            lds_b32(mask_s + cell * 4) & below
                        )
                        if cutlass.const_expr(W > 1):
                            perm = perm + lds_b32(pre_s + cell * 4)
                        tok_g = t_begin + tl
                        row_val = (
                            ((tok_g << 4) | (slot_base + Int32(j)))
                            if cutlass.const_expr(self.expanded)
                            else tok_g
                        )
                        if cutlass.const_expr(self.stage_rows > 0):
                            sts_b32(stage_s + perm * 4, row_val)
                        else:
                            stg_b32(p2t_addr + Int64(perm * 4), row_val)
                    outs.append(perm)
                if i3 < n3:
                    e2p_row = e2p_addr + Int64(t_begin) * Int64(TOP_K_PAD * 4) + Int64(i3 * 16)
                    stg_v4(e2p_row, outs[0], outs[1], outs[2], outs[3])

            if cutlass.const_expr(self.stage_rows > 0):
                cute.arch.barrier()
                for i in cutlass.range(tidx, num_tiles << (tile_log2 - 2), self.threads, unroll=1):
                    quad = lds_v4_b32(stage_s + i * 16)
                    stg_v4(p2t_addr + Int64(i * 16), quad[0], quad[1], quad[2], quad[3])
            else:
                tile_m1 = (Int32(1) << tile_log2) - 1
                for idx in cutlass.range(
                    cta * self.threads + tidx,
                    local_num << tile_log2,
                    self.ctas * self.threads,
                    unroll=1,
                ):
                    e_pad = idx >> tile_log2
                    r = idx & tile_m1
                    tot_e = lds_b32(tot_s + e_pad * 4)
                    last0 = ((tot_e - 1) >> tile_log2) << tile_log2
                    if (tot_e > 0) & (r >= tot_e - last0):
                        stg_b32(
                            p2t_addr + Int64((lds_b32(first_s + e_pad * 4) + last0 + r) * 4),
                            Int32(-1),
                        )
            if cutlass.const_expr(not self.early_release):
                griddepcontrol_launch_dependents()

        @cute.jit
        def one_cta(
            self,
            tidx: Int32,
            warp: Int32,
            lane: Int32,
            m: Int32,
            grid: Int32,
            ids_addr: Int64,
            e2p_addr: Int64,
            p2t_addr: Int64,
            total_addr: Int64,
            t2e_addr: Int64,
            t2l_addr: Int64,
            nt_addr: Int64,
            local_offset: Int32,
            local_num: Int32,
            tile_log2: Int32,
            mask_s: Int32,
            pre_s: Int32,
            first_s: Int32,
            stage_s: Int32,
            wsum_s: Int32,
        ):
            """Low-latency one-CTA path (M <= 256, tile >= 8, staged p2t, 3 * words working warps)."""
            lcap = self.local_cap
            W = self.words
            wl2 = self.words_log2
            NW = self.fast_warps
            EPT = self.fast_ept
            EW = self.fast_ewarps

            for i in cutlass.range(tidx, lcap * W // 4, self.threads, unroll=1):
                sts_zero16(mask_s + i * 16)
            for i in cutlass.range(tidx, grid, self.threads, unroll=1):
                sts_neg16(stage_s + i * 16)
            cute.arch.barrier()

            if warp < NW:
                griddepcontrol_wait()
                if cutlass.const_expr(self.early_release):
                    griddepcontrol_launch_dependents()

                # 1. Mark (expert, word) bitmasks; 1 int4 item per thread (3 items per token).
                n3 = m * _ITEMS_PER_TOKEN
                i3 = tidx
                tl = i3 // _ITEMS_PER_TOKEN
                word = tl >> 5
                bit = Int32(1) << (tl & 31)
                raw = ldg_v4_or_neg(n3 - i3, ids_addr + Int64(i3 * 16))
                locs = []
                for j in cutlass.range_constexpr(4):
                    v = raw[j] - local_offset
                    v = cutlass.select_((v >= 0) & (v < local_num), v, Int32(-1))
                    if v >= 0:
                        red_shared_or(mask_s + ((v << wl2) + word) * 4, bit)
                    locs.append(v)
                self.fast_bar()

                # 2. Expert-owner warps (0..EW-1): vector-load mask words, compute prefix & tiles.
                nwd = EPT * W
                own = Int32(cutlass.select_(warp < EW, Int32(1), Int32(0)))
                words_e = lds_words_if(own, mask_s + tidx * (nwd * 4), nwd)
                cnts = []
                pre_vals = []
                for k in cutlass.range_constexpr(EPT):
                    c = Int32(0)
                    for w in cutlass.range_constexpr(W):
                        pre_vals.append(c)
                        c = c + popc_i32(words_e[k * W + w])
                    cnts.append(c)
                if cutlass.const_expr(W > 1):
                    sts_words_if(own, pre_s + tidx * (nwd * 4), pre_vals)
                tiles = []
                pref = []
                run = Int32(0)
                for k in cutlass.range_constexpr(EPT):
                    tiles.append((cnts[k] + (Int32(1) << tile_log2) - 1) >> tile_log2)
                    pref.append(run)
                    run = run + tiles[k]
                wex, wtot = warp_scan_ballot(run, self.fast_bits)
                sts_words_if(own, first_s + tidx * (EPT * 4), [wex + pref[k] for k in range(EPT)])
                sts_b32_if(
                    Int32(cutlass.select_((lane == 0) & (warp < EW), Int32(1), Int32(0))),
                    wsum_s + warp * 4,
                    wtot,
                )
                self.fast_bar()

                # 3. Prefix sum across expert warps, emit e2p & stage p2t.
                num_tiles = Int32(0)
                wpre = []
                wexl = Int32(0)
                if cutlass.const_expr(EW <= 8):
                    tot_w = lds_words_if(Int32(1), wsum_s, EW)
                    for w in cutlass.range_constexpr(EW):
                        wpre.append(num_tiles)
                        num_tiles = num_tiles + tot_w[w]
                else:
                    x = lds_b32_or_zero(
                        Int32(cutlass.select_(lane < EW, Int32(1), Int32(0))), wsum_s + lane * 4
                    )
                    wexl, num_tiles = warp_scan_ballot(x, self.fast_wbits)

                base_own = self.warp_base(wpre, wexl, warp) + wex
                below = bit - 1
                firsts = []
                masks = []
                pre_rows = []
                for j in cutlass.range_constexpr(4):
                    v = locs[j]
                    ok = Int32(cutlass.select_(v >= 0, Int32(1), Int32(0)))
                    vv = cutlass.select_(v >= 0, v, Int32(0))
                    cell = (vv << wl2) + word
                    firsts.append(
                        self.warp_base(wpre, wexl, vv >> self.fast_ewarp_log2)
                        + lds_b32_or_zero(ok, first_s + vv * 4)
                    )
                    masks.append(lds_b32_or_zero(ok, mask_s + cell * 4))
                    if cutlass.const_expr(W > 1):
                        pre_rows.append(lds_b32_or_zero(ok, pre_s + cell * 4))
                if tidx == 0:
                    stg_b32(total_addr, num_tiles << tile_log2)
                    stg_b32(nt_addr, num_tiles)

                slot_base = (i3 - tl * _ITEMS_PER_TOKEN) << 2
                outs = []
                for j in cutlass.range_constexpr(4):
                    v = locs[j]
                    ok = Int32(cutlass.select_(v >= 0, Int32(1), Int32(0)))
                    perm = (firsts[j] << tile_log2) + popc_i32(masks[j] & below)
                    if cutlass.const_expr(W > 1):
                        perm = perm + pre_rows[j]
                    perm = cutlass.select_(v >= 0, perm, Int32(-1))
                    row_val = (
                        ((tl << 4) | (slot_base + Int32(j)))
                        if cutlass.const_expr(self.expanded)
                        else tl
                    )
                    sts_b32_if(ok, stage_s + perm * 4, row_val)
                    outs.append(perm)
                if i3 < n3:
                    stg_v4(e2p_addr + Int64(i3 * 16), outs[0], outs[1], outs[2], outs[3])
                self.fast_bar()

                # 4. Coalesced p2t stores overlapped with t2e/t2l writes.
                n_quads = num_tiles << (tile_log2 - 2)
                step = NW * 32
                quads = []
                for u in cutlass.range_constexpr(_COPY_UNROLL):
                    i = tidx + u * step
                    quads.append(
                        lds_v4_b32_if(
                            Int32(cutlass.select_(i < n_quads, Int32(1), Int32(0))),
                            stage_s + i * 16,
                        )
                    )
                if warp < EW:
                    fts = []
                    ends = []
                    most = Int32(0)
                    for k in cutlass.range_constexpr(EPT):
                        ft = base_own + pref[k]
                        end = (ft << tile_log2) + cnts[k]
                        has = Int32(cutlass.select_(tiles[k] > 0, Int32(1), Int32(0)))
                        stg_b32_if(has, t2e_addr + Int64(ft * 4), tidx * EPT + k)
                        stg_b32_if(
                            has, t2l_addr + Int64(ft * 4), select_min((ft + 1) << tile_log2, end)
                        )
                        fts.append(ft)
                        ends.append(end)
                        most = cutlass.select_(tiles[k] > most, tiles[k], most)
                    for t in cutlass.range(1, most, unroll=1):
                        for k in cutlass.range_constexpr(EPT):
                            more = Int32(cutlass.select_(t < tiles[k], Int32(1), Int32(0)))
                            row = fts[k] + t
                            stg_b32_if(more, t2e_addr + Int64(row * 4), tidx * EPT + k)
                            stg_b32_if(
                                more,
                                t2l_addr + Int64(row * 4),
                                select_min((row + 1) << tile_log2, ends[k]),
                            )
                for u in cutlass.range_constexpr(_COPY_UNROLL):
                    i = tidx + u * step
                    q = quads[u]
                    stg_v4_if(
                        Int32(cutlass.select_(i < n_quads, Int32(1), Int32(0))),
                        p2t_addr + Int64(i * 16),
                        q[0],
                        q[1],
                        q[2],
                        q[3],
                    )
                for i0 in cutlass.range(
                    tidx + step * _COPY_UNROLL, n_quads, step * _COPY_UNROLL, unroll=1
                ):
                    quads2 = []
                    for u in cutlass.range_constexpr(_COPY_UNROLL):
                        i = i0 + u * step
                        quads2.append(
                            lds_v4_b32_if(
                                Int32(cutlass.select_(i < n_quads, Int32(1), Int32(0))),
                                stage_s + i * 16,
                            )
                        )
                    for u in cutlass.range_constexpr(_COPY_UNROLL):
                        i = i0 + u * step
                        q = quads2[u]
                        stg_v4_if(
                            Int32(cutlass.select_(i < n_quads, Int32(1), Int32(0))),
                            p2t_addr + Int64(i * 16),
                            q[0],
                            q[1],
                            q[2],
                            q[3],
                        )
                if cutlass.const_expr(not self.early_release):
                    griddepcontrol_launch_dependents()

        def fast_bar(self):
            bar_sync_named(Int32(1), self.fast_warps * 32)

        def warp_base(self, wpre: list, wexl, w):
            if self.fast_ewarps <= 8:
                b = wpre[0]
                for x in range(1, self.fast_ewarps):
                    b = cutlass.select_(w == x, wpre[x], b)
                return b
            return shfl_idx_i32(wexl, w)

        @cute.jit
        def expert_scan(
            self,
            tidx: Int32,
            warp: Int32,
            lane: Int32,
            cta: Int32,
            tot: Int32,
            before: Int32,
            base_s: Int32,
            first_s: Int32,
            tot_s: Int32,
            wsum_s: Int32,
            total_addr: Int64,
            t2e_addr: Int64,
            t2l_addr: Int64,
            nt_addr: Int64,
            local_num: Int32,
            tile_log2: Int32,
        ):
            e = tidx
            tiles = (tot + (Int32(1) << tile_log2) - 1) >> tile_log2
            incl = warp_inclusive_sum(tiles)
            if (lane == 31) & (warp < self.expert_warps):
                sts_b32(wsum_s + warp * 4, incl)
            cute.arch.barrier()
            first_tile = incl - tiles
            num_tiles = Int32(0)
            for w in cutlass.range_constexpr(self.expert_warps):
                s = lds_b32(wsum_s + w * 4)
                first_tile = first_tile + cutlass.select_(Int32(w) < warp, s, Int32(0))
                num_tiles = num_tiles + s
            if e < local_num:
                first_row = first_tile << tile_log2
                sts_b32(base_s + e * 4, first_row + before)
                sts_b32(first_s + e * 4, first_row)
                sts_b32(tot_s + e * 4, tot)
                end = first_row + tot
                for t in cutlass.range(cta, tiles, self.ctas, unroll=1):
                    stg_b32(t2e_addr + Int64((first_tile + t) * 4), e)
                    stg_b32(
                        t2l_addr + Int64((first_tile + t) * 4),
                        select_min((first_tile + t + 1) << tile_log2, end),
                    )
            if (cta == 0) & (tidx == 0):
                stg_b32(total_addr, num_tiles << tile_log2)
                stg_b32(nt_addr, num_tiles)
            cute.arch.barrier()
            return num_tiles

    RunnerSort512Kernel.kernel.set_name_prefix(
        RunnerSort512Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_sort_512(
        ctas: int,
        words: int,
        local_cap: int,
        stage: int,
        early_release: bool,
        fast: bool,
        expanded: bool = False,
    ):
        kernel = RunnerSort512Kernel(
            ctas, words, local_cap, _THREADS, stage, early_release, fast, expanded
        )
        dummy = Int64(1 << 20)
        return cute.compile(
            kernel,
            Int32(64),
            Int32(64),
            Int32(1),
            *([dummy] * 7),
            Int32(0),
            Int32(local_cap),
            Int32(3),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def check_sort_inputs(
    topk_ids_pad: torch.Tensor, local_offset: int, local_num: int, tile: int
) -> None:
    """Validate ``RunnerSort512Kernel`` inputs."""
    if (
        topk_ids_pad.ndim != 2
        or topk_ids_pad.shape[1] != TOP_K_PAD
        or topk_ids_pad.dtype != torch.int32
    ):
        raise ValueError(
            f"topk_ids_pad must be int32 [M, {TOP_K_PAD}], got {topk_ids_pad.dtype} {tuple(topk_ids_pad.shape)}"
        )
    if not topk_ids_pad.is_contiguous() or topk_ids_pad.data_ptr() % 16 != 0:
        raise ValueError("topk_ids_pad must be contiguous and 16-byte aligned")
    if not 1 <= topk_ids_pad.shape[0] <= CLUSTER_MAX_ROWS:
        raise ValueError(f"rows={topk_ids_pad.shape[0]} must be in [1, {CLUSTER_MAX_ROWS}]")
    if (
        not 1 <= local_num <= MAX_LOCAL
        or local_offset < 0
        or local_offset + local_num > NUM_EXPERTS
    ):
        raise ValueError(
            f"local experts [{local_offset}, {local_offset + local_num}) out of range [0, {NUM_EXPERTS})"
        )
    if tile < 8 or tile > 256 or (tile & (tile - 1)) != 0:
        raise ValueError(f"tile={tile} must be a power of two in [8, 256]")


def run_runner_sort_512(
    topk_ids_pad: torch.Tensor,
    local_offset: int,
    local_num: int,
    tile: int,
    e2p: torch.Tensor,
    p2t: torch.Tensor,
    total: torch.Tensor,
    t2e: torch.Tensor,
    t2l: torch.Tensor,
    nt: torch.Tensor,
    *,
    early_release: bool = False,
    expanded: bool = False,
) -> None:
    """Launch ``RunnerSort512Kernel`` on the current stream into preallocated int32 buffers.

    When ``expanded=True``, writes expanded slot indices ``(token << 4) | slot`` into ``p2t``
    so FC1 token gather uses ``tok = p2t[p] >> 4`` and FC2 push epilogue decodes
    ``g = x >> 4, k = x & 15`` with zero integer division.

    Precondition: valid expert IDs within each token row of ``topk_ids_pad`` must be distinct
    (sentinel ``-1`` may repeat); see :class:`RunnerSort512Kernel`.
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("RunnerSort512Kernel requires cutlass CuTe-DSL runtime")
    if tile < 8 or (tile & (tile - 1)) != 0:
        raise ValueError(f"tile={tile} must be a power of two >= 8")
    rows = topk_ids_pad.shape[0]
    ctas, words, lcap, per_cta, stage = plan_sort(rows, local_num, tile)
    tile_log2 = tile.bit_length() - 1
    stream = cuda.CUstream(torch.cuda.current_stream(topk_ids_pad.device).cuda_stream)
    ptrs = [Int64(t.data_ptr()) for t in (topk_ids_pad, e2p, p2t, total, t2e, t2l, nt)]
    grid = max_tiles_for(rows, local_num, tile, TOP_K_PAD) * tile // 4 if stage else ctas
    fast = ctas == 1 and stage > 0 and tile >= 8
    _compiled_sort_512(ctas, words, lcap, stage, bool(early_release), fast, bool(expanded))(
        Int32(rows),
        Int32(per_cta),
        Int32(grid),
        *ptrs,
        Int32(local_offset),
        Int32(local_num),
        Int32(tile_log2),
        stream,
    )


def runner_sort_512(
    topk_ids_pad: torch.Tensor,
    local_offset: int,
    local_num: int,
    tile: int,
    *,
    early_release: bool = False,
    expanded: bool = False,
) -> list[torch.Tensor]:
    """Allocate output buffers and execute :func:`run_runner_sort_512`."""
    check_sort_inputs(topk_ids_pad, local_offset, local_num, tile)
    rows = topk_ids_pad.shape[0]
    max_tiles = max_tiles_for(rows, local_num, tile, TOP_K_PAD)
    i32 = dict(dtype=torch.int32, device=topk_ids_pad.device)
    outs = [
        torch.empty(rows * TOP_K_PAD, **i32),
        torch.empty(max_tiles * tile, **i32),
        torch.empty(1, **i32),
        torch.empty(max_tiles, **i32),
        torch.empty(max_tiles, **i32),
        torch.empty(1, **i32),
    ]
    run_runner_sort_512(
        topk_ids_pad,
        local_offset,
        local_num,
        tile,
        *outs,
        early_release=early_release,
        expanded=expanded,
    )
    return outs


__all__ = [
    "CLUSTER_MAX_ROWS",
    "MAX_LOCAL",
    "NUM_EXPERTS",
    "TOP_K_ACTUAL",
    "TOP_K_PAD",
    "check_sort_inputs",
    "fused_sigmoid_logit_bias_router",
    "max_tiles_for",
    "pad_topk_to_12",
    "plan_sort",
    "run_runner_sort_512",
    "runner_sort_512",
    "runner_sort_512_ref",
]
if _HAS_CUTEDSL:
    __all__.append("RunnerSort512Kernel")
