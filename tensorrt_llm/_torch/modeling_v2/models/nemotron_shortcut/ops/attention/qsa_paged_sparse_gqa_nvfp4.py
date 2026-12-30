# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse GQA over an NVFP4 paged pool: attention over explicitly selected tokens."""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

# Approved exception (as for `qsa_paged_sparse_gqa`): QSA's sparse path has no torch.ops
# surface; its row-count PDL policy is reached as Python. The split-K buckets are this
# entry's own: an NVFP4 tile needs 16 tokens where the bf16 one takes 64.
from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import _qsa_pdl_enabled
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SM10X_ARCHS
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm._utils import get_sm_version

from ...kernels.attention._nvfp4_kv import _P_INV_SCALE, _P_SCALE, _load_halves
from ...kernels.attention._nvfp4_kv import _nvfp4_halves as _nvfp4_halves
from ...kernels.attention._sm107_mma import is_sm107
from ...kernels.attention.sparse_gqa_merge_nvfp4 import sparse_gqa_merge_cute, supports_cute_merge
from ...kernels.dense import act_quant

# Diagnostic A/B switches (default on; set "0" to compare SM107 split-K GQA and CuTe merge).
_SM107_SGQA_SPLITK = os.environ.get("TLLM_SHORTCUT_SM107_SGQA_SPLITK", "1") == "1"
_SM107_SGQA_V3 = os.environ.get("TLLM_SHORTCUT_SM107_SGQA_V3", "1") == "1"
_SM107_SGQA_V3_U32_NOEV = os.environ.get("TLLM_SHORTCUT_SM107_SGQA_V3_U32_NOEV", "1") == "1"
_SM107_SGQA_CUTE_MERGE = os.environ.get("TLLM_SHORTCUT_SM107_SGQA_CUTE_MERGE", "1") == "1"

#: Base-2 online softmax: scores are scaled by log2(e) once.
_LOG2_E = tl.constexpr(1.4426950408889634)
#: Values per e4m3 block scale, e2m1 values per byte, tokens per V scale group.
_SF_VEC = 16
_PER_BYTE = 2
_V_SF_QUAD = 4
#: e2m1 codes 0..7 -> magnitude; bit 3 is the sign.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

#: This checkpoint's geometry and the engine's QSA table. `global_k` / `global_v` are
#: `kv_scale_quant_orig[1]` / `[2]`; `slot_pages` role pages of one lifecycle slot hold
#: the call's planes, layer `layer`'s K and V among them (the trunk pool holds 24).
_CHECKPOINT = dict(
    q_heads=24,
    kv_heads=2,
    head_dim=256,
    tokens_per_block=32,
    compress_ratio=4,
    token_topk=2048,
    q_dtype=torch.bfloat16,
    # q is the first 24 heads of the packed [T, 24 + 2 + 2, 256] QKV buffer.
    q_layout="qkv_slice",
    request_dtype=torch.int32,
    # The engine's table: 260 pages per slot, -1 past each sequence.
    pages=260,
    global_k=1.0,
    global_v=1.0,
    slot_pages=2,
    layer=0,
)

#: The prefill kernel's (BLOCK_N, warps).
_PREFILL_TILE = (32, 2)

_SPLIT_K = ("splitk", "merge")
_SINGLE_SPLIT = ("splitk",)
_PREFILL = ("prefill",)


def _spec(**overrides) -> dict:
    """A cell spec: this checkpoint's geometry unless the cell says otherwise.

    `segments` is `(first position, rows)` per request, in row order; `prefill_pair` says whether `query_positions`
    / `compress_ratio` are passed, which the target does exactly when the step has a
    context request; `pool_pages` fixes the pool's page count (the requests then sit
    on its last pages); `capture` sweeps the decode site under a CUDA graph.
    """
    return {**_CHECKPOINT, **overrides}


def _decode(segments, launches=_SPLIT_K, **overrides) -> dict:
    base = dict(segments=segments, slots=32, prefill_pair=False, launches=launches)
    return _spec(**{**base, **overrides})


#: One dep4 rank's engine under `kv_nvfp4` (attention DP, so tp1's 24/2 x 256 geometry):
#: `max_batch_size` 32 a rank and `max_seq_len` 9216 give a `[32, 292]` table
#: (`ceil((9216 + 1) / 32)` rounded up to a multiple of 4); the trunk layout's 24 role pages
#: a slot, layer 11's planes the last of them.
_DEP4 = dict(pages=292, slots=32, slot_pages=24, layer=11)

#: The byte offset the dep4 cells' pools straddle: one page of layer 11's scale plane
#: advances 24 x 2 x 32 x 16 bytes, so from page 87382 on it lies past 2^31 bytes (the data
#: plane, 8x wider, from page 10923). A dep4 pool holds far more pages than either.
_OFFSET_EDGE = 2**31


#: One tp4 / tep4 rank's engine under `kv_nvfp4`: 6 q heads and one of the 2 KV heads,
#: `max_batch_size` 128 and MTP's `max_seq_len` 16384 give a `[128, 516]` table, the same trunk
#: layout. A page of layer 11's scale plane advances 24 x 1 x 32 x 16 bytes, so 2^31 bytes lies
#: at page 174763 (the data plane's at 21846).
_TP4 = dict(q_heads=6, kv_heads=1, pages=516, slots=128, slot_pages=24, layer=11)


def _tp4_context(segments, pool_pages) -> dict:
    """A context step of a tp4 / tep4 rank's kv_nvfp4 engine: the prefill pair, the prefill
    kernel, at 6 q heads a KV head."""
    return _decode(
        segments,
        launches=_PREFILL,
        prefill_pair=True,
        pool_pages=pool_pages,
        offset_edge=_OFFSET_EDGE,
        **_TP4,
    )


def _dep4_context(segments, pool_pages) -> dict:
    """A context step of dep4's kv_nvfp4 engine: the prefill pair, the prefill kernel."""
    return _decode(
        segments,
        launches=_PREFILL,
        prefill_pair=True,
        pool_pages=pool_pages,
        offset_edge=_OFFSET_EDGE,
        **_DEP4,
    )


@triton.jit
def _attend_tile(
    q_even,
    q_odd,
    running_max,
    running_sum,
    acc_even,
    acc_odd,
    columns,
    row,
    safe_request,
    valid_request,
    kv_head,
    score_scale,
    selected_tokens,
    selected_stride_row,
    block_table,
    block_table_stride_request,
    page_table_width,
    num_cache_pages,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_FP4_CVT: tl.constexpr,
):
    """One online-softmax step over the selected columns `columns` of `row`: the even and odd
    halves of K against q's, scores in the log2 domain, P rounded to f16 against V's halves."""
    GROUPS: tl.constexpr = HEAD_DIM // 16
    logical_tokens = tl.load(
        selected_tokens + row * selected_stride_row + columns, mask=columns < TOPK, other=-1
    )
    safe_tokens = tl.maximum(logical_tokens, 0)
    logical_pages = safe_tokens // TOKENS_PER_BLOCK
    tokens = safe_tokens % TOKENS_PER_BLOCK
    valid = (
        valid_request
        & (columns < TOPK)
        & (logical_tokens >= 0)
        & (logical_pages < page_table_width)
    )
    pages = tl.load(
        block_table
        + safe_request * block_table_stride_request
        + tl.minimum(logical_pages, page_table_width - 1),
        mask=valid,
        other=-1,
    ).to(tl.int64)
    valid &= (pages >= 0) & (pages < num_cache_pages)
    pages = tl.maximum(pages, 0)

    k_even, k_odd = _load_halves(
        k_cache,
        k_scale_cache + pages * ks_stride_page + kv_head * ks_stride_head + tokens * GROUPS,
        pages,
        kv_head,
        tokens,
        valid,
        k_stride_page,
        k_stride_head,
        k_stride_token,
        1,
        BLOCK_N,
        HEAD_DIM,
        HAS_FP4_CVT,
    )
    scores = tl.dot(q_even, tl.trans(k_even))
    scores = tl.dot(q_odd, tl.trans(k_odd), scores)
    scores = tl.where(valid[None, :], scores * score_scale, -float("inf"))
    next_max = tl.maximum(running_max, tl.max(scores, axis=1))
    # A fully padded tile keeps running_max == next_max == -inf; avoid exp2(-inf - -inf) = NaN.
    safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
    correction = tl.math.exp2(running_max - safe_max)
    probabilities = tl.where(valid[None, :], tl.math.exp2(scores - safe_max[:, None]), 0.0)

    v_even, v_odd = _load_halves(
        v_cache,
        v_scale_cache
        + pages * vs_stride_page
        + kv_head * vs_stride_head
        + (tokens // 4) * (4 * GROUPS)
        + tokens % 4,
        pages,
        kv_head,
        tokens,
        valid,
        v_stride_page,
        v_stride_head,
        v_stride_token,
        4,
        BLOCK_N,
        HEAD_DIM,
        HAS_FP4_CVT,
    )
    # Prescale softmax weights by 2^15 before FP16 cast to preserve small probabilities.
    weights = (probabilities * _P_SCALE).to(tl.float16)
    acc_even = tl.dot(weights, v_even, acc_even * correction[:, None])
    acc_odd = tl.dot(weights, v_odd, acc_odd * correction[:, None])
    running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
    return next_max, running_sum, acc_even, acc_odd


@triton.jit
def _nvfp4_sparse_gqa_prefill_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    selected_tokens,
    request_indices,
    query_positions,
    output,
    softmax_scale,
    num_cache_pages,
    num_requests,
    page_table_width,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride_request,
    selected_stride_row,
    output_stride_row,
    output_stride_head,
    GROUP_SIZE: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_FP4_CVT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # The global scales scale the scores and the normalized output, not each element.
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    HALF: tl.constexpr = HEAD_DIM // 2
    head_offsets = tl.arange(0, BLOCK_M)
    half_offsets = tl.arange(0, HALF)
    token_offsets = tl.arange(0, BLOCK_N)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_mask = (head_offsets < GROUP_SIZE)[:, None]
    # q's even and odd elements as f16, so both MMA operands are f16 (q is bf16 within
    # f16's range after its norm; an NVFP4 value times its scale is exact in f16).
    q_even_ptr = (
        q + row * q_stride_row + query_heads[:, None] * q_stride_head + 2 * half_offsets[None, :]
    )
    q_even = tl.load(q_even_ptr, mask=head_mask, other=0.0).to(tl.float16)
    q_odd = tl.load(q_even_ptr + 1, mask=head_mask, other=0.0).to(tl.float16)

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    acc_even = tl.zeros([BLOCK_M, HALF], tl.float32)
    acc_odd = tl.zeros([BLOCK_M, HALF], tl.float32)
    visible_tokens = tl.load(query_positions + row).to(tl.int64) + 1
    selected_blocks = tl.minimum(visible_tokens // COMPRESS_RATIO, BLOCK_TOPK)
    valid_tokens = selected_blocks * COMPRESS_RATIO + visible_tokens % COMPRESS_RATIO
    valid_tiles = tl.cdiv(tl.minimum(valid_tokens, TOPK), BLOCK_N)
    for tile in tl.range(0, valid_tiles, num_stages=2):
        columns = tile * BLOCK_N + token_offsets
        running_max, running_sum, acc_even, acc_odd = _attend_tile(
            q_even,
            q_odd,
            running_max,
            running_sum,
            acc_even,
            acc_odd,
            columns,
            row,
            safe_request,
            valid_request,
            kv_head,
            score_scale,
            selected_tokens,
            selected_stride_row,
            block_table,
            block_table_stride_request,
            page_table_width,
            num_cache_pages,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            k_stride_page,
            k_stride_head,
            k_stride_token,
            v_stride_page,
            v_stride_head,
            v_stride_token,
            ks_stride_page,
            ks_stride_head,
            vs_stride_page,
            vs_stride_head,
            TOKENS_PER_BLOCK,
            TOPK,
            BLOCK_N,
            HEAD_DIM,
            HAS_FP4_CVT,
        )

    denominator = tl.maximum(running_sum[:, None], 1.0e-20)
    has_values = running_sum[:, None] > 0
    out_scale = v_global * _P_INV_SCALE
    out_ptr = (
        output
        + row * output_stride_row
        + query_heads[:, None] * output_stride_head
        + 2 * half_offsets[None, :]
    )
    tl.store(out_ptr, tl.where(has_values, acc_even / denominator, 0.0) * out_scale, mask=head_mask)
    tl.store(
        out_ptr + 1,
        tl.where(has_values, acc_odd / denominator, 0.0) * out_scale,
        mask=head_mask,
    )


@triton.jit
def _nvfp4_sparse_gqa_splitk_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    selected_tokens,
    request_indices,
    partial_output,
    partial_lse,
    output,
    fp8_out,
    fp8_scale,
    softmax_scale,
    num_rows,
    num_cache_pages,
    num_requests,
    page_table_width,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride_request,
    selected_stride_row,
    output_stride_row,
    output_stride_head,
    GROUP_SIZE: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
    HAS_FP4_CVT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    # The global scales scale the scores and the normalized output, not each element.
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    HALF: tl.constexpr = HEAD_DIM // 2
    head_offsets = tl.arange(0, BLOCK_M)
    half_offsets = tl.arange(0, HALF)
    token_offsets = tl.arange(0, BLOCK_N)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_mask = (head_offsets < GROUP_SIZE)[:, None]
    # q's even and odd elements as f16, so both MMA operands are f16 (q is bf16 within
    # f16's range after its norm; an NVFP4 value times its scale is exact in f16).
    q_even_ptr = (
        q + row * q_stride_row + query_heads[:, None] * q_stride_head + 2 * half_offsets[None, :]
    )
    q_even = tl.load(q_even_ptr, mask=head_mask, other=0.0).to(tl.float16)
    q_odd = tl.load(q_even_ptr + 1, mask=head_mask, other=0.0).to(tl.float16)

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    acc_even = tl.zeros([BLOCK_M, HALF], tl.float32)
    acc_odd = tl.zeros([BLOCK_M, HALF], tl.float32)
    split_tile_start = split * NUM_TILES // NUM_SPLITS
    split_tile_end = (split + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + token_offsets
        running_max, running_sum, acc_even, acc_odd = _attend_tile(
            q_even,
            q_odd,
            running_max,
            running_sum,
            acc_even,
            acc_odd,
            columns,
            row,
            safe_request,
            valid_request,
            kv_head,
            score_scale,
            selected_tokens,
            selected_stride_row,
            block_table,
            block_table_stride_request,
            page_table_width,
            num_cache_pages,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            k_stride_page,
            k_stride_head,
            k_stride_token,
            v_stride_page,
            v_stride_head,
            v_stride_token,
            ks_stride_page,
            ks_stride_head,
            vs_stride_page,
            vs_stride_head,
            TOKENS_PER_BLOCK,
            TOPK,
            BLOCK_N,
            HEAD_DIM,
            HAS_FP4_CVT,
        )

    has_values = running_sum > 0
    denominator = tl.maximum(running_sum[:, None], 1.0e-20)
    out_scale = v_global * _P_INV_SCALE
    even = tl.where(has_values[:, None], acc_even / denominator, 0.0) * out_scale
    odd = tl.where(has_values[:, None], acc_odd / denominator, 0.0) * out_scale
    if NUM_SPLITS == 1:
        out_ptr = (
            output
            + row * output_stride_row
            + query_heads[:, None] * output_stride_head
            + 2 * half_offsets[None, :]
        )
    else:
        out_ptr = (
            partial_output
            + ((split * num_rows + row) * NUM_QUERY_HEADS + query_heads[:, None]) * HEAD_DIM
            + 2 * half_offsets[None, :]
        )
        partial_lse_values = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_lse + (split * num_rows + row) * NUM_QUERY_HEADS + query_heads,
            partial_lse_values,
            mask=head_offsets < GROUP_SIZE,
        )
    tl.store(out_ptr, even, mask=head_mask)
    tl.store(out_ptr + 1, odd, mask=head_mask)
    if NUM_SPLITS == 1 and QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale))
        fp8_ptr = (
            fp8_out
            + row * output_stride_row
            + query_heads[:, None] * output_stride_head
            + 2 * half_offsets[None, :]
        )
        q_even = tl.clamp(even.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0).to(
            tl.float8e4nv
        )
        q_odd = tl.clamp(odd.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0).to(
            tl.float8e4nv
        )
        tl.store(fp8_ptr, q_even.to(tl.uint8, bitcast=True), mask=head_mask)
        tl.store(fp8_ptr + 1, q_odd.to(tl.uint8, bitcast=True), mask=head_mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _nvfp4_merge_splitk_kernel(
    partial_output,
    partial_lse,
    output,
    fp8_out,
    fp8_scale,
    num_rows,
    output_stride_row,
    output_stride_head,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    max_lse = tl.max(lse, axis=0)
    has_values = max_lse > -float("inf")
    weights = tl.math.exp2(tl.where(split_mask & has_values, lse - max_lse, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    partials = tl.load(
        partial_output
        + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    num_sum = tl.sum(partials * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, num_sum / denominator, 0.0)
    flt_max = 3.4028234663852886e38
    if denominator > 0.0:
        if tl.max(tl.where(tl.abs(num_sum) <= flt_max, 0, 1), axis=0) != 0:
            p_re = tl.load(
                partial_output
                + ((split_offsets[:, None] * num_rows + row) * NUM_QUERY_HEADS + head) * HEAD_DIM
                + dim_offsets[None, :],
                mask=split_mask[:, None],
                other=0.0,
            )
            w64 = weights.to(tl.float64)
            d64 = tl.sum(w64, axis=0)
            p64 = tl.where((weights > 0.0)[:, None], p_re.to(tl.float64), 0.0)
            q64 = (
                (tl.sum(p64 * w64[:, None], axis=0) / d64)
                .to(output.dtype.element_ty)
                .to(tl.float32)
            )
            merged = tl.where(~(tl.abs(num_sum) <= flt_max), q64, merged)
    out_off = row * output_stride_row + head * output_stride_head + dim_offsets
    tl.store(output + out_off, merged)
    if QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale))
        q_val = tl.clamp(merged.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0).to(
            tl.float8e4nv
        )
        tl.store(fp8_out + out_off, q_val.to(tl.uint8, bitcast=True))


def _splitk_launch_config(
    rows: int, num_kv_heads: int, selected_width: int
) -> tuple[int, int, int]:
    """Select (BLOCK_N, splits, warps) from programs = rows x Hkv and selected width."""
    base_programs = rows * num_kv_heads
    if base_programs <= 4:
        block_n, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 16:
        block_n, target_splits, num_warps = 32, 16, 4
    elif base_programs <= 32:
        block_n, target_splits, num_warps = 32, 8, 4
    elif base_programs <= 128:
        block_n, target_splits, num_warps = 32, 4, 4
    elif base_programs <= 256:
        block_n, target_splits, num_warps = 64, 4, 4
    else:
        block_n, target_splits, num_warps = 128, 1, 4
    if selected_width <= 32:
        block_n = min(block_n, 32)
    elif selected_width <= 64:
        block_n = min(block_n, 64)
    num_tiles = triton.cdiv(selected_width, block_n)
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    return block_n, min(max_useful_splits, target_splits), num_warps


@triton.jit
def _e4m3_u8_to_f16(s_u8):
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b16 lo, hi;
        mov.b32 {lo, hi}, $2;
        cvt.rn.f16x2.e4m3x2 $0, lo;
        cvt.rn.f16x2.e4m3x2 $1, hi;
        }
        """,
        constraints="=r,=r,r",
        args=[s_u8],
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _nvfp4_halves_exact(packed, s_f16):
    even_raw, odd_raw = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 p0, p1, p2, p3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 p0, b0;
        cvt.rn.f16x2.e2m1x2 p1, b1;
        cvt.rn.f16x2.e2m1x2 p2, b2;
        cvt.rn.f16x2.e2m1x2 p3, b3;
        prmt.b32 $0, p0, p1, 0x5410;
        prmt.b32 $1, p2, p3, 0x5410;
        prmt.b32 $2, p0, p1, 0x7632;
        prmt.b32 $3, p2, p3, 0x7632;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )
    return even_raw * s_f16, odd_raw * s_f16


@triton.jit
def _nvfp4_sparse_gqa_prefill_v3_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    selected_tokens,
    request_indices,
    query_positions,
    output,
    softmax_scale,
    num_cache_pages,
    num_requests,
    page_table_width,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride_request,
    selected_stride_row,
    output_stride_row,
    output_stride_head,
    GROUP_SIZE: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
    U32_VSCALE: tl.constexpr,
    EVICT_KV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    QTR: tl.constexpr = HEAD_DIM // 4
    GROUPS: tl.constexpr = HEAD_DIM // 16
    HGROUPS: tl.constexpr = GROUPS // 2
    head_offsets = tl.arange(0, BLOCK_M)
    qtr_offsets = tl.arange(0, QTR)
    hg_offsets = tl.arange(0, HGROUPS)
    token_offsets = tl.arange(0, BLOCK_N)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_mask = (head_offsets < GROUP_SIZE)[:, None]

    q_base = q + row * q_stride_row + query_heads[:, None] * q_stride_head
    q0e = tl.load(q_base + 2 * qtr_offsets[None, :], mask=head_mask, other=0.0).to(tl.float16)
    q0o = tl.load(q_base + 2 * qtr_offsets[None, :] + 1, mask=head_mask, other=0.0).to(tl.float16)
    q1e = tl.load(q_base + 2 * (QTR + qtr_offsets[None, :]), mask=head_mask, other=0.0).to(
        tl.float16
    )
    q1o = tl.load(q_base + 2 * (QTR + qtr_offsets[None, :]) + 1, mask=head_mask, other=0.0).to(
        tl.float16
    )

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    acc0e = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc0o = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc1e = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc1o = tl.zeros([BLOCK_M, QTR], tl.float32)

    visible_tokens = tl.load(query_positions + row).to(tl.int64) + 1
    selected_blocks = tl.minimum(visible_tokens // COMPRESS_RATIO, BLOCK_TOPK)
    valid_tokens = selected_blocks * COMPRESS_RATIO + visible_tokens % COMPRESS_RATIO
    valid_tiles = tl.cdiv(tl.minimum(valid_tokens, TOPK), BLOCK_N)

    for tile in tl.range(0, valid_tiles, num_stages=LOOP_STAGES):
        columns = tile * BLOCK_N + token_offsets
        in_bounds = columns < TOPK
        raw_positions = tl.load(
            selected_tokens + row * selected_stride_row + columns, mask=in_bounds, other=-1
        )
        valid_pos = valid_request & in_bounds & (raw_positions >= 0)
        safe_pos = tl.maximum(raw_positions, 0)
        logical_pages = safe_pos // TOKENS_PER_BLOCK
        token_in_page = safe_pos % TOKENS_PER_BLOCK
        valid_page = valid_pos & (logical_pages < page_table_width)
        safe_lpage = tl.minimum(logical_pages, page_table_width - 1)
        phys_pages = tl.load(
            block_table + safe_request * block_table_stride_request + safe_lpage,
            mask=valid_page,
            other=-1,
        )
        valid_tok = valid_page & (phys_pages >= 0) & (phys_pages < num_cache_pages)
        safe_ppage = tl.minimum(tl.maximum(phys_pages, 0), num_cache_pages - 1).to(tl.int64)
        t64 = token_in_page.to(tl.int64)
        kv_mask = valid_tok[:, None]

        k_row_base = (
            k_cache
            + safe_ppage[:, None] * k_stride_page
            + kv_head * k_stride_head
            + t64[:, None] * k_stride_token
        )
        ks_row_base = (
            k_scale_cache
            + safe_ppage[:, None] * ks_stride_page
            + kv_head * ks_stride_head
            + t64[:, None] * GROUPS
        )
        if EVICT_KV:
            k0_p = tl.load(
                k_row_base + qtr_offsets[None, :],
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
            k0_su8 = tl.load(
                ks_row_base + hg_offsets[None, :],
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
        else:
            k0_p = tl.load(k_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
            k0_su8 = tl.load(ks_row_base + hg_offsets[None, :], mask=kv_mask, other=0)
        k0_sf = tl.reshape(
            tl.broadcast_to(
                tl.reshape(_e4m3_u8_to_f16(k0_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]
            ),
            [BLOCK_N, QTR],
        )
        k0e, k0o = _nvfp4_halves_exact(k0_p, k0_sf)
        scores = tl.dot(q0e, tl.trans(k0e))

        if EVICT_KV:
            k1_p = tl.load(
                k_row_base + (QTR + qtr_offsets[None, :]),
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
            k1_su8 = tl.load(
                ks_row_base + (HGROUPS + hg_offsets[None, :]),
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
        else:
            k1_p = tl.load(k_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
            k1_su8 = tl.load(ks_row_base + (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0)
        k1_sf = tl.reshape(
            tl.broadcast_to(
                tl.reshape(_e4m3_u8_to_f16(k1_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]
            ),
            [BLOCK_N, QTR],
        )
        k1e, k1o = _nvfp4_halves_exact(k1_p, k1_sf)
        scores = tl.dot(q1e, tl.trans(k1e), scores)
        scores = tl.dot(q0o, tl.trans(k0o), scores)
        scores = tl.dot(q1o, tl.trans(k1o), scores)

        scores = tl.where(valid_tok[None, :], scores * score_scale, -float("inf"))
        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        has_new = new_max > -float("inf")
        safe_new_max = tl.where(has_new, new_max, 0.0)
        rescale = tl.where(
            running_max > -float("inf"), tl.math.exp2(running_max - safe_new_max), 0.0
        )
        weights = tl.where(
            valid_tok[None, :] & has_new[:, None],
            tl.math.exp2(scores - safe_new_max[:, None]),
            0.0,
        )
        running_sum = running_sum * rescale + tl.sum(weights, axis=1)
        acc0e = acc0e * rescale[:, None]
        acc0o = acc0o * rescale[:, None]
        acc1e = acc1e * rescale[:, None]
        acc1o = acc1o * rescale[:, None]
        running_max = new_max
        p_f16 = (weights * _P_SCALE).to(tl.float16)

        v_row_base = (
            v_cache
            + safe_ppage[:, None] * v_stride_page
            + kv_head * v_stride_head
            + t64[:, None] * v_stride_token
        )
        if U32_VSCALE:
            vs_u32_ptr = v_scale_cache.to(tl.pointer_type(tl.int32))
            vs_u32_base = (
                vs_u32_ptr
                + safe_ppage[:, None] * (vs_stride_page // 4)
                + kv_head * (vs_stride_head // 4)
                + (t64 // 4)[:, None] * GROUPS
            )
            v_shift = (((t64 & 3) * 8).to(tl.int32))[:, None]
            if EVICT_KV:
                v0_p = tl.load(
                    v_row_base + qtr_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v0_q = tl.load(
                    vs_u32_base + hg_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v0_p = tl.load(v_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
                v0_q = tl.load(vs_u32_base + hg_offsets[None, :], mask=kv_mask, other=0)
            v0_su8 = ((v0_q >> v_shift) & 0xFF).to(tl.uint8)
            v0_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v0_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v0e, v0o = _nvfp4_halves_exact(v0_p, v0_sf)
            acc0e = tl.dot(p_f16, v0e, acc0e)
            acc0o = tl.dot(p_f16, v0o, acc0o)

            if EVICT_KV:
                v1_p = tl.load(
                    v_row_base + (QTR + qtr_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v1_q = tl.load(
                    vs_u32_base + (HGROUPS + hg_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v1_p = tl.load(v_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
                v1_q = tl.load(vs_u32_base + (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0)
            v1_su8 = ((v1_q >> v_shift) & 0xFF).to(tl.uint8)
            v1_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v1_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v1e, v1o = _nvfp4_halves_exact(v1_p, v1_sf)
            acc1e = tl.dot(p_f16, v1e, acc1e)
            acc1o = tl.dot(p_f16, v1o, acc1o)
        else:
            vs_row_base = (
                v_scale_cache
                + safe_ppage[:, None] * vs_stride_page
                + kv_head * vs_stride_head
                + ((t64 // 4) * (4 * GROUPS) + (t64 % 4))[:, None]
            )
            if EVICT_KV:
                v0_p = tl.load(
                    v_row_base + qtr_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v0_su8 = tl.load(
                    vs_row_base + 4 * hg_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v0_p = tl.load(v_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
                v0_su8 = tl.load(vs_row_base + 4 * hg_offsets[None, :], mask=kv_mask, other=0)
            v0_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v0_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v0e, v0o = _nvfp4_halves_exact(v0_p, v0_sf)
            acc0e = tl.dot(p_f16, v0e, acc0e)
            acc0o = tl.dot(p_f16, v0o, acc0o)

            if EVICT_KV:
                v1_p = tl.load(
                    v_row_base + (QTR + qtr_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v1_su8 = tl.load(
                    vs_row_base + 4 * (HGROUPS + hg_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v1_p = tl.load(v_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
                v1_su8 = tl.load(
                    vs_row_base + 4 * (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0
                )
            v1_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v1_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v1e, v1o = _nvfp4_halves_exact(v1_p, v1_sf)
            acc1e = tl.dot(p_f16, v1e, acc1e)
            acc1o = tl.dot(p_f16, v1o, acc1o)

    has_values = running_sum > 0
    inv_1d = tl.where(has_values, (v_global * _P_INV_SCALE) / running_sum, 0.0)
    if (
        tl.max(
            tl.where(has_values & (v_global != 0.0) & (tl.abs(inv_1d) < 1.175494351e-38), 1, 0),
            axis=0,
        )
        != 0
    ):
        f64_inv = tl.where(
            has_values,
            (v_global.to(tl.float64) * _P_INV_SCALE)
            / tl.maximum(running_sum.to(tl.float64), 1.0e-300),
            0.0,
        )[:, None]
        e0 = (acc0e.to(tl.float64) * f64_inv).to(tl.float32)
        o0 = (acc0o.to(tl.float64) * f64_inv).to(tl.float32)
        e1 = (acc1e.to(tl.float64) * f64_inv).to(tl.float32)
        o1 = (acc1o.to(tl.float64) * f64_inv).to(tl.float32)
    else:
        inv_denom = inv_1d[:, None]
        e0 = acc0e * inv_denom
        o0 = acc0o * inv_denom
        e1 = acc1e * inv_denom
        o1 = acc1o * inv_denom
    out_base = output + row * output_stride_row + query_heads[:, None] * output_stride_head
    tl.store(out_base + 2 * qtr_offsets[None, :], e0, mask=head_mask)
    tl.store(out_base + 2 * qtr_offsets[None, :] + 1, o0, mask=head_mask)
    tl.store(out_base + 2 * (QTR + qtr_offsets[None, :]), e1, mask=head_mask)
    tl.store(out_base + 2 * (QTR + qtr_offsets[None, :]) + 1, o1, mask=head_mask)


@triton.jit
def _nvfp4_sparse_gqa_splitk_v3_kernel(
    q,
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    selected_tokens,
    request_indices,
    partial_output,
    partial_lse,
    output,
    fp8_out,
    fp8_scale,
    softmax_scale,
    num_rows,
    num_cache_pages,
    num_requests,
    page_table_width,
    q_stride_row,
    q_stride_head,
    k_stride_page,
    k_stride_head,
    k_stride_token,
    v_stride_page,
    v_stride_head,
    v_stride_token,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    block_table_stride_request,
    selected_stride_row,
    output_stride_row,
    output_stride_head,
    GROUP_SIZE: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
    U32_VSCALE: tl.constexpr,
    EVICT_KV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    request = tl.load(request_indices + row).to(tl.int64)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    score_scale = softmax_scale * _LOG2_E * tl.load(kv_scale_quant_orig + 1)
    v_global = tl.load(kv_scale_quant_orig + 2)

    QTR: tl.constexpr = HEAD_DIM // 4
    GROUPS: tl.constexpr = HEAD_DIM // 16
    HGROUPS: tl.constexpr = GROUPS // 2
    head_offsets = tl.arange(0, BLOCK_M)
    qtr_offsets = tl.arange(0, QTR)
    hg_offsets = tl.arange(0, HGROUPS)
    token_offsets = tl.arange(0, BLOCK_N)
    query_heads = kv_head * GROUP_SIZE + head_offsets
    head_mask = (head_offsets < GROUP_SIZE)[:, None]

    q_base = q + row * q_stride_row + query_heads[:, None] * q_stride_head
    q0e = tl.load(q_base + 2 * qtr_offsets[None, :], mask=head_mask, other=0.0).to(tl.float16)
    q0o = tl.load(q_base + 2 * qtr_offsets[None, :] + 1, mask=head_mask, other=0.0).to(tl.float16)
    q1e = tl.load(q_base + 2 * (QTR + qtr_offsets[None, :]), mask=head_mask, other=0.0).to(
        tl.float16
    )
    q1o = tl.load(q_base + 2 * (QTR + qtr_offsets[None, :]) + 1, mask=head_mask, other=0.0).to(
        tl.float16
    )

    running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_M], tl.float32)
    acc0e = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc0o = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc1e = tl.zeros([BLOCK_M, QTR], tl.float32)
    acc1o = tl.zeros([BLOCK_M, QTR], tl.float32)

    split_tile_start = split * NUM_TILES // NUM_SPLITS
    split_tile_end = (split + 1) * NUM_TILES // NUM_SPLITS
    for tile in tl.range(split_tile_start, split_tile_end, num_stages=LOOP_STAGES):
        columns = tile * BLOCK_N + token_offsets
        in_bounds = columns < TOPK
        raw_positions = tl.load(
            selected_tokens + row * selected_stride_row + columns, mask=in_bounds, other=-1
        )
        valid_pos = valid_request & in_bounds & (raw_positions >= 0)
        safe_pos = tl.maximum(raw_positions, 0)
        logical_pages = safe_pos // TOKENS_PER_BLOCK
        token_in_page = safe_pos % TOKENS_PER_BLOCK
        valid_page = valid_pos & (logical_pages < page_table_width)
        safe_lpage = tl.minimum(logical_pages, page_table_width - 1)
        phys_pages = tl.load(
            block_table + safe_request * block_table_stride_request + safe_lpage,
            mask=valid_page,
            other=-1,
        )
        valid_tok = valid_page & (phys_pages >= 0) & (phys_pages < num_cache_pages)
        safe_ppage = tl.minimum(tl.maximum(phys_pages, 0), num_cache_pages - 1).to(tl.int64)
        t64 = token_in_page.to(tl.int64)
        kv_mask = valid_tok[:, None]

        k_row_base = (
            k_cache
            + safe_ppage[:, None] * k_stride_page
            + kv_head * k_stride_head
            + t64[:, None] * k_stride_token
        )
        ks_row_base = (
            k_scale_cache
            + safe_ppage[:, None] * ks_stride_page
            + kv_head * ks_stride_head
            + t64[:, None] * GROUPS
        )
        if EVICT_KV:
            k0_p = tl.load(
                k_row_base + qtr_offsets[None, :],
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
            k0_su8 = tl.load(
                ks_row_base + hg_offsets[None, :],
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
        else:
            k0_p = tl.load(k_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
            k0_su8 = tl.load(ks_row_base + hg_offsets[None, :], mask=kv_mask, other=0)
        k0_sf = tl.reshape(
            tl.broadcast_to(
                tl.reshape(_e4m3_u8_to_f16(k0_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]
            ),
            [BLOCK_N, QTR],
        )
        k0e, k0o = _nvfp4_halves_exact(k0_p, k0_sf)
        scores = tl.dot(q0e, tl.trans(k0e))

        if EVICT_KV:
            k1_p = tl.load(
                k_row_base + (QTR + qtr_offsets[None, :]),
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
            k1_su8 = tl.load(
                ks_row_base + (HGROUPS + hg_offsets[None, :]),
                mask=kv_mask,
                other=0,
                eviction_policy="evict_first",
            )
        else:
            k1_p = tl.load(k_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
            k1_su8 = tl.load(ks_row_base + (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0)
        k1_sf = tl.reshape(
            tl.broadcast_to(
                tl.reshape(_e4m3_u8_to_f16(k1_su8), [BLOCK_N, HGROUPS, 1]), [BLOCK_N, HGROUPS, 8]
            ),
            [BLOCK_N, QTR],
        )
        k1e, k1o = _nvfp4_halves_exact(k1_p, k1_sf)
        scores = tl.dot(q1e, tl.trans(k1e), scores)
        scores = tl.dot(q0o, tl.trans(k0o), scores)
        scores = tl.dot(q1o, tl.trans(k1o), scores)

        scores = tl.where(valid_tok[None, :], scores * score_scale, -float("inf"))
        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        has_new = new_max > -float("inf")
        safe_new_max = tl.where(has_new, new_max, 0.0)
        rescale = tl.where(
            running_max > -float("inf"), tl.math.exp2(running_max - safe_new_max), 0.0
        )
        weights = tl.where(
            valid_tok[None, :] & has_new[:, None],
            tl.math.exp2(scores - safe_new_max[:, None]),
            0.0,
        )
        running_sum = running_sum * rescale + tl.sum(weights, axis=1)
        acc0e = acc0e * rescale[:, None]
        acc0o = acc0o * rescale[:, None]
        acc1e = acc1e * rescale[:, None]
        acc1o = acc1o * rescale[:, None]
        running_max = new_max
        p_f16 = (weights * _P_SCALE).to(tl.float16)

        v_row_base = (
            v_cache
            + safe_ppage[:, None] * v_stride_page
            + kv_head * v_stride_head
            + t64[:, None] * v_stride_token
        )
        if U32_VSCALE:
            vs_u32_ptr = v_scale_cache.to(tl.pointer_type(tl.int32))
            vs_u32_base = (
                vs_u32_ptr
                + safe_ppage[:, None] * (vs_stride_page // 4)
                + kv_head * (vs_stride_head // 4)
                + (t64 // 4)[:, None] * GROUPS
            )
            v_shift = (((t64 & 3) * 8).to(tl.int32))[:, None]
            if EVICT_KV:
                v0_p = tl.load(
                    v_row_base + qtr_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v0_q = tl.load(
                    vs_u32_base + hg_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v0_p = tl.load(v_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
                v0_q = tl.load(vs_u32_base + hg_offsets[None, :], mask=kv_mask, other=0)
            v0_su8 = ((v0_q >> v_shift) & 0xFF).to(tl.uint8)
            v0_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v0_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v0e, v0o = _nvfp4_halves_exact(v0_p, v0_sf)
            acc0e = tl.dot(p_f16, v0e, acc0e)
            acc0o = tl.dot(p_f16, v0o, acc0o)

            if EVICT_KV:
                v1_p = tl.load(
                    v_row_base + (QTR + qtr_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v1_q = tl.load(
                    vs_u32_base + (HGROUPS + hg_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v1_p = tl.load(v_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
                v1_q = tl.load(vs_u32_base + (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0)
            v1_su8 = ((v1_q >> v_shift) & 0xFF).to(tl.uint8)
            v1_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v1_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v1e, v1o = _nvfp4_halves_exact(v1_p, v1_sf)
            acc1e = tl.dot(p_f16, v1e, acc1e)
            acc1o = tl.dot(p_f16, v1o, acc1o)
        else:
            vs_row_base = (
                v_scale_cache
                + safe_ppage[:, None] * vs_stride_page
                + kv_head * vs_stride_head
                + ((t64 // 4) * (4 * GROUPS) + (t64 % 4))[:, None]
            )
            if EVICT_KV:
                v0_p = tl.load(
                    v_row_base + qtr_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v0_su8 = tl.load(
                    vs_row_base + 4 * hg_offsets[None, :],
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v0_p = tl.load(v_row_base + qtr_offsets[None, :], mask=kv_mask, other=0)
                v0_su8 = tl.load(vs_row_base + 4 * hg_offsets[None, :], mask=kv_mask, other=0)
            v0_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v0_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v0e, v0o = _nvfp4_halves_exact(v0_p, v0_sf)
            acc0e = tl.dot(p_f16, v0e, acc0e)
            acc0o = tl.dot(p_f16, v0o, acc0o)

            if EVICT_KV:
                v1_p = tl.load(
                    v_row_base + (QTR + qtr_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                v1_su8 = tl.load(
                    vs_row_base + 4 * (HGROUPS + hg_offsets[None, :]),
                    mask=kv_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                v1_p = tl.load(v_row_base + (QTR + qtr_offsets[None, :]), mask=kv_mask, other=0)
                v1_su8 = tl.load(
                    vs_row_base + 4 * (HGROUPS + hg_offsets[None, :]), mask=kv_mask, other=0
                )
            v1_sf = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(_e4m3_u8_to_f16(v1_su8), [BLOCK_N, HGROUPS, 1]),
                    [BLOCK_N, HGROUPS, 8],
                ),
                [BLOCK_N, QTR],
            )
            v1e, v1o = _nvfp4_halves_exact(v1_p, v1_sf)
            acc1e = tl.dot(p_f16, v1e, acc1e)
            acc1o = tl.dot(p_f16, v1o, acc1o)

    has_values = running_sum > 0
    inv_1d = tl.where(has_values, (v_global * _P_INV_SCALE) / running_sum, 0.0)
    if (
        tl.max(
            tl.where(has_values & (v_global != 0.0) & (tl.abs(inv_1d) < 1.175494351e-38), 1, 0),
            axis=0,
        )
        != 0
    ):
        f64_inv = tl.where(
            has_values,
            (v_global.to(tl.float64) * _P_INV_SCALE)
            / tl.maximum(running_sum.to(tl.float64), 1.0e-300),
            0.0,
        )[:, None]
        e0 = (acc0e.to(tl.float64) * f64_inv).to(tl.float32)
        o0 = (acc0o.to(tl.float64) * f64_inv).to(tl.float32)
        e1 = (acc1e.to(tl.float64) * f64_inv).to(tl.float32)
        o1 = (acc1o.to(tl.float64) * f64_inv).to(tl.float32)
    else:
        inv_denom = inv_1d[:, None]
        e0 = acc0e * inv_denom
        o0 = acc0o * inv_denom
        e1 = acc1e * inv_denom
        o1 = acc1o * inv_denom
    if NUM_SPLITS == 1:
        out_base = output + row * output_stride_row + query_heads[:, None] * output_stride_head
    else:
        lse_off = (split * num_rows + row) * NUM_QUERY_HEADS + query_heads
        lse = tl.where(
            has_values,
            running_max + tl.math.log2(tl.maximum(running_sum, 1.0e-20)),
            -float("inf"),
        )
        tl.store(partial_lse + lse_off, lse, mask=head_offsets < GROUP_SIZE)
        out_base = partial_output + lse_off[:, None] * HEAD_DIM
    tl.store(out_base + 2 * qtr_offsets[None, :], e0, mask=head_mask)
    tl.store(out_base + 2 * qtr_offsets[None, :] + 1, o0, mask=head_mask)
    tl.store(out_base + 2 * (QTR + qtr_offsets[None, :]), e1, mask=head_mask)
    tl.store(out_base + 2 * (QTR + qtr_offsets[None, :]) + 1, o1, mask=head_mask)
    if NUM_SPLITS == 1 and QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale))
        fp8_base = fp8_out + row * output_stride_row + query_heads[:, None] * output_stride_head
        tl.store(
            fp8_base + 2 * qtr_offsets[None, :],
            tl.clamp(e0.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True),
            mask=head_mask,
        )
        tl.store(
            fp8_base + 2 * qtr_offsets[None, :] + 1,
            tl.clamp(o0.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True),
            mask=head_mask,
        )
        tl.store(
            fp8_base + 2 * (QTR + qtr_offsets[None, :]),
            tl.clamp(e1.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True),
            mask=head_mask,
        )
        tl.store(
            fp8_base + 2 * (QTR + qtr_offsets[None, :]) + 1,
            tl.clamp(o1.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True),
            mask=head_mask,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _nvfp4_merge_mh4_kernel(
    partial_output,
    partial_lse,
    output,
    fp8_out,
    fp8_scale,
    num_rows,
    output_stride_row,
    output_stride_head,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head_grp = tl.program_id(1)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    h_offs = head_grp * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    h_mask = h_offs < NUM_QUERY_HEADS
    s_offs = tl.arange(0, BLOCK_SPLITS)
    s_mask = s_offs < NUM_SPLITS
    d_offs = tl.arange(0, HEAD_DIM)
    lse = tl.load(
        partial_lse + (s_offs[:, None] * num_rows + row) * NUM_QUERY_HEADS + h_offs[None, :],
        mask=s_mask[:, None] & h_mask[None, :],
        other=-float("inf"),
    )
    max_lse = tl.max(lse, axis=0)
    has_val = max_lse > -float("inf")
    w = tl.math.exp2(
        tl.where(s_mask[:, None] & has_val[None, :], lse - max_lse[None, :], -float("inf"))
    )
    denom = tl.sum(w, axis=0)
    acc = tl.zeros((HEADS_PER_CTA, HEAD_DIM), tl.float32)
    for sp in tl.static_range(0, NUM_SPLITS):
        w_sp = tl.load(
            partial_lse + (sp * num_rows + row) * NUM_QUERY_HEADS + h_offs,
            mask=h_mask,
            other=-float("inf"),
        )
        w_sp = tl.where(has_val, tl.math.exp2(w_sp - max_lse), 0.0)
        p_sp = tl.load(
            partial_output
            + ((sp * num_rows + row) * NUM_QUERY_HEADS + h_offs[:, None]) * HEAD_DIM
            + d_offs[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        acc += p_sp * w_sp[:, None]
    merged = tl.where(denom[:, None] > 0, acc / tl.maximum(denom[:, None], 1.0e-20), 0.0)
    flt_max = 3.4028234663852886e38
    if tl.max(tl.where((denom[:, None] > 0) & ~(tl.abs(acc) <= flt_max), 1, 0)) != 0:
        acc64 = tl.zeros((HEADS_PER_CTA, HEAD_DIM), tl.float64)
        den64 = tl.zeros((HEADS_PER_CTA,), tl.float64)
        for sp in tl.static_range(0, NUM_SPLITS):
            w_sp = tl.load(
                partial_lse + (sp * num_rows + row) * NUM_QUERY_HEADS + h_offs,
                mask=h_mask,
                other=-float("inf"),
            )
            w_sp = tl.where(has_val, tl.math.exp2(w_sp - max_lse), 0.0)
            p_sp = tl.load(
                partial_output
                + ((sp * num_rows + row) * NUM_QUERY_HEADS + h_offs[:, None]) * HEAD_DIM
                + d_offs[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            w64 = w_sp.to(tl.float64)
            den64 += w64
            acc64 += tl.where(w_sp[:, None] > 0.0, p_sp.to(tl.float64), 0.0) * w64[:, None]
        q64 = (
            (acc64 / tl.maximum(den64[:, None], 1.0e-300))
            .to(output.dtype.element_ty)
            .to(tl.float32)
        )
        merged = tl.where((denom[:, None] > 0) & ~(tl.abs(acc) <= flt_max), q64, merged)
    out_off = row * output_stride_row + h_offs[:, None] * output_stride_head + d_offs[None, :]
    tl.store(output + out_off, merged, mask=h_mask[:, None])
    if QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(fp8_scale))
        q_val = tl.clamp(merged.to(tl.bfloat16).to(tl.float32) * inv_s, -448.0, 448.0).to(
            tl.float8e4nv
        )
        tl.store(fp8_out + out_off, q_val.to(tl.uint8, bitcast=True), mask=h_mask[:, None])


def _splitk_launch_config_sm107(
    rows: int, num_kv_heads: int, selected_width: int, group_size: int, *, use_v3: bool = False
) -> tuple[int, int, int, int]:
    """SM107 (212-SM) tuned (BLOCK_N, splits, warps, stages) by programs = rows x Hkv."""
    base_programs = rows * num_kv_heads
    wide_gqa = group_size > 16
    if use_v3:
        if base_programs <= 16:
            block_n, target_splits, num_warps, num_stages = 128, 16, 8, 2
        elif base_programs <= 64:
            block_n, target_splits, num_warps, num_stages = 128, 8, 4, 2
        elif base_programs <= 104:
            target_splits = 8 if wide_gqa else 4
            block_n, num_warps, num_stages = 128, 4, 2
        elif base_programs <= 256:
            block_n, target_splits, num_warps, num_stages = 128, 8, 4, 2
        else:
            block_n, target_splits, num_warps, num_stages = 128, 1, 4, 2
    elif base_programs <= 4:
        block_n, target_splits, num_warps, num_stages = 64, 32, 8, 1
    elif base_programs <= 16:
        block_n, target_splits, num_warps, num_stages = 128, 16, 8, 1
    elif base_programs <= 32:
        block_n, target_splits, num_warps, num_stages = 128, 8, 8, 1
    elif base_programs <= 64:
        if wide_gqa:
            block_n, target_splits, num_warps, num_stages = 64, 8, 4, 1
        else:
            block_n, target_splits, num_warps, num_stages = 128, 8, 4, 2
    elif base_programs <= 104:
        if wide_gqa:
            block_n, target_splits, num_warps, num_stages = 64, 4, 4, 1
        else:
            block_n, target_splits, num_warps, num_stages = 128, 8, 4, 1
    elif base_programs <= 256:
        block_n, target_splits, num_warps, num_stages = 128, 8, 4, 2
    elif base_programs <= 512:
        block_n, target_splits, num_warps, num_stages = 128, 4, 4, 2
    else:
        block_n, target_splits, num_warps, num_stages = 128, 1, 4, 1
    num_tiles = triton.cdiv(selected_width, block_n)
    max_useful_splits = 1 << (num_tiles.bit_length() - 1)
    return block_n, min(max_useful_splits, target_splits), num_warps, num_stages


def _sparse_gqa_nvfp4(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    softmax_scale: float,
    query_positions: Optional[torch.Tensor] = None,
    compress_ratio: Optional[int] = None,
    batch_invariant: bool = False,
    enable_pdl: Optional[bool] = None,
    has_fp4_cvt: bool = True,
    fp8_out: Optional[torch.Tensor] = None,
    fp8_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse GQA over the selected tokens of an NVFP4 HND paged pool (see the entry)."""
    if q.ndim != 3:
        raise ValueError("NVFP4 sparse GQA: q must be [rows, query_heads, head_dim]")
    rows, num_q_heads, head_dim = q.shape
    if q.dtype not in (torch.bfloat16, torch.float16) or q.stride(2) != 1:
        raise ValueError("NVFP4 sparse GQA: q must be BF16 or FP16 with a unit last-dim stride")
    if head_dim < 32 or head_dim & (head_dim - 1):
        raise ValueError("NVFP4 sparse GQA: head_dim must be a power of two of at least 32")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("NVFP4 sparse GQA: k_cache and v_cache must be matching 4-D planes")
    num_pages, num_kv_heads = k_cache.shape[0], k_cache.shape[1]
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
        raise ValueError("NVFP4 sparse GQA: query heads must be a multiple of KV heads")
    if tokens_per_block <= 0 or tokens_per_block % _V_SF_QUAD:
        raise ValueError("NVFP4 sparse GQA: tokens_per_block must be a positive multiple of 4")
    data_shape = (num_pages, num_kv_heads, tokens_per_block, head_dim // _PER_BYTE)
    scale_shape = (num_pages, num_kv_heads, tokens_per_block, head_dim // _SF_VEC)
    for name, plane, shape in (
        ("k_cache", k_cache, data_shape),
        ("v_cache", v_cache, data_shape),
        ("k_scale_cache", k_scale_cache, scale_shape),
        ("v_scale_cache", v_scale_cache, scale_shape),
    ):
        if plane.dtype != torch.uint8 or tuple(plane.shape) != shape or plane.stride(3) != 1:
            raise ValueError(
                f"NVFP4 sparse GQA: {name} must be uint8 {shape} with a unit last-dim stride, "
                f"got {plane.dtype} {tuple(plane.shape)}"
            )
    for name, plane in (("k_scale_cache", k_scale_cache), ("v_scale_cache", v_scale_cache)):
        if plane.stride(2) != head_dim // _SF_VEC:
            raise ValueError(f"NVFP4 sparse GQA: each head page of {name} must be contiguous")
    if (
        kv_scale_quant_orig.dtype != torch.float32
        or kv_scale_quant_orig.shape != (3,)
        or not kv_scale_quant_orig.is_contiguous()
    ):
        raise ValueError("NVFP4 sparse GQA: kv_scale_quant_orig must be a contiguous fp32 [3]")
    if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        raise ValueError("NVFP4 sparse GQA: block_table must be a row-contiguous 2-D int32 tensor")
    if block_table.shape[0] <= 0 or block_table.shape[1] <= 0 or num_pages <= 0:
        raise ValueError("NVFP4 sparse GQA: the pool and the table must be non-empty")
    if (
        selected_tokens.ndim != 2
        or selected_tokens.dtype != torch.int32
        or selected_tokens.shape[0] != rows
        or selected_tokens.shape[1] <= 0
        or selected_tokens.stride(1) != 1
    ):
        raise ValueError(
            "NVFP4 sparse GQA: selected_tokens must be a row-contiguous int32 [rows, width]"
        )
    if (
        request_indices.shape != (rows,)
        or request_indices.dtype not in (torch.int32, torch.int64)
        or not request_indices.is_contiguous()
    ):
        raise ValueError("NVFP4 sparse GQA: request_indices must be one contiguous int per row")
    if (query_positions is None) != (compress_ratio is None):
        raise ValueError(
            "NVFP4 sparse GQA: pass both query_positions and compress_ratio, or neither"
        )
    if query_positions is not None and (
        query_positions.shape != (rows,)
        or query_positions.dtype not in (torch.int32, torch.int64)
        or not query_positions.is_contiguous()
        or compress_ratio <= 0
    ):
        raise ValueError(
            "NVFP4 sparse GQA: query_positions must be one contiguous int per row and "
            "compress_ratio positive"
        )
    if (fp8_out is None) != (fp8_scale is None):
        raise ValueError("NVFP4 sparse GQA: pass both fp8_out and fp8_scale, or neither")
    if fp8_out is not None:
        if q.dtype != torch.bfloat16:
            raise ValueError("NVFP4 sparse GQA: inline fp8_out requires BF16 queries")
        if query_positions is not None:
            raise ValueError(
                "NVFP4 sparse GQA: inline fp8_out is not supported with prefill query_positions"
            )
        if (
            fp8_out.dtype not in (torch.float8_e4m3fn, torch.uint8)
            or not fp8_out.is_contiguous()
            or fp8_out.numel() != q.numel()
        ):
            raise ValueError(
                "NVFP4 sparse GQA: fp8_out must be contiguous float8_e4m3fn/uint8 matching q numel"
            )
        if (
            fp8_scale.dtype != torch.float32
            or fp8_scale.numel() != 1
            or not fp8_scale.is_contiguous()
        ):
            raise ValueError(
                "NVFP4 sparse GQA: fp8_scale must be a 1-element contiguous fp32 tensor"
            )
    if not (softmax_scale > 0 and softmax_scale < float("inf")):
        raise ValueError("NVFP4 sparse GQA: softmax_scale must be finite and positive")
    operands = (q, k_cache, v_cache, k_scale_cache, v_scale_cache, kv_scale_quant_orig)
    operands += (block_table, selected_tokens, request_indices)
    operands += () if query_positions is None else (query_positions,)
    operands += () if fp8_out is None else (fp8_out, fp8_scale)
    if not all(t.is_cuda and t.device == q.device for t in operands):
        raise ValueError("NVFP4 sparse GQA: every operand must be on q's CUDA device")

    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    if rows == 0:
        return output
    plane_strides = (
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        k_scale_cache.stride(0),
        k_scale_cache.stride(1),
        v_scale_cache.stride(0),
        v_scale_cache.stride(1),
    )
    sm107_fast = has_fp4_cvt and not batch_invariant and is_sm107(q.device)
    use_v3 = (
        sm107_fast
        and _SM107_SGQA_V3
        and head_dim == 256
        and group_size <= 16
        and tokens_per_block == 32
        and (k_cache.data_ptr() | v_cache.data_ptr()) % 4 == 0
        and k_cache.stride(0) % 4 == 0
        and k_cache.stride(1) % 4 == 0
        and v_cache.stride(0) % 4 == 0
        and v_cache.stride(1) % 4 == 0
    )
    if not batch_invariant and query_positions is not None and rows * num_kv_heads > 512:
        final_topk = selected_tokens.shape[1]
        token_topk = final_topk - compress_ratio + 1
        if token_topk <= 0 or token_topk % compress_ratio:
            raise ValueError(
                "NVFP4 sparse GQA: the selection width does not come from this compression ratio"
            )
        if use_v3:
            p_bn, p_nw = (128, 4) if (group_size >= 16 or rows <= 2048) else (32, 2)
            use_u32_vs = (
                _SM107_SGQA_V3_U32_NOEV
                and v_scale_cache.data_ptr() % 4 == 0
                and v_scale_cache.stride(0) % 4 == 0
                and v_scale_cache.stride(1) % 4 == 0
                and v_scale_cache.stride(2) == head_dim // 16
                and v_scale_cache.stride(3) == 1
            )
            _nvfp4_sparse_gqa_prefill_v3_kernel[(rows, num_kv_heads)](
                q,
                k_cache,
                v_cache,
                k_scale_cache,
                v_scale_cache,
                kv_scale_quant_orig,
                block_table,
                selected_tokens,
                request_indices,
                query_positions,
                output,
                softmax_scale,
                num_pages,
                block_table.shape[0],
                block_table.shape[1],
                q.stride(0),
                q.stride(1),
                *plane_strides,
                block_table.stride(0),
                selected_tokens.stride(0),
                output.stride(0),
                output.stride(1),
                GROUP_SIZE=group_size,
                TOKENS_PER_BLOCK=tokens_per_block,
                TOPK=final_topk,
                BLOCK_TOPK=token_topk // compress_ratio,
                COMPRESS_RATIO=compress_ratio,
                BLOCK_M=block_m,
                BLOCK_N=p_bn,
                HEAD_DIM=head_dim,
                LOOP_STAGES=2,
                U32_VSCALE=use_u32_vs,
                EVICT_KV=not _SM107_SGQA_V3_U32_NOEV,
                num_warps=p_nw,
            )
            return output
        _nvfp4_sparse_gqa_prefill_kernel[(rows, num_kv_heads)](
            q,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            selected_tokens,
            request_indices,
            query_positions,
            output,
            softmax_scale,
            num_pages,
            block_table.shape[0],
            block_table.shape[1],
            q.stride(0),
            q.stride(1),
            *plane_strides,
            block_table.stride(0),
            selected_tokens.stride(0),
            output.stride(0),
            output.stride(1),
            GROUP_SIZE=group_size,
            TOKENS_PER_BLOCK=tokens_per_block,
            TOPK=final_topk,
            BLOCK_TOPK=token_topk // compress_ratio,
            COMPRESS_RATIO=compress_ratio,
            BLOCK_M=block_m,
            BLOCK_N=_PREFILL_TILE[0],
            HEAD_DIM=head_dim,
            HAS_FP4_CVT=has_fp4_cvt,
            num_warps=_PREFILL_TILE[1],
            num_stages=2,
        )
        return output

    if batch_invariant:
        block_n, num_splits, num_warps = 32, 1, 4
        num_stages = 2
        use_v3_decode = False
    elif (
        sm107_fast
        and _SM107_SGQA_SPLITK
        and use_v3
        and rows * num_kv_heads >= 48
        and not (192 < rows * num_kv_heads <= 256)
        and selected_tokens.shape[1] >= 2048
    ):
        use_v3_decode = True
        block_n, num_splits, num_warps, num_stages = _splitk_launch_config_sm107(
            rows, num_kv_heads, selected_tokens.shape[1], group_size, use_v3=True
        )
    else:
        use_v3_decode = False
        block_n, num_splits, num_warps = _splitk_launch_config(
            rows, num_kv_heads, selected_tokens.shape[1]
        )
        num_stages = 1 if block_n >= 128 else 2
    num_tiles = triton.cdiv(selected_tokens.shape[1], block_n)
    use_pdl = num_splits > 1 and (
        _qsa_pdl_enabled(rows)
        if enable_pdl is None
        else (enable_pdl and rows <= 4 and get_sm_version() >= 90)
    )
    if num_splits == 1:
        partial_output = partial_lse = output
    else:
        partial_output = torch.empty((num_splits, *q.shape), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty(
            (num_splits, rows, num_q_heads), dtype=torch.float32, device=q.device
        )
    quant_fp8 = fp8_out is not None and fp8_scale is not None
    quant_in_split1 = num_splits == 1 and quant_fp8
    if use_v3_decode:
        use_u32_vs = (
            _SM107_SGQA_V3_U32_NOEV
            and v_scale_cache.data_ptr() % 4 == 0
            and v_scale_cache.stride(0) % 4 == 0
            and v_scale_cache.stride(1) % 4 == 0
            and v_scale_cache.stride(2) == head_dim // 16
            and v_scale_cache.stride(3) == 1
        )
        _nvfp4_sparse_gqa_splitk_v3_kernel[(rows, num_kv_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            selected_tokens,
            request_indices,
            partial_output,
            partial_lse,
            output,
            fp8_out.view(torch.uint8) if quant_in_split1 else k_cache,
            fp8_scale if quant_in_split1 else kv_scale_quant_orig,
            softmax_scale,
            rows,
            num_pages,
            block_table.shape[0],
            block_table.shape[1],
            q.stride(0),
            q.stride(1),
            *plane_strides,
            block_table.stride(0),
            selected_tokens.stride(0),
            output.stride(0),
            output.stride(1),
            GROUP_SIZE=group_size,
            NUM_QUERY_HEADS=num_q_heads,
            TOKENS_PER_BLOCK=tokens_per_block,
            TOPK=selected_tokens.shape[1],
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            LOOP_STAGES=num_stages,
            QUANT_FP8=quant_in_split1,
            USE_PDL=use_pdl,
            U32_VSCALE=use_u32_vs,
            EVICT_KV=not _SM107_SGQA_V3_U32_NOEV,
            num_warps=num_warps,
            launch_pdl=use_pdl,
        )
    else:
        _nvfp4_sparse_gqa_splitk_kernel[(rows, num_kv_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            selected_tokens,
            request_indices,
            partial_output,
            partial_lse,
            output,
            fp8_out.view(torch.uint8) if quant_in_split1 else k_cache,
            fp8_scale if quant_in_split1 else kv_scale_quant_orig,
            softmax_scale,
            rows,
            num_pages,
            block_table.shape[0],
            block_table.shape[1],
            q.stride(0),
            q.stride(1),
            *plane_strides,
            block_table.stride(0),
            selected_tokens.stride(0),
            output.stride(0),
            output.stride(1),
            GROUP_SIZE=group_size,
            NUM_QUERY_HEADS=num_q_heads,
            TOKENS_PER_BLOCK=tokens_per_block,
            TOPK=selected_tokens.shape[1],
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            QUANT_FP8=quant_in_split1,
            USE_PDL=use_pdl,
            HAS_FP4_CVT=has_fp4_cvt,
            num_warps=num_warps,
            num_stages=num_stages,
            launch_pdl=use_pdl,
        )
    if num_splits == 1:
        return output
    if (
        sm107_fast
        and use_v3_decode
        and _SM107_SGQA_CUTE_MERGE
        and supports_cute_merge(output, num_q_heads, head_dim, num_splits)
        and (fp8_out is None or (fp8_out.data_ptr() % 4 == 0 and fp8_out.storage_offset() % 4 == 0))
    ):
        if quant_fp8:
            sparse_gqa_merge_cute(
                partial_output,
                partial_lse,
                output,
                quant=act_quant.FP8,
                q_scale=fp8_scale,
                q_data=fp8_out,
                use_pdl=use_pdl,
            )
        else:
            sparse_gqa_merge_cute(
                partial_output,
                partial_lse,
                output,
                quant=act_quant.NONE,
                use_pdl=use_pdl,
            )
        return output
    if use_v3_decode and rows * num_q_heads >= 768 and num_q_heads % 4 == 0:
        _nvfp4_merge_mh4_kernel[(rows, num_q_heads // 4)](
            partial_output,
            partial_lse,
            output,
            fp8_out.view(torch.uint8) if quant_fp8 else k_cache,
            fp8_scale if quant_fp8 else kv_scale_quant_orig,
            rows,
            output.stride(0),
            output.stride(1),
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            HEAD_DIM=head_dim,
            HEADS_PER_CTA=4,
            QUANT_FP8=quant_fp8,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=1,
            launch_pdl=use_pdl,
        )
    else:
        _nvfp4_merge_splitk_kernel[(rows, num_q_heads)](
            partial_output,
            partial_lse,
            output,
            fp8_out.view(torch.uint8) if quant_fp8 else k_cache,
            fp8_scale if quant_fp8 else kv_scale_quant_orig,
            rows,
            output.stride(0),
            output.stride(1),
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            HEAD_DIM=head_dim,
            QUANT_FP8=quant_fp8,
            USE_PDL=use_pdl,
            num_warps=2,
            num_stages=1,
            launch_pdl=use_pdl,
        )
    return output


def _dequantize_tokens(data, scales, pages, slots, global_scale, grouped: bool) -> torch.Tensor:
    """[..., Hkv, D] fp32 values of the tokens at (pages, slots) of one NVFP4 role plane."""
    heads, tokens_per_block, packed = data.shape[1], data.shape[2], data.shape[3]
    head_dim = packed * _PER_BYTE
    groups = head_dim // _SF_VEC
    raw = data[pages, :, slots, :].long()  # [..., H, D/2]
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=data.device)
    lut = torch.cat([lut, -lut])
    values = torch.stack([lut[raw & 0xF], lut[raw >> 4]], dim=-1).flatten(-2)
    if grouped:
        flat = scales.reshape(scales.shape[0], heads, tokens_per_block * groups)
        base = (slots // _V_SF_QUAD) * (_V_SF_QUAD * groups) + slots % _V_SF_QUAD
        columns = base[..., None] + _V_SF_QUAD * torch.arange(groups, device=data.device)
        sf = torch.stack([flat[pages[..., None], h, columns] for h in range(heads)], dim=-2)
    else:
        sf = scales[pages, :, slots, :]
    sf = sf.view(torch.float8_e4m3fn).float().repeat_interleave(_SF_VEC, dim=-1)
    return values * sf * global_scale


class QsaPagedSparseGqaNvfp4(OpWrapper):
    """Sparse GQA over the selected tokens of an NVFP4 HND paged pool.

    Triton kernels defined in this file. For row `r`, query head `h`, KV head
    `h // (Hq // Hkv)` (contiguous groups), over the columns `j` of
    `selected_tokens[r]` that name a resident token::

        t      = selected_tokens[r, j]                       # logical position
        page   = block_table[request_indices[r], t // tokens_per_block]
        K[t]   = e2m1(k_cache) * e4m3(k_scale_cache)            # exact in f16
        V[t]   = e2m1(v_cache) * e4m3(v_scale_cache)
        s_j    = (q[r, h] . K[t]) * softmax_scale * kv_scale_quant_orig[1]
        out[r, h] = kv_scale_quant_orig[2] * sum_j softmax(s)_j * V[t]

    The pool layout is the attention op's own NVFP4 append: e2m1 nibbles per
    head page `[tpb, D/2]` (low nibble = even element), K's e4m3 scales
    token-major `[tpb, D/16]`, V's in four-token groups `[tpb/4, D/16, 4]`.
    The kernels decode each byte with `cvt.rn.f16x2.e2m1x2` and scale it in f16,
    which is exact, and run the scores and P.V on f16 MMAs with fp32
    accumulation (q converted to f16, P rounded to f16 before P.V), with the
    online softmax and split-K merge of QSA's bf16 kernels. The second-level
    scales scale the scores and the normalized output, not each element.

    A negative index, a page past the table's width, a negative or out-of-pool
    table entry, and a request index outside the table's rows contribute
    nothing; a row left with nothing returns zeros. Returns a fresh, contiguous
    `[rows, Hq, D]` tensor of `q.dtype`.

    Two kernels, chosen inside the call: with `query_positions` and
    `compress_ratio` given and `rows * Hkv > 512`, a causal-prefix prefill
    kernel; otherwise split-K, plus a merge kernel when it used more than one
    split. **The prefill pair is a bound, not a mask**, exactly as on the bf16
    entry: the prefill kernel reads only `min(visible // cr, block_topk) * cr +
    visible % cr` leading columns of a row.

    Fusion boundary: the block-table gather, the NVFP4 dequantize, scale,
    online softmax, P.V and the split-K merge are inside. Selection, appending
    K/V to the pool, and q's projection, norm, RoPE and output gate are not.
    """

    ARCHS = SM10X_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: 4 requests x 4 rows, 8-way split-K + merge, in the engine's trunk "
            "layout: layer 11's planes among the 24 role pages of a slot",
            spec=_decode(
                tuple((4000 + 37 * i, 4) for i in range(4)), slot_pages=24, layer=11, pool_pages=600
            ),
        ),
        Cell(
            why="context 4096 rows from 0: rows see 1..4096 tokens",
            spec=_decode(((0, 4096),), launches=_PREFILL, prefill_pair=True),
        ),
        Cell(
            why="captured decode: G 1, 8 and 32 requests x 1 and 8 rows, replay == eager",
            spec=_decode((), slots=32, capture=dict(groups=(1, 8, 32), rows_per_request=(1, 8))),
        ),
        Cell(
            why="dep4 8192-row context chunk (max_num_tokens): a request at 1152..9215 "
            "(max_seq_len, table column 287) and one from 0, [32, 292] table, trunk layout, "
            "pages straddling 2^31 bytes of the scale plane; 87408 pages",
            spec=_dep4_context(((1152, 8064), (0, 128)), pool_pages=87408),
        ),
        Cell(
            why="dep4 512-row context step (the chunked variant's max_num_tokens): four "
            "requests' chunks, one ending at max_seq_len, one crossing the 2048-token "
            "selection budget; 87401 pages (not a multiple of 16)",
            spec=_dep4_context(((8960, 256), (0, 160), (2000, 64), (5000, 32)), pool_pages=87401),
        ),
        Cell(
            why="tp4/tep4 8192-row context chunk at 6 q / 1 kv head: a request at 8320..16383 "
            "(MTP's max_seq_len, table column 511) and one from 0, [128, 516] table, trunk "
            "layout, pages straddling 2^31 bytes of the scale plane; 174900 pages",
            spec=_tp4_context(((8320, 8064), (0, 128)), pool_pages=174900),
        ),
        Cell(
            why="non-unit second-level KV scales (K=0.35, V=1.75) on decode split-K + merge",
            spec=_decode(
                tuple((4000 + 37 * i, 4) for i in range(4)),
                global_k=0.35,
                global_v=1.75,
                slot_pages=24,
                layer=11,
                pool_pages=600,
            ),
        ),
        Cell(
            why="single-split without merge (batch_invariant) with non-unit KV scales",
            spec=_decode(
                tuple((4000 + 37 * i, 4) for i in range(4)),
                launches=_SINGLE_SPLIT,
                batch_invariant=True,
                global_k=0.5,
                global_v=1.25,
                slot_pages=24,
                layer=11,
                pool_pages=600,
            ),
        ),
    )

    note = """
    Metadata consumed: none -- every input is an argument. What the target
    passes: `block_table` is `qsa_block_table` (physical page ids, the unscaled
    table); `selected_tokens` is `qsa_expand_block_indices`' output, logical
    positions, `-1`-padded; `k_cache` / `v_cache` and `k_scale_cache` /
    `v_scale_cache` are the layer's planes of the QSA manager's `get_buffers(i,
    "HND")` and `get_block_scale_buffers(i, "HND")`; `kv_scale_quant_orig` is the
    fp32 [3] tensor its dense attention call binds (index 1 for K, 2 for V).

    Call sites (the target's `modeling.py`): the context/mixed forward passes the
    prefill pair on every step, the decode forward never does; both pass `q` as
    the 24-head slice of the packed QKV row (row stride 7168). In the default
    target only dep4's `kv_nvfp4` engine binds an NVFP4 pool, with tp1's 24/2 x 256
    geometry (attention DP): its context steps, up to `max_num_tokens` 8192 rows (512
    in the chunked variant), over a `[32, 292]` table (`max_batch_size` 32 a rank,
    `max_seq_len` 9216) and the trunk layout's 24 role pages a slot.

    Launch shapes at Hkv 2 (programs = rows x 2): split-K at 32-token tiles
    64-way up to 2 rows, 16-way up to 8, 8-way up to 16 and 4-way up to 64
    (4 warps); 64-token tiles 4-way up to 128 rows (4 warps); each followed by
    the merge. Past 128 rows (256 programs) one split with 128-token tiles
    (4 warps, 1 stage) and no merge; past 256 rows the prefill kernel (32-token
    tiles, 2 warps) when the prefill pair is passed. The decode site reaches
    256 rows at max_draft_len 7 (32 requests x 8).

    Each byte is decoded once, into the even and the odd halves of the head
    dimension, which the kernels keep apart: q's halves against K's on two MMAs,
    P against V's halves into two accumulators, the output stored back
    interleaved.

    Equivalence: the test also runs QSA's bf16 sparse GQA over a bf16 pool
    holding the dequantized values; on every cell the two outputs agree within
    the test's band. They are not bitwise equal: P is rounded to f16 here and to
    bf16 there, and the second-level scales act on the scores and the output.

    CUDA graphs: the decode site captures at G requests x 1..8 rows over the
    [32, 260] table; a replay after new operands are written in place is
    bitwise the eager call on them.

    Compiled variants: the kernels are Triton, JIT-compiled on first call for the
    device that runs them; every cell ran that path on sm_100, sm_103 and sm_107. They take
    the pool's page count (`num_pages`), the
    table's row count (`num_requests`) and the split-K kernel the step's row
    count as plain ints, and Triton compiles each apart at 1, at multiples of 16
    and otherwise. Every cell runs a 32-row table (a multiple of 16); the other
    table-height classes are not certified. The page count is driven at both the
    multiple-of-16 class and the other (the dep4 cells: 87408 and 87401). Every other
    plain int -- the strides, the table widths 260 (tp1) and 292 (dep4) and the
    selection's row stride 2051 -- is fixed at the served values the cells use.

    Large pools: every page index is widened to 64 bits before its product with a
    plane's page stride. In the trunk layout one page of a layer's scale plane
    advances 24 x 2 x 32 x 16 bytes and of its data plane 8x that, so a pool past
    87381 pages addresses both planes past 2^31 bytes; the dep4 cells place their
    requests' pages on both sides of that edge in the scale plane (the test asserts
    it), with every scale outside them NaN. Against `reference`: at most 2.00 bf16
    ulp of a row's magnitude and 0.25 ulp relative RMS at 8192 rows, 1.98 / 0.24
    ulp at 512 rows, inside the test's band of 4 per element and 2 RMS.

    Preconditions:
      - Whenever the prefill kernel can run, each selection row is packed at the
        front with exactly the bound's count of valid entries (QSA's producer
        does this; see the bf16 entry's note).
      - The pool holds what the attention op's NVFP4 append writes; the
        `qsa_paged_kv_store_nvfp4` entry writes the same bits.
      - `D` a power of two >= 32; `Hq % Hkv == 0`; `tokens_per_block % 4 == 0`.
      - `q` within f16's range: the kernels convert it (the target's q follows its
        RMS norm).
      - An SM 100-family GPU: the byte decode is `cvt.rn.f16x2.e2m1x2`
        (`qsa_paged_sparse_gqa_nvfp4_sm90` binds the software e2m1 decode for SM 90).

    The callable rejects loudly (ValueError) every operand whose dtype, shape or
    layout it cannot read (the test pins the half-passed prefill pair); `rows ==
    0` returns an empty `[0, Hq, D]` tensor (not certified). Calls are bitwise
    deterministic.

    Every row, request, page and position index is widened to 64 bits before any
    product. Not certified: head geometries other than 24/2 and 6/1 x 256;
    `tokens_per_block` other than 32; more than 8192 rows; capture of the
    context/mixed site; a pool of one slot; the prefill pair on the split-K
    kernel (256 context rows or fewer); rows whose selection resolves no
    token (all padding, a foreign request, unmapped pages); an fp16 or unsliced q;
    int64 request indices; dep4's own pool page count (the cells' pools
    are sized to the 2^31-byte edge rather than to an engine's allocation, which
    is larger); positions past `max_seq_len` 9216.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: Optional[torch.Tensor] = None,
        compress_ratio: Optional[int] = None,
        batch_invariant: bool = False,
        enable_pdl: bool = True,
        fp8_out: Optional[torch.Tensor] = None,
        fp8_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _sparse_gqa_nvfp4(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            kv_scale_quant_orig=kv_scale_quant_orig,
            block_table=block_table,
            selected_tokens=selected_tokens,
            request_indices=request_indices,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            query_positions=query_positions,
            compress_ratio=compress_ratio,
            batch_invariant=batch_invariant,
            enable_pdl=enable_pdl,
            has_fp4_cvt=True,
            fp8_out=fp8_out,
            fp8_scale=fp8_scale,
        )

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: Optional[torch.Tensor] = None,
        compress_ratio: Optional[int] = None,
        batch_invariant: bool = False,
        enable_pdl: bool = True,
        fp8_out: Optional[torch.Tensor] = None,
        fp8_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute FP32 sparse GQA over every resident selected token and round once.

        Dequantizes NVFP4 K and V with unit global scales in FP32, applies the K global
        scale to scores and the V global scale to the weighted sum, and rounds to `q`'s
        dtype once at the end. Ignores `query_positions`, `compress_ratio`, and
        `batch_invariant` because prefix-packed selections match the prefill bound.
        """
        del enable_pdl
        rows, num_q_heads, head_dim = q.shape
        num_pages, num_kv_heads = k_cache.shape[0], k_cache.shape[1]
        groups = num_q_heads // num_kv_heads
        num_requests, table_width = block_table.shape
        requests = request_indices.long()
        k_global = kv_scale_quant_orig[1].float()
        v_global = kv_scale_quant_orig[2].float()
        unit_scale = torch.ones((), dtype=torch.float32, device=q.device)
        out = torch.empty(rows, num_q_heads, head_dim, dtype=torch.float32, device=q.device)
        with true_fp32_matmul():
            for start in range(0, rows, 32):
                stop = min(start + 32, rows)
                chunk = selected_tokens[start:stop].long()
                logical_page = chunk.clamp_min(0) // tokens_per_block
                in_page = chunk.clamp_min(0) % tokens_per_block
                request = requests[start:stop]
                owned = (request >= 0) & (request < num_requests)
                physical = block_table[
                    request.clamp(0, num_requests - 1)[:, None].expand_as(logical_page),
                    logical_page.clamp(max=table_width - 1),
                ].long()
                resident = (
                    (chunk >= 0)
                    & owned[:, None]
                    & (logical_page < table_width)
                    & (physical >= 0)
                    & (physical < num_pages)
                )
                physical = physical.clamp(0, num_pages - 1)
                keys = _dequantize_tokens(
                    k_cache, k_scale_cache, physical, in_page, unit_scale, grouped=False
                )
                values = _dequantize_tokens(
                    v_cache, v_scale_cache, physical, in_page, unit_scale, grouped=True
                )
                grouped = q[start:stop].reshape(-1, num_kv_heads, groups, head_dim).float()
                scores = torch.einsum("bhgd,bkhd->bhgk", grouped, keys) * (softmax_scale * k_global)
                scores = scores.masked_fill(~resident[:, None, None, :], float("-inf"))
                weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
                pooled = torch.einsum("bhgk,bkhd->bhgd", weights, values) * v_global
                out[start:stop] = pooled.reshape(stop - start, num_q_heads, head_dim)
        result = out.to(q.dtype)
        if fp8_out is not None and fp8_scale is not None:
            inv_s = 1.0 / fp8_scale.float().reshape(())
            q_fp8 = torch.clamp(result.float() * inv_s, -448.0, 448.0).to(torch.float8_e4m3fn)
            fp8_out.view(torch.uint8).reshape(-1).copy_(q_fp8.view(torch.uint8).reshape(-1))
        return result


qsa_paged_sparse_gqa_nvfp4 = QsaPagedSparseGqaNvfp4()


class QsaPagedSparseGqaNvfp4Sm90(OpWrapper):
    """Software-decode NVFP4 sparse GQA for Hopper (SM90), matching native SM100+ precision."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS = QsaPagedSparseGqaNvfp4.CELLS

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: Optional[torch.Tensor] = None,
        compress_ratio: Optional[int] = None,
        batch_invariant: bool = False,
        enable_pdl: bool = True,
        fp8_out: Optional[torch.Tensor] = None,
        fp8_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _sparse_gqa_nvfp4(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            kv_scale_quant_orig=kv_scale_quant_orig,
            block_table=block_table,
            selected_tokens=selected_tokens,
            request_indices=request_indices,
            tokens_per_block=tokens_per_block,
            softmax_scale=softmax_scale,
            query_positions=query_positions,
            compress_ratio=compress_ratio,
            batch_invariant=batch_invariant,
            enable_pdl=enable_pdl,
            has_fp4_cvt=False,
            fp8_out=fp8_out,
            fp8_scale=fp8_scale,
        )

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        query_positions: Optional[torch.Tensor] = None,
        compress_ratio: Optional[int] = None,
        batch_invariant: bool = False,
        enable_pdl: bool = True,
        fp8_out: Optional[torch.Tensor] = None,
        fp8_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return qsa_paged_sparse_gqa_nvfp4.reference(
            q,
            k_cache,
            v_cache,
            k_scale_cache,
            v_scale_cache,
            kv_scale_quant_orig,
            block_table,
            selected_tokens,
            request_indices,
            tokens_per_block,
            softmax_scale,
            query_positions=query_positions,
            compress_ratio=compress_ratio,
            batch_invariant=batch_invariant,
            enable_pdl=enable_pdl,
            fp8_out=fp8_out,
            fp8_scale=fp8_scale,
        )


qsa_paged_sparse_gqa_nvfp4_sm90 = QsaPagedSparseGqaNvfp4Sm90()
