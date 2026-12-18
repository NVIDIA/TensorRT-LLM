# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for finish reasons, compact stop words, embedding bias, beam history gather, and selected logprobs."""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from .flashinfer import radix_topk_op, topk_module_ready

__all__ = [
    "MAX_FUSED_ELEMENTS_PER_REQUEST",
    "fused_write_finish_reasons",
    "compact_stop_words",
    "reorder_compact_stop_word_history",
    "sparse_embedding_bias_add",
    "gather_beam_histories",
    "selected_raw_logprobs",
    "streaming_prompt_logprobs",
    "store_selected_logprobs",
]

# One Triton program owns all token/beam elements for one request.
MAX_FUSED_ELEMENTS_PER_REQUEST = 1024


@triton.jit
def _finish_reasons_kernel(
    finish_reasons_ptr,
    new_tokens_ptr,
    seq_slots_ptr,
    seq_lens_ptr,
    max_lengths_ptr,
    end_ids_ptr,
    stride_reasons_token,
    stride_reasons_slot,
    stride_reasons_beam,
    stride_tokens_token,
    stride_tokens_slot,
    stride_tokens_beam,
    beam_width: tl.constexpr,
    num_elements: tl.constexpr,
    not_finished: tl.constexpr,
    length: tl.constexpr,
    end_id: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    slot = tl.load(seq_slots_ptr + request).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + request).to(tl.int32)
    max_length = tl.load(max_lengths_ptr + slot).to(tl.int32)
    request_end_id = tl.load(end_ids_ptr + slot)

    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_elements
    # Flatten in token-major, beam-minor order, matching the backing tensors.
    token_index = offsets // beam_width
    beam_index = offsets % beam_width
    tokens = tl.load(
        new_tokens_ptr
        + token_index * stride_tokens_token
        + slot * stride_tokens_slot
        + beam_index * stride_tokens_beam,
        mask=mask,
        other=0,
    )

    at_max_length = (seq_len + token_index + 1) >= max_length
    is_end_id = tokens == request_end_id
    # End ID has the same final-write precedence as the tensor implementation.
    reasons = tl.where(is_end_id, end_id, tl.where(at_max_length, length, not_finished))
    tl.store(
        finish_reasons_ptr
        + token_index * stride_reasons_token
        + slot * stride_reasons_slot
        + beam_index * stride_reasons_beam,
        reasons.to(finish_reasons_ptr.dtype.element_ty),
        mask=mask,
    )


@functools.lru_cache(maxsize=None)
def _launch_shape(max_tokens: int, beam_width: int) -> tuple[int, int, int]:
    """Elements per request, Triton block, and warp count for that block."""
    num_elements = max_tokens * beam_width
    block = max(32, triton.next_power_of_2(num_elements))
    return num_elements, block, min(8, block // 32)


def fused_write_finish_reasons(
    *,
    finish_reasons: torch.Tensor,
    new_tokens: torch.Tensor,
    seq_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    max_lengths: torch.Tensor,
    end_ids: torch.Tensor,
    max_tokens: int,
    beam_width: int,
    not_finished_value: int,
    length_value: int,
    end_id_value: int,
) -> None:
    """Write end-ID and maximum-length reasons without intermediate tensors."""
    num_requests = seq_slots.shape[0]
    num_elements, block, num_warps = _launch_shape(max_tokens, beam_width)
    _finish_reasons_kernel[(num_requests,)](
        finish_reasons,
        new_tokens,
        seq_slots,
        seq_lens,
        max_lengths,
        end_ids,
        finish_reasons.stride(0),
        finish_reasons.stride(1),
        finish_reasons.stride(2),
        new_tokens.stride(0),
        new_tokens.stride(1),
        new_tokens.stride(2),
        beam_width=beam_width,
        num_elements=num_elements,
        not_finished=not_finished_value,
        length=length_value,
        end_id=end_id_value,
        BLOCK=block,
        num_warps=num_warps,
    )


@triton.jit
def _compact_stop_history_kernel(
    metadata,
    slots,
    tokens,
    accepted,
    predecessors,
    token_stride_step,
    token_stride_request,
    token_stride_beam,
    predecessor_stride,
    MAX_TOKENS: tl.constexpr,
    ACCEPTED_TENSOR: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    beam = tl.program_id(1)
    slot = tl.load(slots + request)
    row = metadata + slot * 5
    window = tl.load(row + 3)
    if window > 0:
        base = tl.load(row).to(tl.pointer_type(tl.int32))
        history = base + tl.load(row + 2)
        width = tl.load(row + 4)
        scratch = history + window * width
        if MODE == 0:
            if ACCEPTED_TENSOR:
                shift = tl.load(accepted + request)
            else:
                shift = accepted
        if MODE == 2:
            parent = tl.load(predecessors + request * predecessor_stride + beam)
        for start in range(tl.cdiv(window, BLOCK)):
            position = start * BLOCK + tl.arange(0, BLOCK)
            valid = position < window
            if MODE == 0:
                retained = window - MAX_TOKENS
                old = tl.load(
                    history + (position + shift) * width + beam,
                    valid & (position < retained),
                    other=0,
                )
                new = tl.load(
                    tokens
                    + (position - retained) * token_stride_step
                    + request * token_stride_request
                    + beam * token_stride_beam,
                    valid & (position >= retained),
                    other=0,
                )
                value = tl.where(position < retained, old, new)
            elif MODE == 1:
                value = tl.load(scratch + position * width + beam, valid, other=0)
            else:
                value = tl.load(history + position * width + parent, valid, other=0)
            if MODE == 1:
                tl.store(history + position * width + beam, value, valid)
            else:
                tl.store(scratch + position * width + beam, value, valid)


@triton.jit
def _compact_stop_match_kernel(
    metadata,
    slots,
    tokens,
    output,
    token_stride_step,
    token_stride_request,
    token_stride_beam,
    REQUESTS,
    MAX_TOKENS: tl.constexpr,
    BEAMS: tl.constexpr,
    BLOCK_RULES: tl.constexpr,
):
    request = tl.program_id(0)
    step_beam = tl.program_id(1)
    step = step_beam // BEAMS
    beam = step_beam % BEAMS
    slot = tl.load(slots + request)
    row = metadata + slot * 5
    base = tl.load(row).to(tl.pointer_type(tl.int32))
    rule_count = tl.load(row + 1)
    window = tl.load(row + 3)
    width = tl.load(row + 4)
    scratch = base + tl.load(row + 2) + window * width
    new_token = tl.load(
        tokens
        + step * token_stride_step
        + request * token_stride_request
        + beam * token_stride_beam
    )
    found = tl.full((), False, tl.int1)
    for block in range(tl.cdiv(rule_count, BLOCK_RULES)):
        rule = block * BLOCK_RULES + tl.arange(0, BLOCK_RULES)
        valid = rule < rule_count
        begin = tl.load(base + rule, valid, other=0)
        end = tl.load(base + rule + 1, valid, other=0)
        length = end - begin
        matches = valid & (length > 0)
        for offset in range(tl.max(length, 0)):
            active = valid & (offset < length)
            expected = tl.load(base + rule_count + 1 + begin + offset, active, other=0)
            if window > 0:
                position = window - MAX_TOKENS + step - length + 1 + offset
                actual = tl.load(scratch + position * width + beam, active, other=0)
            else:
                actual = tl.full((BLOCK_RULES,), 0, tl.int32) + new_token
            matches = matches & (~active | (expected == actual))
        found = found | (tl.sum(matches.to(tl.int32), 0) > 0)
    tl.store(output + (step * REQUESTS + request) * BEAMS + beam, found)


def compact_stop_words(
    metadata: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    accepted: torch.Tensor | int,
    *,
    single_token_only: bool = False,
) -> torch.Tensor:
    """Match packed per-request rules without a rule-by-token comparison tensor.

    Metadata points to int32 allocations containing rule offsets, rule tokens,
    and two rolling-history windows. The caller retains these allocations and
    records their use on the current stream because they are indirect inputs.

    Args:
        metadata: Contiguous CUDA int64 tensor of shape [max_num_sequences, 5].
            Columns are allocation address, rule count, history offset in int32
            elements, history window length, and allocated beam width.
        slots: Contiguous CUDA int32 or int64 tensor of shape [requests], mapping
            batch requests to metadata rows.
        tokens: CUDA int32 or int64 tensor of shape [steps, requests, beams].
            All three strides are passed to the kernels; contiguity is not required.
        accepted: Contiguous CUDA int32 or int64 tensor of shape [requests], or
            a Python int shared by all requests. Counts accepted draft tokens plus
            one, used to advance the rolling history. Unused for single-token rules.
        single_token_only: Whether all rules contain exactly one token, allowing
            history updates to be skipped.

    Returns:
        CUDA bool tensor of shape [steps, requests, beams], true where a sequence
        ends with a stop word.
    """
    steps, requests, beams = tokens.shape
    result = torch.empty(tokens.shape, device=tokens.device, dtype=torch.bool)
    if requests == 0:
        return result
    step_stride, request_stride, beam_stride = tokens.stride()
    if not single_token_only:
        _compact_stop_history_kernel[(requests, beams)](
            metadata,
            slots,
            tokens,
            accepted,
            slots,
            step_stride,
            request_stride,
            beam_stride,
            0,
            steps,
            isinstance(accepted, torch.Tensor),
            0,
            128,
        )
    _compact_stop_match_kernel[(requests, steps * beams)](
        metadata,
        slots,
        tokens,
        result,
        step_stride,
        request_stride,
        beam_stride,
        requests,
        steps,
        beams,
        32,
    )
    if not single_token_only:
        _compact_stop_history_kernel[(requests, beams)](
            metadata,
            slots,
            tokens,
            accepted,
            slots,
            step_stride,
            request_stride,
            beam_stride,
            0,
            steps,
            isinstance(accepted, torch.Tensor),
            1,
            128,
        )
    return result


def reorder_compact_stop_word_history(
    metadata: torch.Tensor, slots: torch.Tensor, predecessors: torch.Tensor
) -> None:
    """Reorder packed histories through scratch storage, including duplicate parents.

    Args:
        metadata: Contiguous CUDA int64 tensor of shape [max_num_sequences, 5],
            with the column layout described in :func:`compact_stop_words`.
            The caller retains the pointed-to allocations and records their use
            on the current stream.
        slots: Contiguous CUDA int32 or int64 tensor of shape [requests], mapping
            batch requests to metadata rows.
        predecessors: CUDA int32 or int64 tensor of shape [requests, beams],
            containing each beam's parent index. The last dimension must have
            unit stride because only stride(0) is passed to the kernel.
    """
    requests, beams = predecessors.shape
    if requests == 0:
        return
    for mode in (2, 1):
        _compact_stop_history_kernel[(requests, beams)](
            metadata,
            slots,
            predecessors,
            1,
            predecessors,
            0,
            0,
            0,
            predecessors.stride(0),
            1,
            False,
            mode,
            128,
        )


@triton.jit
def _selected_raw_logprobs_kernel(
    logits,
    rows,
    sampled_tokens,
    sampled_values,
    sampled_ranks,
    top_values,
    top_tokens,
    row_stride,
    VOCAB: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(rows + row).to(tl.int64)
    token = tl.load(sampled_tokens + row)
    columns = tl.arange(0, BLOCK)
    values = tl.load(logits + source * row_stride + columns, columns < VOCAB, other=-float("inf"))
    maximum = tl.max(values, 0)
    shifted = values - maximum
    log_sum = tl.log(tl.sum(tl.exp(shifted), 0))
    logprobs = shifted - log_sum
    sampled = (tl.load(logits + source * row_stride + token) - maximum) - log_sum
    rank = tl.sum(((columns < VOCAB) & (logprobs > sampled)).to(tl.int32), 0)
    tl.store(sampled_values + row, sampled)
    tl.store(sampled_ranks + row, rank)
    if TOP_K >= 64:
        bits = logprobs.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - columns.to(tl.uint64))
        SORT_K: tl.constexpr = triton.next_power_of_2(TOP_K)
        keys = tl.topk(keys, SORT_K)
        ordered = (keys >> 32).to(tl.uint32)
        bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
        offsets = tl.arange(0, SORT_K)
        tl.store(
            top_values + row * TOP_K + offsets, bits.to(tl.float32, bitcast=True), offsets < TOP_K
        )
        tl.store(
            top_tokens + row * TOP_K + offsets, 0xFFFFFFFF - (keys & 0xFFFFFFFF), offsets < TOP_K
        )
    else:
        available = columns < VOCAB
        for k in range(TOP_K):
            value = tl.max(tl.where(available, logprobs, -float("inf")), 0)
            index = tl.min(
                tl.where(available & ((logprobs == value) | (value != value)), columns, 2147483647),
                0,
            )
            tl.store(top_values + row * TOP_K + k, value)
            tl.store(top_tokens + row * TOP_K + k, index)
            available = available & (columns != index)


@triton.jit
def _raw_logprobs_partials_kernel(
    logits,
    rows,
    partial_max,
    partial_sum,
    candidates,
    candidate_ids,
    row_stride,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    source = tl.load(rows + row).to(tl.int64)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(logits + source * row_stride + columns, columns < VOCAB, other=-float("inf"))
    maximum = tl.max(values, 0)
    total = tl.sum(tl.exp(values - maximum), 0)
    tl.store(partial_max + row * TILES + tile, maximum)
    tl.store(partial_sum + row * TILES + tile, total)
    if TOP_K > 8:
        # Monotonic float bits form the primary key; inverse token IDs break ties.
        bits = values.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - columns.to(tl.uint64))
        SORT_K: tl.constexpr = BLOCK if BLOCK == 1024 else triton.next_power_of_2(TOP_K)
        if BLOCK == 1024:
            keys = tl.sort(keys, descending=True)
        else:
            keys = tl.topk(keys, SORT_K)
        ordered = (keys >> 32).to(tl.uint32)
        bits = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
        sorted_values = bits.to(tl.float32, bitcast=True)
        sorted_ids = 0xFFFFFFFF - (keys & 0xFFFFFFFF)
        offsets = tl.arange(0, SORT_K)
        destination = (row * TILES + tile) * TOP_K + offsets
        tl.store(candidates + destination, sorted_values, offsets < TOP_K)
        tl.store(candidate_ids + destination, sorted_ids, offsets < TOP_K)
    elif TOP_K >= 3:
        bits = values.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - columns.to(tl.uint64))
        keys = tl.where(columns < VOCAB, keys, 0)
        for k in range(TOP_K):
            key = tl.max(keys, 0)
            ordered_value = (key >> 32).to(tl.uint32)
            value_bits = tl.where(
                (ordered_value & 0x80000000) != 0, ordered_value ^ 0x80000000, ~ordered_value
            )
            value = value_bits.to(tl.float32, bitcast=True)
            index = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
            offset = (row * TILES + tile) * TOP_K + k
            tl.store(candidates + offset, value)
            tl.store(candidate_ids + offset, index)
            keys = tl.where(columns == index, 0, keys)
    else:
        available = columns < VOCAB
        for k in range(TOP_K):
            value = tl.max(tl.where(available, values, -float("inf")), 0)
            index = tl.min(
                tl.where(available & ((values == value) | (value != value)), columns, 2147483647), 0
            )
            offset = (row * TILES + tile) * TOP_K + k
            tl.store(candidates + offset, value)
            tl.store(candidate_ids + offset, index)
            available = available & (columns != index)


@triton.jit
def _raw_logprobs_normalize_kernel(
    logits,
    rows,
    tokens,
    partial_max,
    partial_sum,
    maxima,
    log_sums,
    sampled,
    candidates,
    row_stride,
    TILES: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    CANDIDATES: tl.constexpr,
):
    row = tl.program_id(0)
    tiles = tl.arange(0, BLOCK)
    local_max = tl.load(partial_max + row * TILES + tiles, tiles < TILES, other=-float("inf"))
    local_sum = tl.load(partial_sum + row * TILES + tiles, tiles < TILES, other=0.0)
    maximum = tl.max(local_max, 0)
    total = tl.sum(
        tl.where(local_max == -float("inf"), 0.0, local_sum * tl.exp(local_max - maximum)), 0
    )
    log_sum = tl.log(total)
    tl.store(maxima + row, maximum)
    tl.store(log_sums + row, log_sum)
    source = tl.load(rows + row).to(tl.int64)
    token = tl.load(tokens + row)
    value = tl.load(logits + source * row_stride + token)
    tl.store(sampled + row, (value - maximum) - log_sum)
    if TOP_K:
        offsets = tl.arange(0, CANDIDATES)
        values = tl.load(
            candidates + row * TILES * TOP_K + offsets, offsets < TILES * TOP_K, other=-float("inf")
        )
        tl.store(
            candidates + row * TILES * TOP_K + offsets,
            (values - maximum) - log_sum,
            offsets < TILES * TOP_K,
        )


@triton.jit
def _raw_logprobs_rank_kernel(
    logits,
    rows,
    maxima,
    log_sums,
    sampled,
    ranks,
    row_stride,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    source = tl.load(rows + row).to(tl.int64)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(logits + source * row_stride + columns, columns < VOCAB, other=-float("inf"))
    # Compare normalized float32 values so rounding ties have the same rank semantics.
    normalized = (values - tl.load(maxima + row)) - tl.load(log_sums + row)
    rank = tl.sum(((columns < VOCAB) & (normalized > tl.load(sampled + row))).to(tl.int32), 0)
    tl.store(ranks + row * TILES + tile, rank)


@triton.jit
def _raw_logprobs_finish_kernel(
    candidates,
    candidate_ids,
    partial_ranks,
    ranks,
    top_values,
    top_tokens,
    TILES: tl.constexpr,
    TOP_K: tl.constexpr,
    VALID: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tiles = tl.arange(0, TILE_BLOCK)
    rank = tl.sum(tl.load(partial_ranks + row * TILES + tiles, tiles < TILES, other=0), 0)
    tl.store(ranks + row, rank)
    columns = tl.arange(0, BLOCK)
    values = tl.load(
        candidates + row * TILES * TOP_K + columns, columns < VALID, other=-float("inf")
    )
    available = columns < VALID
    for k in range(TOP_K):
        value = tl.max(tl.where(available, values, -float("inf")), 0)
        index = tl.min(
            tl.where(available & ((values == value) | (value != value)), columns, 2147483647), 0
        )
        token = tl.load(candidate_ids + row * TILES * TOP_K + index)
        tl.store(top_values + row * TOP_K + k, value)
        tl.store(top_tokens + row * TOP_K + k, token)
        available = available & (columns != index)


@triton.jit
def _raw_logprobs_direct_topk_kernel(
    top_values,
    top_tokens,
    rows,
    maxima,
    log_sums,
    partial_ranks,
    ranks,
    out_values,
    out_tokens,
    TOP_K: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(rows + row).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    values = tl.load(top_values + source * TOP_K + columns, columns < TOP_K, other=0.0)
    tokens = tl.load(top_tokens + source * TOP_K + columns, columns < TOP_K, other=0)
    values = (values - tl.load(maxima + row)) - tl.load(log_sums + row)
    tl.store(out_values + row * TOP_K + columns, values, columns < TOP_K)
    tl.store(out_tokens + row * TOP_K + columns, tokens, columns < TOP_K)
    tiles = tl.arange(0, TILE_BLOCK)
    rank = tl.sum(tl.load(partial_ranks + row * TILES + tiles, tiles < TILES, other=0), 0)
    tl.store(ranks + row, rank)


def _selected_raw_logprobs_tiled(
    logits: torch.Tensor,
    rows: torch.Tensor,
    sampled_tokens: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = rows.numel()
    vocab = logits.shape[1]
    # Retain only tile statistics and candidates, not a [rows, vocab] tensor.
    # Dense row coverage can use topk on the existing logits without a gather copy.
    # Small source batches benefit from filling the GPU; otherwise cap extra scans at 2x.
    direct_topk = top_k > 8 and (logits.shape[0] <= 32 or count * 2 >= logits.shape[0])
    candidate_k = 0 if direct_topk else top_k
    # Wider tiles limit candidate staging for small row sets.
    block = (1024 if count <= 16 else 512) if candidate_k > 8 else 4096
    tiles = triton.cdiv(vocab, block)
    options = dict(device=logits.device, dtype=torch.float32)
    partial_max = torch.empty((count, tiles), **options)
    partial_sum = torch.empty_like(partial_max)
    candidates = torch.empty((count, tiles * candidate_k), **options)
    candidate_ids = torch.empty_like(candidates, dtype=torch.int32)
    maxima = torch.empty((count,), **options)
    log_sums = torch.empty_like(maxima)
    sampled = torch.empty_like(maxima)
    ranks = torch.empty_like(partial_max, dtype=torch.int32)
    _raw_logprobs_partials_kernel[(count, tiles)](
        logits,
        rows,
        partial_max,
        partial_sum,
        candidates,
        candidate_ids,
        logits.stride(0),
        vocab,
        tiles,
        candidate_k,
        block,
    )
    _raw_logprobs_normalize_kernel[(count,)](
        logits,
        rows,
        sampled_tokens,
        partial_max,
        partial_sum,
        maxima,
        log_sums,
        sampled,
        candidates,
        logits.stride(0),
        tiles,
        candidate_k,
        triton.next_power_of_2(tiles),
        triton.next_power_of_2(max(1, tiles * candidate_k)),
    )
    _raw_logprobs_rank_kernel[(count, tiles)](
        logits,
        rows,
        maxima,
        log_sums,
        sampled,
        ranks,
        logits.stride(0),
        vocab,
        tiles,
        block,
    )
    if direct_topk:
        if (
            logits.is_contiguous()
            and logits.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and topk_module_ready()
        ):
            all_values, all_tokens = radix_topk_op(logits, top_k)
        else:
            all_values, all_tokens = torch.topk(logits, top_k, dim=-1)
        sampled_ranks = torch.empty_like(sampled, dtype=torch.int32)
        top_values = torch.empty((count, top_k), **options)
        top_tokens = torch.empty_like(top_values, dtype=torch.int32)
        _raw_logprobs_direct_topk_kernel[(count,)](
            all_values,
            all_tokens,
            rows,
            maxima,
            log_sums,
            ranks,
            sampled_ranks,
            top_values,
            top_tokens,
            top_k,
            tiles,
            triton.next_power_of_2(top_k),
            triton.next_power_of_2(tiles),
        )
        return sampled, sampled_ranks, top_values, top_tokens
    valid_candidates = (tiles - 1) * top_k + min(top_k, vocab - (tiles - 1) * block)
    if top_k <= 8:
        sampled_ranks = torch.empty_like(sampled, dtype=torch.int32)
        top_values = torch.empty((count, top_k), **options)
        top_tokens = torch.empty_like(top_values, dtype=torch.int32)
        _raw_logprobs_finish_kernel[(count,)](
            candidates,
            candidate_ids,
            ranks,
            sampled_ranks,
            top_values,
            top_tokens,
            tiles,
            top_k,
            valid_candidates,
            triton.next_power_of_2(tiles),
            triton.next_power_of_2(max(1, valid_candidates)),
        )
        return sampled, sampled_ranks, top_values, top_tokens
    candidates = candidates[:, :valid_candidates]
    candidate_ids = candidate_ids[:, :valid_candidates]
    top_values, indices = torch.topk(candidates, top_k, dim=-1)
    top_tokens = candidate_ids.gather(1, indices)
    return sampled, ranks.sum(-1, dtype=torch.int32), top_values, top_tokens


def selected_raw_logprobs(
    logits: torch.Tensor,
    rows: torch.Tensor,
    sampled_tokens: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute selected raw logprobs without a full-vocabulary output tensor.

    Args:
        logits: CUDA float32 scores of shape [input_rows, vocab], with unit last stride.
        rows: Contiguous CUDA int32 or int64 source indices of shape [rows].
        sampled_tokens: Contiguous CUDA int32 or int64 token IDs of shape [rows].
        top_k: Number of candidates to return, between zero and the vocabulary size.

    Returns:
        Sampled float32 logprobs and int32 zero-based ranks, both [rows], followed
        by float32 top logprobs and int32 token IDs, both [rows, top_k]. Ranks count
        strictly greater logprobs; ties among top candidates are unordered.
    """
    if not 0 <= top_k <= logits.shape[1]:
        raise ValueError("top_k must be between zero and the vocabulary size")
    count = rows.numel()
    if count and logits.shape[1] > 4096:
        return _selected_raw_logprobs_tiled(logits, rows, sampled_tokens, top_k)
    values = torch.empty((count,), dtype=torch.float32, device=logits.device)
    ranks = torch.empty((count,), dtype=torch.int32, device=logits.device)
    top_values = torch.empty((count, top_k), dtype=torch.float32, device=logits.device)
    top_tokens = torch.empty((count, top_k), dtype=torch.int32, device=logits.device)
    if count:
        block = triton.next_power_of_2(logits.shape[1])
        _selected_raw_logprobs_kernel[(count,)](
            logits=logits,
            rows=rows,
            sampled_tokens=sampled_tokens,
            sampled_values=values,
            sampled_ranks=ranks,
            top_values=top_values,
            top_tokens=top_tokens,
            row_stride=logits.stride(0),
            VOCAB=logits.shape[1],
            TOP_K=top_k,
            BLOCK=block,
            num_warps=min(32, max(4, block // 4096)),
        )
    return values, ranks, top_values, top_tokens


@triton.jit
def _store_selected_logprobs_kernel(
    processed_values,
    processed_ranks,
    processed_top_values,
    processed_top_tokens,
    raw_values,
    raw_ranks,
    raw_top_values,
    raw_top_tokens,
    sampled_tokens,
    destinations,
    out_values,
    out_ranks,
    out_tokens,
    out_top_values,
    out_top_tokens,
    value_stride,
    rank_stride,
    token_stride,
    top_value_stride,
    top_token_stride,
    processed_rows,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    destination = tl.load(destinations + row)
    columns = tl.arange(0, BLOCK)
    if row < processed_rows:
        value = tl.load(processed_values + row)
        rank = tl.load(processed_ranks + row).to(tl.int32)
        tops = tl.load(processed_top_values + row * TOP_K + columns, columns < TOP_K, other=0.0)
        ids = tl.load(processed_top_tokens + row * TOP_K + columns, columns < TOP_K, other=0).to(
            tl.int32
        )
    else:
        raw_row = row - processed_rows
        value = tl.load(raw_values + raw_row)
        rank = tl.load(raw_ranks + raw_row).to(tl.int32)
        tops = tl.load(raw_top_values + raw_row * TOP_K + columns, columns < TOP_K, other=0.0)
        ids = tl.load(raw_top_tokens + raw_row * TOP_K + columns, columns < TOP_K, other=0).to(
            tl.int32
        )
    tl.store(out_values + destination * value_stride, value)
    tl.store(out_ranks + destination * rank_stride, rank)
    tl.store(out_tokens + destination * token_stride, tl.load(sampled_tokens + row))
    tl.store(out_top_values + destination * top_value_stride + columns, tops, columns < TOP_K)
    tl.store(out_top_tokens + destination * top_token_stride + columns, ids, columns < TOP_K)


def store_selected_logprobs(
    processed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    processed_rows: int,
    sampled_tokens: torch.Tensor,
    destinations: torch.Tensor,
    out_values: torch.Tensor,
    out_ranks: torch.Tensor,
    out_tokens: torch.Tensor,
    out_top_values: torch.Tensor,
    out_top_tokens: torch.Tensor,
    top_k: int,
) -> None:
    """Scatter selected results in processed-then-raw order into slot-major storage.

    Each input tuple contains values/ranks [rows] and top values/IDs [rows, top_k].
    An unused partition may alias the other tuple. destinations and sampled_tokens
    are contiguous integer vectors [total_rows].
    Output vectors and matrices may have strided rows; their last dimensions are
    respectively flattened slot/step and contiguous candidate positions.
    """
    _store_selected_logprobs_kernel[(destinations.numel(),)](
        *processed,
        *raw,
        sampled_tokens,
        destinations,
        out_values,
        out_ranks,
        out_tokens,
        out_top_values,
        out_top_tokens,
        out_values.stride(0),
        out_ranks.stride(0),
        out_tokens.stride(0),
        out_top_values.stride(0),
        out_top_tokens.stride(0),
        processed_rows,
        top_k,
        triton.next_power_of_2(max(32, top_k)),
    )


@triton.jit
def _sparse_embedding_bias_add_kernel(
    output_ptr,
    output_rows_ptr,
    entry_addrs_ptr,
    entry_counts_ptr,
    stride_output_row,
    BLOCK: tl.constexpr,
):
    pair = tl.program_id(0)
    tile = tl.program_id(1)
    count = tl.load(entry_counts_ptr + pair).to(tl.int64)
    tile_start = tile * BLOCK
    if tile_start < count:
        dst_row = tl.load(output_rows_ptr + pair).to(tl.int64)
        offset = tile_start + tl.arange(0, BLOCK)
        mask = offset < count
        base_addr = tl.load(entry_addrs_ptr + pair)
        token_ids_ptr = base_addr.to(tl.pointer_type(tl.int32))
        # Values immediately follow token IDs in the packed 4-byte-aligned buffer.
        values_ptr = (base_addr + count * 4).to(tl.pointer_type(tl.float32))
        tok = tl.load(token_ids_ptr + offset, mask=mask, other=0).to(tl.int64)
        bias = tl.load(values_ptr + offset, mask=mask, other=0.0)
        out_ptrs = output_ptr + dst_row * stride_output_row + tok
        val = tl.load(out_ptrs, mask=mask, other=0.0)
        tl.store(out_ptrs, (val.to(tl.float32) + bias).to(val.dtype), mask=mask)


def sparse_embedding_bias_add(
    *,
    output_cuda: torch.Tensor,
    output_rows_cuda: torch.Tensor,
    entry_addrs_cuda: torch.Tensor,
    entry_counts_cuda: torch.Tensor,
    max_entries: int,
) -> None:
    """Add per-row packed sparse biases into ``output_cuda`` in place.

    Each entry in ``entry_addrs_cuda`` points to a device allocation holding
    ``count`` int32 token IDs immediately followed by ``count`` float32 bias
    values. The caller must keep those allocations alive and record their use
    on the current CUDA stream.

    Args:
        output_cuda: Target logits ``[total_rows, vocab]`` with unit last stride, modified in place.
        output_rows_cuda: Contiguous 1-D int32/int64 destination row indices ``[num_rows]``,
            all distinct.
        entry_addrs_cuda: Contiguous 1-D int64 device pointers ``[num_rows]``.
        entry_counts_cuda: Contiguous 1-D int32/int64 entry counts ``[num_rows]``.
        max_entries: Host upper bound on ``entry_counts_cuda`` for grid sizing.
    """
    num_rows = output_rows_cuda.numel()
    if num_rows == 0 or max_entries <= 0:
        return
    assert output_cuda.stride(1) == 1, "output_cuda must have unit last stride"
    assert output_rows_cuda.is_contiguous()
    assert entry_addrs_cuda.is_contiguous()
    assert entry_counts_cuda.is_contiguous()
    assert entry_addrs_cuda.numel() == num_rows
    assert entry_counts_cuda.numel() == num_rows
    block = 1024 if max_entries >= 1024 else max(32, triton.next_power_of_2(max_entries))
    tiles = triton.cdiv(max_entries, block)
    _sparse_embedding_bias_add_kernel[(num_rows, tiles)](
        output_cuda,
        output_rows_cuda,
        entry_addrs_cuda,
        entry_counts_cuda,
        output_cuda.stride(0),
        BLOCK=block,
    )


@triton.jit(
    do_not_specialize=(
        "stride_ci_slot",
        "stride_ci_beam",
        "stride_tok_slot",
        "stride_tok_beam",
        "stride_lp_slot",
        "stride_lp_beam",
        "max_beam_width",
        "max_seq_len",
        "max_generated",
        "out_beams",
    )
)
def _gather_beam_histories_kernel(
    cache_indirection_ptr,
    original_tokens_ptr,
    original_log_probs_ptr,
    slots_ptr,
    prompt_lens_ptr,
    out_tokens_ptr,
    out_log_probs_ptr,
    stride_ci_slot,
    stride_ci_beam,
    stride_tok_slot,
    stride_tok_beam,
    stride_lp_slot,
    stride_lp_beam,
    max_beam_width,
    max_seq_len,
    max_generated,
    out_beams,
    HAS_LOG_PROBS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    beam = tl.program_id(1)
    tile = tl.program_id(2)
    slot = tl.load(slots_ptr + req).to(tl.int64)
    prompt_len = tl.load(prompt_lens_ptr + req).to(tl.int64)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < max_generated
    positions = tl.maximum(tl.minimum(prompt_len + offsets, max_seq_len - 1), 0)
    ci_ptrs = cache_indirection_ptr + slot * stride_ci_slot + beam * stride_ci_beam + positions
    src_beam = tl.load(ci_ptrs, mask=mask, other=0).to(tl.int64)
    src_beam = tl.maximum(tl.minimum(src_beam, max_beam_width - 1), 0)
    tok = tl.load(
        original_tokens_ptr + slot * stride_tok_slot + src_beam * stride_tok_beam + positions,
        mask=mask,
        other=0,
    )
    out_base = (req.to(tl.int64) * out_beams + beam) * max_generated + offsets.to(tl.int64)
    tl.store(out_tokens_ptr + out_base, tok, mask=mask)
    if HAS_LOG_PROBS:
        lp = tl.load(
            original_log_probs_ptr + slot * stride_lp_slot + src_beam * stride_lp_beam + positions,
            mask=mask,
            other=0.0,
        )
        tl.store(out_log_probs_ptr + out_base, lp, mask=mask)


def gather_beam_histories(
    *,
    cache_indirection: torch.Tensor,
    original_tokens: torch.Tensor,
    slots: torch.Tensor,
    prompt_lens: torch.Tensor,
    num_beams: int,
    max_generated: int,
    original_log_probs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Gather each request's active-beam generated window through ``cache_indirection``.

    Produces ``[requests, num_beams, max_generated]`` tensors where column ``t``
    of row ``i`` is ``original_tokens[slots[i], src_beam, min(prompt_lens[i] + t,
    max_seq_len - 1)]`` with ``src_beam = clamp(cache_indirection[slots[i], beam,
    pos], 0, max_beam_width - 1)``. When ``original_log_probs`` is provided, the
    matching log-probs are gathered in the same kernel launch.
    """
    num_requests = slots.numel()
    device = original_tokens.device
    max_generated = max(max_generated, 0)
    out_tokens = torch.empty(
        (num_requests, num_beams, max_generated),
        dtype=original_tokens.dtype,
        device=device,
    )
    out_log_probs: Optional[torch.Tensor] = None
    if original_log_probs is not None:
        out_log_probs = torch.empty(
            (num_requests, num_beams, max_generated),
            dtype=original_log_probs.dtype,
            device=device,
        )
    if num_requests == 0 or num_beams == 0 or max_generated <= 0:
        return out_tokens, out_log_probs

    assert cache_indirection.stride(2) == 1, "cache_indirection must have unit last stride"
    assert original_tokens.stride(2) == 1, "original_tokens must have unit last stride"
    assert slots.is_contiguous() and prompt_lens.is_contiguous()
    if original_log_probs is not None:
        assert original_log_probs.stride(2) == 1, "original_log_probs must have unit last stride"

    if device.type != "cuda":
        # CPU fallback for cpu_only unit tests.
        positions = prompt_lens[:, None] + torch.arange(max_generated, device=device)
        positions.clamp_(min=0, max=original_tokens.size(2) - 1)
        slot_index = slots[:, None, None]
        position_index = positions[:, None, :]
        beam_index = torch.arange(num_beams, device=device)[None, :, None]
        ind = cache_indirection[slot_index, beam_index, position_index].long()
        ind.clamp_(0, original_tokens.size(1) - 1)
        out_tokens.copy_(original_tokens[slot_index, ind, position_index])
        if original_log_probs is not None and out_log_probs is not None:
            out_log_probs.copy_(original_log_probs[slot_index, ind, position_index])
        return out_tokens, out_log_probs

    # Fixed BLOCK with do_not_specialize compiles one binary across all
    # generation lengths instead of triggering JIT stalls at each power-of-2
    # or divisibility boundary mid-generation.
    block = 256
    tiles = triton.cdiv(max_generated, block)
    _gather_beam_histories_kernel[(num_requests, num_beams, tiles)](
        cache_indirection,
        original_tokens,
        original_log_probs if original_log_probs is not None else original_tokens,
        slots,
        prompt_lens,
        out_tokens,
        out_log_probs if out_log_probs is not None else out_tokens,
        cache_indirection.stride(0),
        cache_indirection.stride(1),
        original_tokens.stride(0),
        original_tokens.stride(1),
        original_log_probs.stride(0) if original_log_probs is not None else 0,
        original_log_probs.stride(1) if original_log_probs is not None else 0,
        original_tokens.size(1),
        original_tokens.size(2),
        max_generated,
        num_beams,
        HAS_LOG_PROBS=original_log_probs is not None,
        BLOCK=block,
    )
    return out_tokens, out_log_probs


@triton.jit(do_not_specialize=("row_stride", "vocab_size", "num_rows"))
def _streaming_prompt_logprobs_kernel(
    logits_ptr,
    targets_ptr,
    out_target_lp_ptr,
    out_target_rank_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    row_stride,
    vocab_size,
    num_rows,
    HAS_TARGETS: tl.constexpr,
    NORMALIZED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    row_ptr = logits_ptr + row.to(tl.int64) * row_stride

    if HAS_TARGETS:
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        tgt_val = tl.load(row_ptr + tgt).to(tl.float32)
        gt_count = tl.full((), 0, tl.int32)
    else:
        tgt_val = tl.full((), 0.0, tl.float32)
        gt_count = tl.full((), 0, tl.int32)

    m = tl.full((), -float("inf"), tl.float32)
    s = tl.full((), 0.0, tl.float32)

    if NORMALIZED:
        m = tl.full((), 0.0, tl.float32)
        log_sum = tl.full((), 0.0, tl.float32)
        if HAS_TARGETS:
            for start in range(0, vocab_size, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < vocab_size
                vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                gt_count += tl.sum((mask & (vals > tgt_val)).to(tl.int32), 0)
    else:
        for start in range(0, vocab_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < vocab_size
            vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            tile_max = tl.max(vals, 0)
            new_m = tl.maximum(m, tile_max)
            scale_old = tl.where(m == -float("inf"), 0.0, tl.exp(m - new_m))
            tile_exp = tl.where(new_m == -float("inf"), 0.0, tl.exp(vals - new_m))
            s = s * scale_old + tl.sum(tl.where(mask, tile_exp, 0.0), 0)
            m = new_m
        log_sum = tl.log(s)
        if HAS_TARGETS:
            # Compare normalized FP32 logprobs after computing row stats so ties
            # created by FP32 normalization rounding match F.log_softmax parity.
            target_lp = (tgt_val - m) - log_sum
            for start in range(0, vocab_size, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < vocab_size
                vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                norm_vals = (vals - m) - log_sum
                gt_count += tl.sum((mask & (norm_vals > target_lp)).to(tl.int32), 0)

    tl.store(out_max_ptr + row, m)
    tl.store(out_log_sum_ptr + row, log_sum)
    if HAS_TARGETS:
        lp = tgt_val if NORMALIZED else (tgt_val - m) - log_sum
        tl.store(out_target_lp_ptr + row, lp)
        tl.store(out_target_rank_ptr + row, gt_count + 1)


def streaming_prompt_logprobs(
    logits: torch.Tensor,
    targets: torch.Tensor | None,
    *,
    normalized: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Compute per-row log-softmax normalization stats, target logprob, and 1-based rank.

    Streams over the vocabulary in a single pass per row without materializing
    a ``[rows, vocab]`` FP32 log-softmax buffer.

    Args:
        logits: CUDA floating-point tensor of shape ``[rows, vocab]`` with unit last stride.
        targets: Optional contiguous CUDA int64/int32 tensor of shape ``[rows]`` containing
            target token IDs in ``[0, vocab)``.
        normalized: Whether ``logits`` already hold log probabilities.

    Returns:
        ``(target_logprobs, target_ranks, row_max, row_log_sum)`` on ``logits.device``.
        ``target_logprobs`` (float32) and ``target_ranks`` (int32, 1-based) are None
        when ``targets`` is None. ``row_max`` and ``row_log_sum`` (float32, ``[rows]``)
        satisfy ``log_softmax(x) = (x - row_max) - row_log_sum`` (and are 0 when
        ``normalized=True``).
    """
    rows, vocab = logits.shape
    device = logits.device
    has_targets = targets is not None
    out_lp = torch.empty((rows,), dtype=torch.float32, device=device) if has_targets else None
    out_rank = torch.empty((rows,), dtype=torch.int32, device=device) if has_targets else None
    out_max = torch.empty((rows,), dtype=torch.float32, device=device)
    out_log_sum = torch.empty((rows,), dtype=torch.float32, device=device)
    if rows == 0 or vocab == 0:
        return out_lp, out_rank, out_max, out_log_sum
    assert logits.is_cuda, "streaming_prompt_logprobs requires a CUDA tensor"
    assert logits.stride(1) == 1, "logits must have unit last stride"
    if targets is not None:
        assert targets.is_contiguous() and targets.numel() == rows
    dummy_i64 = out_max if targets is None else targets
    dummy_lp = out_max if out_lp is None else out_lp
    dummy_rank = out_max if out_rank is None else out_rank
    _streaming_prompt_logprobs_kernel[(rows,)](
        logits,
        dummy_i64,
        dummy_lp,
        dummy_rank,
        out_max,
        out_log_sum,
        logits.stride(0),
        vocab,
        rows,
        HAS_TARGETS=has_targets,
        NORMALIZED=normalized,
        BLOCK=4096,
        num_warps=8,
    )
    return out_lp, out_rank, out_max, out_log_sum
