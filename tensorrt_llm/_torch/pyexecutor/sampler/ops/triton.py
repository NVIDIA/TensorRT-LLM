# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for finish reasons, stop words, embedding bias, beam gather, and logprobs."""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = [
    "MAX_FUSED_ELEMENTS_PER_REQUEST",
    "fused_write_finish_reasons",
    "fused_beam_log_softmax_topk",
    "fused_cba_step_and_writeback",
    "compact_stop_words",
    "reorder_compact_stop_word_history",
    "sparse_embedding_bias_add",
    "gather_beam_histories",
    "selected_processed_logprobs",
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
    first_finish_reasons_ptr,
    pending_harvest_ptr,
    stride_reasons_token,
    stride_reasons_slot,
    stride_reasons_beam,
    stride_tokens_token,
    stride_tokens_slot,
    stride_tokens_beam,
    stride_first_slot,
    stride_first_beam,
    stride_harvest_slot,
    stride_harvest_beam,
    beam_width: tl.constexpr,
    num_elements: tl.constexpr,
    not_finished: tl.constexpr,
    length: tl.constexpr,
    end_id: tl.constexpr,
    TRACK_FIRST: tl.constexpr,
    TRACK_HARVEST: tl.constexpr,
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
    is_end_id = (request_end_id >= 0) & (tokens == request_end_id)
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
    if TRACK_FIRST:
        # Beam search always has max_tokens == 1, so token_index == 0 and
        # offsets == beam_index.
        first_ptrs = (
            first_finish_reasons_ptr + slot * stride_first_slot + beam_index * stride_first_beam
        )
        prev_first = tl.load(first_ptrs, mask=mask, other=not_finished)
        was_unfinished = prev_first == not_finished
        updated_first = tl.where(was_unfinished, reasons, prev_first)
        tl.store(first_ptrs, updated_first.to(first_finish_reasons_ptr.dtype.element_ty), mask=mask)
        if TRACK_HARVEST:
            harvest_ptrs = (
                pending_harvest_ptr + slot * stride_harvest_slot + beam_index * stride_harvest_beam
            )
            prev_harvest = tl.load(harvest_ptrs, mask=mask, other=0) != 0
            newly_finished = was_unfinished & (reasons != not_finished)
            tl.store(
                harvest_ptrs,
                (prev_harvest | newly_finished).to(pending_harvest_ptr.dtype.element_ty),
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
    first_finish_reasons: Optional[torch.Tensor] = None,
    pending_harvest: Optional[torch.Tensor] = None,
) -> None:
    """Write end-ID and maximum-length reasons without intermediate tensors.

    When ``first_finish_reasons`` (and optionally ``pending_harvest``) are
    provided with ``max_tokens == 1``, updates them in the same kernel launch.
    """
    num_requests = seq_slots.shape[0]
    track_first = first_finish_reasons is not None
    track_harvest = track_first and pending_harvest is not None
    if track_first:
        assert max_tokens == 1, "first_finish_reasons fusion requires max_tokens == 1"
    num_elements, block, num_warps = _launch_shape(max_tokens, beam_width)
    _finish_reasons_kernel[(num_requests,)](
        finish_reasons,
        new_tokens,
        seq_slots,
        seq_lens,
        max_lengths,
        end_ids,
        first_finish_reasons if first_finish_reasons is not None else finish_reasons,
        pending_harvest if pending_harvest is not None else finish_reasons,
        finish_reasons.stride(0),
        finish_reasons.stride(1),
        finish_reasons.stride(2),
        new_tokens.stride(0),
        new_tokens.stride(1),
        new_tokens.stride(2),
        first_finish_reasons.stride(0) if first_finish_reasons is not None else 0,
        first_finish_reasons.stride(1) if first_finish_reasons is not None else 0,
        pending_harvest.stride(0) if pending_harvest is not None else 0,
        pending_harvest.stride(1) if pending_harvest is not None else 0,
        beam_width=beam_width,
        num_elements=num_elements,
        not_finished=not_finished_value,
        length=length_value,
        end_id=end_id_value,
        TRACK_FIRST=track_first,
        TRACK_HARVEST=track_harvest,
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
    values = tl.load(
        logits + source * row_stride + columns, columns < VOCAB, other=-float("inf")
    ).to(tl.float32)
    maximum = tl.max(values, 0)
    shifted = values - maximum
    log_sum = tl.log(tl.sum(tl.exp(shifted), 0))
    logprobs = shifted - log_sum
    sampled = (tl.load(logits + source * row_stride + token).to(tl.float32) - maximum) - log_sum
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
    values = tl.load(
        logits + source * row_stride + columns, columns < VOCAB, other=-float("inf")
    ).to(tl.float32)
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
    value = tl.load(logits + source * row_stride + token).to(tl.float32)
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
    values = tl.load(
        logits + source * row_stride + columns, columns < VOCAB, other=-float("inf")
    ).to(tl.float32)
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
    values = tl.load(top_values + source * TOP_K + columns, columns < TOP_K, other=0.0).to(
        tl.float32
    )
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
        logits: CUDA float32, bfloat16, or float16 scores of shape [input_rows, vocab],
            with unit last stride. All reductions and normalization run in float32.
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
def _processed_logprobs_max_kernel(
    logits,
    probs,
    rows,
    temperatures,
    partial_max,
    partial_argmax,
    logits_row_stride,
    probs_row_stride,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    source = tl.load(rows + row).to(tl.int64) if HAS_ROWS else row.to(tl.int64)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    valid = columns < VOCAB
    values = tl.load(logits + source * logits_row_stride + columns, valid, other=-float("inf")).to(
        tl.float32
    )
    if HAS_TEMP:
        values = tl.div_rn(values, tl.load(temperatures + row).to(tl.float32))
    prob_vals = tl.load(probs + source * probs_row_stride + columns, valid, other=0.0).to(
        tl.float32
    )
    active = valid & (prob_vals > 0.0)
    active_values = tl.where(active, values, -float("inf"))
    maximum = tl.max(active_values, 0)
    is_max = active & ((active_values == maximum) | (maximum != maximum))
    argmax = tl.min(tl.where(is_max, columns, 2147483647), 0)
    tl.store(partial_max + row * TILES + tile, maximum)
    tl.store(partial_argmax + row * TILES + tile, argmax)


@triton.jit
def _processed_logprobs_offset_kernel(
    logits,
    probs,
    rows,
    temperatures,
    sampled_tokens,
    partial_max,
    partial_argmax,
    offsets,
    sampled_values,
    logits_row_stride,
    probs_row_stride,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(rows + row).to(tl.int64) if HAS_ROWS else row.to(tl.int64)
    tiles = tl.arange(0, BLOCK)
    valid = tiles < TILES
    local_max = tl.load(partial_max + row * TILES + tiles, valid, other=-float("inf"))
    local_argmax = tl.load(partial_argmax + row * TILES + tiles, valid, other=2147483647)
    has_active = valid & (local_argmax < VOCAB)
    maximum = tl.max(tl.where(has_active, local_max, -float("inf")), 0)
    is_max = has_active & ((local_max == maximum) | (maximum != maximum))
    best_tile = tl.min(tl.where(is_max, tiles, 2147483647), 0)
    best_col = tl.load(partial_argmax + row * TILES + best_tile, best_tile < TILES, other=-1).to(
        tl.int64
    )
    col_ok = (best_col >= 0) & (best_col < VOCAB)
    max_prob = tl.load(probs + source * probs_row_stride + best_col, col_ok, other=0.0).to(
        tl.float32
    )
    offset = tl.where(col_ok, tl.log(max_prob) - maximum, -float("inf"))
    tl.store(offsets + row, offset)

    tok = tl.load(sampled_tokens + row).to(tl.int64)
    tok_ok = (tok >= 0) & (tok < VOCAB)
    tok_prob = tl.load(probs + source * probs_row_stride + tok, tok_ok, other=0.0).to(tl.float32)
    tok_logit = tl.load(logits + source * logits_row_stride + tok, tok_ok, other=-float("inf")).to(
        tl.float32
    )
    if HAS_TEMP:
        tok_logit = tl.div_rn(tok_logit, tl.load(temperatures + row).to(tl.float32))
    sampled_val = tl.where(tok_ok & (tok_prob > 0.0), tok_logit + offset, -float("inf"))
    tl.store(sampled_values + row, sampled_val)


@triton.jit
def _processed_logprobs_select_tile_kernel(
    logits,
    probs,
    rows,
    temperatures,
    offsets,
    sampled_values,
    partial_ranks,
    candidates,
    candidate_ids,
    logits_row_stride,
    probs_row_stride,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    source = tl.load(rows + row).to(tl.int64) if HAS_ROWS else row.to(tl.int64)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    valid = columns < VOCAB
    values = tl.load(logits + source * logits_row_stride + columns, valid, other=-float("inf")).to(
        tl.float32
    )
    if HAS_TEMP:
        values = tl.div_rn(values, tl.load(temperatures + row).to(tl.float32))
    prob_vals = tl.load(probs + source * probs_row_stride + columns, valid, other=0.0).to(
        tl.float32
    )
    offset = tl.load(offsets + row)
    logprobs = tl.where(prob_vals == 0.0, -float("inf"), values + offset)
    sampled = tl.load(sampled_values + row)
    rank = tl.sum((valid & (logprobs > sampled)).to(tl.int32), 0)
    tl.store(partial_ranks + row * TILES + tile, rank)
    if TOP_K > 8:
        bits = logprobs.to(tl.uint32, bitcast=True)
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
        idxs = tl.arange(0, SORT_K)
        destination = (row * TILES + tile) * TOP_K + idxs
        tl.store(candidates + destination, sorted_values, idxs < TOP_K)
        tl.store(candidate_ids + destination, sorted_ids, idxs < TOP_K)
    elif TOP_K >= 3:
        bits = logprobs.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - columns.to(tl.uint64))
        keys = tl.where(valid, keys, 0)
        for k in range(TOP_K):
            key = tl.max(keys, 0)
            ordered_value = (key >> 32).to(tl.uint32)
            value_bits = tl.where(
                (ordered_value & 0x80000000) != 0, ordered_value ^ 0x80000000, ~ordered_value
            )
            value = value_bits.to(tl.float32, bitcast=True)
            index = (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)
            dst = (row * TILES + tile) * TOP_K + k
            tl.store(candidates + dst, value)
            tl.store(candidate_ids + dst, index)
            keys = tl.where(columns == index, 0, keys)
    elif TOP_K > 0:
        available = valid
        for k in range(TOP_K):
            value = tl.max(tl.where(available, logprobs, -float("inf")), 0)
            index = tl.min(
                tl.where(available & ((logprobs == value) | (value != value)), columns, 2147483647),
                0,
            )
            dst = (row * TILES + tile) * TOP_K + k
            tl.store(candidates + dst, value)
            tl.store(candidate_ids + dst, index)
            available = available & (columns != index)


@triton.jit
def _selected_processed_logprobs_kernel(
    logits,
    probs,
    rows,
    temperatures,
    sampled_tokens,
    sampled_values,
    sampled_ranks,
    top_values,
    top_tokens,
    logits_row_stride,
    probs_row_stride,
    VOCAB: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(rows + row).to(tl.int64) if HAS_ROWS else row.to(tl.int64)
    token = tl.load(sampled_tokens + row).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < VOCAB
    values = tl.load(logits + source * logits_row_stride + columns, valid, other=-float("inf")).to(
        tl.float32
    )
    if HAS_TEMP:
        values = tl.div_rn(values, tl.load(temperatures + row).to(tl.float32))
    prob_vals = tl.load(probs + source * probs_row_stride + columns, valid, other=0.0).to(
        tl.float32
    )
    active = valid & (prob_vals > 0.0)
    active_values = tl.where(active, values, -float("inf"))
    maximum = tl.max(active_values, 0)
    is_max = active & ((active_values == maximum) | (maximum != maximum))
    argmax = tl.min(tl.where(is_max, columns, 2147483647), 0).to(tl.int64)
    col_ok = (argmax >= 0) & (argmax < VOCAB)
    max_prob = tl.load(probs + source * probs_row_stride + argmax, col_ok, other=0.0).to(tl.float32)
    offset = tl.where(col_ok, tl.log(max_prob) - maximum, -float("inf"))
    logprobs = tl.where(prob_vals == 0.0, -float("inf"), values + offset)

    tok_ok = (token >= 0) & (token < VOCAB)
    tok_prob = tl.load(probs + source * probs_row_stride + token, tok_ok, other=0.0).to(tl.float32)
    tok_logit = tl.load(
        logits + source * logits_row_stride + token, tok_ok, other=-float("inf")
    ).to(tl.float32)
    if HAS_TEMP:
        tok_logit = tl.div_rn(tok_logit, tl.load(temperatures + row).to(tl.float32))
    sampled = tl.where(tok_ok & (tok_prob > 0.0), tok_logit + offset, -float("inf"))
    rank = tl.sum((valid & (logprobs > sampled)).to(tl.int32), 0)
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
        idxs = tl.arange(0, SORT_K)
        tl.store(top_values + row * TOP_K + idxs, bits.to(tl.float32, bitcast=True), idxs < TOP_K)
        tl.store(top_tokens + row * TOP_K + idxs, 0xFFFFFFFF - (keys & 0xFFFFFFFF), idxs < TOP_K)
    else:
        available = valid
        for k in range(TOP_K):
            value = tl.max(tl.where(available, logprobs, -float("inf")), 0)
            index = tl.min(
                tl.where(available & ((logprobs == value) | (value != value)), columns, 2147483647),
                0,
            )
            tl.store(top_values + row * TOP_K + k, value)
            tl.store(top_tokens + row * TOP_K + k, index)
            available = available & (columns != index)


def selected_processed_logprobs(
    logits: torch.Tensor,
    probs: torch.Tensor,
    sampled_tokens: torch.Tensor,
    top_k: int,
    *,
    temperatures: Optional[torch.Tensor] = None,
    rows: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute selected processed logprobs without materializing a full-vocabulary buffer.

    Reconstructs processed logprobs on the fly from ``logits``, ``probs``, and optional
    per-row ``temperatures``:

        scaled = logits.float() / temperatures  (if temperatures is not None)
        offset = log(probs[argmax(scaled)]) - max(scaled)
        logprobs = where(probs == 0, -inf, scaled + offset)

    Args:
        logits: CUDA float32, bfloat16, or float16 scores of shape ``[input_rows, vocab]``
            with unit last stride.
        probs: CUDA float32 filtered probabilities of shape ``[input_rows, vocab]``
            with unit last stride.
        sampled_tokens: Contiguous CUDA int32 or int64 token IDs of shape ``[count]``.
        top_k: Number of top candidates to return, between 0 and ``vocab``.
        temperatures: Optional contiguous CUDA float32 per-selected-row temperatures
            of shape ``[count]``.
        rows: Optional contiguous CUDA int32 or int64 source row indices of shape
            ``[count]`` into ``logits`` and ``probs``. When ``None``, all ``input_rows``
            are processed in order.

    Returns:
        Sampled float32 logprobs and int32 zero-based ranks, both ``[count]``, followed
        by float32 top logprobs and int32 token IDs, both ``[count, top_k]``.
    """
    vocab = logits.shape[1]
    if not 0 <= top_k <= vocab:
        raise ValueError("top_k must be between zero and the vocabulary size")
    assert logits.shape == probs.shape, f"logits {logits.shape} != probs {probs.shape}"
    assert logits.stride(1) == 1 and probs.stride(1) == 1
    count = sampled_tokens.numel()
    options = dict(device=logits.device, dtype=torch.float32)
    if count == 0:
        return (
            torch.empty((0,), **options),
            torch.empty((0,), device=logits.device, dtype=torch.int32),
            torch.empty((0, top_k), **options),
            torch.empty((0, top_k), device=logits.device, dtype=torch.int32),
        )
    has_rows = rows is not None
    rows_arg = rows if rows is not None else sampled_tokens
    has_temp = temperatures is not None
    temp_arg = (
        temperatures.reshape(-1).contiguous()
        if temperatures is not None
        else torch.empty((1,), **options)
    )
    if vocab <= 4096:
        values = torch.empty((count,), **options)
        ranks = torch.empty((count,), device=logits.device, dtype=torch.int32)
        top_values = torch.empty((count, top_k), **options)
        top_tokens = torch.empty((count, top_k), device=logits.device, dtype=torch.int32)
        block = triton.next_power_of_2(vocab)
        _selected_processed_logprobs_kernel[(count,)](
            logits=logits,
            probs=probs,
            rows=rows_arg,
            temperatures=temp_arg,
            sampled_tokens=sampled_tokens,
            sampled_values=values,
            sampled_ranks=ranks,
            top_values=top_values,
            top_tokens=top_tokens,
            logits_row_stride=logits.stride(0),
            probs_row_stride=probs.stride(0),
            VOCAB=vocab,
            TOP_K=top_k,
            HAS_ROWS=has_rows,
            HAS_TEMP=has_temp,
            BLOCK=block,
            num_warps=min(32, max(4, block // 4096)),
        )
        return values, ranks, top_values, top_tokens

    # Tiled path for vocab > 4096: retain only tile statistics and candidates,
    # never a [count, vocab] float32 buffer.
    max_block = 4096
    max_tiles = triton.cdiv(vocab, max_block)
    partial_max = torch.empty((count, max_tiles), **options)
    partial_argmax = torch.empty((count, max_tiles), device=logits.device, dtype=torch.int32)
    offsets = torch.empty((count,), **options)
    sampled = torch.empty((count,), **options)
    _processed_logprobs_max_kernel[(count, max_tiles)](
        logits,
        probs,
        rows_arg,
        temp_arg,
        partial_max,
        partial_argmax,
        logits.stride(0),
        probs.stride(0),
        vocab,
        max_tiles,
        has_rows,
        has_temp,
        max_block,
    )
    _processed_logprobs_offset_kernel[(count,)](
        logits,
        probs,
        rows_arg,
        temp_arg,
        sampled_tokens,
        partial_max,
        partial_argmax,
        offsets,
        sampled,
        logits.stride(0),
        probs.stride(0),
        vocab,
        max_tiles,
        has_rows,
        has_temp,
        triton.next_power_of_2(max_tiles),
    )
    del partial_max, partial_argmax

    select_block = (1024 if count <= 16 else 512) if top_k > 8 else 4096
    if top_k > 8:
        select_block = max(select_block, triton.next_power_of_2(top_k))
    select_tiles = triton.cdiv(vocab, select_block)
    partial_ranks = torch.empty((count, select_tiles), device=logits.device, dtype=torch.int32)
    candidates = torch.empty((count, select_tiles * top_k), **options)
    candidate_ids = torch.empty(
        (count, select_tiles * top_k), device=logits.device, dtype=torch.int32
    )
    _processed_logprobs_select_tile_kernel[(count, select_tiles)](
        logits,
        probs,
        rows_arg,
        temp_arg,
        offsets,
        sampled,
        partial_ranks,
        candidates,
        candidate_ids,
        logits.stride(0),
        probs.stride(0),
        vocab,
        select_tiles,
        top_k,
        has_rows,
        has_temp,
        select_block,
    )
    if top_k == 0:
        return (
            sampled,
            partial_ranks.sum(-1, dtype=torch.int32),
            torch.empty((count, 0), **options),
            torch.empty((count, 0), device=logits.device, dtype=torch.int32),
        )
    valid_candidates = (select_tiles - 1) * top_k + min(
        top_k, vocab - (select_tiles - 1) * select_block
    )
    if top_k <= 8:
        sampled_ranks = torch.empty((count,), device=logits.device, dtype=torch.int32)
        top_values = torch.empty((count, top_k), **options)
        top_tokens = torch.empty((count, top_k), device=logits.device, dtype=torch.int32)
        _raw_logprobs_finish_kernel[(count,)](
            candidates,
            candidate_ids,
            partial_ranks,
            sampled_ranks,
            top_values,
            top_tokens,
            select_tiles,
            top_k,
            valid_candidates,
            triton.next_power_of_2(select_tiles),
            triton.next_power_of_2(max(1, valid_candidates)),
        )
        return sampled, sampled_ranks, top_values, top_tokens
    candidates = candidates[:, :valid_candidates]
    candidate_ids = candidate_ids[:, :valid_candidates]
    top_values, indices = torch.topk(candidates, top_k, dim=-1)
    top_tokens = candidate_ids.gather(1, indices)
    return sampled, partial_ranks.sum(-1, dtype=torch.int32), top_values, top_tokens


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


@triton.jit(do_not_specialize=("row_stride", "vocab_size"))
def _streaming_prompt_logprobs_kernel(
    logits_ptr,
    targets_ptr,
    out_target_lp_ptr,
    out_target_rank_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    row_stride,
    vocab_size,
    HAS_TARGETS: tl.constexpr,
    NORMALIZED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row_ptr = logits_ptr + row.to(tl.int64) * row_stride

    if HAS_TARGETS:
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        in_vocab = (tgt >= 0) & (tgt < vocab_size)
        safe_tgt = tl.where(in_vocab, tgt, 0)
        tgt_val = tl.where(in_vocab, tl.load(row_ptr + safe_tgt).to(tl.float32), -float("inf"))
        gt_count = tl.full((), 0, tl.int32)

    if NORMALIZED:
        m = tl.full((), 0.0, tl.float32)
        log_sum = tl.full((), 0.0, tl.float32)
        if out_target_rank_ptr is not None:
            for start in range(0, vocab_size, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < vocab_size
                vals = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                gt_count += tl.sum((mask & (vals > tgt_val)).to(tl.int32), 0)
    else:
        m = tl.full((), -float("inf"), tl.float32)
        s = tl.full((), 0.0, tl.float32)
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
        if out_target_rank_ptr is not None:
            # Compare normalized FP32 logprobs using this kernel's row stats so
            # FP32 normalization ties share a rank (last bits may differ from F.log_softmax).
            target_lp = tl.where(in_vocab, (tgt_val - m) - log_sum, -float("inf"))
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
        tl.store(out_target_lp_ptr + row, tl.where(in_vocab, lp, -float("inf")))
        if out_target_rank_ptr is not None:
            tl.store(out_target_rank_ptr + row, gt_count + 1)


def streaming_prompt_logprobs(
    logits: torch.Tensor,
    targets: torch.Tensor | None,
    *,
    normalized: bool = False,
    compute_rank: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Compute per-row log-softmax normalization stats, target logprob, and 1-based rank.

    Streams over the vocabulary without materializing a ``[rows, vocab]`` FP32
    log-softmax buffer. For raw logits with targets, pass 1 accumulates online
    log-sum-exp stats and an optional pass 2 counts higher logprobs.

    Args:
        logits: CUDA floating-point tensor of shape ``[rows, vocab]`` with unit last stride.
        targets: Optional contiguous CUDA int64/int32 tensor of shape ``[rows]`` containing
            target token IDs; out-of-vocabulary IDs report logprob ``-inf``.
        normalized: Whether ``logits`` already hold log probabilities.
        compute_rank: Set to False to skip the rank scan and return None for ranks.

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
    out_rank = (
        torch.empty((rows,), dtype=torch.int32, device=device)
        if has_targets and compute_rank
        else None
    )
    out_max = torch.empty((rows,), dtype=torch.float32, device=device)
    out_log_sum = torch.empty((rows,), dtype=torch.float32, device=device)
    if rows == 0 or vocab == 0:
        return out_lp, out_rank, out_max, out_log_sum
    assert logits.is_cuda, "streaming_prompt_logprobs requires a CUDA tensor"
    assert logits.stride(1) == 1, "logits must have unit last stride"
    if targets is not None:
        assert targets.is_contiguous() and targets.numel() == rows
    targets_arg = out_max if targets is None else targets
    target_lp_arg = out_max if out_lp is None else out_lp
    _streaming_prompt_logprobs_kernel[(rows,)](
        logits,
        targets_arg,
        target_lp_arg,
        out_rank,
        out_max,
        out_log_sum,
        logits.stride(0),
        vocab,
        HAS_TARGETS=has_targets,
        NORMALIZED=normalized,
        BLOCK=4096,
        num_warps=8,
    )
    return out_lp, out_rank, out_max, out_log_sum


@triton.jit(do_not_specialize=("row_stride", "vocab_size", "tiles", "inv_temperature"))
def _beam_log_softmax_topk_partials_kernel(
    logits_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    cand_vals_ptr,
    cand_ids_ptr,
    row_stride,
    vocab_size,
    tiles,
    inv_temperature,
    BEAM_IN: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    # Map logical [batch, BEAM_IN] row to physical [batch, ROW_STRIDE] logits row
    # so VBWS padding rows are skipped without slicing/copying logits.
    if ROW_STRIDE == BEAM_IN:
        src_row = row
    else:
        src_row = (row // BEAM_IN) * ROW_STRIDE + (row % BEAM_IN)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    valid = cols < vocab_size
    vals = tl.load(
        logits_ptr + src_row.to(tl.int64) * row_stride + cols,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    if APPLY_TEMP:
        vals = vals * inv_temperature
    m = tl.max(vals, 0)
    s = tl.sum(tl.where(valid & (m != -float("inf")), tl.exp(vals - m), 0.0), 0)
    tl.store(partial_max_ptr + row * tiles + tile, m)
    tl.store(partial_sum_ptr + row * tiles + tile, s)
    # Pack monotonic float32 bits with inverted token index so tl.max breaks ties
    # toward smaller token IDs, matching torch.topk / _raw_logprobs_partials_kernel.
    bits = vals.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - cols.to(tl.uint64))
    keys = tl.where(valid, keys, 0)
    out_base = (row * tiles + tile) * TOP_K
    for k in range(TOP_K):
        best = tl.max(keys, 0)
        ov = (best >> 32).to(tl.uint32)
        vb = tl.where((ov & 0x80000000) != 0, ov ^ 0x80000000, ~ov)
        v = tl.where(best != 0, vb.to(tl.float32, bitcast=True), -float("inf"))
        idx = tl.where(best != 0, (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32), 0)
        tl.store(cand_vals_ptr + out_base + k, v)
        tl.store(cand_ids_ptr + out_base + k, idx)
        keys = tl.where(cols == idx, 0, keys)


@triton.jit(do_not_specialize=("tiles", "valid_cands", "cum_slot_stride", "hm_slot_stride"))
def _beam_log_softmax_topk_finish_kernel(
    partial_max_ptr,
    partial_sum_ptr,
    cand_vals_ptr,
    cand_ids_ptr,
    cum_ptr,
    harvest_mask_ptr,
    slots_ptr,
    out_vals_ptr,
    out_ids_ptr,
    cum_slot_stride,
    hm_slot_stride,
    tiles,
    valid_cands,
    BEAM_IN: tl.constexpr,
    TOP_K: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // BEAM_IN
    beam = row % BEAM_IN
    slot = tl.load(slots_ptr + b).to(tl.int64)

    t_offs = tl.arange(0, TILE_BLOCK)
    t_mask = t_offs < tiles
    lm = tl.load(partial_max_ptr + row * tiles + t_offs, mask=t_mask, other=-float("inf"))
    ls = tl.load(partial_sum_ptr + row * tiles + t_offs, mask=t_mask, other=0.0)
    m = tl.max(lm, 0)
    s = tl.sum(tl.where(t_mask & (lm != -float("inf")), ls * tl.exp(lm - m), 0.0), 0)
    log_s = tl.log(s)

    harvested = tl.load(harvest_mask_ptr + slot * hm_slot_stride + beam) != 0
    cum_val = tl.load(cum_ptr + slot * cum_slot_stride + beam).to(tl.float32)

    c_offs = tl.arange(0, CAND_BLOCK)
    c_mask = c_offs < valid_cands
    c_base = row * tiles * TOP_K
    c_vals = tl.load(cand_vals_ptr + c_base + c_offs, mask=c_mask, other=-float("inf"))

    avail = c_mask
    for k in range(TOP_K):
        v = tl.max(tl.where(avail, c_vals, -float("inf")), 0)
        idx = tl.min(tl.where(avail & ((c_vals == v) | (v != v)), c_offs, 2147483647), 0)
        tok = tl.load(cand_ids_ptr + c_base + idx)
        lp = tl.where(harvested, -float("inf"), ((v - m) - log_s) + cum_val)
        tl.store(out_vals_ptr + row * TOP_K + k, lp)
        tl.store(out_ids_ptr + row * TOP_K + k, tok)
        avail = avail & (c_offs != idx)


def fused_beam_log_softmax_topk(
    logits: torch.Tensor,
    *,
    beam_width_in: int,
    row_stride: int,
    top_k: int,
    slots: torch.Tensor,
    cum_log_probs: torch.Tensor,
    pending_harvest: torch.Tensor,
    temperature: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-beam log_softmax, harvest mask, cum_log_probs, and stage-1 top-k in one pass.

    Streams over the vocabulary in tiles without allocating a
    ``[batch_size, beam_width_in, vocab_size]`` log-softmax tensor.

    Args:
        logits: CUDA 2-D tensor ``[batch_size * row_stride, vocab_size]`` with unit last stride.
        beam_width_in: Live beam width per request.
        row_stride: Physical logits rows per request (>= ``beam_width_in``).
        top_k: Stage-1 per-beam candidate count (``1 <= top_k <= vocab_size``).
        slots: Contiguous CUDA int64 tensor ``[batch_size]`` of sequence slots.
        cum_log_probs: CUDA float32 tensor ``[max_num_sequences, max_beam_width]``.
        pending_harvest: CUDA bool tensor ``[max_num_sequences, max_beam_width]``.
        temperature: Optional scalar temperature (> 0).

    Returns:
        ``(per_beam_vals, per_beam_tokens)`` of shape
        ``[batch_size, beam_width_in, top_k]`` (float32, int32).
    """
    num_phys_rows, vocab_size = logits.shape
    batch_size = num_phys_rows // row_stride
    num_rows = batch_size * beam_width_in
    device = logits.device
    assert logits.is_cuda and logits.stride(1) == 1
    assert slots.is_contiguous() and slots.numel() == batch_size
    assert cum_log_probs.stride(1) == 1 and pending_harvest.stride(1) == 1

    out_vals = torch.empty((batch_size, beam_width_in, top_k), dtype=torch.float32, device=device)
    out_ids = torch.empty((batch_size, beam_width_in, top_k), dtype=torch.int32, device=device)
    if num_rows == 0 or top_k == 0:
        return out_vals, out_ids

    block = 4096
    tiles = triton.cdiv(vocab_size, block)
    valid_cands = (tiles - 1) * top_k + min(top_k, vocab_size - (tiles - 1) * block)
    partial_max = torch.empty((num_rows, tiles), dtype=torch.float32, device=device)
    partial_sum = torch.empty_like(partial_max)
    cand_vals = torch.empty((num_rows, tiles * top_k), dtype=torch.float32, device=device)
    cand_ids = torch.empty((num_rows, tiles * top_k), dtype=torch.int32, device=device)

    apply_temp = temperature is not None and temperature != 0 and temperature != 1.0
    inv_temp = (
        1.0 / max(float(temperature), 1e-5) if apply_temp and temperature is not None else 1.0
    )
    _beam_log_softmax_topk_partials_kernel[(num_rows, tiles)](
        logits,
        partial_max,
        partial_sum,
        cand_vals,
        cand_ids,
        logits.stride(0),
        vocab_size,
        tiles,
        inv_temp,
        BEAM_IN=beam_width_in,
        ROW_STRIDE=row_stride,
        APPLY_TEMP=apply_temp,
        TOP_K=top_k,
        BLOCK=block,
    )
    _beam_log_softmax_topk_finish_kernel[(num_rows,)](
        partial_max,
        partial_sum,
        cand_vals,
        cand_ids,
        cum_log_probs,
        pending_harvest,
        slots,
        out_vals,
        out_ids,
        cum_log_probs.stride(0),
        pending_harvest.stride(0),
        tiles,
        valid_cands,
        BEAM_IN=beam_width_in,
        TOP_K=top_k,
        TILE_BLOCK=triton.next_power_of_2(tiles),
        CAND_BLOCK=triton.next_power_of_2(max(1, valid_cands)),
    )
    return out_vals, out_ids


@triton.jit(
    do_not_specialize=(
        "stride_cand_row",
        "stride_per_beam_slot",
        "stride_new_lp_slot",
        "stride_lp_slot",
        "stride_lp_beam",
        "max_seq_len",
        "early_stopping",
    )
)
def _cba_step_scalars_kernel(
    cand_cum_ptr,
    cand_pred_ptr,
    cand_tok_ptr,
    slots_ptr,
    seq_lens_ptr,
    exponent_ptr,
    cum_log_probs_ptr,
    new_log_probs_ptr,
    predecessor_beams_ptr,
    pending_harvest_ptr,
    finished_beams_ptr,
    end_ids_ptr,
    prompt_lens_ptr,
    batch_dones_ptr,
    cba_caps_ptr,
    cba_normed_ptr,
    cba_cum_ptr,
    cba_lengths_ptr,
    original_log_probs_ptr,
    out_slot_pred_ptr,
    out_slot_tok_ptr,
    out_top_i_ptr,
    out_cand_step_lp_ptr,
    stride_cand_row,
    stride_per_beam_slot,
    stride_new_lp_slot,
    stride_lp_slot,
    stride_lp_beam,
    max_seq_len,
    early_stopping,
    NOT_FINISHED: tl.constexpr,
    LENGTH_REASON: tl.constexpr,
    BEAM_IN: tl.constexpr,
    NUM_BEAMS: tl.constexpr,
    NUM_CANDS: tl.constexpr,
    POOL_W: tl.constexpr,
    ALL_W: tl.constexpr,
    HAS_LP: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    exp_val = tl.load(exponent_ptr + b).to(tl.float32)
    end_id = tl.load(end_ids_ptr + slot).to(tl.int32)
    prompt_len = tl.load(prompt_lens_ptr + slot).to(tl.int32)
    cap = tl.load(cba_caps_ptr + slot).to(tl.int32)
    gen_len = seq_len - prompt_len
    cand_len = gen_len + 1

    c_base = b.to(tl.int64) * stride_cand_row
    slot_base = slot * stride_per_beam_slot
    new_lp_base = slot * stride_new_lp_slot
    out_slot_base = b.to(tl.int64) * NUM_BEAMS

    if HAS_LP:
        seq_len_clamped = tl.minimum(tl.maximum(seq_len, 0), max_seq_len - 1).to(tl.int64)
    # 1. Select the first NUM_BEAMS non-end candidates into continuing slots.
    # Read parent_cum before updating cum_log_probs at the end of this kernel.
    active_written = tl.full((), 0, tl.int32)
    for c in range(NUM_CANDS):
        ccum = tl.load(cand_cum_ptr + c_base + c).to(tl.float32)
        cpred = tl.load(cand_pred_ptr + c_base + c).to(tl.int32)
        ctok = tl.load(cand_tok_ptr + c_base + c).to(tl.int32)
        parent_cum = tl.load(cum_log_probs_ptr + slot_base + cpred).to(tl.float32)
        step_lp = ccum - parent_cum
        if HAS_LP:
            tl.store(out_cand_step_lp_ptr + b.to(tl.int64) * NUM_CANDS + c, step_lp)
        is_end = (
            (ctok == end_id) & (ccum == ccum) & (ccum != -float("inf")) & (ccum != float("inf"))
        )
        if (~is_end) & (active_written < NUM_BEAMS):
            tl.store(out_slot_pred_ptr + out_slot_base + active_written, cpred)
            tl.store(out_slot_tok_ptr + out_slot_base + active_written, ctok)
            tl.store(predecessor_beams_ptr + slot_base + active_written, cpred)
            tl.store(new_log_probs_ptr + new_lp_base + active_written, step_lp)
            if HAS_LP:
                tl.store(
                    original_log_probs_ptr
                    + slot * stride_lp_slot
                    + active_written.to(tl.int64) * stride_lp_beam
                    + seq_len_clamped,
                    step_lp,
                )
            active_written += 1
    # Guard against degenerate inputs where fewer than NUM_BEAMS non-end
    # candidates exist (matching _cba_step_math's zero-initialized scatter buffer).
    for k in range(NUM_BEAMS):
        if k >= active_written:
            tl.store(out_slot_pred_ptr + out_slot_base + k, 0)
            tl.store(out_slot_tok_ptr + out_slot_base + k, 0)
            tl.store(predecessor_beams_ptr + slot_base + k, 0)
            tl.store(new_log_probs_ptr + new_lp_base + k, 0.0)
            if HAS_LP:
                tl.store(
                    original_log_probs_ptr
                    + slot * stride_lp_slot
                    + tl.full((), k, tl.int64) * stride_lp_beam
                    + seq_len_clamped,
                    0.0,
                )

    # 2. Pool merge: [0..POOL_W) existing | [POOL_W..POOL_W+NUM_CANDS) new end |
    #                [POOL_W+NUM_CANDS..POOL_W+NUM_CANDS+BEAM_IN) harvested.
    cand_denom = tl.where(
        exp_val != 0.0, libdevice.pow(tl.maximum(cand_len, 1).to(tl.float32), exp_val), 1.0
    )
    harv_denom = tl.where(
        exp_val != 0.0, libdevice.pow(tl.maximum(gen_len, 1).to(tl.float32), exp_val), 1.0
    )

    offs = tl.arange(0, ALL_W)
    in_pool = offs < POOL_W
    in_new = (offs >= POOL_W) & (offs < POOL_W + NUM_CANDS)
    in_harv = (offs >= POOL_W + NUM_CANDS) & (offs < POOL_W + NUM_CANDS + BEAM_IN)

    pool_idx = tl.where(in_pool, offs, 0)
    new_idx = tl.where(in_new, offs - POOL_W, 0)
    harv_idx = tl.where(in_harv, offs - (POOL_W + NUM_CANDS), 0)

    p_norm = tl.load(cba_normed_ptr + slot_base + pool_idx, mask=in_pool, other=-float("inf"))
    p_cum = tl.load(cba_cum_ptr + slot_base + pool_idx, mask=in_pool, other=0.0)
    p_len = tl.load(cba_lengths_ptr + slot_base + pool_idx, mask=in_pool, other=0)

    n_cum = tl.load(cand_cum_ptr + c_base + new_idx, mask=in_new, other=-float("inf"))
    n_tok = tl.load(cand_tok_ptr + c_base + new_idx, mask=in_new, other=-1)
    n_is_end = (
        (n_tok == end_id) & (n_cum == n_cum) & (n_cum != -float("inf")) & (n_cum != float("inf"))
    )
    n_elig = n_is_end & (new_idx < cap)
    n_norm = tl.where(n_elig, n_cum / cand_denom, -float("inf"))

    h_cum = tl.load(cum_log_probs_ptr + slot_base + harv_idx, mask=in_harv, other=-float("inf"))
    h_mask = tl.load(pending_harvest_ptr + slot_base + harv_idx, mask=in_harv, other=0) != 0
    h_norm = tl.where(h_mask, h_cum / harv_denom, -float("inf"))

    all_norm = tl.where(
        in_pool, p_norm, tl.where(in_new, n_norm, tl.where(in_harv, h_norm, -float("inf")))
    )
    all_cum = tl.where(in_pool, p_cum, tl.where(in_new, n_cum, h_cum))
    all_len = tl.where(in_pool, p_len, tl.where(in_new, cand_len, gen_len))

    avail = offs < (POOL_W + NUM_CANDS + BEAM_IN)
    min_kept = tl.full((), -float("inf"), tl.float32)
    for k in range(POOL_W):
        best_v = tl.max(tl.where(avail, all_norm, -float("inf")), 0)
        best_i = tl.min(
            tl.where(avail & ((all_norm == best_v) | (best_v != best_v)), offs, 2147483647), 0
        )
        kept_v = tl.where(k < cap, best_v, -float("inf"))
        best_c = tl.sum(tl.where(offs == best_i, all_cum, 0.0), 0)
        best_l = tl.sum(tl.where(offs == best_i, all_len, 0), 0)
        tl.store(cba_normed_ptr + slot_base + k, kept_v)
        tl.store(cba_cum_ptr + slot_base + k, best_c)
        tl.store(cba_lengths_ptr + slot_base + k, best_l)
        tl.store(out_top_i_ptr + b.to(tl.int64) * POOL_W + k, best_i)
        min_kept = tl.where(k == cap - 1, kept_v, min_kept)
        avail = avail & (offs != best_i)

    # 3. Done verdict (0 == FALSE, 1 == TRUE, 2 == NEVER).
    pool_full = min_kept > -float("inf")
    if early_stopping != 0:
        bound_len = tl.where(exp_val > 0.0, max_seq_len - prompt_len, cand_len)
    else:
        bound_len = cand_len
    bound_denom = tl.where(
        exp_val != 0.0, libdevice.pow(tl.maximum(bound_len, 1).to(tl.float32), exp_val), 1.0
    )
    cand0_cum = tl.load(cand_cum_ptr + c_base).to(tl.float32)
    best_attainable = cand0_cum / bound_denom
    done = pool_full & ((early_stopping == 1) | (min_kept >= best_attainable))
    tl.store(batch_dones_ptr + slot, done.to(batch_dones_ptr.dtype.element_ty))

    # Clear one-shot harvest latches and publish done verdict into finished_beams.
    for k in range(POOL_W):
        tl.store(pending_harvest_ptr + slot_base + k, 0)
        prev_r = tl.load(finished_beams_ptr + slot_base + k)
        new_r = tl.where(done & (prev_r == NOT_FINISHED), LENGTH_REASON, prev_r)
        tl.store(finished_beams_ptr + slot_base + k, new_r)

    # 4. Write updated cum_log_probs for continuing beams now that reads finished.
    active_written2 = tl.full((), 0, tl.int32)
    for c in range(NUM_CANDS):
        ccum = tl.load(cand_cum_ptr + c_base + c).to(tl.float32)
        ctok = tl.load(cand_tok_ptr + c_base + c).to(tl.int32)
        is_end = (
            (ctok == end_id) & (ccum == ccum) & (ccum != -float("inf")) & (ccum != float("inf"))
        )
        if (~is_end) & (active_written2 < NUM_BEAMS):
            tl.store(cum_log_probs_ptr + slot_base + active_written2, ccum)
            active_written2 += 1
    for k in range(NUM_BEAMS):
        if k >= active_written2:
            tl.store(cum_log_probs_ptr + slot_base + k, 0.0)


@triton.jit(
    do_not_specialize=(
        "stride_ci_slot",
        "stride_ci_beam",
        "stride_tok_slot",
        "stride_tok_beam",
        "stride_lp_slot",
        "stride_lp_beam",
        "stride_cba_tok_slot",
        "stride_cba_tok_beam",
        "stride_cba_lp_slot",
        "stride_cba_lp_beam",
        "stride_cand_row",
        "max_seq_len",
        "snap_len",
    )
)
def _cba_update_paths_kernel(
    slots_ptr,
    seq_lens_ptr,
    prompt_lens_ptr,
    top_i_ptr,
    cand_pred_ptr,
    cand_tok_ptr,
    cand_step_lp_ptr,
    cache_indirection_ptr,
    original_tokens_ptr,
    original_log_probs_ptr,
    cba_tokens_ptr,
    cba_log_probs_ptr,
    stride_ci_slot,
    stride_ci_beam,
    stride_tok_slot,
    stride_tok_beam,
    stride_lp_slot,
    stride_lp_beam,
    stride_cba_tok_slot,
    stride_cba_tok_beam,
    stride_cba_lp_slot,
    stride_cba_lp_beam,
    stride_cand_row,
    max_seq_len,
    snap_len,
    PAD_TOKEN: tl.constexpr,
    BEAM_IN: tl.constexpr,
    NUM_CANDS: tl.constexpr,
    POOL_W: tl.constexpr,
    POOL_BLOCK: tl.constexpr,
    HAS_LP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prompt_len = tl.load(prompt_lens_ptr + slot).to(tl.int32)
    gen_len = seq_len - prompt_len
    cols = tile * BLOCK + tl.arange(0, BLOCK)

    # Update cba_tokens / cba_log_probs on tiles covering [0, snap_len) before
    # cache_indirection is reordered in _cba_reorder_cache_indirection_kernel.
    # Fast-skip when top_i == [0, 1, ..., POOL_W - 1] (no pool change).
    if tile * BLOCK < snap_len:
        p_offs = tl.arange(0, POOL_BLOCK)
        p_mask = p_offs < POOL_W
        top_i = tl.load(top_i_ptr + b.to(tl.int64) * POOL_W + p_offs, mask=p_mask, other=0)
        changed = tl.sum((p_mask & (top_i != p_offs)).to(tl.int32), 0) > 0
        if changed:
            s_mask = cols < snap_len
            mask_2d = p_mask[:, None] & s_mask[None, :]
            is_pool = top_i < POOL_W
            is_new = (top_i >= POOL_W) & (top_i < POOL_W + NUM_CANDS)
            pool_src = tl.where(is_pool, top_i, 0).to(tl.int64)
            old_tok = tl.load(
                cba_tokens_ptr
                + slot * stride_cba_tok_slot
                + pool_src[:, None] * stride_cba_tok_beam
                + cols[None, :],
                mask=mask_2d & is_pool[:, None],
                other=PAD_TOKEN,
            )
            cand_idx = tl.where(is_new, top_i - POOL_W, 0).to(tl.int64)
            harv_beam = tl.where(~is_pool & ~is_new, top_i - (POOL_W + NUM_CANDS), 0).to(tl.int32)
            c_base = b.to(tl.int64) * stride_cand_row
            c_pred = tl.load(cand_pred_ptr + c_base + cand_idx, mask=p_mask & is_new, other=0)
            c_tok = tl.load(cand_tok_ptr + c_base + cand_idx, mask=p_mask & is_new, other=PAD_TOKEN)
            parent_beam = tl.where(is_new, c_pred, harv_beam).to(tl.int64)
            pos = tl.minimum(prompt_len + cols, max_seq_len - 1).to(tl.int64)
            ci_val = tl.load(
                cache_indirection_ptr
                + slot * stride_ci_slot
                + parent_beam[:, None] * stride_ci_beam
                + pos[None, :],
                mask=mask_2d & (~is_pool[:, None]),
                other=0,
            ).to(tl.int64)
            ci_val = tl.maximum(tl.minimum(ci_val, BEAM_IN - 1), 0)
            g_tok = tl.load(
                original_tokens_ptr
                + slot * stride_tok_slot
                + ci_val * stride_tok_beam
                + pos[None, :],
                mask=mask_2d & (~is_pool[:, None]),
                other=PAD_TOKEN,
            )
            valid_t = cols[None, :] < gen_len
            g_tok = tl.where(valid_t, g_tok, PAD_TOKEN)
            end_col = tl.minimum(gen_len, snap_len - 1)
            at_end = is_new[:, None] & (cols[None, :] == end_col)
            g_tok = tl.where(at_end, c_tok[:, None].to(g_tok.dtype), g_tok)
            final_tok = tl.where(is_pool[:, None], old_tok, g_tok)
            tl.store(
                cba_tokens_ptr
                + slot * stride_cba_tok_slot
                + p_offs[:, None].to(tl.int64) * stride_cba_tok_beam
                + cols[None, :],
                final_tok,
                mask=mask_2d,
            )
            if HAS_LP:
                old_lp = tl.load(
                    cba_log_probs_ptr
                    + slot * stride_cba_lp_slot
                    + pool_src[:, None] * stride_cba_lp_beam
                    + cols[None, :],
                    mask=mask_2d & is_pool[:, None],
                    other=0.0,
                )
                g_lp = tl.load(
                    original_log_probs_ptr
                    + slot * stride_lp_slot
                    + ci_val * stride_lp_beam
                    + pos[None, :],
                    mask=mask_2d & (~is_pool[:, None]),
                    other=0.0,
                )
                g_lp = tl.where(valid_t, g_lp, 0.0)
                c_slp = tl.load(
                    cand_step_lp_ptr + b.to(tl.int64) * NUM_CANDS + cand_idx,
                    mask=p_mask & is_new,
                    other=0.0,
                )
                g_lp = tl.where(at_end, c_slp[:, None], g_lp)
                final_lp = tl.where(is_pool[:, None], old_lp, g_lp)
                tl.store(
                    cba_log_probs_ptr
                    + slot * stride_cba_lp_slot
                    + p_offs[:, None].to(tl.int64) * stride_cba_lp_beam
                    + cols[None, :],
                    final_lp,
                    mask=mask_2d,
                )


@triton.jit(do_not_specialize=("stride_ci_slot", "stride_ci_beam", "ci_width"))
def _cba_reorder_cache_indirection_kernel(
    cache_indirection_ptr,
    slots_ptr,
    slot_pred_ptr,
    seq_lens_ptr,
    stride_ci_slot,
    stride_ci_beam,
    ci_width,
    NUM_BEAMS: tl.constexpr,
    BEAM_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    if tile * BLOCK > seq_len:
        return
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    c_mask = cols < ci_width
    beams = tl.arange(0, BEAM_BLOCK)
    b_mask = beams < NUM_BEAMS
    preds = tl.load(slot_pred_ptr + b.to(tl.int64) * NUM_BEAMS + beams, mask=b_mask, other=0).to(
        tl.int64
    )
    mask_2d = b_mask[:, None] & c_mask[None, :]
    src_ptrs = (
        cache_indirection_ptr
        + slot * stride_ci_slot
        + preds[:, None] * stride_ci_beam
        + cols[None, :]
    )
    vals = tl.load(src_ptrs, mask=mask_2d, other=0)
    vals = tl.where(cols[None, :] == seq_len, beams[:, None].to(vals.dtype), vals)
    dst_ptrs = (
        cache_indirection_ptr
        + slot * stride_ci_slot
        + beams[:, None].to(tl.int64) * stride_ci_beam
        + cols[None, :]
    )
    tl.store(dst_ptrs, vals, mask=mask_2d)


def fused_cba_step_and_writeback(
    *,
    cand_cum: torch.Tensor,
    cand_pred: torch.Tensor,
    cand_tok: torch.Tensor,
    slots: torch.Tensor,
    seq_lens: torch.Tensor,
    exponent: torch.Tensor,
    cache_indirection: torch.Tensor,
    original_tokens: torch.Tensor,
    original_log_probs: Optional[torch.Tensor],
    cum_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    predecessor_beams: torch.Tensor,
    pending_harvest: torch.Tensor,
    finished_beams: torch.Tensor,
    end_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    batch_dones: torch.Tensor,
    cba_caps: torch.Tensor,
    cba_normed_scores: torch.Tensor,
    cba_cum_log_probs: torch.Tensor,
    cba_lengths: torch.Tensor,
    cba_tokens: torch.Tensor,
    cba_log_probs: Optional[torch.Tensor],
    beam_width_in: int,
    num_beams: int,
    early_stopping: int,
    max_seq_len: int,
    snap_len: int,
    pad_token: int,
    not_finished_value: int,
    length_value: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the CBA step, in-place store writebacks, and cache_indirection reorder on CUDA.

    Executes three Triton kernels: scalar pool merge, race-free path update
    (skipping when pool indices do not change), and in-place
    ``cache_indirection`` reorder.

    Returns:
        ``(slot_pred, slot_tok)`` of shape ``[batch_size, num_beams]`` (int32).
    """
    batch_size, num_cands = cand_cum.shape
    pool_w = cba_normed_scores.size(1)
    ci_width = cache_indirection.size(2)
    device = cand_cum.device
    has_lp = original_log_probs is not None and cba_log_probs is not None

    out_slot_pred = torch.empty((batch_size, num_beams), dtype=torch.int32, device=device)
    out_slot_tok = torch.empty((batch_size, num_beams), dtype=torch.int32, device=device)
    if batch_size == 0:
        return out_slot_pred, out_slot_tok

    out_top_i = torch.empty((batch_size, pool_w), dtype=torch.int32, device=device)
    out_cand_step_lp = (
        torch.empty((batch_size, num_cands), dtype=torch.float32, device=device)
        if has_lp
        else cand_cum
    )
    olp_ptr = original_log_probs if original_log_probs is not None else cum_log_probs
    clp_ptr = cba_log_probs if cba_log_probs is not None else cum_log_probs

    _cba_step_scalars_kernel[(batch_size,)](
        cand_cum,
        cand_pred,
        cand_tok,
        slots,
        seq_lens,
        exponent.view(-1),
        cum_log_probs,
        new_log_probs,
        predecessor_beams,
        pending_harvest,
        finished_beams,
        end_ids,
        prompt_lens,
        batch_dones,
        cba_caps,
        cba_normed_scores,
        cba_cum_log_probs,
        cba_lengths,
        olp_ptr,
        out_slot_pred,
        out_slot_tok,
        out_top_i,
        out_cand_step_lp,
        cand_cum.stride(0),
        cum_log_probs.stride(0),
        new_log_probs.stride(0),
        original_log_probs.stride(0) if original_log_probs is not None else 0,
        original_log_probs.stride(1) if original_log_probs is not None else 0,
        max_seq_len,
        int(early_stopping),
        NOT_FINISHED=not_finished_value,
        LENGTH_REASON=length_value,
        BEAM_IN=beam_width_in,
        NUM_BEAMS=num_beams,
        NUM_CANDS=num_cands,
        POOL_W=pool_w,
        ALL_W=triton.next_power_of_2(pool_w + num_cands + beam_width_in),
        HAS_LP=has_lp,
    )
    if snap_len > 0:
        path_block = 256
        _cba_update_paths_kernel[(batch_size, triton.cdiv(snap_len, path_block))](
            slots,
            seq_lens,
            prompt_lens,
            out_top_i,
            cand_pred,
            cand_tok,
            out_cand_step_lp,
            cache_indirection,
            original_tokens,
            olp_ptr,
            cba_tokens,
            clp_ptr,
            cache_indirection.stride(0),
            cache_indirection.stride(1),
            original_tokens.stride(0),
            original_tokens.stride(1),
            original_log_probs.stride(0) if original_log_probs is not None else 0,
            original_log_probs.stride(1) if original_log_probs is not None else 0,
            cba_tokens.stride(0),
            cba_tokens.stride(1),
            cba_log_probs.stride(0) if cba_log_probs is not None else 0,
            cba_log_probs.stride(1) if cba_log_probs is not None else 0,
            cand_pred.stride(0),
            max_seq_len,
            snap_len,
            PAD_TOKEN=pad_token,
            BEAM_IN=beam_width_in,
            NUM_CANDS=num_cands,
            POOL_W=pool_w,
            POOL_BLOCK=triton.next_power_of_2(pool_w),
            HAS_LP=has_lp,
            BLOCK=path_block,
        )
    ci_block = 256
    _cba_reorder_cache_indirection_kernel[(batch_size, triton.cdiv(ci_width, ci_block))](
        cache_indirection,
        slots,
        out_slot_pred,
        seq_lens,
        cache_indirection.stride(0),
        cache_indirection.stride(1),
        ci_width,
        NUM_BEAMS=num_beams,
        BEAM_BLOCK=triton.next_power_of_2(num_beams),
        BLOCK=ci_block,
    )
    return out_slot_pred, out_slot_tok
