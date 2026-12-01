# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for finish reasons, compact stop words, selected logprobs, and embedding bias."""

import functools

import torch
import triton
import triton.language as tl

__all__ = [
    "MAX_FUSED_ELEMENTS_PER_REQUEST",
    "apply_sparse_embedding_bias",
    "fused_write_finish_reasons",
    "compact_stop_words",
    "reorder_compact_stop_word_history",
    "selected_raw_logprobs",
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
    if not single_token_only:
        _compact_stop_history_kernel[(requests, beams)](
            metadata,
            slots,
            tokens,
            accepted,
            slots,
            *tokens.stride(),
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
        *tokens.stride(),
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
            *tokens.stride(),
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


_SPARSE_BIAS_BLOCK = 256
_SPARSE_BIAS_DTYPE_FP32 = 0
_SPARSE_BIAS_DTYPE_FP64 = 1
_SPARSE_BIAS_DTYPE_MIXED = 2


@triton.jit
def _add_sparse_embedding_bias_kernel(
    logits_ptr,
    stride_logits_row,
    stride_logits_col,
    num_logit_rows,
    vocab_size,
    num_biased_rows,
    row_indices_ptr,
    row_lengths_ptr,
    row_bias_idx_ptrs_ptr,
    row_bias_val_ptrs_ptr,
    tile_prefix_sums_ptr,
    BLOCK: tl.constexpr,
    BIAS_DTYPE_MODE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lo = tl.full([], 0, tl.int64)
    hi = tl.full([], num_biased_rows - 1, tl.int64)
    while lo < hi:
        mid = (lo + hi) >> 1
        if pid < tl.load(tile_prefix_sums_ptr + mid):
            hi = mid
        else:
            lo = mid + 1
    row_i = lo
    prev_tiles = tl.where(
        row_i > 0,
        tl.load(tile_prefix_sums_ptr + tl.maximum(row_i - 1, 0), mask=row_i > 0, other=0),
        0,
    )
    local_tile = pid - prev_tiles
    raw_length = tl.load(row_lengths_ptr + row_i)
    if BIAS_DTYPE_MODE == 2:
        length = tl.abs(raw_length)
    else:
        length = raw_length
    base = local_tile * BLOCK
    if base >= length:
        return
    offsets = base + tl.arange(0, BLOCK)
    mask = offsets < length
    bias_idx_ptr = tl.load(row_bias_idx_ptrs_ptr + row_i).to(tl.pointer_type(tl.int32))
    token_ids = tl.load(bias_idx_ptr + offsets, mask=mask, other=0).to(tl.int64)
    logit_row = tl.load(row_indices_ptr + row_i).to(tl.int64)
    in_bounds = (
        mask
        & (logit_row >= 0)
        & (logit_row < num_logit_rows)
        & (token_ids >= 0)
        & (token_ids < vocab_size)
    )
    ptrs = logits_ptr + logit_row * stride_logits_row + token_ids * stride_logits_col
    current = tl.load(ptrs, mask=in_bounds, other=0.0)
    # Round each cached bias to the logits dtype before addition so reduced-precision
    # (FP16/BF16) logits match dense float32->logits.dtype rounding identically for both
    # cold FP64-staged and warm FP32-staged payloads. Keep true FP64 logits and FP64
    # biases in FP64 without narrowing through FP32.
    if BIAS_DTYPE_MODE == 1:
        bias_val_ptr = tl.load(row_bias_val_ptrs_ptr + row_i).to(tl.pointer_type(tl.float64))
        raw_val = tl.load(bias_val_ptr + offsets, mask=mask, other=0.0)
        if current.dtype == tl.float64:
            bias_rounded = raw_val
        else:
            bias_rounded = raw_val.to(tl.float32).to(current.dtype)
    elif BIAS_DTYPE_MODE == 2:
        if raw_length < 0:
            bias_val_ptr_f64 = tl.load(row_bias_val_ptrs_ptr + row_i).to(
                tl.pointer_type(tl.float64)
            )
            raw_val_f64 = tl.load(bias_val_ptr_f64 + offsets, mask=mask, other=0.0)
            if current.dtype == tl.float64:
                bias_rounded = raw_val_f64
            else:
                bias_rounded = raw_val_f64.to(tl.float32).to(current.dtype)
        else:
            bias_val_ptr_f32 = tl.load(row_bias_val_ptrs_ptr + row_i).to(
                tl.pointer_type(tl.float32)
            )
            bias_rounded = tl.load(bias_val_ptr_f32 + offsets, mask=mask, other=0.0).to(
                current.dtype
            )
    else:
        bias_val_ptr = tl.load(row_bias_val_ptrs_ptr + row_i).to(tl.pointer_type(tl.float32))
        bias_rounded = tl.load(bias_val_ptr + offsets, mask=mask, other=0.0).to(current.dtype)
    if current.dtype == tl.float64:
        updated = current + bias_rounded
    else:
        updated = (current.to(tl.float32) + bias_rounded.to(tl.float32)).to(current.dtype)
    tl.store(ptrs, updated, mask=in_bounds)


def apply_sparse_embedding_bias(
    *,
    logits: torch.Tensor,
    row_indices: torch.Tensor,
    row_lengths: torch.Tensor,
    row_bias_idx_ptrs: torch.Tensor,
    row_bias_val_ptrs: torch.Tensor,
    tile_prefix_sums: torch.Tensor,
    total_tiles: int,
    bias_dtype: torch.dtype | None = torch.float32,
) -> None:
    """Add sparse per-row embedding biases to ``logits`` in place using an exact 1-D tile grid.

    Args:
        logits: 2-D CUDA tensor of shape ``[num_logit_rows, vocab_size]`` updated in place.
        row_indices: 1-D contiguous ``int64`` CUDA tensor of shape ``[num_biased_rows]`` mapping
            each biased entry to its row in ``logits``.
        row_lengths: 1-D contiguous ``int64`` CUDA tensor of shape ``[num_biased_rows]`` giving
            the number of sparse entries in each biased row (signed when ``bias_dtype is None``:
            negative entries indicate ``float64`` value buffers and positive indicate ``float32``).
        row_bias_idx_ptrs: 1-D contiguous ``int64`` CUDA tensor of shape ``[num_biased_rows]``
            holding device addresses of each row's ``int32`` token-ID buffer.
        row_bias_val_ptrs: 1-D contiguous ``int64`` CUDA tensor of shape ``[num_biased_rows]``
            holding device addresses of each row's ``float32`` or ``float64`` bias-value buffer.
        tile_prefix_sums: 1-D contiguous ``int64`` CUDA tensor of shape ``[num_biased_rows]``
            containing inclusive prefix sums of ``cdiv(abs(row_lengths[i]), _SPARSE_BIAS_BLOCK)``;
            each 1-D program binary-searches this array to locate its ``(row, tile)``.
        total_tiles: Total number of 1-D Triton programs to launch (equals ``tile_prefix_sums[-1]``).
        bias_dtype: Uniform element dtype of the bias-value buffers (``float32`` or ``float64``),
            or ``None`` when the batch mixes ``float32`` and ``float64`` rows via signed
            ``row_lengths``.
    """
    assert logits.ndim == 2, f"Expected 2-D logits tensor, got shape {tuple(logits.shape)}"
    assert logits.is_cuda, "apply_sparse_embedding_bias requires CUDA logits"
    if bias_dtype == torch.float32:
        dtype_mode = _SPARSE_BIAS_DTYPE_FP32
    elif bias_dtype == torch.float64:
        dtype_mode = _SPARSE_BIAS_DTYPE_FP64
    elif bias_dtype is None:
        dtype_mode = _SPARSE_BIAS_DTYPE_MIXED
    else:
        raise ValueError(f"Unsupported sparse embedding bias dtype: {bias_dtype}")
    num_rows = row_indices.numel()
    if num_rows == 0 or total_tiles <= 0:
        return
    _add_sparse_embedding_bias_kernel[(total_tiles,)](
        logits,
        logits.stride(0),
        logits.stride(1),
        logits.size(0),
        logits.size(1),
        num_rows,
        row_indices,
        row_lengths,
        row_bias_idx_ptrs,
        row_bias_val_ptrs,
        tile_prefix_sums,
        BLOCK=_SPARSE_BIAS_BLOCK,
        BIAS_DTYPE_MODE=dtype_mode,
    )
