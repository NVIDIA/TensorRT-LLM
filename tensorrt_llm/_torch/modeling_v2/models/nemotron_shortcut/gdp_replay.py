# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP decode rows through the fused gdp_conv_replay op and pre-serving warmup."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .ops.ssm.gdp_replay_decode import gdp_replay_decode_op

_DEFAULT_WARMUP_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def prepare_replay_weights(layer: dict, clamp=None) -> None:
    """Pack per-layer gate parameters once at load."""
    del clamp
    a_log, dt_bias = layer["gdp_a_log"], layer["gdp_dt_bias"]
    layer["gdp_gate_params"] = torch.stack((a_log.float(), dt_bias.float())).contiguous()


def _warmup_row_counts(capacity: int, batch_sizes: Sequence[int] | None = None) -> list[int]:
    """Select bounded representative batch sizes covering dispatch rows without O(capacity) builds.

    With run-time batch size in gdp_conv_replay, one build serves every batch size
    sharing a dispatch plan; warming only power-of-two buckets plus CUDA graph sizes avoids
    compiling 1..capacity sequentially on the first eager step.
    """
    counts = {b for b in _DEFAULT_WARMUP_BUCKETS if 1 <= b <= capacity}
    if capacity >= 1:
        counts.add(capacity)
    if batch_sizes is not None:
        for b in batch_sizes:
            if 1 <= int(b) <= capacity:
                counts.add(int(b))
    return sorted(counts)


def _replay(core, layer, projection, cache, decodes, metadata, out_buf=None):
    replay = cache.replay
    tokens = projection.shape[0] // decodes
    slots, base, hist_len, ring_bank, valid_len = (words[:decodes] for words in metadata)
    value = core.gdp_heads * core.gdp_dv
    conv_end = value + core.gdp_conv
    normed = (
        out_buf
        if out_buf is not None
        and out_buf.is_contiguous()
        and out_buf.shape == (projection.shape[0], value)
        and out_buf.dtype == projection.dtype
        else projection.new_empty((projection.shape[0], value))
    )
    lower_bound = None if core.gdp_g_clamp_value is None else -abs(float(core.gdp_g_clamp_value))
    gdp_replay_decode_op(
        projection[:, value:conv_end],
        projection[:, conv_end : conv_end + (core.m + 1) * core.gdp_heads],
        layer["gdp_conv"],
        cache.conv_ring,
        layer["gdp_gate_params"],
        cache.checkpoint,
        cache.k_ring,
        cache.u_ring,
        cache.g_ring,
        slots,
        base,
        hist_len,
        ring_bank,
        valid_len,
        cache.seed if replay.stochastic else None,
        core.gdp_dk**-0.5,
        int(replay.spec.flush_min),
        replay.workspace,
        projection[:, :value],
        layer["gdp_norm"],
        core.gdp_eps,
        lower_bound,
        normed.view(decodes, tokens, core.gdp_heads, core.gdp_dv),
        launch_dependents=True,
    )
    return normed


def _warmup_token_width(
    core,
    layer,
    projection,
    cache,
    tokens: int,
    counts: list[int],
) -> None:
    replay = cache.replay
    if tokens in replay.compiled_tokens:
        return
    max_count = max(counts, default=0)
    if max_count == 0:
        replay.compiled_tokens.add(tokens)
        return
    rows = projection.new_zeros((max_count * tokens, projection.stride(0)))
    rows = rows[:, : projection.shape[1]]
    idle = (replay.idle_slots,) + (replay.idle_words,) * 4
    for count in counts:
        _replay(core, layer, rows[: count * tokens], cache, count, idle)
    replay.compiled_tokens.add(tokens)


def warmup_replay_decode(
    core,
    layer,
    projection,
    cache,
    batch_sizes: Sequence[int] | None = None,
    *,
    tokens: int | None = None,
) -> None:
    """Pre-compile dispatch-table buckets on idle (slot=-1) rows across all ranks before serving."""
    replay = cache.replay
    spec = replay.spec
    widths = [tokens] if tokens is not None else [spec.tokens]
    if tokens is None and spec.warm_single_token and 1 not in widths:
        widths.append(1)
    pending = [w for w in widths if w not in replay.compiled_tokens]
    if not pending:
        return
    counts = _warmup_row_counts(replay.slots.numel(), batch_sizes)
    for width in pending:
        _warmup_token_width(core, layer, projection, cache, width, counts)


def gdp_replay_decode(core, layer, projection, cache, decodes, out_buf=None):
    """Normalized GDP outputs, BF16 [decodes * T, V * H], of the decode rows of ``projection``.

    ``cache.replay`` holds the rows staged for this step: slot -1 marks CUDA-graph padding and
    dummy requests, whose outputs are zeroed by ``zero_inactive_out=True``.
    """
    replay = cache.replay
    spec = replay.spec
    if decodes <= 0 or projection.shape[0] % decodes != 0:
        raise RuntimeError(
            f"GDP replay decode rows {projection.shape[0]} are not divisible by {decodes} decodes"
        )
    tokens = projection.shape[0] // decodes
    if not (1 <= tokens <= spec.tokens) or decodes > replay.slots.numel():
        raise RuntimeError(
            f"GDP replay supports 1..{spec.tokens} tokens and up to {replay.slots.numel()} rows "
            f"per step, not {tokens} and {decodes}"
        )
    if not torch.cuda.is_current_stream_capturing():
        if not replay.compiled_rows:
            warmup_replay_decode(core, layer, projection, cache)
        if tokens not in replay.compiled_tokens:
            warmup_replay_decode(core, layer, projection, cache, tokens=tokens)
    if tokens == spec.tokens:
        valid_len = replay.valid_len
    elif tokens == 1:
        valid_len = replay.valid_len_one
    else:
        valid_len = replay.valid_len[:decodes].clamp(max=tokens)
    metadata = (replay.slots, replay.base, replay.hist_len, replay.ring_bank, valid_len)
    return _replay(core, layer, projection, cache, decodes, metadata, out_buf=out_buf)


def seed_conv_ring(cache, slots: torch.Tensor) -> None:
    """Copy the prefill conv window of valid non-negative slots into conv-ring rows 0..2."""
    valid = slots[slots >= 0]
    if valid.numel() == 0:
        return
    rows = valid.long()
    window = cache.conv.index_select(0, rows)
    cache.conv_ring[:, : window.shape[-1]].index_copy_(0, rows, window.transpose(1, 2))
