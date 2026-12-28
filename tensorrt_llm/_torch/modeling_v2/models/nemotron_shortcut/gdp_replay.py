# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP decode rows through the fused gdp_conv_replay op and pre-serving warmup."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .ops.ssm.gdp_replay_decode import gdp_replay_decode_op, replay_workspace_bytes

_DEFAULT_WARMUP_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def ensure_replay_workspace(
    core,
    tokens: int,
    batch_size: int,
    heads: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Return a reusable model-owned replay scratch buffer, growing outside graph capture."""
    if batch_size <= 0:
        return None
    need = replay_workspace_bytes(tokens, batch_size, heads)
    ws = getattr(core, "_gdp_replay_workspace", None)
    if (
        ws is not None
        and ws.device == device
        and ws.dtype == torch.uint8
        and ws.ndim == 1
        and ws.is_contiguous()
        and ws.numel() >= need
    ):
        return ws
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    ws = torch.empty(need, dtype=torch.uint8, device=device)
    core._gdp_replay_workspace = ws
    return ws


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
    workspace = ensure_replay_workspace(core, tokens, decodes, replay.spec.heads, projection.device)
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
        workspace,
        projection[:, :value],
        layer["gdp_norm"],
        core.gdp_eps,
        lower_bound,
        normed.view(decodes, tokens, core.gdp_heads, core.gdp_dv),
        launch_dependents=True,
    )
    return normed


def warmup_replay_decode(
    core,
    layer,
    projection,
    cache,
    batch_sizes: Sequence[int] | None = None,
) -> None:
    """Pre-compile dispatch-table buckets on idle (slot=-1) rows across all ranks before serving."""
    replay = cache.replay
    if replay.compiled_rows:
        return
    counts = _warmup_row_counts(replay.slots.numel(), batch_sizes)
    max_count = max(counts, default=0)
    if max_count == 0:
        replay.compiled_rows = True
        return
    ensure_replay_workspace(
        core,
        max(replay.spec.allowed_tokens),
        max_count,
        replay.spec.heads,
        projection.device,
    )
    idle = (replay.idle_slots,) + (replay.idle_words,) * 4
    for width in replay.spec.allowed_tokens:
        rows = projection.new_zeros((max_count * width, projection.stride(0)))
        rows = rows[:, : projection.shape[1]]
        for count in counts:
            _replay(core, layer, rows[: count * width], cache, count, idle)
    replay.compiled_rows = True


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
    if tokens not in spec.allowed_tokens or decodes > replay.slots.numel():
        raise RuntimeError(
            f"GDP replay supports {spec.allowed_tokens} tokens and up to {replay.slots.numel()} "
            f"rows per step, not {tokens} and {decodes}"
        )
    if not replay.compiled_rows and not torch.cuda.is_current_stream_capturing():
        warmup_replay_decode(core, layer, projection, cache)
    valid_len = replay.idle_words if tokens == 1 else replay.valid_len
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
