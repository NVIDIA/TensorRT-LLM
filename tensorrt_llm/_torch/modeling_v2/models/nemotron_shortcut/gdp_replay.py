# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP decode rows through the fused gdp_conv_replay op and pre-serving warmup."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from .ops.ssm.gdp_replay_decode import gdp_replay_decode_op

# - TLLM_SHORTCUT_GDP_INLINE_CLAMP: exists to keep the decay floor inside gdp_conv_replay via
#   lower_bound=-clamp rather than mutating projection in place before the op; default "1" (inline);
#   set "0" to clamp projection logits before the call for bit-level A/B debugging.
_INLINE_CLAMP = os.environ.get("TLLM_SHORTCUT_GDP_INLINE_CLAMP", "1") == "1"
_DEFAULT_WARMUP_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def decay_logit_bound(a_log: torch.Tensor, dt_bias: torch.Tensor, clamp) -> torch.Tensor:
    """Largest BF16 decay logit ``a`` with ``-exp(a_log) * softplus(a + dt_bias) >= -clamp``."""
    if clamp is None:
        return torch.full_like(a_log, float("inf"), dtype=torch.bfloat16)
    target = float(clamp) * torch.exp(-a_log.double())
    bound = target + torch.log(-torch.expm1(-target)) - dt_bias.double()
    rounded = bound.to(torch.bfloat16)
    bits = rounded.view(torch.int16)
    value = rounded.double()
    above = value > bound
    step_down = torch.where(value > 0, bits - 1, bits + 1)
    step_down = torch.where(value == 0, torch.full_like(bits, -32767), step_down)
    return torch.where(above, step_down, bits).view(torch.bfloat16)


def prepare_replay_weights(layer: dict, clamp) -> None:
    """Pack per-layer gate parameters once at load."""
    a_log, dt_bias = layer["gdp_a_log"], layer["gdp_dt_bias"]
    layer["gdp_gate_params"] = torch.stack((a_log.float(), dt_bias.float())).contiguous()
    layer["gdp_a_max"] = decay_logit_bound(a_log, dt_bias, clamp)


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
    lower_bound = (
        None
        if not _INLINE_CLAMP or core.gdp_g_clamp_value is None
        else -abs(float(core.gdp_g_clamp_value))
    )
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
    capacity = replay.slots.numel()
    tokens = replay.spec.tokens
    counts = _warmup_row_counts(capacity, batch_sizes)
    max_count = max(counts, default=0)
    if max_count == 0:
        replay.compiled_rows = True
        return
    rows = projection.new_zeros((max_count * tokens, projection.stride(0)))
    rows = rows[:, : projection.shape[1]]
    idle = (replay.idle_slots,) + (replay.idle_words,) * 4
    for count in counts:
        _replay(core, layer, rows[: count * tokens], cache, count, idle)
    replay.compiled_rows = True


def gdp_replay_decode(core, layer, projection, cache, decodes, out_buf=None):
    """Normalized GDP outputs, BF16 [decodes * T, V * H], of the decode rows of ``projection``.

    ``cache.replay`` holds the rows staged for this step: slot -1 marks CUDA-graph padding and
    dummy requests, whose outputs are zeroed by ``zero_inactive_out=True``.
    """
    replay = cache.replay
    spec = replay.spec
    tokens = projection.shape[0] // decodes
    if tokens != spec.tokens or decodes > replay.slots.numel():
        raise RuntimeError(
            f"GDP replay was set up for {spec.tokens} tokens and {replay.slots.numel()} rows "
            f"per step, not {tokens} and {decodes}"
        )
    if not replay.compiled_rows and not torch.cuda.is_current_stream_capturing():
        warmup_replay_decode(core, layer, projection, cache)
    if not _INLINE_CLAMP:
        value = core.gdp_heads * core.gdp_dv
        conv_end = value + core.gdp_conv
        projection[
            :, conv_end + core.m * core.gdp_heads : conv_end + (core.m + 1) * core.gdp_heads
        ].clamp_(max=layer["gdp_a_max"])
    metadata = (replay.slots, replay.base, replay.hist_len, replay.ring_bank, replay.valid_len)
    return _replay(core, layer, projection, cache, decodes, metadata, out_buf=out_buf)


def seed_conv_ring(cache, slots: torch.Tensor) -> None:
    """Copy the prefill conv window of valid non-negative slots into conv-ring rows 0..2."""
    valid = slots[slots >= 0]
    if valid.numel() == 0:
        return
    rows = valid.long()
    window = cache.conv.index_select(0, rows)
    cache.conv_ring[:, : window.shape[-1]].index_copy_(0, rows, window.transpose(1, 2))
