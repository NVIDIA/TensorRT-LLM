# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restrict ratio-2 compressor state access to mapped pages during encoder replay.

The replay prefix rebuilds the encoder state. Its completed compression groups already exist in
the global cache. Earlier compressor pages can be unmapped, so exclude those groups from the
kernel input and scatter the new results back into their original slots.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._utils import maybe_pin_memory

from .csa2_compressor import COMPRESS_DECODE_MAX_ROWS, csa2_compressor_project


def _replay_batch(ctx, ratio: int, hist: Tuple[int, ...]) -> Optional[tuple]:
    rows, starts, cu_seq, cu_comp, out, base, moved = [], [], [0], [0], [], 0, False
    for t0, t1, r, span in ctx.segs:
        start, h = span - (t1 - t0), (hist[r] if r < len(hist) else 0)
        first = start if h <= 0 else min(span, max(start, h - h % ratio))
        moved |= first != start
        rows.extend(range(t0 + first - start, t1))
        starts.append(first)
        cu_seq.append(cu_seq[-1] + span - first)
        groups = span // ratio - first // ratio
        cu_comp.append(cu_comp[-1] + groups)
        lead = base + first // ratio - start // ratio  # the plan's row of the batch's first group
        out.extend(range(lead, lead + groups))
        base += span // ratio - start // ratio
    if not moved:
        return None
    dev = ctx.pos.device

    def up(values, dtype):
        return maybe_pin_memory(torch.tensor(values, dtype=dtype)).to(dev, non_blocking=True)

    return (
        up(rows, torch.int64),
        up(starts, torch.int32),
        up(cu_seq, torch.int32),
        up(cu_comp, torch.int32),
        up(out, torch.int64),
        max(1, max(b - a for a, b in zip(cu_comp, cu_comp[1:]))),
    )


def csa2_replay_compression_batch(ctx, ratio: int) -> Optional[tuple]:
    """Build the live token rows and their destination groups once per context step."""
    hist = ctx.hist_rows
    if ctx.paged or hist is None:
        return None
    key = ("replay_batch", ratio)
    hit = ctx.cache.get(key)
    if hit is not None and hit[0] is ctx.pos:
        return hit[1]
    value = _replay_batch(ctx, ratio, hist) if any(h > 0 for h in hist) else None
    ctx.cache[key] = (ctx.pos, value)
    return value


def csa2_replay_compress(
    ctx,
    src: torch.Tensor,
    state: tuple,
    ends: torch.Tensor,
    starts: torch.Tensor,
    cu_seq: torch.Tensor,
    cu_comp: torch.Tensor,
    max_outputs: int,
    norm_w: torch.Tensor,
    eps: float,
    wk: torch.Tensor,
    ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project only the uncached groups, preserving the row layout expected by the owner."""
    # Short steps run the fused compressor. Their replay starts at position zero, with all pages mapped.
    replay = (
        csa2_replay_compression_batch(ctx, ratio)
        if ratio == 2 and src.shape[0] > COMPRESS_DECODE_MAX_ROWS
        else None
    )
    if replay is None:
        return csa2_compressor_project(
            src, *state, ends, starts, cu_seq, cu_comp, max_outputs, norm_w, eps, wk, ratio
        )
    rows, r_starts, r_cu_seq, r_cu_comp, out, r_max = replay
    lat = src.new_zeros(src.shape[0], norm_w.shape[0])
    k_raw = src.new_zeros(src.shape[0], wk.shape[0])
    if rows.numel():
        r_lat, r_k = csa2_compressor_project(
            src.index_select(0, rows),
            *state,
            ends,
            r_starts,
            r_cu_seq,
            r_cu_comp,
            r_max,
            norm_w,
            eps,
            wk,
            ratio,
        )
        lat.index_copy_(0, out, r_lat[: out.shape[0]])
        k_raw.index_copy_(0, out, r_k[: out.shape[0]])
    return lat, k_raw
