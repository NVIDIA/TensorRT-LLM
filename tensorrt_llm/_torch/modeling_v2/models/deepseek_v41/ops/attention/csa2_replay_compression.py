# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ratio-2 compressor of an Encoder-replay context step (every target of the family): historical rows below the
Global claim publish nothing and, with no state page there, must not reach the unchecked prefill reduction."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._utils import maybe_pin_memory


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
    """The ratio-`ratio` compression batch of an Encoder-replay context step, from each request's group of its Global
    end on (None when no batch moves): `(rows, starts, cu_seq, cu_comp, out, max_outputs)`, made once per step."""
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
    fuse_max_rows: Optional[int] = None,
    plan_ready: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An owner's `csa2_compressor_project` on the step's plan batch, except a ratio-2 owner of an Encoder-replay step,
    which compresses only its `csa2_replay_compression_batch` rows; `plan_ready` changes launch timing only."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_compressor import (
        COMPRESS_DECODE_MAX_ROWS,
        csa2_compressor_project,
    )

    fuse = {} if fuse_max_rows is None else {"fuse_max_rows": fuse_max_rows}
    # a step within the one-launch row bound keeps the plan batch: replays start at 0, where all pages are provisioned
    bound = COMPRESS_DECODE_MAX_ROWS if fuse_max_rows is None else fuse_max_rows
    replay = (
        csa2_replay_compression_batch(ctx, ratio) if ratio == 2 and src.shape[0] > bound else None
    )
    if replay is None:
        return csa2_compressor_project(
            src, *state, ends, starts, cu_seq, cu_comp, max_outputs, norm_w, eps, wk, ratio, **fuse,
            plan_ready=plan_ready,
        )  # fmt: skip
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
            **fuse,
        )
        lat.index_copy_(0, out, r_lat[: out.shape[0]])
        k_raw.index_copy_(0, out, r_k[: out.shape[0]])
    return lat, k_raw
