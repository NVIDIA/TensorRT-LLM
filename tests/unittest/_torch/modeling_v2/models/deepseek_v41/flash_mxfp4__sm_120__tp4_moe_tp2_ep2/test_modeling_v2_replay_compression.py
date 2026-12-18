# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ratio-2 compression batch of an Encoder replay step on the sm_120 target, on CPU: each request compresses from
stock's owner start `min(end, max(start, hist_end - hist_end % 2))` on (`CSA2TrtllmMetadata._prepare_owner_tables`), so
the historical rows below the Global claim read and write no compressor state (their pages are unmapped), and every
compressed group lands on the row the plan's layout gives it. A repeated 34816-token prompt (reuse claim 34815, replay
from 34675) faulted before: its odd chunk start read the state of row 34674 through an unmapped page."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2 import (
        attention,
    )
except NoTarget as error:  # a build without this target's library; a broken library still fails
    pytest.skip(str(error), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def _ctx(segs, hist):
    n = segs[-1][1]
    return SimpleNamespace(
        segs=segs, hist_rows=hist, paged=False, pos=torch.zeros(n, dtype=torch.int64), cache={}
    )


def _expected(segs, hist, ratio=2):
    """Stock's owner start per request, the step rows from it, and the plan row of each batch group (the plan lays
    the groups `start // ratio .. span // ratio - 1` out request after request)."""
    rows, starts, out, base = [], [], [], 0
    for t0, t1, r, span in segs:
        start = span - (t1 - t0)
        h = hist[r]
        first = start if h <= 0 else min(span, max(start, h - h % ratio))
        starts.append(first)
        rows += list(range(t0 + first - start, t1))
        for g in range(start // ratio, span // ratio):
            if g >= first // ratio:
                out.append(base + g - start // ratio)
        base += span // ratio - start // ratio
    return rows, starts, out


@pytest.mark.parametrize(
    "segs, hist",
    [
        ([(0, 141, 0, 34816)], (34815,)),  # the repeated prompt: replay 34675.., claim 34815
        ([(0, 32, 0, 40), (32, 92, 1, 60), (92, 120, 2, 88)], (41, 0, 64)),  # starts 8 / 0 / 60
        ([(0, 7, 0, 7), (7, 20, 1, 33)], (6, 33)),
    ],
    ids=["repeated-prompt", "mixed", "short"],
)
def test_replay_batch_starts_at_the_global_end_group(segs, hist):
    rows, starts, cu_seq, cu_comp, out, max_outputs = attention._replay_compression_batch(
        _ctx(segs, hist), 2
    )
    e_rows, e_starts, e_out = _expected(segs, hist)
    assert rows.tolist() == e_rows and starts.tolist() == e_starts and out.tolist() == e_out
    lens = [span - s for (_, _, _, span), s in zip(segs, e_starts)]
    assert cu_seq.tolist() == [sum(lens[:i]) for i in range(len(lens) + 1)]
    groups = [span // 2 - s // 2 for (_, _, _, span), s in zip(segs, e_starts)]
    assert cu_comp.tolist() == [sum(groups[:i]) for i in range(len(groups) + 1)]
    assert max_outputs == max(1, max(groups))
    # a replaying request's batch starts on a group boundary: no state read below its claim
    assert all(s % 2 == 0 for s, h in zip(e_starts, hist) if h > 0)


def test_no_replay_keeps_the_plan_batch():
    assert attention._replay_compression_batch(_ctx([(0, 141, 0, 34816)], (0,)), 2) is None
    assert attention._replay_compression_batch(_ctx([(0, 8, 0, 40)], (32,)), 2) is None
    ctx = _ctx([(0, 141, 0, 34816)], (34815,))
    ctx.hist_rows = None
    assert attention._replay_compression_batch(ctx, 2) is None
