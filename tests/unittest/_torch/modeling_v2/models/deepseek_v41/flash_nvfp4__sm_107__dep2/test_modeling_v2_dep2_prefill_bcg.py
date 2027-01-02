# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 dep2's breakable two-pass prefill graphs (`prefill_graphs.py`): a pass graph captures every bucket on first
use, with the serving MoE communication timeouts, and replays with eager breaks over the live rows."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__dep2 import (
    prefill_graphs as pg,
)
from tensorrt_llm._torch.moe.fused_moe import moe_comm_timeout_guard
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import (
    DEFAULT_WARMUP_TIMEOUT_SEC,
    SERVING_TIMEOUT_ENV,
    MoECommTimeoutGuard,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import eager_on_graph


class _RecordingProxy:
    name = "recording"
    seconds = None

    def set_timeout_seconds(self, seconds):
        self.seconds = seconds


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_capture_all_then_replay_with_live_breaks(monkeypatch):
    """Graph segments run over the bucket's rows; the eager break between them sees only the live rows of the replay
    (none during the warm runs and captures). Every bucket is captured on first use, in a warm-up forward: the warm
    runs keep the warmup timeout and the captures take the serving one, which their replays keep."""
    guard = MoECommTimeoutGuard(environ={SERVING_TIMEOUT_ENV: "60"})
    monkeypatch.setattr(moe_comm_timeout_guard, "_DEFAULT_GUARD", guard)
    proxy = _RecordingProxy()
    guard.register(proxy)
    guard.set_warmup(True)
    seen, timeouts = [], []

    def body(x, live, counts, padding):
        timeouts.append((torch.cuda.is_current_stream_capturing(), proxy.seconds))
        # a graph segment; padding rows (past the replay's live rows) zeroed
        y = torch.where(padding, 0.0, x * 2)

        def bump(t):
            seen.append((live.rows, t.shape[0], list(counts)))
            if live.rows:
                t[: live.rows] += 1000

        eager_on_graph(bump)(y)
        return (y + 1,)  # another segment

    g = pg.EncoderPassGraph(body, pg.PassGraphPool(), 2)
    g.buckets = (4, 8)
    x = torch.arange(6, dtype=torch.float32, device="cuda")[:, None].repeat(1, 3)
    (out,) = g.replay(8, (x,), 6, None, None, [6, 5])
    assert g.captured and set(g._graphs) == {4, 8}
    warm, capture = (False, DEFAULT_WARMUP_TIMEOUT_SEC), (True, 60)
    assert timeouts == [warm, warm, capture, capture]
    assert proxy.seconds == DEFAULT_WARMUP_TIMEOUT_SEC  # the rest of the warm-up keeps its timeout
    # warm runs and captures: no live rows; then the replay's break with the 6 live rows of the 8-row bucket
    assert [s[0] for s in seen[:-1]] == [0] * 4 and seen[-1][:2] == (6, 8)
    assert torch.equal(out, x * 2 + 1001)
    # the bucket's whole output: the 2 padding rows saw padding = True
    full = g._graphs[8].outputs[0]
    assert torch.equal(full[6:], torch.ones_like(full[6:]))
    seen.clear()
    (out,) = g.replay(4, (x[:3],), 3, None, None, [3, 2])
    assert torch.equal(out, x[:3] * 2 + 1001) and seen == [(3, 4, [4, 4])]
