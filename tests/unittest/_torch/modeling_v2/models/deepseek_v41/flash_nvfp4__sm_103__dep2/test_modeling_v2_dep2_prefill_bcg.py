# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep2's breakable two-pass prefill graphs (`prefill_graphs.py`): bucket selection as stock's, and a pass graph that
captures every bucket on first use and replays with eager breaks over the live rows."""

from bisect import bisect_left
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.configs.deepseek_v41 import decoder_pass_buckets
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2 import (
    prefill_graphs as pg,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import eager_on_graph

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata


@pytest.mark.parametrize(
    ("window", "limit", "count"), [(128, 8064, 27), (140, 8064, 26), (140, 560, 4), (128, 127, 1)]
)
def test_decoder_pass_buckets(window: int, limit: int, count: int) -> None:
    buckets = decoder_pass_buckets(window, limit)
    assert len(buckets) == count
    assert buckets[-1] == limit
    assert buckets == tuple(sorted(set(buckets)))
    assert all(0 < bucket < limit and bucket % window == 0 for bucket in buckets[:-1])
    assert {units * window for units in (28, 42) if units * window <= limit}.issubset(buckets)
    for rows in range(1, limit + 1):
        padding = buckets[bisect_left(buckets, rows)] - rows
        assert padding <= max(window - 1, rows // 4)


@pytest.mark.parametrize("window", [0, -1])
def test_decoder_pass_buckets_rejects_nonpositive_window(window: int) -> None:
    with pytest.raises(ValueError, match="The decoder replay window must be positive"):
        decoder_pass_buckets(window, 8064)


@pytest.mark.parametrize(
    "counts,want",
    [
        ([11000, 10500], 12288),  # both ranks run the largest rank's bucket
        ([2048, 1500], 2048),
        ([32768, 31000], 32768),
        ([8000, 100], 8192),  # any padding: the MoE routes padding rows nowhere
        ([4000, 0], None),  # a rank without rows runs eagerly
        ([], None),
    ],
)
def test_encoder_select(counts, want, monkeypatch):
    monkeypatch.setattr(pg, "_sm107_geometry", lambda: False)  # stock's buckets
    g = pg.EncoderPassGraph(lambda *a: None, pg.PassGraphPool(), 2)
    assert g.select(counts, 32768) == want
    assert g.buckets[-1] == 32768


def test_decoder_select(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models import deepseekv41_decoder_graph as stock

    tune = Mock()
    monkeypatch.setattr(stock.MXFP8GemmRunner, "tune_exact_rows", tune)
    stock_graph = stock.DecoderPassGraph(Mock(), 140, stock.PassGraphPool())
    dep2_graph = pg.DecoderPassGraph(Mock(), pg.PassGraphPool(), 2, 140)
    for counts, expected in (
        ([560, 700], 700),
        ([3000, 3920], 3920),
        ([4000, 3000], 4060),
        ([5880, 3000], 5880),
        ([0, 0], None),
        ([8064, 10], 8064),
        ([8065, 10], None),
    ):
        metadata = cast(
            "CSA2TrtllmMetadata",
            SimpleNamespace(all_rank_num_tokens=counts, max_num_tokens=32768, max_num_requests=256),
        )
        assert stock_graph.select(metadata) == expected
        assert dep2_graph.select(counts, 32768, 256) == expected
    tune.assert_called_once_with(stock_graph.buckets)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_capture_all_then_replay_with_live_breaks():
    """Graph segments run over the bucket's rows; the eager break between them sees only the live rows of the replay
    (none during the warm runs and captures). Every bucket is captured on first use."""
    seen = []

    def body(x, live, counts, padding):
        y = torch.where(
            padding, 0.0, x * 2
        )  # a graph segment; padding rows (past the replay's live rows) zeroed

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
    # warm runs and captures: no live rows; then the replay's break with the 6 live rows of the 8-row bucket
    assert [s[0] for s in seen[:-1]] == [0] * 4 and seen[-1][:2] == (6, 8)
    assert torch.equal(out, x * 2 + 1001)
    full = g._graphs[8].outputs[
        0
    ]  # the bucket's whole output: the 2 padding rows saw padding = True
    assert torch.equal(full[6:], torch.ones_like(full[6:]))
    seen.clear()
    (out,) = g.replay(4, (x[:3],), 3, None, None, [3, 2])
    assert torch.equal(out, x[:3] * 2 + 1001) and seen == [(3, 4, [4, 4])]
