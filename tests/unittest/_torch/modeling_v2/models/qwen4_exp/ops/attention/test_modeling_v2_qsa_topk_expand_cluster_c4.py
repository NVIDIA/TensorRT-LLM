# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`qsa_topk_expand_cluster(..., cluster=4)` past 37 rows, and the trunk placement that asks for it
(`TRTLLM_QWEN4_EXP_DP_TOPK_C4_ROWS`).

* **GPU**: at 38..104 decode rows over a 65568-wide table (windows from a few blocks to the whole
  table, one ~220k-token row, coarse scores with ties at the threshold), clusters of 4 give
  `topk_indices` and the token selection bitwise equal to the placement the trunk runs today
  (clusters of 2 with `solo_blocks` 8192, and the row map from 77 rows), with and without
  `cowrite`, eagerly and replayed from a CUDA graph over fresh scores; and equal to the reference.
* **CPU**: the switch's parsing and the placement it gives (trunk only, inside its range).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_topk_expand_cluster__decode as op,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the cluster top-k is served on SM10x",
)
K, CR, TOKEN_TOPK, W = 512, 4, 2048, 65568


def _operands(rows: int, seed: int, device):
    g = torch.Generator(device=device).manual_seed(seed)
    # Windows (blocks): mostly 10k..40k (40k..160k tokens), one row near the whole table, a few
    # short ones (solo-sized and below k), as a verify step's rows of ~110k-token requests.
    ends = torch.randint(10000, 40000, (rows,), generator=g, device=device)
    ends[0] = W - 5
    ends[1 % rows] = 55200
    ends[2 % rows] = 3
    ends[3 % rows] = 511
    ends[4 % rows] = 8000
    pos = (ends.to(torch.int64) * CR - 1).clamp(min=0) + torch.randint(
        0, CR, (rows,), generator=g, device=device
    )
    seqlen = (pos + 1).to(torch.int32)
    ends = ((pos + 1) // CR).to(torch.int32)
    # Coarse relu-sum scores: exact ties inside the top-k and at its threshold.
    scores = torch.zeros(rows, W, device=device)
    for _ in range(4):
        scores += torch.relu(torch.randn(rows, W, generator=g, device=device))
    scores = (scores * 0.0884 * 16).round() / 16
    cols = torch.arange(W, device=device)
    scores = torch.where(cols[None, :] >= ends[:, None], 1.0e30, scores)
    return scores.float().contiguous(), ends, pos, seqlen


def _today(rows: int) -> dict:
    """The trunk's placement past 37 rows before the switch (`_TOPK_PLACEMENT`)."""
    if rows <= 76:
        return dict(solo_blocks=8192)
    if rows <= 104:
        return dict(
            solo_blocks=8192, pairs=torch.cuda.get_device_properties(0).multi_processor_count // 2
        )
    return dict(solo_blocks=32768)


def _run(scores, ends, pos, seqlen, cowrite, **knobs):
    rows = scores.shape[0]
    topk = torch.full((rows, K), -7, dtype=torch.int32, device=scores.device)
    sel = op.qsa_topk_expand_cluster(
        scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, cowrite=cowrite, **knobs
    )
    return topk, sel


@_GPU
@pytest.mark.parametrize("rows", [38, 40, 48, 52, 60, 64, 72, 76, 80, 96, 104])
@pytest.mark.parametrize("cowrite", [False, True])
def test_clusters_of_four_are_bitwise_todays_placement(rows, cowrite):
    device = torch.device("cuda")
    scores, ends, pos, seqlen = _operands(rows, 1000 + rows, device)
    t0, s0 = _run(scores, ends, pos, seqlen, cowrite, **_today(rows))
    t4, s4 = _run(scores, ends, pos, seqlen, cowrite, cluster=4)
    torch.cuda.synchronize()
    assert torch.equal(t4, t0), "block list"
    assert torch.equal(s4, s0), "token selection"
    want_topk, want_sel = op.qsa_topk_expand_cluster.reference(
        scores, ends, pos, seqlen, t0.clone(), CR, TOKEN_TOPK
    )
    assert torch.equal(t4, want_topk) and torch.equal(s4, want_sel)


@_GPU
@pytest.mark.parametrize("rows", [38, 40, 48, 52, 60, 64, 72, 76, 80, 96, 104])
@pytest.mark.parametrize("cowrite", [False, True])
def test_clusters_of_four_replayed_from_a_graph(rows, cowrite):
    device = torch.device("cuda")
    scores, ends, pos, seqlen = _operands(rows, 2000 + rows, device)
    s_scores = scores.clone()
    topk = torch.full((rows, K), -7, dtype=torch.int32, device=device)
    out = torch.empty((rows, TOKEN_TOPK + CR - 1), dtype=torch.int32, device=device)
    _run(s_scores, ends, pos, seqlen, cowrite, cluster=4)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        op.qsa_topk_expand_cluster(
            s_scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, out=out, cowrite=cowrite, cluster=4
        )
    torch.cuda.current_stream().wait_stream(stream)
    for k in range(2):
        fresh, _, _, _ = _operands(rows, 3000 + 7 * rows + k, device)
        s_scores.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        want_topk, want_sel = op.qsa_topk_expand_cluster.reference(
            s_scores, ends, pos, seqlen, topk.clone(), CR, TOKEN_TOPK
        )
        assert torch.equal(topk, want_topk) and torch.equal(out, want_sel)


@pytest.mark.cpu_only
def test_is_valid_refuses_other_cluster_sizes():
    rows = 40
    scores = torch.rand(rows, 4100)
    ends = torch.full((rows,), 4100, dtype=torch.int32)
    pos = torch.full((rows,), 4100 * CR - 1, dtype=torch.int64)
    seqlen = (pos + 1).to(torch.int32)
    topk = torch.zeros(rows, K, dtype=torch.int32)
    for c in (0, 2, 4):
        op.qsa_topk_expand_cluster.is_valid(
            scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, cluster=c
        )
    for c in (1, 3, 8):
        with pytest.raises(AssertionError):
            op.qsa_topk_expand_cluster.is_valid(
                scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, cluster=c
            )


@pytest.mark.cpu_only
def test_the_switch_places_trunk_rows_only_inside_its_range(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
        modeling as m,
    )

    class _S:
        def __init__(self, rows):
            self.shape = (rows, W)

    def place(raw, rows, draft=False):
        if raw is None:
            monkeypatch.delenv(m.DP_TOPK_C4_ENV, raising=False)
        else:
            monkeypatch.setenv(m.DP_TOPK_C4_ENV, raw)
        m._topk_c4_rows.cache_clear()
        return m._topk_placement(_S(rows), draft) if rows <= 76 else m._topk_c4_rows()

    assert place(None, 48) == dict(solo_blocks=8192, pairs=0)
    assert place("0", 64) == dict(solo_blocks=8192, pairs=0)
    assert place("1", 38) == dict(cluster=4)
    assert place("1", 52) == dict(cluster=4)
    assert place("1", 56) == dict(solo_blocks=8192, pairs=0)
    assert place("38:76", 76) == dict(cluster=4)
    assert place("1", 48, draft=True) == dict(solo_blocks=32768, pairs=0)
    assert place("40:64", 38) == dict(solo_blocks=8192, pairs=0)
    assert place("40:64", 64) == dict(cluster=4)
    for bad in ("12:40", "40:300", "x", "64:40"):
        monkeypatch.setenv(m.DP_TOPK_C4_ENV, bad)
        m._topk_c4_rows.cache_clear()
        with pytest.raises(ValueError):
            m._topk_c4_rows()
    m._topk_c4_rows.cache_clear()
