# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`qsa_topk_expand_cluster(..., cowrite=True, lean=True)`: the cluster top-k's lean form.

* **GPU, every cell** of the op, every forced cluster size, and decode-shaped launches under the
  placements the generation step uses (clusters of 2 with `solo_blocks`, with the row map, clusters
  of 4 and 8), eagerly and replayed from a CUDA graph over fresh scores: `topk_indices` and the
  token selection of the lean form are bitwise the coalesced launch's, and the reference's; the
  lean kernel in clusters of 8 too (`LEAN_CLUSTERS` widened), which the launch leaves to the base
  kernel by default.
* **CPU**: `lean` without `cowrite` is refused; the reference ignores `lean`.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_topk_expand_cluster__decode as op,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the cluster top-k is served on SM10x",
)
K, CR, TOKEN_TOPK = 512, 4, 2048
W = 65568


def _operands(spec, seed: int, device):
    """One cell's arguments (the cowrite test's builder): garbage and a NaN past each row's
    window, which no form may read."""
    g = torch.Generator(device=device).manual_seed(seed)
    W_ = spec["width"]
    if "requests" in spec:
        pos = torch.cat(
            [torch.arange(s, s + c, dtype=torch.int64, device=device) for s, c in spec["requests"]]
        )
        seqlen = torch.cat(
            [torch.full((c,), s + c, dtype=torch.int32, device=device) for s, c in spec["requests"]]
        )
    else:
        pos = torch.tensor(spec["pos"], dtype=torch.int64, device=device)
        seqlen = (pos + 1).to(torch.int32)
    rows = pos.numel()
    scores = torch.randn(rows, W_, generator=g, device=device).abs() * 3.0
    if spec.get("relu_sparse"):
        scores = torch.relu(torch.randn(rows, W_, generator=g, device=device) - 2.2)
        scores[:, ::7] = -0.0
    if spec.get("relu_sum"):
        scores = torch.zeros(rows, W_, device=device)
        for _ in range(4):
            scores += torch.relu(torch.randn(rows, W_, generator=g, device=device))
        scores *= 0.0884
    if spec.get("equal"):
        scores = torch.full((rows, W_), 0.5, device=device)
    if spec.get("lognormal"):
        scores = torch.exp(1.74 + 0.2 * torch.randn(rows, W_, generator=g, device=device))
        scores = scores.to(torch.bfloat16).float()
        scores[::2, 5] = 0.0
    if spec.get("coarse"):
        scores = torch.randn(rows, W_, generator=g, device=device).mul(8).round().div(8).abs()
    ends = ((pos + 1) // CR).to(torch.int32)
    cols = torch.arange(W_, device=device)
    scores = torch.where(cols[None, :] >= ends[:, None], 1.0e30, scores)
    scores = torch.where(cols[None, :] == ends[:, None] + 3, float("nan"), scores)
    return scores, ends, pos, seqlen


def _decode_spec(requests: int, rows_a_request: int, relu_sum=True, **kw):
    """`requests` contexts spread 4.8k..220.8k tokens (the generation micro's), `rows_a_request`
    verify rows each (4: a trunk call, 1: a draft call)."""
    lens = [int(4800 + (220800 - 4800) * i / max(requests - 1, 1)) for i in range(requests)]
    return dict(requests=tuple((L, rows_a_request) for L in lens), relu_sum=relu_sum, width=W, **kw)


#: (spec, launch knobs) of the generation step's launches: the dep8 trunk at 8 / 16 / 24 requests
#: and their draft calls, a tep4 trunk / draft, and coarse (tied) scores under each placement.
_DECODE = (
    ("d8c8 trunk (32 rows, c4)", _decode_spec(8, 4), {}),
    ("d8c8 draft (8 rows, c8)", _decode_spec(8, 1), {}),
    ("d8c16 trunk (64 rows, c2 solo)", _decode_spec(16, 4), dict(solo_blocks=8192)),
    ("d8c16 trunk forced c4", _decode_spec(16, 4), dict(cluster=4)),
    ("d8c16 draft (16 rows, c4)", _decode_spec(16, 1), {}),
    ("d8c24 trunk (96 rows, c2 solo map)", _decode_spec(24, 4), dict(solo_blocks=8192, pairs=76)),
    ("d8c24 draft (24 rows, c4)", _decode_spec(24, 1), {}),
    ("d8c48 trunk (192 rows, c2 solo 32768)", _decode_spec(48, 4), dict(solo_blocks=32768)),
    (
        "tep4 b4 trunk (16 rows, c4)",
        dict(requests=tuple((113000 + 20000 * i, 4) for i in range(4)), relu_sum=True, width=W),
        {},
    ),  # noqa: E501
    (
        "tep4 b2 draft (2 rows, c8)",
        dict(requests=((103000, 1), (123000, 1)), relu_sum=True, width=W),
        {},
    ),  # noqa: E501
    (
        "coarse ties, c2 solo",
        _decode_spec(16, 4, relu_sum=False, coarse=True),
        dict(solo_blocks=8192),
    ),  # noqa: E501
    (
        "coarse ties, c2 map",
        _decode_spec(24, 4, relu_sum=False, coarse=True),
        dict(solo_blocks=8192, pairs=76),
    ),  # noqa: E501
    ("coarse ties, c4", _decode_spec(8, 4, relu_sum=False, coarse=True), {}),
    ("coarse ties, c8", _decode_spec(3, 4, relu_sum=False, coarse=True), {}),
    (
        "lognormal bf16 ties, c2",
        _decode_spec(16, 4, relu_sum=False, lognormal=True),
        dict(solo_blocks=8192),
    ),  # noqa: E501
)


def _launch(scores, ends, pos, seqlen, lean, **knobs):
    rows = scores.shape[0]
    topk = torch.full((rows, K), -7, dtype=torch.int32, device=scores.device)
    sel = op.qsa_topk_expand_cluster(
        scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, cowrite=True, lean=lean, **knobs
    )
    return topk, sel


def _check(spec, knobs, seed):
    device = torch.device("cuda")
    scores, ends, pos, seqlen = _operands(spec, seed, device)
    t0, s0 = _launch(scores, ends, pos, seqlen, False, **knobs)
    t1, s1 = _launch(scores, ends, pos, seqlen, True, **knobs)
    torch.cuda.synchronize()
    assert torch.equal(t1, t0), "block list"
    assert torch.equal(s1, s0), "token selection"
    want_topk, want_sel = op.qsa_topk_expand_cluster.reference(
        scores, ends, pos, seqlen, t0.clone(), CR, TOKEN_TOPK
    )
    assert torch.equal(t1, want_topk) and torch.equal(s1, want_sel), "reference"

    # Captured once, replayed over fresh scores in the static buffer.
    s_scores = scores.clone()
    topk = torch.full_like(t0, -7)
    out = torch.empty_like(s0)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        op.qsa_topk_expand_cluster(
            s_scores, ends, pos, seqlen, topk, CR, TOKEN_TOPK, out=out, cowrite=True, lean=True,
            **knobs,
        )  # fmt: skip
    torch.cuda.current_stream().wait_stream(stream)
    for k in range(2):
        fresh, _, _, _ = _operands(spec, seed + 1 + k, device)
        s_scores.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        want_topk, want_sel = op.qsa_topk_expand_cluster.reference(
            s_scores, ends, pos, seqlen, topk.clone(), CR, TOKEN_TOPK
        )
        assert torch.equal(topk, want_topk) and torch.equal(out, want_sel), f"replay {k}"


def _knobs(spec) -> dict:
    return {k: spec[k] for k in ("solo_blocks", "pairs") if k in spec}


@_GPU
@pytest.mark.parametrize("cell", op.qsa_topk_expand_cluster.CELLS, ids=lambda c: c.why[:40])
def test_lean_is_bitwise_on_every_cell(cell):
    _check(cell.spec, _knobs(cell.spec), zlib.crc32(cell.why.encode()) % 2**31)


@_GPU
@pytest.mark.parametrize("cluster", op.FORCED_CLUSTERS)
@pytest.mark.parametrize("cell", op.qsa_topk_expand_cluster.CELLS[:6], ids=lambda c: c.why[:40])
def test_lean_is_bitwise_in_forced_clusters(cell, cluster):
    _check(cell.spec, dict(cluster=cluster), zlib.crc32(cell.why.encode()) % 2**31 + cluster)


@_GPU
@pytest.mark.parametrize("case", _DECODE, ids=lambda c: c[0])
def test_lean_is_bitwise_on_decode_launches(case):
    name, spec, knobs = case
    _check(spec, knobs, zlib.crc32(name.encode()) % 2**31)


@_GPU
@pytest.mark.parametrize(
    "case", [c for c in _DECODE if "c8" in c[0] or "draft" in c[0]], ids=lambda c: c[0]
)
def test_lean_kernel_is_bitwise_in_clusters_of_8(case, monkeypatch):
    """The lean kernel itself in clusters of 8 too (the launch runs the base kernel there by
    default, `LEAN_CLUSTERS`): still the same selection."""
    monkeypatch.setattr(op, "LEAN_CLUSTERS", (2, 4, 8))
    name, spec, knobs = case
    _check(spec, knobs, zlib.crc32(name.encode()) % 2**31 + 8)


@pytest.mark.cpu_only
def test_lean_needs_cowrite_and_the_reference_ignores_it():
    rows, W_ = 2, 4100
    scores = torch.rand(rows, W_)
    ends = torch.tensor([W_, 300], dtype=torch.int32)
    pos = (ends.to(torch.int64) * CR - 1).clamp(min=0)
    lens = (pos + 1).to(torch.int32)
    topk = torch.full((rows, K), -7, dtype=torch.int32)
    a = op.qsa_topk_expand_cluster.reference(scores, ends, pos, lens, topk, CR, TOKEN_TOPK)
    b = op.qsa_topk_expand_cluster.reference(
        scores, ends, pos, lens, topk, CR, TOKEN_TOPK, cowrite=True, lean=True
    )
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    op.qsa_topk_expand_cluster.is_valid(
        scores, ends, pos, lens, topk, CR, TOKEN_TOPK, cowrite=True, lean=True
    )
    with pytest.raises(AssertionError):
        op.qsa_topk_expand_cluster.is_valid(
            scores, ends, pos, lens, topk, CR, TOKEN_TOPK, cowrite=False, lean=True
        )
