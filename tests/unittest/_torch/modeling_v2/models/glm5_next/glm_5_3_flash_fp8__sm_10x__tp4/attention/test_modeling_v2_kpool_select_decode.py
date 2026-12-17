# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the glm5_next fp8 tp4 entry kpool_select_decode: its cells against the reference, and the
CuTe DSL kernel against ``kpool_select``'s Triton kernel bit for bit over score distributions and lengths."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.kernels.attention import (  # noqa: E501
    kpool_select_decode as kernel,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.kpool_select import (  # noqa: E501
    kpool_select,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.kpool_select_decode import (  # noqa: E501
    kpool_select_decode,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

DEVICE = "cuda"
TPB, KPOOL, SELECT_K, PAGES, SLOTS = 32, 4, 512, 4100, 60000
POOLS = PAGES * TPB // KPOOL
KW = dict(select_k=SELECT_K, kpool=KPOOL, base_row=96, rows_per_slot=384, out_width=2051)


def _scores(kind: str, rows: int, g: torch.Generator, levels: int = 0) -> torch.Tensor:
    s = torch.randn(rows, POOLS, generator=g, device=DEVICE)
    if levels:
        return (s * levels).round() / levels
    if kind == "zeros":
        keep = torch.rand(rows, POOLS, generator=g, device=DEVICE) < 0.03
        return torch.where(keep, s.abs(), torch.zeros_like(s))
    if kind == "equal":
        return torch.full_like(s, 0.75)
    if kind == "signed_zeros":
        z = torch.zeros_like(s)
        z[:, 1::3] = -0.0
        z[:, 2::7] = 1e-40
        return torch.where(torch.rand(rows, POOLS, generator=g, device=DEVICE) < 0.5, z, s * 1e-3)
    if kind == "runs":
        idx = torch.arange(POOLS, device=DEVICE) // 37
        return torch.randn(rows, POOLS // 37 + 1, generator=g, device=DEVICE)[:, idx].contiguous()
    if kind == "special":
        s[:, 5], s[:, 7], s[:, 11], s[:, 13] = (
            float("inf"),
            -float("inf"),
            float("nan"),
            -float("nan"),
        )
    return s


def _lengths(spec: dict) -> torch.Tensor:
    if "lengths" in spec:
        return torch.tensor(spec["lengths"], dtype=torch.int64, device=DEVICE)
    kv = spec["kv"] - torch.arange(spec["requests"], device=DEVICE) % 4
    steps = torch.arange(spec["tokens"], device=DEVICE)
    return (kv[:, None] - spec["tokens"] + 1 + steps).reshape(-1).to(torch.int64)


def _args(spec: dict, seed: int) -> tuple:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    visible = _lengths(spec)
    rows = visible.shape[0]
    scores = _scores(spec.get("kind", "randn"), rows, g, spec.get("levels", 0))
    tables = torch.randint(0, SLOTS, (rows, PAGES), generator=g, device=DEVICE, dtype=torch.int64)
    return scores, visible, tables, TPB


def _triton(scores, visible, tables, tpb):
    """``kpool_select`` without request_ids, which runs its Triton kernel."""
    return kpool_select(scores, visible, tables, tpb, **KW)


@pytest.mark.parametrize(
    "cell", kpool_select_decode.CELLS, ids=[c.why[:44] for c in kpool_select_decode.CELLS]
)
def test_kpool_select_decode_matches_reference(cell, certifying):  # noqa: F811
    """Packed rows, lengths and the nonempty mask equal top-k + expand + compaction of the pools sorted by
    index, and the Triton kernel's output."""
    certifying(kpool_select_decode)
    args = _args(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    assert kernel.supports(*args, SELECT_K, KPOOL, KW["out_width"])
    out = kpool_select_decode(*args, **KW)
    ref = kpool_select_decode.reference(*args, **KW)
    for got, want in zip(out, ref):
        assert torch.equal(got, want)
    for got, want in zip(out, _triton(*args)):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "kind", ["randn", "zeros", "equal", "signed_zeros", "runs", "special", "levels4", "levels64"]
)
def test_kpool_select_decode_is_the_triton_kernel(kind):
    """Bit for bit the Triton kernel's output over lengths around select_k, the shared-memory and register
    capacities and the widest table, for distributions with ties, signed zeros, NaN and infinities."""
    lengths = [
        0,
        1,
        3,
        4,
        7,
        2047,
        2048,
        2049,
        2051,
        2052,
        2053,
        5000,
        8191,
        8192,
        8195,
        13312,
        16383,
        16384,
        16388,
        20000,
        32000,
        48003,
        65535,
        65536,
        65537,
        70000,
        131071,
        131072,
    ]
    levels = int(kind[6:]) if kind.startswith("levels") else 0
    spec = dict(lengths=lengths, kind=kind, levels=levels)
    args = _args(spec, zlib.crc32(kind.encode()) % 2**31)
    scores, visible, tables, tpb = args
    # The rollout cache has 2052 pages and takes the 1024-thread selector on GB300.
    pages = 2052
    rows = sum(length <= pages * tpb for length in lengths)
    rollout = (
        scores[:rows, : pages * tpb // KPOOL].contiguous(),
        visible[:rows],
        tables[:rows, :pages],
        tpb,
    )
    for case in (args, rollout):
        for got, want in zip(kpool_select_decode(*case, **KW), _triton(*case)):
            assert torch.equal(got, want)


def test_kpool_select_decode_in_cuda_graph():
    """A captured launch reads its lengths and scores on replay: new values give the Triton kernel's result."""
    spec = dict(requests=4, tokens=4, kv=20000)
    scores, visible, tables, tpb = _args(spec, 7)
    kpool_select_decode(scores, visible, tables, tpb, **KW)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = kpool_select_decode(scores, visible, tables, tpb, **KW)
    g = torch.Generator(device=DEVICE).manual_seed(11)
    for kv in (1500, 30000, 9000):
        scores.copy_(torch.randn(scores.shape, generator=g, device=DEVICE))
        visible.copy_(kv + torch.arange(visible.shape[0], device=DEVICE) % 7)
        graph.replay()
        for got, want in zip(out, _triton(scores, visible, tables, tpb)):
            assert torch.equal(got, want)
