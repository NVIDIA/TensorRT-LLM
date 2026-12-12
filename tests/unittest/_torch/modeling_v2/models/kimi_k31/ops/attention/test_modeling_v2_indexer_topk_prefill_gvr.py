# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 indexer_topk_prefill_gvr entry: each row's set equals the reference's
(ties to the smaller column)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
    prewarm_long_fp8_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_topk_order_remap import (
    dsa_topk_order_remap,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_prefill_gvr import (  # noqa: E501
    indexer_topk_prefill_gvr as op,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_topk_inputs as inputs  # noqa: E402
from _k31_utils import on_sm, sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells([c for c in op.CELLS if not c.spec.get("use_sfac128")], size_key=None)[:2]


def _build(spec, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ks, ke, start = [], [], 0
    for cached, new in spec["requests"]:
        for i in range(new):
            ks.append(start)
            ke.append(start + cached + i + 1)
        start += cached + new
    rows, n = len(ks), start
    stride = n + spec["logits_pad"]
    base = torch.full((rows, stride), float("nan"), dtype=torch.float32, device="cuda")
    if spec["data"] == "ties":
        base[:, :n] = torch.randint(0, 64, (rows, n), generator=gen, device="cuda").float()
    else:
        # Distinct values per row: a random permutation of a fixed grid (no tie anywhere).
        base[:, :n] = (
            torch.rand(rows, n, generator=gen, device="cuda").argsort(dim=1).float() - n / 2
        ) * 0.25
    return dict(
        logits=base[:, :n],
        row_starts=torch.tensor(ks, dtype=torch.int32, device="cuda"),
        row_ends=torch.tensor(ke, dtype=torch.int32, device="cuda"),
        indices=torch.full((rows, spec["index_topk"]), -5, dtype=torch.int32, device="cuda"),
        index_topk=spec["index_topk"],
    )


def _sorted(t):
    return torch.where(t < 0, 2**31 - 1, t).sort(dim=1).values


@pytest.mark.parametrize("keys", [65_539, 139_261, 262_144])
def test_prefill_page_sample_ties_at_window_edges(keys):
    col = torch.arange((keys + 3) // 4 * 4, dtype=torch.int32, device="cuda")
    scores = (col % 32 == 0).float().expand(4, -1).contiguous()[:, :keys]
    starts = col.new_tensor([0, 17, 33, 511])
    ends = col.new_tensor([keys, keys - 19, 679, 511])
    actual = col.new_empty((4, 2048))
    expected = torch.empty_like(actual)
    op.reference(scores, starts, ends, expected, 2048)
    op(scores, starts, ends, actual, 2048, tier_rows=512, balance_page_samples=True)
    assert torch.equal(_sorted(actual), _sorted(expected))


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    op(**args)
    out = args["indices"].clone()
    ref = torch.empty_like(out)
    op.reference(**dict(args, indices=ref))
    torch.cuda.synchronize()
    assert torch.equal(_sorted(out), _sorted(ref))


@on_sm(103)
@pytest.mark.parametrize(
    "cell", [c for c in op.CELLS if c.spec.get("use_sfac128")], ids=lambda c: c.why
)
def test_mxfp4_prefill_canonical_page_indices(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    args["tier_rows"] = cell.spec["tier_rows"]
    # All columns tie on this long row. The reference must select the first 2048.
    args["logits"][-1].fill_(-1)
    expected = torch.empty_like(args["indices"])
    op.reference(**dict(args, indices=expected))
    op(**args, use_sfac128=True, prefetch_long_rows=True)
    actual = args["indices"]
    assert torch.equal(_sorted(actual), _sorted(expected))

    # Non-monotonic physical pages make remapping before the logical sort observable.
    pages = (args["logits"].shape[1] + 63) // 64
    blocks = torch.arange(2 * pages - 1, -1, -1, device="cuda", dtype=torch.int32).view(2, pages)
    owners = (args["row_starts"] > 0).int()

    def page_rows(indices):
        return dsa_topk_order_remap(owners, blocks, indices, 64, 2048, 24 * 64, 17)

    assert torch.equal(page_rows(actual), page_rows(expected))


def test_long_fp8_prefetch_preserves_raw_rows_on_replay():
    cols = 131_079
    gen = torch.Generator(device="cuda").manual_seed(42017)
    scores = torch.randint(64, (4, cols + 1), generator=gen, device="cuda").float()[:, :cols]
    scores[1].fill_(1.0)
    starts = torch.tensor([1, 3, 61, 0], dtype=torch.int32, device="cuda")
    ends = torch.tensor([cols - 1, cols, 71, 0], dtype=torch.int32, device="cuda")
    expected = torch.empty((4, 2048), device="cuda", dtype=torch.int32)
    result = torch.empty_like(expected)
    # These four rows use the same plan as the larger prefill tile they belong to.
    op(scores, starts, ends, expected, 2048, tier_rows=512)
    prewarm_long_fp8_prefill()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(scores, starts, ends, result, 2048, tier_rows=512, prefetch_long_rows=True)
    graph.replay()
    assert torch.equal(result, expected)
    scores.neg_()
    ends[0] -= 239
    op(scores, starts, ends, expected, 2048, tier_rows=512)
    graph.replay()
    assert torch.equal(result, expected)
