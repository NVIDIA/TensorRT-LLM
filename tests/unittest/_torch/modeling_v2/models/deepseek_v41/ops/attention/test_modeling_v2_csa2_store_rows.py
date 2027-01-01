# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_store_rows entries: the engine's fused quantize-store (`csa2_store_rows`) and in-place
rope (`csa2_rope_inplace`) against the plain-torch references.

The fused kernel and the references may land one quantization step apart on rare ties, so the store is
gated on the decoded rows (max abs difference below 0.6, one fp8 / fp4 step at these magnitudes) and on
the share of differing bytes (below 1%); the in-place rope is gated at 0.05 absolute on bf16 values of
magnitude ~1 (one bf16 ulp is 2^-8 ~ 0.004, the rotation adds two products and a sum). The `packed_scale_stores`
cells (the dep target's vector store) run on SM107.
"""

import pytest
import torch
from _v41_util import DEV

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_unpack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (  # noqa: E501
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (  # noqa: E501
    _footer_offsets,
    csa2_gather_rows_footer,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (  # noqa: E501
    csa2_rope_inplace,
    csa2_stock_rope_table,
    csa2_store_rows,
    k4_pad_slots,
)

# `mla_rope_inplace` (plain CUDA) and the fused row store (SIMT CuTe DSL) are certified on sm_10x and sm_120
_ROPE_ARCHS = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (
        torch.cuda.get_device_capability()[0] == 10 or torch.cuda.get_device_capability() == (12, 0)
    ),
    reason="certified on sm_10x and sm_120",
)


def _table(seq=4096):
    return csa2_rope_table(64, seq, 65536, 160000.0, 16.0, 32, 1, DEV)


@_ROPE_ARCHS
@pytest.mark.parametrize(
    "cell", csa2_rope_inplace.CELLS, ids=[c.why[:44] for c in csa2_rope_inplace.CELLS]
)
def test_rope_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_rope_inplace)
    s = cell.spec
    torch.manual_seed(0)
    n, table = s["n"], _table()
    x = torch.randn(n, s["heads"], s["dim"], device=DEV).bfloat16()
    pos = torch.randint(0, 4000, (n,), device=DEV, dtype=torch.int32)
    cos_sin = csa2_stock_rope_table(table)
    inverse, pdl = s.get("inverse", False), s.get("pdl", False)
    ref = csa2_rope_inplace.reference(x, pos, cos_sin, inverse)
    y = x.clone()
    got = csa2_rope_inplace(y, pos, cos_sin, inverse, pdl=pdl)
    assert got is y, "the rotation is in place and returns its input"
    assert (y.float() - ref.float()).abs().max() < 0.05


@_ROPE_ARCHS
@pytest.mark.parametrize(
    "cell", csa2_store_rows.CELLS, ids=[c.why[:44] for c in csa2_store_rows.CELLS]
)
def test_store_certified_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if s.get("packed_scale_stores") and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the packed-scale vector store is the dep target's on SM107")
    certifying(csa2_store_rows)
    torch.manual_seed(1)
    n, table = s["n"], _table()
    rows = 64 * 40
    pools = {
        k: torch.zeros(rows, w, dtype=torch.uint8, device=DEV)
        for k, w in (("swa", 528), ("main", 288))
    }
    pages = torch.zeros(rows // 64 * 64 * 68, dtype=torch.uint8, device=DEV)
    pos = torch.randint(0, 4000, (n,), device=DEV, dtype=torch.int32)
    slots = torch.randperm(rows, device=DEV)[: min(n, rows)].long()
    slots = torch.cat(
        [slots, torch.full((n - len(slots),), -1, device=DEV, dtype=torch.long)]
    )  # rows past the pool are skipped
    slots[::7] = -1
    vals = torch.randn(n, 512, device=DEV).bfloat16()
    kv = torch.randn(n, 128, device=DEV).bfloat16()
    w = torch.rand(512, device=DEV).bfloat16() + 0.5
    wk = torch.rand(128, device=DEV).bfloat16() + 0.5
    rs = csa2_stock_rope_table(table)
    q = (
        (torch.randn(n, 32, 128, device=DEV) * s.get("q_scale", 1.0)).bfloat16()
        if s["index_q"]
        else None
    )
    qrope = (pos[:, None].expand(-1, 32).reshape(-1), rs, 64) if s.get("index_q_rope") else None

    def specs(p, g):
        swa = (p["swa"], slots, vals, (w, 1e-6), (pos, rs, 64)) if s.get("swa", True) else None
        main = (p["main"], slots, vals, None, (pos, rs, 64)) if s["main"] else None
        idx = (g, slots, kv, (wk, 1e-6), (pos, rs, 64)) if s["index"] else None
        return swa, main, idx, q

    pad, packed_scales = s.get("index_q_pad", 0), s.get("packed_scale_stores", False)
    got_pools = {k: v.clone() for k, v in pools.items()}
    got_pages = pages.clone()
    got_q = csa2_store_rows(
        *specs(got_pools, got_pages),
        index_q_pad=pad,
        index_q_rope=qrope,
        packed_scale_stores=packed_scales,
        release_at_exit=s.get("release_at_exit", False),
    )
    # `release_after_wait` moves only the launch's PDL release: the same bytes everywhere
    rel_pools = {k: v.clone() for k, v in pools.items()}
    rel_pages = pages.clone()
    rel_q = csa2_store_rows(
        *specs(rel_pools, rel_pages),
        index_q_pad=pad,
        release_after_wait=True,
        index_q_rope=qrope,
        packed_scale_stores=packed_scales,
    )
    assert all(torch.equal(rel_pools[k], got_pools[k]) for k in pools)
    assert torch.equal(rel_pages, got_pages)
    assert (rel_q is None) == (got_q is None)
    if got_q is not None:
        rows = slice(None)
        if pad:  # (the padding rows of the padded layout are never written)
            rows = (torch.arange(n // pad * (pad + 1), device=DEV) % (pad + 1)) < pad
        assert torch.equal(rel_q[0][rows], got_q[0][rows]) and torch.equal(
            rel_q[1][rows], got_q[1][rows]
        )
    ref_pools = {k: v.clone() for k, v in pools.items()}
    ref_pages = pages.clone()
    ref_q = csa2_store_rows.reference(
        *specs(ref_pools, ref_pages), index_q_pad=pad, index_q_rope=qrope
    )
    if pad:
        # the padded layout holds the plain layout's bytes on every real row (the padding rows are not written)
        plain = csa2_store_rows(
            *specs({k: v.clone() for k, v in pools.items()}, pages.clone()),
            index_q_rope=qrope,
            packed_scale_stores=packed_scales,
        )
        real = (torch.arange(n // pad * (pad + 1), device=DEV) % (pad + 1)) < pad
        assert torch.equal(got_q[0][real], plain[0]) and torch.equal(got_q[1][real], plain[1])
        got_q, ref_q = (got_q[0][real], got_q[1][real]), (ref_q[0][real], ref_q[1][real])
    for key in ("swa", "main"):
        if (key == "main" and not s["main"]) or (key == "swa" and not s.get("swa", True)):
            continue
        a = csa2_unpack_rows(got_pools[key], key, torch.float32)
        b = csa2_unpack_rows(ref_pools[key], key, torch.float32)
        assert (a - b).abs().max() < 0.6 and (
            got_pools[key] != ref_pools[key]
        ).float().mean() < 0.01, key
    if s["index"]:
        # every written index row decodes like the reference's (a skipped or wrong row fails here), and no byte
        # outside the written rows changes
        live = slots[slots >= 0]
        a = csa2_unpack_rows(csa2_gather_rows_footer(got_pages, live), "index", torch.float32)
        b = csa2_unpack_rows(csa2_gather_rows_footer(ref_pages, live), "index", torch.float32)
        # a quantization tie moves one element by at most one fp4 step (a third of the row's largest value), a skipped
        # row is off by the whole row
        assert bool(((a - b).abs().amax(-1) <= 0.5 * b.abs().amax(-1)).all())
        assert (a != b).any(dim=-1).float().mean() < 0.01
        d, sc = _footer_offsets(live)
        written = torch.zeros_like(got_pages, dtype=torch.bool)
        written[d.reshape(-1)] = True
        written[sc.reshape(-1)] = True
        assert torch.equal(got_pages[~written], pages[~written]) and torch.equal(
            ref_pages[~written], pages[~written]
        )
    if s["index_q"]:
        assert (got_q[0] != ref_q[0]).float().mean() < 0.01 and (
            got_q[1] != ref_q[1]
        ).float().mean() < 0.01
    else:
        assert got_q is None and ref_q is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")
def test_a_graph_keeps_its_pad_slot_map_after_a_longer_eager_step():
    """A graph captured over the destination-row map still reads it after longer eager steps replace the map, and the
    maps kept for graphs stay smaller than the current one."""
    heads, rows_per_request, n = 3, 7, 14  # a key no store cell uses
    # the eager step that builds the map
    expected = k4_pad_slots(n, heads, rows_per_request, DEV).clone()
    map_bytes = k4_pad_slots(n, heads, rows_per_request, DEV).untyped_storage().nbytes()
    out = torch.zeros_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(k4_pad_slots(n, heads, rows_per_request, DEV))
    # past the map's rows: eager steps one request longer each replace it
    kept = torch.cuda.memory_allocated(DEV)
    for n in range(2051 + rows_per_request, 8191, rows_per_request):
        current = k4_pad_slots(n, heads, rows_per_request, DEV).untyped_storage().nbytes()
    assert torch.cuda.memory_allocated(DEV) - kept < 2 * current
    # an allocation of the replaced map's size takes its block unless something keeps the map alive
    _reuse = torch.full((map_bytes // 8,), -1, dtype=torch.int64, device=DEV)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
