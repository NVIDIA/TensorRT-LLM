# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for `csa2_fa2_decode` and `csa2_fa2_context` (SM120 CSA2 attention: the rows each query reads, dequantized
to BF16, FlashInfer FA2 over one-row pages, the sink from the LSE) against the fp32 attention over the dequantized
rows.

Band: the dequantized rows are exact in bf16, so the op differs from the reference by FA2's bf16 probabilities
(2^-9 relative each) and its accumulation order, then one bf16 rounding of each output. An output element is a
probability-weighted mean of unit-scale values, so those errors are a few 2^-9 of the row's largest output; the gate
is 12 bf16 ulps (2^-8) of each 512-wide row's largest magnitude per element and 3 ulps relative RMS. A query that
reads no row returns exactly zero (the sink's value).
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_fa2_attention import (  # noqa: E501
    csa2_fa2_context,
    csa2_fa2_decode,
    csa2_fa2_plan,
    csa2_fa2_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the SM120 ModelCore's attention (FlashInfer FA2 on SM120)",
)
H, D, WIN, TOPK = 16, 512, 128, 512  # 64 heads over TP4; window 128; index top-k 512
SCALE = D**-0.5


def _step(cell, reqs, ratio, hole=False, empty=False):
    """Requests `(history, rows)`: the packed SWA rows of each request's last window and step rows (shuffled pool
    rows), the owner's packed main pool and page table (shuffled pages; `hole` unmaps one page and floors one
    request's window as a bounded replay does), each query's window rows and random selections of its visible
    compressed positions (-1 padded). `empty`: the last query reads nothing."""
    gen = gen_for(cell)
    nreq = len(reqs)
    pos = torch.cat([torch.arange(h, h + n) for h, n in reqs]).to(DEV)
    rid = torch.cat([torch.full((n,), r) for r, (h, n) in enumerate(reqs)]).to(DEV)
    n = pos.shape[0]
    # SWA: positions max(0, h - 127) .. h + n - 1 of every request, at shuffled flat rows
    spans = [(max(0, h - WIN + 1), h + n) for h, n in reqs]
    total = sum(b - a for a, b in spans)
    flat = torch.randperm(total + 7, generator=gen, device=DEV)[:total]
    swa_pool = csa2_pack_rows(torch.randn(total + 7, D, generator=gen, device=DEV), "swa")
    base, off = [], 0
    for a, b in spans:
        base.append(off - a)
        off += b - a
    base = torch.tensor(base, device=DEV)
    win = pos[:, None] - (WIN - 1) + torch.arange(WIN, device=DEV)
    lo = torch.tensor([a for a, _ in spans], device=DEV)[rid][:, None]
    if hole:  # a bounded replay's floor: request 0 reads no window position below 20 rows before its first row
        lo = torch.where(rid[:, None] == 0, lo + WIN - 20, lo)
    ok = (win >= 0) & (win >= lo)
    swa_rows = torch.where(ok, flat[(base[rid][:, None] + win).clamp(0, total - 1)], -1)
    main_pool = main_table = topk = visible = None
    if ratio:
        rpp = WIN // ratio
        ncomp = max(h + k for h, k in reqs) // ratio + 1
        blocks = ncomp // rpp + 2
        main_pool = csa2_pack_rows(
            torch.randn(nreq * blocks * rpp, D, generator=gen, device=DEV), "main"
        ).view(nreq * blocks, rpp, 288)
        main_table = (
            torch.randperm(nreq * blocks, generator=gen, device=DEV).int().view(nreq, blocks)
        )
        if hole:
            main_table[0, 1] = -1
        visible = ((pos + 1) // ratio).long()
        cols = torch.arange(ncomp, device=DEV)
        draw = torch.rand(n, ncomp, generator=gen, device=DEV)
        draw = draw.masked_fill(cols[None, :] >= visible[:, None], -1.0)
        top = draw.topk(min(TOPK, ncomp), dim=-1)
        topk = torch.where(top.values >= 0, top.indices, 2**30).sort(-1).values
        topk = torch.where(topk == 2**30, -1, topk).int()
        if topk.shape[1] < TOPK:
            topk = torch.nn.functional.pad(topk, (0, TOPK - topk.shape[1]), value=-1)
    if empty:
        swa_rows[-1] = -1
        if topk is not None:
            topk[-1] = -1
    q = torch.randn(n, H, D, generator=gen, device=DEV).bfloat16()
    sink = torch.randn(H, generator=gen, device=DEV)
    return (
        q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, SCALE,
    )  # fmt: skip


def _run(op, cell, reqs):
    s = cell.spec
    args = _step(cell, reqs, s["ratio"], s.get("hole", False), s.get("empty", False))
    n, width = args[0].shape[0], WIN + (TOPK if s["ratio"] else 0)
    plan = csa2_fa2_plan(n, H, width, SCALE, csa2_fa2_workspace(DEV))
    got = op(*args, plan)
    ref = op.reference(*args, plan)
    assert got.dtype == torch.bfloat16 and got.shape == args[0].shape
    assert_within_ulp(got, ref, element_ulp=12, rms_ulp=3)
    if s.get("empty"):
        assert not bool(got[-1].any()), "a query that reads no row returns the sink's zero value"


@pytest.mark.parametrize(
    "cell", csa2_fa2_decode.CELLS, ids=[c.why[:44] for c in csa2_fa2_decode.CELLS]
)
def test_decode_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_fa2_decode)
    _run(csa2_fa2_decode, cell, [(h, 1) for h in cell.spec["hist"]])


@pytest.mark.parametrize(
    "cell", csa2_fa2_context.CELLS, ids=[c.why[:44] for c in csa2_fa2_context.CELLS]
)
def test_context_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_fa2_context)
    _run(csa2_fa2_context, cell, list(cell.spec["reqs"]))
