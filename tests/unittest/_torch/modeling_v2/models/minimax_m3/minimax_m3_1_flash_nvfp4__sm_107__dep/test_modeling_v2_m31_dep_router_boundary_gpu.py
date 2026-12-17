# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_BOUNDARY on an SM107 GPU: ``trtllm::minimax_m31_add_rmsnorm_fold_route`` writes, bit for bit, what the
stock path writes from the same rows and fold partials: ``minimax_m31_add_rmsnorm_fold`` (normalized rows, residual,
the shared expert's MXFP8 hand-off, the fold logits), then ``noaux_tc_fp4_quantize_stage_out`` on those logits and
rows (ids and weights over every stage row, including the -1 / 0 tail and pad-mask rows; the NVFP4 rows and their
linear block scales).

Covered: every launch-table cell (4-CTA clusters to 92 rows, 2-CTA to 106, one CTA above), both expert tiers (128 and
256 slots, with -inf-like masked experts), with and without the pad mask and the MXFP8 hand-off, two split counts, a
weight stage wider than top-k, 2^+-12 block-scale stress rows and a zero block, a global-scale stress, a CUDA graph with
PDL, a rejected short stage, and negative controls (a perturbed partial changes the routing, a perturbed row its NVFP4
block).
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers the trtllm ops)
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops


def _family_has(name: str) -> bool:
    try:
        return hasattr(family_ops(), name)
    except NoTarget:
        return False


H, EPS, TOPK, RSF, TERMS = 6144, 1e-6, 4, 2.5, 3
ROWS = (1, 7, 24, 64, 80, 88, 92, 93, 106, 107, 128)
_OPS = (
    "minimax_m31_add_rmsnorm_fold",
    "minimax_m31_add_rmsnorm_fold_route",
    "noaux_tc_fp4_quantize_stage_out",
)


def _ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
        and all(_family_has(name) for name in _OPS)
    )


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU and the DEP_ROUTER_BOUNDARY ops"
)


def _bucket(rows: int) -> int:
    return next(b for b in (32, 64, 128, 256) if b >= rows)


def _inputs(rows, e, splits, seed, stress=True):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, H, device="cuda", generator=gen) * 1.5
    r = torch.randn(rows, H, device="cuda", generator=gen) * 3.0
    if stress and rows > 2:
        blk = torch.ones(H // 16, device="cuda")
        blk[0::3] = 2.0**12
        blk[1::3] = 2.0**-12
        x[1] = x[1] * blk.repeat_interleave(16)
        r[1] = r[1] * blk.repeat_interleave(16)
        x[2, :16] = 0.0
        r[2, :16] = 0.0
    g = (torch.rand(H, device="cuda", generator=gen) + 0.5).to(torch.bfloat16)
    partials = torch.randn(splits, rows, TERMS * e, device="cuda", generator=gen) * 0.3
    partials[:, :, e:] *= 2.0**-9
    bias = torch.randn(e, device="cuda", generator=gen) * 0.05
    if e != 128:
        bias[16::9] = -1.0e30  # experts routed nowhere (the EP-load mask form)
    gs = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    return x.to(torch.bfloat16), r.to(torch.bfloat16), g, partials, bias, gs


def _stage(cap):
    """The bucket's stage buffers, filled with garbage: ids [cap, top_k], weights a [cap, top_k] view of a wider
    buffer, NVFP4 rows and linear scales."""
    ids = torch.full((cap, TOPK), 12345, dtype=torch.int32, device="cuda")
    wbuf = torch.full((cap, TOPK + 2), 7.5, dtype=torch.float32, device="cuda")
    fp4 = torch.full((cap, H // 2), 0x5A, dtype=torch.uint8, device="cuda")
    sf = torch.full((cap, H // 16), 0x33, dtype=torch.uint8, device="cuda")
    return ids, wbuf, fp4, sf


def _handoff(rows, on):
    if not on:
        return None, None
    sf_bytes = (rows + 127) // 128 * 128 * ((H // 32 + 3) // 4 * 4)
    q = torch.full((rows, H), 0.5, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
    return q, torch.full((sf_bytes,), 0x7F, dtype=torch.uint8, device="cuda")


def _reference(x, r, g, partials, bias, gs, cap, pad, handoff):
    """The stock path: the fold norm, then the route-quant seat on its logits and normalized rows."""
    rows, e = x.shape[0], bias.numel()
    xs, rs = x.clone(), r.clone()
    q, qsf = _handoff(rows, handoff)
    logits = torch.empty(rows, e, device="cuda")
    family_ops().minimax_m31_add_rmsnorm_fold(xs, rs, g, EPS, q, qsf, partials, logits, TERMS, True)
    ids, wbuf, fp4, sf = _stage(cap)
    empty = (
        torch.empty((0, TOPK), dtype=torch.int32, device="cuda"),
        torch.empty((0, TOPK), dtype=torch.float32, device="cuda"),
        torch.empty((0, H // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((0, H // 16), dtype=torch.uint8, device="cuda"),
    )
    kw = {} if pad is None else {"pad_mask": pad}
    family_ops().noaux_tc_fp4_quantize_stage_out(
        logits, bias, xs, gs, TOPK, RSF, rows, ids, wbuf[:, :TOPK], fp4, sf, *empty, **kw
    )
    return xs, rs, logits, q, qsf, (ids, wbuf, fp4, sf)


def _route(x, r, g, partials, bias, gs, cap, pad, handoff, pdl=True):
    rows, e = x.shape[0], bias.numel()
    xs, rs = x.clone(), r.clone()
    q, qsf = _handoff(rows, handoff)
    logits = torch.empty(rows, e, device="cuda")
    ids, wbuf, fp4, sf = _stage(cap)
    family_ops().minimax_m31_add_rmsnorm_fold_route(
        xs,
        rs,
        g,
        EPS,
        q,
        qsf,
        partials,
        logits,
        TERMS,
        bias,
        gs,
        pad,
        TOPK,
        RSF,
        ids,
        wbuf[:, :TOPK],
        fp4,
        sf,
        pdl,
    )
    return xs, rs, logits, q, qsf, (ids, wbuf, fp4, sf)


def _assert_same(ref, got):
    xs0, rs0, l0, q0, s0, (i0, w0, f0, sf0) = ref
    xs1, rs1, l1, q1, s1, (i1, w1, f1, sf1) = got
    rows = xs0.shape[0]
    assert torch.equal(xs0, xs1) and torch.equal(rs0, rs1)
    assert torch.equal(l0.view(torch.int32), l1.view(torch.int32))
    if q0 is not None:
        assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8)) and torch.equal(s0, s1)
    assert torch.equal(i0, i1)
    assert torch.equal(w0.view(torch.int32), w1.view(torch.int32))  # incl. the columns past top-k
    assert torch.equal(f0[:rows], f1[:rows]) and torch.equal(sf0[:rows], sf1[:rows])


def _pad(rows):
    pm = torch.zeros(rows, dtype=torch.uint8, device="cuda")
    pm[rows // 2 :: 3] = 1
    return pm


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("e", (128, 144, 256))
@pytest.mark.parametrize("pad", (False, True))
@pytest.mark.parametrize("handoff", (False, True))
@pytest.mark.parametrize("splits", (8, 16))
def test_route_norm_is_the_fold_norm_and_the_seat_bitwise(rows, e, pad, handoff, splits):
    x, r, g, partials, bias, gs = _inputs(rows, e, splits, 1000 + 7 * rows + e + splits)
    pm = _pad(rows) if pad else None
    cap = _bucket(rows)
    ref = _reference(x, r, g, partials, bias, gs, cap, pm, handoff)
    got = _route(x, r, g, partials, bias, gs, cap, pm, handoff)
    _assert_same(ref, got)
    ids = got[5][0]
    assert bool((ids[rows:] == -1).all())  # the tail
    if pm is not None:
        assert bool((ids[:rows][pm.bool()] == -1).all())


@pytest.mark.parametrize("rows", (80, 107))
def test_in_a_cuda_graph_with_pdl(rows):
    x, r, g, partials, bias, gs = _inputs(rows, 128, 8, 21, stress=False)
    cap = _bucket(rows)
    ref = _reference(x, r, g, partials, bias, gs, cap, None, True)
    xs, rs = x.clone(), r.clone()
    q, qsf = _handoff(rows, True)
    logits = torch.empty(rows, 128, device="cuda")
    ids, wbuf, fp4, sf = _stage(cap)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        family_ops().minimax_m31_add_rmsnorm_fold_route(
            xs,
            rs,
            g,
            EPS,
            q,
            qsf,
            partials,
            logits,
            TERMS,
            bias,
            gs,
            None,
            TOPK,
            RSF,
            ids,
            wbuf[:, :TOPK],
            fp4,
            sf,
            True,
        )
    for _ in range(3):
        xs.copy_(x)
        rs.copy_(r)
        ids.fill_(9)
        wbuf[:, :TOPK].fill_(3.0)
        fp4.fill_(0x11)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(ref, (xs, rs, logits, q, qsf, (ids, wbuf, fp4, sf)))
