# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_EMIT on one SM107 GPU: the family's ``minimax_m31_add_rmsnorm_fold_route_emit`` writes every output and
the stage of ``minimax_m31_add_rmsnorm_fold_route`` bit for bit, and sends what the MegaMoE token communication's
fenceless exchange and pushers would send.

W ranks are W slices of one buffer here (rank r's copy of a symmetric address is the address plus peer offset r), so
one launch's sends land where the test can read them: in every rank's inbox the sender's slab holds one tagged word a
route (tag 1 in bits 16-31, the expert id or E for -1 / pad-mask / tail rows); every row's E2M1 and block-scale rows are
in the planes of exactly the ranks its experts live on (other rows and other sources keep their sentinel). The
payload's publication is the token communication's (its norm_emit form), not this launch's.

Covered: every launch-table cell, 128 / 144 / 256 experts over 4 or 32 ranks, the sender at rank 0 / middle / last, the
pad mask, the MXFP8 hand-off, a CUDA graph with PDL replayed, and negative controls (a moved route moves its words and
payload; an argument out of range is rejected).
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
ACT_ROW, SF_ROW = H // 2, H // 16
TAG_WORD = 1 << 16
ROWS = (1, 24, 64, 80, 92, 93, 106, 107, 128)
_OPS = ("minimax_m31_add_rmsnorm_fold_route", "minimax_m31_add_rmsnorm_fold_route_emit")


def _ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
        and all(_family_has(name) for name in _OPS)
    )


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU and the DEP_ROUTER_EMIT ops"
)


def _bucket(rows: int) -> int:
    return next(b for b in (32, 64, 128, 256) if b >= rows)


def _inputs(rows, e, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, H, device="cuda", generator=gen) * 1.5
    r = torch.randn(rows, H, device="cuda", generator=gen) * 3.0
    g = (torch.rand(H, device="cuda", generator=gen) + 0.5).to(torch.bfloat16)
    partials = torch.randn(8, rows, TERMS * e, device="cuda", generator=gen) * 0.3
    partials[:, :, e:] *= 2.0**-9
    bias = torch.randn(e, device="cuda", generator=gen) * 0.05
    gs = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    return x.to(torch.bfloat16), r.to(torch.bfloat16), g, partials, bias, gs


def _stage(cap):
    ids = torch.full((cap, TOPK), 12345, dtype=torch.int32, device="cuda")
    wbuf = torch.full((cap, TOPK + 2), 7.5, dtype=torch.float32, device="cuda")
    fp4 = torch.full((cap, ACT_ROW), 0x5A, dtype=torch.uint8, device="cuda")
    sf = torch.full((cap, SF_ROW), 0x33, dtype=torch.uint8, device="cuda")
    return ids, wbuf, fp4, sf


def _handoff(rows, on):
    if not on:
        return None, None
    sf_bytes = (rows + 127) // 128 * 128 * ((H // 32 + 3) // 4 * 4)
    q = torch.full((rows, H), 0.5, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
    return q, torch.full((sf_bytes,), 0x7F, dtype=torch.uint8, device="cuda")


class _Ranks:
    """W ranks' copies of the token communication's receive regions in one buffer: per rank the word inbox
    [W, cap * topk] int64, the E2M1 plane [W, cap, H / 2], the block-scale plane [W, cap, H / 16] and the two
    no counters."""

    def __init__(self, world, cap):
        self.world, self.cap = world, cap
        self.inbox_bytes = world * cap * TOPK * 8
        self.act_bytes = world * cap * ACT_ROW
        self.sf_bytes = world * cap * SF_ROW
        self.per = self.inbox_bytes + self.act_bytes + self.sf_bytes
        self.buf = torch.full((world * self.per,), 0xC3, dtype=torch.uint8, device="cuda")
        for d in range(world):
            self.inbox(d).zero_()

    def _region(self, d, off, n):
        return self.buf[d * self.per + off : d * self.per + off + n]

    def inbox(self, d):
        return (
            self._region(d, 0, self.inbox_bytes).view(torch.int64).view(self.world, self.cap * TOPK)
        )

    def act(self, d):
        return self._region(d, self.inbox_bytes, self.act_bytes).view(self.world, self.cap, ACT_ROW)

    def sf(self, d):
        return self._region(d, self.inbox_bytes + self.act_bytes, self.sf_bytes).view(
            self.world, self.cap, SF_ROW
        )

    def emit_args(self, me, experts):
        base = self.buf.data_ptr() + me * self.per
        offsets = [(d - me) * self.per for d in range(self.world)]
        geometry = [
            base + me * self.cap * TOPK * 8,
            base + self.inbox_bytes + me * self.cap * ACT_ROW,
            base + self.inbox_bytes + self.act_bytes + me * self.cap * SF_ROW,
            ACT_ROW,
            SF_ROW,
            self.world,
            experts // self.world,
            self.cap,
            TAG_WORD,
        ]
        return offsets, geometry


def _args(x, r, g, partials, bias, gs, cap, pad, handoff):
    rows, e = x.shape[0], bias.numel()
    xs, rs = x.clone(), r.clone()
    q, qsf = _handoff(rows, handoff)
    logits = torch.empty(rows, e, device="cuda")
    ids, wbuf, fp4, sf = _stage(cap)
    args = (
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
    )
    return args, (xs, rs, logits, q, qsf, (ids, wbuf, fp4, sf))


def _assert_same(ref, got):
    xs0, rs0, l0, q0, s0, (i0, w0, f0, sf0) = ref
    xs1, rs1, l1, q1, s1, (i1, w1, f1, sf1) = got
    rows = xs0.shape[0]
    assert torch.equal(xs0, xs1) and torch.equal(rs0, rs1)
    assert torch.equal(l0.view(torch.int32), l1.view(torch.int32))
    if q0 is not None:
        assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8)) and torch.equal(s0, s1)
    assert torch.equal(i0, i1)
    assert torch.equal(w0.view(torch.int32), w1.view(torch.int32))
    assert torch.equal(f0[:rows], f1[:rows]) and torch.equal(sf0[:rows], sf1[:rows])


def _assert_sent(ranks, me, stage, rows, experts):
    ids, _, fp4, sf = stage
    world, cap = ranks.world, ranks.cap
    per_rank = experts // world
    wire = torch.where((ids >= 0) & (ids < experts), ids, torch.full_like(ids, experts)).to(
        torch.int64
    )
    wire[rows:] = experts
    words = (wire | TAG_WORD).reshape(-1)
    ids_cpu = ids[:rows].cpu()
    for d in range(world):
        assert torch.equal(ranks.inbox(d)[me], words), f"rank {d} inbox"
        routed = torch.zeros(cap, dtype=torch.bool)
        for row in range(rows):
            routed[row] = any(
                0 <= int(i) < experts and int(i) // per_rank == d for i in ids_cpu[row]
            )
        routed = routed.cuda()
        act, sfp = ranks.act(d)[me], ranks.sf(d)[me]
        assert torch.equal(act[routed], fp4[:cap][routed]), f"rank {d} payload"
        assert torch.equal(sfp[routed], sf[:cap][routed]), f"rank {d} scales"
        assert bool((act[~routed] == 0xC3).all()) and bool((sfp[~routed] == 0xC3).all()), (
            f"rank {d} untouched"
        )
        # every other source's slab and planes are untouched
        others = [s for s in range(world) if s != me]
        if others:
            assert bool((ranks.inbox(d)[others] == 0).all())
            assert bool((ranks.act(d)[others] == 0xC3).all())


def _pad(rows):
    pm = torch.zeros(rows, dtype=torch.uint8, device="cuda")
    pm[rows // 2 :: 3] = 1
    return pm


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("experts,world", ((128, 4), (128, 32), (144, 4), (256, 32)))
@pytest.mark.parametrize("pad", (False, True))
@pytest.mark.parametrize("handoff", (False, True))
def test_emit_is_the_route_norm_and_the_token_comm_sends(rows, experts, world, pad, handoff):
    x, r, g, partials, bias, gs = _inputs(rows, experts, 3000 + 7 * rows + experts + world)
    pm = _pad(rows) if pad else None
    cap = _bucket(rows)
    args, ref = _args(x, r, g, partials, bias, gs, cap, pm, handoff)
    family_ops().minimax_m31_add_rmsnorm_fold_route(*args, True)
    for me in sorted({0, world // 2 + 1, world - 1}):
        ranks = _Ranks(world, cap)
        args, got = _args(x, r, g, partials, bias, gs, cap, pm, handoff)
        family_ops().minimax_m31_add_rmsnorm_fold_route_emit(
            *args, *ranks.emit_args(me, experts), True
        )
        torch.cuda.synchronize()
        _assert_same(ref, got)
        _assert_sent(ranks, me, got[5], rows, experts)
        if pm is not None:
            masked = pm.bool()
            assert bool((got[5][0][:rows][masked] == -1).all())


@pytest.mark.parametrize("rows", (80, 107))
def test_in_a_cuda_graph_with_pdl(rows):
    experts, world, me = 128, 32, 5
    x, r, g, partials, bias, gs = _inputs(rows, experts, 21)
    cap = _bucket(rows)
    args, ref = _args(x, r, g, partials, bias, gs, cap, None, True)
    family_ops().minimax_m31_add_rmsnorm_fold_route(*args, True)
    ranks = _Ranks(world, cap)
    args, got = _args(x, r, g, partials, bias, gs, cap, None, True)
    xs, rs = got[0], got[1]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        family_ops().minimax_m31_add_rmsnorm_fold_route_emit(
            *args, *ranks.emit_args(me, experts), True
        )
    for replay in range(3):
        xs.copy_(x)
        rs.copy_(r)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(ref, got)
        _assert_sent(ranks, me, got[5], rows, experts)
        for d in range(world):  # the slots' readers clear them; every replay rewrites each slot
            ranks.inbox(d).zero_()


def test_negative_controls():
    rows, experts, world, me = 80, 128, 32, 3
    x, r, g, partials, bias, gs = _inputs(rows, experts, 9)
    args, base = _args(x, r, g, partials, bias, gs, 128, None, False)
    ranks = _Ranks(world, 128)
    family_ops().minimax_m31_add_rmsnorm_fold_route_emit(*args, *ranks.emit_args(me, experts), True)
    torch.cuda.synchronize()
    # row 5 loses its top-1 expert: its words and payload follow the new route
    top = int(base[5][0][5, 0])
    p2 = partials.clone()
    p2[:, 5, top] -= 50.0
    args, moved = _args(x, r, g, p2, bias, gs, 128, None, False)
    ranks2 = _Ranks(world, 128)
    family_ops().minimax_m31_add_rmsnorm_fold_route_emit(
        *args, *ranks2.emit_args(me, experts), True
    )
    torch.cuda.synchronize()
    assert not torch.equal(base[5][0][5], moved[5][0][5])
    slots = slice(5 * TOPK, 6 * TOPK)
    assert not torch.equal(ranks.inbox(0)[me][slots], ranks2.inbox(0)[me][slots])
    _assert_sent(ranks2, me, moved[5], rows, experts)
    # out-of-range arguments are rejected before a launch
    offsets, geometry = ranks.emit_args(me, experts)
    for bad in (
        (offsets[:-1], geometry),  # one offset short
        (offsets, geometry[:-1]),  # a geometry entry short
        (
            offsets,
            geometry[:6] + [experts // world + 1] + geometry[7:],
        ),  # experts != world x per rank
        (offsets, geometry[:7] + [rows - 1] + geometry[8:]),  # fewer bucket rows than rows
        (offsets, geometry[:8] + [TAG_WORD | 1]),  # a tag word with payload bits
    ):
        args, _ = _args(x, r, g, partials, bias, gs, 128, None, False)
        with pytest.raises(RuntimeError):
            family_ops().minimax_m31_add_rmsnorm_fold_route_emit(*args, *bad, True)
