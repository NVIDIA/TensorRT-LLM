# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests of the guards that keep a chain on the context side when its return could not restore it.

- The release cap: a rank keeps a chain whose return exceeds the largest destination it can obtain
  without the executor's GPU rung, instead of releasing it and dropping it at return.
- Moved generation pages: a receive whose prompt pages were suspended or moved since the hand-off
  drops the chain instead of sending READY.
- Return coverage: a rank releases only when the return writes every byte the full-attention layer
  group holds in each pool of the slot.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
import test_kv_round_trip_runtime as R  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
GenState = F.records.GenState
Answer = F.records.Answer
inverse_map = F.round_trip_module("inverse_map")

MIB = 1 << 20
TPB = 32


def _start_pp(p, rid, n_blocks, table=None):
    """Plan and snapshot on every stage, track on the generation side, release on every stage."""
    n_prompt = n_blocks * TPB - 5
    table = np.arange(n_blocks, dtype=np.int64) + 100 if table is None else table
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(n_blocks), n_prompt, gen_instance="gen")
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    caches = []
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], n_prompt, table)
        g.gen_mark_verified(rid, True)
        caches.append(F.kv_cache(n_blocks))
    for c in p.ctx:
        c.ctx_release(rid)
    return caches


def _pp_pair(follower_slot_bytes, leader_slot_bytes=256 << 10, **config_kwargs):
    """A two-stage context pipeline whose stages differ in slot size."""
    base = {"worker_alloc": True, "worker_alloc_mb": 2048}
    base.update(config_kwargs)
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=base)
    p.kv[0].slot_bytes = leader_slot_bytes
    p.kv[1].slot_bytes = follower_slot_bytes
    return p


def _lagged_round(p):
    """One lagged-consensus round: the first rank's decision to the follower, the follower's report back."""
    if len(p.ctx) < 2:
        return
    p.ctx[1].pp_apply(p.ctx[0].pp_decision())
    p.ctx[0].pp_accept_report(1, p.ctx[1].pp_report())


def _return(p, caches, steps=3):
    for g, cache in zip(p.gen, caches):
        g.gen_free(7, cache, "finished")
    for _ in range(steps):
        p.lb.pump()
        for c in p.ctx:
            c.ctx_step()
        _lagged_round(p)
    for g in p.gen:
        g.gen_step()


# ---- release cap ----------------------------------------------------------------------


def test_follower_release_above_its_cap_is_cancelled_not_abandoned():
    """A 3 GiB release on a follower whose reserve and worker budget are 2 GiB keeps its copy."""
    p = _pp_pair(follower_slot_bytes=MIB)  # follower cap 2048 slots; first rank 8192 slots
    n = 3072
    caches = _start_pp(p, 7, n)
    leader, follower = p.ctx
    assert leader.ledger.get(7).state is CtxState.AWAY
    assert follower.release_cap_slots() == 2048
    _lagged_round(p)
    assert follower.ledger.get(7) is None
    assert follower.stats["cancelled_too_big"] == 1 and follower.stats["too_big_blocks"] == n
    handle = p.kv[1].handles[max(p.kv[1].handles)]
    assert handle.state == 4 and handle.calls == []  # released without going away: the copy stays
    assert leader._followers_settled(7)
    _return(p, caches)
    assert leader.stats["returns_landed"] == 1
    assert follower.stats["dropped_no_dest"] == 0 and follower.stats["returns_dropped"] == 0
    assert p.gen[0].ledger.get(7) is None and caches[0].closed
    assert "cancelled=1" in follower.summary_line()


def test_follower_without_the_cap_drops_at_return():
    """The same release with the cap off: the follower releases and its return finds no destination."""
    p = _pp_pair(follower_slot_bytes=MIB, release_cap=0)
    p.kv[1].reserve.target = 0
    caches = _start_pp(p, 7, 3072)
    _lagged_round(p)
    assert p.ctx[1].ledger.get(7).state is CtxState.AWAY
    _return(p, caches)
    assert p.ctx[1].stats["dropped_no_dest"] == 1


def test_first_rank_above_its_cap_keeps_every_stage():
    p = _pp_pair(follower_slot_bytes=256 << 10, leader_slot_bytes=MIB)
    caches = _start_pp(p, 7, 3072)
    leader, follower = p.ctx
    assert leader.ledger.get(7) is None and leader.stats["cancelled_too_big"] == 1
    _lagged_round(p)
    assert follower.ledger.get(7) is None
    assert follower.stats["cancelled_leader_released_nothing"] == 1
    for kv in p.kv:
        assert kv.handles[max(kv.handles)].state == 4
    # The generation side's READY finds no record on either stage: it frees its own pages.
    _return(p, caches)
    assert p.gen[0].ledger.get(7) is None and caches[0].closed
    assert p.gen[0].stats["answers_none"] == 2


def test_release_cap_bounds_the_blocks_above_the_generation_prefix():
    """The bound is taken after the generation-prefix trim: 3072 blocks of which the first 1024 stay."""
    p = _pp_pair(follower_slot_bytes=MIB)
    table = np.arange(3072, dtype=np.int64) + 100
    table[:1024] = -1
    _start_pp(p, 7, 3072, table=table)
    _lagged_round(p)
    rec = p.ctx[1].ledger.get(7)
    assert rec is not None and rec.state is CtxState.AWAY and rec.num_away_blocks == 2048
    assert p.ctx[1].stats["cancelled_too_big"] == 0


def test_release_cap_on_followers_only_leaves_a_single_rank_uncapped():
    p = F.make_pair(config_kwargs={"release_cap": 1, "reserve_mb": 1})
    caches = _start_pp(p, 7, 96)  # above the 4-slot cap and the fake's 64-slot reserve
    assert p.ctx[0].release_cap_slots() is None
    assert p.ctx[0].ledger.get(7).state is CtxState.AWAY
    _return(p, caches)
    assert p.ctx[0].stats["returns_landed"] == 1 and p.ctx[0].stats["fallback_gpu"] == 1


def test_release_cap_slots():
    c = F.cfg(reserve_mb=2048, worker_alloc=True, worker_alloc_mb=4096, follower_gpu_mb=6144)
    kw = {"pp_follower": False, "worker_alloc": False}
    assert c.release_cap_slots(MIB, **kw) == 2048
    assert c.release_cap_slots(MIB, pp_follower=False, worker_alloc=True) == 4096
    assert c.release_cap_slots(MIB, pp_follower=True, worker_alloc=True) == 6144
    assert c.release_cap_slots(0, **kw) is None
    assert F.cfg(release_cap=0).release_cap_slots(MIB, pp_follower=True, worker_alloc=False) is None
    assert F.cfg(release_cap=1).release_cap_slots(MIB, **kw) is None
    assert F.cfg(release_cap=1).release_cap_slots(MIB, pp_follower=True, worker_alloc=False) == 2048
    assert F.config.KvRoundTripConfig().release_cap == 2


# ---- moved generation pages -------------------------------------------------------------

N_BLOCKS = 6
TABLE = np.arange(N_BLOCKS, dtype=np.int64) + 100


def _tracked(p):
    (cache,) = _start_pp(p, 7, N_BLOCKS, table=TABLE.copy())
    return p.gen[0], cache


def _sent(p, msg_type):
    return [s for s in p.wire.sent if s[0] == "g2c" and s[2] == msg_type]


def test_suspended_receive_drops_instead_of_ready():
    p = F.make_pair()
    gen, cache = _tracked(p)
    gen.gen_note_suspend(7)
    gen.gen_mark_verified(7, True)  # a later verification does not undo the move
    assert gen.ledger.get(7).verified is False
    assert gen.gen_early_ready(7) is False
    assert gen.gen_free(7, cache, "finished") is True
    assert gen.ledger.get(7).state is GenState.DROP_SENT
    assert gen.stats["suspended_tracked"] == 1 and gen.stats["drops_pages_moved"] == 1
    assert _sent(p, F.records.MSG_DROP) and not p.lb.copies
    p.ctx[0].ctx_step()  # fences the drop
    p.ctx[0].ctx_step()  # abandons the away chain
    assert p.ctx[0].stats["dropped_gen_dropped"] == 1 and p.ctx[0].ledger.get(7) is None
    assert gen.gen_step() == [7] and cache.closed


def test_moved_pages_at_the_free_drop():
    p = F.make_pair()
    gen, cache = _tracked(p)
    moved = TABLE.copy()
    moved[3] = 999
    assert gen.gen_free(7, cache, "finished", read_pages=lambda: moved) is True
    assert gen.ledger.get(7).state is GenState.DROP_SENT
    assert gen.stats["pages_moved"] == 1 and gen.stats["drops_pages_moved"] == 1
    assert not p.lb.copies


def test_unchanged_pages_at_the_free_return():
    p = F.make_pair()
    gen, cache = _tracked(p)
    # The cache has grown past the prompt: only the prompt's ordinals are compared.
    grown = np.concatenate([TABLE, [7, 8, 9]])
    assert gen.gen_free(7, cache, "finished", read_pages=lambda: grown) is True
    assert gen.ledger.get(7).state is GenState.READY_SENT
    p.lb.pump()
    assert len(p.lb.copies) == 1 and gen.stats["pages_moved"] == 0


def test_moved_pages_at_early_ready_drop_at_the_free():
    p = F.make_pair()
    gen, cache = _tracked(p)
    assert gen.gen_early_ready(7, read_pages=lambda: TABLE[::-1].copy()) is False
    assert gen.ledger.get(7).state is GenState.TRACKED and gen.stats["ready_early"] == 0
    assert gen.gen_free(7, cache, "finished") is True  # sticky, even without a page reader
    assert gen.ledger.get(7).state is GenState.DROP_SENT


def test_unreadable_or_short_pages_count_as_moved():
    for pages in (None, TABLE[:3].copy()):
        p = F.make_pair()
        gen, cache = _tracked(p)
        gen.gen_free(7, cache, "finished", read_pages=lambda pages=pages: pages)
        assert gen.ledger.get(7).state is GenState.DROP_SENT


def test_ordinals_the_receive_did_not_fill_are_not_compared():
    p = F.make_pair()
    table = TABLE.copy()
    table[:2] = -1  # the generation side's own cached prefix
    (cache,) = _start_pp(p, 7, N_BLOCKS, table=table)
    gen = p.gen[0]
    now = TABLE.copy()
    now[:2] = [55, 56]
    assert gen.gen_early_ready(7, read_pages=lambda: now) is True


def test_suspend_hook_marks_the_tracked_receive(pair_rt):
    _, greq, _ = R._start(pair_rt)
    rt = pair_rt.gen.rt
    rt.gen_receive_done(7, True)
    rt.gen_note_suspend(greq)
    assert rt.gen.ledger.get(7).pages_moved and not rt.gen.ledger.get(7).verified
    cache = R._Cache(pair_rt.gen.kv, N_BLOCKS)
    assert rt.gen_park(greq, cache) is True
    assert rt.gen.ledger.get(7).state is GenState.DROP_SENT


def test_park_through_the_hooks_reads_the_cache_pages(pair_rt):
    _, greq, _ = R._start(pair_rt)
    rt = pair_rt.gen.rt
    rt.gen_receive_done(7, True)
    pages = R.TABLE.copy()
    pages[0] = 4242  # resumed into another slot
    cache = R._Cache(pair_rt.gen.kv, N_BLOCKS, pages=pages)
    assert rt.gen_park(greq, cache) is True
    assert cache.page_reads == 1 and rt.gen.stats["drops_pages_moved"] == 1


def test_early_ready_without_a_cache_entry_does_not_announce(pair_rt):
    _, greq, _ = R._start(pair_rt)
    rt = pair_rt.gen.rt
    rt.gen_receive_done(7, True)
    rt.gen_early_ready(greq)  # no kv_cache_map entry: the pages cannot be read
    assert rt.gen.ledger.get(7).state is GenState.TRACKED and rt.gen.ledger.get(7).pages_moved


# ---- return coverage --------------------------------------------------------------------

A, B = 0x1000_0000, 0x2000_0000
SLOT = 128 << 10


def _layout(need_a=((0, SLOT),), need_b=((0, SLOT),)):
    return [(A, SLOT, SLOT, list(need_a)), (B, SLOT, SLOT, list(need_b))]


def _frags(*pairs):
    dst = np.array([d for d, _ in pairs], dtype=np.int64)
    sizes = np.array([s for _, s in pairs], dtype=np.int64)
    return dst, sizes


def test_coverage_full_from_two_generation_ranks():
    half = SLOT // 2
    dst, sizes = _frags((A, half), (A + half, half), (B, half), (B + half, half))
    ok, pools, stray = inverse_map.return_coverage(_layout(), dst, sizes)
    assert ok and stray == 0
    assert [(p.covered, p.need, p.slot, p.missing) for p in pools] == [(SLOT, SLOT, SLOT, 0)] * 2


def test_coverage_missing_pool_bytes():
    dst, sizes = _frags((A, SLOT), (B, SLOT - 4096))
    ok, pools, _ = inverse_map.return_coverage(_layout(), dst, sizes)
    assert not ok and pools[1].missing == 4096 and pools[0].missing == 0


def test_coverage_unmapped_pool():
    dst, sizes = _frags((A, SLOT))
    ok, pools, _ = inverse_map.return_coverage(_layout(), dst, sizes)
    assert not ok and pools[1].covered == 0 and pools[1].missing == SLOT


def test_coverage_stray_bytes():
    dst, sizes = _frags((A, SLOT + 16), (B, SLOT))
    ok, _, stray = inverse_map.return_coverage(_layout(), dst, sizes)
    assert not ok and stray == 16
    ok, _, stray = inverse_map.return_coverage(_layout(), *_frags((A, SLOT), (B, SLOT), (5, 8)))
    assert not ok and stray == 8


def test_coverage_needs_only_the_layer_groups_bytes():
    """Bytes of a local-only role are in no view: they need not be written."""
    need_b = ((0, SLOT - 8192),)
    dst, sizes = _frags((A, SLOT), (B, SLOT - 8192))
    ok, pools, _ = inverse_map.return_coverage(_layout(need_b=need_b), dst, sizes)
    assert ok and pools[1].need == SLOT - 8192 and pools[1].slot == SLOT


class _CovSender(R._Sender):
    """A sender whose one-block return of page 0 writes ``pool_bytes`` of each 128 KiB pool."""

    def __init__(self, pool_bytes=(SLOT, SLOT), slots=(SLOT, SLOT), fail=None):
        super().__init__(peer_lg=0)
        self.pool_bytes = pool_bytes
        self.slots = slots
        self.fail = fail
        self.layout_calls = 0

    def round_trip_fa_pool_layout(self, fa_lg):
        self.layout_calls += 1
        return [(A, s, s, [(0, s)]) for s in self.slots[:1]] + [
            (B, s, s, [(0, s)]) for s in self.slots[1:]
        ]

    def round_trip_build_return_meta(self, instance, rank, fa_lg, ctx_pages, gen_pages):
        if list(ctx_pages) == [0] and list(gen_pages) == [0]:
            # The coverage check: one block from page 0 to page 0.
            if self.fail is not None:
                raise self.fail
            dst = np.array([A, B], dtype=np.int64)
            sizes = np.array(self.pool_bytes, dtype=np.int64)
            return dst + 7, dst, sizes, 5
        return super().round_trip_build_return_meta(instance, rank, fa_lg, ctx_pages, gen_pages)


@pytest.fixture
def pair_rt(monkeypatch):
    monkeypatch.setattr(R.runtime, "_unique_rid", lambda req: req.rid)
    monkeypatch.setattr(R.runtime, "_free_reason", lambda req: req.reason)
    cfg = F.cfg(return_path="loopback", reserve_mb=1, release_cap=1)
    net = R._Net()
    lb = F.transport.LoopbackTransport()
    logs = []
    ctx = R._runtime(0, "ctx-ep-0", net, lb, cfg, log=logs.append)
    gen = R._runtime(1, "gen-ep-1", net, lb, cfg)
    net.listeners["ctx-ep-0"] = ctx.worker.attached[0]
    net.listeners["gen-ep-1"] = gen.worker.attached[1]
    return SimpleNamespace(ctx=ctx, gen=gen, net=net, lb=lb, cfg=cfg, logs=logs)


def _coverage_lines(p):
    return [m for m in p.logs if m.startswith("[kv-round-trip-coverage]")]


def test_covered_return_releases_and_is_checked_once(pair_rt):
    sender = _CovSender()
    pair_rt.ctx.worker.round_trip_sender = sender
    R._start(pair_rt, rid=7)
    R._start(pair_rt, rid=8)
    ctx = pair_rt.ctx.rt.ctx
    assert ctx.ledger.get(7).state is CtxState.AWAY and ctx.ledger.get(8).state is CtxState.AWAY
    assert sender.layout_calls == 1
    (line,) = _coverage_lines(pair_rt)
    assert "ok=1" in line and f"pool0=covered:{SLOT}/need:{SLOT}/slot:{SLOT}/missing:0" in line
    assert f"slot_bytes={2 * SLOT} layout_slot_bytes={2 * SLOT}" in line


def test_uncovered_return_keeps_every_copy(pair_rt):
    pair_rt.ctx.worker.round_trip_sender = _CovSender(pool_bytes=(SLOT, SLOT - 4096))
    _, greq, _ = R._start(pair_rt, rid=7)
    ctx = pair_rt.ctx.rt.ctx
    assert ctx.ledger.get(7) is None and ctx.stats["cancelled_coverage"] == 1
    (line,) = _coverage_lines(pair_rt)
    assert "ok=0" in line and "missing:4096" in line
    R._start(pair_rt, rid=8)  # cached refusal
    assert ctx.stats["cancelled_coverage"] == 2 and len(_coverage_lines(pair_rt)) == 1
    # The generation side's READY finds no record: it frees its own pages.
    rt = pair_rt.gen.rt
    rt.gen_receive_done(7, True)
    cache = R._Cache(pair_rt.gen.kv, N_BLOCKS)
    assert rt.gen_park(greq, cache) is True
    pair_rt.lb.pump()
    rt.gen_step()
    assert cache.closed and rt.gen.stats["answers_none"] == 1


def test_layout_slot_size_mismatch_refuses(pair_rt):
    pair_rt.ctx.worker.round_trip_sender = _CovSender(pool_bytes=(SLOT, 4096), slots=(SLOT, 4096))
    R._start(pair_rt, rid=7)
    assert pair_rt.ctx.rt.ctx.stats["cancelled_coverage"] == 1
    (line,) = _coverage_lines(pair_rt)
    assert f"layout_slot_bytes={SLOT + 4096}" in line and "ok=0" in line


def test_coverage_error_refuses_without_caching(pair_rt):
    sender = _CovSender(fail=KeyError("peer"))
    pair_rt.ctx.worker.round_trip_sender = sender
    R._start(pair_rt, rid=7)
    ctx = pair_rt.ctx.rt.ctx
    assert ctx.stats["cancelled_coverage_error"] == 1
    sender.fail = None
    R._start(pair_rt, rid=8)
    assert ctx.ledger.get(8).state is CtxState.AWAY and sender.layout_calls == 2


def test_sender_without_the_check_is_logged_once(pair_rt):
    R._start(pair_rt, rid=7)
    R._start(pair_rt, rid=8)
    assert pair_rt.ctx.rt.ctx.ledger.get(8).state is CtxState.AWAY
    (line,) = _coverage_lines(pair_rt)
    assert "no return coverage check" in line


@pytest.mark.parametrize("gen_ranks,ok", [((0, 1, 2, 3), True), ((0, 1, 3), False)])
def test_coverage_of_the_pp4_tep4_head_mapper(gen_ranks, ok):
    """A PP4 stage's slot (4 layers x K/V x 16 heads) is covered only by all four TEP4 ranks' shares."""
    import test_kv_round_trip_integ as I

    ce, ge = I._extract(I.CTX_BASE, I.CTX_SLOT), I._extract(I.GEN_BASE, I.GEN_SLOT)
    page0 = np.zeros(1, dtype=np.int64)
    ctx_parts, gen_parts, specs = [], [], []
    for g in gen_ranks:
        mapper = I.HeadMapper(stage=1, g=g)
        inverse_map.collect_pairs(mapper.map(ce(page0), ge(page0)), ctx_parts, gen_parts, specs)
    counts, values = zip(*specs)
    sizes = np.repeat(np.array(values, dtype=np.int64), counts)
    layout = [(I.CTX_BASE, I.CTX_SLOT, I.CTX_SLOT, [(0, I.CTX_SLOT)])]
    got, (pool,), stray = inverse_map.return_coverage(layout, np.concatenate(ctx_parts), sizes)
    assert got is ok and stray == 0
    assert pool.missing == (0 if ok else I.CTX_SLOT // 4)
