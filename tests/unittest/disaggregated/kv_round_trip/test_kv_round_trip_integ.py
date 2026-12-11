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
"""CPU tests of the KV round trip core features a production return path relies on.

Early READY and the park that follows it, the release that keeps the generation side's own cached
prefix, transport-thread allocation within its budget, the summary lines, and the inverse fragment map.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
GenState = F.records.GenState
Answer = F.records.Answer
inverse_map = F.round_trip_module("inverse_map")

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6


def _start(p, rid=7, table=None, release=True, n_prompt=N_PROMPT):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100 if table is None else table
    caches = []
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(N_BLOCKS), n_prompt, gen_instance="gen")
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], n_prompt, table)
        g.gen_mark_verified(rid, True)
        caches.append(F.kv_cache(N_BLOCKS))
    if release:
        for c in p.ctx:
            c.ctx_release(rid)
    return caches


def _fields(line):
    """The ``key=value`` fields of a summary line."""
    return dict(f.split("=", 1) for f in line.split() if "=" in f)


# ---- summary lines -----------------------------------------------------------------------------


def test_ctx_summary_line_carries_the_check_inputs():
    """The ``[kv-round-trip-ctx]`` line carries the fields a summary-line check parses, and the transport's block."""
    p = F.make_pair()
    ctx, gen = p.ctx[0], p.gen[0]
    ctx.transport.summary_fields = lambda role: f"return_path_{role}_field=1"
    (cache,) = _start(p)
    f = _fields(ctx.summary_line())
    assert (f["records"], f["landed"], f["ctx_role_failed"]) == ("1", "0", "0")
    gen.gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.stats["returns_landed"] == 1
    line = ctx.summary_line()
    f = _fields(line)
    assert (f["records"], f["landed"], f["partial"], f["dropped"], f["dropped_orphan"]) == (
        "0",
        "1",
        "0",
        "0",
        "0",
    )
    assert line.startswith("[kv-round-trip-ctx] ") and line.endswith(" return_path_ctx_field=1")
    gen.transport.summary_fields = lambda role: f"return_path_{role}_field=1"
    assert gen.summary_line().startswith("[kv-round-trip-gen] ")
    assert gen.summary_line().endswith(" return_path_gen_field=1")


# ---- early READY -----------------------------------------------------------------------------


def test_early_ready_closes_at_the_step_after_the_free():
    p = F.make_pair()
    ctx, gen = p.ctx[0], p.gen[0]
    (cache,) = _start(p)
    gen.gen_step()  # iteration 1: decoding
    assert gen.gen_early_ready(7) is True
    assert gen.gen_holds(7)
    p.lb.pump()  # the context side pulls during the last iteration
    assert gen.ledger.get(7).answers == {0: Answer.DONE}
    # Answered, but the request is still decoding: nothing closes before its free.
    assert gen.gen_step() == []
    assert not cache.closed and gen.ledger.get(7).kv_cache is None
    assert gen.gen_free(7, cache, "finished") is True  # park, no second READY
    assert gen.stats["parked_early"] == 1 and len(p.lb.copies) == 1
    assert gen.gen_step() == [7] and cache.closed
    # Freed at iteration 2, closed at the next step: no iteration more than without KV round trip.
    ctx.ctx_step()
    assert ctx.stats["returns_landed"] == 1
    assert "[kv-round-trip-gen]" in gen.summary_line() and "closed=1" in gen.summary_line()


def test_ready_at_park_holds_one_more_iteration():
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    gen = p.gen[0]
    (cache,) = _start(p)
    assert gen.gen_free(7, cache, "finished") is True
    p.lb.pump()
    assert gen.gen_step() == []  # the copy is still running
    p.lb.finish_copies()
    assert gen.gen_step() == [7] and cache.closed


@pytest.mark.parametrize("early", [True, False])
def test_return_request_says_whether_the_ready_is_early(early):
    # The return path content check samples the last prompt block only when no decode step can still write it.
    p = F.make_pair()
    gen = p.gen[0]
    sent = []
    submit = p.lb.gen_submit
    p.lb.gen_submit = lambda req: (sent.append(req), submit(req))
    (cache,) = _start(p)
    if early:
        assert gen.gen_early_ready(7) is True
    else:
        assert gen.gen_free(7, cache, "finished") is True
    assert [r.early for r in sent] == [early]


@pytest.mark.parametrize(
    "n_prompt,num_tokens,stable",
    [
        # 187 prompt tokens in 6 blocks of 32: positions 187..191 of the last block are decode positions. A
        # later step writes at the length less one or past, a drafter up to one block (32) behind that.
        (N_PROMPT, None, False),  # the length is not known
        (N_PROMPT, N_PROMPT + 1, False),  # the next step writes position 187
        (N_PROMPT, 32 * N_BLOCKS + 1, False),  # 192 for the target; a drafter may write 160..191
        (N_PROMPT, 32 * N_BLOCKS + 32, False),  # a drafter may still write 191
        (N_PROMPT, 32 * N_BLOCKS + 33, True),  # every later write is at 192 or past
        (32 * N_BLOCKS, None, True),  # the prompt fills the last block: no decode position in it
    ],
)
def test_early_ready_says_whether_a_decode_step_can_still_write_the_last_block(
    n_prompt, num_tokens, stable
):
    # The return path content check hashes the last prompt block of an early READY only when it is stable.
    p = F.make_pair()
    gen = p.gen[0]
    sent = []
    submit = p.lb.gen_submit
    p.lb.gen_submit = lambda req: (sent.append(req), submit(req))
    _start(p, n_prompt=n_prompt)
    assert gen.gen_early_ready(7, num_tokens=num_tokens) is True
    assert [(r.early, r.last_block_stable) for r in sent] == [(True, stable)]


def test_early_ready_needs_a_verified_tracked_receive():
    p = F.make_pair()
    gen = p.gen[0]
    assert gen.gen_early_ready(99) is False
    _start(p)
    gen.gen_mark_verified(7, False)
    assert gen.gen_early_ready(7) is False
    gen.gen_mark_verified(7, True)
    assert gen.gen_early_ready(7) is True
    assert gen.gen_early_ready(7) is False  # once


def test_early_ready_then_cancel_still_parks():
    p = F.make_pair()
    gen = p.gen[0]
    (cache,) = _start(p)
    gen.gen_early_ready(7)
    p.lb.pump()
    assert gen.gen_free(7, cache, "cancelled") is True
    assert gen.ledger.get(7).state is GenState.READY_SENT
    assert gen.gen_step() == [7] and cache.closed
    assert gen.stats["drops_unverified"] == 0


def test_early_ready_deadline_aborts_but_waits_for_the_park():
    clock = F.Clock()
    p = F.make_pair(loopback_kwargs={"never_answer": True}, clock=clock)
    gen = p.gen[0]
    (cache,) = _start(p)
    gen.gen_early_ready(7)
    clock.t += 3.0
    gen.gen_step()
    assert gen.ledger.get(7).state is GenState.ABORT_SENT
    # The context fences the abort, but the request has not been freed: nothing closes yet.
    p.ctx[0].ctx_step()
    assert gen.ledger.get(7).answers.get(0) is Answer.FENCED
    assert gen.gen_step() == []
    gen.gen_free(7, cache, "finished")
    assert gen.gen_step() == [7] and cache.closed


# ---- release keeps the generation side's cached prefix ---------------------------------------


def test_release_keeps_blocks_the_generation_side_did_not_receive():
    p = F.make_pair()
    ctx = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    table[:2] = -1  # the generation side reused its own copy of the first two blocks
    _start(p, table=table)
    rec = ctx.ledger.get(7)
    assert rec.gen_valid_from == 2 and rec.b0 == 2
    assert list(rec.away_ordinals) == list(range(2, N_BLOCKS))
    assert ctx.stats["release_kept_gen_prefix_blocks"] == 2
    assert ctx.stats["released_tokens"] == (N_BLOCKS - 2) * ctx.tokens_per_block


def test_release_with_no_received_suffix_cancels():
    p = F.make_pair()
    ctx = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    table[-1] = -1
    _start(p, table=table)
    assert ctx.ledger.get(7) is None
    assert ctx.stats["released_none_gen_prefix"] == 1
    assert ctx.stats["cancelled_gen_holds_no_suffix"] == 1
    assert "released_reqs=0" in ctx.summary_line() and "cancelled=1" in ctx.summary_line()


def test_held_from():
    hf = F.records.held_from
    assert hf(np.array([1, 2, 3]), 3) == 0
    assert hf(np.array([-1, 2, 3]), 3) == 1
    assert hf(np.array([1, -1, 3]), 3) == 2
    assert hf(np.array([1, 2]), 3) == 3
    assert hf(None, 4) == 4


# ---- transport-thread allocation ---------------------------------------------------------------


def _away_returning(p, rid=7):
    _start(p, rid=rid)
    ctx = p.ctx[0]
    view = ctx.ctx_away_lookup("gen", rid, 0, 0)
    assert view.expected_gen_ranks == (0,)
    return ctx, view


def test_worker_alloc_off_misses():
    p = F.make_pair(kv_kwargs={"reserve_target": 0}, config_kwargs={"reserve_feed": False})
    ctx, view = _away_returning(p)
    assert ctx.ctx_take_destination(7, view.ordinals, False, True) is None
    assert ctx.stats["worker_allocs"] == 0


def test_worker_alloc_within_budget_and_charged_to_admission():
    slot = 256 << 10
    p = F.make_pair(
        kv_kwargs={"reserve_target": 0},
        config_kwargs={"reserve_feed": False, "worker_alloc": True, "worker_alloc_mb": 2},
    )
    ctx, view = _away_returning(p)
    ctx.kv.slot_bytes = slot
    budget = (2 << 20) // slot  # 8 slots
    before = ctx.reserve_deficit_slots()
    dest = ctx.ctx_take_destination(7, view.ordinals, False, True)
    assert dest is not None and ctx.stats["worker_allocs"] == 1
    assert ctx.ledger.get(7).worker_slots == N_BLOCKS
    # The budget's unused part stays charged; the used part is allocated, so the sum is constant.
    assert ctx.reserve_deficit_slots() == before - N_BLOCKS
    assert before >= budget
    # A remote writer (require_ready) never gets a worker allocation.
    assert ctx.ctx_take_destination(7, view.ordinals, True, True) is dest  # already set
    p.lb.pump()


def test_worker_alloc_over_budget_refuses_and_settles_on_land():
    slot = 256 << 10
    p = F.make_pair(
        kv_kwargs={"reserve_target": 0},
        config_kwargs={"reserve_feed": False, "worker_alloc": True, "worker_alloc_mb": 1},
    )
    ctx, view = _away_returning(p)
    ctx.kv.slot_bytes = slot  # budget 4 slots < 6 blocks
    assert ctx.ctx_take_destination(7, view.ordinals, False, True) is None
    assert ctx.stats["worker_alloc_over_budget"] == 1
    ctx.kv.slot_bytes = slot // 2  # budget 8 slots
    dest = ctx.ctx_take_destination(7, view.ordinals, False, True)
    assert dest is not None and ctx._worker_used == N_BLOCKS
    ctx._land(ctx.ledger.get(7), dest)
    assert ctx._worker_used == 0


def test_worker_alloc_refused_on_tensor_parallel_context():
    c = F.cfg(return_path="loopback", worker_alloc=True)
    kv = F.FakeKv()
    cc = F.core.KvRoundTripCtxCore(
        c,
        kv,
        F.transport.LoopbackTransport().view(0),
        tp_size=2,
        tp_allgather=lambda x: [x, x],
        log=lambda m: None,
    )
    assert cc.worker_alloc is False


def test_worker_alloc_budget_in_slots():
    c = F.cfg(worker_alloc=True, worker_alloc_mb=512, early_ready=False)
    assert c.worker_alloc_slots(256 << 10) == 2048
    assert F.cfg().worker_alloc_slots(256 << 10) == 0


# ---- inverse map -------------------------------------------------------------------------------

CTX_BASE = 1 << 40
GEN_BASE = 1 << 41
CTX_SLOT = 256 << 10  # 4 layers x K/V x 16 heads x 2 KiB
GEN_SLOT = 256 << 10  # 16 layers x K/V x 4 heads x 2 KiB


def _region(ptrs, bpr):
    return SimpleNamespace(
        memory=SimpleNamespace(ptrs=np.asarray(ptrs, np.int64), bytes_per_region=bpr)
    )


class HeadMapper:
    """PP4 stage ``stage`` (4 layers, 16 heads) <-> TEP4 rank ``g`` (16 layers, 4 heads).

    Per block, 8 fragments of 8 KiB: (layer, K/V) x 4 heads x 2 KiB, contiguous on both sides.
    """

    def __init__(self, stage, g, affine=True):
        self.stage, self.g, self.affine = stage, g, affine

    def map(self, src_region, dst_region):
        cs = src_region.memory.ptrs
        gs = dst_region.memory.ptrs
        ctx_off, gen_off = [], []
        for layer in range(4):
            for kv in range(2):
                ctx_off.append(((layer * 2 + kv) * 16 + 4 * self.g) * 2048)
                gen_off.append((((self.stage * 4 + layer) * 2 + kv) * 4) * 2048)
        ctx_off, gen_off = np.array(ctx_off), np.array(gen_off)
        c = (cs[:, None] + ctx_off[None, :]).reshape(-1)
        g = (gs[:, None] + gen_off[None, :]).reshape(-1)
        if not self.affine and cs.size > 1:
            g = g.copy()
            g[-1] += 16  # the last block differs
        return SimpleNamespace(src=_region(c, 8192), dst=_region(g, 8192))


def _extract(base, slot):
    return lambda pages: _region(base + slot * np.asarray(pages, np.int64), slot)


def test_collect_pairs_lists_every_fragment_in_reverse():
    rng = np.random.default_rng(0)
    ctx_pages = rng.choice(4096, 300, replace=False)
    gen_pages = rng.choice(4096, 300, replace=False)
    m = HeadMapper(stage=2, g=1)
    ce, ge = _extract(CTX_BASE, CTX_SLOT), _extract(GEN_BASE, GEN_SLOT)
    ctx_parts, gen_parts, specs = [], [], []
    inverse_map.collect_pairs(m.map(ce(ctx_pages), ge(gen_pages)), ctx_parts, gen_parts, specs)
    assert specs == [(300 * 8, 8192)]
    ctx_ptrs, gen_ptrs = np.concatenate(ctx_parts), np.concatenate(gen_parts)
    assert ctx_ptrs.size == gen_ptrs.size == 300 * 8
    # Every fragment lies in its block's slot on both sides.
    block = np.repeat(np.arange(300), 8)
    assert np.all((ctx_ptrs - CTX_BASE) // CTX_SLOT == ctx_pages[block])
    assert np.all((gen_ptrs - GEN_BASE) // GEN_SLOT == gen_pages[block])
