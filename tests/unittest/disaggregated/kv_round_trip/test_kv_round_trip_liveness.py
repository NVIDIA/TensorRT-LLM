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
"""The context core when a generation rank is gone (``KvRoundTripCtxCore.ctx_peer_gone``), over the loopback.

On the core side, the away records of a dead generation rank end as misses at the next step, and the holds of
requests waiting for them end; a record not released yet keeps its copy at the release; a record whose copy
completed still lands; records of other generation ranks are untouched. A destination a dropped record
handed out is not reused at the verdict; it waits for the transport's report.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
import test_kv_round_trip_core as C  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
N_BLOCKS = C.N_BLOCKS


def test_away_records_of_a_gone_generation_rank_end_as_misses_and_their_holds_end():
    p = F.make_pair(config_kwargs={"hold_iters": 50})
    ctx = p.ctx[0]
    C._start(p, rid=7)
    rec = ctx.ledger.get(7)
    assert rec.state is CtxState.AWAY
    req = SimpleNamespace(py_request_id=100)
    probe = lambda r: (0, N_BLOCKS * 32 - 32, 0, rec.tag)  # noqa: E731
    assert ctx.admission([req], probe) == {100}
    ctx.ctx_peer_gone("gen", 0, "silent")
    assert ctx.ledger.get(7) is not None  # handled by the executor's next step
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None
    assert ctx.stats["dropped_gen_gone"] == 1 and ctx.stats["peer_gone_silent"] == 1
    assert ctx.stats["gen_gone_records"] == 1
    assert p.kv[0].handles[rec.tag].state == 3  # abandoned: the away blocks are a miss
    assert ctx.admission([req], lambda r: (0, 0, -1, 0)) == set()
    assert not ctx.has_holds()


def test_records_of_other_generation_ranks_and_instances_are_untouched():
    p = F.make_pair(n_gen=2)
    ctx = p.ctx[0]
    C._start(p, rid=7, n_gen=1)  # generation rank 0 only
    ctx.ctx_peer_gone("gen", 1, "silent")
    ctx.ctx_peer_gone("other", 0, "restart")
    ctx.ctx_step()
    assert ctx.ledger.get(7).state is CtxState.AWAY and not ctx.ledger.get(7).gen_gone
    assert ctx.stats["gen_gone_records"] == 0


def test_a_record_not_released_yet_keeps_its_copy():
    p = F.make_pair()
    ctx = p.ctx[0]
    C._start(p, rid=7, release=False)
    ctx.ctx_peer_gone("gen", 0, "gen_gone")
    ctx.ctx_step()
    ctx.ctx_release(7)
    assert ctx.ledger.get(7) is None
    assert ctx.stats["cancelled_gen_gone"] == 1 and ctx.stats["released_reqs"] == 0


def test_a_completed_copy_still_lands():
    p = F.make_pair(config_kwargs={"land_budget_pages": 0})
    ctx, gen = p.ctx[0], p.gen[0]
    (cache,) = C._start(p, rid=7)
    gen.gen_free(7, cache)
    p.lb.pump()
    ctx.ctx_step()  # DONE, held back by the land budget
    assert 7 in ctx._done
    ctx.ctx_peer_gone("gen", 0, "silent")
    ctx.config = F.cfg(return_path="loopback")
    ctx.ctx_step()
    assert ctx.stats["returns_landed"] == 1 and ctx.stats["gen_gone_records"] == 0


def test_a_destination_handed_out_is_not_reused_at_the_verdict():
    """The record ends at once, its destination waits for the transport's report."""
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    (cache,) = C._start(p, rid=7)
    gen.gen_free(7, cache)
    p.lb.pump()  # the copy starts and stays in flight
    dest = C._dest_of(ctx, 7)
    given = C._spy_give_back(p)
    ctx.ctx_peer_gone("gen", 0, "silent")
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and 7 in ctx._orphans
    assert given == [] and dest.num_slots == N_BLOCKS
    ctx.ctx_step()
    assert given == []
    p.lb.finish_copies()
    ctx.ctx_step()
    assert given == [dest] and not ctx._orphans and p.kv[0].reserve.granted == 0


def test_reserve_slots_are_conserved_after_a_generation_rank_is_killed():
    """A generation rank killed with returns at every stage.

    Each destination has one owner, so once the reuse bound passed every slot is back in the reserve exactly
    once, and a report that still arrives afterwards gives nothing back a second time.
    """
    p = F.make_pair(n_ctx=1, n_gen=1, loopback_kwargs={"defer_copies": True})
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    reserve = kv.reserve
    (c7,) = C._start(p, rid=7)  # copy in flight at the kill
    (c8,) = C._start(p, rid=8)  # copy in flight as well
    C._start(p, rid=9)  # away, no READY yet
    gen.gen_free(7, c7)
    gen.gen_free(8, c8)
    p.lb.pump()
    assert reserve.granted == 2 * N_BLOCKS
    slots = [s for r in (7, 8) for s in ctx.ledger.get(r).dest.slots]

    def free_once():
        # Every slot of the two destinations is free exactly once (reserve or pool), and no free slot twice.
        free = reserve.free + kv.gpu.free
        return len(free) == len(set(free)) and all(free.count(s) == 1 for s in slots)

    t_view = max(ctx.ledger.get(r).t_view for r in (7, 8))
    given = C._spy_give_back(p, past_bound=True)
    ctx.ctx_peer_gone("gen", 0, "silent")
    ctx.ctx_step()
    assert len(ctx.ledger) == 0 and set(ctx._orphans) == {7, 8}
    assert reserve.granted == 2 * N_BLOCKS and given == []  # not reused at the verdict
    # The killed process never reports; the timer runs out.
    p.clock.t = t_view + p.cfg.reuse_after_s + 1
    ctx.ctx_step()
    assert not ctx._orphans and len(given) == 2 and ctx.stats["orphans_timer_released"] == 2
    assert reserve.granted == 0
    assert free_once()
    # A report that still comes for a destination the timer gave back changes nothing.
    p.lb.finish_copies()
    ctx.ctx_step()
    ctx.ctx_step()
    assert len(given) == 2 and ctx.stats["reports_after_timer"] == 2
    assert reserve.granted == 0 and free_once()
