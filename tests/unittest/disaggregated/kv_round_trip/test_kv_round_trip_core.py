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
"""KV round trip core state machines against CPU fakes (no GPU, no native bindings).

Covers the context and generation state machines, the PP lagged release, the fences of non-park frees and
deadlines, the destination ladder, admission holds and the tensor-parallel agreement.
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
Lookup = F.records.Lookup

N_PROMPT = 32 * 6 - 5  # 6 blocks, partial last block
N_BLOCKS = 6


def _start(p, rid=7, n_ctx=None, n_gen=None, verified=True, release=True):
    """Plan + snapshot (+ release) on every context rank, track (+ verify) on every generation rank."""
    n_ctx = len(p.ctx) if n_ctx is None else n_ctx
    n_gen = len(p.gen) if n_gen is None else n_gen
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    caches = []
    for c in p.ctx[:n_ctx]:
        c.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(n_gen)})
    for g in p.gen[:n_gen]:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(n_ctx)], N_PROMPT, table)
        g.gen_mark_verified(rid, verified)
        caches.append(F.kv_cache(N_BLOCKS))
    if release:
        for c in p.ctx[:n_ctx]:
            c.ctx_release(rid)
    return caches


def test_config_off_reads_nothing():
    assert F.config.KvRoundTripConfig.from_env({}) is None
    assert (
        F.config.KvRoundTripConfig.from_env(
            {"TRTLLM_KV_ROUND_TRIP": "0", "TRTLLM_KV_ROUND_TRIP_FOO": "bogus"}
        )
        is None
    )
    with pytest.raises(ValueError):
        F.config.KvRoundTripConfig.from_env({"TRTLLM_KV_ROUND_TRIP": "yes"})
    c = F.config.KvRoundTripConfig.from_env({"TRTLLM_KV_ROUND_TRIP": "1"})
    assert c.return_path == "return_path" and F.cfg(reserve_mb=1).reserve_slots(256 << 10) == 4
    facts = F.config.DeploymentFacts(
        True, True, True, True, 4, 1, 1, False, False, False, 1, False, False
    )
    assert any("LAGGED" in m for m in F.config.refusals(facts))


def test_wire_roundtrip():
    r = F.records
    d = r.unpack_ready(r.pack_ready(1 << 60, 3, 4000, 17, 99, "gen", "tcp://x:1", b"tail"))
    assert (d["rid"], d["gen_rank"], d["n_prompt_tokens"], d["last_block_valid"]) == (
        1 << 60,
        3,
        4000,
        17,
    )
    assert (d["fa_digest"], d["gen_instance"], d["reply_endpoint"], d["tail"]) == (
        99,
        "gen",
        "tcp://x:1",
        b"tail",
    )
    assert r.unpack_answer(r.pack_answer(5, 2, Answer.DONE)) == (5, 2, Answer.DONE)
    assert r.unpack_ranked(r.pack_ranked(5, 1, "g", "ep")) == (5, 1, "g", "ep")
    assert r.unpack_drop(r.pack_drop(5, 1, "cancelled", "g", "ep")) == (
        5,
        1,
        "cancelled",
        "g",
        "ep",
    )
    with pytest.raises(ValueError):
        r.unpack_answer(b"\x09" + r.pack_answer(5, 2, Answer.DONE)[1:])
    assert r.last_block_valid(64, 32) == 32 and r.last_block_valid(65, 32) == 1


def test_round_trip_single_rank():
    p = F.make_pair()
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    (cache,) = _start(p)
    rec = ctx.ledger.get(7)
    assert (
        rec.state is CtxState.AWAY
        and rec.b0 == 0
        and list(rec.away_ordinals) == list(range(N_BLOCKS))
    )
    assert kv.reserve.owned == N_BLOCKS  # released GPU slots fed the reserve
    assert gen.gen_free(7, cache, "finished") is True
    p.lb.pump()
    assert gen.ledger.get(7).answers == {0: Answer.DONE}
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None
    assert ctx.stats["returns_landed"] == 1 and ctx.stats["landed_blocks"] == N_BLOCKS
    assert kv.handles[rec.tag].state == 2
    assert gen.gen_step() == [7]
    assert cache.closed
    # The landed slots left the reserve; the step refilled it to target.
    assert kv.reserve.granted == 0 and kv.reserve.owned == kv.reserve.target


def test_untracked_free_is_not_taken():
    p = F.make_pair()
    assert p.gen[0].gen_free(99, F.kv_cache(1)) is False


def test_send_not_completed_never_releases():
    """Only the consensus completion (the snapshot) authorises a release."""
    p = F.make_pair()
    ctx, kv = p.ctx[0], p.kv[0]
    ctx.ctx_plan(3, F.kv_cache(N_BLOCKS), N_PROMPT)
    ctx.ctx_release(3)
    assert ctx.ledger.get(3) is None
    assert all(h.state == 4 for h in kv.handles.values())  # released without touching pages
    assert ctx.stats["plan_released"] == 1


def test_peer_without_round_trip_never_releases():
    p = F.make_pair()
    ctx = p.ctx[0]
    ctx.ctx_plan(3, F.kv_cache(N_BLOCKS), N_PROMPT)
    ctx.ctx_snapshot(3, {0: F.gen_peer(0, [1, 2], round_trip_return=None)})
    ctx.ctx_release(3)
    assert ctx.ledger.get(3) is None and ctx.stats["peer_off"] == 1


def test_pp4_lagged_release_and_leader_lands_last():
    p = F.make_pair(n_ctx=4, n_gen=4, pp=True)
    caches = _start(p)
    leader, followers = p.ctx[0], p.ctx[1:]
    assert leader.ledger.get(7).state is CtxState.AWAY
    assert all(f.ledger.get(7).state is CtxState.RELEASE_PENDING for f in followers)
    decision = leader.pp_decision()
    assert decision["release"] == [(7, 0, N_BLOCKS)]
    for f in followers:
        f.pp_apply(decision)
        assert f.ledger.get(7).state is CtxState.AWAY
        assert p.kv[f.pp_rank].handles[f.ledger.get(7).tag].calls == [f"away(0,{N_BLOCKS})"]
    for f in followers:
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    for g, cache in zip(p.gen, caches):
        g.gen_free(7, cache)
    p.lb.pump()
    for c in p.ctx:
        c.ctx_step()
    # Followers landed; the leader waits for their reports.
    assert all(f.ledger.get(7) is None for f in followers)
    assert leader.ledger.get(7) is not None and leader.ledger.get(7).state is CtxState.RETURNING
    for f in followers:
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    leader.ctx_step()
    assert leader.ledger.get(7) is None and leader.stats["returns_landed"] == 1
    for g in p.gen:
        assert g.gen_step() == [7]
    assert all(c.closed for c in caches)


def test_ready_before_follower_release_cancels_and_keeps_copy():
    """A READY that reaches a RELEASE_PENDING follower keeps that stage's copy.

    The first rank's release decision is then ignored on that stage.
    """
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    (cache,) = _start(p)
    follower = p.ctx[1]
    tag = follower.ledger.get(7).tag
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    assert p.gen[0].ledger.get(7).answers[1] is Answer.NONE
    follower.ctx_step()  # the executor finishes the cancellation
    follower.pp_apply(p.ctx[0].pp_decision())
    assert follower.ledger.get(7) is None
    assert p.kv[1].handles[tag].state == 4  # released, never away


def test_a_shared_block_bounds_the_release_on_every_stage():
    """PP2: the first rank stops at a shared block, its follower releases from that ordinal."""
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    p.kv[0].kept_below = 2
    _start(p)
    leader, follower = p.ctx
    follower.pp_apply(leader.pp_decision())
    for c in (leader, follower):
        rec = c.ledger.get(7)
        assert rec.state is CtxState.AWAY and list(rec.away_ordinals) == [2, 3, 4, 5]
        assert c.stats["released_blocks"] == 4 and c.stats["released_reqs"] == 1


def test_a_ready_before_the_follower_release_keeps_that_stage_copy():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    (cache,) = _start(p)
    follower = p.ctx[1]
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    follower.ctx_step()
    assert follower.ledger.get(7) is None
    assert follower.stats["cancelled_ready_before_release"] == 1
    assert follower.stats["released_reqs"] == 0


def test_ready_during_release_is_busy():
    p = F.make_pair()
    ctx = p.ctx[0]
    ctx.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT)
    ctx.ctx_snapshot(7, {0: F.gen_peer(0, np.arange(N_BLOCKS) + 100)})
    seen = []
    h = p.kv[0].handles[ctx.ledger.get(7).tag]
    h.on_away = lambda: seen.append(ctx.ctx_away_lookup("gen", 7, 0, 0))
    ctx.ctx_release(7)
    assert seen == [Lookup.BUSY]
    assert ctx.ledger.get(7).state is CtxState.AWAY


def test_digest_mismatch_rejects():
    p = F.make_pair()
    (cache,) = _start(p)
    p.ctx[0].ledger.get(7).gen_peers[0] = F.gen_peer(0, [5, 5, 5])  # this rank released other pages
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    assert p.gen[0].ledger.get(7).answers[0] is Answer.DROPPED
    p.ctx[0].ctx_step()
    p.ctx[0].ctx_step()
    assert p.ctx[0].ledger.get(7) is None and p.ctx[0].stats["returns_dropped"] == 1
    assert p.gen[0].gen_step() == [7] and cache.closed


def test_unverified_receive_drops_and_waits_for_fence():
    """A free outside the park path waits for FENCED from every context rank."""
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    (cache,) = _start(p, verified=False)
    p.wire.hold_fenced = True
    assert p.gen[0].gen_free(7, cache, "finished") is True
    for c in p.ctx:
        c.ctx_step()
    assert p.gen[0].gen_step() == [] and not cache.closed  # no fence delivered yet
    for ep, t, payload in p.wire.held:
        p.wire.gen[ep].on_message(t, payload)
    assert p.gen[0].gen_step() == [7] and cache.closed
    for c in p.ctx:
        c.ctx_step()
        assert c.ledger.get(7) is None


def test_unconnected_transport_peer_drops_to_every_context_rank():
    """A transport that cannot serve a READY yet drops the return to every context rank.

    Return path before a context rank's info arrived: the DROP ends their records at the next step, not at the TTL.
    """
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    asked = []

    def peers_ready(peers):
        asked.append([c.instance_rank for c in peers])
        return False

    p.lb.gen_peers_ready = peers_ready
    (cache,) = _start(p)
    assert p.gen[0].gen_early_ready(7) is False
    assert p.gen[0].gen_free(7, cache, "finished") is True
    assert asked and asked[-1] == [0, 1]
    assert p.gen[0].ledger.get(7).state is GenState.DROP_SENT
    assert p.gen[0].stats["drops_no_peer"] == 1 and p.gen[0].stats["parked"] == 0
    for c in p.ctx:
        c.ctx_step()
    for c in p.ctx:
        c.ctx_step()
        assert c.ledger.get(7) is None and c.stats["gen_drop"] == 1
        assert c.stats["returns_dropped"] == 1 and c.stats["dropped_ttl"] == 0
    assert p.gen[0].gen_step() == [7] and cache.closed
    assert "drops_no_peer=1" in p.gen[0].summary_line()


@pytest.mark.parametrize("inflight", [None, True, False])
def test_a_record_open_past_the_reuse_bound_is_an_unexpected_quarantine(inflight):
    """No fence arrives.

    A transport that cannot tell (None: the loopback's context side reads the generation pages) or that still
    has the return in flight (True) keeps the pages parked; past the reuse bound that is counted once as
    ``unexpected_quarantine`` (an error) and the pages still stay. One that proves the return quiesced (False)
    closes once the answer deadline passed.
    """
    errors = []
    p = F.make_pair()
    p.gen[0]._log_error = errors.append
    (cache,) = _start(p, verified=False)
    if inflight is not None:
        p.lb.gen_inflight = lambda rid: inflight
    p.wire.hold_fenced = True
    p.gen[0].gen_free(7, cache, "timeout")
    p.ctx[0].ctx_step()
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    closed = p.gen[0].gen_step()
    if inflight is False:
        assert closed == [7] and cache.closed and p.gen[0].stats["unexpected_quarantine"] == 0
        return
    assert closed == [] and not cache.closed
    p.clock.t += p.cfg.reuse_after_s - p.cfg.gen_deadline_ms / 1e3 - 1
    assert p.gen[0].gen_step() == [] and p.gen[0].stats["unexpected_quarantine"] == 0
    p.clock.t += 2
    for _ in range(3):
        assert p.gen[0].gen_step() == []
    assert p.gen[0].stats["unexpected_quarantine"] == 1 and len(errors) == 1
    assert p.gen[0].stats["unexpected_quarantine_blocks"] == N_BLOCKS
    assert not cache.closed and p.gen[0].ledger.get(7) is not None
    assert "unexpected_quarantine=1" in p.gen[0].summary_line()
    # The pages are still closed once the fence arrives.
    p.wire.hold_fenced = False
    for endpoint, msg_type, payload in p.wire.held:
        p.gen[0].on_message(msg_type, payload)
    assert p.gen[0].gen_step() == [7] and cache.closed


def test_gen_deadline_aborts_then_fenced():
    p = F.make_pair(loopback_kwargs={"never_answer": True})
    (cache,) = _start(p)
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    p.ctx[0].ctx_step()
    assert p.gen[0].gen_step() == []
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert p.gen[0].gen_step() == []
    assert p.gen[0].ledger.get(7).state is GenState.ABORT_SENT
    p.ctx[0].ctx_step()  # ABORT event -> transport abort -> FENCED
    assert p.gen[0].gen_step() == [7] and cache.closed
    p.ctx[0].ctx_step()
    assert p.ctx[0].ledger.get(7) is None


def test_reserve_short_gpu_fallback():
    p = F.make_pair(kv_kwargs={"reserve_target": 0})
    (cache,) = _start(p)
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    p.ctx[0].ctx_step()  # WAIT_DEST -> executor allocation -> destination ready
    p.lb.pump()
    p.ctx[0].ctx_step()
    assert p.ctx[0].stats["fallback_gpu"] == 1 and p.ctx[0].stats["returns_landed"] == 1
    assert p.gen[0].gen_step() == [7]


def test_follower_without_budget_drops_its_return():
    """A pipeline follower never allocates GPU slots its admission snapshot did not charge."""
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, kv_kwargs={"reserve_target": 0})
    (cache,) = _start(p)
    p.ctx[1].pp_apply(p.ctx[0].pp_decision())
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    p.ctx[1].ctx_step()
    assert p.ctx[1].stats["dropped_no_dest"] == 1 and p.ctx[1].stats["fallback_gpu"] == 0
    assert p.ctx[0].reserve_deficit_slots() == 0
    q = F.make_pair(
        n_ctx=2, pp=True, config_kwargs={"follower_gpu_mb": 1}, kv_kwargs={"reserve_target": 0}
    )
    assert q.ctx[1].reserve_deficit_slots() == 4  # the unused budget is charged


def test_no_destination_drops():
    p = F.make_pair(kv_kwargs={"reserve_target": 0, "room": False, "host_slots": 0})
    (cache,) = _start(p)
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    p.ctx[0].ctx_step()
    p.lb.pump()
    assert p.ctx[0].stats["dropped_no_dest"] == 1
    assert p.gen[0].ledger.get(7).answers[0] is Answer.DROPPED
    assert p.gen[0].gen_step() == [7]


def test_copy_failure_gives_back_and_drops():
    p = F.make_pair(loopback_kwargs={"fail_copy_every": 1})
    (cache,) = _start(p)
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    p.ctx[0].ctx_step()
    assert p.ctx[0].stats["dropped_copy_failed"] == 1
    assert p.kv[0].reserve.granted == 0
    assert p.gen[0].gen_step() == [7]


def test_unfenced_failure_goes_back_at_once():
    """A transport reports ``unfenced`` only past its writers' lifetime bound: the destination is reused."""
    p = F.make_pair()
    (cache,) = _start(p)
    ctx = p.ctx[0]
    dest = p.kv[0].reserve.take(list(range(N_BLOCKS)), False, False)
    given = _spy_give_back(p)
    ctx._failed[7] = (dest, "unfenced")
    ctx.ctx_step()
    assert given == [dest]
    assert ctx.stats["dropped_unfenced"] == 1 and ctx.stats["unfenced_slots"] == N_BLOCKS


def test_admission_holds_next_turn_once():
    p = F.make_pair(config_kwargs={"hold_iters": 3})
    _start(p)
    ctx = p.ctx[0]
    tag = ctx.ledger.get(7).tag
    req = SimpleNamespace(py_request_id=100)
    probe = lambda r: (0, N_BLOCKS * 32 - 32, 0, tag)  # noqa: E731
    assert ctx.admission([req], probe) == {100}
    for _ in range(2):
        ctx.ctx_step()
        assert ctx.admission([req], probe) == {100}
    ctx.ctx_step()
    assert ctx.admission([req], probe) == set()  # bound reached; never held again for this record
    assert ctx.admission([req], probe) == set()
    assert ctx.stats["holds_return"] == 1 and ctx.stats["holds_expired"] >= 1


def test_admission_short_match_is_a_miss_without_mover():
    p = F.make_pair()
    _start(p)
    ctx = p.ctx[0]
    tag = ctx.ledger.get(7).tag
    req = SimpleNamespace(py_request_id=5)
    assert ctx.admission([req], lambda r: (0, 64, 0, tag)) == set()
    assert ctx.stats["away_miss_tokens"] == 64
    calls = []
    ctx.admission([req], lambda r: calls.append(1) or (0, 64, 0, tag))
    assert calls == []  # memoized until the ledger changes


def test_away_miss_tokens_count_each_request_and_record_once_across_reprobes():
    p = F.make_pair()
    _start(p)
    ctx = p.ctx[0]
    tag = ctx.ledger.get(7).tag
    req = SimpleNamespace(py_request_id=5)
    depth = {"virtual": 64}
    probe = lambda r: (0, depth["virtual"], 0, tag)  # noqa: E731
    assert ctx.admission([req], probe) == set()
    for _ in range(3):
        ctx.ledger.bump_away()  # blocks became away elsewhere: the waiting request is probed again
        assert ctx.admission([req], probe) == set()
    assert ctx.stats["away_miss_tokens"] == 64
    assert ctx.stats["away_miss_pairs"] == 1 and ctx.stats["away_miss_reprobes"] == 3
    # A later probe that finds more of the match away adds only the difference; a smaller one adds nothing.
    depth["virtual"] = 96
    ctx.ledger.bump_away()
    ctx.admission([req], probe)
    depth["virtual"] = 32
    ctx.ledger.bump_away()
    ctx.admission([req], probe)
    assert ctx.stats["away_miss_tokens"] == 96 and ctx.stats["away_miss_reprobes"] == 5
    # Another waiting request is its own pair; one that left and comes back under its id starts afresh.
    other = SimpleNamespace(py_request_id=6)
    ctx.ledger.bump_away()
    ctx.admission([req, other], probe)
    assert ctx.stats["away_miss_tokens"] == 96 + 32 and ctx.stats["away_miss_pairs"] == 2
    ctx.admission([other], probe)  # request 5 is no longer waiting: its count is forgotten
    ctx.ledger.bump_away()
    ctx.admission([req], probe)
    assert ctx.stats["away_miss_tokens"] == 96 + 32 + 32 and ctx.stats["away_miss_pairs"] == 3
    assert "away_miss_tokens=160" in ctx.summary_line()


def test_away_miss_on_a_tag_without_record_is_counted_once():
    p = F.make_pair()
    _start(p)
    ctx = p.ctx[0]
    req = SimpleNamespace(py_request_id=5)
    probe = lambda r: (0, 64, 0, 987654)  # noqa: E731
    for _ in range(3):
        ctx.ledger.bump_away()
        ctx.admission([req], probe)
    assert ctx.stats["away_miss_tokens"] == 64 and ctx.stats["away_miss_reprobes"] == 2


def test_away_miss_same_gap_under_two_records_is_counted_once_per_request():
    p = F.make_pair()
    _start(p)
    ctx = p.ctx[0]
    rec_tag = ctx.ledger.get(7).tag
    req = SimpleNamespace(py_request_id=5)
    seen = {"tag": 987654, "virtual": 64}
    probe = lambda r: (0, seen["virtual"], 0, seen["tag"])  # noqa: E731
    ctx.admission([req], probe)  # first away block on a tag no record has
    seen["tag"] = rec_tag  # the same gap, its first away block now on a record
    ctx.ledger.bump_away()
    ctx.admission([req], probe)
    assert ctx.stats["away_miss_tokens"] == 64
    assert ctx.stats["away_miss_requests"] == 1 and ctx.stats["away_miss_pairs"] == 2
    assert ctx.stats["away_miss_reprobes"] == 0
    # A larger gap under either record adds only the difference.
    seen["tag"], seen["virtual"] = 987654, 96
    ctx.ledger.bump_away()
    ctx.admission([req], probe)
    assert ctx.stats["away_miss_tokens"] == 96 and ctx.stats["away_miss_reprobes"] == 1
    assert "away_miss_requests=1" in ctx.summary_line()


def test_tp_lands_only_when_every_rank_is_done():
    """A tensor-parallel context lands, abandons and allocates the same set on every rank."""
    shared = {}

    def allgather_for(rank):
        def ag(local):
            shared[rank] = local
            return [
                shared.get(r, {"done": [], "failed": [], "wait": [], "ready": []}) for r in (0, 1)
            ]

        return ag

    p = F.make_pair(n_ctx=2, n_gen=1, tp_allgather=allgather_for)
    (cache,) = _start(p)
    p.gen[0].gen_free(7, cache)
    p.lb.pump()
    # Rank 0 steps first and sees rank 1 not done yet: no land.
    shared[1] = {"done": [], "failed": [], "wait": [], "ready": []}
    p.ctx[0].ctx_step()
    assert p.ctx[0].ledger.get(7) is not None
    p.ctx[1].ctx_step()  # rank 1 done; rank 0's last view says done
    assert p.ctx[1].ledger.get(7) is None
    p.ctx[0].ctx_step()
    assert p.ctx[0].ledger.get(7) is None


def test_reset_drops_everything():
    p = F.make_pair()
    _start(p)
    p.ctx[0].reset()
    assert len(p.ctx[0].ledger) == 0 and p.ctx[0].stats["dropped_reset"] == 1


def _spy_give_back(p, rank=0, past_bound=False):
    """Record every give-back of the context rank's reserve; fail when a copy may still write the slots.

    ``past_bound``: the loopback's deferred copy stands for a report that never comes, not for stores that
    still land (a writer's stores end by its submit + W + C, before the reuse bound).
    """
    reserve = p.kv[rank].reserve
    give_back = reserve.give_back
    given = []

    def spy(dest):
        assert past_bound or not p.lb.dest_open(dest), (
            "a destination went back while a copy still writes it"
        )
        given.append(dest)
        give_back(dest)

    reserve.give_back = spy
    return given


def _dest_of(ctx, rid):
    rec = ctx.ledger.get(rid)
    assert rec is not None and rec.dest is not None
    return rec.dest


def test_ready_after_another_rank_aborted_is_refused():
    """A READY after another generation rank aborted starts no writer.

    The destination the first writer still fills goes back only after the transport reported it.
    """
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    c0, c1 = _start(p)
    given = _spy_give_back(p)
    g0.gen_free(7, c0)
    p.lb.pump()
    dest = _dest_of(ctx, 7)
    assert p.lb.dest_open(dest)
    p.clock.t += p.cfg.gen_deadline_ms / 1e3 + 0.1
    assert g0.gen_step() == [] and g0.ledger.get(7).state is GenState.ABORT_SENT
    ctx.ctx_step()  # the ABORT: stop the returns; the copy is still running
    assert ctx.ledger.get(7).abort_issued and given == []
    g1.gen_free(7, c1)
    p.lb.pump()
    assert g1.ledger.get(7).answers == {0: Answer.DROPPED}
    assert (7, 0, 1) not in p.lb.copies and ctx.stats["ready_after_stop"] == 1
    assert ctx.ctx_take_destination(7, list(range(N_BLOCKS)), False, False) is None
    ctx.ctx_step()
    assert ctx.ledger.get(7) is not None and given == []  # the writer has not quiesced
    p.lb.finish_copies()
    ctx.ctx_step()
    assert given == [dest] and ctx.ledger.get(7) is None
    assert p.kv[0].reserve.granted == 0 and ctx.stats["dropped_aborted"] == 1
    assert g0.gen_step() == [7] and g1.gen_step() == [7]
    assert c0.closed and c1.closed


def test_digest_reject_waits_for_the_other_writers():
    """A digest REJECT drops the record at once.

    Its destination waits as an orphan until the writer that already started is reported.
    """
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    c0, c1 = _start(p)
    # Rank 1's pages are not the ones this rank released.
    ctx.ledger.get(7).gen_peers[1] = F.gen_peer(1, [5, 5, 5])
    given = _spy_give_back(p)
    g0.gen_free(7, c0)
    p.lb.pump()
    dest = _dest_of(ctx, 7)
    g1.gen_free(7, c1)
    p.lb.pump()
    assert g1.ledger.get(7).answers == {0: Answer.DROPPED}
    ctx.ctx_step()
    assert ctx.ledger.get(7) is None and 7 in ctx._orphans
    assert given == [] and ctx.stats["orphaned_dests"] == 1
    ctx.ctx_step()
    assert 7 in ctx._orphans and given == []
    p.lb.finish_copies()
    ctx.ctx_step()
    assert given == [dest] and not ctx._orphans
    assert p.kv[0].reserve.granted == 0 and ctx.stats["dropped_digest_mismatch"] == 1
    assert ctx.stats["digest_rejects"] == 1
    assert g0.gen_step() == [7] and g1.gen_step() == [7]


def test_orphan_still_written_goes_back_at_the_reuse_bound_and_its_late_report_is_ignored():
    """One owner per destination.

    Before the reuse bound the orphan waits; at it the timer gives the destination back, and the transport's
    later report of it gives nothing back a second time.
    """
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    c0, c1 = _start(p)
    ctx.ledger.get(7).gen_peers[1] = F.gen_peer(1, [5, 5, 5])
    given = _spy_give_back(p, past_bound=True)
    g0.gen_free(7, c0)
    g1.gen_free(7, c1)
    p.lb.pump()
    t_view = ctx.ledger.get(7).t_view
    ctx.ctx_step()
    assert 7 in ctx._orphans
    dest = ctx._orphans[7].dest
    p.clock.t = t_view + p.cfg.reuse_after_s - 0.5
    ctx.ctx_step()
    assert 7 in ctx._orphans and given == []
    p.clock.t = t_view + p.cfg.reuse_after_s + 0.5
    ctx.ctx_step()
    assert not ctx._orphans and given == [dest]
    assert (
        ctx.stats["orphans_timer_released"] == 1 and ctx.stats["timer_released_slots"] == N_BLOCKS
    )
    assert p.kv[0].reserve.granted == 0
    p.lb.finish_copies()
    ctx.ctx_step()
    assert given == [dest] and ctx.stats["reports_after_timer"] == 1
    assert not ctx._timer_released


def test_a_timer_released_destination_is_forgotten_once_the_transport_holds_nothing_of_it():
    """A timer-released destination whose report never comes is not kept for the process' life.

    The reuse bound gave the destination back and the transport then lets go without a report (its engine
    stopped): the entry that would ignore the report goes.
    """
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    c0, c1 = _start(p)
    ctx.ledger.get(7).gen_peers[1] = F.gen_peer(1, [5, 5, 5])
    given = _spy_give_back(p, past_bound=True)
    g0.gen_free(7, c0)
    g1.gen_free(7, c1)
    p.lb.pump()
    t_view = ctx.ledger.get(7).t_view
    ctx.ctx_step()
    dest = ctx._orphans[7].dest
    p.clock.t = t_view + p.cfg.reuse_after_s + 0.5
    ctx.ctx_step()
    assert given == [dest] and list(ctx._timer_released.values()) == [(7, dest)]
    ctx.ctx_step()
    assert ctx._timer_released  # the transport still holds the request: its report may follow
    ctx.transport.ctx_inflight = lambda rid: False
    ctx.ctx_step()
    assert not ctx._timer_released and given == [dest]


def test_the_reuse_bound_runs_from_the_latest_view():
    """The bound starts at the last READY lookup that handed out a view, not the first one.

    Two writers look the record up 10 s apart and the transport never reports: the record is still live at
    the first view + ``reuse_after_s`` and times out only at the second view + ``reuse_after_s``.
    """
    p = F.make_pair(n_ctx=1, n_gen=2, loopback_kwargs={"defer_copies": True})
    ctx, (g0, g1) = p.ctx[0], p.gen
    p.clock.t = 1000.0
    c0, c1 = _start(p)
    g0.gen_free(7, c0)
    p.lb.pump()
    t_first = ctx.ledger.get(7).t_view
    assert t_first > 0
    p.clock.t = t_first + 10.0
    g1.gen_free(7, c1)
    p.lb.pump()
    t_last = ctx.ledger.get(7).t_view
    assert t_last == t_first + 10.0
    ctx.ctx_step()
    p.clock.t = t_first + p.cfg.reuse_after_s + 0.5
    ctx.ctx_step()
    assert ctx.stats["dest_timeouts"] == 0 and ctx.ledger.get(7) is not None
    p.clock.t = t_last + p.cfg.reuse_after_s + 0.5
    ctx.ctx_step()
    assert ctx.stats["dest_timeouts"] == 1


def test_fallback_allocation_racing_a_transport_take_keeps_one_destination():
    """A transport take that lands while the executor allocates wins.

    The executor's destination goes straight back and is never announced.
    """
    p = F.make_pair(kv_kwargs={"reserve_target": 0})
    ctx, gen, kv = p.ctx[0], p.gen[0], p.kv[0]
    (cache,) = _start(p)
    gen.gen_free(7, cache)
    p.lb.pump()  # the reserve is empty: the transport asks the executor for a destination
    rec = ctx.ledger.get(7)
    assert rec.wait_dest and rec.dest is None
    handle = kv.handles[rec.tag]
    prepare_return = handle.prepare_return
    taken = []

    def racing_prepare_return(level, ordinals):
        # A transport thread takes a destination from slots that just reached the reserve.
        kv.reserve.free.extend(kv.gpu.alloc(len(ordinals)))
        taken.append(ctx.ctx_take_destination(7, ordinals, False, False))
        return prepare_return(level, ordinals)

    handle.prepare_return = racing_prepare_return
    free_before = len(kv.gpu.free)
    ctx.ctx_step()
    assert taken and taken[0] is not None and rec.dest is taken[0]
    assert ctx.stats["fallback_raced"] == 1
    assert len(kv.gpu.free) == free_before - N_BLOCKS  # only the reserve's slots are used
    assert not any(kind == "dest" for kind, _ in p.lb._work)


def test_reset_gives_back_done_and_waits_for_running_copies():
    """Reset gives back the reported destinations at once.

    A destination a copy still writes goes back only after the transport reports it.
    """
    p = F.make_pair(loopback_kwargs={"defer_copies": True}, config_kwargs={"land_budget_pages": 0})
    ctx, gen = p.ctx[0], p.gen[0]
    (c1,) = _start(p, rid=1)
    gen.gen_free(1, c1)
    p.lb.pump()
    p.lb.finish_copies()
    ctx.ctx_step()  # DONE, but the land budget keeps it waiting
    done_dest = ctx._done[1]
    (c2,) = _start(p, rid=2)
    gen.gen_free(2, c2)
    p.lb.pump()
    running = _dest_of(ctx, 2)
    ctx._wait_dest.add(99)
    given = _spy_give_back(p)
    ctx.reset()
    assert given == [done_dest] and len(ctx.ledger) == 0 and not ctx._done
    assert 2 in ctx._orphans
    assert not ctx._wait_dest and not ctx._failed
    p.lb.finish_copies()
    ctx.ctx_step()
    assert given == [done_dest, running] and not ctx._orphans
    assert p.kv[0].reserve.granted == 0


def test_shutdown_leaves_a_destination_still_written_out_of_use():
    p = F.make_pair(loopback_kwargs={"defer_copies": True})
    ctx, gen = p.ctx[0], p.gen[0]
    (cache,) = _start(p)
    gen.gen_free(7, cache)
    p.lb.pump()
    given = _spy_give_back(p)
    ctx.shutdown()
    assert given == [] and not ctx._orphans and ctx.stats["orphans_at_exit"] == 1


def test_tensor_parallel_context_is_refused():
    """The context role of a tensor-parallel server is refused (it runs with KV round trip off)."""
    assert F.config.context_refusals(1, 1) == []
    assert F.config.context_refusals(4, 1, pp_stage_agree=True) == []
    assert any("tensor_parallel_size" in m for m in F.config.context_refusals(1, 4))
