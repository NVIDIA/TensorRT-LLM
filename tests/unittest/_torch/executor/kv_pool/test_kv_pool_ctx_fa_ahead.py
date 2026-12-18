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
"""TRTLLM_KV_POOL_FA_AHEAD: a chain the directory predicts inclusive gets its context rank's FA
write targets K segments ahead of what the rank wrote -- the first K at the bind, the next ones by `fa_more` as its
passes write (the directory thread asks; the executor thread never waits) -- instead of all of them at the bind, held
through the whole prefill (0.8-1.05 TiB in one run).

The real directory and context pool (ctx_fakes.World: segments of 4 blocks, passes written by hand), the directory's
prediction forced to inclusive. Covered: off, the bind plans every segment and asks nothing; on, a prefill of three
segments in three passes is planned one segment ahead and lands whole on the host, never more than K segments planned
and unwritten; a segment without room, an answer that never comes (a timeout, its planning lost on the way), a pass
that outruns the targets, an answer that comes after the hand-off -- each degrades to "those blocks are not written,
from the first row not written the chain's new blocks are the generation rank's at the hand-off" and the end still
registers whole; nothing of the prefill waits; no grain leaks."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402
    FA,
    SB,
    WIN,
    World,
    chain,
    page_data,
    request_transfers,
    snapshot_blocks,
)
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402

RID, URID, BASE = 31, 731, 40
N = 3 * SB  # three segments


def make(k: int, fa_more_async: bool = False) -> World:
    w = World(
        tunables=kc.CtxTunables(
            admit_wait_s=0.0, write_wait_s=0.0, fa_ahead=k, fa_more_async=fa_more_async
        )
    )
    w.d._predict = (
        lambda *a, **kw: "inclusive"
    )  # (the chain is predicted inclusive: its rank writes the new blocks)
    return w


def start(w, hashes, end=N):
    blocks = [bytes(h) for h in hashes[:end]]
    w.pool.lookup_ahead(RID, URID, blocks, end)
    w.pump()
    w.pool.note_unit(RID, end, snapshot_blocks(end), max_new=64)
    w.pump()
    return blocks


def a_pass(w, blocks, lo, hi, data, end=N, window=False):
    """One pass computing blocks [lo, hi) (device pages BASE + block), its copies run, the directory thread pumped."""
    for b in range(lo, hi):
        data[b] = page_data(FA, 7000 + b)
        w.device.write(FA, BASE + b, data[b])
    pages = [(blocks[b], FA, BASE + b) for b in range(lo, hi)]
    if window:
        for b in snapshot_blocks(end):
            w.device.write(WIN, BASE + b, page_data(WIN, 7500 + b))
        pages += [(blocks[b], WIN, BASE + b) for b in snapshot_blocks(end)]
    w.pool.snapshot([request_transfers(RID, pages)])
    w.pool.complete_saves()
    w.pump()


def finish(w, blocks, data, end=N):
    assert w.pool.handoff(RID, [("g", 0, URID)], max_new=64)
    w.pump()
    w.pool.complete_saves()
    w.pump()
    gen_pages = w.gen.land(str(URID), data)
    w.gen.end(str(URID))
    w.pump()
    return w.unit(blocks, end), gen_pages


def fa_tasks(w):
    return [t for t in w.d.tasks.values() if t.kind == "fa"]


def owners(w, blocks):
    out = []
    for b in range(N):
        s = w.d.segs.get(blocks[b])
        if s is not None:
            out.append((b, s.owner))
    return out


def test_off_the_bind_plans_every_segment_and_nothing_is_asked():
    w = make(0)
    try:
        blocks = start(w, chain(N, 1))
        (bind,) = w.sent("bind")
        assert "fa_ahead" not in bind
        st = w.pool._state(RID)
        assert [(t.first, len(t.pages)) for t in st.fa_writes] == [(0, SB), (SB, SB), (2 * SB, SB)]
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        unit, gen_pages = finish(w, blocks, data)
        assert unit is not None and not unit.pending and gen_pages == 0
        assert w.d.counts.get("in_fa_more", 0) == 0 and "fa_more_asked" not in w.pool.counts
        assert "fa_end" not in w.sent("handoff")[0]
    finally:
        w.close()


def test_on_one_segment_ahead_the_prefill_lands_whole_and_holds_at_most_k_unwritten():
    """K = 1: the bind plans segment 0; after each pass the directory thread asks for the next. Every row lands on
    the host (no generation-rank tail); at no time is more than one segment planned and not written."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 2))
        (bind,) = w.sent("bind")
        assert bind["fa_ahead"] == 1
        st = w.pool._state(RID)
        assert [(t.first, len(t.pages)) for t in st.fa_writes] == [(0, SB)]
        data, unwritten = {}, []
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
            unwritten.append(sum(1 for t in fa_tasks(w) if t.state == "planned"))
        assert max(unwritten) <= 1
        assert w.d.counts.get("fa_more", 0) == 2 and w.pool.counts["fa_more_asked"] == 2
        assert [(t.first, len(t.pages)) for t in st.fa_writes] == [(0, SB), (SB, SB), (2 * SB, SB)]
        unit, gen_pages = finish(w, blocks, data)
        assert unit is not None and not unit.pending, (w.d.counts, w.pool.counts)
        assert gen_pages == 0 and all(o == "host" for _, o in owners(w, blocks))
        assert w.sent("handoff")[0]["fa_end"] == N
        assert w.d.counts.get("fa_ahead_tail", 0) == 0
    finally:
        w.close()


def degrade_checks(w, blocks, data, tail_from):
    """The end registers whole: rows below `tail_from` the host's (written by the context rank), the rest landed by
    the generation rank (pulled after its decode); nothing quarantined left behind, no grain leaked."""
    unit, gen_pages = finish(w, blocks, data)
    assert unit is not None and not unit.pending, (w.d.counts, w.pool.counts)
    assert (
        w.d.counts.get("fa_ahead_tail") == 1
        and w.d.counts.get("fa_ahead_tail_blocks") == N - tail_from
    )
    assert gen_pages == N - tail_from
    assert all(o == "host" for _, o in owners(w, blocks))  # (the generation rank's rows landed too)
    assert not w.d.quarantine.get("ctx0"), w.d.quarantine
    assert not w.violations()


def test_a_segment_without_room_leaves_the_rest_to_the_generation_rank():
    w = make(1)
    try:
        blocks = start(w, chain(N, 3))
        alloc = w.d._alloc
        calls = {"n": 0}

        def no_room(*a, **kw):
            if kw.get("kind") == "ctx_fa":
                calls["n"] += 1
                return None  # (the bind planned segment 0 already: the next one finds no room)
            return alloc(*a, **kw)

        w.d._alloc = no_room
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        st = w.pool._state(RID)
        assert (
            st.fa_more_stop and len(st.fa_writes) == 1 and w.d.counts.get("fa_ahead_no_room") == 1
        )
        degrade_checks(w, blocks, data, SB)
    finally:
        w.close()


def test_an_answer_that_never_comes_stops_the_asks_and_the_prefill_goes_on():
    """The ask times out (unknown): no more asks, the passes run on, the blocks past the targets are not written --
    and the target the directory did plan before its answer was lost is given up at the hand-off (`fa_end`)."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 4))
        request = w.directory.request

        def lost_answer(op, payload=b"", **fields):
            if op == "fa_more":
                request(op, payload, **fields)  # the directory plans it ...
                return {"status": kp.UNKNOWN}, b""  # ... its answer never comes
            return request(op, payload, **fields)

        w.directory.request = lost_answer
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        st = w.pool._state(RID)
        assert (
            st.fa_more_stop
            and w.pool.counts["fa_more_failed"] == 1
            and w.pool.counts["fa_more_asked"] == 1
        )
        degrade_checks(w, blocks, data, SB)
        assert w.d.counts.get("fa_ahead_unknown_at_handoff") == 1
    finally:
        w.close()


def test_a_pass_that_outruns_its_targets_writes_what_it_has_and_the_rest_goes_to_the_generation_rank():
    """K = 1 and a pass of two segments: the second segment has no target when it is computed (never written, its
    target failed at the hand-off); the chain's rows from there on are the generation rank's."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 5))
        data = {}
        a_pass(w, blocks, 0, 2 * SB, data)
        a_pass(w, blocks, 2 * SB, N, data, window=True)
        degrade_checks(w, blocks, data, SB)
    finally:
        w.close()


def test_an_answer_after_the_hand_off_gives_its_targets_back():
    """The directory planned the last ask's segment, but its answer reaches the rank only after the request handed
    off (the executor thread's hand-off ran while the directory thread waited): the hand-off's fa_end makes the
    directory give that segment up (its rows the generation rank's), the late answer's target is failed and drained
    by the rank (nothing of it writes it), nothing is left quarantined and the end registers whole."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 6))
        data = {}
        a_pass(w, blocks, 0, SB, data)
        request = w.directory.request

        def handed_meanwhile(op, payload=b"", **fields):
            out = request(op, payload, **fields)
            if op == "fa_more" and fields.get("frontier") == 2 * SB:
                assert w.pool.handoff(
                    RID, [("g", 0, URID)], max_new=64
                )  # (its answer is on its way)
            return out

        w.directory.request = handed_meanwhile
        a_pass(w, blocks, SB, 2 * SB, data, window=False)
        w.directory.request = request
        st = w.pool._state(RID)
        assert st is None  # handed off
        w.pump()
        w.pool.complete_saves()
        w.pump()
        assert w.d.counts.get("fa_ahead_unknown_at_handoff") == 1
        assert w.pool.counts["targets_returned"] == 1
        w.gen.land(str(URID), data)
        w.gen.end(str(URID))
        w.pump()
        assert not w.d.quarantine.get("ctx0"), w.d.quarantine
    finally:
        w.close()


def test_no_room_at_the_bind_writes_nothing_and_the_whole_new_run_is_the_generation_ranks():
    """The bind's first segment finds no room: the rank gets no target and asks nothing; its hand-off says fa_end 0;
    every new block is the generation rank's (landed by it), the end registers whole."""
    w = make(1)
    try:
        alloc = w.d._alloc
        w.d._alloc = lambda *a, **kw: None if kw.get("kind") == "ctx_fa" else alloc(*a, **kw)
        blocks = start(w, chain(N, 9))
        w.d._alloc = alloc
        st = w.pool._state(RID)
        assert not st.fa_writes and w.d.counts.get("fa_ahead_no_room") == 1
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        assert "fa_more_asked" not in w.pool.counts
        degrade_checks(w, blocks, data, 0)
        assert w.sent("handoff")[0]["fa_end"] == 0
    finally:
        w.close()


def test_a_bind_answer_whose_targets_never_reached_the_rank_gives_them_up_at_the_hand_off():
    """The directory planned the bind's first segment, but the rank took none of it (its answer's targets dropped):
    the hand-off's fa_end 0 gives that segment up (grains back at once), the new run is the generation rank's."""
    w = make(1)
    try:
        take = w.pool._take_targets_locked

        def no_fa(st, got, job, rid):
            import dataclasses

            return take(st, dataclasses.replace(got, fa_write=()), job, rid)

        w.pool._take_targets_locked = no_fa
        blocks = start(w, chain(N, 10))
        w.pool._take_targets_locked = take
        assert not w.pool._state(RID).fa_writes
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        degrade_checks(w, blocks, data, 0)
        assert w.d.counts.get("fa_ahead_unknown_at_handoff") == 1
    finally:
        w.close()


def test_past_the_landing_cap_an_ask_plans_nothing_and_the_rest_is_the_generation_ranks():
    """With the landing cap (landing_cap_share): the bind's first segment is planned under the cap; once the grains
    tasks hold before they land are past it, a fa_more plans nothing (fa_ahead_capped) and the chain's new blocks
    from there on are its generation rank's -- the end registers whole, the landing count back to 0."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 11))
        w.d.landing_cap_share = 1e-9  # (past it from here on)
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        assert w.d.counts.get("fa_ahead_capped") == 1 and w.pool._state(RID).fa_more_stop
        degrade_checks(w, blocks, data, SB)
        assert w.d._landing_grains == 0
    finally:
        w.close()


def test_the_executor_thread_only_queues_the_ask():
    """The pass's snapshot (the executor thread) queues the ask on the outbox and returns: the round trip is the
    directory thread's (pump_outbox)."""
    w = make(1)
    try:
        blocks = start(w, chain(N, 7))
        data = {}
        for b in range(SB):
            data[b] = page_data(FA, 9000 + b)
            w.device.write(FA, BASE + b, data[b])
        w.pool.snapshot([request_transfers(RID, [(blocks[b], FA, BASE + b) for b in range(SB)])])
        w.pool.complete_saves()
        assert [j[0] for j in w.pool._outbox].count("fa_more") == 1 and w.d.counts.get(
            "fa_more", 0
        ) == 0
        w.pump()
        assert w.d.counts.get("fa_more", 0) == 1
    finally:
        w.close()


def test_fa_more_for_a_request_without_ahead_is_refused_and_for_a_gone_one_gone():
    w = make(0)
    try:
        start(w, chain(N, 8))
        reply, _ = w.directory.request("fa_more", rid=str(URID), frontier=SB)
        assert reply["status"] == kp.REFUSED
        reply, _ = w.directory.request("fa_more", rid="999999", frontier=SB)
        assert reply["status"] == kp.GONE
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# TRTLLM_KV_POOL_FA_MORE_ASYNC: the directory thread never waits for a fa_more answer


class HeldAnswers:
    """The world's client with request_async (client.DirectoryClient's): the directory handles the request when it is
    sent (in order with everything else this rank sends), and its answer reaches the callback when the test says
    (`deliver`) -- as the receiver thread would, later."""

    def __init__(self, w):
        self.pending = []
        client = w.client

        def request_async(op, payload=b"", *, callback, timeout=None, timeout_s=None, **fields):
            self.pending.append(
                (op, callback, client.request(op, payload, timeout_s=timeout_s, **fields))
            )
            return 0

        client.request_async = request_async

    def deliver(self):
        out, self.pending = self.pending, []
        for _op, callback, answer in out:
            callback(answer)
        return [op for op, _cb, _a in out]


def test_async_the_directory_thread_sends_the_ask_and_goes_on_the_answer_joins_the_targets_later():
    """K = 1, async: after a pass the directory thread sends fa_more and returns with its answer still on its way (the
    rank's targets unchanged, one ask in flight); the answer, taken on the receiver thread, adds the next segment. The
    prefill lands whole on the host, as with the waiting ask."""
    w = make(1, fa_more_async=True)
    held = HeldAnswers(w)
    try:
        blocks = start(w, chain(N, 21))
        st = w.pool._state(RID)
        data = {}
        for lo in range(0, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
            if lo + SB < N:
                assert (
                    st.fa_more_inflight and st.fa_planned_end == lo + SB
                )  # sent, not answered: the thread went on
                assert held.deliver() == ["fa_more"]
                assert not st.fa_more_inflight and st.fa_planned_end == lo + 2 * SB
        assert w.pool.counts["fa_more_async"] == 2 and w.pool.counts["fa_more_asked"] == 2
        unit, gen_pages = finish(w, blocks, data)
        assert unit is not None and not unit.pending and gen_pages == 0, (w.d.counts, w.pool.counts)
        assert (
            all(o == "host" for _, o in owners(w, blocks))
            and w.d.counts.get("fa_ahead_tail", 0) == 0
        )
        assert not w.d.quarantine.get("ctx0"), w.d.quarantine
    finally:
        w.close()


def test_async_a_hand_off_queued_behind_the_ask_goes_out_before_its_answer_which_gives_its_target_back():
    """The head-of-line case the async ask removes: with the answer still on its way the next pass outruns the targets
    and the request hands off -- the hand-off goes out at once (fa_end: the targets the rank has), the directory gives
    the planned segment up, and the answer that comes after has its target failed and drained by the rank. Nothing is
    left quarantined; from the first block not written the chain is the generation rank's, the end registers whole."""
    w = make(1, fa_more_async=True)
    held = HeldAnswers(w)
    try:
        blocks = start(w, chain(N, 22))
        data = {}
        a_pass(w, blocks, 0, SB, data)
        assert w.pool._state(RID).fa_more_inflight
        a_pass(w, blocks, SB, N, data, window=True)  # (no target for segments 1 and 2: not written)
        assert w.pool.handoff(RID, [("g", 0, URID)], max_new=64)
        w.pump()
        (handoff,) = w.sent("handoff")
        assert handoff["fa_end"] == SB and w.d.counts.get("fa_ahead_unknown_at_handoff") == 1
        assert held.deliver() == ["fa_more"]
        assert w.pool.counts["targets_returned"] == 1
        w.pump()
        w.pool.complete_saves()
        w.pump()
        w.gen.land(str(URID), data)
        w.gen.end(str(URID))
        w.pump()
        assert w.unit(blocks, N) is not None and not w.d.quarantine.get("ctx0"), w.d.quarantine
        assert not w.violations()
    finally:
        w.close()


def test_async_an_ask_that_cannot_be_sent_stops_the_asks_and_the_prefill_goes_on():
    """request_async raising (a closed link): answered unknown in place -- the asks stop, the blocks past the targets
    are the generation rank's at the hand-off."""
    w = make(1, fa_more_async=True)
    try:

        def broken(*a, **kw):
            raise ConnectionError("the link is closed")

        w.client.request_async = broken
        blocks = start(w, chain(N, 23))
        data = {}
        a_pass(w, blocks, 0, SB, data)
        st = w.pool._state(RID)
        assert st.fa_more_stop and not st.fa_more_inflight and w.pool.counts["fa_more_failed"] == 1
        for lo in range(SB, N, SB):
            a_pass(w, blocks, lo, lo + SB, data, window=lo + SB == N)
        degrade_checks(w, blocks, data, SB)
    finally:
        w.close()


@pytest.mark.parametrize(
    "max_num_tokens,tpb,k",
    [
        (8192, 32, 8),
        (8192, 64, 4),
        (8193, 32, 9),
        (16384, 32, 16),
        (31, 32, 1),
        (None, 32, 0),
        (0, 32, 0),
    ],
)
def test_k_auto_is_one_pass_s_segments_from_the_engine(max_num_tokens, tpb, k):
    """FA_AHEAD_ENV=auto: the segments one pass of max_num_tokens writes at most, ceil(ceil(tokens / tpb) / 32) --
    the deployed 8192 tokens at 32 a block: 8 --, 0 (off) without the engine's max_num_tokens."""
    assert kp.SEGMENT_BLOCKS == 32
    assert kc.fa_ahead_segments(max_num_tokens, tpb) == k


def test_k_is_off_unset_derived_on_auto_and_a_number_when_set(monkeypatch):
    """The three ways (a refactor changes no behaviour -- an arm that sets nothing stays off):
    unset 0 whatever the engine says, `auto` the engine's segments, a number that number (0: off)."""
    monkeypatch.delenv(kc.FA_AHEAD_ENV, raising=False)
    assert (
        kc.CtxTunables.from_env().fa_ahead == 0
        and kc.CtxTunables.from_env(fa_ahead_auto=8).fa_ahead == 0
    )
    for raw, k in (("auto", 8), ("AUTO", 8), ("0", 0), ("3", 3), ("8", 8), ("", 0)):
        monkeypatch.setenv(kc.FA_AHEAD_ENV, raw)
        assert kc.CtxTunables.from_env(fa_ahead_auto=8).fa_ahead == k, raw


def test_the_async_switch_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(kc.FA_MORE_ASYNC_ENV, raising=False)
    assert not kc.CtxTunables.from_env().fa_more_async
    monkeypatch.setenv(kc.FA_MORE_ASYNC_ENV, "1")
    assert kc.CtxTunables.from_env().fa_more_async
