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
"""A context rank's prefix load through the landing pad when a source never answers (one run: fifteen requests
re-offered for 55 minutes, every pad slice gone). Without LOAD_LIVENESS_ENV (today): every failed load is offered
again, the request loops, and each unanswered pull keeps its slice until the pad is empty. With it: the request
recomputes after UNANSWERED_MAX unanswered pulls of one source or past the load deadline; the source rides its grants'
load_done (`unreadable`); a slice whose pull went unanswered, or was answered unsafe, is retired for good -- a
`pull_ended` does not bring it back, a late answer that the read did not write does -- and below the pad's floor the
rank's pad loads recompute. The mover's fence of a source (PAD_FENCE_ENV) is reserved: off by default, and a mover
without it leaves the slices retired."""

__extra_import_path__ = ["."]

import time

import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FakeGenSource, World, chain  # noqa: E402
from test_kv_pool_ctx_side import gen_held, second_turn, tun  # noqa: E402

pytestmark = pytest.mark.cpu_only

from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES  # noqa: E402

#: a two-page piece a pull, its answer waited for 40 ms, a free slice 50 ms
FAST = dict(
    gen_piece_bytes=2 * GRAIN_BYTES,
    gen_read_timeout_s=0.02,
    verify_timeout_s=0.02,
    check_take_s=0.05,
)


def lose_pulls(w):
    """Every pull the rank posts from now on is lost on its way to the mover: given a task id, never run, never
    answered. Returns [(header, on_result)] of them."""
    lost = []
    post = w.mover.post

    def posting(header, payload=b"", on_result=None, timeout=5.0):
        if header.get("kind") != "pull":
            return post(header, payload, on_result, timeout)
        with w.mover._lock:
            w.mover._ids += 1
            lost.append((dict(header, task=w.mover._ids), on_result))
            return w.mover._ids

    w.mover.post = posting
    return lost


def attempt(w, rid, hashes, urid):
    """The request's next turn (FA [0, 12), blocks 4-11 in generation rank g/0's HBM); a re-offerable failure
    restarts it as the scheduler does (release, keep)."""
    result, _placed = second_turn(w, rid, hashes, 12, urid=urid, window=False)
    w.pump()
    if not result.ok and result.reoffer:
        w.pool.release(rid, "restart", keep=True)
        w.pump()
    return result


def unreadable_rows(w, urid):
    return [
        row
        for f in w.sent("load_done")
        if f["rid"] == str(urid)
        for row in f.get("unreadable") or ()
    ]


def world(monkeypatch, *, liveness, pad_grains=8, **kw):
    if liveness:
        monkeypatch.setenv(kc.LOAD_LIVENESS_ENV, "1")
    else:
        monkeypatch.delenv(kc.LOAD_LIVENESS_ENV, raising=False)
    source = FakeGenSource()
    w = World(pad_grains=pad_grains, gen_source=source, tunables=tun(**FAST, **kw))
    hashes = chain(14, 61)
    data = w.store(hashes, 12)
    gen_held(w, monkeypatch, source, data, range(4, 12))
    return w, source, hashes


def test_without_the_switch_a_source_that_never_answers_loops_the_request_and_leaks_every_pad_slice(
    monkeypatch,
):
    w, _source, hashes = world(monkeypatch, liveness=False)
    try:
        lose_pulls(w)
        results = [attempt(w, 1, hashes, 601) for _ in range(4)]
        assert all(not r.ok and r.reoffer for r in results), (
            results
        )  # offered again every time: it never ends
        assert "did not answer" in results[0].reason
        assert (
            "no free landing pad slice" in results[-1].reason
        )  # every slice went with an unanswered pull
        assert w.pool.pad.in_use() == 4 and w.pool.pad.take(timeout=0) is None
        assert not unreadable_rows(w, 601) and "load_deadline_recompute" not in w.pool.counts
    finally:
        w.close()


def test_with_the_switch_the_request_recomputes_names_the_source_and_never_reuses_a_retired_slice(
    monkeypatch,
):
    w, _source, hashes = world(monkeypatch, liveness=True, unanswered_max=2, pad_floor_slices=1)
    try:
        lost = lose_pulls(w)
        first = attempt(w, 1, hashes, 602)
        assert (
            not first.ok and first.reoffer and "did not answer" in first.reason
        )  # one unanswered: offered again
        c = w.pool.counts
        assert (
            c["slices_retired"] == 2 and w.pool.pad.in_use() == 2
        )  # the timed-out piece and the one behind it
        rows = unreadable_rows(w, 602)
        assert rows and all(r[:3] == ["gen", "g/0", "timeout"] for r in rows), rows
        blocks = sorted(tuple(x) for r in rows for x in r[3])
        assert blocks and all(4 <= a and a + n <= 12 for a, n in blocks), (
            blocks
        )  # the gen-held rows alone
        second = attempt(w, 1, hashes, 602)
        assert not second.ok and not second.reoffer, (
            second
        )  # the second unanswered pull of g/0: it recomputes
        assert (
            c["load_deadline_recompute"],
            c["load_deadline_unanswered"],
            c["load_deadline_age"],
        ) == (1, 1, 0)
        assert c["load_deadline_recompute_blocks"] > 0
        assert (
            c["load_deadline_recompute_tokens"]
            == c["load_deadline_recompute_blocks"] * w.pool.tokens_per_block
        )
        assert (
            c["slices_retired"] == 4
            and w.pool.pad.in_use() == 4
            and w.pool.pad.take(timeout=0) is None
        )
        assert w.pool.stats()["slices_retired_now"] == {"g/0": 4}
        assert len(lost) == 4 and not w.mover.ops("fenced")  # the fence is reserved: nothing asked
    finally:
        w.close()


def test_no_late_answer_brings_a_retired_slice_back_and_another_reservation_s_answer_is_not_taken(
    monkeypatch,
):
    """M4 (R1): an unanswered pull's slice is retired for good -- a late answer, even one saying the read ended, and
    the mover's `pull_ended` leave it out (neither proves the read's GETs stopped) --, and an answer naming another
    reservation of the slice (meta slice, gen) is not the piece's: counted, never taken."""
    w, _source, hashes = world(monkeypatch, liveness=True, unanswered_max=9)
    try:
        lost = lose_pulls(w)
        attempt(w, 1, hashes, 603)
        c = w.pool.counts
        assert c["slices_retired"] == 2 and c["pad_retired"] == 2 and w.pool.pad.in_use() == 2
        assert c["pad_retired_bytes"] == 2 * w.pool._pad_bytes
        (h1, late_read), (h2, late_unsafe) = lost
        late_read(
            "verified", {"pull": "read", "ok": True, "meta": h1["meta"]}, b""
        )  # it read: still retired
        assert w.pool.pad.in_use() == 2 and c["pad_late_answers"] == 1
        other = dict(h2["meta"], gen=h2["meta"]["gen"] + 1)  # the slice's next reservation's
        late_unsafe("verified", {"pull": "unsafe", "ok": False, "ends": True, "meta": other}, b"")
        assert c["pad_stale_answers"] == 1 and c["pad_late_answers"] == 1
        late_unsafe("pull_ended", {}, b"")  # not a promise the read stopped: the slice stays out
        assert w.pool.pad.in_use() == 2 and c["pad_ended_kept"] == 1
        assert w.pool.stats()["slices_retired_now"] == {"g/0": 2}
    finally:
        w.close()


def test_with_the_switch_a_pull_answered_unsafe_keeps_its_slice_for_good_past_pull_ended(
    monkeypatch,
):
    w, source, hashes = world(monkeypatch, liveness=True, pad_grains=4)
    try:
        source.unsafe = 1
        result = attempt(w, 1, hashes, 604)
        assert not result.ok and "could not be stopped" in result.reason
        c = w.pool.counts
        assert c["slices_retired"] == 1 and w.pool.pad.in_use() == 1
        assert [r[2] for r in unreadable_rows(w, 604)] == ["unsafe"]
        source.ended[0].set()  # the mover's pull_ended follows: the slice stays retired
        deadline = time.monotonic() + 5
        while not c["pad_ended_kept"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert c["pad_ended_kept"] == 1 and w.pool.pad.in_use() == 1
    finally:
        w.close()


def test_below_the_pad_floor_the_ranks_pad_loads_recompute_and_say_so(monkeypatch):
    w, _source, hashes = world(monkeypatch, liveness=True, pad_grains=4, unanswered_max=9)
    try:
        lose_pulls(w)
        first = attempt(w, 1, hashes, 605)
        assert (
            first.reoffer and w.pool.pad.in_use() == 2
        )  # both slices retired: 0 usable, floor 2 (pad_inflight)
        second = attempt(w, 1, hashes, 605)
        assert not second.ok and not second.reoffer and "below its floor" in second.reason, second
        c = w.pool.counts
        assert c["pad_floor_recompute"] == 1 and w.pool.stats()["pad_floor"] == 2
    finally:
        w.close()


def test_past_the_load_deadline_a_request_recomputes(monkeypatch):
    w, _source, hashes = world(monkeypatch, liveness=True, unanswered_max=9, load_deadline_s=5.0)
    try:
        clock = [100.0]
        w.pool._clock = lambda: clock[0]
        lose_pulls(w)
        assert attempt(w, 1, hashes, 606).reoffer
        clock[0] += 6.0  # its first load is 6 s old
        late = attempt(w, 1, hashes, 606)
        assert not late.ok and not late.reoffer
        c = w.pool.counts
        assert (
            c["load_deadline_recompute"],
            c["load_deadline_age"],
            c["load_deadline_unanswered"],
        ) == (1, 1, 0)
    finally:
        w.close()


def test_the_reserved_fence_is_asked_only_with_its_switch_and_a_mover_without_it_leaves_the_slices_out(
    monkeypatch,
):
    monkeypatch.setenv(kc.PAD_FENCE_ENV, "1")
    w, _source, hashes = world(monkeypatch, liveness=True, unanswered_max=9)
    try:
        lose_pulls(w)
        attempt(w, 1, hashes, 607)
        fences = [(h, f) for h, op, f, _p in w.mover.results if h.get("kind") == "fence_source"]
        assert len(fences) == 1, fences
        header, fields = fences[0]
        assert (
            header["source"] == {"kind": "gen", "instance": "g", "rank": 0}
            and len(header["tasks"]) == 2
        )
        assert fields.get("ok") is False and "unknown task kind" in fields.get("error", "")
        c = w.pool.counts
        assert (
            c["fence_failed"] == 1 and c["slices_recovered_fence"] == 0 and w.pool.pad.in_use() == 2
        )
    finally:
        w.close()


def test_off_load_done_and_the_stats_keys_are_todays(monkeypatch):
    w, _source, hashes = world(monkeypatch, liveness=False)
    try:
        result = attempt(w, 1, hashes, 608)
        assert result.ok, result
        assert all("unreadable" not in f for f in w.sent("load_done"))
        st = w.pool.stats()
        assert not any(
            k in w.pool.counts
            for k in ("slices_retired", "load_deadline_recompute", "pad_floor_recompute")
        )
        assert "slices_retired_now" not in st and "pad_floor" not in st
    finally:
        w.close()


# ---- the reference comparison's bad pages by why, on the pool's counts (worker._reference_compare's classes) -------


def test_the_reference_classes_are_counted_and_only_the_unexplained_are_warned_of(monkeypatch):
    w = World()
    try:
        warned = []
        monkeypatch.setattr(kc, "_warn", lambda n, text: warned.append(text))
        classes = {
            "ref_after_release_pages": 5,
            "ref_multi_writer_pages": 2,
            "ref_unsigned_window_pages": 1,
            "ref_unexplained_pages": 0,
        }
        w.pool.note_reference(8, 8, 0, "k0", classes, None)
        assert not warned  # every bad page explained: counted, never warned of
        w.pool.note_reference(
            3,
            1,
            0,
            "k1",
            dict(
                classes,
                ref_after_release_pages=0,
                ref_multi_writer_pages=0,
                ref_unsigned_window_pages=0,
                ref_unexplained_pages=1,
            ),
            "k1",
        )
        c = w.pool.counts
        assert (
            c["ref_after_release_pages"],
            c["ref_multi_writer_pages"],
            c["ref_unsigned_window_pages"],
            c["ref_unexplained_pages"],
            c["reference_bad"],
        ) == (5, 2, 1, 1, 9)
        assert len(warned) == 1 and "unexplained (first k1)" in warned[0]
        w.pool.note_reference(
            2, 1, 0, "k2"
        )  # without the evidence: as before, every bad page warned of
        assert len(warned) == 2 and "differ from the reference store's copy (first k2)" in warned[1]
    finally:
        w.close()


def test_a_load_keeps_its_page_signatures_for_the_comparison_only_when_asked(monkeypatch):
    w, _source, hashes = world(monkeypatch, liveness=False)
    try:
        assert attempt(w, 1, hashes, 609).ok and w.pool.loaded_sigs(1) is None
        w.pool.keep_loaded_sigs = True
        w.pool.release(1, "restart", keep=True)
        assert attempt(w, 1, hashes, 609).ok
        sigs = w.pool.loaded_sigs(1)
        assert (
            sigs
            and all(isinstance(v, int) for v in sigs.values())
            and w.pool.loaded_sigs(1) is None
        )
    finally:
        w.close()
