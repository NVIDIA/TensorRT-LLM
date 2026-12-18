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
"""Short turns and the rewind tail, on CPU: a turn that computes fewer blocks past its resume point than the rewind
tail never holds the bottom of its own end's tail (it holds the window it loaded and what it computed).

- The readout: the context rank tells such a hand-off apart (`short_tail`: the snapshot lacks exactly the bottom
  of its tail) and counts it (short_tail_ends); the directory counts the end it could not register and its new
  blocks (short_tail_ends, short_tail_blocks), and a later turn that recomputes them counts them as
  miss_short_tail (the stats line's miss_blocks)."""

__extra_import_path__ = ["."]

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402  (after the xxhash importorskip)
    FA,
    WIN,
    WINDOW_BLOCKS,
    World,
    chain,
    page_data,
    request_transfers,
    snapshot_blocks,
)
from directory_fakes import Pool  # noqa: E402
from directory_fakes import chain as dchain  # noqa: E402

pytestmark = pytest.mark.cpu_only

TAIL = 3


def tail_snapshot(end: int):
    """An end's window snapshot with the rewind tail: its window and TAIL blocks below it (no sinks)."""
    return list(range(max(0, end - WINDOW_BLOCKS - TAIL), end))


# ---------------------------------------------------------------------------------------------------------------
# the readout


def test_the_directory_counts_a_short_turn_s_lost_end_and_what_a_later_turn_recomputes_for_it():
    p = Pool(segments=4)
    a = dchain("a", 12)
    p.turn("ra", a)
    b = dchain("b", 14, a)  # two blocks past the end at 12: fewer than the tail
    p.lookup("rb", b)
    answer, _ = p.bind("rb", 12)
    p.load_done("rb", answer["grant"])
    p.sign("rb", b, 12, 2)
    task = answer["write"]["task"]
    p.send({"op": "copied", "peer": "ctx0", "rid": "rb", "failed": [task]})  # its window given up
    p.send({"op": "copied", "peer": "ctx0", "rid": "rb", "drained": [task]})
    p.handoff("rb", b, 12, short_tail=True)
    p.land_all("rb")
    p.gen_end("rb")
    assert (
        p.unit(b, 14) is None
        and p.d.counts["short_tail_ends"] == 1
        and p.d.counts["short_tail_blocks"] == 2
    )
    p.turn("rc", dchain("c", 18, b))  # the next turn: resumes at 12 and computes blocks 12-13 again
    assert p.d.counts["miss_short_tail"] == 2 and p.d.stats()["miss_blocks"]["short_tail"] == 2
    e = dchain("e", 20, a)
    p.lookup("re", e)
    answer, _ = p.bind("re", 12)
    p.load_done("re", answer["grant"])
    p.sign("re", e, 12, 8)
    p.send(
        {
            "op": "copied",
            "peer": "ctx0",
            "rid": "re",
            "failed": [answer["write"]["task"]],
            "drained": [answer["write"]["task"]],
        }
    )  # a window given up for another reason
    p.handoff("re", e, 12)
    assert (
        p.unit(e, 20) is None
        and p.d.counts["short_tail_ends"] == 1
        and p.d.counts["short_tail_blocks"] == 2
    )


def test_the_context_rank_tells_a_short_turn_s_window_apart_and_flags_its_hand_off():
    """An end at 12 (snapshot: window 8-11, tail 5-7); the next turn resumes there and computes two blocks: it holds
    the window it loaded (8-11) and blocks 12-13, so its own end's snapshot (7-13) lacks block 7 -- the bottom of the
    tail. Given up as a short tail, flagged on the hand-off, counted on both lines."""
    w = World()
    try:
        a = chain(12, 1)
        w.store(a, 12, win=tail_snapshot(12))
        b = list(a) + chain(14, 2)[12:]
        w.pool.lookup_ahead(1, 501, b, 13)
        w.pump()
        assert w.pool.answer(1).resume == 12
        w.pool.note_unit(1, 14, tail_snapshot(14), bind=False)
        win = snapshot_blocks(12)
        w.pool.bind(1, 0, 12, {WIN: win}, snapshot=tail_snapshot(12))
        w.pump()
        placed = [(FA, x, x) for x in range(12)] + [(WIN, x, 20 + x) for x in win]
        assert w.pool.load(1, [(g, b[x], i) for g, x, i in placed], w.load_copier).ok
        held = [x for x in tail_snapshot(14) if x >= win[0]]  # what it loaded and computed: 8-13
        pages = [(b[x], FA, x) for x in (12, 13)] + [(b[x], WIN, 20 + x) for x in held]
        for x in (12, 13):
            w.device.write(FA, x, page_data(FA, 300 + x))
            w.device.write(WIN, 20 + x, page_data(WIN, 300 + x))
        w.pool.snapshot([request_transfers(1, pages)])
        w.pool.complete_saves()
        assert w.pool.handoff(1, [("g", 0, 501)])
        w.pump()
        (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "501"]
        assert handoff["short_tail"] is True
        assert w.pool.counts["short_tail_ends"] == 1 and w.pool.counts["win_given_up"] == 1
        assert w.d.counts["short_tail_ends"] == 1 and w.d.counts["short_tail_blocks"] == 2
    finally:
        w.close()


def test_a_window_missing_a_page_elsewhere_is_not_a_short_tail():
    """The last slot unwritten (not the bottom of the tail): given up as before, no short_tail."""
    w = World()
    try:
        hashes = chain(8, 25)
        w.pool.lookup_ahead(25, 1025, hashes, 7)
        w.pump()
        w.pool.note_unit(25, 8, snapshot_blocks(8))
        w.pump()
        w.pool.snapshot(
            [
                request_transfers(
                    25,
                    [(hashes[x], FA, x) for x in range(8)]
                    + [(hashes[x], WIN, 32 + x) for x in snapshot_blocks(8)[:3]],
                )
            ]
        )
        w.pool.complete_saves()
        assert w.pool.handoff(25, [("g", 0, 1025)])
        w.pump()
        (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "1025"]
        assert "short_tail" not in handoff and w.pool.counts["short_tail_ends"] == 0
        assert w.pool.counts["win_given_up"] == 1 and w.d.counts.get("short_tail_ends", 0) == 0
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the fix: each end's own tail


def test_a_run_again_from_a_deeper_resume_point_notes_its_own_snapshot_and_its_end_registers_whole():
    """A request noted as computing everything (its end's tail 3, snapshot blocks 7-13) runs again from block 12 (a
    restart that now resumes at the end there): it holds only 8-13, so its own tail is 2. Its note replaces the first
    snapshot -- the first write target given up, the next bind asks for one of six pages with win_tail 2 -- and its
    end registers whole with that tail: nothing is given up."""
    w = World()
    try:
        w.pool.set_rewind_tail(TAIL, WINDOW_BLOCKS)
        a = chain(12, 1)
        w.store(a, 12, win=tail_snapshot(12))
        b = list(a) + chain(14, 2)[12:]
        w.pool.lookup_ahead(1, 501, b, 13)
        w.pump()
        w.pool.note_unit(
            1, 14, tail_snapshot(14), bind=True, tail=TAIL
        )  # its first run: a write bind
        w.pump()
        first = w.pool._state(1).write.task
        w.pool.release(1, "restart", keep=True)
        own = list(range(14 - WINDOW_BLOCKS - 2, 14))  # 8-13: what it holds resuming at 12
        w.pool.note_unit(1, 14, own, bind=False, tail=2)
        assert w.pool.counts["win_renoted"] == 1 and w.pool._state(1).write is None
        win = snapshot_blocks(12)
        w.pool.bind(1, 0, 12, {WIN: win}, snapshot=tail_snapshot(12))
        w.pump()
        failed = [f for f in w.sent("copied") if f["rid"] == "501" and f.get("failed")]
        assert [f["failed"] for f in failed] == [[first]]  # the first target given up
        last = [f for f in w.sent("bind") if f["rid"] == "501"][-1]
        assert (last["hit"], last["win_pages"], last["win_tail"]) == (12, len(own), 2)
        st = w.pool._state(1)
        assert st.write is not None and st.write.task != first and len(st.write.pages) == len(own)
        placed = [(FA, x, x) for x in range(12)] + [(WIN, x, 20 + x) for x in win]
        assert w.pool.load(1, [(g, b[x], i) for g, x, i in placed], w.load_copier).ok
        for x in (12, 13):
            w.device.write(FA, x, page_data(FA, 300 + x))
            w.device.write(WIN, 20 + x, page_data(WIN, 300 + x))
        pages = [(b[x], FA, x) for x in (12, 13)] + [(b[x], WIN, 20 + x) for x in own]
        w.pool.snapshot([request_transfers(1, pages)])
        w.pool.complete_saves()
        assert w.pool.handoff(1, [("g", 0, 501)])
        w.pump()
        (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "501"]
        assert "short_tail" not in handoff and w.pool.counts["short_tail_ends"] == 0
        w.gen.land("501", {x: page_data(FA, 300 + x) for x in (12, 13)})
        w.gen.end("501")
        e = w.unit(b, 14)
        assert e is not None and e.win.tail == 2 and e.win.pages == len(own)
    finally:
        w.close()
