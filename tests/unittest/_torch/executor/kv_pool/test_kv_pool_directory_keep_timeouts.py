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
"""kv_pool/directory.py's keep timeout drop (`keep_timeout_drop`, off by default; in a replayed recording: every
demote pull of the chains keep had selected timed out at its deadline, and keep never dropped a selected chain, so
ranks stayed demoting for good). On, a selected chain whose demote pulls time out keep_timeout_drop_n (3) times in a
row is dropped -- out of the keep set, its rank told to release it -- and the watermark takes another; a pull landing
in time starts the count again; off, the directory answers exactly as without it. (A POLICY change: the module doc.)"""

__extra_import_path__ = ["."]

import json

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

PAGE = 1 << 20
DUE = 30.0  # a pull's deadline (plan_due_s)


def pool(**options) -> Pool:
    """pull_lazy with keep_on_gen, FA low water 2 pages, no band, no quiet, no caps (a pull task a segment of 4
    pages); a segment pulled again up to 10 times (the timeout drop's count, not max_attempts, decides here)."""
    options.setdefault("quiet_s", 0.0)
    options.setdefault("keep_on_gen", True)
    options.setdefault("demote_small_tokens", 0)
    options.setdefault("keep_low_water_share", 2 / 100)  # (of the room's 100 pages)
    options.setdefault("keep_early_band_share", 0.0)
    options.setdefault("keep_max_age_s", 0.0)
    options.setdefault("keep_max_share", 0.0)
    options.setdefault("max_attempts", 10)
    return Pool(gen_writeback="pull_lazy", pullers=("m0",), segments=8, **options)


def finished(p: Pool, rid: str, n: int, first_page: int) -> bytes:
    c = chain(rid, n)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=0)
    p.gen_end(rid, 0, generation=1, pages={"1": list(range(first_page, first_page + n))})
    return c


def room(p: Pool, *, free, held, held_pages, need=0):
    p.send(
        {
            "op": "room",
            "peer": "gen0",
            "total_pages": 100,
            "free_pages": free,
            "need_pages": need,
            "held_finished_pages": held_pages,
            "win_total_pages": 0,
            "win_free_pages": 0,
            "win_need_pages": 0,
            "win_held_finished_pages": 0,
            "held_finished": held,
        }
    )


def pulls(p: Pool, rid: str, since: int = 0) -> list:
    return [
        m for d, m, _ in p.box[since:] if d == "mv:m0" and m["op"] == "pull" and m["rid"] == rid
    ]


def landed(p: Pool, order: dict) -> None:
    p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": order["task"],
            "rid": order["rid"],
            "version": order["version"],
            "group": order["group"],
            "pages": len(order["pages"]),
            "pull": "read",
            "ok": True,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": "m0",
        }
    )


def scenario(p: Pool, timeouts: int) -> None:
    """Three kept chains of one segment, "a" the oldest; a short room takes "a"; its pull times out `timeouts` times
    (each a deadline passed, the next pull planned at that tick)."""
    for i, rid in enumerate(("a", "b", "c")):
        finished(p, rid, 4, 10 * i)
        p.t += 1.0
    room(p, free=1, held=3, held_pages=12)
    for _ in range(timeouts):
        p.tick(DUE + 1.0)


def test_three_timeouts_in_a_row_drop_the_chain_and_the_watermark_takes_another():
    p = pool(keep_timeout_drop=True)
    scenario(p, 2)
    assert p.d.keep_mark("a") == "demoting" and not p.d.counts.get("keep_drop_after_timeouts")
    assert len(pulls(p, "a")) == 3 and p.d.counts["pull_timeout"] == 2
    p.tick(DUE + 1.0)  # the third
    assert (
        p.d.counts["keep_drop_after_timeouts"] == 1
        and p.d.counts["keep_drop_after_timeouts_bytes"] == 4 * PAGE
    )
    assert p.d.keep_mark("a") is None and p.seg(chain("a", 4), 0) is None
    rows = [
        r
        for d, m, _ in p.box
        if d == "gen0" and m["op"] == "landed" and m.get("rid") == "a"
        for r in m["tasks"]
    ]
    assert sum(r[2] for r in rows if r[-1] == "lost") == 4  # its rank told to release it
    st = p.d.keep_stats()
    assert (st["drop_after_timeouts"], st["drop_after_timeouts_bytes"], st["timeout_drop_n"]) == (
        1,
        4 * PAGE,
        3,
    )
    p.t += 1.0
    room(
        p, free=1, held=2, held_pages=8
    )  # still short after a's release: the watermark takes the next
    assert p.d.keep_mark("b") == "demoting" and pulls(p, "b")


def test_a_pull_landing_in_time_starts_the_count_again():
    """Two timeouts, then a pull of "a" lands in time (a chain of two segments: one lands, one times out again):
    the count is back to 1 -- two more timeouts do not drop it, a third one does."""
    p = pool(keep_timeout_drop=True)
    for i, rid in enumerate(("a", "b")):
        finished(p, rid, 8, 10 * i)
        p.t += 1.0
    room(p, free=1, held=2, held_pages=16)
    assert len(pulls(p, "a")) == 2  # (both segments, one task each)
    p.tick(DUE + 1.0)  # both time out: 2 in a row
    assert p.d.counts["pull_timeout"] == 2 and not p.d.counts.get("keep_drop_after_timeouts")
    mark = len(p.box)
    again = pulls(p, "a")[-2:]
    landed(p, again[0])  # one lands in time: the count starts again
    assert p.d._keep_timeouts.get("a") is None
    p.tick(DUE + 1.0)  # the other times out: 1
    p.tick(DUE + 1.0)  # 2
    assert not p.d.counts.get("keep_drop_after_timeouts") and p.d.keep_mark("a") == "demoting"
    p.tick(DUE + 1.0)  # 3 in a row: dropped -- only the segment still on the rank is lost by it
    assert p.d.counts["keep_drop_after_timeouts"] == 1 and p.d.keep_mark("a") is None
    assert p.d.counts["keep_drop_after_timeouts_bytes"] == 4 * PAGE
    assert len(pulls(p, "a", mark)) == 2  # (the one that timed out, pulled again twice)


def test_off_the_directory_answers_exactly_as_without_it():
    """The same world with the switch off and with it on at a count never reached: every message the directory sends
    and every counter are the same, byte for byte; off, "a" stays demoting through 6 timeouts (today's rule)."""
    out = []
    for options in ({}, {"keep_timeout_drop": True, "keep_timeout_drop_n": 1000}):
        p = pool(**options)
        scenario(p, 6)
        out.append(
            (
                json.dumps([[d, m] for d, m, _ in p.box], sort_keys=True, default=str),
                [x for d, m, x in p.box],
                dict(p.d.counts),
            )
        )
        if not options:
            assert p.d.keep_mark("a") == "demoting" and p.d.counts["pull_timeout"] == 6
            assert "drop_after_timeouts" not in p.d.keep_stats()
    assert out[0] == out[1]
    with pytest.raises(ValueError):
        pool(keep_timeout_drop_n=0)


def test_a_segment_still_in_flight_at_the_drop_is_lost_when_its_pull_ends():
    """ "a" of two segments, both pulls timing out at the same deadline: at the second tick the first one's timeout
    is the third in a row -- the drop finds the other's pull still in flight, leaves it, and loses that segment when
    its own timeout comes (no retry): all 8 pages lost, the chain out of the keep set."""
    p = pool(keep_timeout_drop=True)
    for i, rid in enumerate(("a", "b")):
        finished(p, rid, 8, 10 * i)
        p.t += 1.0
    room(p, free=1, held=2, held_pages=16)
    p.tick(DUE + 1.0)
    p.tick(DUE + 1.0)
    assert (
        p.d.counts["keep_drop_after_timeouts"] == 1
        and p.d.counts["keep_drop_after_timeouts_bytes"] == 8 * PAGE
    )
    assert (
        p.d.keep_mark("a") is None
        and not p.d._keep_timeout_dead
        and p.d.counts["pull_timeout"] == 4
    )
