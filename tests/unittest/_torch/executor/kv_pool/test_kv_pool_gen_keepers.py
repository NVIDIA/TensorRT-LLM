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
"""What a pull_lazy generation rank's stats line says about its keepers (finished chains held here as the pool's one
copy), on CPU:
- `lazy.util_pct`: each GPU pool group's used share over the room samples -- p50, p99 and the histogram -- and
  `ticks`, the pool's steps (the admission-wait share's denominator);
- a keeper's blocks released by a task-0 `landed` row are counted by the cause the directory gives (its 6th element:
  pull, moved -- a next turn's load took them along --, lost; anything else is other); a row without one only as
  given up, as before; and the keeper goes once every block it held is released."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from gen_fakes import GEN_MACHINE, STEP_S, WIN_PG, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

FA_PG = 0


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        kw.setdefault(
            "directory_writeback", "d2h"
        )  # the pools' own part: the directory pre-copies as before
        w = GenWorld(writeback="pull_lazy", **kw)
        w.movers[GEN_MACHINE].hold = True  # no landing: what ends stays held
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def kept(w, rid: int, blocks: int):
    """A request received, one step of decode, its end (`take`): a keeper."""
    req = w.request(rid, blocks, max_new=4)
    w.receive(req)
    w.step()
    assert not w.terminate(req)
    return req


def test_the_lazy_stats_line_has_each_pool_group_s_used_share_and_the_steps(world):
    w = world(slots=64, win_slots=16, win_pages=2)
    for rid in (1, 2, 3):
        kept(w, rid, 5)
    w.step(
        int(2.0 / STEP_S)
    )  # ~20 room samples (one every ROOM_GAP_S at most) with these three held
    stats = w.pool.stats()
    util = stats["lazy"]["util_pct"]
    total, free = w.kvms[0].stats()[FA_PG]
    wtotal, wfree = w.kvms[0].stats()[WIN_PG]
    fa, win = util[str(FA_PG)], util[str(WIN_PG)]
    assert fa["kind"] == "fa" and win["kind"] == "win" and fa["samples"] == win["samples"] >= 15
    assert (
        fa["p50"] == fa["p99"] == (total - free) * 100 // total
    )  # the held ones' pages, all along since
    assert win["p50"] == (wtotal - wfree) * 100 // wtotal
    assert sum(n for _, n in fa["hist"]) == fa["samples"]
    assert stats["ticks"] == 3 + int(2.0 / STEP_S)  # one a step (release_ready)


def test_a_d2h_or_pull_rank_has_no_lazy_block_but_its_steps(world):
    w = GenWorld(writeback="pull", pages_per_step=4)
    try:
        w.step(3)
        assert w.pool.stats()["lazy"] is None and w.pool.stats()["ticks"] == 3
    finally:
        w.close()


def test_a_keeper_s_released_blocks_are_counted_by_the_directory_s_cause(world):
    w = world(slots=64, win_slots=16, win_pages=2)
    req = kept(w, 7, 8)
    pool = w.pool
    st = pool._held[7]
    assert st.pending() > 0
    rows = [
        [0, 0, 2, False, False, "pull"],
        [0, 2, 2, False, False, "moved"],
        [0, 4, 1, False, False, "lost"],
        [0, 5, 1, False, False, "elsewhere"],
        [0, 6, 2, False, False],
    ]
    pool.on_directory_message({"op": "landed", "rid": str(req.py_request_id), "tasks": rows})
    c = pool.counts
    assert (
        c["released_blocks_pull"],
        c["released_blocks_moved"],
        c["released_blocks_lost"],
        c["released_blocks_other"],
    ) == (2, 2, 1, 1)
    # every task-0 row once (task0_released_blocks); given up: those landed nowhere else -- not a pull, not a move
    assert (c["task0_released_blocks"], c["given_up_blocks"], c["released_blocks_none"]) == (
        8,
        4,
        2,
    )
    assert pool.stats()["released_blocks_by_cause"] == {
        "pull": 2,
        "moved": 2,
        "lost": 1,
        "other": 1,
        "none": 2,
    }
    assert st.pending() == 0
    w.until(lambda: 7 not in pool._held)  # every block it held is released: the keeper goes
    assert 7 in w.freed_rids


def test_ok_or_retry_task_0_rows_stay_stale_whatever_their_cause(world):
    w = world(slots=64, win_slots=16, win_pages=2)
    req = kept(w, 8, 4)
    pool = w.pool
    pending = pool._held[8].pending()
    pool.on_directory_message(
        {
            "op": "landed",
            "rid": str(req.py_request_id),
            "tasks": [[0, 0, 4, True, False, "pull"], [0, 0, 4, False, True, "moved"]],
        }
    )
    assert pool.counts["landed_stale"] == 2 and pool._held[8].pending() == pending
    assert not any(k.startswith("released_blocks_") for k in pool.counts)
    assert gs.RELEASE_CAUSES == {"pull": "pull", "moved": "moved", "lost": "lost"}


def test_the_keepers_kv_is_what_the_router_s_key_counts_and_the_held_split_says_kept(world):
    """held_kv_tokens (the attention-DP router's TLLM_ADP_ROUTE_HELD_POOL key): the full-attention pages the keepers
    keep -- prompt blocks not released yet and their decode's pages, the room report's held_finished_pages -- times
    tokens_per_block; the readable line's held split names them kept (pull_lazy), the stats line's held_split_pages
    counts them awaiting (none awaits its close: no hold ended)."""
    w = world(slots=64, win_slots=16, win_pages=2)
    for rid in (1, 2):
        kept(w, rid, 5)
    pool = w.pool
    fa = pool.groups.fa
    pages = pool._held_blocks + pool._held_extra.get(fa, 0)
    assert pool._held_blocks == 10 and pool.held_kv_tokens() == pages * pool.tokens_per_block
    assert pool.stats()["held_split_pages"] == {"awaiting_pull": 10, "awaiting_close": 0}
    assert (
        "= 10 kept (pulled when the rank is short of room) + 0 awaiting their close"
        in pool.report_line()
    )
