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
"""The copy-path breaker and gen reads (d2h), on CPU: a held request
whose first gen_end named its pages readable may have a gen read on them (a next turn reading the chain where it is,
I16). When the rank's copy path breaks, the request is given up (`lost`: the directory voids its unit) but its pages
stay until the directory's release rows, which wait for the read's load_done; freed at once
(`gen_break_frees_named`, the behaviour before) the next owner writes over pages the read still reads. A request whose
pages were never named goes at once, as before; rows that never come are waited for the hold alarm's time at most.
GenWorld: the real Directory, movers and pools; the landing checks held (the pre-copies never land: the chain stays
the rank's, readable there)."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from gen_fakes import GEN_MACHINE, GenWorld, chain_of, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(pages_per_step=2, lead_s=0.0, readable=True, **kw)
        w.movers[GEN_MACHINE].hold = True  # no landing: what ends stays held, readable on its rank
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def held_and_read(w):
    """Request 1 (4 blocks, session s) held at its end with named pages, and the next turn of s binding a read of
    them from rank 0 (gen_reads), its load_done not sent yet. Returns the bind answer."""
    first = w.request(1, 4, max_new=8, session="s")
    w.receive(first)
    w.step(3)
    assert not w.terminate(first)
    w.step(1)
    assert w.pool._held[1].named_pages == 4
    n = 6
    lookup = w.ask({"op": "lookup", "rid": "11"}, chain_of("s", n))
    bind = w.ask(
        {
            "op": "bind",
            "rid": "11",
            "hit": int(lookup["ready"]),
            "win_pages": 1,
            "mode": "unique",
            "blocks": n,
            "max_new": 8,
        }
    )
    assert bind["status"] == "ok" and bind["gen_reads"], bind
    return bind


def break_copy_path(pool):
    with pool._lock:
        pool._break_copy_path_locked("test: the copy thread's context is gone")
        pool._cv.notify_all()


def test_a_named_held_request_keeps_its_pages_until_the_read_is_done_after_a_break(world):
    w = world()
    bind = held_and_read(w)
    break_copy_path(w.pool)
    w.step(10)
    assert (
        1 in w.kvms[0].kv_cache_map and 1 not in w.freed_rids
    )  # given up, but the read still holds its pages
    c = w.pool.counts
    assert c["break_kept_named"] == 1 and c["lost_copy_path_broken"] == 1
    assert w.clients[0].ops("lost") and w.clients[0].ops("lost")[-1]["why"] == "copy_path_broken"
    w.router.post({"op": "load_done", "peer": "ctx0", "rid": "11", "grant": bind["grant"]})
    w.until(
        lambda: 1 not in w.kvms[0].kv_cache_map
    )  # the directory's rows came once the read was done
    assert 1 in w.freed_rids and "break_kept_timeout" not in w.pool.counts


def test_a_landed_request_s_release_naming_the_task_the_break_ended_frees_it(world):
    """Its pre-copy landed while the read held its pages (the ok row waits for load_done, I16), then the copy path
    broke: that row names a task the break ended. It frees the request all the same -- taken as stale, the request
    waited for the hold alarm (the d2h worlds' `stuck`)."""
    w = world()
    bind = held_and_read(w)
    w.movers[GEN_MACHINE].hold = False
    w.movers[
        GEN_MACHINE
    ].release()  # its landing checks pass; the release of its pages waits for the read
    w.step(3)
    assert w.d.counts.get("release_held", 0) > 0 and 1 in w.kvms[0].kv_cache_map
    break_copy_path(w.pool)
    w.step(5)
    assert (
        1 in w.kvms[0].kv_cache_map
        and 1 not in w.freed_rids
        and w.pool.counts["break_kept_named"] == 1
    )
    w.router.post({"op": "load_done", "peer": "ctx0", "rid": "11", "grant": bind["grant"]})
    w.until(lambda: 1 not in w.kvms[0].kv_cache_map, steps=40)  # (the hold alarm is far later)
    c = w.pool.counts
    assert (
        1 in w.freed_rids and c.get("break_kept_row_blocks") == 4 and "break_kept_timeout" not in c
    ), c


def test_freed_at_once_the_pages_go_while_the_read_still_reads_them(world):
    """gen_break_frees_named (the behaviour before): the request is freed at the next step, its load_done not sent."""
    w = world(pool_ablate=("gen_break_frees_named",))
    held_and_read(w)
    break_copy_path(w.pool)
    w.step(2)
    assert 1 in w.freed_rids and 1 not in w.kvms[0].kv_cache_map
    assert "break_kept_named" not in w.pool.counts


def test_a_request_never_named_goes_at_once_as_before(world):
    w = GenWorld(pages_per_step=2, lead_s=0.0, readable=False)  # no gen source: nothing is named
    try:
        w.movers[GEN_MACHINE].hold = True
        req = w.request(1, 4, max_new=8, session="s")
        w.receive(req)
        w.step(3)
        assert not w.terminate(req)
        w.step(1)
        assert w.pool._held[1].named_pages == 0
        break_copy_path(w.pool)
        w.step(2)
        assert 1 in w.freed_rids and "break_kept_named" not in w.pool.counts
    finally:
        w.close()


def test_rows_that_never_come_are_waited_for_the_hold_alarm_at_most(world):
    w = world()
    held_and_read(w)  # its load_done never comes
    break_copy_path(w.pool)
    w.step(5)
    assert 1 in w.kvms[0].kv_cache_map
    for _ in range(int(w.tun.hold_alarm_s) + 3):
        w.step(1, dt=1.0)
    assert 1 in w.freed_rids and w.pool.counts["break_kept_timeout"] == 1


def test_the_ablation_name_is_known():
    assert "gen_break_frees_named" in gs.GEN_ABLATIONS
