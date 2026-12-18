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
"""pull_lazy on a generation rank (TRTLLM_KV_POOL_GEN_WRITEBACK=pull_lazy; kv_pool/gen_side.py), its own part, on
CPU: a finished chain stays held here as the pool's one copy until this rank needs the room, and the rank says when.
- the switch: d2h unless it says pull or pull_lazy;
- `room` (protocol.FIELDS room; Room): a report on a 1 % move of a group's free share or
  need, a flip of its shortness or another number of held finished requests, at least every 1 s, never two within
  0.1 s; a refused admission's need (free plus missing) in full until the next report, then halved every 10 s; the
  window row is the window pool group that binds most, zeros without one;
- the pool groups from the KV cache manager's life cycles (drafter window groups too), never a hard-coded id;
- a lazy pool's reports name both groups and what its held finished requests keep (their decode's pages and their
  window pages besides their prompt blocks); an admission refused while those would cover it waits and is counted
  (lazy_admission_held_steps, lazy_admission_waits, lazy_admission_wait_s); held requests count as pages coming back
  until such a wait passes the alarm;
- RELEASE_WINDOW_ENV: every window layer group's pages of a held request go back at once,
  commits stopped first, never a full-attention group's; a binding that refuses window groups turns it off once;
- a held request's IndexMapper slot goes back at its hold (release_index_slot): the next admissions take its row
  while it is held, its first gen_end named the pages readers read, and its free later does not give the row twice;
- the V2 scheduler: a failed generation-init allocation reports its missing pages, in pull_lazy only;
- pull_lazy refuses to start beside a separate draft KV cache manager (its caches of held requests would stay held).
The directory's side of pull_lazy (its pulls of held chains) is test_kv_pool_gen_lazy_world.py's; here the directory
pre-copies as in d2h and the landing checks are held, so what ends stays held."""

__extra_import_path__ = ["."]

import dataclasses
import importlib.util
import os
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN  # noqa: E402
from gen_fakes import GEN_MACHINE, STEP_S, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

HERE = os.path.dirname(os.path.abspath(__file__))
FA_PG, WIN_PG = 0, 1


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


def groups(win=(WIN_PG,)):
    return gs.PoolGroups(
        layers={FA: (FA_PG, False), WIN: (WIN_PG, True)}, fa=FA_PG, win=win, stats=dict
    )


def ended(w, rid: int, blocks: int, **kw):
    """A request received, one step of decode, its end (`take`): held."""
    req = w.request(rid, blocks, **kw)
    w.receive(req)
    w.step()
    assert not w.terminate(req)
    return req


# ---------------------------------------------------------------------------------------------------------------
# the switch and the room


def test_the_write_back_is_d2h_unless_its_switch_says_pull_or_pull_lazy(monkeypatch):
    for value, want in (
        ("", "d2h"),
        ("d2h", "d2h"),
        ("pull", "pull"),
        (" Pull_Lazy ", "pull_lazy"),
    ):
        monkeypatch.setenv(gs.WRITEBACK_ENV, value)
        assert gs.writeback_mode() == want
    monkeypatch.setenv(gs.WRITEBACK_ENV, "lazy")
    with pytest.raises(ValueError, match="pull_lazy"):
        gs.writeback_mode()


def test_a_room_report_goes_on_a_1_percent_move_or_a_flip_at_least_every_second_never_twice_in_100_ms():
    room = gs.Room(groups())
    first = room.report(0.0, {FA_PG: (1000, 500), WIN_PG: (100, 50)}, {}, 0)
    assert first == {
        "total_pages": 1000,
        "free_pages": 500,
        "need_pages": 0,
        "held_finished_pages": 0,
        "win_total_pages": 100,
        "win_free_pages": 50,
        "win_need_pages": 0,
        "win_held_finished_pages": 0,
        "held_finished": 0,
    }
    assert (
        room.report(0.05, {FA_PG: (1000, 100), WIN_PG: (100, 50)}, {}, 0) is None
    )  # a big move, within 0.1 s
    assert (
        room.report(0.5, {FA_PG: (1000, 491), WIN_PG: (100, 50)}, {}, 0) is None
    )  # 0.9 % of the FA group
    assert (
        room.report(0.6, {FA_PG: (1000, 490), WIN_PG: (100, 50)}, {}, 0)["free_pages"] == 490
    )  # 1 %
    assert (
        room.report(0.75, {FA_PG: (1000, 490), WIN_PG: (100, 49)}, {}, 0)["win_free_pages"] == 49
    )  # 1 % of its own
    same = {FA_PG: (1000, 490), WIN_PG: (100, 49)}
    assert room.report(1.7, same, {}, 0) is None
    assert room.report(1.8, same, {}, 0) is not None  # 1 s after the last: whatever moved
    room.need(FA_PG, 489, 1.85)
    assert room.report(2.0, same, {}, 0)["need_pages"] == 489  # a need of 48.9 %: a move
    room.need(FA_PG, 491, 2.05)  # 0.2 % more, but now free (490) < need: the shortness flipped
    assert room.report(2.2, same, {}, 0)["need_pages"] == 491
    assert (
        room.report(2.35, same, {FA_PG: 5}, 1)["held_finished"] == 1
    )  # one more held: the directory's averages


def test_a_need_counts_in_full_until_the_next_report_then_halves_every_10_s_per_group():
    room = gs.Room(groups())
    stats = {FA_PG: (1000, 100), WIN_PG: (100, 50)}
    room.need(FA_PG, 600, 0.0)
    assert (
        room.report(5.0, stats, {}, 0)["need_pages"] == 600
    )  # heard since the last report: in full
    assert (
        room.report(10.0, stats, {}, 0)["need_pages"] == 300
    )  # then from when it was heard, halved in 10 s
    assert room.report(20.0, stats, {}, 0)["need_pages"] == 150
    room.need(FA_PG, 100, 20.5)  # below the faded one: the faded one rules
    assert room.report(21.5, stats, {}, 0)["need_pages"] == int(600 * 0.5**2.15)
    room.need(FA_PG, 400, 22.0)  # above it: the new one, from now
    assert room.report(23.0, stats, {}, 0)["need_pages"] == 400
    assert room.report(32.0, stats, {}, 0)["need_pages"] == 200
    room.need(WIN_PG, 80, 32.5)
    got = room.report(33.5, stats, {}, 0)
    assert got["win_need_pages"] == 80 and got["need_pages"] == int(400 * 0.5**1.15)
    assert room.report(53.5, stats, {}, 0)["win_need_pages"] == int(80 * 0.5**2.1)


def test_the_window_row_is_the_window_pool_group_that_binds_most_and_zeros_without_one():
    room = gs.Room(groups(win=(1, 2)))
    stats = {FA_PG: (1000, 900), 1: (100, 60), 2: (50, 10)}
    got = room.report(0.0, stats, {1: 7, 2: 3}, 2)
    assert (got["win_total_pages"], got["win_free_pages"], got["win_held_finished_pages"]) == (
        50,
        10,
        3,
    )  # 20 % free
    room.need(1, 90, 0.5)  # group 1 is short by 30 % of its pages now
    got = room.report(1.5, stats, {1: 7, 2: 3}, 2)
    assert (got["win_total_pages"], got["win_free_pages"], got["win_need_pages"]) == (100, 60, 90)
    bare = gs.Room(groups(win=()))
    got = bare.report(0.0, {FA_PG: (1000, 900)}, {FA_PG: 5}, 1)
    assert [
        got[k]
        for k in ("win_total_pages", "win_free_pages", "win_need_pages", "win_held_finished_pages")
    ] == [0] * 4
    assert (got["held_finished_pages"], got["held_finished"]) == (5, 1)


def test_the_pool_groups_come_from_the_manager_s_life_cycles_drafter_windows_too():
    stats = [
        SimpleNamespace(total=100, available=40),
        SimpleNamespace(total=20, available=5),
        SimpleNamespace(total=8, available=8),
    ]
    mgr = SimpleNamespace(
        max_seq_len=1_048_576,
        _get_storage_statistics=lambda level: stats,
        _stats_life_cycle_metadata=lambda: {
            0: (1, 2048, "attention"),
            1: (0, None, "attention"),
            2: (1, 2048, "attention"),
            3: (2, 1024, "attention"),
            4: (0, 1_048_596, "attention"),
        },
    )
    g = gs.pool_groups(mgr, 1)
    assert (g.fa, g.win, g.window_layers) == (
        0,
        (1, 2),
        (0, 2, 3),
    )  # a drafter's window groups, shared or its own
    assert g.layers[4] == (0, False)  # a window no shorter than max_seq_len is full attention
    assert g.stats() == {0: (100, 40), 1: (20, 5), 2: (8, 8)}
    with pytest.raises(ValueError, match="full-attention layer group 0"):
        gs.pool_groups(mgr, 0)
    mgr._stats_life_cycle_metadata = lambda: {0: (0, None, "attention"), 1: (1, None, "ssm")}
    with pytest.raises(ValueError, match="ssm"):
        gs.pool_groups(mgr, 0)


# ---------------------------------------------------------------------------------------------------------------
# a lazy pool


def test_room_reports_name_both_groups_and_what_the_held_finished_requests_keep(world):
    w = world(slots=64, win_slots=16, win_pages=2)
    a = w.request(
        1, 4, max_new=8, extra_pages=2
    )  # 4 prompt blocks and 2 of its decode's; 2 window pages
    w.receive(a)
    w.step()
    assert w.rooms() and w.rooms()[0] == {
        "total_pages": 64,
        "free_pages": 58,
        "need_pages": 0,
        "held_finished_pages": 0,
        "win_total_pages": 16,
        "win_free_pages": 14,
        "win_need_pages": 0,
        "win_held_finished_pages": 0,
        "held_finished": 0,
    }
    assert not w.terminate(a)
    w.step(int(1.2 / STEP_S))  # nothing moved: the report a second brings
    got = w.rooms()[-1]
    assert (got["held_finished"], got["held_finished_pages"], got["win_held_finished_pages"]) == (
        1,
        6,
        2,
    )
    assert got["free_pages"] == 58 and got["win_free_pages"] == 14  # held: nothing came back
    lazy = w.pool.stats()["lazy"]
    assert (lazy["held_chains"], lazy["held_prompt_pages"], lazy["held_window_pages"]) == (1, 4, 2)
    assert (
        lazy["held_extra_pages"] == {str(FA_PG): 2, str(WIN_PG): 2}
        and lazy["held_window_pages_max"] == 2
    )
    assert w.pool.counts["room_reports"] == len(w.rooms())
    assert w.pool.holds_pages()
    assert w.kvms[0].slots_released == [1] and w.pool.counts["held_index_slots_released"] == 1


def test_a_held_request_s_index_slot_goes_back_and_its_named_pages_are_what_readers_read(world):
    w = world(index_rows=2, readable=True)
    a, b = ended(w, 1, 3), ended(w, 2, 4)
    w.step(
        gs.RELEASE_AFTER_TICKS
    )  # (the second one's gen_end goes out; the slots go once their last resize is past)
    kvm = w.kvms[0]
    assert kvm.slots_released == [1, 2] and not kvm.index_rows  # both rows back while both are held
    named = {int(f["rid"]): f["pages"] for f in w.clients[0].ops("gen_end") if f.get("pages")}
    for req, blocks in ((a, 3), (b, 4)):
        cache = kvm.kv_cache_map[req.py_request_id]
        assert named[req.py_request_id] == {
            str(FA): cache.pages[FA][:blocks]
        }  # its own pages, never the row
    c, d = (
        w.request(3, 2),
        w.request(4, 2),
    )  # the next admissions take the rows the held ones gave back
    assert sorted(kvm.index_rows) == [3, 4]
    w.movers[GEN_MACHINE].release()
    w.movers[GEN_MACHINE].hold = False
    w.until(lambda: not w.pool._held)
    assert (
        not kvm.early and len(kvm._free_rows) == 0 and sorted(kvm.index_rows) == [3, 4]
    )  # no row given twice
    for req in (c, d):
        w.receive(req)


def test_a_refusal_needs_free_plus_missing_and_waiting_for_held_pages_is_counted_until_admitted(
    world,
):
    w = world(slots=64, win_slots=6, win_pages=2)
    for rid in (
        1,
        2,
        3,
    ):  # three ended requests of 2 window pages each: the window pool group is full
        ended(w, rid, 3, max_new=4)
    w.step(int(1.2 / STEP_S))
    assert w.rooms()[-1]["win_free_pages"] == 0 and w.rooms()[-1]["free_pages"] == 52  # FA has room
    waited = 0
    for _ in range(5):  # refused in the window group every step: each one waits for the held pages
        assert w.admit(4, 3, max_new=4) is None
        w.step()
        waited += 1
    room = w.rooms()[-1]
    assert (room["win_need_pages"], room["win_free_pages"]) == (
        2,
        0,
    )  # free 0 + 2 missing: what it needed in all
    assert (
        room["need_pages"] == 0 and room["free_pages"] > 0
    )  # the full-attention group is not short
    assert (
        w.pool.counts["room_short_window_only"] >= 1 and "room_short_fa_only" not in w.pool.counts
    )
    assert (
        w.pool.counts["lazy_admission_held_steps"] == waited
        and "lazy_admission_waits" not in w.pool.counts
    )
    w.movers[
        GEN_MACHINE
    ].release()  # (here their pre-copies land; in pull_lazy the directory pulls them)
    w.movers[GEN_MACHINE].hold = False
    w.until(lambda: not w.pool._held)
    assert w.admit(4, 3, max_new=4) is not None
    w.step()
    assert w.pool.counts["lazy_admission_waits"] == 1
    assert w.pool.stats()["lazy"]["lazy_admission_wait_s"] >= waited * STEP_S
    assert not w.kvms[0].early  # nothing was freed before the pool let it go


def test_a_refusal_the_held_pages_cannot_cover_is_not_a_wait_for_pulls(world):
    w = world(slots=16, win_slots=64, win_pages=2)
    ended(w, 1, 3, max_new=4)  # 4 FA pages held
    assert (
        w.admit(2, 12, max_new=4) is None
    )  # 13 FA pages wanted of 12 free: short by 1, but no more than held
    w.step()
    assert w.pool.counts["lazy_admission_held_steps"] == 1
    w.step()
    assert w.admit(3, 20, max_new=4) is None  # short by 9 of 12 free: the 4 held cannot cover it
    w.step()
    assert (
        w.pool.counts["lazy_admission_held_steps"] == 1
        and w.pool.counts["lazy_admission_waits"] == 1
    )
    w.step(int(1.2 / STEP_S))
    assert (
        max(r["need_pages"] for r in w.rooms()) == 21
    )  # 12 free + 9 missing, in full once, then fading
    assert 0 < w.rooms()[-1]["need_pages"] < 21


def test_held_requests_count_as_coming_back_until_an_admission_waited_past_the_alarm(world):
    w = world(win_slots=2, win_pages=2)
    w.pool.tun = dataclasses.replace(w.pool.tun, hold_alarm_s=1.0)
    ended(w, 1, 3)
    w.step(int(3.0 / STEP_S))  # held 3 s: no alarm, nothing waits for it
    assert w.pool.holds_pages() and "hold_alarms" not in w.pool.counts
    for _ in range(int(1.5 / STEP_S)):  # an admission refused in the window group for 1.5 s
        assert w.admit(2, 3) is None
        w.step()
    assert (
        w.pool.counts["lazy_wait_alarms"] == 1 and not w.pool.holds_pages()
    )  # the stall detector may see it now
    w.step()  # the wait ended (no refusal this step): the held request counts as coming back again
    assert w.pool.holds_pages() and w.pool.counts["lazy_admission_waits"] == 1


def test_with_its_switch_every_window_group_of_a_held_request_goes_back_never_a_full_attention_one(
    world,
):
    w = world(
        partial_release=True, window_release=True, release_window=True, win_pages=2, win_slots=8
    )
    ended(w, 1, 4, extra_pages=1)
    cache = w.kvms[0].kv_cache_map[1]
    assert (
        cache.calls == []
    )  # not in the step it ended: the executor still resizes it once or twice
    w.step(gs.RELEASE_AFTER_TICKS)
    assert cache.calls == [
        (WIN, 0, 5, 2)
    ]  # its window group's pages, after the hold; no full-attention call
    assert not cache.committing  # stopped first (the binding refuses a window release before)
    w.step(int(1.2 / STEP_S))
    room = w.rooms()[-1]
    assert (
        room["win_held_finished_pages"],
        room["win_free_pages"],
        room["held_finished_pages"],
    ) == (0, 8, 5)
    lazy = w.pool.stats()["lazy"]
    assert lazy["window_release"] == {"on": True, "ok": True, "pages": {str(WIN): 2}}
    assert (
        w.pool.counts["window_release_pages"] == 2 and w.pool.counts["window_release_requests"] == 1
    )
    w.movers[GEN_MACHINE].release()
    w.movers[GEN_MACHINE].hold = False
    w.until(
        lambda: 1 not in w.kvms[0].kv_cache_map
    )  # landed: freed as usual, its window pages not twice
    assert sorted(w.kvms[0]._free_win) == list(range(8)) and not w.kvms[0].early
    assert all(group == FA for group, *_ in cache.calls[1:])


@pytest.mark.parametrize("cache", ["refusing", "without"])
def test_a_cache_that_cannot_give_window_pages_back_turns_the_switch_off_once(world, cache):
    w = world(
        partial_release=cache == "refusing", window_release=False, release_window=True, win_pages=2
    )
    for rid in (1, 2):
        ended(w, rid, 3)
    w.step(gs.RELEASE_AFTER_TICKS)
    assert w.pool.counts["window_release_refused"] == 1  # the first try only; logged once
    assert "window_release_pages" not in w.pool.counts
    if cache == "refusing":
        assert all(not c.calls for c in w.kvms[0].kv_cache_map.values())
    w.step(int(1.2 / STEP_S))
    assert w.rooms()[-1]["win_held_finished_pages"] == 4  # held whole, as without the switch
    assert w.pool.stats()["lazy"]["window_release"] == {"on": True, "ok": False, "pages": {}}


def test_without_its_switch_window_pages_stay_held_even_where_the_binding_takes_them(world):
    w = world(partial_release=True, window_release=True, release_window=False, win_pages=2)
    ended(w, 1, 3)
    assert not w.kvms[0].kv_cache_map[1].calls and "window_release_refused" not in w.pool.counts
    w.step(int(1.2 / STEP_S))
    assert w.rooms()[-1]["win_held_finished_pages"] == 2


def test_a_d2h_pool_sends_no_room_and_has_no_lazy_stats():
    w = GenWorld()
    try:
        w.movers[GEN_MACHINE].hold = True
        ended(w, 1, 3)
        w.step(int(1.2 / STEP_S))
        assert (
            w.rooms() == []
            and w.pool.stats()["lazy"] is None
            and w.pool.stats()["writeback"] == "d2h"
        )
        assert (
            w.kvms[0].slots_released == [] and 1 in w.kvms[0].index_rows
        )  # a d2h hold keeps its row
        w.pool.report_deficit(FA_PG, 4, None, free=0)
        w.step()
        assert "lazy_admission_held_steps" not in w.pool.counts
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the V2 scheduler


def headroom_helpers():
    """test_scheduler_v2_gen_headroom.py's mock manager and scheduler (loaded by path)."""
    path = os.path.join(os.path.dirname(HERE), "test_scheduler_v2_gen_headroom.py")
    spec = importlib.util.spec_from_file_location("_gen_headroom_helpers_lazy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("lazy", [True, False])
def test_a_failed_generation_init_allocation_reports_its_missing_pages_in_pull_lazy_only(
    monkeypatch, lazy
):
    """No request holds KV, so the headroom gate admits; the allocation itself fails (held finished chains keep the
    pages): its missing pages per pool group, with the free ones, are a refusal's -- else nothing would ever ask the
    directory for the room it waits for."""
    h = headroom_helpers()
    monkeypatch.setenv(h.ENV, str(h.sv2.GEN_GROWTH_RESERVE_TOKENS))
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    heard = []
    pool = SimpleNamespace(
        lazy=lazy,
        report_deficit=lambda pg, pages, req, free=None: heard.append(
            (pg, pages, req.py_request_id, free)
        ),
        stall_summary=lambda: "kv_pool_gen=held 1 request(s) / 9 prompt pages",
    )
    monkeypatch.setattr(gs, "_ACTIVE", pool)
    mgr, _holding = h.make_manager(100)
    mgr.prepare_disagg_gen_init.side_effect = lambda req: False
    sched = h.make_scheduler(mgr)
    out = sched.schedule_request([h.incoming(9)], set())
    assert h.ids(out.generation_requests) == []
    need = h.FULL_PROMPT + h.SWA_PROMPT  # both life cycles share the one pool group here
    assert heard == ([(0, need - 100, 9, 100)] if lazy else [])
    heard.clear()
    mgr.prepare_disagg_gen_init.side_effect = lambda req: True
    sched.schedule_request([h.incoming(10)], set())
    assert heard == []  # admitted: nothing to report


# ---------------------------------------------------------------------------------------------------------------
# the start


def test_pull_lazy_refuses_to_start_beside_a_separate_draft_kv_cache_manager(monkeypatch):
    """A held request is held in the target KV cache manager only: a separate draft manager's cache of it would keep
    its pages and its IndexMapper slot for as long as it is held, unseen by the room. pull_lazy refuses that loudly at
    the start; d2h and pull, and one manager with the drafter's layers in it, go on (here into the layout read)."""
    import sys
    import types

    def past(manager):
        raise RuntimeError("past the refusal")

    module = types.ModuleType("tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout")
    module.build_kv_cache_layout_v2 = past
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    monkeypatch.setenv("TRTLLM_KV_POOL_DIRECTORY", "/nonexistent/address")
    monkeypatch.delenv("TRTLLM_MOONCAKE_STORE_GEN_RELAY", raising=False)
    target = SimpleNamespace(kv_cache_map={})
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0, world_size=1),
        kv_connector_manager=None,
        kv_cache_manager=target,
        kv_cache_transceiver=SimpleNamespace(_instance_name="g"),
        draft_kv_cache_manager=SimpleNamespace(kv_cache_map={}),
    )
    assert "separate draft KV cache manager" in gs.lazy_refusal(executor)
    for mode, refused in (("pull_lazy", True), ("pull", False), ("d2h", False)):
        monkeypatch.setenv(gs.WRITEBACK_ENV, mode)
        with pytest.raises((ValueError, RuntimeError)) as got:
            gs.create_for_executor(executor)
        assert ("separate draft KV cache manager" in str(got.value)) is refused, (mode, got.value)
    monkeypatch.setenv(gs.WRITEBACK_ENV, "pull_lazy")
    for draft in (
        target,
        None,
    ):  # one manager (the drafter's layers in the target's), or no drafter
        executor.draft_kv_cache_manager = draft
        assert gs.lazy_refusal(executor) is None
        with pytest.raises(RuntimeError, match="past the refusal"):
            gs.create_for_executor(executor)
