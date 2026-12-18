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
"""kv_pool on CPU: the paced pass's bind top-up (arena.numa_bind_topup, CuMemArena.create `bind_topup`, the mover's
TRTLLM_KV_POOL_ARENA_FIT_TOPUP).

In one run NUMA 1 of three nodes came to the plan with ~150 GiB of stale page cache and paced reclaimed none
of it -- under MPOL_PREFERRED_MANY a fault the node is short for takes the other node's page and never reclaims, so
NUMA 1 never reached its watermarks and its kswapd was never woken: 78-81% of its plan. After paced, a side short of
its plan with 8 GiB or more of reclaimable page cache is faulted MPOL_BIND in 1 GiB chunks -- the fault reclaims the
node itself -- each only while MemFree + reclaimable - the chunk stays at max(floor, high watermark), both re-read
before it; a chunk over 2 s gives the side up."""

__extra_import_path__ = ["."]

import contextlib
import re

import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

MIB = 1 << 20
GIB = 1 << 30
U = 4 * MIB  # a chunk of these tests (1 GiB on the cluster)
SEG = 4 * MIB


class Node:
    """A node a bound fault reclaims for: it takes free pages down to `low`, then the page cache it needs (direct
    reclaim; the stand-in asserts the node could meet it -- else the OOM killer). Shmem and Mapped sit in FilePages and
    are never reclaimed."""

    def __init__(self, free, cache, *, low=2 * U, high=3 * U, shmem=0, mapped=0):
        self.free, self.cache, self.shmem, self.mapped = free, cache, shmem, mapped
        self.low, self.high = low, high
        self.policies = []

    def meminfo(self, node):
        return {
            "MemFree": self.free,
            "FilePages": self.cache + self.shmem + self.mapped,
            "Mapped": self.mapped,
            "Shmem": self.shmem,
            "Dirty": 0,
            "Writeback": 0,
        }

    def marks(self, node):
        return {"Normal": {"min": self.low // 2, "low": self.low, "high": self.high, "boost": 0}}

    def bind(self, address, length, node):
        self.policies.append("mbind")
        return True

    def populate(self, view, address, length):
        assert self.policies[-1] in ("mbind", "set_mempolicy"), "a chunk faulted unbound"
        take = min(self.free - self.low, length) if self.free > self.low else 0
        self.free -= take
        need = length - take
        got = min(need, self.cache)
        self.cache -= got
        assert got == need, "a bound fault the node could not meet (the OOM killer)"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def topup(
    node,
    need,
    floor,
    *,
    clock=None,
    populate=None,
    bind=None,
    thread_bind=None,
    kills=None,
    margin=0,
):
    """numa_bind_topup on `node` in chunks of U (the fallback's thread binding a stand-in unless given)."""

    @contextlib.contextmanager
    def fake_thread_bind(n):
        node.policies.append("set_mempolicy")
        yield True

    return ka.numa_bind_topup(
        0,
        need,
        floor=floor,
        chunk=U,
        margin=margin,
        meminfo=node.meminfo,
        marks=node.marks,
        bind=bind or node.bind,
        thread_bind=thread_bind or fake_thread_bind,
        populate=populate or node.populate,
        kills=kills or (lambda: 7),
        clock=clock or Clock(),
    )


def test_the_top_up_reclaims_the_shortfall_bound_and_stops_once_gained():
    """NUMA 1 in small: free 60, stale cache 150, floor 20, the fit short by 100 (units of U). Bound, the faults take
    the free pages and then the cache; the top-up stops once the chunks plus MemFree are 100 above where it started."""
    node = Node(free=60 * U, cache=150 * U)
    r = topup(node, 100 * U, 20 * U)
    assert (
        r["stop"] == "done"
        and not r["gave_up"]
        and r["paths"] == {"mbind": r["chunks"], "set_mempolicy": 0}
    )
    assert (
        r["touched_bytes"] == (100 + 60 - 2) * U and r["chunks"] == 158
    )  # free down to `low`, then 100 of cache
    assert node.cache == 50 * U and set(node.policies) == {"mbind"}
    assert r["memfree_min"] == 2 * U and r["min_mark_bytes"] == U and r["oom_kills"] == 0
    assert r["need_bytes"] == 100 * U and r["reclaimable_before"] == 150 * U


def test_the_top_up_stops_at_its_line_and_never_runs_the_node_into_the_oom_killer():
    """Short by 200 with 50 of cache: chunks only while MemFree + reclaimable - the chunk stays at max(floor, high),
    re-read before each; the numbers at the stop said. Shmem and Mapped are not counted (MPOL_BIND cannot take them)."""
    node = Node(free=60 * U, cache=50 * U, shmem=30 * U, mapped=30 * U)
    r = topup(node, 200 * U, 20 * U)
    assert r["stop"] == "line" and not r["gave_up"]  # the stand-in asserts no fault went unmet
    assert r["touched_bytes"] == (60 + 50 - 20) * U
    assert r["line"] == {"memfree": 2 * U, "line": 20 * U, "reclaimable": 18 * U}
    node = Node(
        free=100 * U, cache=0, low=20 * U, high=30 * U
    )  # the high watermark above the floor: the line
    r = topup(node, 50 * U, 10 * U)
    assert r["stop"] == "line" and r["line"]["line"] == 30 * U and r["touched_bytes"] == 70 * U


def test_a_chunk_over_two_seconds_gives_the_side_up_nothing_preferred_after():
    clock = Clock()
    node = Node(free=30 * U, cache=100 * U)
    calls = {"n": 0}

    def populate(view, address, length):
        calls["n"] += 1
        if calls["n"] == 3:
            clock.t += ka.TOPUP_SLOW_S + 0.5  # direct reclaim struggling
        node.populate(view, address, length)

    r = topup(node, 60 * U, 20 * U, clock=clock, populate=populate)
    assert r["stop"] == "slow" and r["gave_up"] and r["chunks"] == 3 and r["touched_bytes"] == 3 * U
    assert "chunk 3 took 2.50 s, over 2 s" in r["why"] and node.policies == ["mbind"] * 3


def test_where_mbind_is_refused_the_thread_is_bound_and_where_both_are_the_side_is_given_up():
    node = Node(free=60 * U, cache=150 * U)
    r = topup(node, 10 * U, 20 * U, bind=lambda a, n, node_: False)
    assert (
        r["stop"] == "done"
        and r["paths"] == {"mbind": 0, "set_mempolicy": r["chunks"]}
        and r["chunks"] > 0
    )
    assert set(node.policies) == {"set_mempolicy"}

    @contextlib.contextmanager
    def refused(n):
        yield False

    node = Node(free=60 * U, cache=150 * U)
    r = topup(node, 10 * U, 20 * U, bind=lambda a, n, node_: False, thread_bind=refused)
    assert r["stop"] == "refused" and r["gave_up"] and r["touched_bytes"] == 0 and r["chunks"] == 0
    assert (
        "mbind MPOL_BIND refused" in r["why"] and "set_mempolicy MPOL_BIND refused too" in r["why"]
    )


def test_a_failed_fault_gives_the_side_up_and_the_kernel_count_of_oom_kills_is_said():
    node = Node(free=60 * U, cache=150 * U)
    counts = iter([3, 4])

    def populate(view, address, length):
        raise OSError(12, "faulting in: Cannot allocate memory")

    r = topup(node, 10 * U, 20 * U, populate=populate, kills=lambda: next(counts))
    assert (
        r["stop"] == "failed" and r["gave_up"] and r["touched_bytes"] == 0 and r["oom_kills"] == 1
    )
    assert "Cannot allocate memory" in r["why"]


def test_the_top_up_never_touches_more_than_the_shortfall_could_need():
    """A node whose MemFree does not move (its free pages ample, the room short by its blocks of 2 MiB): the top-up
    stops once it touched MemFree at the start + the shortfall, never down to its line."""
    r = ka.numa_bind_topup(
        0,
        10 * U,
        floor=20 * U,
        chunk=U,
        margin=0,
        meminfo=lambda n: {"MemFree": 100 * U, "FilePages": 400 * U},
        marks=lambda n: {},
        bind=lambda a, n, node: True,
        populate=lambda v, a, n: None,
        kills=lambda: None,
        clock=Clock(),
    )
    assert (
        r["stop"] == "done" and r["touched_bytes"] == 10 * U
    )  # MemFree unchanged: the chunks alone are the gain
    shrinking = {"n": 0}

    def meminfo(
        n,
    ):  # MemFree falls with each chunk exactly (no reclaim at all): the gain never comes
        return {"MemFree": 100 * U - shrinking["n"] * U, "FilePages": 400 * U}

    def populate(v, a, n):
        shrinking["n"] += 1

    r = ka.numa_bind_topup(
        0,
        10 * U,
        floor=20 * U,
        chunk=U,
        margin=0,
        meminfo=meminfo,
        marks=lambda n: {},
        bind=lambda a, n, node: True,
        populate=populate,
        kills=lambda: None,
        clock=Clock(),
    )
    assert r["stop"] == "cap" and r["touched_bytes"] == 110 * U and r["oom_kills"] is None


def test_the_text_says_made_plan_the_chunks_the_stop_and_the_floor():
    node = Node(free=60 * U, cache=150 * U)
    run = topup(node, 100 * U, 20 * U)
    run.update(memfree_after=node.free + run["touched_bytes"], floor_ok=True)
    text = ka.bind_topup_text(
        {
            "plan_bytes": 180 * GIB,
            "made_before_bytes": 142 * GIB,
            "made_after_bytes": 180 * GIB,
            "run": run,
        }
    )
    assert text.startswith(
        "made 142.0 of the plan's 180.0 GiB after paced, 180.0 after the top-up; topped up "
    )
    assert "in 158 chunks of 0.0 GiB" in text and "stop done" in text and "at the floor" in text
    assert "oom_kill 0" in text and "given up" not in text
    text = ka.bind_topup_text(
        {
            "plan_bytes": 180 * GIB,
            "made_before_bytes": 142 * GIB,
            "run": dict(
                run, stop="slow", gave_up=True, why="chunk 3 took 2.50 s, over 2 s", floor_ok=False
            ),
        }
    )
    assert (
        "stop slow (given up: chunk 3 took 2.50 s, over 2 s)" in text and "BELOW the floor" in text
    )
    text = ka.bind_topup_text(
        {"plan_bytes": 180 * GIB, "made_before_bytes": 190 * GIB, "skipped": "paced made the plan"}
    )
    assert text == "made 190.0 of the plan's 180.0 GiB after paced; not run (paced made the plan)"


class TopUpDriver(FakeCuMemDriver):
    """The fake driver with a bind top-up: it frees what it was asked (+ what `topup_short` withholds less) on the
    node and takes it from the node's reclaimable page cache."""

    def __init__(self, *, topup_short=0, **kw):
        super().__init__(**kw)
        self.topups = []
        self.topup_short = topup_short

    def bind_topup(self, numa, need, floor):
        self.topups.append((int(numa), int(need), int(floor)))
        gain = int(need) - self.topup_short
        self.node_free_bytes[numa] += gain
        self.reclaimable_bytes[numa] -= gain
        return {
            "node": numa,
            "need_bytes": need,
            "gained_bytes": gain,
            "touched_bytes": need,
            "chunks": 3,
            "chunk_bytes": GIB,
            "paths": {"mbind": 3, "set_mempolicy": 0},
            "stop": "done",
            "gave_up": False,
            "memfree_before": 0,
            "memfree_min": 0,
            "memfree_after": self.node_free_bytes[numa],
            "min_mark_bytes": 0,
            "floor_bytes": floor,
            "floor_ok": True,
            "oom_kills": 0,
            "s": 0.1,
            "reclaimable_before": 0,
            "reclaimable_after": self.reclaimable_bytes[numa],
        }


def make(drv, *, plan=80, topup=True, mode="paced", room="contiguous"):
    floor = 20 * GIB
    return ka.CuMemArena.create(
        "m0",
        {0: plan * SEG, 1: plan * SEG},
        devices_by_numa={0: [0], 1: [2]},
        segment_bytes=SEG,
        driver=drv,
        floor_bytes={0: floor, 1: floor},
        fit=True,
        pass_mode=mode,
        bind_topup=topup,
        fit_room=room,
    )


def short_node_driver(reclaimable1=150 * GIB, **kw):
    """NUMA 0 with its plan's room after paced; NUMA 1 50 segments short of its 80, `reclaimable1` of cache left."""
    drv = TopUpDriver(**kw)
    drv.node_free_bytes = {0: 20 * GIB + 200 * SEG, 1: 20 * GIB + 30 * SEG}
    drv.reclaimable_bytes = {0: 100 * GIB, 1: reclaimable1}
    return drv


def test_the_fit_tops_up_the_short_side_bound_and_asks_its_whole_plan(capsys):
    drv = short_node_driver()
    a = make(drv)
    try:
        assert drv.topups == [(1, 50 * SEG, 20 * GIB)]  # only the short side, for its shortfall
        t = a.bind_topup
        assert t[0]["skipped"] == "paced made the plan" and "run" not in t[0]
        assert t[1]["made_before_bytes"] == 30 * SEG and t[1]["made_after_bytes"] == 80 * SEG
        assert t[1]["plan_bytes"] == 80 * SEG and t[1]["run"]["stop"] == "done"
        nodes = a.fit["nodes"]
        assert (
            nodes[1]["ask_segments"] == 80
            and nodes[1]["bind_topup"] is t[1]
            and a.fit["bind_topup"] == "bind"
        )
        assert a.fit["made_segments"] == {0: 80, 1: 80}
        err = capsys.readouterr().err
        assert (
            "[kv-pool arena] m0: bind top-up on NUMA 1: made 0.1 of the plan's 0.3 GiB after paced, 0.3 after"
            in err
        )
        assert "bind top-up on NUMA 0: made " in err and "not run (paced made the plan)" in err
        assert err.index("bind top-up on NUMA 1") < err.index(
            "arena fit: NUMA 0"
        )  # before the fit reads the rooms
    finally:
        a.close()


def test_no_top_up_under_eight_gib_of_reclaimable_cache_nor_off_nor_without_paced():
    drv = short_node_driver(reclaimable1=8 * GIB - 1)
    a = make(drv)
    try:
        assert (
            drv.topups == []
            and a.bind_topup[1]["skipped"] == "reclaimable page cache 8.0 GiB, under 8.0"
        )
        assert a.fit["nodes"][1]["ask_segments"] == 30  # what paced left, the rest moved to NUMA 0
    finally:
        a.close()
    for kw in ({"topup": False}, {"mode": "bind"}, {"mode": "prefer"}, {"room": "available"}):
        drv = short_node_driver()
        a = make(drv, **kw)
        try:
            assert drv.topups == [] and a.bind_topup == {} and a.fit["bind_topup"] == "off", kw
        finally:
            a.close()


def test_a_top_up_that_falls_short_leaves_the_fit_to_move_the_rest():
    drv = short_node_driver(topup_short=20 * SEG)
    a = make(drv)
    try:
        assert (
            a.bind_topup[1]["made_after_bytes"] == 60 * SEG
            and a.fit["nodes"][1]["ask_segments"] == 60
        )
        assert a.fit["nodes"][0]["ask_segments"] == 100 and a.fit["unplaced_segments"] == 0
    finally:
        a.close()


def test_the_mover_reads_the_switch_says_it_on_its_effective_line_and_the_parity_line_says_each_side(
    monkeypatch,
):
    for k in (km.ARENA_FIT_ENV, km.ARENA_FIT_PASS_MODE_ENV, km.ARENA_FIT_TOPUP_ENV):
        monkeypatch.delenv(k, raising=False)
    assert "bind_topup" not in km.arena_fit_settings({"fit": True}, [0])  # no paced: as before
    assert (
        km.arena_fit_settings({"fit": True, "fit_pass_mode": "paced"}, [0])["bind_topup"] is True
    )  # on with paced
    off = {"fit": True, "fit_pass_mode": "paced", "fit_topup": False}
    assert km.arena_fit_settings(off, [0])["bind_topup"] is False
    monkeypatch.setenv(km.ARENA_FIT_TOPUP_ENV, "0")
    assert (
        km.arena_fit_settings({"fit": True, "fit_pass_mode": "paced"}, [0])["bind_topup"] is False
    )
    eff = lambda plan: km.effective_text(plan)  # noqa: E731
    assert '"arena_fit_topup": "off"' in eff({"fit": True, "fit_pass_mode": "paced"})
    monkeypatch.setenv(km.ARENA_FIT_TOPUP_ENV, "1")
    assert '"arena_fit_topup": "bind"' in eff({"fit": True, "fit_pass_mode": "paced"})
    monkeypatch.delenv(km.ARENA_FIT_TOPUP_ENV)
    monkeypatch.setenv(km.ARENA_FIT_ENV, "1")
    monkeypatch.setenv(km.ARENA_FIT_PASS_MODE_ENV, "paced")
    assert '"arena_fit_topup": "bind"' in eff(
        {"growth_gib": 35}
    )  # the gate's way: the environment's
    assert '"arena_fit_topup": "off"' in eff(None)  # no numa_plan: no fit
    monkeypatch.setenv(km.ARENA_FIT_PASS_MODE_ENV, "bind")
    assert '"arena_fit_topup": "off"' in eff({"growth_gib": 35})
    fit = km.arena_fit_settings({"fit": True, "fit_pass_mode": "paced"}, [0])
    assert ", reclaim pass paced, bind top-up after it" in km.plan_start_text([0], fit)
    drv = short_node_driver()
    a = make(drv)
    try:
        text = km.plan_parity_text(a.fit, SEG, 0.6, None)
        assert (
            "; bind top-up: NUMA 0 made 0 / plan 0 GiB, made " in text
            and "not run (paced made the plan)" in text
        )
        assert (
            "NUMA 1 made 0 / plan 0 GiB, made 0.1 of the plan's 0.3 GiB after paced, 0.3 after the top-up"
            in text
        )
        assert "stop done" in text and "oom_kill 0" in text
    finally:
        a.close()
    drv = short_node_driver()
    a = make(drv, topup=False)
    try:
        assert "bind top-up" not in km.plan_parity_text(a.fit, SEG, 0.6, None)
    finally:
        a.close()


def test_for_real_both_bind_paths_fault_their_chunks_on_node_0():
    """Once with the kernel: mbind(MPOL_BIND) on each chunk, then the fallback -- mbind refused, the thread bound by
    set_mempolicy(MPOL_BIND) while it faults, its policy back to the default after (MADV_POPULATE_WRITE both)."""
    info = {"MemFree": 64 * MIB, "FilePages": 64 * MIB}
    r = ka.numa_bind_topup(
        0,
        8 * MIB,
        floor=0,
        chunk=4 * MIB,
        margin=0,
        meminfo=lambda n: dict(info),
        marks=lambda n: {},
    )
    assert (
        r["stop"] == "done"
        and r["paths"] == {"mbind": 2, "set_mempolicy": 0}
        and r["touched_bytes"] == 8 * MIB
    )
    assert isinstance(r["oom_kills"], int) or r["oom_kills"] is None
    r = ka.numa_bind_topup(
        0,
        8 * MIB,
        floor=0,
        chunk=4 * MIB,
        margin=0,
        meminfo=lambda n: dict(info),
        marks=lambda n: {},
        bind=lambda a, n, node: False,
    )
    assert (
        r["stop"] == "done"
        and r["paths"] == {"mbind": 0, "set_mempolicy": 2}
        and r["touched_bytes"] == 8 * MIB
    )
    with ka.bound_thread(
        0
    ) as ok:  # the thread's policy was restored: binding it again works, and again after
        assert ok
    big = bytearray(8 * MIB)  # (an allocation after it: no policy left over to trip it)
    assert len(big) == 8 * MIB


#: The per-side line as a readout parses it (handed to the gate's prep with this test as its contract).
TOPUP_LINE = re.compile(
    r"^\[kv-pool arena\] (?P<machine>\S+): bind top-up on NUMA (?P<numa>\d+): made (?P<made_before>\S+) of the "
    r"plan's (?P<plan>\S+) GiB after paced(?:, (?P<made_after>\S+) after the top-up)?; (?:not run \((?P<skipped>.*)\)"
    r"|topped up (?P<gained>\S+) GiB \(asked (?P<asked>\S+)\) in (?P<chunks>\d+) chunks of (?P<chunk>\S+) GiB, "
    r"(?P<touched>\S+) GiB faulted bound \(mbind (?P<mbind>\d+), set_mempolicy (?P<set_mempolicy>\d+)\) in "
    r"(?P<s>\S+) s, stop (?P<stop>\w+)(?: \(given up: (?P<why>.*?)\))?(?: \(MemFree \S+ \+ reclaimable \S+ GiB "
    r"against the line (?P<line>\S+) GiB\))?; MemFree (?P<memfree_before>\S+) -> least (?P<memfree_min>\S+) \(min "
    r"watermark (?P<min_mark>\S+)\) -> (?P<memfree_after>\S+) GiB, (?P<floor_ok>at|BELOW) the floor (?P<floor>\S+); "
    r"reclaimable (?P<reclaimable_before>\S+) -> (?P<reclaimable_after>\S+) GiB; oom_kill (?P<oom_kill>\d+|\?))$"
)


def test_the_per_side_line_parses_with_the_readout_regex(capsys):
    drv = short_node_driver()
    a = make(drv)
    a.close()
    lines = [x for x in capsys.readouterr().err.splitlines() if " bind top-up on NUMA " in x]
    got = [TOPUP_LINE.match(x) for x in lines]
    assert len(got) == 2 and all(got), lines
    assert got[0]["skipped"] == "paced made the plan" and got[0]["stop"] is None
    m = got[1]
    assert (m["numa"], m["made_before"], m["plan"], m["made_after"], m["chunks"], m["mbind"]) == (
        "1",
        "0.1",
        "0.3",
        "0.3",
        "3",
        "3",
    )
    assert (
        m["stop"] == "done" and m["why"] is None and m["floor_ok"] == "at" and m["oom_kill"] == "0"
    )
    node = Node(free=30 * U, cache=100 * U)
    clock = Clock()

    def populate(view, address, length):
        clock.t += ka.TOPUP_SLOW_S + 0.5
        node.populate(view, address, length)

    run = topup(
        node, 60 * U, 40 * U, clock=clock, populate=populate
    )  # (left at 29 of MemFree: below this floor)
    text = "[kv-pool arena] m0: bind top-up on NUMA 1: " + ka.bind_topup_text(
        {
            "plan_bytes": 180 * GIB,
            "made_before_bytes": 142 * GIB,
            "made_after_bytes": 143 * GIB,
            "run": run,
        }
    )
    m = TOPUP_LINE.match(text)
    assert (
        m
        and m["stop"] == "slow"
        and m["why"] == "chunk 1 took 2.50 s, over 2 s"
        and m["floor_ok"] == "BELOW"
    )
    line = topup(Node(free=60 * U, cache=50 * U), 200 * U, 20 * U)
    m = TOPUP_LINE.match(
        "[kv-pool arena] m0: bind top-up on NUMA 0: "
        + ka.bind_topup_text(
            {"plan_bytes": GIB, "made_before_bytes": 0, "made_after_bytes": 0, "run": line}
        )
    )
    assert m and m["stop"] == "line" and m["line"] == "0.1" and m["oom_kill"] == "0"
