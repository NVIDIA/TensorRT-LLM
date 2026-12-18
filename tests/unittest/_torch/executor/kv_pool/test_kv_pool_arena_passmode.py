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
"""kv_pool on CPU: the fit pass's modes (TRTLLM_KV_POOL_ARENA_FIT_PASS_MODE, unset: as before) and the build series.

In one run, under MPOL_PREFERRED_MANY a fault below its node's min watermark takes the other node's page and never
reclaims (mm/mempolicy.c alloc_pages_preferred_many), so the short node's page cache went only as fast as kswapd
(7-8 GiB/s against the pass's 25-30) and 45-67 GiB of it stayed. "bind" faults with MPOL_BIND, so the fault reclaims
the node itself -- as Mooncake's donor and other host pools do -- while the node's MemFree plus what MPOL_BIND can
take back (FilePages less Shmem, Mapped, Dirty, Writeback) stays at max(floor, high watermark) above the chunk, both
re-read before each chunk; a chunk slower than BIND_SLOW_S ends the binding. "paced" prefers, each chunk waiting for
kswapd near the low watermark. fit_room "memfree" asks MemFree less the floor alone, 2 MiB blocks not counted."""

__extra_import_path__ = ["."]

import json

import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

MIB = 1 << 20
U = 4 * MIB
SEG = 4 * MIB


class Node:
    """A node the kernel reclaims for: a bound fault takes free pages, then reclaims page cache down to `low`
    (direct reclaim); a preferred one below `low` lands on the other node (`spilled`); `kswapd` frees cache at each
    poll of a paced wait. Shmem and Mapped sit in FilePages and are never reclaimed."""

    def __init__(self, free, cache, *, low=2 * U, high=3 * U, shmem=0, mapped=0, kswapd=0):
        self.free, self.cache, self.shmem, self.mapped = free, cache, shmem, mapped
        self.low, self.high, self.kswapd = low, high, kswapd
        self.spilled = 0
        self.policies = []
        self.lowest = free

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
        self.policies.append("bind")
        return True

    def prefer(self, address, length, node):
        self.policies.append("prefer")
        return True

    def populate(self, view, address, length):
        if self.policies[-1] == "bind":  # direct reclaim: the fault takes the cache it needs
            take = min(self.free - self.low, length) if self.free > self.low else 0
            self.free -= take
            need = length - take
            got = min(need, self.cache)
            self.cache -= got
            assert got == need, "a bound fault the node could not meet (the OOM killer)"
        else:  # preferred: down to `low`, the rest elsewhere
            take = max(0, min(self.free - self.low, length))
            self.free -= take
            self.spilled += length - take
        self.lowest = min(self.lowest, self.free)

    def poll(self, _s):  # a paced wait's sleep: kswapd frees some cache
        give = min(self.kswapd, self.cache)
        self.cache -= give
        self.free += give


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run(node, target, floor, mode, *, clock=None, sleep=None, populate=None):
    clock = clock or Clock()
    return ka.numa_reclaim(
        0,
        target,
        margin=0,
        chunk=U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=node.bind,
        populate=populate or node.populate,
        compact=lambda n: {"skipped": "test"},
        thp=lambda: {"compacts": False},
        floor=floor,
        mode=mode,
        marks=node.marks,
        prefer_bind=node.prefer,
        landed=lambda a, n: {0: 1},
        clock=clock,
        sleep=sleep or (lambda s: setattr(clock, "t", clock.t + s)),
    )


def test_bind_reclaims_the_nodes_cache_itself_and_stops_at_its_line():
    """A run's NUMA 0 in small: free 264, cache 120, floor 20 (units of U). Bound, the pass takes the free
    pages and then the cache, never another node's; it stops where MemFree + reclaimable - the chunk would fall
    below max(floor, high), the numbers said."""
    node = Node(free=264 * U, cache=120 * U)
    p = run(node, 400 * U, 20 * U, "bind")
    r = p["reclaim"]
    assert r["mode"] == "bind" and r["stop"] == "line" and node.spilled == 0
    assert r["touched_bytes"] == (264 + 120 - 20) * U and (node.free, node.cache) == (2 * U, 18 * U)
    assert r["line"] == {"memfree": 2 * U, "line": 20 * U, "reclaimable": 18 * U}
    assert set(node.policies) == {"bind"} and p["mode"] == "bind"


def test_bind_counts_neither_shmem_nor_mapped_pages_in_its_line():
    """Shmem (tmpfs, no swap) and Mapped (an engine's weights) sit in FilePages and MPOL_BIND cannot take them back:
    counted, the line would run the fault into the OOM killer. They are not."""
    node = Node(free=100 * U, cache=40 * U, shmem=30 * U, mapped=30 * U)
    r = run(node, 400 * U, 20 * U, "bind")["reclaim"]
    assert (
        r["touched_bytes"] == (100 + 40 - 20) * U and r["stop"] == "line"
    )  # the stand-in asserts no OOM


def test_bind_takes_the_high_watermark_when_it_is_above_the_floor():
    node = Node(free=100 * U, cache=0, low=20 * U, high=30 * U)
    r = run(node, 400 * U, 10 * U, "bind")["reclaim"]
    assert r["touched_bytes"] == 70 * U and r["line"]["line"] == 30 * U


def test_a_slow_bound_chunk_ends_the_binding_and_the_rest_is_preferred():
    clock = Clock()
    node = Node(free=30 * U, cache=100 * U)
    calls = {"n": 0}

    def populate(view, address, length):
        calls["n"] += 1
        if calls["n"] == 3:
            clock.t += ka.BIND_SLOW_S + 0.5  # direct reclaim struggling
        node.populate(view, address, length)

    r = run(node, 40 * U, 20 * U, "bind", clock=clock, populate=populate)["reclaim"]
    assert r["stop"] == "slow" and r["slow_after_bytes"] == 3 * U and r["touched_bytes"] == 40 * U
    assert node.policies == ["bind"] * 3 + ["prefer"] * 37


def test_paced_waits_for_kswapd_near_the_low_watermark_and_lands_home(monkeypatch):
    """Preferred without pacing, the pass outruns kswapd and lands elsewhere; paced, each chunk near the low
    watermark waits while kswapd gives cache back, and nothing lands elsewhere."""
    monkeypatch.setattr(ka, "PACE_MARGIN_BYTES", U)
    node = Node(free=40 * U, cache=100 * U, low=4 * U)
    r = run(node, 120 * U, 20 * U, "prefer")["reclaim"]
    assert r["mode"] == "prefer" and node.spilled > 0
    node = Node(free=40 * U, cache=100 * U, low=4 * U, kswapd=U // 4)
    clock = Clock()

    def sleep(s):
        clock.t += s
        node.poll(s)

    r = run(node, 120 * U, 20 * U, "paced", clock=clock, sleep=sleep)["reclaim"]
    w = r["waits"]
    assert node.spilled == 0 and r["touched_bytes"] == 120 * U and w["chunks"] > 0 and w["s"] > 0
    assert not w["gave_up"] and w["stalls"] == 0
    assert set(node.policies) == {"prefer"}  # never bound


def test_paced_stops_waiting_on_a_node_that_gives_nothing_back_and_gives_up_in_the_end(monkeypatch):
    monkeypatch.setattr(ka, "PACE_MARGIN_BYTES", U)
    node = Node(free=40 * U, cache=100 * U, low=4 * U, kswapd=0)  # kswapd frees nothing
    clock = Clock()
    r = run(node, 50 * U, 20 * U, "paced", clock=clock)["reclaim"]
    w = r["waits"]
    assert (
        w["stalls"] == w["chunks"] > 0 and r["touched_bytes"] == 50 * U
    )  # went on after each stall
    monkeypatch.setattr(ka, "PACE_MAX_S", 2.5)
    monkeypatch.setattr(ka, "PACE_STALL_S", 100.0)
    node = Node(free=40 * U, cache=100 * U, low=4 * U, kswapd=0)
    r = run(node, 60 * U, 20 * U, "paced", clock=Clock())["reclaim"]
    assert r["waits"]["gave_up"] and r["waits"]["s"] <= 2.6


def test_the_pass_says_its_mode_stop_and_waits():
    node = Node(free=264 * U, cache=120 * U)
    text = ka.passes_text([run(node, 400 * U, 20 * U, "bind")])
    assert ", mode bind, stop line (MemFree " in text and "against the line" in text
    node = Node(free=40 * U, cache=100 * U, low=4 * U)
    text = ka.passes_text([run(node, 60 * U, 20 * U, "paced", clock=Clock())])
    assert ", mode paced (waited before " in text and "stalls" in text
    text = ka.passes_text([run(Node(free=264 * U, cache=120 * U), 400 * U, 20 * U, None)])
    assert "mode" not in text  # unset: the line as before


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="pass mode"):
        ka._fault_pass(
            0,
            U,
            chunk=U,
            safety=U,
            meminfo=lambda n: {"MemFree": 100 * U},
            bind=lambda *a: True,
            populate=lambda *a: None,
            hugepage=False,
            floor=0,
            mode="drop",
        )
    with pytest.raises(ka.ArenaError, match="pass_mode"):
        ka.CuMemArena.create(
            "m0",
            {0: SEG},
            devices_by_numa={0: [0]},
            segment_bytes=SEG,
            driver=FakeCuMemDriver(),
            floor_bytes={0: 0},
            fit=True,
            pass_mode="drop",
        )


def test_the_fit_hands_its_passes_the_mode_only_when_asked():
    drv = FakeCuMemDriver()
    a = ka.CuMemArena.create(
        "m0",
        {0: 2 * SEG, 1: 2 * SEG},
        devices_by_numa={0: [0], 1: [2]},
        segment_bytes=SEG,
        driver=drv,
        floor_bytes={0: 0, 1: 0},
        fit=True,
        pass_mode="bind",
    )
    try:
        assert drv.reclaim_modes == ["bind", "bind"] and drv.reclaim_prefer == [False, False]
    finally:
        a.close()
    drv = FakeCuMemDriver()
    a = ka.CuMemArena.create(
        "m0",
        {0: 2 * SEG},
        devices_by_numa={0: [0]},
        segment_bytes=SEG,
        driver=drv,
        floor_bytes={0: 0},
        fit=True,
        pass_prefer=True,
    )
    try:
        assert drv.reclaim_modes == [None] and drv.reclaim_prefer == [True]  # as before
    finally:
        a.close()


def test_the_memfree_room_asks_memfree_less_the_floor_its_small_blocks_counted():
    """A node with 100 segments of MemFree beyond its floor but 40 in blocks of 2 MiB and more: "contiguous" asks
    40 (less the slack), "memfree" the whole plan."""
    asks = {}
    for room in ("contiguous", "memfree"):
        drv = FakeCuMemDriver()
        floor = 8 * SEG
        drv.node_free_bytes = {0: floor + 100 * SEG}
        drv.contiguous_bytes = {0: 40 * SEG + ka.FIT_SLACK_BYTES}
        a = ka.CuMemArena.create(
            "m0",
            {0: 80 * SEG},
            devices_by_numa={0: [0]},
            segment_bytes=SEG,
            driver=drv,
            floor_bytes={0: floor},
            fit=True,
            fit_room=room,
        )
        try:
            asks[room] = a.fit["nodes"][0]["ask_segments"]
            assert len(drv.reclaims) == 1  # both run the pass
        finally:
            a.close()
    assert asks == {"contiguous": 40, "memfree": 80}


def test_the_mode_and_the_memfree_room_are_read_from_the_plan_or_the_environment(monkeypatch):
    monkeypatch.delenv(km.ARENA_FIT_PASS_MODE_ENV, raising=False)
    monkeypatch.delenv(km.ARENA_FIT_ROOM_ENV, raising=False)
    assert "fit_pass_mode" not in km.arena_fit_settings(
        {"fit": True}, [0]
    )  # unset: the settings as before
    monkeypatch.setenv(km.ARENA_FIT_PASS_MODE_ENV, "bind")
    assert km.arena_fit_settings({"fit": True}, [0])["fit_pass_mode"] == "bind"
    assert (
        km.arena_fit_settings({"fit": True, "fit_pass_mode": "paced"}, [0])["fit_pass_mode"]
        == "paced"
    )
    with pytest.raises(km.MoverError, match="fit_pass_mode"):
        km.arena_fit_settings({"fit": True, "fit_pass_mode": "drop"}, [0])
    monkeypatch.setenv(km.ARENA_FIT_ROOM_ENV, "memfree")
    fit = km.arena_fit_settings({"fit": True}, [0])
    assert fit["fit_room"] == "memfree"
    text = km.plan_start_text([0], fit)
    assert (
        "fit room memfree" in text
        and ", reclaim pass bind" in text
        and "preferred (page cache" not in text
    )


class Reader:
    def __init__(self):
        self.n = 0

    def meminfo(self, node):
        self.n += 1
        return {
            "MemFree": (30 - self.n) * U if node == 0 else 100 * U,
            "FilePages": (50 - self.n) * U,
        }


def test_the_build_series_samples_each_node_and_sums_them_up(tmp_path):
    path = tmp_path / "series.jsonl"
    r = Reader()
    s = km.BuildSeries(
        str(path),
        [0, 1],
        every_s=0.01,
        meminfo=r.meminfo,
        buddy=lambda n: {"free_2m_bytes": U},
        marks=lambda n: {"Normal": {"min": 1, "low": 2, "high": 3, "boost": 0}},
        kswapd=lambda: {0: 1.0 + r.n, 1: 2.0},
        vmstat=lambda: {"allocstall": r.n, "oom_kill": 0},
    )
    s.start()
    import time

    time.sleep(0.1)
    text = s.stop(floors={0: 25 * U, 1: 25 * U})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) >= 3 and set(rows[0]["nodes"]) == {"0", "1"}
    assert rows[0]["nodes"]["0"]["free_2m"] == U and rows[0]["nodes"]["0"]["high"] == 3
    assert (
        text.startswith(f"build series: {len(rows)} samples over ")
        and "NUMA 0 MemFree least" in text
    )
    assert "samples below the floor 100.0 GiB" not in text and "below the floor" in text
    assert "kswapd" in text and '"allocstall": ' in text


def test_the_kernel_facts_name_what_decides_the_reclaim():
    f = km.kernel_facts()
    assert {
        "release",
        "page_bytes",
        "zone_reclaim_mode",
        "min_free_kbytes",
        "watermark_boost_factor",
        "lru_gen",
        "thp",
    } <= set(f)
    assert isinstance(km.kswapd_cpu_s(), dict)


def test_for_real_a_bound_pass_faults_its_chunks_on_the_node():
    """Once with the kernel: MPOL_BIND chunks on NUMA node 0, faulted (MADV_POPULATE_WRITE), sampled there."""
    r = ka._fault_pass(
        0,
        16 * MIB,
        chunk=4 * MIB,
        safety=0,
        meminfo=ka.node_meminfo,
        bind=ka.numa_bind,
        populate=ka._populate,
        hugepage=False,
        floor=0,
        mode="bind",
        prefer_bind=lambda a, n, node: bool(ka.numa_prefer_range(a, n, node)),
    )
    assert r["touched_bytes"] == 16 * MIB and r["stop"] == "done" and "skipped" not in r
    assert (
        set(r["landed"]) <= {0} or not r["landed"]
    )  # (move_pages may be refused in a container: {})


def test_the_mover_samples_its_build_and_says_the_kernel_facts(monkeypatch, capsys, tmp_path):
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: 40 * SEG, 1: 40 * SEG}
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv)
    rule = km.host_lend_rule()
    sock = rule.SocketSnapshot
    big = rule.NodeSnapshot(
        744.8,
        [sock("node0", 190.0, 200.0, 0.0, 0.0, 1.0), sock("node1", 389.0, 10.0, 0.0, 0.0, 1.0)],
    )
    real = km.plan_numa_bytes
    monkeypatch.setattr(
        km,
        "plan_numa_bytes",
        lambda numa_plan, seg, **kw: (
            {0: 4 * SEG, 1: 4 * SEG},
            real(numa_plan, 4 << 30, snapshot=big, rule=rule)[1],
        ),
    )
    monkeypatch.setenv(km.ARENA_FIT_ENV, "1")
    monkeypatch.setenv(km.ARENA_FLOOR_GIB_ENV, "0")
    monkeypatch.setenv(km.ARENA_FIT_PASS_MODE_ENV, "bind")
    monkeypatch.setenv(km.BUILD_SERIES_ENV, str(tmp_path / "series.jsonl"))
    cfg = {
        "machine": "m0",
        "arena": "cumem",
        "segment_bytes": SEG,
        "devices_by_numa": {"0": [0, 1], "1": [2, 3]},
        "numa_plan": {
            "growth_gib": 35,
            "floor_gib": 25,
            "cap_gib": 834,
            "basis": "free_clean_file",
        },
    }
    a, _report = km._arena_from_config(cfg, "m0")
    try:
        err = capsys.readouterr().err
        assert drv.reclaim_modes == ["bind", "bind"]
        facts = next(x for x in err.splitlines() if "kernel facts: " in x)
        assert '"zone_reclaim_mode"' in facts and '"release"' in facts and '"lru_gen"' in facts
        assert err.index("kernel facts: ") < err.index("plan start:") < err.index("build series: ")
        assert ", reclaim pass bind" in err
        rows = (tmp_path / "series.jsonl").read_text().splitlines()
        assert rows and set(json.loads(rows[0])["nodes"]) == {"0", "1"}
    finally:
        a.close()
    monkeypatch.delenv(km.BUILD_SERIES_ENV)  # off: neither line
    monkeypatch.delenv(km.ARENA_FIT_PASS_MODE_ENV)
    drv2 = FakeCuMemDriver()
    drv2.node_free_bytes = {0: 40 * SEG, 1: 40 * SEG}
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv2)
    a, _ = km._arena_from_config(cfg, "m0")
    try:
        err = capsys.readouterr().err
        assert (
            "kernel facts" not in err
            and "build series" not in err
            and "reclaim pass bind" not in err
        )
        assert drv2.reclaim_modes == [None, None]
    finally:
        a.close()


def test_the_node_limit_plan_drops_the_sockets_limit_on_an_unbalanced_node(monkeypatch):
    """A run's node at its plan: free + clean file 387.2 / 407.7 GiB, high watermarks 12.5 / 12.3, growth 2, floor
    41, cap 760. By the sockets' limit (2 x the smaller room) 733 GiB; by the node's limit 751. Off: as before."""
    rule = km.host_lend_rule()
    sock = rule.SocketSnapshot
    snap = rule.NodeSnapshot(
        751.2,
        [sock("node0", 264.5, 122.7, 0.0, 0.0, 12.5), sock("node1", 405.9, 1.8, 0.0, 0.0, 12.3)],
    )
    plan = {"growth_gib": 2, "floor_gib": 41, "cap_gib": 760, "basis": "free_clean_file"}
    monkeypatch.delenv(km.PLAN_NODE_LIMIT_ENV, raising=False)
    nb, report = km.plan_numa_bytes(plan, 4 << 30, snapshot=snap, rule=rule)
    assert (
        report["lend_gib"] == 733
        and report["binding"] == "socket"
        and "node_limit_plan" not in report
    )
    nb, report = km.plan_numa_bytes(
        dict(plan, node_limit_plan=True), 4 << 30, snapshot=snap, rule=rule
    )
    assert (
        report["lend_gib"] == 751
        and report["node_limit_plan"]
        and report["binding"].startswith("node+cap")
    )
    assert nb == {
        0: 372 << 30,
        1: 372 << 30,
    }  # (whole 4 GiB segments a node); the fit moves what NUMA 0 cannot take
    monkeypatch.setenv(km.PLAN_NODE_LIMIT_ENV, "1")
    assert (
        km.plan_numa_bytes(dict(plan, cap_gib=740), 4 << 30, snapshot=snap, rule=rule)[1][
            "lend_gib"
        ]
        == 740
    )
