"""kv_pool on CPU: the arena fitted to each NUMA node's room (TRTLLM_KV_POOL_ARENA_FIT, CuMemArena.create `fit`), the
fix chosen. There, NUMA 0's page cache, reclaimed by the start-up pass, left 32-34
GiB free with 1.3-4.4 GiB of it in blocks of 2 MiB and more; its cuMemCreate(HOST_NUMA) ran out at 352 of 356-368 GiB
and the pass after that out-of-memory faulted the node until the OOM killer took its engines, while NUMA 1 had 25-40 GiB
to spare. With the fit: every node's one reclaim pass (its faults stopping at the node's MemFree floor) and one
compaction before the first create; the plan fitted to each node's free memory in blocks of 2 MiB and more and its
MemFree less its floor, what a node lacks asked of the others; once creates start no pass at all -- an out-of-memory
shrinks its node ("arena shrink") and its missing segments are made on the other node; the MemFree floor checked
before and after every segment. Covered: fit_to_contiguous's arithmetic, a fragmented node failing halfway (no fault
after the out-of-memory, the node shrunk, the other node making up the total) and the ablation (the old pass after an
out-of-memory, caught by the same check), the last node failing (the earlier one topped up without a pass), the floor
before / after a segment, the floored fault pass stopping at the floor where the page cache gives way only in part
(and the unfloored one going below it), the watermarks read from /proc/zoneinfo, the mover's switches and its "plan
start" / "plan parity" lines."""

__extra_import_path__ = ["."]

import json
import re

import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

MIB = 1 << 20
GIB = 1 << 30
SEG = 4 * MIB
FLOOR = 8 * SEG
SLACK = ka.FIT_SLACK_BYTES

#: the readout's patterns for the smoke (--plan-re / --shrink-re / the parity line)
PLAN_RE = re.compile(r"\[kv-pool mover\] (\S+): plan start: at (\d+\.\d+);")
SHRINK_RE = re.compile(
    r"\[kv-pool arena\] (\S+): arena shrink: NUMA (\d+) made (\d+) of (\d+) segments"
)
PARITY_RE = re.compile(
    r"\[kv-pool mover\] (\S+): plan parity: lend (\d+) GiB after the fit \(made (\d+) GiB"
)


# ------------------------------------------------------------------------------------------------ fit_to_contiguous


def test_the_plan_is_fitted_to_each_nodes_contiguous_room_and_what_one_lacks_goes_to_the_other():
    """Measured (GiB, 4 GiB segments): the plan 90 + 90 segments; NUMA 0 after its floored pass 200 free with 150 in
    blocks of 2 MiB and more, NUMA 1 399 free with 395 of them; floors 20."""
    g = GIB
    fit = ka.fit_to_contiguous(
        {0: 90, 1: 90},
        4 * g,
        {0: 20 * g, 1: 20 * g},
        {
            0: {"memfree": 200 * g, "contiguous": 150 * g},
            1: {"memfree": 399 * g, "contiguous": 395 * g},
        },
    )
    n0, n1 = fit["nodes"][0], fit["nodes"][1]
    assert (n0["room_segments"], n0["ask_segments"], n0["moved_out_segments"]) == (
        37,
        37,
        53,
    )  # (150 - 2) // 4
    assert (n1["room_segments"], n1["ask_segments"], n1["moved_in_segments"]) == (
        94,
        94,
        4,
    )  # (399 - 20) // 4
    assert fit["planned_segments"] == 180 and fit["unplaced_segments"] == 49
    # room enough on the other node: the total is kept
    fit = ka.fit_to_contiguous(
        {0: 90, 1: 90},
        4 * g,
        {0: 20 * g, 1: 20 * g},
        {
            0: {"memfree": 380 * g, "contiguous": 330 * g},
            1: {"memfree": 420 * g, "contiguous": 418 * g},
        },
    )
    assert [fit["nodes"][n]["ask_segments"] for n in (0, 1)] == [82, 98] and fit[
        "unplaced_segments"
    ] == 0
    # nothing known about a node: its plan as it is
    fit = ka.fit_to_contiguous({0: 5}, SEG, {0: FLOOR}, {0: {"memfree": None, "contiguous": None}})
    assert fit["nodes"][0]["ask_segments"] == 5 and fit["unplaced_segments"] == 0


# ---------------------------------------------------------------------------------------- the fitted arena, made


def fitted(drv, numa_bytes, floors=None, **kw):
    floors = floors or {n: FLOOR for n in numa_bytes}
    return ka.CuMemArena.create(
        "m0",
        numa_bytes,
        devices_by_numa={0: [0], 1: [2]},
        segment_bytes=SEG,
        driver=drv,
        floor_bytes=floors,
        **kw,
    )


def fragmented_driver():
    """Both nodes roomy by MemFree and buddyinfo; NUMA 0's creates run out after 25 (fragmented beyond what the
    buddy counts show)."""
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 100 * SEG, 1: FLOOR + 100 * SEG}
    drv.contiguous_bytes = {0: 40 * SEG + SLACK, 1: 100 * SEG + SLACK}
    drv.host_room_by_numa = {0: 25}
    return drv


def faulted_after_an_out_of_memory(drv) -> bool:
    """Any reclaim pass (a fault-in) after the first create, or a pass for the contiguous shortfall: the check."""
    first = next((i for i, c in enumerate(drv.calls) if c[0] == "create"), len(drv.calls))
    return any(c[0] == "reclaim" for c in drv.calls[first:]) or any(drv.reclaim_contiguous)


def test_a_fragmented_node_failing_halfway_is_shrunk_and_the_other_node_makes_up_the_total(capsys):
    drv = fragmented_driver()
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True)
    try:
        assert not faulted_after_an_out_of_memory(drv)  # 1: no fault once creates start
        assert drv.reclaims == [(0, 30 * SEG), (1, 30 * SEG)] and drv.reclaim_floors == [
            FLOOR,
            FLOOR,
        ]
        assert drv.compacts == [0, 1]  # one compaction a node, at the start
        assert a.segments(0) == 25 and a.made[0]["shrunk_segments"] == 5  # 2: the node shrunk
        assert (
            a.made[0]["floor_stop"]["at"] == "out_of_memory"
            and a.made[0]["oom_after_segments"] == 25
        )
        assert (
            a.segments(1) == 35 and a.made[1]["moved_in_segments"] == 5
        )  # 3: the other node made up the total
        assert a.nbytes() == 60 * SEG and a.fit["short_segments"] == 0
        assert a.fit["made_segments"] == {0: 25, 1: 35}
        err = capsys.readouterr().err
        m = SHRINK_RE.search(err)
        assert m and m.groups() == ("m0", "0", "25", "30") and "5 segments moved to NUMA 1" in err
        assert "no further reclaim pass" in err and "one more reclaim pass" not in err
        assert (
            "; the node then: MemFree " in err and ">= 2 MiB free" in err and "boost" in err
        )  # its parts apart
        assert a.made[0]["floor_stop"]["memfree_now_bytes"] == drv.node_free_bytes[0]
        assert len(a.export()["numa"]["1"]) == 35
    finally:
        a.close()
    assert drv.live() == {"handles": 0, "maps": 0, "vas": 0, "device_buffers": 0}


def test_ablation_the_old_pass_after_an_out_of_memory_is_caught():
    """The same node made the old way (one more pass for the rest after the out-of-memory): the check above sees the
    fault-in after the first create, and NUMA 1 makes nothing for NUMA 0."""
    drv = fragmented_driver()
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=False)
    try:
        assert faulted_after_an_out_of_memory(drv)
        assert a.segments(0) == 25 and a.segments(1) == 30 and a.nbytes() == 55 * SEG
    finally:
        a.close()


def test_the_fit_asks_less_of_a_fragmented_node_before_any_create():
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 100 * SEG, 1: FLOOR + 100 * SEG}
    drv.contiguous_bytes = {
        0: 12 * SEG + SLACK,
        1: 100 * SEG + SLACK,
    }  # NUMA 0 fragmented after its pass
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True)
    try:
        f0, f1 = a.fit["nodes"][0], a.fit["nodes"][1]
        assert (
            f0["ask_segments"],
            f0["moved_out_segments"],
            f1["ask_segments"],
            f1["moved_in_segments"],
        ) == (12, 18, 48, 18)
        assert a.segments(0) == 12 and a.segments(1) == 48 and a.made[0]["shrunk_segments"] == 0
        assert a.made[0]["created_share"] == 0.4 and a.made[1]["created_share"] == 1.6
    finally:
        a.close()


def test_the_last_node_failing_tops_the_earlier_one_up_without_a_pass(capsys):
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 100 * SEG, 1: FLOOR + 100 * SEG}
    drv.contiguous_bytes = {0: 100 * SEG + SLACK, 1: 100 * SEG + SLACK}
    drv.host_room_by_numa = {1: 20}
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True)
    try:
        assert not faulted_after_an_out_of_memory(drv) and len(drv.reclaims) == 2
        assert a.segments(1) == 20 and a.segments(0) == 40 and a.fit["short_segments"] == 0
        assert a.made[0]["topped_up"] == {
            "asked_segments": 10,
            "made_segments": 10,
            "floor_stop": None,
        }
        assert "10 segments moved to NUMA [0] (topped up)" in capsys.readouterr().err
        assert len(a.export()["numa"]["0"]) == 40
    finally:
        a.close()


def test_what_no_node_can_take_is_the_arenas_shortfall():
    drv = fragmented_driver()
    drv.node_free_bytes[1] = FLOOR + 32 * SEG  # NUMA 1 has room for 2 more beyond its plan
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True)
    try:
        assert a.segments(0) == 25 and a.segments(1) == 32 and a.fit["short_segments"] == 3
        assert (
            a.made[1]["floor_stop"]["at"] == "before"
        )  # its floor stopped it, then nothing more anywhere
        assert drv.min_node_free[1] >= FLOOR
    finally:
        a.close()


def test_the_fit_says_each_nodes_reclaimable_page_cache_before_and_after_its_pass(capsys):
    drv = FakeCuMemDriver()
    drv.reclaimable_bytes = {0: 5 * GIB}
    a = fitted(drv, {0: 2 * SEG}, fit=True)
    try:
        assert (
            a.fit["nodes"][0]["reclaimable_before_bytes"]
            == a.fit["nodes"][0]["reclaimable_bytes"]
            == 5 * GIB
        )
        assert (
            "reclaimable page cache (FilePages - Mapped - Shmem - Dirty - Writeback) 5.0 -> 5.0 GiB"
            in capsys.readouterr().err
        )
    finally:
        a.close()
    info = {"FilePages": 100, "Mapped": 30, "Shmem": 5, "Dirty": 2, "Writeback": 1}
    assert ka.node_reclaimable(info) == 62 and ka.node_reclaimable({}) is None
    assert ka.node_reclaimable({"FilePages": 3, "Mapped": 9}) == 0


def test_the_thp_compaction_at_the_start_runs_once_a_node_before_the_fit_reads_its_blocks(capsys):
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 100 * SEG, 1: FLOOR + 100 * SEG}
    drv.contiguous_bytes = {0: 12 * SEG + SLACK, 1: 100 * SEG + SLACK}
    drv.thp_frees = {0: 18 * SEG}  # NUMA 0's blocks put back together by the kernel's compaction
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True, thp_compact=True)
    try:
        calls = [c[0] for c in drv.calls if c[0] in ("reclaim", "compact", "thp_compact", "create")]
        first = calls.index("create")
        assert (
            calls[:first].count("thp_compact") == 2 and "thp_compact" not in calls[first:]
        )  # at the start only
        assert [c[3] for c in drv.calls if c[0] == "thp_compact"] == [
            FLOOR,
            FLOOR,
        ]  # each under its floor
        assert (
            a.fit["nodes"][0]["ask_segments"] == 30 and a.segments(0) == 30
        )  # fitted after it: nothing moved
        assert a.fit["nodes"][0]["compaction"]["thp"]["contiguous_after"] == 30 * SEG + SLACK
        assert "THP compaction at the start on NUMA 0:" in capsys.readouterr().err
    finally:
        a.close()
    drv = FakeCuMemDriver()
    a = fitted(drv, {0: 2 * SEG}, fit=True)  # off by default
    try:
        assert not [c for c in drv.calls if c[0] == "thp_compact"]
    finally:
        a.close()


def test_thp_compact_node_says_where_thp_cannot_compact_and_stays_above_the_floor():
    out = ka.thp_compact_node(
        0, 8 * U, 4 * U, thp=lambda: {"compacts": False, "enabled": "never", "defrag": "never"}
    )
    assert "does not compact here" in out["skipped"]
    node = PartialCache(free=20 * U, cache=0, low=0, yields=0)
    out = ka.thp_compact_node(
        0,
        40 * U,
        8 * U,
        meminfo=node.meminfo,
        buddy=lambda n: {"free_2m_bytes": 0},
        bind=lambda a, n, k: True,
        populate=node.populate,
        thp=lambda: {"compacts": True, "pmd_bytes": 0},
    )
    assert out["floor_stop"] and node.lowest >= 8 * U and out["touched_bytes"] <= 12 * U


def test_the_other_node_is_asked_its_whole_room_when_the_shortfall_is_larger():
    """A run's NUMA 1: 365 GiB free, 317.8 GiB of it in blocks of 2 MiB and more, its plan 400: its room is the
    blocks less FIT_SLACK_BYTES in whole 4 GiB segments (78 = 312 GiB) and it is asked all of it -- here with NUMA 0
    short too, so the other node takes its whole room and the rest fits nowhere."""
    g = GIB
    fit = ka.fit_to_contiguous(
        {0: 100, 1: 100},
        4 * g,
        {0: 20 * g, 1: 20 * g},
        {
            0: {"memfree": 260 * g, "contiguous": 150 * g},
            1: {"memfree": 365 * g, "contiguous": int(317.8 * g)},
        },
    )
    n1 = fit["nodes"][1]
    assert n1["room_segments"] == 78 and n1["ask_segments"] == n1["room_segments"]  # its whole room
    fit = ka.fit_to_contiguous(
        {0: 60, 1: 60},
        4 * g,
        {0: 20 * g, 1: 20 * g},
        {
            0: {"memfree": 200 * g, "contiguous": 150 * g},
            1: {"memfree": 400 * g, "contiguous": 398 * g},
        },
    )
    n0, n1 = fit["nodes"][0], fit["nodes"][1]
    assert (
        n0["ask_segments"] == 37 and n1["ask_segments"] == 60 + 23 and fit["unplaced_segments"] == 0
    )
    assert n1["ask_segments"] <= n1["room_segments"]


def test_o5_the_available_room_no_pass_and_the_dynamic_floor_under_boosted_watermarks(capsys):
    """fit_room "available": no reclaim pass; each node's room is its free memory in blocks of
    2 MiB and more plus its reclaimable page cache less the larger of its floor and its zones' high watermarks (boost
    included) plus the margin; the same sum checked before and after every segment, the watermarks read again each
    time (a run's NUMA 0 stopped at the boosted watermarks)."""
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: 10 * SEG, 1: FLOOR + 40 * SEG}
    drv.reclaimable_bytes = {0: 40 * SEG, 1: 0}
    drv.contiguous_bytes = {
        0: SEG,
        1: FLOOR + 40 * SEG,
    }  # NUMA 0 fragmented: its blocks + its cache count
    drv.watermarks = {
        0: {"Normal": {"min": 6 * SEG, "low": 7 * SEG, "high": 8 * SEG, "boost": 5 * SEG}},
        1: {},
    }
    margin = 2 * SEG
    a = fitted(drv, {0: 30 * SEG, 1: 30 * SEG}, fit=True, fit_room="available", wmark_margin=margin)
    try:
        assert drv.reclaims == []  # no pass: the creates make the kernel reclaim
        f0, f1 = a.fit["nodes"][0], a.fit["nodes"][1]
        assert (
            f0["dyn_floor_bytes"] == max(FLOOR, 8 * SEG + margin) == 10 * SEG
        )  # the boosted high + margin
        assert (
            f0["room_segments"] == 1 + 40 - 10 and f0["ask_segments"] == 30
        )  # blocks + cache - dynamic floor
        assert f0["memfree_raw_bytes"] == 10 * SEG  # the line says the node's own MemFree
        assert (
            f1["dyn_floor_bytes"] == FLOOR
            and f1["room_segments"] == 40
            and a.fit["room"] == "available"
        )
        assert a.segments(0) == 30 and a.segments(1) == 30 and a.fit["short_segments"] == 0
    finally:
        a.close()
    # a boost rising while the node is made: the floor read again before the next segment stops it there
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: 40 * SEG}
    drv.reclaimable_bytes = {0: 0}
    drv.watermarks = {0: {"Normal": {"high": 4 * SEG}}}
    calls = {"n": 0}
    orig = drv.node_watermarks

    def rising(numa):
        calls["n"] += 1
        if calls["n"] > 6:  # after a few segments the boost jumps
            return {"Normal": {"high": 30 * SEG}}
        return orig(numa)

    drv.node_watermarks = rising
    a = fitted(drv, {0: 20 * SEG}, fit=True, fit_room="available", wmark_margin=0, floors={0: SEG})
    try:
        stop = a.made[0]["floor_stop"]
        assert stop is not None and stop["floor_bytes"] == 30 * SEG and a.segments(0) < 20
        assert drv.node_free_bytes[0] >= 0
    finally:
        a.close()
    with pytest.raises(ka.ArenaError, match="fit_room"):
        fitted(FakeCuMemDriver(), {0: SEG}, fit=True, fit_room="huge")
    drv = FakeCuMemDriver()  # the floor on the boosted min instead (a static floor of nothing)
    drv.node_free_bytes, drv.reclaimable_bytes = {0: 40 * SEG}, {0: 0}
    drv.watermarks = {0: {"Normal": {"min": 6 * SEG, "low": 7 * SEG, "high": 8 * SEG}}}
    a = fitted(
        drv,
        {0: 40 * SEG},
        fit=True,
        fit_room="available",
        wmark_margin=0,
        wmark="min",
        floors={0: 0},
    )
    try:
        assert a.fit["nodes"][0]["dyn_floor_bytes"] == 6 * SEG and a.segments(0) == 34
    finally:
        a.close()


def test_the_preplan_command_runs_with_the_pin_is_killed_at_its_timeout_and_never_fails_the_plan(
    capsys,
):
    out = km.run_preplan(
        "m0", "sh -c 'echo pin $TRTLLM_KV_POOL_PREPLAN_PIN_GIB; exit 3'", 646.4, 10
    )
    err = capsys.readouterr().err
    assert out["rc"] == 3 and "preplan| pin 646" in err and "preplan: rc 3 in" in err
    out = km.run_preplan("m0", "sleep 30", 1, 0.5)
    assert str(out["rc"]).startswith("timeout") and out["s"] < 10
    out = km.run_preplan("m0", "/no/such/helper --x", 1, 5)
    assert str(out["rc"]).startswith("not run")


def test_fit_needs_every_nodes_floor():
    with pytest.raises(ka.ArenaError, match="fit needs every node's floor"):
        fitted(FakeCuMemDriver(), {0: 2 * SEG, 1: 2 * SEG}, floors={0: FLOOR}, fit=True)


def test_a_refused_compaction_is_said_and_the_creates_go_on(capsys):
    drv = FakeCuMemDriver()
    drv.compact_result = {
        "skipped": "/sys/devices/system/node/node0/compact: Read-only file system"
    }
    a = fitted(drv, {0: 2 * SEG}, fit=True)
    try:
        assert a.segments(0) == 2
        assert "compaction at the start on NUMA 0: not done (" in capsys.readouterr().err
        assert a.fit["nodes"][0]["compaction"]["skipped"].endswith("Read-only file system")
    finally:
        a.close()


# --------------------------------------------------------------------------------------------- the MemFree floor


def test_a_segment_after_which_the_node_is_below_its_floor_is_given_back_at_once():
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 3 * SEG + SEG // 2}
    drv.create_extra = SEG // 4  # something else on the node takes memory with each create
    a = fitted(drv, {0: 6 * SEG})
    try:
        stop = a.made[0]["floor_stop"]
        assert stop["at"] == "after" and stop["given_back"] == 1 and a.segments(0) == 2
        assert drv.node_free_bytes[0] >= FLOOR and len(drv.handles) == 2 and len(drv.maps) == 2
    finally:
        a.close()


def test_without_the_fit_a_floor_stops_a_node_before_it_and_keeps_what_it_has(capsys):
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 5 * SEG + SEG // 2}
    a = fitted(drv, {0: 12 * SEG})  # 5 of 12: below SHRINK_FLOOR, kept all the same
    try:
        stop = a.made[0]["floor_stop"]
        assert a.segments(0) == 5 and (stop["at"], stop["short_bytes"]) == ("before", 7 * SEG)
        assert (
            drv.min_node_free[0] >= FLOOR
            and "stopped at its floor (before)" in capsys.readouterr().err
        )
    finally:
        a.close()


def test_a_floored_top_up_stops_at_the_floor():
    drv = FakeCuMemDriver()
    drv.node_free_bytes = {0: FLOOR + 6 * SEG + SEG // 2}
    a = ka.CuMemArena.create(
        "m0", {0: 2 * SEG}, devices_by_numa={0: [0]}, segment_bytes=SEG, driver=drv
    )
    try:
        up = a.top_up(0, 8, cards=[0], floor=FLOOR)
        assert (
            up["made_bytes"] == 4 * SEG
            and up["floor_stop"]["at"] == "before"
            and drv.min_node_free[0] >= FLOOR
        )
        unfloored = a.top_up(0, 1, cards=[0], reclaim=False)
        assert (
            unfloored["made_bytes"] == SEG
            and unfloored["passes"] == []
            and "floor_stop" not in unfloored
        )
    finally:
        a.close()


class PartialCache:
    """A NUMA node whose page cache gives way only in part, and only once its MemFree falls to the kernel's low
    watermark (as reclaim works): a fault takes free pages; below `low`, up to `yields` of the cache refills them."""

    def __init__(self, free, cache, low, yields):
        self.free, self.cache, self.low, self.yields = free, cache, low, yields
        self.lowest = free

    def meminfo(self, node):
        return {
            "MemFree": self.free,
            "Active(file)": self.cache,
            "Inactive(file)": 0,
            "Dirty": 0,
            "Writeback": 0,
        }

    def populate(self, view, address, length):
        self.free -= length
        if self.free < self.low and self.yields:
            give = min(self.yields, self.low - self.free)
            self.free += give
            self.cache -= give
            self.yields -= give
        self.lowest = min(self.lowest, self.free)


U = 4 * MIB


def partial_pass(node, nbytes, floor):
    return ka.numa_reclaim(
        0,
        nbytes,
        margin=0,
        chunk=U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=lambda a, n, k: True,
        populate=node.populate,
        compact=lambda n: {"skipped": "test"},
        thp=lambda: {"compacts": False},
        floor=floor,
    )


def test_a_floored_pass_stops_at_the_floor_where_the_page_cache_gives_way_only_in_part():
    node = PartialCache(free=40 * U, cache=30 * U, low=4 * U, yields=10 * U)
    p = partial_pass(node, 80 * U, floor=20 * U)
    assert node.lowest >= 20 * U and node.free == 20 * U  # MemFree held at the floor
    assert (
        p["reclaim"]["touched_bytes"] == 20 * U
        and p["reclaim"]["floor_stop"]
        and p["floor_bytes"] == 20 * U
    )
    assert (
        node.cache == 30 * U
    )  # above the watermark the kernel reclaimed nothing: the fit plans with that
    # unfloored (the pass as it was): MemFree driven to the watermark and below, the cache only partly given
    node = PartialCache(free=40 * U, cache=30 * U, low=4 * U, yields=10 * U)
    partial_pass(node, 80 * U, floor=None)
    assert node.lowest < 20 * U and node.lowest <= 4 * U


def test_every_create_is_timed_and_a_slow_one_counted():
    import time

    drv = FakeCuMemDriver()
    real, calls = drv.create, {"n": 0}

    def create(*a, **kw):  # the second create stalls (a direct reclaim inside cuMemCreate)
        calls["n"] += 1
        if calls["n"] == 2:
            time.sleep(1.05)
        return real(*a, **kw)

    drv.create = create
    a = fitted(drv, {0: 3 * SEG})
    try:
        st = a.create_stats()[0]
        assert (
            st["count"] == 3 and st["over_slow"] == 1 and st["max_s"] >= 1.0 and st["slow_s"] == 1.0
        )
    finally:
        a.close()


def test_o5_counts_no_free_memory_in_blocks_smaller_than_2_mib():
    """A run's NUMA 1 at its start: MemFree 323.5 GiB, 275.9 of it in blocks of 2 MiB and more, 110.3 reclaimable;
    it ran out at 84 of 102 segments with 47.5 GiB free, 0.1 of it in such blocks. The room: blocks + reclaimable -
    the dynamic floor -- the smaller blocks never counted."""
    g = GIB
    room = {"memfree": int(323.5 * g), "contiguous": int(275.9 * g), "reclaimable": int(110.3 * g)}
    floor = 31 * g + 4 * g  # the boosted high + 4
    fit = ka.fit_to_contiguous(
        {1: 102},
        4 * g,
        {1: floor},
        {1: dict(room, memfree=ka.CuMemArena._available(room), contiguous=None)},
    )
    asked = fit["nodes"][1]["ask_segments"]
    assert (
        asked == int((275.9 + 110.3 - 35) * g) // (4 * g) == 87 and asked * 4 <= 275.9 + 110.3 - 35
    )
    old = ka.fit_to_contiguous(
        {1: 102},
        4 * g,
        {1: floor},
        {1: dict(room, memfree=room["memfree"] + room["reclaimable"], contiguous=None)},
    )
    assert (
        old["nodes"][1]["ask_segments"] == 99
    )  # what the older code asked: past the blocks there were


def test_build_vmstat_sums_allocstall_and_reads_the_rest(tmp_path):
    path = tmp_path / "vmstat"
    path.write_text(
        "allocstall_dma 1\nallocstall_normal 4\ncompact_stall 2\npgscan_direct 9\npgsteal_direct 7\n"
        "pgsteal_kswapd 5\npgmigrate_success 3\noom_kill 0\nnr_free_pages 100\n"
    )
    assert km.build_vmstat(str(path)) == {
        "allocstall": 5,
        "compact_stall": 2,
        "pgscan_direct": 9,
        "pgsteal_direct": 7,
        "pgsteal_kswapd": 5,
        "pgmigrate_success": 3,
        "oom_kill": 0,
    }
    assert km.build_vmstat(str(tmp_path / "missing")) == {}


def test_the_boost_ceiling_is_the_unboosted_high_times_the_factor(tmp_path):
    """zoneinfo's watermarks include today's boost; the kernel boosts a zone up to its unboosted high x
    watermark_boost_factor / 10000 (e.g. high 12.4 GiB, factor 15000, boost most 18.61 GiB)."""
    g = 1 << 20  # MiB as the unit: whole numbers
    marks = {
        "Normal": {
            "min": 8300 * g + 1000 * g,
            "low": 10300 * g + 1000 * g,
            "high": 12400 * g + 1000 * g,
            "boost": 1000 * g,
        }
    }
    top = ka.boost_ceiling(marks, 15000)
    assert top == {"boost_max": 18600 * g, "high_max": 31000 * g, "min_max": 26900 * g}
    assert ka.boost_ceiling(marks, None) is None and ka.boost_ceiling({}, 15000) is None
    (tmp_path / "factor").write_text("15000\n")
    assert ka.watermark_boost_factor(str(tmp_path / "factor")) == 15000
    assert ka.watermark_boost_factor(str(tmp_path / "missing")) is None


class CacheNode:
    """A node whose page cache the kernel reclaims for a fault only below its low watermark (no boost: a run's
    NUMA 0), its file pages in FilePages as node_reclaimable reads them."""

    def __init__(self, free, cache, low):
        self.free, self.cache, self.low = free, cache, low
        self.lowest = free

    def meminfo(self, node):
        return {
            "MemFree": self.free,
            "FilePages": self.cache,
            "Mapped": 0,
            "Shmem": 0,
            "Dirty": 0,
            "Writeback": 0,
            "Active(file)": self.cache,
            "Inactive(file)": 0,
        }

    def populate(self, view, address, length):
        self.free -= length
        while (
            self.free < self.low and self.cache
        ):  # kswapd / direct reclaim refill to the low watermark
            give = min(self.cache, self.low - self.free)
            self.free += give
            self.cache -= give
        self.lowest = min(self.lowest, self.free)


def run_pass(node, nbytes, floor, prefer):
    binds = []

    def bind(address, length, n):
        binds.append(n)
        return True

    p = ka.numa_reclaim(
        0,
        nbytes,
        margin=0,
        chunk=U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=bind,
        populate=node.populate,
        compact=lambda n: {"skipped": "test"},
        thp=lambda: {"compacts": False},
        floor=floor,
        prefer=prefer,
        landed=lambda address, length: {0: length // ka.mmap.PAGESIZE},
    )
    return p, binds


def test_a_preferred_pass_counts_the_page_cache_and_gets_the_kernel_to_reclaim_it():
    """A run's NUMA 0 in small: MemFree 158, reclaimable cache 212, floor 20, low watermark 10.4 (units of U). The
    floored pass stops at MemFree - floor and the kernel, above its watermark, reclaims nothing; the preferred one
    counts the cache, goes under the watermark, and the cache comes back as free memory."""
    node = CacheNode(free=158 * U, cache=212 * U, low=10 * U)
    p, _ = run_pass(node, 350 * U, 20 * U, prefer=False)
    assert (
        p["reclaim"]["touched_bytes"] == 138 * U and node.cache == 212 * U
    )  # that run's shape: nothing reclaimed
    node = CacheNode(free=158 * U, cache=212 * U, low=10 * U)
    p, binds = run_pass(node, 350 * U, 20 * U, prefer=True)
    touched = p["reclaim"]["touched_bytes"]
    assert (
        touched == 350 * U and node.cache == 212 * U - (350 - 148) * U
    )  # the cache paid for what free could not
    assert (
        p["prefer"]
        and p["reclaim"]["landed"] == {0: touched // ka.mmap.PAGESIZE}
        and node.lowest >= 10 * U
    )
    assert (
        len(binds) == 350
    )  # every chunk preferred to the node (the stand-in's bind is the preference here)


def test_the_fit_hands_its_passes_the_preference_only_with_the_switch(monkeypatch):
    drv = FakeCuMemDriver()
    a = fitted(drv, {0: 2 * SEG, 1: 2 * SEG}, fit=True, pass_prefer=True)
    try:
        assert drv.reclaim_prefer == [True, True]
    finally:
        a.close()
    drv = FakeCuMemDriver()
    a = fitted(drv, {0: 2 * SEG}, fit=True)
    try:
        assert drv.reclaim_prefer == [False]
    finally:
        a.close()
    monkeypatch.delenv(km.ARENA_FIT_PASS_PREFER_ENV, raising=False)
    assert km.arena_fit_settings({"fit": True}, [0])["fit_pass_prefer"] is False
    monkeypatch.setenv(km.ARENA_FIT_PASS_PREFER_ENV, "1")
    assert km.arena_fit_settings({"fit": True}, [0])["fit_pass_prefer"] is True
    assert (
        km.arena_fit_settings({"fit": True, "fit_pass_prefer": False}, [0])["fit_pass_prefer"]
        is False
    )


def test_zone_watermarks_are_read_per_node(tmp_path):
    page = ka.mmap.PAGESIZE
    path = tmp_path / "zoneinfo"
    path.write_text(
        "Node 0, zone   Normal\n  per-node stats\n      nr_inactive_anon 1\n  pages free     100\n"
        "        boost    0\n        min      10\n        low      20\n        high     30\n"
        "Node 0, zone  Movable\n  pages free     0\n        min      0\n        low      0\n"
        "        high     0\n"
        "Node 1, zone   Normal\n  pages free     7\n        min      1\n        low      2\n"
        "        high     3\n"
    )
    assert ka.zone_watermarks(0, str(path)) == {
        "Normal": {
            "free": 100 * page,
            "boost": 0,
            "min": 10 * page,
            "low": 20 * page,
            "high": 30 * page,
        }
    }
    assert ka.zone_watermarks(1, str(path))["Normal"]["high"] == 3 * page
    assert ka.zone_watermarks(0, str(tmp_path / "missing")) == {}


# --------------------------------------------------------------------------------------------------- the mover


def test_the_fit_switches_are_off_by_default_and_read_from_the_plan_or_the_environment(monkeypatch):
    for k in (
        km.ARENA_FIT_ENV,
        km.ARENA_FLOOR_GIB_ENV,
        km.ARENA_PARITY_REF_GIB_ENV,
        km.ARENA_THP_COMPACT_ENV,
        km.ARENA_FIT_ROOM_ENV,
        km.ARENA_WMARK_MARGIN_GIB_ENV,
        km.PREPLAN_CMD_ENV,
        km.ARENA_FIT_PASS_PREFER_ENV,
    ):
        monkeypatch.delenv(k, raising=False)
    assert km.arena_fit_settings({}, [0, 1]) is None
    on = km.arena_fit_settings({"fit": True}, [0, 1])
    assert on == {
        "floors": {0: 20 * GIB, 1: 20 * GIB},
        "parity_ref_gib": None,
        "thp_compact": False,
        "fit_room": "contiguous",
        "wmark_margin_bytes": 4 * GIB,
        "wmark": "high",
        "fit_pass_prefer": False,
    }
    monkeypatch.setenv(km.ARENA_FIT_ENV, "1")
    monkeypatch.setenv(km.ARENA_FLOOR_GIB_ENV, "0:24,1:32")
    monkeypatch.setenv(km.ARENA_PARITY_REF_GIB_ENV, "646")
    assert km.arena_fit_settings({}, [0, 1]) == {
        "floors": {0: 24 * GIB, 1: 32 * GIB},
        "parity_ref_gib": 646.0,
        "thp_compact": False,
        "fit_room": "contiguous",
        "wmark_margin_bytes": 4 * GIB,
        "wmark": "high",
        "fit_pass_prefer": False,
    }
    monkeypatch.setenv(km.ARENA_FIT_ROOM_ENV, "available")
    monkeypatch.setenv(km.ARENA_WMARK_MARGIN_GIB_ENV, "2")
    got = km.arena_fit_settings({}, [0])
    assert got["fit_room"] == "available" and got["wmark_margin_bytes"] == 2 * GIB
    with pytest.raises(km.MoverError, match="fit_room"):
        km.arena_fit_settings({"fit_room": "huge"}, [0])
    monkeypatch.delenv(km.ARENA_FIT_ROOM_ENV)
    monkeypatch.delenv(km.ARENA_WMARK_MARGIN_GIB_ENV)
    monkeypatch.setenv(km.ARENA_THP_COMPACT_ENV, "1")
    assert km.arena_fit_settings({}, [0])["thp_compact"] is True
    assert km.arena_fit_settings({"thp_compact": False}, [0])["thp_compact"] is False
    monkeypatch.delenv(km.ARENA_THP_COMPACT_ENV)
    assert km.arena_fit_settings({"fit": False}, [0, 1]) is None  # the plan's key wins
    assert km.arena_fit_settings({"numa_floor_gib": 16}, [0])["floors"] == {0: 16 * GIB}
    with pytest.raises(km.MoverError, match=r"NUMA \[1\]"):
        km.arena_fit_settings({"numa_floor_gib": {"0": 20}}, [0, 1])


def test_the_mover_fits_its_arena_and_says_plan_start_fit_shrink_and_parity(monkeypatch, capsys):
    drv = fragmented_driver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv)
    rule = km.host_lend_rule()
    sock = rule.SocketSnapshot
    big = rule.NodeSnapshot(
        744.8,
        [sock("node0", 190.0, 200.0, 0.0, 0.0, 1.0), sock("node1", 389.0, 10.0, 0.0, 0.0, 1.0)],
    )
    real = km.plan_numa_bytes

    def plan(
        numa_plan, seg, **kw
    ):  # the plan's report as the rule makes it, the bytes in the stand-in's segments
        _, report = real(numa_plan, 4 << 30, snapshot=big, rule=rule)
        return {0: 30 * SEG, 1: 30 * SEG}, report

    monkeypatch.setattr(km, "plan_numa_bytes", plan)
    monkeypatch.setenv(km.ARENA_FIT_ENV, "1")
    monkeypatch.setenv(km.ARENA_FLOOR_GIB_ENV, str(FLOOR / GIB))
    monkeypatch.setenv(km.ARENA_PARITY_REF_GIB_ENV, "646")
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
    a, report = km._arena_from_config(cfg, "m0")
    try:
        assert a.segments(0) == 25 and a.segments(1) == 35 and report["fit"]["short_segments"] == 0
        assert a.made[0]["shrunk_segments"] == 5 and a.made[1]["moved_in_segments"] == 5
        assert (
            a.made[0]["fit"]["ask_segments"] == 30
        )  # the mover's start line carries the fit per node
        err = capsys.readouterr().err
        lines = err.splitlines()
        start = next(i for i, x in enumerate(lines) if PLAN_RE.search(x))
        shrink = next(i for i, x in enumerate(lines) if SHRINK_RE.search(x))
        parity = next(i for i, x in enumerate(lines) if PARITY_RE.search(x))
        assert start < shrink < parity  # the plan's start first: the smoke judges the floor from it
        assert (
            "MemFree" in lines[start]
            and ">= 2 MiB" in lines[start]
            and "; vmstat {" in lines[start]
        )
        assert "dynamic floor max(floor, zoneinfo high (boost included) + 4 GiB)" in lines[start]
        assert "watermark_boost_factor" in lines[start] and "min / high up to" in lines[start]
        assert any(
            x.startswith("[kv-pool mover] m0: arena build:") and "vmstat change" in x for x in lines
        )
        assert set(report["build_vmstat"]) >= {"s"}
        build = next(x for x in lines if "arena build:" in x)
        assert re.search(r"creates longest [\d.]+ s, \d+ over 1 s \(\d+ creates\)", build)
        assert (
            report["build_creates"]["over_slow"] == 0
            and report["build_creates"]["nodes"][0]["count"] >= 25
        )
        assert "arena fit: NUMA 0: MemFree" in err and "watermarks" in err
        assert (
            "off reference 646 GiB" in lines[parity]
            and f"the plan {report['lend_gib']} GiB" in lines[parity]
        )
        assert "at the arena: NUMA 0 MemFree" in lines[parity] and ">= 2 MiB free" in lines[parity]
        assert "WARNING: arena shrunk" not in err  # the fit's own lines say it
        json.dumps(report, default=str)
    finally:
        a.close()
    # the preplan command before the plan: run, said, and the plan made all the same when it fails
    monkeypatch.setenv(km.PREPLAN_CMD_ENV, "sh -c 'echo freed nothing; exit 1'")
    drv3 = fragmented_driver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv3)
    a, report = km._arena_from_config(cfg, "m0")
    try:
        err = capsys.readouterr().err
        assert report["preplan"]["rc"] == 1 and "preplan| freed nothing" in err
        assert err.index("preplan: rc 1") < err.index("plan start:") and a.nbytes() == 60 * SEG
    finally:
        a.close()
    monkeypatch.delenv(km.PREPLAN_CMD_ENV)
    # off by default: no fit, no plan parity line
    monkeypatch.delenv(km.ARENA_FIT_ENV)
    drv2 = FakeCuMemDriver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv2)
    a, report = km._arena_from_config(cfg, "m0")
    try:
        err = capsys.readouterr().err
        assert "fit" not in report and not PARITY_RE.search(err) and drv2.compacts == []
        assert a.segments(0) == 30 and a.segments(1) == 30
    finally:
        a.close()
