"""kv_pool on CPU: what runs before a cuMem node's creates -- cuMemCreate(HOST_NUMA) reclaims and compacts nothing
(runs ran out with page cache there, one ctx node with 85 GiB free but 4.2 GiB of it in blocks of 2
MiB and more): numa_reclaim's two phases, page cache reclaimed when MemFree is short and the node compacted (its
compaction file, else huge-page faults) when its contiguous memory is short, each sized by that shortfall and saying so
when THP cannot compact; the retry after one more pass (which reclaims page cache for the contiguous shortfall too), the
arena shrunk at SHRINK_FLOOR or more of a node and refused below it, the memory facts (THP's settings with them) said at
the plan, after each node and at every out-of-memory, the checkpoint drop's not-applicable note, and the mover's
per-NUMA report of planned and created bytes. numa_reclaim runs with stand-ins for the node's meminfo, buddyinfo, mbind,
the fault-in, compaction and THP (and once, tiny, for real); the cuMem arena over the memfd-backed driver stand-in,
whose host creates run out of memory after `host_room` of them."""

__extra_import_path__ = ["."]

import json
import mmap
import os

import pytest
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

MIB = 1 << 20
SEG = 4 * MIB
PAGE = mmap.PAGESIZE


class Node:
    """A NUMA node's meminfo as numa_reclaim reads it: MemFree drops by what it faulted in, the clean cache pays for
    the rest (as the kernel's reclaim does), both come back as `free_after` once unmapped (`unmapped`)."""

    def __init__(self, free, cache, dirty=0):
        self.free, self.cache, self.dirty = free, cache, dirty
        self.reads = 0

    def meminfo(self, node):
        self.reads += 1
        return {
            "MemFree": self.free,
            "Active(file)": self.cache // 2,
            "Inactive(file)": self.cache - self.cache // 2,
            "Dirty": self.dirty,
            "Writeback": 0,
        }

    def fault(self, n):
        take = min(self.free, n)
        self.free -= take
        self.cache -= n - take


def stand_ins(node):
    calls = {"bind": [], "populate": []}

    def bind(address, length, n):
        calls["bind"].append((address, length, n))
        return True

    def populate(view, address, length):
        calls["populate"].append((address, length))
        node.fault(length)

    return calls, bind, populate


U = 4 * MIB  # the stand-in nodes' unit: their chunks are real (untouched) mappings, kept small


def test_reclaim_skips_a_node_with_enough_free_memory():
    node = Node(free=10 * U, cache=50 * U)
    calls, bind, populate = stand_ins(node)
    p = ka.numa_reclaim(
        1, 4 * U, margin=U, meminfo=node.meminfo, buddy=lambda n: {}, bind=bind, populate=populate
    )
    assert (
        p["needed_bytes"] == 0
        and p["touched_bytes"] == 0
        and not calls["bind"]
        and not calls["populate"]
    )
    assert p["memfree_before"] == p["memfree_after"] == 10 * U and "skipped" not in p


def test_reclaim_binds_every_chunk_to_its_node_and_faults_the_whole_target():
    """Short of free memory, the pass faults in plan + margin -- not the shortfall: the kernel hands out the free
    pages before it reclaims any -- in chunks, each bound (MPOL_BIND) to the node before it is touched."""
    node = Node(free=2 * U, cache=100 * U)
    calls, bind, populate = stand_ins(node)
    p = ka.numa_reclaim(
        1,
        7 * U,
        margin=U,
        chunk=3 * U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=bind,
        populate=populate,
    )
    assert (
        p["needed_bytes"] == 6 * U
        and p["touched_bytes"] == 8 * U
        and "short_bytes" not in p["reclaim"]
    )
    assert p["compaction"] is None  # contiguity unknown: no compaction phase
    assert [n for *_, n in calls["bind"]] == [1, 1, 1]
    assert [length for _, length, _ in calls["bind"]] == [3 * U, 3 * U, 2 * U]
    assert [a for a, *_ in calls["bind"]] == [
        a for a, _ in calls["populate"]
    ]  # bound, then touched
    assert p["memfree_before"] == 2 * U and p["s"] >= 0.0


def test_a_pass_unmaps_every_chunk_it_faulted_before_it_returns(monkeypatch):
    """Each chunk's mmap is closed (unmapped) by the pass itself, no view of it alive then -- before, close() met the
    view it still held, raised BufferError (swallowed), and the chunks went only with the collector."""
    made, real = [], mmap.mmap

    def recorded(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(ka.mmap, "mmap", recorded)
    node = Node(free=2 * U, cache=100 * U)
    _calls, bind, populate = stand_ins(node)
    p = ka.numa_reclaim(
        1,
        7 * U,
        margin=U,
        chunk=3 * U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=bind,
        populate=populate,
    )
    assert p["touched_bytes"] == 8 * U and len(made) == 3 and all(m.closed for m in made)


def test_reclaim_takes_no_more_than_the_nodes_clean_cache_allows():
    """An MPOL_BIND fault the node cannot meet would wake the OOM killer: the pass stops a chunk short of the node's
    free + clean page cache (less `safety`), and says how much it could not do."""
    node = Node(free=U, cache=4 * U, dirty=U)  # 3 units of it clean
    calls, bind, populate = stand_ins(node)
    p = ka.numa_reclaim(
        0,
        20 * U,
        margin=0,
        chunk=U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=bind,
        populate=populate,
    )
    assert p["touched_bytes"] == 3 * U and p["reclaim"]["short_bytes"] == 17 * U
    assert p["touched_bytes"] <= U + 3 * U - U  # free + clean - safety


def test_reclaim_touches_nothing_where_mbind_is_refused():
    node = Node(free=0, cache=100 * U)
    calls = []
    p = ka.numa_reclaim(
        0,
        4 * U,
        margin=0,
        chunk=U,
        safety=0,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=lambda *a: calls.append(a) or False,
        populate=lambda *a: pytest.fail("touched a chunk mbind refused"),
    )
    assert p["touched_bytes"] == 0 and "mbind" in p["reclaim"]["skipped"] and len(calls) == 1


@pytest.mark.skipif(
    not os.path.exists("/sys/devices/system/node/node0/meminfo"), reason="no NUMA sysfs"
)
def test_reclaim_for_real_binds_its_pages_to_the_node():
    """The real mbind and fault-in, tiny: a pass faulting 8 MiB on node 0 had them there (move_pages, sampled in the
    stand-in), and gave them back."""
    seen = {}

    def populate(view, address, length):
        ka._populate(view, address, length)
        seen.update(ka.page_nodes(address, length))

    p = ka.numa_reclaim(
        0,
        4 * MIB,
        margin=4 * MIB,
        chunk=8 * MIB,
        safety=0,
        buddy=lambda n: {},
        meminfo=lambda n: {"MemFree": 0, "Active(file)": 1 << 40},
        populate=populate,
    )
    if "skipped" in p["reclaim"]:
        pytest.skip(p["reclaim"]["skipped"])
    assert p["touched_bytes"] == 8 * MIB and set(seen) == {0}


def test_node_meminfo_reads_bytes():
    info = ka.node_meminfo(0)
    if not info:
        pytest.skip("no NUMA sysfs")
    assert info["MemTotal"] >= info["MemFree"] > 0 and info["MemTotal"] % 1024 == 0


def arena(drv, numa_bytes, **kw):
    return ka.CuMemArena.create(
        "m0", numa_bytes, devices_by_numa={0: [0], 1: [2]}, segment_bytes=SEG, driver=drv, **kw
    )


def test_a_create_out_of_memory_after_the_first_pass_succeeds_after_the_second(capsys):
    """The first create runs out (the first pass freed nothing), one more pass for the rest of the node frees it,
    the same segment is made again: the node is whole, both passes reported, the first out-of-memory said with how
    many segments the node had, its MemFree and RLIMIT_MEMLOCK."""
    drv = FakeCuMemDriver()
    drv.host_room, drv.reclaim_frees = 0, [0, 10]
    a = arena(drv, {0: 4 * SEG})
    try:
        err = capsys.readouterr().err
        assert "CUDA_ERROR_OUT_OF_MEMORY after 0 of 4 segments" in err and "RLIMIT_MEMLOCK" in err
        assert a.made[0]["oom_after_segments"] == 0
        assert a.nbytes() == 4 * SEG and drv.reclaims == [(0, 4 * SEG), (0, 4 * SEG)]
        m = a.made[0]
        assert (m["planned_bytes"], m["created_bytes"], m["created_share"], m["shrunk"]) == (
            4 * SEG,
            4 * SEG,
            1.0,
            False,
        )
        assert len(m["reclaim"]) == 2 and m["reclaim"][1]["freed_creates"] == 10
        assert m["extra_pass"] == {
            "reclaim_gib": 0.0,
            "compact_gib": 0.0,
            "seconds": 0.0,
            "segments_gained": 4,
        }
        creates = [c for c in drv.calls if c[0] == "create"]
        assert len(creates) == 5  # the one that ran out, made again, then the other three
    finally:
        a.close()


def test_the_second_pass_is_for_the_rest_of_the_node():
    drv = FakeCuMemDriver()
    drv.host_room, drv.reclaim_frees = 2, [0, 10]
    a = arena(drv, {0: 5 * SEG})
    try:
        assert drv.reclaims == [(0, 5 * SEG), (0, 3 * SEG)] and a.nbytes() == 5 * SEG
        assert a.made[0]["oom_after_segments"] == 2
        assert drv.reclaim_contiguous == [
            False,
            True,
        ]  # the first pass as ever, the second by the contiguous shortfall
        assert a.made[0]["extra_pass"]["segments_gained"] == 3
    finally:
        a.close()


def test_a_node_still_out_of_memory_keeps_three_quarters_shrunk(capsys):
    drv = FakeCuMemDriver()
    drv.host_room = 3  # the passes free nothing more
    a = arena(drv, {0: 4 * SEG})
    try:
        assert a.segments(0) == 3 and len(drv.reclaims) == 2
        m = a.made[0]
        assert (m["created_bytes"], m["created_share"], m["shrunk"]) == (3 * SEG, 0.75, True)
        assert "WARNING: arena shrunk on NUMA 0" in capsys.readouterr().err
        assert a.describe()["made"][0]["shrunk"] is True
        imported = ka.import_export(a.export(), handle="fabric", driver=drv, cpu_access=True)
        try:
            assert imported.nbytes() == a.nbytes() == 3 * SEG
        finally:
            imported.close()
    finally:
        a.close()


def test_a_shrunk_node_is_mapped_and_exported_as_made():
    drv = FakeCuMemDriver()
    drv.host_room = 3
    a = arena(drv, {0: 4 * SEG})
    try:
        e = a.export()
        assert len(e["numa"]["0"]) == 3 and e["made"]["0"]["created_bytes"] == 3 * SEG
        assert drv.access and all(
            size == 3 * SEG for _, size, *_ in drv.access
        )  # the created part only
        for seg in range(3):  # every created segment is there for the CPU
            assert len(a.view(ka.Grains("m0", 0, seg, 0, SEG // ka.GRAIN_BYTES))) == SEG
    finally:
        a.close()


def test_below_the_floor_the_arena_is_refused_and_nothing_kept():
    drv = FakeCuMemDriver()
    drv.host_room = 2
    with pytest.raises(ka.ArenaError, match="OUT_OF_MEMORY.*below the 75%"):
        arena(drv, {0: 4 * SEG})
    assert not drv.handles and not drv.maps


def test_other_create_errors_are_not_retried():
    drv = FakeCuMemDriver(refuse_posix_fd=True)
    drv.fail_create = False
    a = arena(
        drv, {0: 2 * SEG}
    )  # FABRIC only after the refusal, as before: not an out-of-memory case
    try:
        assert a.nbytes() == 2 * SEG and drv.reclaims == [(0, 2 * SEG)]
    finally:
        a.close()


def test_every_node_is_reclaimed_before_its_own_creates():
    drv = FakeCuMemDriver()
    a = arena(drv, {0: 2 * SEG, 1: 3 * SEG})
    try:
        order = [
            (c[0], c[1] if c[0] == "reclaim" else c[2])
            for c in drv.calls
            if c[0] in ("reclaim", "create")
        ]
        assert (
            order
            == [("reclaim", 0), ("create", 0), ("create", 0), ("reclaim", 1)] + [("create", 1)] * 3
        )
    finally:
        a.close()


def test_slices_carry_their_passes_into_the_assembled_arena():
    drvs = {0: FakeCuMemDriver(), 2: FakeCuMemDriver()}
    drvs[2].host_room = 3
    s0 = ka.allocate_slice("m0", 0, 2 * SEG, device=0, segment_bytes=SEG, driver=drvs[0])
    s1 = ka.allocate_slice("m0", 1, 4 * SEG, device=2, segment_bytes=SEG, driver=drvs[2])
    mover_drv = FakeCuMemDriver()
    exports = []
    for sl in (s0, s1):
        e = sl.export()
        for rows in e["numa"].values():
            for r in rows:
                r["fd"] = os.dup(r["fd"])
        exports.append(e)
    a = ka.CuMemArena.assemble("m0", exports, driver=mover_drv)
    try:
        assert a.made[0]["created_share"] == 1.0 and not a.made[0]["shrunk"]
        assert a.made[1]["planned_bytes"] == 4 * SEG and a.made[1]["created_bytes"] == 3 * SEG
        assert a.made[1]["shrunk"] and [p["slice"] for p in a.made[1]["reclaim"]] == [1, 1]
    finally:
        a.close()
        s0.close()
        s1.close()


@pytest.fixture
def mover_driver(monkeypatch):
    drv = FakeCuMemDriver()
    monkeypatch.setattr(ka, "CuMemDriver", lambda: drv)
    return drv


def config(numa_bytes):
    return {
        "machine": "m0",
        "arena": "cumem",
        "segment_bytes": SEG,
        "numa_bytes": {str(k): v for k, v in numa_bytes.items()},
        "devices_by_numa": {"0": [0, 1], "1": [2, 3]},
    }


def test_the_mover_reports_planned_and_created_per_numa(mover_driver, capsys):
    mover_driver.host_room = 4 + 3  # node 0 whole, node 1 runs out a segment short
    a, _ = km._arena_from_config(config({0: 4 * SEG, 1: 4 * SEG}), "m0")
    try:
        m0, m1 = a.made[0], a.made[1]
        assert (m0["created_share"], m0["shrunk"]) == (1.0, False)
        assert (m1["planned_bytes"], m1["created_bytes"], m1["created_share"], m1["shrunk"]) == (
            4 * SEG,
            3 * SEG,
            0.75,
            True,
        )
        assert len(m1["reclaim"]) == 2 and json.dumps(a.made)  # the start line's `numa` is JSON
        assert m1["oom_after_segments"] == 3 and m0["oom_after_segments"] is None
        err = capsys.readouterr().err
        assert "WARNING: arena shrunk on NUMA 1: 0 of 0 GiB (75.0% of the plan)" in err
        assert (
            err.count("reclaim pass on NUMA 1 (create)") == 2
            and "reclaim pass on NUMA 0 (create)" in err
        )
    finally:
        a.close()


def test_the_mover_refuses_an_arena_below_the_floor(mover_driver):
    mover_driver.host_room = 4 + 2
    with pytest.raises(ka.ArenaError, match="below the 75%"):
        km._arena_from_config(config({0: 4 * SEG, 1: 4 * SEG}), "m0")
    assert not mover_driver.handles


def test_the_selftest_only_start_line_carries_numa(mover_driver, tmp_path, capsys):
    cfg = dict(config({0: 2 * SEG}), devices_by_numa={"0": [0]})
    path = tmp_path / "mover.json"
    path.write_text(json.dumps(cfg))
    km.main(["--config", str(path), "--selftest-only"])
    line = json.loads([x for x in capsys.readouterr().out.splitlines() if x.startswith("{")][-1])
    assert (
        line["numa"]["0"]["planned_bytes"] == 2 * SEG and line["numa"]["0"]["created_share"] == 1.0
    )
    assert len(line["rlimit_memlock"]) == 2
    assert line["numa"]["0"]["shrunk"] is False and line["numa"]["0"]["reclaim"]


def test_the_checkpoint_drop_note_counts_the_engines_mapped_files(tmp_path):
    """No drop of the checkpoint's page cache in the mover (DONTNEED leaves mapped pages alone: one run advised 140
    files and freed nothing); the note says so, with the files the engines map as its evidence."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "a.safetensors").write_bytes(b"x" * 8192)
    (model / "b.json").write_bytes(b"y" * 10)
    with (
        open(model / "a.safetensors", "rb") as f,
        mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) as mapped,
    ):
        note = km.checkpoint_drop_note(str(model), [os.getpid(), 1 << 30])
        assert mapped[:1] == b"x"
    assert note.startswith("checkpoint drop: not applicable (files mapped: 1 of 2 files")
    assert "1 engines' maps unreadable" in note  # a pid that is gone


def test_reclaim_node_is_the_pass_with_the_nodes_facts():
    order = []

    def backstop(node, nbytes):
        order.append((node, nbytes))
        return {"node": node, "planned_bytes": nbytes, "touched_bytes": 0, "s": 0.0}

    p = ka.reclaim_node(0, 8 * MIB, reclaim=backstop)
    assert (
        order == [(0, 8 * MIB)]
        and set(p["facts"]) == {"before", "after"}
        and "thp" in p["facts"]["before"]
    )
    assert "drop" not in p


class Fragmented:
    """A node with free memory but little of it in blocks of 2 MiB and more: buddyinfo's free_2m_bytes as the stand-in
    sees it, raised by what a huge-page fault pass (or a compaction file) compacted."""

    def __init__(self, free, cache, contig):
        self.node = Node(free=free, cache=cache)
        self.contig = contig
        self.huge = []

    def buddy(self, n):
        return {"free_2m_bytes": self.contig}

    def populate(self, view, address, length):
        self.node.fault(length)

    def bind(self, address, length, n):
        return True


THP_ON = {
    "enabled": "madvise",
    "defrag": "madvise",
    "sizes": {},
    "pmd_bytes": 2 * MIB,
    "compacts": True,
}


def test_a_contiguous_shortfall_runs_the_pass_with_plenty_of_memfree(monkeypatch):
    """The case: MemFree covers the target, its blocks of 2 MiB and more do not. The pass is sized by the
    contiguous shortfall (MemFree alone would have said nothing was needed) and compacts with huge-page faults."""
    f = Fragmented(free=100 * U, cache=50 * U, contig=4 * U)
    madvised = []
    monkeypatch.setattr(
        ka._libc, "madvise", lambda base, size, advice: madvised.append(advice) or 0
    )

    def populate(view, address, length):
        f.populate(view, address, length)
        f.contig += length  # huge pages, unmapped as whole blocks

    p = ka.numa_reclaim(
        0,
        18 * U,
        margin=2 * U,
        chunk=4 * U,
        safety=U,
        meminfo=f.node.meminfo,
        buddy=f.buddy,
        bind=f.bind,
        populate=populate,
        compact=lambda n: {"skipped": "EACCES"},
        thp=lambda: dict(THP_ON),
    )
    assert (
        p["needed_bytes"] == 16 * U and p["reclaim"] is None
    )  # MemFree was enough: no reclaim phase
    c = p["compaction"]
    assert c["sysfs"] == {"skipped": "EACCES"} and c["touched_bytes"] == 20 * U and c["s"] >= 0.0
    assert (
        ka.MADV_HUGEPAGE in madvised
        and p["contiguous_before"] == 4 * U
        and p["contiguous_after"] == 24 * U
    )


def test_the_pass_after_an_out_of_memory_reclaims_page_cache_for_the_contiguous_shortfall(
    monkeypatch,
):
    """A ctx NUMA 1 at its first out-of-memory, in units: 40 free, 2 of it in blocks of 2 MiB and more, 67 of
    clean cache, 12 still to make (+ 2 margin). Gated on MemFree the pass reclaims nothing (40 covers 14) and only
    compacts; `by_contiguous` faults MemFree + the shortfall (52), the page cache giving back the 12 the free memory's
    blocks lack -- here they come back as whole blocks, so the compaction phase is not needed."""
    monkeypatch.setattr(ka._libc, "madvise", lambda *a: 0)
    for by_contiguous in (False, True):
        f = Fragmented(free=40 * U, cache=67 * U, contig=2 * U)

        def populate(view, address, length, f=f):
            cache = f.node.cache
            f.populate(view, address, length)
            f.contig += cache - f.node.cache  # the page cache it took, given back in whole blocks

        p = ka.numa_reclaim(
            1,
            12 * U,
            margin=2 * U,
            chunk=4 * U,
            safety=U,
            meminfo=f.node.meminfo,
            buddy=f.buddy,
            bind=f.bind,
            populate=populate,
            compact=lambda n: {"skipped": "EACCES"},
            thp=lambda: dict(THP_ON),
            by_contiguous=by_contiguous,
        )
        assert p["needed_bytes"] == 12 * U
        if not by_contiguous:
            assert (
                p["reclaim"] is None
                and p["compaction"]["touched_bytes"] == 14 * U
                and "by_contiguous" not in p
            )
            assert p["contiguous_after"] == 2 * U
            continue
        assert (
            p["by_contiguous"]
            and p["reclaim"]["touched_bytes"] == 52 * U
            and "short_bytes" not in p["reclaim"]
        )
        assert (
            p["compaction"] is None and p["contiguous_after"] == 14 * U and f.node.cache == 55 * U
        )


def test_the_extra_pass_report_is_the_second_pass_in_four_numbers():
    gib = 1 << 30
    first = {"reclaim": {"touched_bytes": 314 * gib}, "s": 52.0}
    second = {
        "reclaim": {"touched_bytes": 52 * gib},
        "compaction": {"touched_bytes": 14 * gib},
        "s": 3.4,
    }
    assert ka.extra_pass_report([first, second], 75, 78) == {
        "reclaim_gib": 52.0,
        "compact_gib": 14.0,
        "seconds": 3.4,
        "segments_gained": 3,
    }
    assert ka.extra_pass_report([first], None, 78) is None  # no out-of-memory, no extra pass


def test_by_contiguous_changes_nothing_where_the_contiguous_memory_is_unknown():
    """Without buddyinfo the shortfall is MemFree's: MemFree + it is the target, as without `by_contiguous`."""
    node = Node(free=2 * U, cache=100 * U)
    calls, bind, populate = stand_ins(node)
    p = ka.numa_reclaim(
        1,
        7 * U,
        margin=U,
        chunk=3 * U,
        safety=U,
        meminfo=node.meminfo,
        buddy=lambda n: {},
        bind=bind,
        populate=populate,
        by_contiguous=True,
    )
    assert p["needed_bytes"] == 6 * U and p["touched_bytes"] == 8 * U and p["compaction"] is None


def test_compaction_does_not_pretend_where_thp_cannot_compact():
    f = Fragmented(free=100 * U, cache=0, contig=U)
    p = ka.numa_reclaim(
        0,
        10 * U,
        margin=0,
        meminfo=f.node.meminfo,
        buddy=f.buddy,
        bind=f.bind,
        populate=lambda *a: pytest.fail("faulted although THP cannot compact"),
        compact=lambda n: {"skipped": "EACCES"},
        thp=lambda: dict(THP_ON, defrag="defer", compacts=False),
    )
    note = p["compaction"]["compact_note"]
    assert "does not compact here" in note and "defrag defer" in note
    assert p["touched_bytes"] == 0 and "does not compact here" in ka.passes_text([p])


def test_a_writable_compaction_file_comes_first():
    f = Fragmented(free=100 * U, cache=0, contig=U)

    def compact(n):
        f.contig = 50 * U
        return {"path": f"/sys/devices/system/node/node{n}/compact", "s": 0.1}

    p = ka.numa_reclaim(
        0,
        10 * U,
        margin=0,
        meminfo=f.node.meminfo,
        buddy=f.buddy,
        bind=f.bind,
        populate=lambda *a: pytest.fail("faulted although compaction was enough"),
        compact=compact,
        thp=lambda: dict(THP_ON),
    )
    assert p["compaction"]["sysfs"]["path"].endswith("/compact") and p["touched_bytes"] == 0
    assert p["contiguous_after"] == 50 * U


def test_reclaim_then_compaction_when_both_are_short(monkeypatch):
    f = Fragmented(free=2 * U, cache=100 * U, contig=0)
    monkeypatch.setattr(ka._libc, "madvise", lambda *a: 0)
    phases = []

    def populate(view, address, length):
        phases.append(length)
        f.populate(view, address, length)
        if len(phases) > 2:  # the compaction phase's chunks
            f.contig += length

    p = ka.numa_reclaim(
        0,
        8 * U,
        margin=0,
        chunk=4 * U,
        safety=0,
        meminfo=f.node.meminfo,
        buddy=f.buddy,
        bind=f.bind,
        populate=populate,
        compact=lambda n: {"skipped": "EACCES"},
        thp=lambda: dict(THP_ON),
    )
    assert p["reclaim"]["touched_bytes"] == 8 * U and p["compaction"]["touched_bytes"] == 8 * U
    assert p["touched_bytes"] == 16 * U and "reclaim 0.0 GiB" in ka.passes_text([p])


def test_thp_settings_read_the_bracketed_choice(monkeypatch):
    files = {
        "/sys/kernel/mm/transparent_hugepage/enabled": "always [madvise] never",
        "/sys/kernel/mm/transparent_hugepage/defrag": "always defer defer+madvise [madvise] never",
        "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size": "2097152",
        "/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled": "always [inherit] madvise never",
    }
    monkeypatch.setattr(ka, "_read_value", lambda path: files.get(path))
    monkeypatch.setattr(ka.os, "listdir", lambda path: ["enabled", "defrag", "hugepages-2048kB"])
    t = ka.thp_settings()
    assert (t["enabled"], t["defrag"], t["sizes"], t["pmd_bytes"], t["compacts"]) == (
        "madvise",
        "madvise",
        {"2048kB": "inherit"},
        2 * MIB,
        True,
    )
    files["/sys/kernel/mm/transparent_hugepage/defrag"] = (
        "always [defer] defer+madvise madvise never"
    )
    assert ka.thp_settings()["compacts"] is False
    files["/sys/kernel/mm/transparent_hugepage/defrag"] = "[defer+madvise]"
    files["/sys/kernel/mm/transparent_hugepage/enabled"] = "always madvise [never]"
    files["/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled"] = (
        "always inherit [madvise] never"
    )
    assert ka.thp_settings()["compacts"] is True  # a size enabled for madvised memory


def test_kib_files_parse_as_bytes(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text(
        "Node 1 MemFree:        100 kB\nNode 1 HugePages_Total:     3\nVmRSS:\t   7 kB\nName:\tpython\n"
    )
    assert ka._kib_file(str(f)) == {"MemFree": 100 * 1024, "HugePages_Total": 3, "VmRSS": 7 * 1024}
    assert ka._kib_file(str(tmp_path / "none")) == {}


def test_memory_facts_of_this_machine():
    facts = ka.memory_facts([0], [os.getpid()])
    assert facts["system"]["MemFree"] and facts["processes"][str(os.getpid())]["VmRSS"] > 0
    node = facts["nodes"]["0"]
    if node["MemFree"] is None:
        pytest.skip("no NUMA sysfs")
    assert node["free_2m_bytes"] is None or node["free_2m_bytes"] <= ka.node_buddy(0)["free_bytes"]
    assert (
        isinstance(facts["cgroup"], list)
        and len(facts["rlimit_memlock"]) == 2
        and "compacts" in facts["thp"]
    )
    assert "MemFree" in ka.oom_facts(0) and "RLIMIT_MEMLOCK" in ka.oom_facts(0)
    json.dumps(facts)


def test_buddy_counts_blocks_of_two_mib_and_more(monkeypatch, tmp_path):
    f = tmp_path / "buddyinfo"
    f.write_text(
        "Node 0, zone   Normal   4   0   0   0   0   0   0   0   0   1   2\n"
        "Node 1, zone   Normal   9   9\n"
    )
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda path, *a, **k: real_open(str(f) if path == "/proc/buddyinfo" else path, *a, **k),
    )
    monkeypatch.setattr(ka.mmap, "PAGESIZE", 4096)
    b = ka.node_buddy(0)
    assert b["zones"] == {"Normal": [4, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2]} and b["max_order"] == 10
    assert b["free_2m_bytes"] == (1 << 9) * 4096 + 2 * (1 << 10) * 4096
    assert b["free_bytes"] == b["free_2m_bytes"] + 4 * 4096
    assert ka.node_buddy(3) == {}


def test_every_nodes_outcome_is_handed_to_on_event():
    drv = FakeCuMemDriver()
    drv.host_room = 2 + 3
    seen = []
    a = arena(
        drv,
        {0: 2 * SEG, 1: 4 * SEG},
        on_event=lambda event, numa, made, count, exc: seen.append(
            (event, numa, made, count, exc is None)
        ),
    )
    try:
        assert seen == [
            ("created", 0, 2, 2, True),
            ("first", 1, 3, 4, False),
            ("shrink", 1, 3, 4, False),
            ("created", 1, 3, 4, True),
        ]
    finally:
        a.close()
    drv = FakeCuMemDriver()
    drv.host_room = 1
    seen.clear()
    with pytest.raises(ka.ArenaError):
        arena(
            drv,
            {0: 4 * SEG},
            on_event=lambda event, numa, made, count, exc: seen.append((event, made)),
        )
    assert seen == [("first", 1), ("refuse", 1)]


def test_the_mover_says_its_memory_at_the_plan_and_at_each_out_of_memory(
    mover_driver, tmp_path, capsys
):
    mover_driver.host_room = 2 + 3
    (tmp_path / "w.safetensors").write_bytes(b"w")
    cfg = dict(config({0: 2 * SEG, 1: 4 * SEG}), model_dir=str(tmp_path))
    a, _ = km._arena_from_config(cfg, "m0", pids=[os.getpid()])
    try:
        out = capsys.readouterr()
        lines = [
            json.loads(x)["memory_facts"]
            for x in out.out.splitlines()
            if x.startswith("{") and "memory_facts" in x
        ]
        assert [f["at"] for f in lines] == ["plan", "created", "first", "shrink", "created"]
        assert all(set(f["nodes"]) == {"0", "1"} for f in lines)  # every planned node, every time
        assert str(os.getpid()) in lines[0]["processes"] and lines[1]["create_error"] is None
        assert (
            lines[2]["numa"] == 1 and lines[2]["segments_made"] == 3 and lines[2]["segments"] == 4
        )
        assert (
            "OUT_OF_MEMORY" in lines[2]["create_error"]
            and lines[3]["processes"][str(os.getpid())]["VmRSS"] > 0
        )
        assert (
            '"error"' not in out.out
        )  # the gate sbatch takes a "error" key in the mover's log for a failed mover
        assert mover_driver.reclaims == [
            (0, 2 * SEG),
            (1, 4 * SEG),
            (1, SEG),
        ]  # node 1's second pass: the rest
        assert "checkpoint drop: not applicable (files mapped: 0 of 1 files" in out.err
    finally:
        a.close()
