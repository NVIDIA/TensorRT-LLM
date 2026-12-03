# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a manager with the cache levels gpu.hi, gpu.lo, host.hi and host.lo reports; its disk levels.

The KV cache events and the statistics the executor reads every iteration name each level by its
hardware and its precision; pages reach disk.hi / disk.lo and come back with every disk option; the disk
prefetch fills both host levels. Each test drives a real manager class through a memory-pressure round trip.
"""

import cache_levels_compat_helpers as C
import pytest
import torch
from cache_levels_compat_helpers import (  # noqa: F401  (clean_switch: autouse)
    clean_switch,
    needs_gpu,
)

from tensorrt_llm._torch.pyexecutor.kv_cache_stats import append_kv_cache_iteration_stats
from tensorrt_llm.runtime import kv_cache_manager_v2 as native_kv
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

SMALL = {
    "glm52": dict(max_tokens=1536, host_cache_size=96 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=3 << 30),
    "dense": dict(max_tokens=1536, host_cache_size=96 << 20),
    "k3": dict(max_tokens=3072, host_cache_size=12 << 30),
}
# A host small enough that pages reach the disk (Kimi K3's 450 MB state snapshots need a large host).
DISK = {
    "glm52": dict(max_tokens=1536, host_cache_size=1 << 20, disk_cache_size=256 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=64 << 20, disk_cache_size=3 << 30),
    "dense": dict(max_tokens=1536, host_cache_size=1 << 20, disk_cache_size=256 << 20),
}
DISK_OPTIONS = {
    "plain": {},
    "prefetch": {},
    "write_through": dict(disk_write_through=True, disk_io_threads=2),
    "keep_copy_after_restore": dict(disk_keep_copy_after_restore=True),
    "no_host": dict(host_cache_size=0),
}


def _blocks(family):
    return 8 if C.FAMILIES[family].block == 32 else 6


def _manager(family, kv):
    layout = C.FAMILIES[family].pressure_cache_levels("first_last_n")
    return C.build(family, "first_last_n", kv=kv, cache_levels=layout)


def _through_the_host(manager):
    """The levels a prompt must leave so that part of it sits on a disk level: GPU levels, host.lo."""
    names = C.levels(manager)
    return [i for i, name in enumerate(names) if name.startswith("gpu") or name == "host.lo"]


def _round_trip(manager, family, needed=None, pages=None, prefetch=False):
    """Commit a prompt, push it out of the levels ``needed`` (default: the GPU levels), reuse it.

    ``prefetch``: main's disk prefetch for the reusing request first fills host.hi and host.lo.
    Returns the reused tokens per level and the byte check of the reused blocks (with ``pages``).
    """
    blocks = _blocks(family)
    tokens = C.prompt(family, blocks)
    first = C.request(1, tokens)
    groups = C.history_groups(manager, C.run_prompt(manager, first, pages))
    C.end(manager, first)
    needed = list(range(C.gpu_levels(manager))) if needed is None else needed
    levels = dict(needed=needed, extra=blocks, groups=groups)
    fillers = C.push_out(manager, family, blocks_each=blocks, **levels)
    second = C.request(2, tokens + [7, 8, 9])
    if prefetch:  # pages restored into each host level
        host = [CacheLevel(i) for i, name in enumerate(C.levels(manager)) if name[:4] == "host"]
        stats = manager.impl.get_storage_statistics
        before = [sum(int(s.restored_blocks) for s in stats(level)) for level in host]
        assert manager.prefetch_for_context_tokens([second])
        torch.cuda.synchronize()
        after = [sum(int(s.restored_blocks) for s in stats(level)) for level in host]
        assert len(host) == 2 and all(b > a for a, b in zip(before, after)), (before, after)
    cache = C.prefill(manager, second)
    reused, found = int(cache.num_committed_tokens), None
    by_level = [int(tokens) for tokens in cache.cached_tokens_by_level]
    if pages is not None:
        pages.fill(2, share_from=1)
        found = pages.check(2, blocks=blocks)
    C.finish_context(manager, [second])
    C.end(manager, second)
    assert fillers < C.MAX_FILLERS and reused == blocks * C.FAMILIES[family].block
    return by_level, found


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
def test_kv_events(family):
    """The buffered events name the hardware and the precision of a level beside its index.

    A block the policy moved is updated gpu.high -> gpu.low (it stays on the GPU), pressure sends pages
    to a host level, the created event has one entry per level (a low level counted with its own
    page), and the JSON the server hands out carries the names.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import _page_bytes
    from tensorrt_llm._utils import KVCacheEventSerializer

    manager = _manager(family, dict(SMALL[family], event_buffer_max_size=65536))
    try:
        _round_trip(manager, family)
        manager.flush_iteration_events()
        events = manager.get_latest_events(0)
        kinds, stored, moves, created = set(), set(), set(), None
        for event in events:
            data, kind = event.data, type(event.data).__name__
            kinds.add(kind)
            if kind == "KVCacheStoredData":
                stored.update(
                    f"{block.cache_tier}.{block.cache_precision}" for block in data.blocks
                )
            elif kind == "KVCacheCreatedData":
                created = data
            elif kind == "KVCacheUpdatedData" and data.cache_level is not None:
                tier, precision = data.cache_tier, data.cache_precision
                old = f"{tier.old_value}.{precision.old_value}"
                moves.add((old, f"{tier.new_value}.{precision.new_value}"))
        assert kinds == {"KVCacheCreatedData", "KVCacheStoredData", "KVCacheUpdatedData"}
        assert stored == {"gpu.high"} and ("gpu.high", "gpu.low") in moves, (stored, moves)
        assert any(old[:4] == "gpu." and new[:5] == "host." for old, new in moves), moves
        assert created.cache_tiers == ["gpu", "gpu", "host", "host"]
        assert created.cache_precisions == ["high", "low", "high", "low"]
        native = manager.impl
        groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
        for level, name in enumerate(C.levels(manager)):
            if name.endswith(".lo"):
                page = sum(_page_bytes(native, level, group) for group in groups)
                counted = int(created.num_blocks_per_cache_level[level])
                assert counted == int(native.get_quota(CacheLevel(level)) // page), name
        keys = set()
        for entry in KVCacheEventSerializer.serialize(events):
            keys.update(entry["data"])
            for block in entry["data"].get("blocks", []):
                keys.update(block)
        names = {key for key in keys if key.startswith(("cache_tier", "cache_precision"))}
        assert names == {"cache_tier", "cache_tiers", "cache_precision", "cache_precisions"}
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
def test_statistics_and_metrics(family):
    """What the executor reads every iteration after a memory-pressure round trip.

    The tier of each level stays its hardware with the precision beside it; one utilisation entry, one
    byte count and one row of storage statistics per level; the allocated bytes count both GPU levels;
    every row counts the pages a transfer displaced there; the counters of reuse count.
    """
    manager = _manager(family, SMALL[family])
    try:
        _round_trip(manager, family)
        stats, report = manager.get_kv_cache_stats(), manager.get_iteration_stats()
        assert int(stats.reused_blocks) > 0 and int(stats.missed_blocks) > 0
        assert list(report.cache_level_tiers) == ["gpu", "gpu", "host", "host"]
        assert list(report.cache_level_precisions) == ["high", "low", "high", "low"]
        utilization = sorted(manager.get_kv_cache_pool_utilization())
        assert utilization == ["gpu", "gpu_low", "host", "host_low"]
        assert sorted({int(row["cacheLevel"]) for row in report.storage_stats}) == [0, 1, 2, 3]
        assert all("transferDisplacedBlocks" in row for row in report.storage_stats)
        by_level = [int(count) for count in report.allocated_bytes_by_level]
        gpu_bytes = sum(manager.get_level_allocated_bytes()[:2])
        assert len(by_level) == 4 and int(stats.allocated_bytes) == sum(by_level[:2]) == gpu_bytes
        tokens = report.cached_tokens_by_level
        assert len(tokens) == 4 and sum(tokens) > 0
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", list(DISK))
@pytest.mark.parametrize("option", list(DISK_OPTIONS))
def test_disk_levels(family, option, tmp_path):
    """Pages leave for disk.hi / disk.lo and a later request reuses them from the disk.

    Every byte returns, the moved blocks to gpu.lo. Main's disk prefetch brings them to the host levels
    first; write-through and kept copies keep more pages on the disk than the plain disk; without a host
    the levels below the GPU are the disk's.
    """

    def run(fields, directory):
        directory.mkdir()
        manager = _manager(family, dict(DISK[family], disk_cache_path=str(directory), **fields))
        try:
            names, pages, prefetch = C.levels(manager), C.Pages(manager), option == "prefetch"
            disk = [index for index, name in enumerate(names) if name.startswith("disk")]
            needed = _through_the_host(manager)
            by_level, found = _round_trip(manager, family, needed, pages, prefetch)
            from_disk = sum(by_level[i] for i in disk)
            assert from_disk == 0 if prefetch else from_disk > 0, by_level
            assert found["changed"] == 0 and found["low"] > 0, found
            return names, sum(sum(C.in_use(manager, index)) for index in disk)
        finally:
            manager.shutdown()
            C.reset_switch()

    names, on_disk = run(DISK_OPTIONS[option], tmp_path / option)
    host = () if option == "no_host" else ("host.hi", "host.lo")
    assert names == ("gpu.hi", "gpu.lo", *host, "disk.hi", "disk.lo")
    if option in ("write_through", "keep_copy_after_restore"):
        assert on_disk > run({}, tmp_path / "plain")[1]


# ---- events and the cold view of the iteration statistics ---------------------------------------------------------


def _created_event(manager):
    """``num_blocks_per_cache_level`` of the manager's created event, and main's count of it: every level's
    configured bytes over the bytes of one level-0 block."""
    manager.flush_iteration_events()
    created = {
        tuple(int(count) for count in event.data.num_blocks_per_cache_level)
        for event in manager.get_latest_events(0)
        if type(event.data).__name__ == "KVCacheCreatedData"
    }
    assert len(created) == 1, (
        created
    )  # (a manager may publish the event more than once: always the same)
    bytes_per_block = manager.get_cache_bytes_per_token() * manager.tokens_per_block
    mains = [
        int(tier.quota // bytes_per_block)
        for tier in manager.kv_cache_manager_py_config.cache_tiers
    ]
    return list(created.pop()), mains


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_the_created_event_of_one_precision_per_hardware_is_mains(family, tmp_path):
    """Cold page offloading (gpu.hi + host.lo, and with a disk + disk.lo): the created event counts every level
    as main counts it, as before the levels existed. With both precisions on a hardware a low level is counted
    with its own page (and the event names its levels)."""
    events = dict(event_buffer_max_size=65536)
    sizes = dict(glm52=(1 << 20, 256 << 20), dsv4=(64 << 20, 3 << 30))[
        family
    ]  # a small host, a disk below it
    disk = dict(
        events, host_cache_size=sizes[0], disk_cache_size=sizes[1], disk_cache_path=str(tmp_path)
    )
    for arm, kv in (
        ("nothing", events),
        ("cold_page", events),
        ("nothing", disk),
        ("cold_page", disk),
    ):
        manager = C.build(family, arm, kv=kv)
        try:
            names = C.levels(manager)
            assert len({name.split(".")[0] for name in names}) == len(names), (
                names
            )  # one level per hardware
            assert not manager._stats_levels_by_precision()
            counts, mains = _created_event(manager)
            assert counts == mains, (family, arm, names, counts, mains)
        finally:
            manager.shutdown()
        C.reset_switch()
    manager = C.build(
        family,
        "first_last_n",
        kv=events,
        cache_levels=C.FAMILIES[family].pressure_cache_levels("first_last_n"),
    )
    try:
        assert (
            C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
            and manager._stats_levels_by_precision()
        )
        counts, mains = _created_event(manager)
        native = manager.impl
        groups = range(len(native.get_life_cycle_pool_group_indices(native_kv.CacheLevel(0))))
        for level in (
            1,
            3,
        ):  # the low levels: the level's bytes over the bytes one block takes THERE
            own = sum(wiring_page_bytes(native, level, group) for group in groups)
            assert counts[level] == int(native.get_quota(native_kv.CacheLevel(level)) // own), (
                level,
                counts,
            )
        for level in (0, 2):
            assert counts[level] == mains[level]
    finally:
        manager.shutdown()


def wiring_page_bytes(native, level, group):
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.manager import _page_bytes

    return _page_bytes(native, level, group)


def _cold_rows(manager):
    """The cold view of the iteration statistics as the server serializes it, and the storage rows."""
    report = manager.get_iteration_stats()
    serialized = {}
    append_kv_cache_iteration_stats(serialized, report)
    return (
        report,
        serialized.get("kvCacheIterationStatsByColdPoolGroup", {}),
        serialized["kvCacheStorageStats"],
    )


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_the_cold_view_has_one_row_per_level_below_the_gpu(family):
    """gpu.hi, gpu.lo, host.hi, host.lo after a memory-pressure round trip: the cold view has a row for every
    pool group of host.hi and of host.lo and none for gpu.lo; a row's blocks and slot size are those of the
    storage row of its level and pool group; the totals are the host's, without the slots of gpu.lo."""
    fam = C.FAMILIES[family]
    manager = C.build(
        family, "first_last_n", cache_levels=fam.pressure_cache_levels("first_last_n")
    )
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        tokens = C.prompt(family, 8 if fam.block == 32 else 6)
        first = C.request(1, tokens)
        groups = C.history_groups(manager, C.run_prompt(manager, first))
        C.end(manager, first)
        C.push_out(
            manager,
            family,
            blocks_each=8 if fam.block == 32 else 6,
            needed=[0, 1],
            extra=4,
            groups=groups,
        )
        report, cold, storage = _cold_rows(manager)
        by_level_and_group = {(row["cacheLevel"], row["poolGroupId"]): row for row in storage}
        assert cold and all(row["cacheLevel"] in (2, 3) for row in cold.values()), cold
        assert sorted(cold) == sorted(
            f"{level}.{group}" for level, group in by_level_and_group if level >= 2
        )
        for key, row in cold.items():
            level, group = (int(part) for part in key.split("."))
            own = by_level_and_group[level, group]
            assert (row["cacheLevel"], row["coldPoolGroupId"]) == (level, group)
            assert row["slotSize"] == own["slotSize"], (key, row["slotSize"], own["slotSize"])
            assert row["secondaryMaxNumBlocks"] == own["totalNumBlocks"]
            assert (
                row["secondaryFreeNumBlocks"] + row["secondaryUsedNumBlocks"]
                == row["secondaryMaxNumBlocks"]
            )
        host_slots = sum(
            row["totalNumBlocks"] for (level, _), row in by_level_and_group.items() if level >= 2
        )
        gpu_lo_slots = sum(
            row["totalNumBlocks"] for (level, _), row in by_level_and_group.items() if level == 1
        )
        assert gpu_lo_slots > 0
        assert sum(row["secondaryMaxNumBlocks"] for row in cold.values()) == host_slots
        # Pages did leave the GPU (they are cached there, not held by a request: free of the row's point of view).
        in_host = sum(
            row["totalNumBlocks"] - row["freeNumBlocks"]
            for (level, _), row in by_level_and_group.items()
            if level >= 2
        )
        assert in_host > 0
        assert sum(row["secondaryFreeNumBlocks"] for row in cold.values()) == host_slots - sum(
            row["secondaryUsedNumBlocks"] for row in cold.values()
        )
        # The high and the low host level hold pages of different sizes: each row carries its own.
        sizes = {
            level: {
                tuple(row["slotSize"]) for key, row in cold.items() if key.startswith(level + ".")
            }
            for level in "23"
        }
        assert sizes["2"] != sizes["3"], sizes
    finally:
        method = C.method_of(manager)
        if method is not None:
            method.shutdown()
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("arm", ["nothing", "cold_page"])
def test_the_cold_view_of_one_precision_per_hardware_is_mains(arm):
    """Nothing configured, and one precision per hardware: main's cold view (a cold pool group, summed over the
    levels below level 0, keyed by its id; no row names a cache level), which is what main's own builder makes
    of the same storage statistics."""
    manager = C.build("glm52", arm)
    try:
        assert not manager._stats_levels_by_precision()
        tokens = C.prompt("glm52", 8)
        first = C.request(1, tokens)
        groups = C.history_groups(manager, C.run_prompt(manager, first))
        C.end(manager, first)
        C.push_out(manager, "glm52", blocks_each=8, needed=[0], extra=4, groups=groups)
        report, cold, storage = _cold_rows(manager)
        assert (
            sorted(cold) == ["0"]
            and "cacheLevel" not in cold["0"]
            and cold["0"]["coldPoolGroupId"] == 0
        )
        assert all(row.cache_level is None for row in report.by_cold_pool_group.values())
        levels = [
            manager.impl.get_storage_statistics(native_kv.CacheLevel(level)) for level in range(2)
        ]
        mains = manager._build_cold_pool_group_iteration_stats(
            manager._stats_life_cycle_metadata(), levels[0], levels[1:], levels[0], levels[1:]
        )
        assert sorted(mains) == [0]
        assert (
            cold["0"]["secondaryMaxNumBlocks"]
            == mains[0].stats.secondary_max_num_blocks
            == int(levels[1][0].total)
        )
        assert cold["0"]["slotSize"] == list(mains[0].slot_size)
    finally:
        manager.shutdown()
