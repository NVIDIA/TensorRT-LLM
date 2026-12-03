# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix compatibility, part 3: what the manager REPORTS and where pages go below the host, in three arms.

KV events, the statistics the executor reads every iteration and the metrics it derives from them (block
counts, pool utilisation, tier names), the disk cache (pages reach the disk and return; write-through; kept
copies), the pool auto-tuner's own answer.

Each scenario runs on a fresh REAL manager of each family (``DSACacheManagerV2`` = GLM-5.2's class,
``DeepseekV4CacheManager``, the plain ``KVCacheManagerV2``) in each arm: nothing configured (the reference),
cold page offloading (no low GPU level), first N / last N (builds gpu.lo). See
``test_level_mix_compat_common.py`` for the arms, the record and ``judge``; ``PINNED`` holds what is not equal
to the reference today, each with "intended" or "TO FIX".
"""

import pytest
import torch
from test_level_mix_compat_common import (  # noqa: F401  (clean_switch is an autouse fixture)
    ARMS,
    FAMILIES,
    MAX_FILLERS,
    Pages,
    clean_switch,
    conversions,
    dropped,
    end,
    finish_context,
    gpu_levels,
    history_groups,
    in_use,
    judge,
    levels,
    levels_to_empty_for_the_disk,
    lossy,
    needs_gpu,
    pinned,
    positive,
    prefill,
    prompt,
    push_out,
    request,
    run_arms,
    run_prompt,
    slots,
)

SMALL = {
    "glm52": dict(max_tokens=1536, host_cache_size=96 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=3 << 30),
    "dense": dict(max_tokens=1536, host_cache_size=96 << 20),
    "k3": dict(max_tokens=3072, host_cache_size=12 << 30),
}
# The disk rows run on the three families whose pages are KV rows only. Kimi K3's recurrent state is one slot of
# 450 MB per request and snapshot, which the small host level these rows need (1 MiB, so that pages reach the
# disk) cannot hold; its disk round trip is test_level_mix_kimi_k3.py::test_pages_reach_a_disk_level_and_return.
DISK_FAMILIES = [name for name in FAMILIES if name != "k3"]

# (test, family) -> arm -> (status, what, note); see common.judge. What is NOT as the reference today.
EVENTS_WITH_GPU_LO = (
    "DIFFERENT",
    {"level_index_changes": None, "level_index_1_is_off_the_gpu": False, "events_name_their_levels": True},
    "intended: with gpu.lo built the level INDEX 1 is GPU memory and the host levels are 2 and 3, so the buffered "
    "events of such a manager carry the hardware and the precision of a level beside its index (work item 32, "
    "Python side); a consumer reads the names. The arm is judged by what its events say themselves",
)
STATISTICS_WITH_GPU_LO = (
    "DIFFERENT",
    {"utilization_keys": ["gpu", "gpu_low", "host", "host_low"], "tier_names": ["gpu", "gpu", "host", "host"],
     "level_precisions": ["high", "low", "high", "low"], "levels_in_storage_stats": 4, "allocated_bytes": None,
     "allocated_bytes_by_level_entries": 4},
    "intended: the tier names stay the hardware (product code finds the host level by that name) and the "
    "precision is a second list beside them; one utilisation entry per level ('host' is the high host level, "
    "'host_low' the low one); the bytes per level are reported; allocated_bytes counts both GPU levels (A3)",
)
AUTO_TUNER_OFF = (
    "DIFFERENT",
    {"need_adjustment": [False, False]},
    "TO FIX (work item 19): the native manager answers 'no adjustment' for every manager with a level list "
    "(KvCacheManager::needAdjustment), also when no low GPU level is built; the reference rebalances its three "
    "pool groups here",
)
PINNED = {
    ("events", "glm52"): {"first_last_n": EVENTS_WITH_GPU_LO},
    ("events", "dsv4"): {"first_last_n": EVENTS_WITH_GPU_LO},
    ("events", "dense"): {"first_last_n": EVENTS_WITH_GPU_LO},
    ("statistics", "glm52"): {"first_last_n": STATISTICS_WITH_GPU_LO},
    ("statistics", "dense"): {"first_last_n": STATISTICS_WITH_GPU_LO},
    ("statistics", "dsv4"): {
        # DeepSeek-V4: also fewer level-0 blocks (the low GPU level takes its share of the budget; intended, A2).
        "first_last_n": (STATISTICS_WITH_GPU_LO[0], dict(STATISTICS_WITH_GPU_LO[1], max_num_blocks=299), STATISTICS_WITH_GPU_LO[2])
    },
    # (The disk prefetch covers both precisions since the task fix-compat: one prefetch per host level.)
    ("auto_tuner", "dsv4"): {"cold_page": AUTO_TUNER_OFF, "first_last_n": AUTO_TUNER_OFF},
    # Kimi K3: two pool groups at level 0 (the recurrent state and the MLA pages).
    ("auto_tuner", "k3"): {"cold_page": AUTO_TUNER_OFF, "first_last_n": AUTO_TUNER_OFF},
    ("events", "k3"): {"first_last_n": EVENTS_WITH_GPU_LO},
    ("statistics", "k3"): {
        # Kimi K3: also fewer level-0 blocks (the low GPU level takes its share of the budget; intended, A2).
        "first_last_n": (STATISTICS_WITH_GPU_LO[0], dict(STATISTICS_WITH_GPU_LO[1], max_num_blocks=161), STATISTICS_WITH_GPU_LO[2])
    },
}
# Every page of a converted life cycle that came back from the disk has other bytes (8 of 8; DeepSeek-V4's two
# sliding-window pages are not converted).
for _option in ("plain", "write_through", "keep_copy_after_restore"):
    for _family, _counts in (("glm52", (8, 0)), ("dsv4", (6, 2)), ("dense", (8, 0))):
        PINNED[(f"disk_{_option}", _family)] = {"cold_page": lossy(*_counts)}


def _pinned(test, family):
    return pinned(PINNED, test, family)


def _blocks(family):
    return 8 if family.block == 32 else 6


def _push_and_reuse(manager, family, through=None, pages=None):
    """The memory-pressure round trip: a prompt, fillers that push it out, a second request that reuses it.
    Returns (reused tokens, tokens of the reuse by level, fillers)."""
    blocks = _blocks(family)
    tokens = prompt(family, blocks)
    first = request(1, tokens)
    groups = history_groups(manager, run_prompt(manager, first, pages))
    end(manager, first)
    needed = list(range(gpu_levels(manager))) if through is None else through
    fillers = push_out(manager, family, blocks_each=blocks, needed=needed, extra=blocks, groups=groups)
    second = request(2, tokens + [7, 8, 9])
    cache = prefill(manager, second)
    reused = int(cache.num_committed_tokens)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    found = None
    if pages is not None:
        pages.fill(2, share_from=1)
        found = pages.check(2, blocks=reused // family.block)
    finish_context(manager, [second])
    end(manager, second)
    return reused, by_level, fillers, found


# ---- KV events -------------------------------------------------------------------------------------------------------


def _events(manager, family, arm):
    """The events of a memory-pressure round trip, as a consumer of the event stream reads them: the kinds,
    the cache-level index of stored blocks, the (old, new) cache-level index of every update."""
    names = levels(manager)
    reused, by_level, fillers, _ = _push_and_reuse(manager, family)
    manager.flush_iteration_events()
    events = manager.get_latest_events(0)
    from tensorrt_llm._utils import KVCacheEventSerializer

    kinds, stored_levels, changes = {}, set(), set()
    # What the EVENTS say about their levels (None / empty where an event carries only the index).
    named_changes, stored_names, created = set(), set(), {}
    for event in events:
        data = event.data
        kind = type(data).__name__.replace("KVCache", "").replace("Data", "")
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind == "Stored":
            stored_levels.update(int(block.cache_level) for block in data.blocks)
            for block in data.blocks:
                if getattr(block, "cache_tier", None) is not None:
                    stored_names.add(f"{block.cache_tier}.{block.cache_precision}")
        if kind == "Updated" and data.cache_level is not None:
            changes.add((int(data.cache_level.old_value), int(data.cache_level.new_value)))
            tier, precision = getattr(data, "cache_tier", None), getattr(data, "cache_precision", None)
            if tier is not None:
                named_changes.add((f"{tier.old_value}.{precision.old_value}", f"{tier.new_value}.{precision.new_value}"))
        if kind == "Created":
            created = dict(
                num_blocks_per_cache_level=[int(count) for count in data.num_blocks_per_cache_level],
                cache_tiers=getattr(data, "cache_tiers", None),
                cache_precisions=getattr(data, "cache_precisions", None),
            )
    # The same events as the server hands them out (JSON): which keys name a level.
    serialized = KVCacheEventSerializer.serialize(events)
    json_keys = set()
    for entry in serialized:
        json_keys.update(entry["data"])
        for block in entry["data"].get("blocks", []):
            json_keys.update(block)
    # Each level counted with its own page: the level's bytes over the bytes one block takes there.
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_wiring import _page_bytes
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
    own_page_counts = []
    for level in range(len(names)):
        own = sum(_page_bytes(native, level, group) for group in groups)
        own_page_counts.append(int(native.get_quota(CacheLevel(level)) // own) if own else 0)
    hardware = sorted({(names[a].split(".")[0], names[b].split(".")[0]) for a, b in changes if a < len(names) and b < len(names)})
    # Main's count of the created event: every level's configured bytes over the bytes of one level-0 block.
    bytes_per_block = manager.get_cache_bytes_per_token() * manager.tokens_per_block
    mains_counts = [int(tier.quota // bytes_per_block) for tier in manager.kv_cache_manager_py_config.cache_tiers]
    return dict(
        event_kinds=sorted(kinds),
        reused_tokens=reused,
        level_index_changes=sorted(changes),
        stored_at_level_indices=sorted(stored_levels),
        what_level_index_1_is=names[1] if len(names) > 1 else None,
        # What a consumer assumes today: "cache level 0 is the GPU, every other index is below it".
        level_index_1_is_off_the_gpu=len(names) > 1 and not names[1].startswith("gpu"),
        changes_as_hardware=hardware,
        events=len(events),
        level_names=list(names),
        events_name_their_levels=bool(named_changes or stored_names or created.get("cache_tiers")),
        changes_named_by_the_events=sorted(named_changes),
        stored_levels_named_by_the_events=sorted(stored_names),
        created=created,
        blocks_per_level_with_each_levels_own_page=own_page_counts,
        blocks_per_level_as_main_counts_them=mains_counts,
        json_keys_that_name_a_level=sorted(key for key in json_keys if key.startswith(("cache_tier", "cache_precision"))),
    )


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_kv_events(family):
    kv = dict(SMALL[family], event_buffer_max_size=65536)
    results = run_arms(family, _events, kv=kv, level_mix=FAMILIES[family].pressure_level_mix)
    keys = ["event_kinds", "reused_tokens", "level_index_changes", "stored_at_level_indices",
            "level_index_1_is_off_the_gpu", "events_name_their_levels"]

    def low_levels_counted_with_their_own_page(observation):
        # A low-precision level's entry of the created event is the level's bytes over ITS page.
        counts, own = observation["created"]["num_blocks_per_cache_level"], observation["blocks_per_level_with_each_levels_own_page"]
        low = [index for index, name in enumerate(observation["level_names"]) if name.endswith(".lo")]
        return bool(low) and all(counts[index] == own[index] for index in low)

    # With gpu.lo: every stored block, level change and the created event NAME their levels; a block that the
    # method moved reports gpu.high -> gpu.low (it did NOT leave the GPU), and what pressure took reports a host
    # level by name. The created event has one entry per level, the low ones counted with their own page.
    named = {
        "changes_named_by_the_events": lambda changes: ["gpu.high", "gpu.low"] in [list(pair) for pair in changes]
        and any(pair[0].startswith("gpu.") and pair[1].startswith("host.") for pair in changes)
        and all("" not in pair[0].split(".") + pair[1].split(".") for pair in changes),
        "stored_levels_named_by_the_events": ["gpu.high"],
        "json_keys_that_name_a_level": ["cache_precision", "cache_precisions", "cache_tier", "cache_tiers"],
    }
    problems = judge("KV events", family, results, keys, _pinned("events", family),
                     ["what_level_index_1_is", "changes_as_hardware", "events", "level_names",
                      "changes_named_by_the_events", "created"], require={"first_last_n": named})
    assert not problems, "\n".join(problems)
    with_gpu_lo = results["first_last_n"]
    assert with_gpu_lo["created"]["cache_tiers"] == ["gpu", "gpu", "host", "host"]
    assert with_gpu_lo["created"]["cache_precisions"] == ["high", "low", "high", "low"]
    assert len(with_gpu_lo["created"]["num_blocks_per_cache_level"]) == 4
    assert low_levels_counted_with_their_own_page(with_gpu_lo), with_gpu_lo["created"]
    # The reference, and one precision per hardware: main's events. Kinds, level 0 for a stored block, the two
    # changes "left the GPU" and "came back"; no event and no JSON key names a level; and the created event
    # counts every level as main counts it (the ONE guard of what the levels add to the reports is "a hardware
    # holds both precisions": a cold-page layout publishes what it published before the levels existed).
    for arm in ("nothing", "cold_page"):
        created = results[arm]["created"]["num_blocks_per_cache_level"]
        assert created == results[arm]["blocks_per_level_as_main_counts_them"], (arm, results[arm]["created"])
    reference = results["nothing"]
    assert reference["event_kinds"] == ["Created", "Stored", "Updated"]
    assert reference["level_index_changes"] == [(0, 1), (1, 0)] and reference["stored_at_level_indices"] == [0]
    for arm in ("nothing", "cold_page"):
        assert not results[arm]["events_name_their_levels"] and results[arm]["json_keys_that_name_a_level"] == []
        assert results[arm]["created"]["cache_tiers"] is None


# ---- statistics and metrics ------------------------------------------------------------------------------------------


def _statistics(manager, family, arm):
    """What the executor reads every iteration after a memory-pressure round trip."""
    reused, by_level, fillers, _ = _push_and_reuse(manager, family)
    stats = manager.get_kv_cache_stats()
    used, total = manager.get_primary_block_counts()
    utilization = manager.get_kv_cache_pool_utilization()
    report = manager.get_iteration_stats()
    storage_levels = sorted({int(entry["cacheLevel"]) for entry in report.storage_stats})
    low = manager.get_low_gpu_level_block_counts() if hasattr(manager, "get_low_gpu_level_block_counts") else None
    return dict(
        iteration_statistics_built=True,
        reused_tokens=reused,
        reused_blocks=int(stats.reused_blocks),
        missed_blocks=int(stats.missed_blocks),
        tier_names=list(report.cache_level_tiers),
        level_precisions=list(report.cache_level_precisions),
        allocated_bytes_by_level_entries=len(report.allocated_bytes_by_level),
        allocated_bytes_by_level=list(report.allocated_bytes_by_level),
        gpu_levels_bytes=sum(manager.get_level_allocated_bytes()[: gpu_levels(manager)]),
        rows_with_displaced_pages=sum(1 for entry in report.storage_stats if "transferDisplacedBlocks" in entry),
        utilization_keys=sorted(utilization),
        levels_in_storage_stats=len(storage_levels),
        cached_tokens_by_level_entries=len(report.cached_tokens_by_level),
        cached_tokens_by_level=[int(count) for count in report.cached_tokens_by_level],
        max_num_blocks=int(stats.max_num_blocks),
        primary_total_blocks=int(total),
        allocated_bytes=int(stats.allocated_bytes),
        low_gpu_level_block_counts=low,
        level_names=list(levels(manager)),
    )


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_statistics_and_metrics(family):
    results = run_arms(family, _statistics, kv=SMALL[family], level_mix=FAMILIES[family].pressure_level_mix)
    # (missed_blocks is shown, not compared: it counts the filler prompts, and the arms need different numbers
    # of them to push the prompt out.)
    keys = ["iteration_statistics_built", "reused_tokens", "reused_blocks", "tier_names", "level_precisions",
            "utilization_keys", "levels_in_storage_stats", "max_num_blocks", "allocated_bytes",
            "allocated_bytes_by_level_entries"]

    def both_gpu_levels(observation):
        return lambda value: value == observation["gpu_levels_bytes"] == sum(observation["allocated_bytes_by_level"][:2])

    with_gpu_lo = results.get("first_last_n", {})
    problems = judge("iteration statistics and metrics", family, results, keys, _pinned("statistics", family),
                     ["level_names", "primary_total_blocks", "low_gpu_level_block_counts", "cached_tokens_by_level_entries",
                      "cached_tokens_by_level", "missed_blocks", "allocated_bytes_by_level"],
                     require={"first_last_n": {
                         # allocated_bytes is what the manager holds on the device: both GPU levels.
                         "allocated_bytes": both_gpu_levels(with_gpu_lo),
                         # Every row of the storage statistics says how many pages a transfer displaced there.
                         "rows_with_displaced_pages": positive,
                         "cached_tokens_by_level_entries": 4,
                     }})
    assert not problems, "\n".join(problems)
    for arm in ("nothing", "cold_page"):
        # Nothing configured, and one precision per hardware: main's report (no precision list, no bytes per
        # level, no displaced-pages field).
        assert results[arm]["level_precisions"] == [] and results[arm]["allocated_bytes_by_level"] == []
        assert results[arm]["rows_with_displaced_pages"] == 0
    # The reference: main's names and keys, and counters that count (the prompt's blocks were reused once, and
    # every filler prompt missed).
    reference = results["nothing"]
    assert reference["tier_names"] == ["gpu", "host"] and reference["utilization_keys"] == ["gpu", "host"]
    assert reference["reused_blocks"] > 0 and reference["missed_blocks"] > 0
    assert reference["cached_tokens_by_level_entries"] == 2 and sum(reference["cached_tokens_by_level"]) > 0


# ---- the disk cache --------------------------------------------------------------------------------------------------

DISK_ARMS = ARMS + ("cold_page_raw",)


def _disk(manager, family, arm):
    """A small host level and a disk: the prompt is pushed through the GPU and the host onto the disk and
    reused from there."""
    pages = Pages(manager)
    names = levels(manager)
    reused, by_level, fillers, found = _push_and_reuse(
        manager, family, through=levels_to_empty_for_the_disk(manager), pages=pages
    )
    disk_indices = [index for index, name in enumerate(names) if name.startswith("disk")]
    return dict(
        reused_tokens=reused,
        pushed_out=fillers < MAX_FILLERS,
        reused_from_the_disk=sum(by_level[index] for index in disk_indices) > 0,
        pages_changed=found["changed"],
        pages_present=found["same"] + found["low"],
        pages_missing=found["absent"],
        pages_in_gpu_lo=found["low"],
        tokens_by_level=by_level,
        disk_pages_in_use=[sum(in_use(manager, index)) for index in disk_indices],
        disk_pages_in_use_total=sum(sum(in_use(manager, index)) for index in disk_indices),
        raw_copy_pages=conversions(manager).get("RAW_COPY", 0),
        conversions=conversions(manager),
        fillers=fillers,
        level_names=list(names),
        slots_by_level=slots(manager),
        dropped_for_lack_of_room_by_level=dropped(manager),
    )


DISK_KEYS = ["reused_tokens", "pushed_out", "reused_from_the_disk", "pages_changed", "pages_present", "pages_missing"]
DISK_SHOW = ["level_names", "tokens_by_level", "pages_in_gpu_lo", "disk_pages_in_use", "raw_copy_pages", "conversions",
             "fillers", "slots_by_level", "dropped_for_lack_of_room_by_level"]
DISK = {
    "glm52": dict(max_tokens=1536, host_cache_size=1 << 20, disk_cache_size=256 << 20),
    "dense": dict(max_tokens=1536, host_cache_size=1 << 20, disk_cache_size=256 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=64 << 20, disk_cache_size=3 << 30),
}


@needs_gpu
@pytest.mark.parametrize("option", ["plain", "write_through", "keep_copy_after_restore"])
@pytest.mark.parametrize("family", DISK_FAMILIES)
def test_disk_cache(family, option, tmp_path):
    extra = {"plain": {}, "write_through": dict(disk_write_through=True, disk_io_threads=2),
             "keep_copy_after_restore": dict(disk_keep_copy_after_restore=True)}[option]
    paths = iter(range(100))

    def kv_with(fields):
        def kv(arm):
            directory = tmp_path / f"{arm}-{next(paths)}"
            directory.mkdir()
            return dict(DISK[family], disk_cache_path=str(directory), **fields)

        return kv

    results = run_arms(family, _disk, arms=DISK_ARMS, kv=kv_with(extra), level_mix=FAMILIES[family].pressure_level_mix)
    name = {"plain": "disk cache", "write_through": "disk write-through", "keep_copy_after_restore": "disk: kept copies"}[option]
    reference = results["nothing"]
    # The lossless cold-page arm stores what the reference stores: the same pages on the disk and the same
    # plain copies (so an option that is off in the arm shows).
    same_as_reference = {
        "disk_pages_in_use": reference.get("disk_pages_in_use"),
        "raw_copy_pages": reference.get("raw_copy_pages"),
    }
    problems = judge(name, family, results, DISK_KEYS, _pinned(f"disk_{option}", family), DISK_SHOW,
                     require={"cold_page_raw": same_as_reference})
    assert not problems, "\n".join(problems)
    assert reference["reused_from_the_disk"] and reference["pages_changed"] == 0
    assert reference["reused_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block
    if option != "plain":
        # The option's OWN effect, in every arm: more pages are on the disk than without it (write-through copies
        # every page that leaves the GPU; kept copies stay after a restore).
        plain = run_arms(family, _disk, arms=DISK_ARMS, kv=kv_with({}), level_mix=FAMILIES[family].pressure_level_mix)
        for arm in DISK_ARMS:
            with_option, without = results[arm]["disk_pages_in_use_total"], plain[arm]["disk_pages_in_use_total"]
            assert with_option > without, f"{arm}: {option} keeps {with_option} pages on the disk, plain {without}"


# A disk without a host: pages leave the GPU straight onto the disk and return from it.
for _family, _counts in (("glm52", (8, 0)), ("dsv4", (6, 2)), ("dense", (8, 0))):
    PINNED[("disk_without_a_host", _family)] = {"cold_page": lossy(*_counts)}
DISK_ONLY_LEVELS = {
    "nothing": ("gpu.hi", "disk.hi"),
    "cold_page": ("gpu.hi", "disk.lo"),
    "cold_page_raw": ("gpu.hi", "disk.lo"),
    "first_last_n": ("gpu.hi", "gpu.lo", "disk.hi", "disk.lo"),
}


@needs_gpu
@pytest.mark.parametrize("family", DISK_FAMILIES)
def test_disk_without_a_host(family, tmp_path):
    """``host_cache_size: 0`` with a disk cache. The argument check accepts "a host or a disk" below the GPU for
    cold page offloading, and the manager accepts the same: the levels are built without a host level, pages
    leave the GPU for the disk under pressure and are reused from it."""
    paths = iter(range(100))

    def kv(arm):
        directory = tmp_path / f"{arm}-{next(paths)}"
        directory.mkdir()
        return dict(DISK[family], host_cache_size=0, disk_cache_path=str(directory))

    results = run_arms(family, _disk, arms=DISK_ARMS, kv=kv, level_mix=FAMILIES[family].pressure_level_mix)
    problems = judge("a disk without a host", family, results, DISK_KEYS, _pinned("disk_without_a_host", family),
                     DISK_SHOW, require={"first_last_n": {"pages_in_gpu_lo": positive}})
    assert not problems, "\n".join(problems)
    for arm, expected in DISK_ONLY_LEVELS.items():
        assert tuple(results[arm]["levels"]) == expected, (arm, results[arm]["levels"])
    reference = results["nothing"]
    assert reference["reused_from_the_disk"] and reference["pages_changed"] == 0
    assert reference["reused_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block


# ---- disk prefetch ----------------------------------------------------------------------------------------------------


def _disk_prefetch(manager, family, arm):
    """Main's disk prefetch as the executor calls it (``prefetch_for_context_tokens``) for a request that is
    about to be scheduled: the pages of its prefix that sit on the disk are brought to the host before the
    request is prefilled. ``disk_prefetch_num_reqs`` (how many waiting requests the executor prefetches for)
    is NOT set here: the manager's call is the mechanism; the configuration field is a start-up case."""
    names = levels(manager)
    host = [index for index, name in enumerate(names) if name.startswith("host")]
    disk = [index for index, name in enumerate(names) if name.startswith("disk")]
    blocks = _blocks(family)
    tokens = prompt(family, blocks)
    first = request(1, tokens)
    groups = history_groups(manager, run_prompt(manager, first))
    end(manager, first)
    fillers = push_out(manager, family, blocks_each=blocks, needed=levels_to_empty_for_the_disk(manager),
                       extra=blocks, groups=groups)
    manager.get_iteration_stats()  # reset the per-iteration counters
    second = request(2, tokens + [7, 8, 9])
    restored_before = [sum(int(s.restored_blocks) for s in manager.impl.get_storage_statistics(_level(i))) for i in host]
    answer = bool(manager.prefetch_for_context_tokens([second]))
    torch.cuda.synchronize()
    restored_after = [sum(int(s.restored_blocks) for s in manager.impl.get_storage_statistics(_level(i))) for i in host]
    report = manager.get_iteration_stats()
    cache = prefill(manager, second)
    reused = int(cache.num_committed_tokens)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    finish_context(manager, [second])
    end(manager, second)
    return dict(
        prefetch_answer=answer,
        reused_tokens=reused,
        pushed_out=fillers < MAX_FILLERS,
        tokens_still_read_from_the_disk=sum(by_level[index] for index in disk),
        pages_prefetched_per_host_level=[b - a for a, b in zip(restored_before, restored_after)],
        disk_prefetch_blocks_reported=int(getattr(report, "disk_prefetch_blocks", 0) or 0),
        tokens_by_level=by_level,
        level_names=list(names),
        fillers=fillers,
        dropped_for_lack_of_room_by_level=dropped(manager),
    )


def _level(index):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    return CacheLevel(index)


@needs_gpu
@pytest.mark.parametrize("family", DISK_FAMILIES)
def test_disk_prefetch_call(family, tmp_path):
    paths = iter(range(100))

    def kv(arm):
        directory = tmp_path / f"{arm}-{next(paths)}"
        directory.mkdir()
        return dict(DISK[family], disk_cache_path=str(directory))

    results = run_arms(family, _disk_prefetch, kv=kv, level_mix=FAMILIES[family].pressure_level_mix)
    keys = ["prefetch_answer", "reused_tokens", "pushed_out", "tokens_still_read_from_the_disk"]
    # With both precisions below the GPU: one prefetch per host level; pages arrive in host.hi AND in host.lo.
    both_host_levels = {
        "pages_prefetched_per_host_level": lambda pages: len(pages) == 2 and all(count > 0 for count in pages),
        "tokens_still_read_from_the_disk": 0,
    }
    problems = judge("disk prefetch (the manager's call)", family, results, keys, _pinned("disk_prefetch", family),
                     ["level_names", "pages_prefetched_per_host_level", "disk_prefetch_blocks_reported", "tokens_by_level",
                      "fillers", "dropped_for_lack_of_room_by_level"], require={"first_last_n": both_host_levels})
    assert not problems, "\n".join(problems)
    # The reference: the call brings every disk page of the prefix to the host, the manager reports them, and
    # the prefill then reads nothing from the disk.
    reference = results["nothing"]
    assert reference["prefetch_answer"] and reference["pushed_out"]
    assert reference["tokens_still_read_from_the_disk"] == 0
    assert sum(reference["pages_prefetched_per_host_level"]) == 8 and reference["disk_prefetch_blocks_reported"] == 8
    assert reference["reused_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block


# ---- the pool auto-tuner ----------------------------------------------------------------------------------------------


def _auto_tuner(manager, family, arm):
    """The native auto-tuner with thresholds a short test reaches (no minimum of sampled requests, no
    cool-down, a 2 % tolerance): after a load whose requests use the pool groups in another proportion than
    the initial split, the manager is asked "should the pools be rebalanced" (the executor asks this every
    ``check_interval`` iterations when ``enable_kv_pool_rebalance`` is set), and ``adjust()`` is called as the
    executor would (no request is alive). ``enable_kv_pool_rebalance`` itself is a start-up case."""
    before = [in_use(manager, 0), [int(stats.total) for stats in manager.impl.get_storage_statistics(_level(0))]]
    answers = [bool(manager.impl.need_adjustment)]
    _push_and_reuse(manager, family)
    answers.append(bool(manager.impl.need_adjustment))
    adjusted = None
    if answers[-1]:
        manager.impl.adjust()
        adjusted = [int(stats.total) for stats in manager.impl.get_storage_statistics(_level(0))]
        answers.append(bool(manager.impl.need_adjustment))
    return dict(
        need_adjustment=answers,
        pool_groups_at_level_0=len(before[0]),
        level_0_slots_before=before[1],
        level_0_slots_after_adjust=adjusted,
        level_names=list(levels(manager)),
    )


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_pool_auto_tuner_answer(family):
    from tensorrt_llm.llmapi.llm_args import KvPoolRebalanceConfig

    kv = dict(
        SMALL[family],
        kv_pool_rebalance_config=KvPoolRebalanceConfig(
            min_sampled_kv_caches=0, cooldown_secs=0.0, target_ratio_update_interval=1, ratio_tolerance=0.02
        ),
    )
    if family == "dense":
        # The plain manager has one pool group unless a layer keeps a sliding window.
        kv["max_attention_window"] = [64, 2048]
    results = run_arms(family, _auto_tuner, kv=kv, level_mix=FAMILIES[family].pressure_level_mix)
    problems = judge("pool auto-tuner: the native answer and adjust()", family, results, ["need_adjustment"],
                     _pinned("auto_tuner", family),
                     ["pool_groups_at_level_0", "level_0_slots_before", "level_0_slots_after_adjust", "level_names"])
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    if family in ("dsv4", "k3"):
        # Several pool groups at level 0: after the load the tuner answers "adjust", and adjust() moves slots.
        assert reference["need_adjustment"][:2] == [False, True]
        if family == "dsv4":
            assert reference["level_0_slots_after_adjust"] not in (None, reference["level_0_slots_before"])
    elif family in ("glm52", "dense"):
        # One pool group at level 0: nothing to tune, in any arm (the row says nothing about the tuner here).
        assert reference["pool_groups_at_level_0"] == 1 and reference["need_adjustment"] == [False, False]
