# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the native manager of every level-mix manager is handed the owner's model.

For every mode and layout the Python level plan passes ``LevelRouteConfig(defined_cells_only=True, the pressure
successor of every level, the cells that are not base default)``, and the built native manager's matrix is the
plan's matrix cell by cell (kind and conversion). Real managers of the DSA family (GLM-5.2-like) and DeepSeek-V4;
no model.

What follows from it and is shown here:

* a low-precision GPU level that no method fills is a start-up error;
* a method that moves blocks by transfer defines no pressure cell: with a host that holds low precision only,
  gpu.hi ends its chain, its pages are never quantized by memory pressure, and the scheduler is told that
  suspending a request frees nothing (as with a GPU only);
* nothing falls back: a low page that returns while the low GPU level is full is NOT decoded into gpu.hi; the
  resume fails as a level-0 shortage does and succeeds once the level has room;
* two levels: the layer groups that are never read in gpu.lo hold no slots there.
"""

import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    FIRST_N,
    LAST_N,
    _chunked_provider,
    _dsa_manager,
    _finish_context_step,
    _in_use,
    _Pages,
    _prefill_chunk,
    _request,
    _set_switch,
    _start_generation,
)
from test_level_mix_config import _dsv4_manager, _first_last_n, _kv

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_matrix, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, LevelRouteConfig

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
_KIND = {"FORBIDDEN": "-", "PRESSURE": "P", "ALGORITHM": "A", "BOTH": "B", "RETURN": "R"}
_OP = {"RAW_COPY": "copy", "ENCODE_HIGH": "pack", "DECODE_HIGH": "unpack", "ENCODE_LOW": "enc", "DECODE_LOW": "dec"}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _native_table(native):
    """The native matrix in the spelling of the design note: ``P pack``, ``A enc``, ``R copy``, ``-``, ``.``."""
    return [
        [
            "." if src == dst else ("-" if kind.name == "FORBIDDEN" else f"{_KIND[kind.name]} {_OP[op.name]}")
            for dst, (kind, op) in enumerate(row)
        ]
        for src, row in enumerate(native.transition_matrix())
    ]


def _successors(native):
    result = []
    for level in range(len(native.cache_tier_list)):
        successor = native.eviction_successor(CacheLevel(level))
        result.append(None if successor is None else int(successor))
    return result


def _two_levels():
    policy = {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
    return {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}


def _lrs(**fields):
    policy = {"name": "least_recently_selected", "hot_fraction": 0.0, "period": 2, "max_blocks_per_round": 4}
    return {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": policy, **fields}


# FRAMEWORK.md 3.8. Rows = from, columns = to. P memory pressure, A an algorithm, R a request's return, - not
# defined. Mixed precision (first N / last N) and the hot / cold method define ONE cell, gpu.hi -> gpu.lo "A enc";
# everything else is the base default: pressure to the next deeper level of the page's own precision, the
# return to the shallowest level of its own precision a request reads it in, main's prefetch.
TWO = [[".", "A enc"], ["-", "."]]
# A host that holds low precision only: gpu.hi has no deeper level of its precision and ENDS its chain.
# A host that holds low precision only (SCOPE item 26): the pages the method keeps high are quantized when memory
# pressure takes them (gpu.hi -> gpu.lo, BOTH next to the algorithm's cell); nothing returns to gpu.hi.
LOW_HOST = [[".", "B enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
FOUR = [
    [".", "A enc", "P pack", "-"],
    ["-", ".", "-", "P copy"],
    ["R unpack", "-", ".", "-"],
    ["-", "R copy", "-", "."],
]
SIX = [
    [".", "A enc", "P pack", "-", "-", "-"],
    ["-", ".", "-", "P copy", "-", "-"],
    ["R unpack", "-", ".", "-", "P copy", "-"],
    ["-", "R copy", "-", ".", "-", "P copy"],
    ["R unpack", "-", "A copy", "-", ".", "-"],
    ["-", "R copy", "-", "A copy", "-", "."],
]
# Cold page offloading defines gpu.hi -> host.lo "P enc" and the low levels -> gpu.hi "R dec".
COLD_PAGE = [[".", "P enc"], ["R dec", "."]]
COLD_PAGE_DISK = [[".", "P enc", "-"], ["R dec", ".", "P copy"], ["R dec", "A copy", "."]]
# Cold page without re-quantization defines ONE cell, gpu.hi -> gpu.lo "P enc" (SCOPE item 25: what was quantized
# never returns to gpu.hi; no cell from a low level into gpu.hi).
NO_REQUANT = [[".", "P enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
NO_REQUANT_DISK = [
    [".", "P enc", "-", "-"],
    ["-", ".", "P copy", "-"],
    ["-", "R copy", ".", "P copy"],
    ["-", "R copy", "A copy", "."],
]

CASES = {
    "first_last_n, two levels": (_two_levels(), 0, False, ("gpu.hi", "gpu.lo"), TWO),
    "first_last_n, low host only": (_first_last_n(), 64 << 20, False, ("gpu.hi", "gpu.lo", "host.lo"), LOW_HOST),
    "first_last_n, four levels": (
        _first_last_n(host=0.5), 64 << 20, False, ("gpu.hi", "gpu.lo", "host.hi", "host.lo"), FOUR,
    ),
    "first_last_n, six levels": (
        _first_last_n(host=0.5, disk_lo_fraction=0.5), 8 << 20, True,
        ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo"), SIX,
    ),
    "hot / cold, two levels": (_lrs(), 0, False, ("gpu.hi", "gpu.lo"), TWO),
    "hot / cold, four levels": (
        _lrs(host_lo_fraction=0.5), 64 << 20, False, ("gpu.hi", "gpu.lo", "host.hi", "host.lo"), FOUR,
    ),
    "cold_page": ({"mode": "cold_page"}, 64 << 20, False, ("gpu.hi", "host.lo"), COLD_PAGE),
    "cold_page, disk": ({"mode": "cold_page"}, 8 << 20, True, ("gpu.hi", "host.lo", "disk.lo"), COLD_PAGE_DISK),
    "no_requant_cold_page": (
        {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4}, 64 << 20, False,
        ("gpu.hi", "gpu.lo", "host.lo"), NO_REQUANT,
    ),
    "no_requant_cold_page, disk": (
        {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4}, 8 << 20, True,
        ("gpu.hi", "gpu.lo", "host.lo", "disk.lo"), NO_REQUANT_DISK,
    ),
}


def _check_handed_matrix(manager, names, table):
    """What the plan handed over, and that the built native manager follows it cell by cell."""
    native, plan = manager.impl, manager._level_plan
    matrix = plan.matrix
    assert matrix.names == names
    assert matrix.rows() == table, matrix.table()
    routes = manager.kv_cache_manager_py_config.level_routes
    assert routes is not None and routes.defined_cells_only
    # The pressure successor of EVERY level is written out (none is left to the native generator).
    assert list(routes.successor) == [
        LevelRouteConfig.NONE if level is None else level for level in matrix.successors()
    ]
    handed = [(int(src), int(dst), kind.name.lower()) for src, dst, kind in routes.transitions]
    assert handed == [(src, dst, kind.value) for src, dst, kind in level_mix_matrix.non_default_cells(matrix)]
    assert _native_table(native) == table, _native_table(native)
    assert _successors(native) == list(matrix.successors())
    assert level_mix_matrix.native_differences(matrix, native, kinds=True) == []
    wiring.check_native_levels(native, plan)  # raises when a kind differs
    return handed


@needs_gpu
@pytest.mark.parametrize("case", list(CASES))
def test_native_matrix_is_the_plans_matrix_in_every_mode_and_layout(case, tmp_path):
    level_mix, host_bytes, disk, names, table = CASES[case]
    fields = dict(disk_cache_size=128 << 20, disk_cache_path=str(tmp_path)) if disk else {}
    manager = _dsa_manager(
        kv_cache_config=_kv(level_mix, host_bytes=host_bytes, **fields),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        handed = _check_handed_matrix(manager, names, table)
        print(f"\n{case}: handed cells {handed}; successors {_successors(manager.impl)}")
        if level_mix["mode"] in ("first_last_n", "policy"):
            # The ONE cell the method defines, no cell back up into gpu.hi. With a host that holds low precision
            # only memory pressure takes the same cell (SCOPE item 26): BOTH.
            low_only_host = "host.lo" in names and "host.hi" not in names
            assert handed == [(0, 1, "both" if low_only_host else "algorithm")]
            assert manager.impl.transition(CacheLevel(1), CacheLevel(0))[0].name == "FORBIDDEN"
        ends = _successors(manager.impl)[0] is None
        assert manager._gpu_hi_ends_chain == ends
        if ends:
            assert not manager.can_evict and not manager.has_cache_tier_below_gpu
        else:
            assert manager.can_evict and manager.has_cache_tier_below_gpu
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("levels", ["two", "four"])
def test_deepseek_v4_native_matrix_and_the_unread_layer_groups(levels):
    """DeepSeek-V4, first N / last N. Its sliding-window caches and compressor state are never read in gpu.lo.
    Two levels: gpu.hi ends its chain, so those layer groups hold no slots in gpu.lo (no page of theirs could
    get there) and stay in level 0. Four levels: they pass gpu.lo by into host.hi."""
    policy = {"name": "first_last_n", "first_n": 128, "last_n": 128}
    level_mix = {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}
    host_bytes = 0 if levels == "two" else 1 << 30
    manager = _dsv4_manager(_kv(level_mix, max_tokens=8192, host_bytes=host_bytes), codec.LevelMixRecordCodecProvider())
    try:
        native = manager.impl
        names = ("gpu.hi", "gpu.lo") if levels == "two" else ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        _check_handed_matrix(manager, names, TWO if levels == "two" else FOUR)
        groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
        read = [group for group in groups if native.is_read_in_place_layer_group(group)]
        unread = [group for group in groups if group not in read]
        assert read and unread
        for group in unread:
            assert not native.holds_layer_group(CacheLevel(1), group)
            target = native.pressure_target(CacheLevel(0), group)
            assert (None if target is None else int(target)) == (None if levels == "two" else 2)
        skipped = [list(entry) for entry in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups]
        assert skipped[1] == unread and not any(skipped[level] for level in range(len(names)) if level != 1)
        assert not any("hold slots" in line for line in manager._level_mix_rules["warnings"])
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("host_bytes", [0, 64 << 20])
def test_a_low_gpu_level_that_no_method_fills_is_a_start_up_error(host_bytes):
    """``mode: policy`` with no policy that defines gpu.hi -> gpu.lo, a high-precision host or none: nothing
    would ever put a page into gpu.lo. One sentence, at construction."""
    level_mix = {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": {"name": "none"}}
    with pytest.raises(ValueError, match="no behaviour defines a move into it"):
        manager = _dsa_manager(
            kv_cache_config=_kv(level_mix, host_bytes=host_bytes),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        )
        manager.shutdown()


@needs_gpu
def test_the_startup_check_names_a_cell_whose_kind_differs():
    """``check_native_levels`` compares kinds: a plan whose matrix has another kind in one cell than the built
    native manager is refused with the pair."""
    from dataclasses import replace

    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5)), cold_page_codec_provider=codec.LevelMixRecordCodecProvider()
    )
    try:
        plan = manager._level_plan
        changed = level_mix_matrix.generate_transition_matrix(
            plan.matrix.levels,
            rule="defined_cells",
            cells=[(("gpu.hi", "gpu.lo"), "algorithm"), (("gpu.lo", "gpu.hi"), "algorithm")],
        )
        with pytest.raises(RuntimeError, match="gpu.lo->gpu.hi is forbidden in the native manager, the matrix says algorithm"):
            wiring.check_native_levels(manager.impl, replace(plan, matrix=changed))
    finally:
        manager.shutdown()


def _level_blocks(manager, level):
    return sum(int(group.total) for group in manager.impl.get_storage_statistics(CacheLevel(level)))


def _moved(native):
    """``{(src, dst, cause): pages}`` of the native counters, over the layer groups."""
    moved = {}
    for src, dst, _, cause, pages in native.get_level_counters()["moved"]:
        key = (int(src), int(dst), str(cause))
        moved[key] = moved.get(key, 0) + int(pages)
    return moved


@needs_gpu
def test_a_returning_low_page_is_not_decoded_when_the_low_gpu_level_is_full(monkeypatch):
    """gpu.hi, gpu.lo, host.lo (the variable's ``first_last_n``). Request A is suspended; request B's moved
    blocks take every page of gpu.lo, so the pages A had there go to host.lo by plain copies. A comes back:
    its record pages find no room in gpu.lo. Nothing falls back: they are NOT decoded into gpu.hi, the resume
    fails as a level-0 shortage does, and it succeeds once B has ended (gpu.lo makes room the old way). A's
    kept head and tail never left gpu.hi."""
    logger.set_level("error")
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}", low_fraction="0.3")
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(), max_seq_len=8192, max_batch_size=4, max_num_tokens=8192,
        kv_cache_config=KvCacheConfig(max_gpu_total_bytes=12 << 20, enable_block_reuse=True, host_cache_size=96 << 20),
    )
    try:
        mover, native = manager._level_mix_mover, manager.impl
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.lo")
        assert _native_table(native) == LOW_HOST
        level0, level1 = _level_blocks(manager, 0), _level_blocks(manager, 1)
        kept = FIRST_N // BLOCK + LAST_N // BLOCK
        assert level1 + kept + 24 < level0, (level0, level1)  # B fits level 0 next to A
        pages = _Pages(manager, 20261221)
        blocks_a = 20
        request_a = _request(1, [1000 + token for token in range(blocks_a * BLOCK)], max_new_tokens=400)
        _prefill_chunk(manager, request_a, request_a.prompt_len)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request_a])
        moved_a = blocks_a - kept
        assert _in_use(manager, 1, 0) == moved_a
        _start_generation(request_a)
        assert manager.try_allocate_generation(request_a)
        pages.write_new_blocks(1)
        manager.suspend_request(request_a)
        assert not manager.is_request_active(1)

        # B: its moved blocks are exactly the pages of gpu.lo, so A's pages there go to the host.
        request_b = _request(2, [500000 + token for token in range((level1 + kept) * BLOCK)], max_new_tokens=8)
        _prefill_chunk(manager, request_b, request_b.prompt_len)
        _finish_context_step(manager, [request_b])
        assert manager.get_low_gpu_level_block_counts() == (level1, level1)
        moved = _moved(native)
        assert moved.get((1, 2, "PRESSURE"), 0) >= moved_a
        # Memory pressure never took a page out of gpu.hi: its chain ends there.
        assert not [key for key in moved if key[0] == 0 and key[2] != "ALGORITHM"], moved

        # A comes back while B holds every page of gpu.lo: the resume fails, nothing is decoded.
        assert not manager.try_allocate_generation(request_a)
        assert not manager.is_request_active(1)
        state = mover.state()
        assert state["level0_restored_pages"] == 0 and state["migration_op_pages"]["DECODE_LOW"] == 0
        assert not [key for key in _moved(native) if key[1] == 0], _moved(native)  # nothing came up into gpu.hi

        # B ends: gpu.lo makes room the old way (B's pages fall to host.lo), and A's pages return by plain copies.
        manager.free_resources(request_b)
        assert manager.try_allocate_generation(request_a) and manager.is_request_active(1)
        moved = _moved(native)
        assert moved.get((2, 1, "RETURN"), 0) == moved_a, moved
        state = mover.state()
        assert state["level0_restored_pages"] == 0 and state["migration_op_pages"]["DECODE_LOW"] == 0
        table0, table1 = pages.check([1], blocks_a + 1, exact=False)
        in_low = [block for block in range(blocks_a + 1) if table1[0, block] >= 0]
        assert in_low == list(range(FIRST_N // BLOCK, blocks_a - LAST_N // BLOCK)), in_low
        assert all(table0[0, block] >= 0 for block in range(blocks_a + 1) if block not in in_low)
        # Every low page was encoded once, by the policy's transfer; nothing was quantized by memory pressure.
        encoded = sum(pages for (src, dst, cause), pages in moved.items() if src == 0 and dst == 1)
        assert encoded == state["migration_op_pages"]["ENCODE_LOW"] == moved.get((0, 1, "ALGORITHM"), 0)
        print(f"no fallback: level 0 {level0} blocks, level 1 {level1}; moved by cause {moved}")
        manager.free_resources(request_a)
    finally:
        manager.shutdown()


@needs_gpu
def test_memory_pressure_quantizes_the_kept_pages_with_a_low_only_host(monkeypatch):
    """gpu.hi, gpu.lo, host.lo with first N / last N (SCOPE item 26: "after being compressed only the low
    precision remains; lv1 is read directly"). A request is suspended and gpu.hi is put under pressure by other
    prompts. The full committed blocks the method kept high are quantized when memory pressure takes them
    (gpu.hi -> gpu.lo, once) and go on to the host by plain copies; nothing is dropped, nothing is decoded. When
    the request comes back, its committed blocks are read in gpu.lo and the block it still writes is in gpu.hi."""
    logger.set_level("error")
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}", low_fraction="0.3")
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(), max_seq_len=8192, max_batch_size=4, max_num_tokens=8192,
        kv_cache_config=KvCacheConfig(max_gpu_total_bytes=12 << 20, enable_block_reuse=True, host_cache_size=96 << 20),
    )
    try:
        mover, native = manager._level_mix_mover, manager.impl
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.lo") and not manager._gpu_hi_ends_chain
        assert manager.can_evict
        level0 = _level_blocks(manager, 0)
        kept = FIRST_N // BLOCK + LAST_N // BLOCK
        pages = _Pages(manager, 20261222)
        blocks_a = 20
        request_a = _request(1, [1000 + token for token in range(blocks_a * BLOCK)], max_new_tokens=400)
        _prefill_chunk(manager, request_a, request_a.prompt_len)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request_a])
        _start_generation(request_a)
        assert manager.try_allocate_generation(request_a)
        pages.write_new_blocks(1)
        manager.suspend_request(request_a)

        # Fillers: each takes 12 blocks of gpu.hi for a moment (8 of them move to gpu.lo, 4 stay) and ends.
        fillers = 3 * level0 // kept
        for index in range(fillers):
            request_id = 100 + index
            filler = _request(request_id, [100000 * request_id + token for token in range(12 * BLOCK)])
            _prefill_chunk(manager, filler, 12 * BLOCK)
            _finish_context_step(manager, [filler])
            manager.free_resources(filler)
        torch.cuda.synchronize()
        moved = _moved(native)
        dropped = sum(int(count) for level, _, count in native.get_level_counters()["dropped"] if int(level) == 0)
        print(f"low-only host: {fillers} fillers; moved by cause {moved}; dropped from gpu.hi {dropped}")
        assert dropped == 0, "a page memory pressure takes out of gpu.hi is quantized, not dropped"
        # Out of gpu.hi by the policy's transfer and by memory pressure (the kept blocks), into low precision.
        out_of_hot = {key: pages for key, pages in moved.items() if key[0] == 0}
        assert moved.get((0, 1, "ALGORITHM"), 0) > 0 and moved.get((0, 1, "PRESSURE"), 0) > 0, moved
        assert all(key[2] in ("ALGORITHM", "PRESSURE") for key in out_of_hot), moved
        assert not [key for key in moved if key[1] == 0], moved  # nothing came back into gpu.hi
        ops = mover.state()["migration_op_pages"]
        assert ops["ENCODE_LOW"] == sum(out_of_hot.values()) and ops["DECODE_LOW"] == 0  # each page once

        assert manager.try_allocate_generation(request_a) and manager.is_request_active(1)
        table0, table1 = pages.check([1], blocks_a + 1, exact=False)
        in_low = [block for block in range(blocks_a + 1) if table1[0, block] >= 0]
        # The middle the algorithm moved, and whatever of the kept head and tail memory pressure took: read in
        # gpu.lo. The block the request still writes is in gpu.hi.
        assert set(range(FIRST_N // BLOCK, blocks_a - LAST_N // BLOCK)) <= set(in_low), in_low
        assert len(in_low) > blocks_a - FIRST_N // BLOCK - LAST_N // BLOCK, in_low
        assert table0[0, blocks_a] >= 0 and blocks_a not in in_low
        assert mover.state()["migration_op_pages"]["DECODE_LOW"] == 0
        assert tuple(native.device_level_moves())[1] == 0
        manager.free_resources(request_a)
    finally:
        manager.shutdown()
