# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the owner's model is the only rule, on real managers (roadmap steps 8 and 9; the native flip).

Real managers of the DSA family (GLM-5.2-like) and DeepSeek-V4; no model.

* The native defaults are the owner's model: a native manager built by hand from a precision list gets the base
  default only (pressure within one precision, the return to the shallowest usable level of the page's own
  precision, prefetch below the GPU); a list with a low level and no cell of a method is a start-up error; the
  two switches of the old rule are refused.
* Between gpu.hi and gpu.lo a page moves only through a cell a METHOD passes in its matrix (the owner, 2026-12-02
  13:15Z, 13:19Z, 15:17Z; SCOPE items 21, 22, 24): the base default has no cell there and nothing implicit moves a
  page; a method's cell there may have any kind. ``no_requant_cold_page`` (memory pressure quantizes gpu.hi ->
  gpu.lo, once; gpu.lo -> host.lo and back by plain copies; a decode into gpu.hi only for a page a request still
  writes) is a method like the others: its levels, its matrix and its moves by cause on the real classes. A
  manager without a method on a level list with gpu.lo is an error at construction. With first N / last N memory
  pressure moves nothing between the two GPU levels.
* The reuse cut (roadmap step 9): a prefix that ends inside a block whose page sits in gpu.lo is cut at the block
  boundary before it, where Python chooses the reuse length; nothing is decoded. A method that defines the
  decode return (cold page offloading) keeps its partial reuse.
* ``codec_keeps_bytes`` is answered by the Python codec providers.
"""

import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    FIRST_N,
    LAST_N,
    _dsa_manager,
    _finish_context_step,
    _prefill_chunk,
    _request,
)
from test_level_mix_config import _dsv4_manager, _first_last_n, _kv

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_matrix, level_mix_reuse, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    CacheLevel,
    CachePrecision,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    HotPressurePreference,
    LevelRouteConfig,
    TransitionKind,
    generate_transition_matrix,
)

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _kinds(matrix):
    return [[kind.name for kind, _ in row] for row in matrix]


def _moved(native):
    return {(int(src), int(dst), str(cause)): int(pages) for src, dst, _, cause, pages in native.get_level_counters()["moved"]}


# ---- the native defaults (no manager is built) ---------------------------------------------------------------------


@needs_gpu
def test_the_native_default_is_the_base_default():
    gpu, gpu_lo = GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20, read_in_place=True)
    host_hi, host_lo = HostCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)
    routes = LevelRouteConfig()
    assert routes.defined_cells_only is True and routes.keep_precision_falls_into_gpu_low is False
    assert routes.hot_pressure == HotPressurePreference.KEEP_PRECISION and routes.transitions == []
    # Only high levels: the base default is main (pressure to the next level, return to level 0).
    assert _kinds(generate_transition_matrix([gpu, host_hi], [HIGH, HIGH])) == [
        ["FORBIDDEN", "PRESSURE"],
        ["RETURN", "FORBIDDEN"],
    ]
    # A low level and no cell of a method: nothing fills it, nothing comes back from it.
    with pytest.raises(ValueError, match="low-precision GPU level that nothing fills"):
        generate_transition_matrix([gpu, gpu_lo], [HIGH, LOW])
    with pytest.raises(ValueError, match="has no return entry"):
        generate_transition_matrix([gpu, host_lo], [HIGH, LOW])
    # The method's cells: first N / last N on four levels. Pressure and return stay within one precision; no
    # cell from a low level to gpu.hi exists.
    four = generate_transition_matrix(
        [gpu, gpu_lo, host_hi, host_lo],
        [HIGH, LOW, HIGH, LOW],
        LevelRouteConfig(transitions=[(0, 1, TransitionKind.ALGORITHM)]),
    )
    assert _kinds(four) == [
        ["FORBIDDEN", "ALGORITHM", "PRESSURE", "FORBIDDEN"],
        ["FORBIDDEN", "FORBIDDEN", "FORBIDDEN", "PRESSURE"],
        ["RETURN", "FORBIDDEN", "FORBIDDEN", "FORBIDDEN"],
        ["FORBIDDEN", "RETURN", "FORBIDDEN", "FORBIDDEN"],
    ]
    # The old rule is gone, and "demote first" is a method's statement that needs the method's cell.
    for refused, sentence in (
        (LevelRouteConfig(defined_cells_only=False), "defined_cells_only=False is gone"),
        (LevelRouteConfig(keep_precision_falls_into_gpu_low=True), "keep_precision_falls_into_gpu_low=True is gone"),
        (LevelRouteConfig(hot_pressure=HotPressurePreference.DEMOTE_FIRST), "DEMOTE_FIRST without the method's cell"),
    ):
        with pytest.raises(ValueError, match=sentence):
            generate_transition_matrix([gpu, host_hi], [HIGH, HIGH], refused)
    # Between the two GPU levels the base default has no cell (above: a gpu.lo that no cell fills is an error); a
    # cell a method passes there may have ANY kind (SCOPE item 24).
    returns = [(1, 0, TransitionKind.RETURN), (2, 0, TransitionKind.RETURN)]
    for cells, hot, low in (
        ([(0, 1, TransitionKind.PRESSURE)] + returns, "PRESSURE", "RETURN"),
        ([(0, 1, TransitionKind.BOTH)] + returns, "BOTH", "RETURN"),
        ([(0, 1, TransitionKind.ALGORITHM), (1, 0, TransitionKind.RETURN)], "ALGORITHM", "RETURN"),
        ([(0, 1, TransitionKind.ALGORITHM), (1, 0, TransitionKind.ALGORITHM)], "ALGORITHM", "ALGORITHM"),
        ([(0, 1, TransitionKind.ALGORITHM)], "ALGORITHM", "FORBIDDEN"),
    ):
        kinds = _kinds(
            generate_transition_matrix([gpu, gpu_lo, host_lo], [HIGH, LOW, LOW], LevelRouteConfig(transitions=cells))
        )
        assert (kinds[0][1], kinds[1][0]) == (hot, low), (cells, kinds)
    page_pressure = _kinds(
        generate_transition_matrix(
            [gpu, gpu_lo, host_hi, host_lo],
            [HIGH, LOW, HIGH, LOW],
            LevelRouteConfig(transitions=[(0, 1, TransitionKind.PAGE_PRESSURE)]),
        )
    )
    assert page_pressure[0][:3] == ["FORBIDDEN", "PAGE_PRESSURE", "PRESSURE"] and page_pressure[1][0] == "FORBIDDEN"


# ---- SCOPE item 24: no_requant_cold_page is a method like the others ------------------------------------------------

# (The mode needs a level below the GPU: the arguments refuse it with host_cache_size 0 and no disk cache.)
NO_REQUANT = [[".", "P enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]
# DeepSeek-V4: the sliding-window layer groups are not read in gpu.lo (their pages pass it by and keep their bytes
# below the GPU), so host.lo returns to gpu.hi for them; gpu.lo never does.
NO_REQUANT_WINDOWS = [[".", "P enc", "-"], ["-", ".", "P copy"], ["R dec", "R copy", "."]]


def _moved_by_cause(native):
    """Pages moved, as {(source level, destination level, cause): pages}, summed over the layer groups."""
    moved = {}
    for src, dst, _, cause, pages in native.get_level_counters()["moved"]:
        key = (int(src), int(dst), str(cause))
        moved[key] = moved.get(key, 0) + int(pages)
    return {key: pages for key, pages in moved.items() if pages}


def _no_requant_manager(family, host_bytes):
    if family == "dsa":
        return _dsa_manager(
            kv_cache_config=_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=host_bytes),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        )
    return _dsv4_manager(
        _kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4}, max_tokens=4096, host_bytes=host_bytes),
        codec.LevelMixRecordCodecProvider(),
    )


@needs_gpu
@pytest.mark.parametrize(
    "family, host_bytes, names, table",
    [
        ("dsa", 64 << 20, ("gpu.hi", "gpu.lo", "host.lo"), NO_REQUANT),
        ("deepseek_v4", 3 << 30, ("gpu.hi", "gpu.lo", "host.lo"), NO_REQUANT_WINDOWS),
    ],
    ids=["dsa-gpu+host", "deepseek_v4-gpu+host"],
)
def test_cold_page_without_requantization_builds_its_levels_and_its_matrix(family, host_bytes, names, table):
    """``no_requant_cold_page`` on the two target classes (``DSACacheManagerV2``, ``DeepseekV4CacheManager``): the
    levels, and the matrix the plan hands over and the native manager follows cell by cell. The method's ONE cell:
    gpu.hi -> gpu.lo under memory pressure (quantize). No cell leads from gpu.lo into gpu.hi (SCOPE item 25); on
    DeepSeek-V4 host.lo -> gpu.hi exists for the layer groups that are not read in gpu.lo. The rest is the base
    default."""
    manager = _no_requant_manager(family, host_bytes)
    try:
        native, plan = manager.impl, manager._level_plan
        matrix = plan.matrix
        print(f"\n{family}, host {host_bytes}: levels {matrix.names}\n{matrix.table()}")
        assert matrix.names == names and matrix.rows() == table, matrix.table()
        assert native.read_in_place_level == 1
        assert native.transition(CacheLevel(0), CacheLevel(1))[0] == TransitionKind.PRESSURE
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        routes = manager.kv_cache_manager_py_config.level_routes
        assert routes.defined_cells_only
        handed = sorted((int(src), int(dst), kind.name) for src, dst, kind in routes.transitions)
        windows = [(2, 0, "RETURN")] if family == "deepseek_v4" else []
        assert handed == sorted([(0, 1, "PRESSURE")] + windows), handed
        assert level_mix_matrix.native_differences(matrix, native, kinds=True) == []
        wiring.check_native_levels(native, plan)  # raises when a kind differs
        # Level by level, where memory pressure sends the pages: gpu.hi -> gpu.lo -> host.lo.
        assert [tuple(order) for order in plan.pressure_order] == [
            tuple(range(level + 1, len(names))) for level in range(len(names))
        ]
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["dsa", "deepseek_v4"])
def test_a_manager_without_a_method_on_a_level_list_with_gpu_lo_is_an_error_at_construction(family):
    """The base default (a manager without a method: the traditional pressure eviction) produces no cell between
    the two GPU levels and changes no precision, so nothing would ever fill gpu.lo: refused when the manager is
    built, on both target classes."""
    level_mix = {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": {"name": "none"}}
    with pytest.raises(ValueError, match="no behaviour defines a move into it"):
        if family == "dsa":
            manager = _dsa_manager(
                kv_cache_config=_kv(level_mix, host_bytes=64 << 20),
                cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
            )
        else:
            manager = _dsv4_manager(
                _kv(level_mix, max_tokens=4096, host_bytes=3 << 30), codec.LevelMixRecordCodecProvider()
            )
        manager.shutdown()


def _fill_until(manager, first_id, done, blocks_each=12, limit=200):
    """Prefill and end distinct filler requests (memory pressure) until ``done()`` says so."""
    request_id = first_id
    while not done():
        assert request_id - first_id < limit, "the fillers never produced the expected moves"
        _prefill_and_end(manager, request_id, [100000 * request_id + token for token in range(blocks_each * BLOCK)])
        request_id += 1
    return request_id


def _reuse(manager, request_id, tokens, prefix_tokens):
    """A request with ``prefix_tokens`` of the prompt and then other tokens, prefilled in one chunk and ended.
    Returns how many tokens it reused."""
    second_tokens = tokens[:prefix_tokens] + [900000 + 1000 * request_id + token for token in range(BLOCK)]
    second = _request(request_id, second_tokens)
    _prefill_chunk(manager, second, len(second_tokens))
    reused = int(manager.kv_cache_map[request_id].num_committed_tokens)
    _finish_context_step(manager, [second])
    manager.free_resources(second)
    return reused


@needs_gpu
def test_cold_page_without_requantization_moves_pages_only_along_its_cells():
    """``no_requant_cold_page`` on a real ``DSACacheManagerV2`` under memory pressure, by cause: the pages go
    gpu.hi -> gpu.lo by the method's pressure cell (quantized once), gpu.lo -> host.lo by plain copies, and come
    back host.lo -> gpu.lo by plain copies, where they are read. Nothing is decoded (SCOPE item 25): a prefix that
    ends inside a low block is reused up to the block boundary and the rest of that block is computed again."""
    manager = _no_requant_manager("dsa", 64 << 20)
    try:
        native = manager.impl
        blocks = 12
        tokens = list(range(1000, 1000 + blocks * BLOCK))
        # No policy: the prompt stays in gpu.hi when its request ends.
        assert set(_prefill_and_end(manager, 1, tokens)) == {0}
        assert _moved_by_cause(native) == {}
        # Memory pressure: fillers until the prompt's blocks have left the GPU.
        _fill_until(manager, 100, lambda: _moved_by_cause(native).get((1, 2, "PRESSURE"), 0) >= blocks)
        pushed, ops = _moved_by_cause(native), native.migration_op_pages()
        print(f"\nno_requant_cold_page after the fillers: moved {pushed}; conversions {dict(ops)}")
        assert set(pushed) == {(0, 1, "PRESSURE"), (1, 2, "PRESSURE")}, pushed
        assert pushed[(0, 1, "PRESSURE")] >= pushed[(1, 2, "PRESSURE")] >= blocks
        assert ops["ENCODE_LOW"] == pushed[(0, 1, "PRESSURE")], "quantized once, on the way gpu.hi -> gpu.lo"
        assert ops["RAW_COPY"] == pushed[(1, 2, "PRESSURE")], "gpu.lo -> host.lo: plain copies"
        assert ops["DECODE_LOW"] == 0
        # A prefix that ends at a block boundary: the blocks come back host.lo -> gpu.lo by plain copies and are
        # read there. Nothing is decoded, nothing is quantized again.
        assert _reuse(manager, 2, tokens, 8 * BLOCK) == 8 * BLOCK
        back, ops_back = _moved_by_cause(native), native.migration_op_pages()
        print(f"no_requant_cold_page after the reuse of 8 blocks: moved {back}; conversions {dict(ops_back)}")
        assert back.get((2, 1, "RETURN"), 0) == 8, back
        assert ops_back["DECODE_LOW"] == 0
        assert not [key for key in back if key[1] == 0], back  # nothing came up into gpu.hi
        # A prefix that ends INSIDE a low block: the reuse is cut at the block boundary before it (5 blocks) and
        # the rest is computed again. No private copy of the low page, no decode, no page into gpu.hi.
        assert _reuse(manager, 3, tokens, 5 * BLOCK + BLOCK // 2) == 5 * BLOCK
        partial, ops_partial = _moved_by_cause(native), native.migration_op_pages()
        print(f"no_requant_cold_page after the partly reused block: moved {partial}; conversions {dict(ops_partial)}")
        assert ops_partial["DECODE_LOW"] == 0, dict(ops_partial)
        assert tuple(native.device_level_moves())[1] == 0
        assert not [key for key in partial if key[1] == 0], partial
        # Lowering precision stayed the pressure cell's: no algorithm moved a page.
        assert not [key for key in partial if key[2] == "ALGORITHM"], partial
    finally:
        manager.shutdown()


@needs_gpu
def test_first_last_n_memory_pressure_moves_nothing_between_the_gpu_levels():
    """First N / last N on four levels (a real ``DSACacheManagerV2``): the method's one cell gpu.hi -> gpu.lo is
    the algorithm's. Under memory pressure each GPU level sends its own pages down its own chain (gpu.hi ->
    host.hi, gpu.lo -> host.lo); nothing is quantized or decoded by pressure and nothing moves between gpu.hi and
    gpu.lo but the algorithm's blocks."""
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5), host_bytes=64 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        native = manager.impl
        assert native.transition(CacheLevel(0), CacheLevel(1))[0] == TransitionKind.ALGORITHM
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        blocks = 12
        tokens = list(range(3000, 3000 + blocks * BLOCK))
        levels = _prefill_and_end(manager, 1, tokens)
        assert 0 in levels and 1 in levels, levels
        by_algorithm = _moved_by_cause(native)
        assert set(by_algorithm) == {(0, 1, "ALGORITHM")}, by_algorithm
        _fill_until(
            manager,
            100,
            lambda: _moved_by_cause(native).get((0, 2, "PRESSURE"), 0) > 0
            and _moved_by_cause(native).get((1, 3, "PRESSURE"), 0) > 0,
        )
        moved, ops = _moved_by_cause(native), native.migration_op_pages()
        print(f"\nfirst N / last N, four levels, under memory pressure: moved {moved}; conversions {dict(ops)}")
        between = {key: pages for key, pages in moved.items() if set(key[:2]) == {0, 1}}
        assert set(between) == {(0, 1, "ALGORITHM")}, moved  # only the algorithm's cell, never pressure
        assert ops["ENCODE_LOW"] == between[(0, 1, "ALGORITHM")] and ops["DECODE_LOW"] == 0
        assert not [key for key in moved if key[2] == "PRESSURE" and key[:2] not in ((0, 2), (1, 3))], moved
    finally:
        manager.shutdown()


# ---- roadmap step 9: the reuse cut ---------------------------------------------------------------------------------


def _prefill_and_end(manager, request_id, tokens):
    """One request prefills ``tokens`` in one chunk, its step ends (the method moves blocks), and it is freed."""
    request = _request(request_id, tokens)
    _prefill_chunk(manager, request, len(tokens))
    _finish_context_step(manager, [request])
    cache = manager.kv_cache_map[request_id]
    levels = [int(level) for level in cache.get_page_info(_history_group(manager))["level"]]
    manager.free_resources(request)
    return levels


def _history_group(manager):
    native = manager.impl
    groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
    read = [group for group in groups if native.is_read_in_place_layer_group(group)]
    return read[0] if read else 0


@needs_gpu
def test_a_reuse_that_ends_inside_a_low_block_is_cut_at_the_block_boundary():
    """First N / last N on gpu.hi + gpu.lo: the blocks between the kept head and tail sit in gpu.lo. A second
    request whose prefix ends in the MIDDLE of such a block reuses the prompt up to that block's boundary and
    computes the rest again: no low page is decoded into gpu.hi (the cell gpu.lo -> gpu.hi is not defined), so
    nothing is quantized twice. A prefix that ends at a block boundary, or inside a block of gpu.hi, is reused
    whole."""
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "first_last_n", "gpu_lo_fraction": 0.5,
                             "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}}, host_bytes=0),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        native = manager.impl
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        blocks = 12
        tokens = list(range(1000, 1000 + blocks * BLOCK))
        levels = _prefill_and_end(manager, 1, tokens)
        low = [block for block, level in enumerate(levels) if level == 1]
        high = [block for block, level in enumerate(levels) if level == 0]
        assert low and high and 0 in high, levels
        decoded_before = native.migration_op_pages()["DECODE_LOW"]

        def reused_by(request_id, prefix_tokens):
            """A second request with this much of the prompt and then other tokens: prefilled (its cache is
            created with the match and resumed, so a private copy of a partly reused block would be made now),
            then ended. Returns how many tokens it reused."""
            second_tokens = tokens[:prefix_tokens] + [900000 + token for token in range(BLOCK)]
            second = _request(request_id, second_tokens)
            _prefill_chunk(manager, second, len(second_tokens))
            cache = manager.kv_cache_map[request_id]
            reused = int(cache.num_committed_tokens)
            # Nothing is left to cut.
            assert level_mix_reuse.reuse_cut(manager, cache) is None
            _finish_context_step(manager, [second])
            manager.free_resources(second)
            return reused

        middle = low[len(low) // 2]
        # Inside a low block: cut at its boundary.
        assert reused_by(2, middle * BLOCK + BLOCK // 2) == middle * BLOCK
        # At the boundary of a low block: reused as it is (the block before is read in gpu.lo where it lies).
        assert reused_by(3, middle * BLOCK) == middle * BLOCK
        # Inside a block of gpu.hi (the kept head): reused up to the token, as on main.
        assert reused_by(4, BLOCK // 2) == BLOCK // 2
        assert native.migration_op_pages()["DECODE_LOW"] == decoded_before == 0
        assert not [key for key in _moved(native) if key[1] == 0], _moved(native)  # nothing came up into gpu.hi
    finally:
        manager.shutdown()


@needs_gpu
def test_a_method_that_defines_the_decode_return_keeps_its_partial_reuse():
    """Cold page offloading (gpu.hi, host.lo): the method defined host.lo -> gpu.hi as a return that decodes, so
    no reuse is ever cut (``reuse_cut`` looks for a low level WITHOUT a return to gpu.hi). Shown here with the
    prompt still in gpu.hi: a prefix that ends inside a block is reused up to its last token, as on main."""
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "cold_page"}, host_bytes=64 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        native = manager.impl
        assert native.read_in_place_level is None
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.RETURN
        # reuse_cut answers None whatever the cache holds: no low level without a return to level 0 exists.
        tokens = list(range(2000, 2000 + 6 * BLOCK))
        _prefill_and_end(manager, 1, tokens)
        second_tokens = tokens[: 3 * BLOCK + BLOCK // 2] + [900000 + token for token in range(BLOCK)]
        second = _request(2, second_tokens)
        _prefill_chunk(manager, second, len(second_tokens))
        cache = manager.kv_cache_map[2]
        assert int(cache.num_committed_tokens) == 3 * BLOCK + BLOCK // 2
        assert level_mix_reuse.reuse_cut(manager, cache) is None
        _finish_context_step(manager, [second])
        manager.free_resources(second)
    finally:
        manager.shutdown()


# ---- roadmap step 9: keepsBytes answered by the Python codec providers ---------------------------------------------


@needs_gpu
def test_codec_keeps_bytes_is_answered_by_the_python_codec_providers():
    """GLM-5.2-like: the one life cycle is converted into records (False). DeepSeek-V4: the window-less history
    is converted (False); the sliding-window caches and the compressor state are not laid out by the codec and
    are stored as they are (True)."""
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5)), cold_page_codec_provider=codec.LevelMixRecordCodecProvider()
    )
    try:
        native = manager.impl
        group = _history_group(manager)
        assert native.codec_keeps_bytes(group, 1) is False and native.codec_keeps_bytes(group, 3) is False
        assert native.codec_keeps_bytes(group, 2) is True  # host.hi: the lossless default
        assert native.codec_keeps_bytes(group) is False
    finally:
        manager.shutdown()
    policy = {"name": "first_last_n", "first_n": 128, "last_n": 128}
    level_mix = {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}
    manager = _dsv4_manager(_kv(level_mix, max_tokens=8192, host_bytes=1 << 30), codec.LevelMixRecordCodecProvider())
    try:
        native = manager.impl
        groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
        read = [group for group in groups if native.is_read_in_place_layer_group(group)]
        unread = [group for group in groups if group not in read]
        assert read and unread
        host_lo = 3
        for group in read:
            assert native.codec_keeps_bytes(group, host_lo) is False
        for group in unread:
            assert native.codec_keeps_bytes(group, host_lo) is True
    finally:
        manager.shutdown()
