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
"""Bindings of the general level mechanisms of KV cache manager V2.

The transition matrix (who may take each ordered pair of cache levels), the general page transfer of an
algorithm, priority hints on existing pages, page information, and the counters of what changed level and why.
The rules themselves are tested natively (kvCacheManagerV2LevelTableTest, suite KvCacheManagerV2TransitionTest).
"""

import copy
import dataclasses

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    AttnLifeCycle,
    BufferConfig,
    CachePrecision,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    HotPressurePreference,
    KVCacheManager,
    KVCacheManagerConfig,
    LevelRouteConfig,
    MigrationOp,
    ReuseScope,
    TransferResult,
    TransitionKind,
    _introspection,
    generate_transition_matrix,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
KIND_LETTER = {
    TransitionKind.PRESSURE: "P",
    TransitionKind.ALGORITHM: "A",
    TransitionKind.BOTH: "B",
    TransitionKind.RETURN: "R",
}
OP_NAME = {
    MigrationOp.RAW_COPY: "copy",
    MigrationOp.ENCODE_HIGH: "pack",
    MigrationOp.ENCODE_LOW: "enc",
    MigrationOp.DECODE_HIGH: "unpack",
    MigrationOp.DECODE_LOW: "dec",
}


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _render(matrix) -> list:
    """One string per source level: '.' the level itself, '-' forbidden, else '<kind>:<conversion>'."""
    rows = []
    for src, row in enumerate(matrix):
        cells = []
        for dst, (kind, op) in enumerate(row):
            if src == dst:
                cells.append(".")
            elif kind == TransitionKind.FORBIDDEN:
                cells.append("-")
            else:
                cells.append(f"{KIND_LETTER[kind]}:{OP_NAME[op]}")
        rows.append(" ".join(cells))
    return rows


def _four_tiers(gpu_lo_quota: int = 8 << 20):
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=gpu_lo_quota, read_in_place=True),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def _config(tiers, precisions=None, routes=None, **kwargs) -> KVCacheManagerConfig:
    if precisions is not None:
        kwargs["cache_tier_precisions"] = precisions
    if routes is not None:
        kwargs["level_routes"] = routes
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ],
        max_util_for_resume=1.0,
        **kwargs,
    )


#: Mixed precision first N / last N: the method's one cell, gpu.hi -> gpu.lo by the algorithm.
FIRST_LAST_N = [(0, 1, TransitionKind.ALGORITHM)]


def _every_cell_four() -> LevelRouteConfig:
    """Four levels with every cell the rules allow, for the tests of the mechanisms: the algorithm's cell
    gpu.hi -> gpu.lo, and an algorithm may also send level-0 pages straight to host.lo (one encode). The rest
    is the base default: host.hi returns to level 0, host.lo to gpu.lo by a plain copy. Between gpu.hi and
    gpu.lo there is only the algorithm's cell."""
    return LevelRouteConfig(
        transitions=[
            (0, 1, TransitionKind.ALGORITHM),
            (0, 3, TransitionKind.ALGORITHM),
        ]
    )


def test_generate_transition_matrix_needs_no_manager() -> None:
    gpu_host = [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]
    # Main's tier lists (no precision list) are what main's manager does, unchanged. The traditional manager:
    # the chain is the next level, the way back ends at level 0.
    assert _render(generate_transition_matrix(gpu_host)) == [". P:pack", "R:unpack ."]
    # Main's cold page (a codec, no precision list): lowering precision is also an algorithm's cell.
    assert _render(generate_transition_matrix(gpu_host, has_codec=True)) == [". B:enc", "R:dec ."]

    # A precision list: THE BASE DEFAULT plus the cells a method passes. With only HIGH levels it is main.
    assert _render(generate_transition_matrix(gpu_host, [HIGH, HIGH])) == [". P:pack", "R:unpack ."]
    routes = LevelRouteConfig()
    assert routes.defined_cells_only is True and routes.keep_precision_falls_into_gpu_low is False
    four = [HIGH, LOW, HIGH, LOW]
    # No cell changes a precision by itself, so a list with a LOW level is not valid without a method's cells.
    with pytest.raises(ValueError, match="nothing fills"):
        generate_transition_matrix(_four_tiers(), four)
    with pytest.raises(ValueError, match="has no return entry"):
        generate_transition_matrix(gpu_host, [HIGH, LOW])
    # Mixed precision first N / last N: the one cell. Pressure and return stay within one precision.
    mixed_precision = LevelRouteConfig(transitions=FIRST_LAST_N)
    assert _render(generate_transition_matrix(_four_tiers(), four, mixed_precision)) == [
        ". A:enc P:pack -",
        "- . - P:copy",
        "R:unpack - . -",
        "- R:copy - .",
    ]
    two = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20, read_in_place=True)]
    assert _render(generate_transition_matrix(two, [HIGH, LOW], mixed_precision)) == [". A:enc", "- ."]
    # Cold page offloading: the method passes "pressure quantizes" and "the return decodes".
    cold_page = LevelRouteConfig(transitions=[(0, 1, TransitionKind.PRESSURE), (1, 0, TransitionKind.RETURN)])
    assert _render(generate_transition_matrix(gpu_host, [HIGH, LOW], cold_page)) == [". P:enc", "R:dec ."]
    # A method's entry replaces the kind of one pair; the conversion is fixed by the two levels.
    routes = LevelRouteConfig(transitions=FIRST_LAST_N + [(0, 3, TransitionKind.FORBIDDEN), (0, 2, TransitionKind.BOTH)])
    assert routes.transitions == FIRST_LAST_N + [(0, 3, TransitionKind.FORBIDDEN), (0, 2, TransitionKind.BOTH)]
    assert copy.copy(routes) == routes and copy.deepcopy(routes) == routes
    assert _render(generate_transition_matrix(_four_tiers(), four, routes))[0] == ". A:enc B:pack -"
    # An algorithm may define the decode gpu.lo -> gpu.hi (hot / cold).
    hot_cold = LevelRouteConfig(transitions=FIRST_LAST_N + [(1, 0, TransitionKind.ALGORITHM)])
    assert _render(generate_transition_matrix(two, [HIGH, LOW], hot_cold)) == [". A:enc", "A:dec ."]

    # Refusals are ValueError with one sentence.
    # The old generation rule is gone.
    with pytest.raises(ValueError, match="defined_cells_only=False is gone"):
        generate_transition_matrix(two, [HIGH, LOW], LevelRouteConfig(defined_cells_only=False, transitions=FIRST_LAST_N))
    with pytest.raises(ValueError, match="keep_precision_falls_into_gpu_low=True is gone"):
        generate_transition_matrix(
            two, [HIGH, LOW], LevelRouteConfig(keep_precision_falls_into_gpu_low=True, transitions=FIRST_LAST_N)
        )
    # "Demote first" without the method's pressure cell out of level 0.
    with pytest.raises(ValueError, match="DEMOTE_FIRST without the method's cell"):
        generate_transition_matrix(
            _four_tiers(), four, LevelRouteConfig(hot_pressure=HotPressurePreference.DEMOTE_FIRST, transitions=FIRST_LAST_N)
        )
    # SCOPE items 21, 22, 24: between gpu.hi and gpu.lo a page moves only through a cell a METHOD passes; the
    # base default has none there (a list with a gpu.lo and no cell that fills it is an error, above), and a
    # passed cell may have ANY kind. "Cold page without re-quantization" (memory pressure quantizes gpu.hi ->
    # gpu.lo, a decode return gpu.lo -> gpu.hi for a page a request still writes) is a method like the others:
    # following the pressure machinery to choose its pages is that method's algorithm.
    three = [_four_tiers()[0], _four_tiers()[1], _four_tiers()[3]]
    no_requant = LevelRouteConfig(
        hot_pressure=HotPressurePreference.DEMOTE_FIRST,
        transitions=[
            (0, 1, TransitionKind.PRESSURE),
            (1, 0, TransitionKind.RETURN),
            (2, 0, TransitionKind.RETURN),
        ],
    )
    assert _render(generate_transition_matrix(three, [HIGH, LOW, LOW], no_requant)) == [
        ". P:enc -",
        "R:dec . P:copy",
        "R:dec R:copy .",
    ]
    with pytest.raises(ValueError, match="nothing fills"):
        generate_transition_matrix(three, [HIGH, LOW, LOW])
    both = LevelRouteConfig(
        hot_pressure=HotPressurePreference.DEMOTE_FIRST,
        transitions=[(0, 1, TransitionKind.BOTH), (1, 0, TransitionKind.RETURN), (2, 0, TransitionKind.RETURN)],
    )
    assert _render(generate_transition_matrix(three, [HIGH, LOW, LOW], both))[0] == ". B:enc -"
    assert _render(
        generate_transition_matrix(
            two, [HIGH, LOW], LevelRouteConfig(transitions=FIRST_LAST_N + [(1, 0, TransitionKind.RETURN)])
        )
    ) == [". A:enc", "R:dec ."]
    page_pressure = generate_transition_matrix(
        _four_tiers(), four, LevelRouteConfig(transitions=[(0, 1, TransitionKind.PAGE_PRESSURE)])
    )
    assert page_pressure[0][1] == (TransitionKind.PAGE_PRESSURE, MigrationOp.ENCODE_LOW)
    assert page_pressure[0][2] == (TransitionKind.PRESSURE, MigrationOp.ENCODE_HIGH)
    assert page_pressure[1][0][0] == TransitionKind.FORBIDDEN
    # With first N / last N only the algorithm's cell exists between the two: nothing else was generated.
    first_last_n = generate_transition_matrix(_four_tiers(), four, mixed_precision)
    assert first_last_n[0][1][0] == TransitionKind.ALGORITHM and first_last_n[1][0][0] == TransitionKind.FORBIDDEN
    with pytest.raises(ValueError):
        generate_transition_matrix(gpu_host, [HIGH])
    with pytest.raises(ValueError, match="needs cache_tier_precisions"):
        generate_transition_matrix(gpu_host, level_routes=LevelRouteConfig())
    with pytest.raises(ValueError, match="does not exist yet"):
        generate_transition_matrix(
            _four_tiers(), four, LevelRouteConfig(transitions=FIRST_LAST_N + [(2, 3, TransitionKind.ALGORITHM)])
        )
    with pytest.raises(ValueError, match="never be used again"):
        generate_transition_matrix(
            _four_tiers(), four, LevelRouteConfig(transitions=FIRST_LAST_N + [(3, 1, TransitionKind.FORBIDDEN)])
        )
    # Memory pressure into a LOW level needs the way back to level 0 from that level.
    with pytest.raises(ValueError, match="has no return entry to level 0"):
        generate_transition_matrix(
            _four_tiers(),
            four,
            LevelRouteConfig(transitions=FIRST_LAST_N + [(0, 3, TransitionKind.PRESSURE)]),
        )


def test_every_manager_has_the_matrix_and_the_rules_per_layer_group() -> None:
    tiers = [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]
    manager = KVCacheManager(_config(tiers))
    try:
        assert manager.has_level_table is False
        assert manager.transition_matrix() == generate_transition_matrix(tiers)
        assert manager.transition(0, 1) == (TransitionKind.PRESSURE, MigrationOp.ENCODE_HIGH)
        assert manager.transition(1, 0) == (TransitionKind.RETURN, MigrationOp.DECODE_HIGH)
        assert manager.transition(0, 0) == (TransitionKind.FORBIDDEN, MigrationOp.RAW_COPY)
        assert manager.pressure_target(0, 0) == 1 and manager.pressure_target(1, 0) is None
        assert manager.pressure_chain(0, 0) == [1]
        assert manager.return_level(1, 0) == 0
        assert manager.read_levels(0) == [0]
        assert manager.codec_keeps_bytes(0) is True and manager.codec_keeps_bytes(0, 1) is True
        life_cycle = manager.get_life_cycle(0)
        assert isinstance(life_cycle, AttnLifeCycle) and life_cycle.window_size is None
        assert manager.eviction_clock == 1 and manager.level_counter_version == 0
        assert manager.get_level_counters() == {"moved": [], "dropped": []}
        for call in (
            lambda: manager.transition(0, 5),
            lambda: manager.pressure_target(0, 7),
            lambda: manager.return_level(9, 0),
            lambda: manager.read_levels(7),
            lambda: manager.holds_layer_group(0, 7),  # was: True for a layer group that does not exist
            lambda: manager.get_life_cycle(7),
        ):
            with pytest.raises(IndexError):
                call()
    finally:
        manager.shutdown()

    # The reader may declare what it reads at the read-in-place level; the field survives dataclasses.replace.
    with pytest.raises(ValueError, match="read_in_place"):
        _config(tiers, read_in_place_layer_groups=[0])
    prototype = [tiers[0], GpuCacheTierConfig(quota=8 << 20, read_in_place=True), tiers[1]]
    config = _config(prototype, read_in_place_layer_groups=[0])
    assert dataclasses.replace(config, max_util_for_resume=0.9).read_in_place_layer_groups == [0]
    assert _config(prototype).read_in_place_layer_groups is None
    manager = KVCacheManager(config)
    try:
        assert manager.is_read_in_place_layer_group(0) is True
        assert manager.read_levels(0) == [0, 1]
        # No precision list, a read-in-place GPU tier: an algorithm may fill it (and pressure does).
        assert manager.transition(0, 1) == (TransitionKind.BOTH, MigrationOp.ENCODE_HIGH)
        assert manager.return_level(2, 0) == 1
    finally:
        manager.shutdown()


def test_transfer_hints_page_info_and_counters() -> None:
    codec = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    manager = KVCacheManager(
        _config(_four_tiers(), [HIGH, LOW, HIGH, LOW], _every_cell_four()), cold_page_codec=codec
    )
    stream = torch.cuda.Stream()
    gpu_lo, host_hi, host_lo = 1, 2, 3
    moved, already, not_allowed, no_page = (
        TransferResult.MOVED,
        TransferResult.ALREADY_THERE,
        TransferResult.NOT_ALLOWED,
        TransferResult.NO_PAGE,
    )
    cache = manager.create_kv_cache(None, [])
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream) and cache.resize(len(prompt))
        cache.commit(prompt)
        # A running request: blocks 0 and 1 go to gpu.lo and are read there; there is no block 9.
        assert manager.transfer_blocks([cache], [[0, 1, 9]], gpu_lo) == [[moved, moved, no_page]]
        assert manager.transfer_blocks([cache], [[0]], gpu_lo) == [[already]]
        info = cache.get_page_info(0)
        assert set(info) == {
            "level",
            "status",
            "committed",
            "full",
            "locked_by_caller",
            "queued",
            "priority",
            "num_lockers",
            "slot",
            "bytes",
            "queued_seq",
            "pressure_target",
        }
        assert info["level"].dtype == np.int8 and info["level"].tolist() == [1, 1, 0, 0]
        assert info["status"].tolist() == [0, 0, 0, 0]  # LOCKED
        assert info["committed"].dtype == np.bool_ and info["committed"].all() and info["full"].all()
        assert info["locked_by_caller"].all() and not info["queued"].any()
        assert info["num_lockers"].tolist() == [1, 1, 1, 1]
        assert info["bytes"].dtype == np.uint32
        assert info["bytes"].tolist() == [2 * PAGE_BYTES, 2 * PAGE_BYTES, PAGE_BYTES, PAGE_BYTES]
        assert info["queued_seq"].dtype == np.uint64 and info["slot"].dtype == np.int32
        assert info["slot"][0] == cache.get_in_place_page_indices(0)[0]
        # gpu.hi -> host.hi belongs to memory pressure; a running request could not read a page at host.lo.
        assert manager.transfer_blocks([cache], [[2]], host_hi) == [[not_allowed]]
        assert manager.transfer_blocks([cache], [[2]], host_lo) == [[not_allowed]]
        with pytest.raises(ValueError):
            manager.transfer_blocks([cache], [[1, 0]], gpu_lo)
        with pytest.raises(IndexError):
            manager.transfer_blocks([cache], [[0]], 9)
        # A hint on one block.
        assert cache.set_block_retention([2], 10) == 1
        assert cache.get_page_info(0)["priority"].tolist()[2] == 10
        with pytest.raises(ValueError):
            cache.set_block_retention([2], 101)
        # Suspended: the pages still at level 0 go to host.lo on purpose (an algorithm's cell, one encode each).
        cache.suspend()
        assert manager.transfer_blocks([cache], [[2, 3]], host_lo) == [[moved, moved]]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == [1, 1, 3, 3]
        assert info["status"].tolist() == [1, 1, 1, 1] and not info["locked_by_caller"].any()  # HELD
        counters = manager.get_level_counters()
        assert sorted(counters["moved"]) == [(0, 1, 0, "ALGORITHM", 2), (0, 3, 0, "ALGORITHM", 2)]
        assert counters["dropped"] == [] and set(counters) == {"moved", "dropped"}
        assert manager.level_counter_version == 4
        assert manager.migration_op_pages(0)["ENCODE_LOW"] == 4
        assert manager.device_level_moves() == (2, 0)
        cache.close()

        # The pages now belong to the reuse tree only.
        tokens, info = manager.get_reuse_page_info(ReuseScope(), prompt, 0)
        assert tokens == len(prompt)
        assert info["level"].tolist() == [1, 1, 3, 3] and info["status"].tolist() == [2, 2, 2, 2]
        assert info["queued"].all() and (info["queued_seq"] > 0).all()
        assert manager.eviction_clock > int(info["queued_seq"].max())
        assert manager.set_reuse_retention(ReuseScope(), prompt, 70) == 4
        assert manager.get_reuse_page_info(ReuseScope(), prompt, 0)[1]["priority"].tolist() == [70] * 4
        queued = manager.get_queued_page_info(gpu_lo, 0)
        assert len(queued["slot"]) == 2 and queued["level"].tolist() == [1, 1]
        assert len(manager.get_queued_page_info(gpu_lo, 0, limit=1)["slot"]) == 1
        # gpu.lo -> host.lo belongs to memory pressure: an algorithm did not declare it.
        assert manager.transfer_reuse(ReuseScope(), prompt, host_lo) == (
            len(prompt),
            [not_allowed, not_allowed, already, already],
        )
        with pytest.raises(ValueError, match="no algorithm entry"):
            manager.transfer_evictable(gpu_lo, 0, 4, host_lo)
        assert manager.transfer_evictable(0, 0, 4, host_lo) == 0  # nothing of level 0 is queued
    finally:
        try:
            cache.close()
        except Exception:  # already closed
            pass
        manager.clear_reusable_blocks()
        manager.shutdown()


def test_an_algorithm_declares_a_pressure_cell() -> None:
    codec = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    routes = LevelRouteConfig(transitions=FIRST_LAST_N + [(1, 3, TransitionKind.BOTH)])  # gpu.lo -> host.lo
    manager = KVCacheManager(_config(_four_tiers(), [HIGH, LOW, HIGH, LOW], routes), cold_page_codec=codec)
    stream = torch.cuda.Stream()
    cache = manager.create_kv_cache(None, [])
    try:
        assert manager.transition(1, 3) == (TransitionKind.BOTH, MigrationOp.RAW_COPY)
        assert manager.eviction_successor(1) == 3
        prompt = list(range(2 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream) and cache.resize(len(prompt))
        cache.commit(prompt)
        assert manager.transfer_blocks([cache], [[0, 1]], 1) == [[TransferResult.MOVED] * 2]
        cache.close()
        assert manager.transfer_reuse(ReuseScope(), prompt, 3) == (len(prompt), [TransferResult.MOVED] * 2)
        assert sorted(manager.get_level_counters()["moved"]) == [
            (0, 1, 0, "ALGORITHM", 2),
            (1, 3, 0, "ALGORITHM", 2),
        ]
        # host.lo -> gpu.lo is a return entry: refused with a sentence, not ignored.
        with pytest.raises(ValueError, match="no algorithm entry"):
            manager.transfer_evictable(3, 0, 2, 1)
    finally:
        try:
            cache.close()
        except Exception:  # already closed
            pass
        manager.clear_reusable_blocks()
        manager.shutdown()
