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

The transition matrix (who may take each ordered pair of cache levels) of a manager and the cells a method passes
for it, the general page transfer of an algorithm, page information, and the counters of what changed level and
why. The rules themselves are tested natively (kvCacheManagerV2LevelTableTest, suite KvCacheManagerV2TransitionTest).
"""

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
    KVCacheManager,
    KVCacheManagerConfig,
    MigrationOp,
    ReuseScope,
    TransferResult,
    TransitionKind,
    _introspection,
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
    """gpu.hi, gpu.lo, host.hi, host.lo with the precision list [HIGH, LOW, HIGH, LOW]."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=gpu_lo_quota),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def _config(tiers, precisions=None, cells=None, **kwargs) -> KVCacheManagerConfig:
    if precisions is not None:
        kwargs["cache_tier_precisions"] = precisions
    if cells is not None:
        kwargs["transition_cells"] = cells
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ],
        max_util_for_resume=1.0,
        **kwargs,
    )


def _codec():
    """The native test codec: a low page is the level-0 page padded to twice its bytes."""
    return _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})


def _matrix(tiers, precisions=None, cells=None, codec=None) -> list:
    """The transition matrix of a manager built with these levels and cells, ``rows[src][dst]``.

    A level list with a LOW level gets the test codec. ValueError (from the configuration) for a list or a cell
    the manager refuses.
    """
    config = _config(tiers, precisions, cells)
    if codec is None:
        codec = precisions is not None and LOW in precisions
    manager = KVCacheManager(config, cold_page_codec=_codec()) if codec else KVCacheManager(config)
    try:
        return manager.transition_matrix()
    finally:
        manager.shutdown()


def _tree_levels(manager, prompt) -> tuple:
    """(matched tokens, level of each matched page) of the reuse tree along a prompt.

    A suspended cache created for the prompt holds the matched pages where they are; it is closed again.
    """
    matched = int(manager.probe_reuse(ReuseScope(), prompt))
    cache = manager.create_kv_cache(ReuseScope(), prompt)
    try:
        levels = cache.get_page_info(0)["level"].tolist()
    finally:
        cache.close()
    return matched, levels[: -(-matched // TOKENS_PER_BLOCK)]


#: Mixed precision first N / last N: the method's one cell, gpu.hi -> gpu.lo by the algorithm.
FIRST_LAST_N = [(0, 1, TransitionKind.ALGORITHM)]

#: Four levels with every cell the rules allow, for the tests of the mechanisms: the algorithm's cell
#: gpu.hi -> gpu.lo, and an algorithm may also send level-0 pages straight to host.lo (one encode). The rest is the
#: base default: host.hi returns to level 0, host.lo to gpu.lo by a plain copy. Between gpu.hi and gpu.lo there is
#: only the algorithm's cell.
EVERY_CELL_FOUR = [(0, 1, TransitionKind.ALGORITHM), (0, 3, TransitionKind.ALGORITHM)]


def test_the_matrix_of_a_manager_is_the_base_default_and_the_cells_of_its_method() -> None:
    gpu_host = [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]
    # Main's tier lists (no precision list) are what main's manager does, unchanged. The traditional manager:
    # the chain is the next level, the way back ends at level 0.
    assert _render(_matrix(gpu_host)) == [". P:pack", "R:unpack ."]
    # Main's cold page (a codec, no precision list): lowering precision is also an algorithm's cell.
    assert _render(_matrix(gpu_host, codec=True)) == [". B:enc", "R:dec ."]

    # A precision list: THE BASE DEFAULT plus the cells a method passes. With only HIGH levels it is main.
    assert _render(_matrix(gpu_host, [HIGH, HIGH])) == [". P:pack", "R:unpack ."]
    four = [HIGH, LOW, HIGH, LOW]
    # No cell changes a precision by itself, so a list with a LOW level is not valid without a method's cells.
    with pytest.raises(ValueError, match="nothing fills"):
        _matrix(_four_tiers(), four)
    with pytest.raises(ValueError, match="has no return entry"):
        _matrix(gpu_host, [HIGH, LOW])
    # Mixed precision first N / last N: the one cell. Pressure and return stay within one precision.
    assert _render(_matrix(_four_tiers(), four, FIRST_LAST_N)) == [
        ". A:enc P:pack -",
        "- . - P:copy",
        "R:unpack - . -",
        "- R:copy - .",
    ]
    two = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)]
    assert _render(_matrix(two, [HIGH, LOW], FIRST_LAST_N)) == [". A:enc", "- ."]
    # Cold page offloading: the method passes "pressure quantizes" and "the return decodes".
    cold_page = [(0, 1, TransitionKind.PRESSURE), (1, 0, TransitionKind.RETURN)]
    assert _render(_matrix(gpu_host, [HIGH, LOW], cold_page)) == [". P:enc", "R:dec ."]
    # A method's cell replaces the kind of one pair; the conversion is fixed by the two levels.
    cells = FIRST_LAST_N + [(0, 3, TransitionKind.FORBIDDEN), (0, 2, TransitionKind.BOTH)]
    assert _render(_matrix(_four_tiers(), four, cells))[0] == ". A:enc B:pack -"
    # An algorithm may define the decode gpu.lo -> gpu.hi (hot / cold).
    hot_cold = FIRST_LAST_N + [(1, 0, TransitionKind.ALGORITHM)]
    assert _render(_matrix(two, [HIGH, LOW], hot_cold)) == [". A:enc", "A:dec ."]

    # SCOPE items 21, 22, 24: between gpu.hi and gpu.lo a page moves only through a cell a METHOD passes; the
    # base default has none there (a list with a gpu.lo and no cell that fills it is an error, above), and a
    # passed cell may have ANY kind. "Cold page without re-quantization" (memory pressure quantizes gpu.hi ->
    # gpu.lo, a decode return gpu.lo -> gpu.hi for a page a request still writes) is a method like the others:
    # following the pressure machinery to choose its pages is that method's algorithm.
    three = [_four_tiers()[0], _four_tiers()[1], _four_tiers()[3]]
    no_requant = [
        (0, 1, TransitionKind.PRESSURE),
        (1, 0, TransitionKind.RETURN),
        (2, 0, TransitionKind.RETURN),
    ]
    assert _render(_matrix(three, [HIGH, LOW, LOW], no_requant)) == [
        ". P:enc -",
        "R:dec . P:copy",
        "R:dec R:copy .",
    ]
    with pytest.raises(ValueError, match="nothing fills"):
        _matrix(three, [HIGH, LOW, LOW])
    both = [
        (0, 1, TransitionKind.BOTH),
        (1, 0, TransitionKind.RETURN),
        (2, 0, TransitionKind.RETURN),
    ]
    assert _render(_matrix(three, [HIGH, LOW, LOW], both))[0] == ". B:enc -"
    returning = FIRST_LAST_N + [(1, 0, TransitionKind.RETURN)]
    assert _render(_matrix(two, [HIGH, LOW], returning)) == [". A:enc", "R:dec ."]
    page_pressure = _matrix(_four_tiers(), four, [(0, 1, TransitionKind.PAGE_PRESSURE)])
    assert page_pressure[0][1] == (TransitionKind.PAGE_PRESSURE, MigrationOp.ENCODE_LOW)
    assert page_pressure[0][2] == (TransitionKind.PRESSURE, MigrationOp.ENCODE_HIGH)
    assert page_pressure[1][0][0] == TransitionKind.FORBIDDEN
    # With first N / last N only the algorithm's cell exists between the two: nothing else was generated.
    first_last_n = _matrix(_four_tiers(), four, FIRST_LAST_N)
    assert (
        first_last_n[0][1][0] == TransitionKind.ALGORITHM
        and first_last_n[1][0][0] == TransitionKind.FORBIDDEN
    )

    # Refusals are ValueError with one sentence.
    with pytest.raises(ValueError):
        _matrix(gpu_host, [HIGH])
    with pytest.raises(ValueError, match="needs cache_tier_precisions"):
        _matrix(gpu_host, None, [(0, 1, TransitionKind.PRESSURE)])
    with pytest.raises(ValueError, match="does not exist yet"):
        _matrix(_four_tiers(), four, FIRST_LAST_N + [(2, 3, TransitionKind.ALGORITHM)])
    with pytest.raises(ValueError, match="never be used again"):
        _matrix(_four_tiers(), four, FIRST_LAST_N + [(3, 1, TransitionKind.FORBIDDEN)])
    # Memory pressure into a LOW level needs the way back to level 0 from that level.
    with pytest.raises(ValueError, match="has no return entry to level 0"):
        _matrix(_four_tiers(), four, FIRST_LAST_N + [(0, 3, TransitionKind.PRESSURE)])


def test_every_manager_has_the_matrix_and_the_rules_per_layer_group() -> None:
    tiers = [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]
    manager = KVCacheManager(_config(tiers))
    try:
        assert manager.has_level_table is False
        assert _render(manager.transition_matrix()) == [". P:pack", "R:unpack ."]
        assert manager.transition(0, 1) == (TransitionKind.PRESSURE, MigrationOp.ENCODE_HIGH)
        assert manager.transition(1, 0) == (TransitionKind.RETURN, MigrationOp.DECODE_HIGH)
        assert manager.transition(0, 0) == (TransitionKind.FORBIDDEN, MigrationOp.RAW_COPY)
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        assert manager.return_level(1, 0) == 0
        assert manager.read_in_place_level is None and not manager.is_read_in_place_layer_group(0)
        life_cycle = manager.get_life_cycle(0)
        assert isinstance(life_cycle, AttnLifeCycle) and life_cycle.window_size is None
        assert manager.get_level_counters() == {"moved": [], "dropped": []}
        for call in (
            lambda: manager.transition(0, 5),
            lambda: manager.return_level(9, 0),
            lambda: manager.holds_layer_group(
                0, 7
            ),  # was: True for a layer group that does not exist
            lambda: manager.get_life_cycle(7),
        ):
            with pytest.raises(IndexError):
                call()
    finally:
        manager.shutdown()

    # The LOW level of the GPU group is read in place, by the full-attention layer group; a page there is taken
    # back where it is.
    two = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)]
    manager = KVCacheManager(_config(two, [HIGH, LOW], FIRST_LAST_N), cold_page_codec=_codec())
    try:
        assert manager.read_in_place_level == 1 and manager.is_read_in_place_layer_group(0) is True
        assert manager.return_level(1, 0) == 1
    finally:
        manager.shutdown()


def test_transfer_page_info_and_counters() -> None:
    manager = KVCacheManager(
        _config(_four_tiers(), [HIGH, LOW, HIGH, LOW], EVERY_CELL_FOUR), cold_page_codec=_codec()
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
            "pressure_target",
        }
        assert info["level"].dtype == np.int8 and info["level"].tolist() == [1, 1, 0, 0]
        assert info["status"].tolist() == [0, 0, 0, 0]  # LOCKED
        assert (
            info["committed"].dtype == np.bool_ and info["committed"].all() and info["full"].all()
        )
        assert info["locked_by_caller"].all() and not info["queued"].any()
        assert info["num_lockers"].tolist() == [1, 1, 1, 1]
        assert info["bytes"].dtype == np.uint32
        assert info["bytes"].tolist() == [2 * PAGE_BYTES, 2 * PAGE_BYTES, PAGE_BYTES, PAGE_BYTES]
        assert info["slot"].dtype == np.int32
        assert info["slot"][0] == cache.get_in_place_page_indices(0)[0]
        # gpu.hi -> host.hi belongs to memory pressure; a running request could not read a page at host.lo.
        assert manager.transfer_blocks([cache], [[2]], host_hi) == [[not_allowed]]
        assert manager.transfer_blocks([cache], [[2]], host_lo) == [[not_allowed]]
        with pytest.raises(ValueError):
            manager.transfer_blocks([cache], [[1, 0]], gpu_lo)
        with pytest.raises(IndexError):
            manager.transfer_blocks([cache], [[0]], 9)
        # Suspended: the pages still at level 0 go to host.lo on purpose (an algorithm's cell, one encode each).
        cache.suspend()
        assert manager.transfer_blocks([cache], [[2, 3]], host_lo) == [[moved, moved]]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == [1, 1, 3, 3]
        assert (
            info["status"].tolist() == [1, 1, 1, 1] and not info["locked_by_caller"].any()
        )  # HELD
        counters = manager.get_level_counters()
        assert sorted(counters["moved"]) == [(0, 1, 0, "ALGORITHM", 2), (0, 3, 0, "ALGORITHM", 2)]
        assert counters["dropped"] == [] and set(counters) == {"moved", "dropped"}
        assert manager.migration_op_pages(0)["ENCODE_LOW"] == 4
        assert manager.device_level_moves() == (2, 0)
        cache.close()

        # The pages now belong to the reuse tree, where they are.
        assert _tree_levels(manager, prompt) == (len(prompt), [1, 1, 3, 3])
    finally:
        try:
            cache.close()
        except Exception:  # already closed
            pass
        manager.clear_reusable_blocks()
        manager.shutdown()


def test_an_algorithm_declares_a_pressure_cell() -> None:
    cells = FIRST_LAST_N + [(1, 3, TransitionKind.BOTH)]  # gpu.lo -> host.lo
    manager = KVCacheManager(
        _config(_four_tiers(), [HIGH, LOW, HIGH, LOW], cells), cold_page_codec=_codec()
    )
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
        # The pages of the reuse tree, named by a suspended request that reuses the prompt.
        cache = manager.create_kv_cache(ReuseScope(), prompt)
        assert manager.transfer_blocks([cache], [[0, 1]], 3) == [[TransferResult.MOVED] * 2]
        assert sorted(manager.get_level_counters()["moved"]) == [
            (0, 1, 0, "ALGORITHM", 2),
            (1, 3, 0, "ALGORITHM", 2),
        ]
        # host.lo -> gpu.lo is a return entry: an algorithm may not take it.
        assert manager.transfer_blocks([cache], [[0, 1]], 1) == [[TransferResult.NOT_ALLOWED] * 2]
    finally:
        try:
            cache.close()
        except Exception:  # already closed
            pass
        manager.clear_reusable_blocks()
        manager.shutdown()
