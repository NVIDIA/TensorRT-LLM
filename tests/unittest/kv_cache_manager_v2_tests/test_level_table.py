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
"""Bindings of the level table of KV cache manager V2.

The precision of each cache level, the conversion between two levels, and the transition matrix (the base default
and the cells a method passes). The rules themselves are tested natively (kvCacheManagerV2LevelTableTest).
"""

import dataclasses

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
    LevelConversion,
    TransitionKind,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
LETTER = {TransitionKind.PRESSURE: "P", TransitionKind.ALGORITHM: "A", TransitionKind.BOTH: "B"}
LETTER.update({TransitionKind.RETURN: "R", TransitionKind.PAGE_PRESSURE: "T"})
OP = {
    LevelConversion.RAW_COPY: "copy",
    LevelConversion.ENCODE_HIGH: "pack",
    LevelConversion.ENCODE_LOW: "enc",
}
OP.update({LevelConversion.DECODE_HIGH: "unpack", LevelConversion.DECODE_LOW: "dec"})
#: Main's mixed precision first N / last N: the method's one cell, gpu.hi -> gpu.lo by the algorithm.
FIRST_LAST_N = [(0, 1, TransitionKind.ALGORITHM)]
#: Main's cold page: memory pressure quantizes, the return decodes.
COLD_PAGE = [(0, 1, TransitionKind.PRESSURE), (1, 0, TransitionKind.RETURN)]
#: Cold page without re-quantization (gpu.hi, gpu.lo, host.lo): quantized once, then plain copies.
NO_REQUANT = [
    (0, 1, TransitionKind.PRESSURE),
    (1, 0, TransitionKind.RETURN),
    (2, 0, TransitionKind.RETURN),
]


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _gpu_host():
    return [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]


def _four():
    """gpu.hi, gpu.lo, host.hi, host.lo."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def _config(tiers, precisions=None, cells=None, **kwargs) -> KVCacheManagerConfig:
    if precisions is not None:
        kwargs["level_precisions"] = precisions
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


def _manager(tiers, precisions=None, cells=None, codec=None) -> KVCacheManager:
    """A manager with these levels and cells.

    A level list with a LOW level gets the native test codec: a low page is the level-0 page padded to twice its bytes.
    """
    config = _config(tiers, precisions, cells)
    if codec is None:
        codec = precisions is not None and LOW in precisions
    if not codec:
        return KVCacheManager(config)
    return KVCacheManager(
        config,
        cold_page_codec=_introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES}),
    )


def _render(manager) -> list:
    """One string per source level: '.' the level itself, '-' forbidden, else '<kind>:<conversion>'."""
    rows = []
    for src, row in enumerate(manager.transition_matrix()):
        cells = []
        for dst, (kind, op) in enumerate(row):
            if src == dst:
                cells.append(".")
            else:
                cells.append(
                    "-" if kind == TransitionKind.FORBIDDEN else f"{LETTER[kind]}:{OP[op]}"
                )
        rows.append(" ".join(cells))
    return rows


def _matrix(tiers, precisions=None, cells=None, codec=None) -> list:
    manager = _manager(tiers, precisions, cells, codec)
    try:
        return _render(manager)
    finally:
        manager.shutdown()


def test_config_fields_default_to_off_and_survive_replace() -> None:
    config = _config(_gpu_host())
    assert list(config.level_precisions) == []
    assert list(config.transition_cells) == []
    assert list(config.level_skipped_layer_groups) == []
    # dataclasses.replace() rebuilds the config from the advertised fields: all three must be among them, or every
    # replace() of the Python manager would turn the level table off without an error.
    config = _config(_gpu_host(), [HIGH, HIGH], [(0, 1, TransitionKind.BOTH)])
    config.level_skipped_layer_groups = [[], []]
    replaced = dataclasses.replace(config, layers=config.layers)
    assert list(replaced.level_precisions) == [HIGH, HIGH]
    assert list(replaced.transition_cells) == [(0, 1, TransitionKind.BOTH)]
    assert [list(groups) for groups in replaced.level_skipped_layer_groups] == [[], []]


def test_invalid_level_lists_and_cells_are_value_errors() -> None:
    with pytest.raises(ValueError):  # one precision per tier
        _config(_gpu_host(), [HIGH])
    with pytest.raises(ValueError):  # the first level is HIGH
        _config(_gpu_host(), [LOW, LOW])
    with pytest.raises(ValueError):  # a hardware group holds one HIGH level, then one LOW level
        _config(_gpu_host() + [HostCacheTierConfig(quota=8 << 20)], [HIGH, LOW, HIGH])
    with pytest.raises(ValueError, match="needs level_precisions"):
        _config(_gpu_host(), None, [(0, 1, TransitionKind.PRESSURE)])
    with pytest.raises(ValueError, match="deeper level"):  # memory pressure moves a page down
        _config(_gpu_host(), [HIGH, HIGH], [(1, 0, TransitionKind.PRESSURE)])
    # No cell changes a precision by itself: a LOW level that no method's cell fills is refused.
    with pytest.raises(ValueError, match="has no return entry"):
        _config(_gpu_host(), [HIGH, LOW])
    with pytest.raises(ValueError, match="nothing fills"):
        _matrix(_four(), [HIGH, LOW, HIGH, LOW])
    with pytest.raises(ValueError, match="does not exist yet"):
        _matrix(_four(), [HIGH, LOW, HIGH, LOW], FIRST_LAST_N + [(2, 3, TransitionKind.ALGORITHM)])
    with pytest.raises(ValueError, match="never be used again"):
        _matrix(_four(), [HIGH, LOW, HIGH, LOW], FIRST_LAST_N + [(3, 1, TransitionKind.FORBIDDEN)])
    with pytest.raises(ValueError, match="has no return entry to level 0"):
        _matrix(_four(), [HIGH, LOW, HIGH, LOW], FIRST_LAST_N + [(0, 3, TransitionKind.PRESSURE)])
    config = _config(_gpu_host())
    config.level_skipped_layer_groups = [[0], []]  # no layer group skips level 0
    with pytest.raises(ValueError):
        config.validate()
    # A LOW level needs a cold-page codec.
    with pytest.raises(ValueError):
        KVCacheManager(_config(_gpu_host(), [HIGH, LOW], COLD_PAGE))


def test_without_a_level_list_the_manager_is_mains() -> None:
    manager = _manager(_gpu_host())
    try:
        assert manager.has_virtual_levels is False
        assert _render(manager) == [". P:pack", "R:unpack ."]
        assert manager.transition(0, 1) == (TransitionKind.PRESSURE, LevelConversion.ENCODE_HIGH)
        assert manager.transition(0, 0) == (TransitionKind.FORBIDDEN, LevelConversion.RAW_COPY)
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        assert manager.return_level(1, 0) == 0
        assert manager.read_in_place_level is None and not manager.is_read_in_place_layer_group(0)
        assert manager.device_level_moves() == (0, 0)
        assert manager.get_level_counters() == {"moved": [], "dropped": []}
        assert isinstance(manager.get_life_cycle(0), AttnLifeCycle)
        for call in (
            lambda: manager.transition(0, 5),
            lambda: manager.return_level(9, 0),
            lambda: manager.holds_layer_group(0, 7),
            lambda: manager.get_life_cycle(7),
        ):
            with pytest.raises(IndexError):
                call()
    finally:
        manager.shutdown()
    # Main's cold page (a codec, no precision list): lowering the precision is also an algorithm's cell.
    assert _matrix(_gpu_host(), codec=True) == [". B:enc", "R:dec ."]


def test_the_matrix_is_the_base_default_and_the_cells_of_the_method() -> None:
    # Only HIGH levels: the base default is main's.
    assert _matrix(_gpu_host(), [HIGH, HIGH]) == [". P:pack", "R:unpack ."]
    four = [HIGH, LOW, HIGH, LOW]
    # First N / last N: the one cell; pressure and return stay within one precision below the GPU.
    assert _matrix(_four(), four, FIRST_LAST_N) == [
        ". A:enc P:pack -",
        "- . - P:copy",
        "R:unpack - . -",
        "- R:copy - .",
    ]
    two = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)]
    assert _matrix(two, [HIGH, LOW], FIRST_LAST_N) == [". A:enc", "- ."]
    assert _matrix(two, [HIGH, LOW], FIRST_LAST_N + [(1, 0, TransitionKind.ALGORITHM)]) == [
        ". A:enc",
        "A:dec .",
    ]
    assert _matrix(_gpu_host(), [HIGH, LOW], COLD_PAGE) == [". P:enc", "R:dec ."]
    three = [_four()[0], _four()[1], _four()[3]]
    assert _matrix(three, [HIGH, LOW, LOW], NO_REQUANT) == [
        ". P:enc -",
        "R:dec . P:copy",
        "R:dec R:copy .",
    ]
    # A method's cell replaces the kind of one pair; the conversion is fixed by the two levels.
    cells = FIRST_LAST_N + [(0, 3, TransitionKind.FORBIDDEN), (0, 2, TransitionKind.BOTH)]
    assert _matrix(_four(), four, cells)[0] == ". A:enc B:pack -"
    # A pressure entry only a page that names it takes: the row keeps its one successor.
    page_pressure = _manager(_four(), four, [(0, 1, TransitionKind.PAGE_PRESSURE)])
    try:
        assert page_pressure.transition(0, 1) == (
            TransitionKind.PAGE_PRESSURE,
            LevelConversion.ENCODE_LOW,
        )
        assert page_pressure.eviction_successor(0) == 2
    finally:
        page_pressure.shutdown()


def test_accessors_of_a_level_table() -> None:
    manager = _manager(_four(), [HIGH, LOW, HIGH, LOW], FIRST_LAST_N)
    try:
        assert manager.has_virtual_levels is True
        assert [manager.cache_precision(level) for level in range(4)] == [HIGH, LOW, HIGH, LOW]
        with pytest.raises(IndexError):
            manager.cache_precision(4)
        assert manager.migration_op(1, 0) == LevelConversion.ENCODE_LOW
        assert manager.migration_op(2, 0) == LevelConversion.ENCODE_HIGH
        assert manager.migration_op(3, 1) == LevelConversion.RAW_COPY
        assert manager.migration_op(0, 1) == LevelConversion.DECODE_LOW
        assert manager.can_convert(3, 1) and not manager.can_convert(
            3, 2
        )  # HIGH and LOW below level 0
        assert [manager.eviction_successor(level) for level in range(4)] == [2, 3, None, None]
        # The LOW level of the GPU group is read in place by the full-attention layer group, which takes its pages
        # back where they are.
        assert manager.read_in_place_level == 1 and manager.is_read_in_place_layer_group(0)
        assert manager.return_level(1, 0) == 1 and manager.return_level(3, 0) == 1
        assert manager.get_in_place_page_bytes(0) == 2 * PAGE_BYTES
        assert manager.get_in_place_pool_base_address(0) != 0
        assert all(manager.holds_layer_group(level, 0) for level in range(4))
        assert set(manager.conversion_pages()) == {
            "RAW_COPY",
            "ENCODE_HIGH",
            "ENCODE_LOW",
            "DECODE_HIGH",
            "DECODE_LOW",
        }
        assert sum(manager.conversion_pages().values()) == 0
    finally:
        manager.shutdown()


@pytest.mark.parametrize("with_list", [False, True])
def test_a_list_of_high_levels_behaves_as_no_list(with_list) -> None:
    """The same levels with and without a precision list of HIGH levels.

    The level counters run with the list only (without virtual levels the manager is main's). Three committed blocks
    are pushed to the host by a request that takes every GPU slot, then reused.
    """
    precisions = [HIGH, HIGH] if with_list else None
    manager = _manager(_gpu_host(), precisions)
    stream = torch.cuda.Stream()
    caches = []
    try:
        assert manager.has_virtual_levels is with_list
        prompt = list(range(3 * TOKENS_PER_BLOCK))
        first = manager.create_kv_cache(None, [])
        caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt))
        first.commit(prompt)
        first.close()
        second = manager.create_kv_cache(None, [])
        caches.append(second)
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        counted = 3 if with_list else 0
        assert manager.conversion_pages()["ENCODE_HIGH"] == counted
        second.close()
        third = manager.create_kv_cache(None, prompt)
        caches.append(third)
        assert third.get_page_info(0)["level"].tolist()[:3] == [1, 1, 1]
        assert third.resume(stream.cuda_stream)
        pages = manager.conversion_pages()
        assert (
            pages["ENCODE_HIGH"],
            pages["DECODE_HIGH"],
            pages["ENCODE_LOW"],
            pages["DECODE_LOW"],
        ) == (counted, counted, 0, 0)
        assert manager.conversion_pages(0) == pages
        moved = sorted(manager.get_level_counters()["moved"])
        assert moved == ([(0, 1, 0, "PRESSURE", 3), (1, 0, 0, "RETURN", 3)] if with_list else [])
        assert manager.device_level_moves() == (0, 0)
    finally:
        for cache in caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()
