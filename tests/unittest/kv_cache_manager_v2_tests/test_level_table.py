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
"""Bindings of the level table: precision per cache level, the conversion between two levels, eviction successors."""

import dataclasses

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CachePrecision,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    MigrationOp,
    TransitionKind,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _config(tiers, precisions=None, cells=None) -> KVCacheManagerConfig:
    kwargs = {}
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
        **kwargs,
    )


def _gpu_host():
    return [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]


def test_config_fields_default_to_off_and_survive_replace() -> None:
    config = _config(_gpu_host())
    assert list(config.cache_tier_precisions) == []
    assert list(config.transition_cells) == []
    assert list(config.cache_tier_skipped_layer_groups) == []

    # The cells a method defines, (src_level, dst_level, kind), applied in order on top of the base default.
    cells = [(0, 1, TransitionKind.BOTH)]
    config = _config(_gpu_host(), [HIGH, HIGH], cells)
    assert list(config.cache_tier_precisions) == [HIGH, HIGH]
    assert list(config.transition_cells) == cells
    # dataclasses.replace() rebuilds the config from the advertised fields: all three must be among them, or every
    # replace() in the Python manager would silently turn the level table off.
    config.cache_tier_skipped_layer_groups = [[], []]
    replaced = dataclasses.replace(config, layers=config.layers)
    assert list(replaced.cache_tier_precisions) == [HIGH, HIGH]
    assert list(replaced.transition_cells) == cells
    assert [list(groups) for groups in replaced.cache_tier_skipped_layer_groups] == [[], []]
    config.cache_tier_precisions = []
    config.transition_cells = []
    config.validate()


def test_invalid_level_lists_are_value_errors() -> None:
    with pytest.raises(ValueError):  # one precision per tier
        _config(_gpu_host(), [HIGH])
    with pytest.raises(ValueError):  # the first level is HIGH
        _config(_gpu_host(), [LOW, LOW])
    with pytest.raises(ValueError):  # a hardware group holds one HIGH level, then one LOW level
        _config(_gpu_host() + [HostCacheTierConfig(quota=8 << 20)], [HIGH, LOW, HIGH])
    with pytest.raises(
        ValueError, match="needs cache_tier_precisions"
    ):  # cells need a precision list
        _config(_gpu_host(), None, [(0, 1, TransitionKind.PRESSURE)])
    with pytest.raises(
        ValueError, match="deeper level"
    ):  # memory pressure moves a page to a deeper level
        _config(_gpu_host(), [HIGH, HIGH], [(1, 0, TransitionKind.PRESSURE)])
    # A list with a LOW level and no cell of a method: nothing fills the level, nothing returns from it.
    with pytest.raises(ValueError, match="has no return entry"):
        _config(_gpu_host(), [HIGH, LOW])
    config = _config(_gpu_host())
    config.cache_tier_skipped_layer_groups = [[0], []]  # no layer group skips level 0
    with pytest.raises(ValueError):
        config.validate()
    # A LOW level needs a cold-page codec (the cells of cold page offloading are given).
    cold_page = [(0, 1, TransitionKind.PRESSURE), (1, 0, TransitionKind.RETURN)]
    with pytest.raises(ValueError):
        KVCacheManager(_config(_gpu_host(), [HIGH, LOW], cold_page))


def test_without_a_list_the_manager_reports_the_old_behaviour() -> None:
    manager = KVCacheManager(_config(_gpu_host()))
    try:
        assert manager.has_level_table is False
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        assert manager.device_level_moves() == (0, 0)
        assert manager.migration_op(1, 0) == MigrationOp.ENCODE_HIGH
    finally:
        manager.shutdown()


def test_accessors_and_counters_of_a_high_host_level() -> None:
    manager = KVCacheManager(_config(_gpu_host(), [HIGH, HIGH]))
    stream = torch.cuda.Stream()
    caches = []
    try:
        assert manager.has_level_table is True
        assert manager.cache_precision(0) == HIGH and manager.cache_precision(1) == HIGH
        assert manager.migration_op(1, 0) == MigrationOp.ENCODE_HIGH
        assert manager.migration_op(0, 1) == MigrationOp.DECODE_HIGH
        assert manager.migration_op(0, 0) == MigrationOp.RAW_COPY
        assert manager.can_migrate(1, 0) and manager.can_migrate(0, 1)
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        with pytest.raises(IndexError):
            manager.cache_precision(2)
        assert set(manager.migration_op_pages()) == {
            "RAW_COPY",
            "ENCODE_HIGH",
            "ENCODE_LOW",
            "DECODE_HIGH",
            "DECODE_LOW",
        }
        assert sum(manager.migration_op_pages().values()) == 0

        # Three committed blocks; a second request that takes all eight hot slots pushes them to the host; a
        # third request reuses them: they come back, losslessly both ways.
        prompt = list(range(3 * TOKENS_PER_BLOCK))
        first = manager.create_kv_cache(None, [])
        caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt))
        first.commit(prompt)
        first.close()
        second = manager.create_kv_cache(None, [])
        caches.append(second)
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        assert manager.migration_op_pages()["ENCODE_HIGH"] == 3
        second.close()
        third = manager.create_kv_cache(None, prompt)
        caches.append(third)
        assert third.resume(stream.cuda_stream)
        pages = manager.migration_op_pages()
        assert pages["DECODE_HIGH"] == 3 and pages["ENCODE_LOW"] == 0 and pages["DECODE_LOW"] == 0
        assert manager.migration_op_pages(0) == pages  # one layer group
        assert manager.device_level_moves() == (0, 0)
    finally:
        for cache in caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()
