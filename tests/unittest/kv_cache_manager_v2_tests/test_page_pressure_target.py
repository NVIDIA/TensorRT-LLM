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
"""Bindings of a page's own pressure target in KV cache manager V2.

A row of the transition matrix may hold, next to its one pressure successor, pressure entries that only a page
that names them takes (``TransitionKind.PAGE_PRESSURE``). A page names one with
``_KVCache.set_block_pressure_target`` / ``KVCacheManager.set_reuse_pressure_target``; memory pressure then sends
that page there and every other page to the successor. The rules themselves are tested natively
(kvCacheManagerV2LevelTableTest, suite KvCacheManagerV2PressureTargetTest).
"""

import numpy as np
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
    LevelRouteConfig,
    MigrationOp,
    ReuseScope,
    TransitionKind,
    _introspection,
    generate_transition_matrix,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
HOST_HI, HOST_LO = 1, 2


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _tiers():
    """gpu.hi (8 pages), host.hi, host.lo."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def _window_routes() -> LevelRouteConfig:
    """Cold page with a kept window: the cells of cold page offloading (level 0 falls into host.lo, quantized;
    a host.lo page is decoded back into level 0) and a page that names host.hi goes there as it is. The base
    default has no cell that changes a precision: the method passes all three."""
    return LevelRouteConfig(
        transitions=[
            (0, HOST_LO, TransitionKind.PRESSURE),
            (HOST_LO, 0, TransitionKind.RETURN),
            (0, HOST_HI, TransitionKind.PAGE_PRESSURE),
        ],
    )


def _manager() -> KVCacheManager:
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=_tiers(),
        cache_tier_precisions=[HIGH, HIGH, LOW],
        level_routes=_window_routes(),
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ],
        max_util_for_resume=1.0,
    )
    codec = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    return KVCacheManager(config, cold_page_codec=codec)


def test_the_matrix_takes_a_pressure_entry_a_page_has_to_name() -> None:
    assert TransitionKind.PAGE_PRESSURE.value == 5
    routes = _window_routes()
    assert routes.transitions[2] == (0, HOST_HI, TransitionKind.PAGE_PRESSURE)
    matrix = generate_transition_matrix(_tiers(), [HIGH, HIGH, LOW], routes)
    assert matrix[0][HOST_HI] == (TransitionKind.PAGE_PRESSURE, MigrationOp.ENCODE_HIGH)
    assert matrix[0][HOST_LO] == (TransitionKind.PRESSURE, MigrationOp.ENCODE_LOW)
    assert matrix[HOST_HI][0] == (TransitionKind.RETURN, MigrationOp.DECODE_HIGH)
    assert matrix[HOST_LO][0] == (TransitionKind.RETURN, MigrationOp.DECODE_LOW)
    # The row keeps its one successor: an entry a page has to name cannot be the only pressure entry of a row.
    with pytest.raises(ValueError, match="no pressure successor"):
        generate_transition_matrix(
            _tiers(),
            [HIGH, HIGH, LOW],
            LevelRouteConfig(transitions=[(0, HOST_HI, TransitionKind.PAGE_PRESSURE)]),
        )
    with pytest.raises(ValueError, match="deeper"):
        generate_transition_matrix(
            _tiers(),
            [HIGH, HIGH, LOW],
            LevelRouteConfig(
                transitions=[
                    (0, HOST_LO, TransitionKind.PRESSURE),
                    (HOST_LO, 0, TransitionKind.PAGE_PRESSURE),
                ],
            ),
        )


def test_marked_pages_go_to_their_target_under_memory_pressure() -> None:
    manager = _manager()
    stream = torch.cuda.Stream()
    first = manager.create_kv_cache(None, [])
    second = None
    try:
        assert manager.transition(0, HOST_HI) == (TransitionKind.PAGE_PRESSURE, MigrationOp.ENCODE_HIGH)
        assert manager.eviction_successor(0) == HOST_LO
        assert manager.pressure_targets(0) == [HOST_LO, HOST_HI]
        assert manager.pressure_targets(HOST_HI) == [] and manager.pressure_targets(HOST_LO) == []
        with pytest.raises(IndexError):
            manager.pressure_targets(7)

        prompt = list(range(4 * TOKENS_PER_BLOCK))
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt))
        first.commit(prompt)
        # The kept head and tail name host.hi. Nothing moves; the second call changes nothing.
        assert first.set_block_pressure_target([0, 3, 9], HOST_HI) == 2
        assert first.set_block_pressure_target([0, 3], HOST_HI) == 0
        info = first.get_page_info(0)
        assert info["pressure_target"].dtype == np.int8
        assert info["pressure_target"].tolist() == [HOST_HI, -1, -1, HOST_HI]
        assert info["level"].tolist() == [0, 0, 0, 0]
        # Refused: a level that does not exist, a layer group that does not exist, a level no pressure entry
        # leads into.
        with pytest.raises(IndexError):
            first.set_block_pressure_target([0], 9)
        with pytest.raises(IndexError):
            first.set_block_pressure_target([0], HOST_HI, [5])
        with pytest.raises(ValueError, match="no pressure entry into cache level 0"):
            first.set_block_pressure_target([0], 0)
        with pytest.raises(ValueError):
            manager.set_reuse_pressure_target(ReuseScope(), prompt, 0)
        # A layer group can be named; clearing with None.
        assert first.set_block_pressure_target([1], HOST_HI, [0]) == 1
        assert first.set_block_pressure_target([1, 2], None) == 1
        assert first.get_page_info(0)["pressure_target"].tolist() == [HOST_HI, -1, -1, HOST_HI]

        # The request is suspended and another one needs all of level 0: one eviction, two destinations.
        first.suspend()
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        info = first.get_page_info(0)
        assert info["level"].tolist() == [HOST_HI, HOST_LO, HOST_LO, HOST_HI]
        assert info["pressure_target"].tolist() == [HOST_HI, -1, -1, HOST_HI]
        assert info["bytes"].tolist() == [PAGE_BYTES, 2 * PAGE_BYTES, 2 * PAGE_BYTES, PAGE_BYTES]
        assert sorted(manager.get_level_counters()["moved"]) == [
            (0, HOST_HI, 0, "PRESSURE", 2),
            (0, HOST_LO, 0, "PRESSURE", 2),
        ]
        assert manager.migration_op_pages(0)["ENCODE_LOW"] == 2
        assert manager.migration_op_pages(0)["ENCODE_HIGH"] == 2
        second.close()
        second = None

        # The resume brings the pages back to level 0; the marks stayed with the pages that kept their bytes.
        assert first.resume(stream.cuda_stream)
        info = first.get_page_info(0)
        assert info["level"].tolist() == [0, 0, 0, 0]
        assert info["pressure_target"].tolist() == [HOST_HI, -1, -1, HOST_HI]
        assert manager.migration_op_pages(0)["DECODE_LOW"] == 2
        assert manager.migration_op_pages(0)["DECODE_HIGH"] == 2
        first.close()

        # Pages nobody holds: the same through the prompt.
        tokens, info = manager.get_reuse_page_info(ReuseScope(), prompt, 0)
        assert tokens == len(prompt) and info["pressure_target"].tolist() == [HOST_HI, -1, -1, HOST_HI]
        assert manager.set_reuse_pressure_target(ReuseScope(), prompt, HOST_HI) == 2
        assert manager.set_reuse_pressure_target(ReuseScope(), prompt, HOST_HI, [0]) == 0
        assert manager.set_reuse_pressure_target(ReuseScope(), prompt, None) == 4
        assert manager.get_reuse_page_info(ReuseScope(), prompt, 0)[1]["pressure_target"].tolist() == [-1] * 4
        assert manager.get_queued_page_info(0, 0)["pressure_target"].tolist() == [-1] * 4
    finally:
        for cache in (first, second):
            try:
                if cache is not None:
                    cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()
