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
"""Binding of ``_KVCache.resize_incoming`` in KV cache manager V2.

The pages of blocks that arrive from a peer in the low format (disaggregated serving, the generation side) are
reserved at the read-in-place level. The rules are tested natively (kvCacheManagerV2LevelTableTest, suite
KvCacheManagerV2IncomingTest).
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CachePrecision,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    ReuseScope,
    TransitionKind,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
LOW_PAGE_BYTES = 2 * PAGE_BYTES  # the test codec pads: a low page is twice the level-0 page
GPU_LO = 1
LOCKED = 0


def _manager() -> KVCacheManager:
    """gpu.hi (8 pages) and gpu.lo read in place (4 pages); only gpu.hi -> gpu.lo, an algorithm's cell."""
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=[GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)],
        cache_tier_precisions=[CachePrecision.HIGH, CachePrecision.LOW],
        transition_cells=[(0, GPU_LO, TransitionKind.ALGORITHM)],
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ],
        max_util_for_resume=1.0,
    )
    codec = _introspection.create_test_padding_cold_page_codec({0: LOW_PAGE_BYTES})
    return KVCacheManager(config, cold_page_codec=codec)


def _free(manager: KVCacheManager, level: int) -> int:
    group = manager.get_life_cycle_pool_group_indices(level)[0]
    return int(manager.get_storage_statistics(level)[group].free)


def _low_page(manager: KVCacheManager, slot: int) -> torch.Tensor:
    """The low page at ``slot`` of the read-in-place level, where the transfer writes it."""
    nbytes = int(manager.get_in_place_page_bytes(0))
    address = int(manager.get_in_place_pool_base_address(0)) + int(slot) * nbytes
    return convert_to_torch_tensor(TensorWrapper(address, torch.int64, [nbytes // 8]))


def test_incoming_pages_are_reserved_at_the_read_in_place_level_and_stay_there() -> None:
    torch.empty(1, device="cuda")
    manager = _manager()
    stream = torch.cuda.Stream()
    cache = manager.create_kv_cache(None, [])
    try:
        prompt = list(range(100, 100 + 5 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream)
        hot_free, low_free = _free(manager, 0), _free(manager, GPU_LO)
        # Five blocks arrive, blocks 1 to 3 in the low format: unwritten pages of gpu.lo, locked by the
        # request, without a slot at level 0.
        assert cache.resize_incoming(len(prompt), len(prompt), [[1, 2, 3]]) is True
        levels = [0, GPU_LO, GPU_LO, GPU_LO, 0]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels and info["status"].tolist() == [LOCKED] * 5
        assert not info["committed"].any()
        in_place = list(cache.get_in_place_page_indices(0))
        assert [slot >= 0 for slot in cache.get_base_page_indices(0)] == [b == 0 for b in levels]
        assert [slot >= 0 for slot in in_place] == [b == GPU_LO for b in levels]
        assert _free(manager, 0) == hot_free - 2 and _free(manager, GPU_LO) == low_free - 3
        # The peer writes each page where the read-in-place table says; a suspend and a resume keep it.
        contents = {}
        for block in (1, 2, 3):
            contents[block] = torch.full(
                (LOW_PAGE_BYTES // 8,), block + 1, dtype=torch.int64, device="cuda"
            )
            _low_page(manager, in_place[block]).copy_(contents[block])
        torch.cuda.synchronize()
        cache.suspend()
        assert cache.resume(stream.cuda_stream)
        assert list(cache.get_in_place_page_indices(0)) == in_place
        # Committed like any block: the level, the slot and the bytes stay; nothing was moved for it.
        cache.commit(prompt)
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels and info["committed"].all()
        assert list(cache.get_in_place_page_indices(0)) == in_place
        for block, content in contents.items():
            assert torch.equal(_low_page(manager, in_place[block]), content)
        assert manager.get_level_counters()["moved"] == []
        cache.close()
        # The reuse tree has the pages where they are: a suspended request that reuses the prompt holds them.
        cache = manager.create_kv_cache(ReuseScope(), prompt)
        assert cache.get_page_info(0)["level"].tolist() == levels
    finally:
        if cache is not None:
            cache.close()
        manager.clear_reusable_blocks()
        manager.shutdown()
