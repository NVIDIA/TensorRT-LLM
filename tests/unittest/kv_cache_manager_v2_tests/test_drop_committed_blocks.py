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
"""KVCacheManager.drop_committed_blocks (C++): a handed-off chain leaves the reuse tree.

GPU only (KVCM v2 allocates its pools with CUDA VMM). Run on the cluster image built from the
same commit.
"""

import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CudaStream,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TPB = 4


@pytest.fixture(scope="module", autouse=True)
def cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(quota: int = 8 << 20, swa: bool = False) -> KVCacheManager:
    layers = [AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=4096)])]
    if swa:
        layers.append(
            AttentionLayerConfig(
                layer_id=1, buffers=[BufferConfig(role="key", size=4096)], sliding_window_size=8
            )
        )
    return KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[GpuCacheTierConfig(quota=quota)],
            layers=layers,
            enable_stats=True,
        )
    )


def _commit_chain(manager: KVCacheManager, tokens, stream):
    cache = manager.create_kv_cache(None, tokens)
    assert cache.resume(stream)
    assert cache.resize(len(tokens))
    rest = tokens[cache.num_committed_tokens :]
    if rest:
        cache.commit(rest)
    return cache


def _free_slots(manager: KVCacheManager) -> int:
    return sum(s.free for s in manager.get_storage_statistics(GPU_LEVEL))


def test_drop_committed_blocks_removes_a_closed_chain_from_the_tree():
    manager = _manager(swa=True)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        tokens = list(range(100, 124))  # 6 full blocks
        cache = _commit_chain(manager, tokens, stream)
        cache.suspend()
        cache.close()
        assert manager.probe_reuse(None, tokens) > 0
        free0 = _free_slots(manager)
        view = torch.tensor(tokens, dtype=torch.int32).numpy()
        counts = manager.drop_committed_blocks(None, view, [2, 6])
        assert counts["matched_blocks"] == 6
        assert counts["dropped"] > 0 and counts["held"] == 0
        assert manager.probe_reuse(None, tokens) <= 2 * TPB
        assert _free_slots(manager) > free0
        # Idempotent: nothing left in the range.
        again = manager.drop_committed_blocks(None, view, [2, 6])
        assert again["dropped"] == 0
    finally:
        manager.shutdown()


def test_drop_committed_blocks_leaves_pages_a_request_holds():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        tokens = list(range(7, 7 + 16))
        first = _commit_chain(manager, tokens, stream)
        first.suspend()
        first.close()
        reader = manager.create_kv_cache(None, tokens)  # matches the chain and holds its pages
        try:
            assert reader.resume(stream)
            view = torch.tensor(tokens, dtype=torch.int32).numpy()
            counts = manager.drop_committed_blocks(None, view, [0, 4])
            assert counts["held"] > 0 and counts["dropped"] == 0
        finally:
            reader.suspend()
            reader.close()
        assert manager.probe_reuse(None, tokens) > 0  # held pages stayed in the tree
    finally:
        manager.shutdown()


def test_dropping_a_shared_block_prunes_every_chain_below_it():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        prefix = list(range(100, 108))  # 2 full blocks shared by both chains
        chain_a = prefix + list(range(200, 216))
        chain_b = prefix + list(range(300, 316))
        for tokens in (chain_a, chain_b):
            cache = _commit_chain(manager, tokens, stream)
            cache.suspend()
            cache.close()
        assert manager.probe_reuse(None, chain_b) > 2 * TPB
        view_a = torch.tensor(chain_a, dtype=torch.int32).numpy()
        # Only chain A's own blocks: chain B keeps its blocks.
        counts = manager.drop_committed_blocks(None, view_a, [2, 6])
        assert counts["matched_blocks"] == 6 and counts["dropped"] > 0
        assert manager.probe_reuse(None, chain_a) <= 2 * TPB
        assert manager.probe_reuse(None, chain_b) > 2 * TPB
        # A shared block: every chain below it goes with it.
        counts = manager.drop_committed_blocks(None, view_a, [1, 2])
        assert counts["matched_blocks"] == 2 and counts["dropped"] > 0
        assert manager.probe_reuse(None, chain_b) <= TPB
    finally:
        manager.shutdown()


def test_drop_committed_blocks_rejects_an_odd_range_list():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        tokens = list(range(40, 48))
        cache = _commit_chain(manager, tokens, stream)
        cache.suspend()
        cache.close()
        view = torch.tensor(tokens, dtype=torch.int32).numpy()
        with pytest.raises(ValueError, match="pairs"):
            manager.drop_committed_blocks(None, view, [0])
        assert manager.probe_reuse(None, tokens) > 0  # nothing dropped
    finally:
        manager.shutdown()
