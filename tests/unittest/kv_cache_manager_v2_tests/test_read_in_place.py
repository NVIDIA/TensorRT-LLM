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
"""Bindings of the read-in-place GPU cache level (prototype, level-mix)."""

import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _make_manager(read_in_place: bool) -> KVCacheManager:
    return KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TOKENS_PER_BLOCK,
            cache_tiers=[
                GpuCacheTierConfig(quota=8 << 20),
                GpuCacheTierConfig(quota=8 << 20, read_in_place=read_in_place),
                HostCacheTierConfig(quota=8 << 20),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)]
                )
            ],
        )
    )


def test_read_in_place_is_off_by_default() -> None:
    tier = GpuCacheTierConfig(quota=8 << 20)
    assert tier.read_in_place is False
    tier.read_in_place = True
    assert tier.read_in_place is True

    manager = _make_manager(read_in_place=False)
    stream = torch.cuda.Stream()
    try:
        assert manager.read_in_place_level is None
        with pytest.raises(RuntimeError):
            manager.get_in_place_pool_base_address(0)
        with pytest.raises(RuntimeError):
            manager.get_in_place_page_bytes(0)
        cache = manager.create_kv_cache(None, [])
        try:
            assert cache.resume(stream.cuda_stream) and cache.resize(3 * TOKENS_PER_BLOCK)
            cache.commit(list(range(3 * TOKENS_PER_BLOCK)))
            hot_before = list(cache.get_base_page_indices(0))
            assert cache.move_committed_pages_to_read_in_place_level() == 0
            assert list(cache.get_in_place_page_indices(0)) == [-1, -1, -1]
            assert list(cache.get_base_page_indices(0)) == hot_before
            assert all(index >= 0 for index in hot_before)
        finally:
            cache.close()
    finally:
        manager.shutdown()


def test_request_moves_committed_blocks_and_reads_them_in_place() -> None:
    manager = _make_manager(read_in_place=True)
    stream = torch.cuda.Stream()
    num_blocks = 6
    try:
        assert manager.read_in_place_level == 1
        base = manager.get_in_place_pool_base_address(0)
        page_bytes = manager.get_in_place_page_bytes(0)
        assert base > 0 and base % 16 == 0
        # The default codec is lossless: one block of the 1 MiB buffer, padded at most.
        assert page_bytes >= PAGE_BYTES

        cache = manager.create_kv_cache(None, [])
        try:
            assert cache.resume(stream.cuda_stream) and cache.resize(num_blocks * TOKENS_PER_BLOCK)
            cache.commit(list(range(num_blocks * TOKENS_PER_BLOCK)))
            assert list(cache.get_in_place_page_indices(0)) == [-1] * num_blocks

            # Keep the first block and the last block hot; the four blocks between them move.
            moved = cache.move_committed_pages_to_read_in_place_level(
                keep_first_tokens=TOKENS_PER_BLOCK, keep_last_tokens=TOKENS_PER_BLOCK
            )
            assert moved == num_blocks - 2
            hot = list(cache.get_base_page_indices(0))
            in_place = list(cache.get_in_place_page_indices(0))
            assert len(hot) == len(in_place) == num_blocks
            for block in range(num_blocks):
                if block in (0, num_blocks - 1):
                    assert hot[block] >= 0 and in_place[block] == -1
                else:
                    assert hot[block] == -1 and in_place[block] >= 0
            assert len({index for index in in_place if index >= 0}) == num_blocks - 2
            # Nothing more to move until the request grows.
            again = cache.move_committed_pages_to_read_in_place_level(
                TOKENS_PER_BLOCK, TOKENS_PER_BLOCK
            )
            assert again == 0
            assert list(cache.get_in_place_page_indices(0)) == in_place
        finally:
            cache.close()
    finally:
        manager.shutdown()
