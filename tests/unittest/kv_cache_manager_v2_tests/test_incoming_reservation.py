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
"""Binding of ``_KVCache.resize_incoming`` in KV cache manager V2: pages reserved for blocks that arrive from a peer.

Disaggregated serving, the generation side, with a read-in-place level (gpu.lo): a block that the context server
holds in the low format arrives in the low format. ``resize_incoming(capacity, history_length, in_place_blocks)``
is ``resize`` with the named pages reserved at the read-in-place level: uncommitted, locked by the request, no
bytes yet, and never a slot at level 0. The peer writes the page at the address the read-in-place table gives; the
commit keeps the level. The rules themselves are tested natively (kvCacheManagerV2LevelTableTest, suite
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
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LevelRouteConfig,
    LogicError,
    ReuseScope,
    TransferResult,
    TransitionKind,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
LOW_PAGE_BYTES = 2 * PAGE_BYTES  # the test codec pads: a low page is twice the level-0 page
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
GPU_LO = 1
LOCKED, HELD, DROPPABLE = 0, 1, 2


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(with_host: bool) -> KVCacheManager:
    """gpu.hi (8 pages), gpu.lo read in place (4 pages); with_host: also host.hi (8 pages) and host.lo (8).

    Only the cells a behaviour defined: gpu.hi -> gpu.lo is an algorithm's, nothing else joins the GPU levels.
    """
    tiers = [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20, read_in_place=True),
    ]
    precisions = [HIGH, LOW]
    if with_host:
        tiers += [HostCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=16 << 20)]
        precisions += [HIGH, LOW]
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        cache_tier_precisions=precisions,
        level_routes=LevelRouteConfig(
            defined_cells_only=True, transitions=[(0, GPU_LO, TransitionKind.ALGORITHM)]
        ),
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


def _total(manager: KVCacheManager, level: int) -> int:
    group = manager.get_life_cycle_pool_group_indices(level)[0]
    return int(manager.get_storage_statistics(level)[group].total)


def _low_page(manager: KVCacheManager, slot: int) -> torch.Tensor:
    """The low page at `slot` of the read-in-place level, where the transfer code writes it."""
    nbytes = int(manager.get_in_place_page_bytes(0))
    address = int(manager.get_in_place_pool_base_address(0)) + int(slot) * nbytes
    return convert_to_torch_tensor(TensorWrapper(address, torch.int64, [nbytes // 8]))


def _content(block: int) -> torch.Tensor:
    return torch.full((LOW_PAGE_BYTES // 8,), 0x0101010101010101 * (block + 1), dtype=torch.int64, device="cuda")


def _close_all(manager: KVCacheManager, *caches) -> None:
    for cache in caches:
        try:
            if cache is not None:
                cache.close()
        except Exception:  # already closed
            pass
    manager.clear_reusable_blocks()
    manager.shutdown()


def test_blocks_arrive_at_the_read_in_place_level_and_stay_there() -> None:
    manager = _manager(with_host=True)
    stream = torch.cuda.Stream()
    host_lo = 3
    first = manager.create_kv_cache(None, [])
    second = third = None
    try:
        assert manager.read_in_place_level == GPU_LO
        assert int(manager.get_in_place_page_bytes(0)) == LOW_PAGE_BYTES
        prompt = list(range(100, 100 + 5 * TOKENS_PER_BLOCK))
        assert first.resume(stream.cuda_stream)
        hot_free, low_free = _free(manager, 0), _free(manager, GPU_LO)
        assert low_free == _total(manager, GPU_LO) == 4

        # Five blocks arrive; blocks 1, 2 and 3 in the low format.
        assert first.resize_incoming(len(prompt), len(prompt), [[1, 2, 3]]) is True
        assert first.capacity == len(prompt) and first.history_length == len(prompt)
        assert first.num_committed_tokens == 0
        info = first.get_page_info(0)
        assert info["level"].tolist() == [0, GPU_LO, GPU_LO, GPU_LO, 0]
        assert not info["committed"].any() and not info["full"].any()
        assert info["status"].tolist() == [LOCKED] * 5 and info["locked_by_caller"].all()
        assert info["bytes"].tolist() == [PAGE_BYTES] + [LOW_PAGE_BYTES] * 3 + [PAGE_BYTES]
        base = list(first.get_base_page_indices(0))
        in_place = list(first.get_in_place_page_indices(0))
        # The level-0 table has no slot for a reserved page; the read-in-place table has it and nothing else.
        assert [index >= 0 for index in base] == [True, False, False, False, True]
        assert [index >= 0 for index in in_place] == [False, True, True, True, False]
        assert in_place[1:4] == info["slot"].tolist()[1:4] and len(set(in_place[1:4])) == 3
        assert _free(manager, 0) == hot_free - 2 and _free(manager, GPU_LO) == low_free - 3
        counters = manager.get_level_counters()
        assert counters["moved"] == [] and counters["dropped"] == []
        assert all(count == 0 for count in manager.migration_op_pages(0).values())
        # An algorithm leaves a reserved page alone.
        assert manager.transfer_blocks([first], [[1, 4]], GPU_LO) == [
            [TransferResult.ALREADY_THERE, TransferResult.NOT_ALLOWED]
        ]

        # The bytes arrive: the peer writes each low page at the address the read-in-place table gives.
        for block in (1, 2, 3):
            _low_page(manager, in_place[block]).copy_(_content(block))
        torch.cuda.synchronize()

        # A suspend and a resume keep the reservation and what was written into it.
        first.suspend()
        info = first.get_page_info(0)
        assert info["level"].tolist() == [0, GPU_LO, GPU_LO, GPU_LO, 0]
        assert info["status"].tolist() == [HELD] * 5 and not info["committed"].any()
        assert first.resume(stream.cuda_stream)
        assert list(first.get_in_place_page_indices(0)) == in_place
        assert list(first.get_base_page_indices(0)) == base

        # Committed like any block: the level and the slot stay, the page is read in place.
        first.commit(prompt)
        info = first.get_page_info(0)
        assert info["level"].tolist() == [0, GPU_LO, GPU_LO, GPU_LO, 0]
        assert info["committed"].all() and info["full"].all() and info["status"].tolist() == [LOCKED] * 5
        assert list(first.get_in_place_page_indices(0)) == in_place
        for block in (1, 2, 3):
            assert torch.equal(_low_page(manager, in_place[block]), _content(block))
        first.close()
        first = None
        tokens, info = manager.get_reuse_page_info(ReuseScope(), prompt, 0)
        assert tokens == len(prompt)
        assert info["level"].tolist() == [0, GPU_LO, GPU_LO, GPU_LO, 0]
        assert info["status"].tolist() == [DROPPABLE] * 5

        # Another request receives four low blocks: gpu.lo makes room with its own unheld pages, which go down its
        # own chain as they are. Level 0 is not asked for anything.
        hot_free = _free(manager, 0)
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream)
        assert second.resize_incoming(4 * TOKENS_PER_BLOCK, 4 * TOKENS_PER_BLOCK, [[0, 1, 2, 3]]) is True
        assert _free(manager, 0) == hot_free and _free(manager, GPU_LO) == 0
        assert manager.get_level_counters()["moved"] == [(GPU_LO, host_lo, 0, "PRESSURE", 3)]
        assert manager.get_reuse_page_info(ReuseScope(), prompt, 0)[1]["level"].tolist() == [0, 3, 3, 3, 0]
        second.close()
        second = None
        assert _free(manager, GPU_LO) == 4

        # The first prompt is reused: its low pages return to gpu.lo by a plain copy with the bytes that arrived.
        third = manager.create_kv_cache(None, prompt)
        assert third.num_committed_tokens == len(prompt)
        assert third.resume(stream.cuda_stream)
        info = third.get_page_info(0)
        assert info["level"].tolist() == [0, GPU_LO, GPU_LO, GPU_LO, 0]
        torch.cuda.synchronize()
        returned = list(third.get_in_place_page_indices(0))
        for block in (1, 2, 3):
            assert torch.equal(_low_page(manager, returned[block]), _content(block))
        assert sorted(manager.get_level_counters()["moved"]) == [
            (GPU_LO, host_lo, 0, "PRESSURE", 3),
            (host_lo, GPU_LO, 0, "RETURN", 3),
        ]
        ops = manager.migration_op_pages(0)
        assert ops["ENCODE_LOW"] == 0 and ops["DECODE_LOW"] == 0
    finally:
        _close_all(manager, first, second, third)


def test_no_room_changes_nothing_and_a_close_releases_the_reservation() -> None:
    manager = _manager(with_host=False)
    stream = torch.cuda.Stream()
    holder = manager.create_kv_cache(None, [])
    request = manager.create_kv_cache(None, [])
    try:
        # A running request reads three of the four pages of gpu.lo.
        held = list(range(3 * TOKENS_PER_BLOCK))
        assert holder.resume(stream.cuda_stream) and holder.resize(len(held))
        holder.commit(held)
        assert manager.transfer_blocks([holder], [[0, 1, 2]], GPU_LO) == [[TransferResult.MOVED] * 3]
        assert _free(manager, GPU_LO) == 1
        hot_free = _free(manager, 0)

        tokens = 4 * TOKENS_PER_BLOCK
        assert request.resume(stream.cuda_stream)
        # Two low pages do not fit: False, and the request and both levels are as before.
        assert request.resize_incoming(tokens, tokens, [[0, 1]]) is False
        assert request.capacity == 0 and request.history_length == 0
        assert len(request.get_page_info(0)["level"]) == 0
        assert _free(manager, 0) == hot_free and _free(manager, GPU_LO) == 1
        assert holder.get_page_info(0)["level"].tolist() == [GPU_LO] * 3
        # What the scheduler does after a refusal, and the next pass.
        request.suspend()
        assert _free(manager, 0) == hot_free and _free(manager, GPU_LO) == 1
        assert request.resume(stream.cuda_stream)
        assert request.resize_incoming(tokens, tokens, [[0]]) is True
        assert request.get_page_info(0)["level"].tolist() == [GPU_LO, 0, 0, 0]
        assert _free(manager, 0) == hot_free - 3 and _free(manager, GPU_LO) == 0

        # The request ends before its bytes arrived: every slot is free again, nothing is in the reuse tree.
        request.close()
        assert _free(manager, 0) == hot_free and _free(manager, GPU_LO) == 1
        assert manager.get_reuse_page_info(ReuseScope(), list(range(500, 500 + tokens)), 0)[0] == 0
        assert manager.get_level_counters()["dropped"] == []
    finally:
        _close_all(manager, holder, request)


def test_what_cannot_be_named_is_refused_and_nothing_named_is_resize() -> None:
    manager = _manager(with_host=False)
    stream = torch.cuda.Stream()
    request = manager.create_kv_cache(None, [])
    try:
        tokens = 4 * TOKENS_PER_BLOCK
        assert request.resume(stream.cuda_stream)
        with pytest.raises(ValueError, match="strictly ascending"):
            request.resize_incoming(tokens, tokens, [[2, 1]])
        with pytest.raises(ValueError, match="not a full block"):
            request.resize_incoming(tokens, tokens - 1, [[3]])
        with pytest.raises(ValueError, match="not a full block"):
            request.resize_incoming(tokens, tokens, [[4]])
        with pytest.raises(IndexError, match="no layer group 1"):
            request.resize_incoming(tokens, tokens, [[], [0]])
        assert request.capacity == 0 and _free(manager, 0) == _total(manager, 0)
        request.suspend()
        with pytest.raises(LogicError, match="ACTIVE"):
            request.resize_incoming(tokens, tokens, [[0]])
        assert request.resume(stream.cuda_stream)
        # Nothing named: resize().
        assert request.resize_incoming(tokens, tokens, []) is True
        assert request.get_page_info(0)["level"].tolist() == [0, 0, 0, 0]
        # No new capacity: a page the request has, uncommitted and at level 0, is exchanged for a reserved one.
        assert request.resize_incoming(None, None, [[1]]) is True
        assert request.get_page_info(0)["level"].tolist() == [0, GPU_LO, 0, 0]
        assert _free(manager, 0) == _total(manager, 0) - 3 and _free(manager, GPU_LO) == _total(manager, GPU_LO) - 1
        # A block the request has committed is not received.
        request.commit(list(range(TOKENS_PER_BLOCK)))
        with pytest.raises(ValueError, match="has committed"):
            request.resize_incoming(None, None, [[0]])
    finally:
        _close_all(manager, request)

    # A manager without a level list: nothing named is resize(); a named block has nowhere to arrive.
    plain = KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TOKENS_PER_BLOCK,
            cache_tiers=[GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)],
            layers=[
                AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
            ],
            max_util_for_resume=1.0,
        )
    )
    one = plain.create_kv_cache(None, [])
    two = plain.create_kv_cache(None, [])
    try:
        tokens = 3 * TOKENS_PER_BLOCK
        assert one.resume(stream.cuda_stream) and two.resume(stream.cuda_stream)
        assert plain.read_in_place_level is None
        with pytest.raises(LogicError, match="no read-in-place level"):
            two.resize_incoming(tokens, tokens, [[0]])
        assert one.resize(tokens, tokens) is True
        assert two.resize_incoming(tokens, tokens, []) is True
        for key in ("level", "status", "committed", "bytes"):
            assert two.get_page_info(0)[key].tolist() == one.get_page_info(0)[key].tolist()
        assert (two.capacity, two.history_length) == (one.capacity, one.history_length)
        assert list(two.get_in_place_page_indices(0)) == [-1, -1, -1]
        assert all(index >= 0 for index in two.get_base_page_indices(0))
    finally:
        _close_all(plain, one, two)
