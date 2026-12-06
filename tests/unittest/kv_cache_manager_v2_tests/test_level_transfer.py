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
"""Bindings of the page moves of KV cache manager V2 between cache levels.

The general transfer of an algorithm, page information, the counters of what moved and why (memory pressure, an
algorithm, a return, a fall-through), a page's own pressure target, and pages that arrive from a peer in the format
of the read-in-place level. The rules are tested natively (kvCacheManagerV2LevelTableTest).
"""

import numpy as np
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
    LevelConversion,
    ReuseScope,
    TransferResult,
    TransitionKind,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
LOW_PAGE_BYTES = 2 * PAGE_BYTES  # the native test codec pads a low page to twice the level-0 page
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
MOVED, ALREADY, NOT_ALLOWED, NO_PAGE = (
    TransferResult.MOVED,
    TransferResult.ALREADY_THERE,
    TransferResult.NOT_ALLOWED,
    TransferResult.NO_PAGE,
)
LOCKED, HELD = 0, 1


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(tiers, precisions, cells, layers=None, skipped=None) -> KVCacheManager:
    if layers is None:
        layers = [
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ]
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        level_precisions=precisions,
        transition_cells=cells,
        layers=layers,
        max_util_for_resume=1.0,
    )
    if skipped is not None:
        config.level_skipped_layer_groups = skipped
    sizes = {index: 2 * int(layer.buffers[0].size) for index, layer in enumerate(layers)}
    return KVCacheManager(
        config, cold_page_codec=_introspection.create_test_padding_cold_page_codec(sizes)
    )


def _close(manager, *caches) -> None:
    for cache in caches:
        try:
            if cache is not None:
                cache.close()
        except Exception:  # already closed
            pass
    manager.clear_reusable_blocks()
    manager.shutdown()


def _committed(manager, stream, prompt, reuse=False):
    cache = manager.create_kv_cache(ReuseScope() if reuse else None, [])
    assert cache.resume(stream.cuda_stream) and cache.resize(len(prompt))
    cache.commit(prompt)
    return cache


def _tree(manager, prompt, group=0) -> tuple:
    """(matched tokens, page info) of the reuse tree along a prompt.

    A suspended cache created for the prompt holds the matched pages where they are; it is closed again.
    """
    matched = int(manager.probe_reuse(ReuseScope(), prompt))
    cache = manager.create_kv_cache(ReuseScope(), prompt)
    try:
        info = cache.get_page_info(group)
    finally:
        cache.close()
    blocks = -(-matched // TOKENS_PER_BLOCK)
    return matched, {name: np.asarray(values)[:blocks] for name, values in info.items()}


def _four():
    """gpu.hi, gpu.lo, host.hi, host.lo."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def test_transfer_results_page_info_and_counters() -> None:
    # An algorithm moves level-0 pages to gpu.lo, and to host.lo for a suspended request (one encode each).
    cells = [(0, 1, TransitionKind.ALGORITHM), (0, 3, TransitionKind.ALGORITHM)]
    manager = _manager(_four(), [HIGH, LOW, HIGH, LOW], cells)
    stream = torch.cuda.Stream()
    cache = None
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        cache = _committed(manager, stream, prompt)
        assert manager.transfer_blocks([cache], [[0, 1, 9]], 1) == [[MOVED, MOVED, NO_PAGE]]
        assert manager.transfer_blocks([cache], [[0]], 1) == [[ALREADY]]
        info = cache.get_page_info(0)
        assert set(info) == {
            "level", "status", "committed", "full", "locked_by_caller", "queued", "priority", "num_lockers",
            "slot", "bytes", "pressure_target",
        }  # fmt: skip
        assert info["level"].dtype == np.int8 and info["level"].tolist() == [1, 1, 0, 0]
        assert (
            info["status"].tolist() == [LOCKED] * 4
            and info["committed"].all()
            and info["full"].all()
        )
        assert info["bytes"].tolist() == [LOW_PAGE_BYTES, LOW_PAGE_BYTES, PAGE_BYTES, PAGE_BYTES]
        assert info["slot"][0] == cache.get_in_place_page_indices(0)[0]
        assert list(cache.get_base_page_indices(0))[:2] == [-1, -1]  # a block is in one GPU level
        # gpu.hi -> host.hi belongs to memory pressure; a running request could not read a page at host.lo.
        assert manager.transfer_blocks([cache], [[2]], 2) == [[NOT_ALLOWED]]
        assert manager.transfer_blocks([cache], [[2]], 3) == [[NOT_ALLOWED]]
        # A low page is not taken back up by an algorithm: nobody defined that cell.
        assert manager.transfer_blocks([cache], [[0]], 0) == [[NOT_ALLOWED]]
        with pytest.raises(ValueError):  # blocks are named in ascending order
            manager.transfer_blocks([cache], [[1, 0]], 1)
        with pytest.raises(IndexError):
            manager.transfer_blocks([cache], [[0]], 9)
        cache.suspend()
        assert manager.transfer_blocks([cache], [[2, 3]], 3) == [[MOVED, MOVED]]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == [1, 1, 3, 3] and info["status"].tolist() == [HELD] * 4
        counters = manager.get_level_counters()
        assert sorted(counters["moved"]) == [(0, 1, 0, "ALGORITHM", 2), (0, 3, 0, "ALGORITHM", 2)]
        assert counters["dropped"] == []
        assert manager.conversion_pages(0)["ENCODE_LOW"] == 4
        assert manager.device_level_moves() == (2, 0)
        cache.close()
        cache = None
        # The pages belong to the reuse tree where they are.
        assert _tree(manager, prompt)[1]["level"].tolist() == [1, 1, 3, 3]
    finally:
        _close(manager, cache)


def test_a_page_that_falls_through_a_full_gpu_lo_is_booked_as_such() -> None:
    """A page that memory pressure moves past a full gpu.lo is booked as FALL_THROUGH.

    gpu.lo (two slots) holds the pages a running request reads in place, so memory pressure on gpu.hi cannot make room
    there: the evicted pages go past it to host.lo, quantized once, not as PRESSURE on a pair the matrix forbids.
    """
    tiers = [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=2 * LOW_PAGE_BYTES),
        HostCacheTierConfig(quota=64 << 20),
    ]
    cells = [
        (0, 1, TransitionKind.BOTH),
        (1, 0, TransitionKind.RETURN),
        (2, 0, TransitionKind.RETURN),
    ]
    manager = _manager(tiers, [HIGH, LOW, LOW], cells)
    stream = torch.cuda.Stream()
    reader = filler = None
    try:
        assert manager.transition(0, 2)[0] == TransitionKind.FORBIDDEN
        reader = _committed(manager, stream, list(range(1000, 1000 + 2 * TOKENS_PER_BLOCK)))
        assert manager.transfer_blocks([reader], [[0, 1]], 1) == [[MOVED, MOVED]]
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        _committed(manager, stream, prompt).close()
        filler = manager.create_kv_cache(None, [])
        assert filler.resume(stream.cuda_stream) and filler.resize(8 * TOKENS_PER_BLOCK)
        moved = {
            (src, dst, cause): pages
            for src, dst, _, cause, pages in manager.get_level_counters()["moved"]
        }
        assert moved.get((0, 2, "FALL_THROUGH"), 0) == 4, moved
        assert (0, 2, "PRESSURE") not in moved and moved.get((0, 1, "PRESSURE"), 0) == 0, moved
        assert manager.conversion_pages()["ENCODE_LOW"] == 2 + 4
        assert _tree(manager, prompt)[1]["level"].tolist() == [2] * 4
    finally:
        _close(manager, reader, filler)


def test_commit_recomputed_suffix_with_full_read_in_place_pool() -> None:
    tiers = [
        GpuCacheTierConfig(quota=8 * PAGE_BYTES),
        GpuCacheTierConfig(quota=2 * LOW_PAGE_BYTES),
        HostCacheTierConfig(quota=8 * LOW_PAGE_BYTES),
    ]
    cells = [(0, 1, TransitionKind.BOTH), (0, 2, TransitionKind.ALGORITHM)]
    manager = _manager(tiers, [HIGH, LOW, LOW], cells)
    stream = torch.cuda.Stream()
    first = reader = None
    try:
        prompt = list(range(3 * TOKENS_PER_BLOCK))
        first = _committed(manager, stream, prompt, reuse=True)
        first.suspend()
        assert manager.transfer_blocks([first], [[0, 1, 2]], 2) == [[MOVED] * 3]

        # The reused prefix pins both low GPU slots. The suffix was recomputed in a hot slot.
        prefix = 2 * TOKENS_PER_BLOCK
        reader = manager.create_kv_cache(ReuseScope(), prompt[:prefix])
        assert reader.resume(stream.cuda_stream) and reader.resize(len(prompt))
        assert reader.get_page_info(0)["level"].tolist() == [1, 1, 0]
        hot_slot = reader.get_base_page_indices(0)[2]
        reader.commit(prompt[prefix:])
        matched, info = _tree(manager, prompt)
        assert matched == len(prompt) and info["level"].tolist() == [1, 1, 0]
        assert info["slot"][2] == hot_slot
        assert first.get_page_info(0)["level"][2] == 2
    finally:
        _close(manager, reader, first)


def test_a_layer_group_without_slots_in_gpu_lo_leaves_the_gpu_as_it_is() -> None:
    """Cold page without re-quantization with a high-precision host level.

    The sliding-window layer group is not read in gpu.lo and holds no slots there nor in host.lo; memory pressure
    sends its pages to host.hi (the cell a page otherwise takes only with a mark), losslessly, while the
    full-attention group is quantized into gpu.lo.
    """
    layers = [
        AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)]),
        AttentionLayerConfig(
            layer_id=1,
            buffers=[BufferConfig(role="key", size=2 * PAGE_BYTES)],
            sliding_window_size=8,
        ),
    ]
    tiers = [
        GpuCacheTierConfig(quota=16 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=32 << 20),
        HostCacheTierConfig(quota=32 << 20),
    ]
    cells = [
        (0, 1, TransitionKind.PRESSURE),
        (1, 0, TransitionKind.RETURN),
        (3, 0, TransitionKind.RETURN),
        (0, 2, TransitionKind.PAGE_PRESSURE),
    ]
    full, window = 0, 1
    manager = _manager(
        tiers, [HIGH, LOW, HIGH, LOW], cells, layers, skipped=[[], [window], [full], [window]]
    )
    try:
        assert [manager.holds_layer_group(level, window) for level in range(4)] == [
            True,
            False,
            True,
            False,
        ]
        assert [manager.holds_layer_group(level, full) for level in range(4)] == [
            True,
            True,
            False,
            True,
        ]
        assert manager.pressure_target(0, full) == 1 and manager.pressure_target(0, window) == 2
        assert manager.is_read_in_place_layer_group(
            full
        ) and not manager.is_read_in_place_layer_group(window)
    finally:
        manager.shutdown()
    # A layer group that no level of its route holds is refused.
    with pytest.raises(ValueError):
        _manager(
            tiers, [HIGH, LOW, HIGH, LOW], cells, layers, skipped=[[], [window], [window], [window]]
        )


def test_marked_pages_go_to_their_pressure_target() -> None:
    """Cold page with a kept window: a page that names host.hi goes there as it is.

    Level-0 pages fall into host.lo (quantized). One eviction, two destinations; the marks stay with the pages that
    keep their bytes.
    """
    host_hi, host_lo = 1, 2
    tiers = [
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]
    cells = [
        (0, host_lo, TransitionKind.PRESSURE),
        (host_lo, 0, TransitionKind.RETURN),
        (0, host_hi, TransitionKind.PAGE_PRESSURE),
    ]
    manager = _manager(tiers, [HIGH, HIGH, LOW], cells)
    stream = torch.cuda.Stream()
    first = second = None
    try:
        assert manager.transition(0, host_hi) == (
            TransitionKind.PAGE_PRESSURE,
            LevelConversion.ENCODE_HIGH,
        )
        assert manager.eviction_successor(0) == host_lo
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        first = _committed(manager, stream, prompt)
        assert first.mark_block_pressure_level([0, 3, 9], host_hi) == 2  # block 9 does not exist
        assert first.mark_block_pressure_level([0, 3], host_hi) == 0
        assert first.get_page_info(0)["pressure_target"].tolist() == [host_hi, -1, -1, host_hi]
        with pytest.raises(IndexError):
            first.mark_block_pressure_level([0], 9)
        with pytest.raises(ValueError, match="no pressure entry into cache level 0"):
            first.mark_block_pressure_level([0], 0)
        first.suspend()
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        info = first.get_page_info(0)
        assert info["level"].tolist() == [host_hi, host_lo, host_lo, host_hi]
        assert info["bytes"].tolist() == [PAGE_BYTES, LOW_PAGE_BYTES, LOW_PAGE_BYTES, PAGE_BYTES]
        assert sorted(manager.get_level_counters()["moved"]) == [
            (0, host_hi, 0, "PRESSURE", 2),
            (0, host_lo, 0, "PRESSURE", 2),
        ]
        second.close()
        second = None
        assert first.resume(stream.cuda_stream)
        assert first.get_page_info(0)["pressure_target"].tolist() == [host_hi, -1, -1, host_hi]
        assert (
            manager.conversion_pages(0)["DECODE_LOW"] == 2
            and manager.conversion_pages(0)["DECODE_HIGH"] == 2
        )
        first.close()
        first = None
        # Pages nobody runs with, through the prompt.
        assert manager.mark_reuse_pressure_level(ReuseScope(), prompt, None) == 2
        assert _tree(manager, prompt)[1]["pressure_target"].tolist() == [-1] * 4
    finally:
        _close(manager, first, second)


def test_incoming_pages_are_reserved_at_the_read_in_place_level() -> None:
    """The generation side of disaggregated serving: blocks 1 to 3 arrive in the low format.

    Their pages are reserved in gpu.lo (uncommitted, locked, no slot at level 0), keep their slot and bytes through
    suspend / resume and the commit, and move nowhere.
    """
    tiers = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)]
    manager = _manager(tiers, [HIGH, LOW], [(0, 1, TransitionKind.ALGORITHM)])
    stream = torch.cuda.Stream()
    cache = manager.create_kv_cache(None, [])
    try:
        prompt = list(range(100, 100 + 5 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream)
        assert cache.resize_with_incoming_levels(len(prompt), len(prompt), [[1, 2, 3]]) is True
        levels = [0, 1, 1, 1, 0]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels and info["status"].tolist() == [LOCKED] * 5
        assert not info["committed"].any()
        in_place = list(cache.get_in_place_page_indices(0))
        assert [slot >= 0 for slot in cache.get_base_page_indices(0)] == [
            level == 0 for level in levels
        ]
        assert [slot >= 0 for slot in in_place] == [level == 1 for level in levels]
        base, nbytes = (
            int(manager.get_in_place_pool_base_address(0)),
            int(manager.get_in_place_page_bytes(0)),
        )
        contents = {}
        for block in (1, 2, 3):
            page = convert_to_torch_tensor(
                TensorWrapper(base + in_place[block] * nbytes, torch.int64, [nbytes // 8])
            )
            contents[block] = (page, torch.full_like(page, block + 1))
            page.copy_(contents[block][1])
        torch.cuda.synchronize()
        cache.suspend()
        assert cache.resume(stream.cuda_stream)
        cache.commit(prompt)
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels and info["committed"].all()
        assert list(cache.get_in_place_page_indices(0)) == in_place
        assert all(torch.equal(page, expected) for page, expected in contents.values())
        assert manager.get_level_counters()["moved"] == []
    finally:
        _close(manager, cache)
