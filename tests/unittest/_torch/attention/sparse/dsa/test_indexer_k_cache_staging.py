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
"""CPU-only unit tests for DSA indexer K-cache staging ring and incremental shadow.

Covers:
1. 1D contiguous pinned staging ring views and capacity growth.
2. Async H2D copy dispatch (contiguous fast path, ``cuMemcpy2DAsync`` descriptor
   for strided 2D destinations, error reporting, and per-row contiguous fallback).
3. Fallback ``prepare_for_indexer_k_cache()`` staging (eager 1D ring + dedicated
   ``host_block_table`` validation during CUDA-graph capture).
4. Incremental host shadow lifecycle (bulk miss, steady-state zero-copy, tail
   delta, batch shrink, per-row replacement, out-of-pool fallback, and cross-
   metadata host buffer sync).
5. ``weakref.finalize`` detachment on invalidation, capacity eviction, and GC.
6. Draft-forward snapshot compatibility (``_snapshot_draft_host_copies``) and
   subclass opt-out (``_use_incremental_ix_bt_shadow = False``).
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
    CopySite,
    DSACopySite,
    DSAtrtllmAttentionMetadata,
    _async_h2d_copy,
    _cu_memcpy_2d_h2d_async,
    device_copy,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _isolate_global_staging_state():
    """Keep process-global shadow and staging ring caches isolated per test."""
    saved_shadows = dict(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS)
    saved_rings = dict(DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS)
    DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.clear()
    DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS.clear()
    try:
        yield
    finally:
        for key in list(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS):
            DSAtrtllmAttentionMetadata._pop_global_ix_bt_shadow(key)
        DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.update(saved_shadows)
        DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS.clear()
        DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS.update(saved_rings)


class _DummyIndexMapper:
    def __init__(self, req_to_row: dict[int, int]):
        self.req_to_row = req_to_row

    def get_index(self, request_id: int) -> int:
        return self.req_to_row[request_id]

    def get_copy_index(self, request_ids, num_contexts, beam_width):
        return torch.tensor([self.req_to_row[rid] for rid in request_ids], dtype=torch.int32)


class _DummyCacheManager:
    def __init__(
        self,
        max_requests: int = 16,
        max_cols: int = 8,
        *,
        tokens_per_block: int = 64,
        blocks_in_primary_pool: int = 1000,
        page_scale: int = 2,
        max_beam_width: int = 1,
        bad_page_index: int = -1,
        use_kv_cache_map: bool = True,
    ):
        self.tokens_per_block = tokens_per_block
        self.max_blocks_per_seq = max_cols
        self.blocks_in_primary_pool = blocks_in_primary_pool
        self.indexer_k_cache_page_scale = page_scale
        self.max_beam_width = max_beam_width
        self._bad_page_index = bad_page_index
        self.host_kv_cache_block_offsets = torch.zeros(
            (1, max_requests * max_beam_width, 2, max_cols), dtype=torch.int32
        )
        self.req_to_row: dict[int, int] = {}
        self.index_mapper = _DummyIndexMapper(self.req_to_row)
        self.kv_cache_map: dict[int, SimpleNamespace] | None = {} if use_kv_cache_map else None
        self.pool_override: dict[int, int] = {}
        self.get_pool_calls = 0

    def set_request_blocks(self, req_id: int, row_idx: int, blocks: list[int]) -> None:
        self.req_to_row[req_id] = row_idx
        slot = row_idx * self.max_beam_width
        self.host_kv_cache_block_offsets[0, slot, 0].fill_(self._bad_page_index)
        if blocks:
            self.host_kv_cache_block_offsets[0, slot, 0, : len(blocks)] = torch.tensor(
                blocks, dtype=torch.int32
            )
        if self.kv_cache_map is not None:
            self.kv_cache_map[req_id] = SimpleNamespace(num_blocks=len(blocks))

    def get_pool_block_indices(self, num_seqs, *, request_ids, num_contexts, beam_width):
        self.get_pool_calls += 1
        rows = [self.req_to_row[rid] * self.max_beam_width for rid in request_ids]
        out = self.host_kv_cache_block_offsets[0, rows, 0, :].clone()
        for raw_id, phys_id in self.pool_override.items():
            out[out == raw_id] = phys_id
        return out.clamp(min=0, max=self.blocks_in_primary_pool - 1).to(torch.int32)


class _DummyPool:
    """Weak-referenceable stand-in for cuda_graph_buffers."""


def _make_metadata(
    cache_manager: _DummyCacheManager,
    pool: _DummyPool,
    *,
    max_num_sequences: int = 8,
    max_cols: int = 8,
    block_table: torch.Tensor | None = None,
    indexer_offsets: torch.Tensor | None = None,
) -> DSAtrtllmAttentionMetadata:
    md = object.__new__(DSAtrtllmAttentionMetadata)
    md.kv_cache_manager = cache_manager
    md.cuda_graph_buffers = pool
    md.max_num_sequences = max_num_sequences
    md.enable_helix = False
    md.beam_width = 1
    md._num_contexts = 0
    md._num_generations = 0
    md.request_ids = []
    md._seq_lens = torch.empty(0, dtype=torch.int32)
    md._seq_lens_kv = md._seq_lens
    md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[], num_extra_kv_tokens=0)
    md.block_table = (
        block_table
        if block_table is not None
        else torch.full((max_num_sequences, max_cols), -1, dtype=torch.int32)
    )
    md.host_block_table = torch.full_like(md.block_table, -1)
    md.indexer_k_cache_block_offsets = (
        indexer_offsets
        if indexer_offsets is not None
        else torch.zeros((max_num_sequences, max_cols), dtype=torch.int32)
    )
    md.host_indexer_k_cache_block_offsets = torch.zeros_like(md.indexer_k_cache_block_offsets)
    md._pool_cache_valid = False
    md._group_remap_batched = {}
    md._skipped_topk_groups = {}
    md.nvfp4_mla_context_fp8_scratch = None
    md._snapshot_draft_host_copies = False
    return md


def _set_batch(
    md: DSAtrtllmAttentionMetadata,
    request_ids: list[int],
    cached_tokens: list[int],
    new_tokens: list[int],
    *,
    num_extra_kv_tokens: int = 0,
) -> None:
    md.request_ids = list(request_ids)
    md._num_contexts = 0
    md._num_generations = len(request_ids)
    md.kv_cache_params = SimpleNamespace(
        num_cached_tokens_per_seq=list(cached_tokens),
        num_extra_kv_tokens=num_extra_kv_tokens,
    )
    md._seq_lens = torch.tensor(new_tokens, dtype=torch.int32)
    md._seq_lens_kv = md._seq_lens


def _reference_tables(
    cache_manager: _DummyCacheManager,
    request_ids: list[int],
    cached_tokens: list[int],
    new_tokens: list[int],
    max_num_sequences: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_cols = cache_manager.max_blocks_per_seq
    bt = torch.full((max_num_sequences, max_cols), -1, dtype=torch.int32)
    ix = torch.zeros((max_num_sequences, max_cols), dtype=torch.int32)
    tpb = cache_manager.tokens_per_block
    scale = cache_manager.indexer_k_cache_page_scale
    for s, (rid, c_tok, n_tok) in enumerate(zip(request_ids, cached_tokens, new_tokens)):
        slot = cache_manager.req_to_row[rid] * cache_manager.max_beam_width
        raw = cache_manager.host_kv_cache_block_offsets[0, slot, 0].clone()
        for raw_id, phys_id in cache_manager.pool_override.items():
            raw[raw == raw_id] = phys_id
        clamped = raw.clamp(min=0, max=cache_manager.blocks_in_primary_pool - 1)
        n_blocks = (c_tok + n_tok + tpb - 1) // tpb
        bt[s, :n_blocks] = clamped[:n_blocks]
        ix[s, :] = clamped * scale
    return bt, ix


class _FakeCUresult:
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1


class _FakeCUmemorytype:
    CU_MEMORYTYPE_HOST = 1
    CU_MEMORYTYPE_DEVICE = 2


class _FakeMemcpy2DDesc:
    srcMemoryType: int = 0
    srcHost: int = 0
    srcPitch: int = 0
    dstMemoryType: int = 0
    dstDevice: int = 0
    dstPitch: int = 0
    WidthInBytes: int = 0
    Height: int = 0


class _FakeCudaDriver:
    CUresult = _FakeCUresult
    CUmemorytype = _FakeCUmemorytype
    CUDA_MEMCPY2D = _FakeMemcpy2DDesc

    def __init__(self, *, return_code: int = 0, raise_exc: Exception | None = None):
        self.calls: list[tuple[_FakeMemcpy2DDesc, object]] = []
        self.return_code = return_code
        self.raise_exc = raise_exc

    @staticmethod
    def CUstream(handle: int) -> tuple[str, int]:
        return ("CUstream", handle)

    def cuMemcpy2DAsync(self, desc, stream):
        self.calls.append((desc, stream))
        if self.raise_exc is not None:
            raise self.raise_exc
        return (self.return_code,)


def test_staging_ring_slots_are_1d_contiguous_and_grow():
    dev_bt = torch.empty((4, 8), dtype=torch.int32)
    dev_ix = torch.empty((4, 8), dtype=torch.int32)

    ring = DSAtrtllmAttentionMetadata._get_pinned_staging_ring(dev_bt, dev_ix, 32, 32)
    assert len(ring["ring_bt"]) == DSAtrtllmAttentionMetadata._RING_SLOTS
    assert len(ring["ring_ix"]) == DSAtrtllmAttentionMetadata._RING_SLOTS
    for slot in ring["ring_bt"] + ring["ring_ix"]:
        assert slot.ndim == 1
        assert slot.is_contiguous()

    # Sub-width 2D view carved from the 1D ring slot is strictly contiguous.
    seen_indices = []
    for _ in range(DSAtrtllmAttentionMetadata._RING_SLOTS + 2):
        r_idx, buf_bt, _buf_ix, _ev = DSAtrtllmAttentionMetadata._acquire_staging_slot(ring)
        seen_indices.append(r_idx)
        view = buf_bt[: 3 * 5].view(3, 5)
        assert view.is_contiguous()
        assert view.stride() == (5, 1)
    assert seen_indices == [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]

    # Requesting more elements than current capacity grows the 1D ring cleanly.
    old_cap = ring["cap_bt_elems"]
    grown = DSAtrtllmAttentionMetadata._get_pinned_staging_ring(dev_bt, dev_ix, old_cap + 128, 32)
    assert grown is not ring
    assert grown["cap_bt_elems"] >= old_cap + 128
    assert grown["ring_bt"][0].ndim == 1
    assert grown["ring_bt"][0].is_contiguous()


def test_acquire_staging_slot_synchronizes_in_flight_event_and_skips_completed():
    class _FakeEvent:
        def __init__(self, ready: bool):
            self.ready = ready
            self.query_calls = 0
            self.sync_calls = 0

        def query(self) -> bool:
            self.query_calls += 1
            return self.ready

        def synchronize(self) -> None:
            self.sync_calls += 1
            self.ready = True

    dev_bt = torch.empty((2, 8), dtype=torch.int32)
    dev_ix = torch.empty((2, 8), dtype=torch.int32)
    ring = DSAtrtllmAttentionMetadata._get_pinned_staging_ring(dev_bt, dev_ix, 16, 16)

    in_flight = _FakeEvent(ready=False)
    completed = _FakeEvent(ready=True)
    unused_event = _FakeEvent(ready=False)
    ring["ring_ev"][0] = in_flight
    ring["ring_ev"][1] = completed
    ring["ring_ev"][2] = unused_event
    ring["ring_used"][0] = True
    ring["ring_used"][1] = True
    ring["ring_used"][2] = False

    # Slot 0 is marked used with an unfinished event: synchronize before reuse.
    r0, _bt0, _ix0, ev0 = DSAtrtllmAttentionMetadata._acquire_staging_slot(ring)
    assert r0 == 0
    assert ev0 is in_flight
    assert in_flight.query_calls == 1
    assert in_flight.sync_calls == 1
    assert ring["ring_used"][0] is False

    # Slot 1 is marked used with a completed event: query returns True and skips synchronize.
    r1, _bt1, _ix1, ev1 = DSAtrtllmAttentionMetadata._acquire_staging_slot(ring)
    assert r1 == 1
    assert ev1 is completed
    assert completed.query_calls == 1
    assert completed.sync_calls == 0
    assert ring["ring_used"][1] is False

    # Slot 2 is unused: neither query nor synchronize runs.
    r2, _bt2, _ix2, ev2 = DSAtrtllmAttentionMetadata._acquire_staging_slot(ring)
    assert r2 == 2
    assert ev2 is unused_event
    assert unused_event.query_calls == 0
    assert unused_event.sync_calls == 0


@pytest.mark.parametrize(
    ("rows", "width", "max_cols", "expect_driver"),
    [
        pytest.param(1, 3, 8, False, id="single_row_contiguous"),
        pytest.param(4, 8, 8, False, id="full_width_contiguous"),
        pytest.param(4, 3, 8, True, id="strided_2d_uses_driver"),
    ],
)
def test_async_h2d_copy_contiguous_and_driver_2d(
    rows: int, width: int, max_cols: int, expect_driver: bool
):
    dst_full = torch.full((rows, max_cols), -9, dtype=torch.int32)
    src = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
    dst_slice = dst_full[:, :width]

    fake_drv = _FakeCudaDriver()
    fake_stream = SimpleNamespace(cuda_stream=0xCAFE)
    with (
        patch.object(dsa_metadata, "_cuda_driver", fake_drv),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
    ):
        _async_h2d_copy(dst_slice, src, use_driver_2d=True)

    if expect_driver:
        assert len(fake_drv.calls) == 1
        desc, h_stream = fake_drv.calls[0]
        assert h_stream == ("CUstream", 0xCAFE)
        assert desc.srcMemoryType == _FakeCUmemorytype.CU_MEMORYTYPE_HOST
        assert desc.srcHost == src.data_ptr()
        assert desc.srcPitch == width * 4
        assert desc.dstMemoryType == _FakeCUmemorytype.CU_MEMORYTYPE_DEVICE
        assert desc.dstDevice == dst_slice.data_ptr()
        assert desc.dstPitch == max_cols * 4
        assert desc.WidthInBytes == width * 4
        assert desc.Height == rows
    else:
        assert fake_drv.calls == []
        assert torch.equal(dst_slice, src)
        if width < max_cols:
            assert (dst_full[:, width:] == -9).all()


def test_async_h2d_copy_driver_error_and_rowwise_fallback():
    dst_full = torch.full((4, 8), -7, dtype=torch.int32)
    src = torch.arange(12, dtype=torch.int32).view(4, 3)
    dst_slice = dst_full[:, :3]

    # Non-zero CUresult raises RuntimeError rather than silently succeeding.
    err_drv = _FakeCudaDriver(return_code=_FakeCUresult.CUDA_ERROR_INVALID_VALUE)
    with (
        patch.object(dsa_metadata, "_cuda_driver", err_drv),
        pytest.raises(RuntimeError, match="cuMemcpy2DAsync"),
    ):
        _cu_memcpy_2d_h2d_async(dst_slice, src, stream_handle=0x1234)

    # Missing driver (or OSError/RuntimeError loading libcuda) falls back to contiguous per-row copies.
    broken_drv = _FakeCudaDriver(raise_exc=OSError("libcuda.so not found"))
    fake_stream = SimpleNamespace(cuda_stream=0xBEEF)
    with (
        patch.object(dsa_metadata, "_cuda_driver", broken_drv),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
    ):
        _async_h2d_copy(dst_slice, src, use_driver_2d=True)

    assert len(broken_drv.calls) == 1
    assert torch.equal(dst_slice, src)
    assert (dst_full[:, 3:] == -7).all()


def test_prepare_fallback_stages_1d_contiguous_subwidth_view():
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=3)
    cm.set_request_blocks(10, 0, [5])
    cm.set_request_blocks(11, 1, [6, 7, 8])
    cm.set_request_blocks(12, 2, [9, 10])
    md = _make_metadata(cm, _DummyPool(), max_num_sequences=6, max_cols=8)
    md._use_incremental_ix_bt_shadow = False
    _set_batch(md, [10, 11, 12], [0, 128, 64], [10, 10, 10])

    observed_copies: list[tuple[tuple[int, ...], bool, tuple[int, ...]]] = []
    real_async_copy = dsa_metadata._async_h2d_copy

    def _spy_copy(dst, src, **kwargs):
        observed_copies.append((tuple(src.shape), src.is_contiguous(), tuple(src.stride())))
        return real_async_copy(dst, src, **kwargs)

    with patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_copy):
        md.prepare_for_indexer_k_cache()

    assert observed_copies == [((3, 3), True, (3, 1))]
    exp_bt, exp_ix = _reference_tables(cm, [10, 11, 12], [0, 128, 64], [10, 10, 10], 6)
    assert torch.equal(md.block_table[:3, :3], exp_bt[:3, :3])
    assert torch.equal(md.indexer_k_cache_block_offsets[:3], exp_ix[:3])


def test_prepare_capture_uses_dedicated_host_block_table_and_validates():
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [11, 12])
    cm.set_request_blocks(2, 1, [21])
    md = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md, [1, 2], [64, 0], [1, 1])

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
    ):
        md.prepare_for_indexer_k_cache()

    # Capture must not touch the rotating eager staging ring.
    assert DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS == {}
    exp_bt, exp_ix = _reference_tables(cm, [1, 2], [64, 0], [1, 1], 4)
    assert torch.equal(md.block_table[:2], exp_bt[:2])
    assert torch.equal(md.indexer_k_cache_block_offsets[:2], exp_ix[:2])

    # Missing dedicated capture buffer must raise RuntimeError rather than silently allocating.
    md.host_block_table = None
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        pytest.raises(RuntimeError, match="host_block_table"),
    ):
        md.prepare_for_indexer_k_cache()


def test_incremental_prepare_matches_full_refresh_across_lifecycle():
    cm = _DummyCacheManager(
        max_requests=16, max_cols=8, tokens_per_block=64, blocks_in_primary_pool=500, page_scale=4
    )
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=8, max_cols=8)

    # Seed 5 active requests (triggers >=4 bulk miss path on first step).
    cm.set_request_blocks(100, 0, [0, 3])
    cm.set_request_blocks(101, 1, [4, 5, 6])
    cm.set_request_blocks(102, 2, [7])
    cm.set_request_blocks(103, 3, [8, 9])
    cm.set_request_blocks(104, 4, [10])

    copies: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
    real_async_copy = dsa_metadata._async_h2d_copy

    def _spy_copy(dst, src, **kwargs):
        assert src.is_contiguous(), (
            f"non-contiguous staging tensor: shape={src.shape}, stride={src.stride()}"
        )
        copies.append((tuple(dst.shape), tuple(src.shape), dst.is_contiguous()))
        return real_async_copy(dst, src, **kwargs)

    def _assert_matches(rids, cached, new_toks, target_md=md):
        exp_bt, exp_ix = _reference_tables(
            cm, rids, cached, new_toks, target_md.block_table.shape[0]
        )
        assert torch.equal(target_md.block_table, exp_bt)
        assert torch.equal(target_md.indexer_k_cache_block_offsets, exp_ix)
        assert torch.equal(
            target_md.host_indexer_k_cache_block_offsets[: len(rids)], exp_ix[: len(rids)]
        )

    with patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_copy):
        # Step 1: initial bulk miss (5 rows, max_blocks_used=3 < max_cols=8).
        rids = [100, 101, 102, 103, 104]
        cached = [64, 128, 0, 64, 0]
        new_toks = [1, 1, 1, 1, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert cm.get_pool_calls == 0
        assert len(copies) == 2  # bulk ix (5, 8) + bulk bt (5, 3)
        _assert_matches(rids, cached, new_toks)

        # Step 2: decode steady-state (same blocks) -> zero H2D copies and no ring slot consumed.
        copies.clear()
        ring = next(iter(DSAtrtllmAttentionMetadata._PINNED_STAGING_RINGS.values()))
        ring_idx_before = ring["ring_idx"]
        cached = [65, 129, 1, 65, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert copies == []
        assert ring["ring_idx"] == ring_idx_before
        _assert_matches(rids, cached, new_toks)

        # Step 3: two requests grow by one block -> only 1-element tail deltas copied.
        copies.clear()
        cm.set_request_blocks(100, 0, [0, 3, 15])
        cm.set_request_blocks(102, 2, [7, 16])
        cached = [128, 130, 64, 66, 2]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert len(copies) == 4  # 2 rows * (ix 1-elem + bt 1-elem)
        assert all(src_shape == (1,) for _, src_shape, _ in copies)
        _assert_matches(rids, cached, new_toks)

        # Step 4: batch shrinks from 5 -> 2 rows -> trailing rows cleaned to -1 / 0.
        copies.clear()
        rids = [100, 101]
        cached = [129, 131]
        new_toks = [1, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert len(copies) == 2  # cleanup ix (3, 2) + cleanup bt (3, 2)
        _assert_matches(rids, cached, new_toks)

        # Step 5: single-row replacement with shorter block count (< 4 misses).
        copies.clear()
        cm.set_request_blocks(200, 7, [42])
        rids = [100, 200]
        cached = [130, 0]
        new_toks = [1, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert len(copies) == 2  # row 1 replacement: ix (3,) + bt (3,)
        _assert_matches(rids, cached, new_toks)

        # Step 6: second metadata instance sharing the same pool-backed device tensors
        # hits the global GPU shadow (zero H2D copies) and still syncs its own host_ix.
        copies.clear()
        md_bucket2 = _make_metadata(
            cm,
            pool,
            max_num_sequences=8,
            max_cols=8,
            block_table=md.block_table,
            indexer_offsets=md.indexer_k_cache_block_offsets,
        )
        md_bucket2.host_indexer_k_cache_block_offsets.fill_(999)
        _set_batch(md_bucket2, rids, cached, new_toks)
        md_bucket2.prepare_for_indexer_k_cache()
        assert copies == []
        _assert_matches(rids, cached, new_toks, target_md=md_bucket2)

        # Step 7: out-of-primary-pool block ID forces fallback to get_pool_block_indices().
        copies.clear()
        cm.set_request_blocks(200, 7, [600])
        cm.pool_override[600] = 77
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert cm.get_pool_calls == 1
        assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
        exp_bt, exp_ix = _reference_tables(cm, rids, cached, new_toks, 8)
        assert torch.equal(md.block_table[:2, :3], exp_bt[:2, :3])
        assert torch.equal(md.indexer_k_cache_block_offsets[:2], exp_ix[:2])


def test_shadow_finalizers_detached_on_invalidation_eviction_and_gc():
    cm = _DummyCacheManager(max_requests=8, max_cols=8)
    pool = _DummyPool()
    dev_bt = torch.full((4, 8), -1, dtype=torch.int32)
    dev_ix = torch.zeros((4, 8), dtype=torch.int32)

    # Repeated create + invalidate must detach finalizers every time (no leak).
    gc.collect()
    finalizer_registry = getattr(weakref.finalize, "_registry")
    baseline_finalizers = len(finalizer_registry)
    for _ in range(50):
        shadow = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
            cm, pool, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
        )
        fins = shadow["finalizers"]
        assert len(fins) == 2
        assert all(f.alive for f in fins)
        DSAtrtllmAttentionMetadata._invalidate_global_ix_bt_shadow(cm, pool, dev_bt, dev_ix)
        assert all(not f.alive for f in fins)
    gc.collect()
    assert len(finalizer_registry) <= baseline_finalizers

    # Capacity eviction detaches evicted shadow finalizers.
    evicted_fins = []
    pools = []
    with patch.object(DSAtrtllmAttentionMetadata, "_MAX_GLOBAL_SHADOWS", 2):
        for _ in range(4):
            p = _DummyPool()
            pools.append(p)
            sh = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
                cm, p, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
            )
            evicted_fins.append(sh["finalizers"])
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 2
    assert all(not f.alive for f in evicted_fins[0] + evicted_fins[1])
    assert all(f.alive for f in evicted_fins[2] + evicted_fins[3])

    # GC of one target pops the shadow and detaches the sibling finalizer on the survivor.
    DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.clear()
    for fins in evicted_fins:
        for f in fins:
            f.detach()
    ephemeral_pool = _DummyPool()
    sh = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
        cm, ephemeral_pool, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
    )
    fin_mgr, fin_pool = sh["finalizers"]
    assert fin_mgr.alive and fin_pool.alive
    del ephemeral_pool
    gc.collect()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    assert not fin_mgr.alive
    assert not fin_pool.alive


def test_internal_pool_view_invalidation_preserves_shadow_external_clears_it():
    cm = _DummyCacheManager(max_requests=8, max_cols=8)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=4, max_cols=8)
    cm.set_request_blocks(1, 0, [3, 4])
    _set_batch(md, [1], [64], [1])
    md.prepare_for_indexer_k_cache()
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1

    # Internal prepare()/on_update_kv_lens() invalidation preserves the shadow.
    DSAtrtllmAttentionMetadata._call_invalidate_pool_view_cache_preserving_shadow(md)
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1
    assert md._pool_cache_valid is False

    # External _invalidate_pool_view_cache() clears the shadow and detaches finalizers.
    shadow = next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))
    fins = shadow["finalizers"]
    md._invalidate_pool_view_cache()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    assert all(not f.alive for f in fins)


def test_draft_snapshot_bypasses_incremental_shadow_and_uses_device_copy():
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [10, 11])
    cm.set_request_blocks(2, 1, [20])
    md = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8)
    md._snapshot_draft_host_copies = True
    _set_batch(md, [1, 2], [64, 0], [1, 1])

    copy_sites = []
    real_copy = device_copy.copy

    def _spy_device_copy(site, dst, src, **kwargs):
        copy_sites.append((site, kwargs.get("snapshot")))
        return real_copy(site, dst, src, **kwargs)

    with patch.object(device_copy, "copy", side_effect=_spy_device_copy):
        md.prepare_for_indexer_k_cache()

    # Incremental shadow must be bypassed on draft snapshot path; device_copy snapshot preserved.
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    assert cm.get_pool_calls == 1
    assert copy_sites == [(DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS, device_copy.snapshot_host)]
    exp_bt, exp_ix = _reference_tables(cm, [1, 2], [64, 0], [1, 1], 4)
    assert torch.equal(md.block_table[:2, :2], exp_bt[:2, :2])
    assert torch.equal(md.indexer_k_cache_block_offsets[:2], exp_ix[:2])


def test_subclass_opt_out_use_incremental_ix_bt_shadow():
    class _OptOutMetadata(DSAtrtllmAttentionMetadata):
        _use_incremental_ix_bt_shadow = False

    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [5, 6])
    md = object.__new__(_OptOutMetadata)
    base = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8)
    md.__dict__.update(base.__dict__)
    _set_batch(md, [1], [64], [1])

    md.prepare_for_indexer_k_cache()

    assert cm.get_pool_calls == 1
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    exp_bt, exp_ix = _reference_tables(cm, [1], [64], [1], 4)
    assert torch.equal(md.block_table[:1, :2], exp_bt[:1, :2])
    assert torch.equal(md.indexer_k_cache_block_offsets[:1], exp_ix[:1])


def test_incremental_handles_tensor_copy_idx_bad_page_tail_and_beam_stride():
    # Cover V2 negative BAD_PAGE_INDEX (-1) tails without kv_cache_map,
    # torch.Tensor get_copy_index fallback, and max_beam_width > 1 row stride.
    class _TensorOnlyMapper:
        def __init__(self, req_to_row: dict[int, int]):
            self.req_to_row = req_to_row

        def get_copy_index(self, request_ids, num_contexts, beam_width):
            return torch.tensor([self.req_to_row[rid] for rid in request_ids], dtype=torch.int32)

    cm = _DummyCacheManager(
        max_requests=8,
        max_cols=16,
        tokens_per_block=64,
        blocks_in_primary_pool=500,
        page_scale=2,
        bad_page_index=-1,
        use_kv_cache_map=False,
    )
    cm.index_mapper = _TensorOnlyMapper(cm.req_to_row)
    cm.set_request_blocks(10, 0, [0, 5, 9])
    cm.set_request_blocks(11, 2, [12, 13])
    md = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=16)

    # First call populates shadow; second call verifies ctypes memcmp accepts
    # converted tensor row indices and stops at -1 tail entries (n_ix == 3, 2).
    _set_batch(md, [10, 11], [128, 64], [1, 1])
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 0
    shadow = next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))
    assert shadow["rows_state"][0] == (0, 3, 3)
    assert shadow["rows_state"][1] == (2, 2, 2)

    _set_batch(md, [10, 11], [129, 65], [1, 1])
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 0
    exp_bt, exp_ix = _reference_tables(cm, [10, 11], [129, 65], [1, 1], 4)
    assert torch.equal(md.block_table, exp_bt)
    assert torch.equal(md.indexer_k_cache_block_offsets, exp_ix)

    # Active negative entry in [:n_bt] falls back to get_pool_block_indices().
    cm.set_request_blocks(11, 2, [12, -1])
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 1
    exp_bt, exp_ix = _reference_tables(cm, [10, 11], [129, 65], [1, 1], 4)
    assert torch.equal(md.block_table[:2, :3], exp_bt[:2, :3])
    assert torch.equal(md.indexer_k_cache_block_offsets[:2], exp_ix[:2])

    # max_beam_width > 1 with get_index maps request slot -> slot * max_beam_width.
    cm_beam = _DummyCacheManager(
        max_requests=8,
        max_cols=8,
        tokens_per_block=64,
        blocks_in_primary_pool=500,
        page_scale=3,
        max_beam_width=2,
        bad_page_index=-1,
        use_kv_cache_map=True,
    )
    cm_beam.set_request_blocks(50, 3, [0, 7])
    md_beam = _make_metadata(cm_beam, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md_beam, [50], [64], [1])
    md_beam.prepare_for_indexer_k_cache()
    assert cm_beam.get_pool_calls == 0
    exp_bt, exp_ix = _reference_tables(cm_beam, [50], [64], [1], 4)
    assert torch.equal(md_beam.block_table, exp_bt)
    assert torch.equal(md_beam.indexer_k_cache_block_offsets, exp_ix)


def test_copy_plan_interop_and_forget_copy_records():
    class _DeferredCpuCopier:
        def __init__(self, merged_sites: set):
            self.merged_sites = merged_sites
            self.is_open = False
            self.pending: list[tuple[object, torch.Tensor, torch.Tensor]] = []
            self.events: list[str] = []

        def begin(self) -> None:
            self.is_open = True

        def merges_now(self, site) -> bool:
            return self.is_open and site in self.merged_sites

        def stages_changed_span(self, site) -> bool:
            return False

        def copy(self, site, dst, src, unchanged=False, on_drop=None, snapshot=None) -> bool:
            if unchanged:
                return False
            if self.merges_now(site):
                self.pending.append((site, dst, src.clone()))
                return True
            if self.is_open and self.pending:
                self.barrier()
            dst.copy_(src if snapshot is None else snapshot(src), non_blocking=True)
            return True

        def barrier(self) -> None:
            self.events.append("barrier")
            for _site, dst, src in self.pending:
                dst.copy_(src)
            self.pending.clear()

        def flush(self) -> None:
            self.barrier()
            self.is_open = False

    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    pool = _DummyPool()
    cm.set_request_blocks(1, 0, [3, 4])
    md = _make_metadata(cm, pool, max_num_sequences=4, max_cols=8)
    _set_batch(md, [1], [64], [1])

    # Step 1 (non-merged): incremental shadow runs and allocates no _DSACopyState.
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 0
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1
    assert getattr(pool, "_dsa_copy_state", None) is None
    step1_bt = md.block_table.clone()
    step1_ix = md.indexer_k_cache_block_offsets.clone()

    # Step 2 (active deferred CopyPlan): incremental shadow yields and invalidates;
    # transfers stay queued until flush() and populate _DSACopyState copy records.
    cm.set_request_blocks(1, 0, [3, 4, 9])
    _set_batch(md, [1], [128], [1])
    merged_copier = _DeferredCpuCopier(
        {CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS}
    )
    with (
        device_copy.active(merged_copier),
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
    ):
        merged_copier.begin()
        md.prepare_for_indexer_k_cache()
        assert len(merged_copier.pending) == 2
        assert torch.equal(md.block_table, step1_bt)
        assert torch.equal(md.indexer_k_cache_block_offsets, step1_ix)
        merged_copier.flush()

    assert cm.get_pool_calls == 1
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    state = md._get_copy_state(create=False)
    assert state is not None
    assert state.copies.has_valid_record(md.block_table, CopySite.DSA_BLOCK_TABLE)
    assert state.copies.has_valid_record(
        md.indexer_k_cache_block_offsets, CopySite.DSA_INDEXER_BLOCK_OFFSETS
    )
    exp_bt, exp_ix = _reference_tables(cm, [1], [128], [1], 4)
    assert torch.equal(md.block_table[:1, :3], exp_bt[:1, :3])
    assert torch.equal(md.indexer_k_cache_block_offsets[:1], exp_ix[:1])

    # Step 3 (incremental path while an unrelated pack entry is open): barrier() must
    # land unrelated queued transfers before incremental writes run, and invalidate stale
    # _DSACopyState records.
    cm.set_request_blocks(1, 0, [3, 4, 9, 15])
    _set_batch(md, [1], [192], [1])
    unrelated_copier = _DeferredCpuCopier({CopySite.ATTN_KV_LENS})
    unrelated_dst = torch.zeros(4, dtype=torch.int32)
    unrelated_src = torch.tensor([11, 22, 33, 44], dtype=torch.int32)

    orig_async_h2d = dsa_metadata._async_h2d_copy

    def _spy_h2d(dst, src, **kwargs):
        assert torch.equal(unrelated_dst, unrelated_src)
        unrelated_copier.events.append("h2d_copy")
        orig_async_h2d(dst, src, **kwargs)

    with (
        device_copy.active(unrelated_copier),
        patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_h2d),
    ):
        unrelated_copier.begin()
        device_copy.copy(CopySite.ATTN_KV_LENS, unrelated_dst, unrelated_src)
        assert torch.equal(unrelated_dst, torch.zeros(4, dtype=torch.int32))
        md.prepare_for_indexer_k_cache()
        unrelated_copier.flush()

    assert unrelated_copier.events[0] == "barrier"
    assert "h2d_copy" in unrelated_copier.events[1:]
    assert torch.equal(unrelated_dst, unrelated_src)
    assert cm.get_pool_calls == 1
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1
    assert not state.copies.has_valid_record(md.block_table, CopySite.DSA_BLOCK_TABLE)
    assert not state.copies.has_valid_record(
        md.indexer_k_cache_block_offsets, CopySite.DSA_INDEXER_BLOCK_OFFSETS
    )
    exp_bt, exp_ix = _reference_tables(cm, [1], [192], [1], 4)
    assert torch.equal(md.block_table, exp_bt)
    assert torch.equal(md.indexer_k_cache_block_offsets, exp_ix)

    # Step 4: forget_copy_records() releases both copy records and the incremental shadow.
    md.forget_copy_records()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
