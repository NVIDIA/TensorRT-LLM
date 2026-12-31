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
1. Owner-scoped 1D contiguous staging ring (wrap, event synchronization, per-operand
   right-sizing, clean-step zero-checkout, thread isolation, and teardown).
2. Async H2D copy dispatch (contiguous fast path, ``cudaMemcpy2DAsync`` runtime
   binding, CUDA error propagation, and per-row contiguous site fallback).
3. Subclass opt-out, subwidth fallback, and direct CUDA-graph capture rejection.
4. Incremental host shadow lifecycle across pooled and eager callers, per-table
   sparse/bulk selection, shrink/regrow sentinels, and ``num_blocks`` lookup.
5. ``_invalidate_pool_view_cache`` decoupling and ``SimpleNamespace`` compatibility.
6. ``TLLM_DEVICE_COPY_CHECK=1`` verification of reused prefixes after barriers
   and fallback on ambiguous indexer width.
7. Cross-runner isolation, storage overlap ordering, and ``MEMSET`` vs preserving
   restore on both merged and unmerged paths.
8. ``torch.inference_mode()`` in both orders, upload/cleanup failure rollback,
   windowed layer groups, Confidential Compute, CopyPlan interop, and finalizers.
"""

import copy
import gc
import threading
import weakref
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
    CopySite,
    DSACopySite,
    _async_h2d_copy,
    _cuda_memcpy_2d_h2d_async,
    _DSAStagingRing,
    device_copy,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
    DSAtrtllmAttentionMetadata as _BaseDSAMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAMetadataParams
from tensorrt_llm._torch.memory_buffer_utils import Buffers, get_memory_buffers

pytestmark = pytest.mark.cpu_only


class DSAtrtllmAttentionMetadata(_BaseDSAMetadata):
    """Test-local subclass isolating shadow and storage-writer registries."""

    _GLOBAL_IX_BT_SHADOWS = {}
    _STORAGE_WRITER_LOCK = threading.Lock()
    _STORAGE_WRITER_REGISTRY = {}
    _STORAGE_WRITER_FINALIZERS = {}
    _STORAGE_WRITER_GEN = 0
    _RETIRED_WRITER_PTRS = set()
    _PENDING_WRITER_OWNER_RETIREMENTS = deque()


@pytest.fixture(autouse=True)
def _isolate_global_staging_state():
    """Keep shadow and storage-writer registries isolated without mutating base state."""
    DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS = {}
    DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY = {}
    DSAtrtllmAttentionMetadata._STORAGE_WRITER_FINALIZERS = {}
    DSAtrtllmAttentionMetadata._STORAGE_WRITER_GEN = 0
    DSAtrtllmAttentionMetadata._RETIRED_WRITER_PTRS = set()
    DSAtrtllmAttentionMetadata._PENDING_WRITER_OWNER_RETIREMENTS = deque()
    try:
        yield
    finally:
        for key in list(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS):
            DSAtrtllmAttentionMetadata._pop_global_ix_bt_shadow(key)
        DSAtrtllmAttentionMetadata._forget_writer_storages(None)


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
        windowed: bool = False,
    ):
        self.tokens_per_block = tokens_per_block
        self.max_blocks_per_seq = max_cols
        self.num_blocks = blocks_in_primary_pool
        self._blocks_in_primary_pool = blocks_in_primary_pool
        self.blocks_in_primary_pool_calls = 0
        self.indexer_k_cache_page_scale = page_scale
        self.max_beam_width = max_beam_width
        self._bad_page_index = bad_page_index
        self._has_windowed_layer_groups = windowed
        self.host_kv_cache_block_offsets = torch.zeros(
            (1, max_requests * max_beam_width, 2, max_cols), dtype=torch.int32
        )
        self.req_to_row: dict[int, int] = {}
        self.index_mapper = _DummyIndexMapper(self.req_to_row)
        self.kv_cache_map: dict[int, SimpleNamespace] | None = {} if use_kv_cache_map else None
        self.pool_override: dict[int, int] = {}
        self.get_pool_calls = 0

    @property
    def blocks_in_primary_pool(self) -> int:
        self.blocks_in_primary_pool_calls += 1
        return self._blocks_in_primary_pool

    def set_request_blocks(
        self, req_id: int, row_idx: int, blocks: list[int], *, alloc_blocks: int | None = None
    ) -> None:
        self.req_to_row[req_id] = row_idx
        slot = row_idx * self.max_beam_width
        self.host_kv_cache_block_offsets[0, slot, 0].fill_(self._bad_page_index)
        if blocks:
            self.host_kv_cache_block_offsets[0, slot, 0, : len(blocks)] = torch.tensor(
                blocks, dtype=torch.int32
            )
        if self.kv_cache_map is not None:
            self.kv_cache_map[req_id] = SimpleNamespace(
                num_blocks=len(blocks) if alloc_blocks is None else alloc_blocks
            )

    def get_pool_block_indices(self, num_seqs, *, request_ids, num_contexts, beam_width):
        self.get_pool_calls += 1
        rows = [self.req_to_row[rid] * self.max_beam_width for rid in request_ids]
        out = self.host_kv_cache_block_offsets[0, rows, 0, :].clone()
        for raw_id, phys_id in self.pool_override.items():
            out[out == raw_id] = phys_id
        return out.clamp(min=0, max=self.num_blocks - 1).to(torch.int32)


class _DummyPool:
    """Weak-referenceable stand-in for a private ``Buffers`` pool."""

    _dsa_staging_rings: dict[tuple[int, torch.dtype, torch.dtype], _DSAStagingRing]
    _dsa_preserving_storages: set[tuple[int, int]]
    _dsa_private_storages: set[tuple[int, int]]
    _dsa_writer_state: list


def _make_metadata(
    cache_manager: _DummyCacheManager,
    pool: object | None,
    *,
    max_num_sequences: int = 8,
    max_cols: int = 8,
    block_table: torch.Tensor | None = None,
    indexer_offsets: torch.Tensor | None = None,
    byte_preserving: bool | None = True,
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
    if byte_preserving is not None:
        md._dsa_tables_byte_preserving = byte_preserving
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
        clamped = raw.clamp(min=0, max=cache_manager.num_blocks - 1)
        n_blocks = (c_tok + n_tok + tpb - 1) // tpb
        bt[s, :n_blocks] = clamped[:n_blocks]
        ix[s, :] = clamped * scale
    return bt, ix


class _DeferredCpuCopier:
    """Deferred CPU copier preserving ``device_copy._check_unchanged_copy`` semantics."""

    def __init__(self, merged_sites: set):
        self.merged_sites = merged_sites
        self.is_open = False
        self.pending: list[tuple[object, torch.Tensor, torch.Tensor]] = []
        self.events: list[str] = []
        self.issued_sites: list[object] = []

    def begin(self) -> None:
        self.is_open = True

    def merges_now(self, site) -> bool:
        return self.is_open and site in self.merged_sites

    def stages_changed_span(self, site) -> bool:
        return False

    def writes_pending(self, dst: torch.Tensor) -> bool:
        d_ptr = dst.untyped_storage().data_ptr()
        return any(p_dst.untyped_storage().data_ptr() == d_ptr for _, p_dst, _ in self.pending)

    def copy(self, site, dst, src, unchanged=False, on_drop=None, snapshot=None) -> bool:
        if unchanged:
            device_copy._check_unchanged_copy(site, dst, src, self)
            return False
        self.issued_sites.append(site)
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


class _FakeCudaError:
    cudaSuccess = 0
    cudaErrorInvalidValue = 1


class _FakeMemcpyKind:
    cudaMemcpyHostToDevice = 1


class _FakeCudaRuntime:
    cudaError_t = _FakeCudaError
    cudaMemcpyKind = _FakeMemcpyKind

    def __init__(self, *, return_code: int = 0, raise_exc: Exception | None = None):
        self.calls: list[tuple[int, int, int, int, int, int, int, int]] = []
        self.return_code = return_code
        self.raise_exc = raise_exc

    def cudaMemcpy2DAsync(
        self, dst_ptr, dst_pitch, src_ptr, src_pitch, width_bytes, height, kind, stream
    ):
        self.calls.append(
            (dst_ptr, dst_pitch, src_ptr, src_pitch, width_bytes, height, kind, stream)
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        return (self.return_code,)


class _FakeEvent:
    def __init__(self, *, ready_on_query: bool = False, fail_record: Exception | None = None):
        self.ready = True
        self.ready_on_query = ready_on_query
        self.fail_record = fail_record
        self.record_calls: list[object] = []
        self.query_calls = 0
        self.sync_calls = 0

    def record(self, stream) -> None:
        self.record_calls.append(stream)
        if self.fail_record is not None:
            raise self.fail_record
        self.ready = self.ready_on_query

    def query(self) -> bool:
        self.query_calls += 1
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.ready = True


def test_owner_staging_ring_wrap_event_recording_and_right_sizing():
    cm = _DummyCacheManager(max_requests=16, max_cols=32, tokens_per_block=64, page_scale=2)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=8, max_cols=32)
    cm.set_request_blocks(1, 0, [5, 6])
    _set_batch(md, [1], [64], [1])

    # Attach an owner-scoped ring with fake CUDA events and drive the REAL producer
    # through a full ring wrap (slot 0 in-flight -> synchronize; slot 1 completed -> skip sync).
    ring = DSAtrtllmAttentionMetadata._get_owner_staging_ring(
        pool, md.block_table, md.indexer_k_cache_block_offsets
    )
    events = [_FakeEvent(ready_on_query=(i % 2 == 1)) for i in range(ring._num_slots)]
    for slot, ev in zip(ring.slots, events):
        slot.event = ev
    fake_stream = SimpleNamespace(cuda_stream=0x1111)

    with patch.object(torch.cuda, "current_stream", return_value=fake_stream):
        # Drive the real producer across _RING_SLOTS + 2 dirty steps.
        for step in range(ring._num_slots + 2):
            cm.set_request_blocks(1, 0, [5, 6 + step])
            md.prepare_for_indexer_k_cache()

    # Slot 0 wrapped and synchronized its in-flight event; slot 1 wrapped and skipped sync.
    assert len(events[0].record_calls) == 2
    assert events[0].query_calls == 1
    assert events[0].sync_calls == 1
    assert len(events[1].record_calls) == 2
    assert events[1].query_calls == 1
    assert events[1].sync_calls == 0

    # Clean step must not check out a slot or advance next_idx.
    idx_before = ring.next_idx
    md.prepare_for_indexer_k_cache()
    assert ring.next_idx == idx_before

    # Compare retained staging bytes: one short primary-only delta vs a full 8-row batch.
    pool_short = _DummyPool()
    md_short = _make_metadata(cm, pool_short, max_num_sequences=8, max_cols=32)
    cm.set_request_blocks(2, 1, [3, 4, 5, 6, 7], alloc_blocks=5)
    _set_batch(md_short, [2], [64 * 3], [1])
    md_short.prepare_for_indexer_k_cache()
    # Second step grows primary from 4 -> 5 within already-allocated indexer width (primary-only).
    _set_batch(md_short, [2], [64 * 4], [1])
    md_short.prepare_for_indexer_k_cache()
    ring_short = pool_short._dsa_staging_rings[next(iter(pool_short._dsa_staging_rings))]
    assert ring_short.slots[1].bt is not None and ring_short.slots[1].bt.numel() == 1
    assert ring_short.slots[1].ix is None
    short_bytes = ring_short.allocated_bytes()

    pool_full = _DummyPool()
    md_full = _make_metadata(cm, pool_full, max_num_sequences=8, max_cols=32)
    rids = list(range(10, 18))
    for i, rid in enumerate(rids):
        cm.set_request_blocks(rid, i, list(range(1, 33)))
    _set_batch(md_full, rids, [64 * 31] * 8, [1] * 8)
    md_full.prepare_for_indexer_k_cache()
    ring_full = pool_full._dsa_staging_rings[next(iter(pool_full._dsa_staging_rings))]
    assert short_bytes < ring_full.allocated_bytes()

    # Teardown synchronizes in-flight events and releases all slot allocations.
    ring.clear()
    assert ring.allocated_bytes() == 0
    assert all(s.bt is None and s.ix is None and not s.used for s in ring.slots)


def test_concurrent_threads_never_overwrite_in_flight_staging_slot():
    # Distinct TP1 executors have distinct owners and completely separate rings.
    cm_a = _DummyCacheManager(max_requests=8, max_cols=8)
    cm_b = _DummyCacheManager(max_requests=8, max_cols=8)
    pool_a, pool_b = _DummyPool(), _DummyPool()
    md_a = _make_metadata(cm_a, pool_a, max_num_sequences=4, max_cols=8)
    md_b = _make_metadata(cm_b, pool_b, max_num_sequences=4, max_cols=8)
    ring_a = DSAtrtllmAttentionMetadata._get_owner_staging_ring(
        pool_a, md_a.block_table, md_a.indexer_k_cache_block_offsets
    )
    ring_b = DSAtrtllmAttentionMetadata._get_owner_staging_ring(
        pool_b, md_b.block_table, md_b.indexer_k_cache_block_offsets
    )
    assert ring_a is not ring_b

    # Even if two threads contend on the SAME owner ring, holding slot 0 across fill -> submit
    # prevents thread B from overwriting slot 0 while wrapping all _RING_SLOTS slots.
    shared_ring = _DSAStagingRing(
        num_slots=4, is_cuda=False, pin=False, bt_dtype=torch.int32, ix_dtype=torch.int32
    )
    a_filled = threading.Event()
    b_wrapped = threading.Event()
    a_observed: list[int] = []

    def _worker_a():
        with shared_ring.checkout(torch.device("cpu")) as slot:
            slot.reserve(4, 0)
            buf = slot.alloc_bt_1d(4)
            buf.copy_(torch.tensor([11, 22, 33, 44], dtype=torch.int32))
            a_filled.set()
            assert b_wrapped.wait(timeout=5.0)
            a_observed.extend(buf.tolist())
            slot.submitted = True

    def _worker_b():
        assert a_filled.wait(timeout=5.0)
        for step in range(10):
            with shared_ring.checkout(torch.device("cpu")) as slot:
                slot.reserve(4, 0)
                buf = slot.alloc_bt_1d(4)
                buf.fill_(900 + step)
                slot.submitted = True
        b_wrapped.set()

    t_a = threading.Thread(target=_worker_a)
    t_b = threading.Thread(target=_worker_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)
    assert a_observed == [11, 22, 33, 44]


@pytest.mark.parametrize(
    ("rows", "width", "max_cols", "expect_runtime"),
    [
        pytest.param(1, 3, 8, False, id="single_row_contiguous"),
        pytest.param(4, 8, 8, False, id="full_width_contiguous"),
        pytest.param(4, 3, 8, True, id="strided_2d_uses_runtime"),
    ],
)
def test_async_h2d_copy_contiguous_runtime_2d_and_rowwise_fallback(
    rows: int, width: int, max_cols: int, expect_runtime: bool
):
    dst_full = torch.full((rows, max_cols), -9, dtype=torch.int32)
    src = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
    dst_slice = dst_full[:, :width]

    fake_rt = _FakeCudaRuntime()
    fake_stream = SimpleNamespace(cuda_stream=0xCAFE)
    with (
        patch.object(dsa_metadata, "_cuda_runtime", fake_rt),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
    ):
        _async_h2d_copy(dst_slice, src, site=CopySite.DSA_BLOCK_TABLE, use_runtime_2d=True)

    if expect_runtime:
        assert fake_rt.calls == [
            (
                dst_slice.data_ptr(),
                max_cols * 4,
                src.data_ptr(),
                width * 4,
                width * 4,
                rows,
                _FakeMemcpyKind.cudaMemcpyHostToDevice,
                0xCAFE,
            )
        ]
    else:
        assert fake_rt.calls == []
        assert torch.equal(dst_slice, src)
        if width < max_cols:
            assert (dst_full[:, width:] == -9).all()

    # Non-zero cudaError_t raises RuntimeError rather than silently succeeding.
    err_rt = _FakeCudaRuntime(return_code=_FakeCudaError.cudaErrorInvalidValue)
    with (
        patch.object(dsa_metadata, "_cuda_runtime", err_rt),
        pytest.raises(RuntimeError, match="cudaMemcpy2DAsync"),
    ):
        _cuda_memcpy_2d_h2d_async(dst_slice, src, stream_handle=0x1234)

    # Missing runtime library falls back to per-row contiguous site copies with exact row shapes.
    dst_fb = torch.full((4, 8), -7, dtype=torch.int32)
    src_fb = torch.arange(12, dtype=torch.int32).view(4, 3)
    broken_rt = _FakeCudaRuntime(raise_exc=OSError("libcudart.so not found"))
    row_shapes: list[tuple[object, tuple[int, ...], bool]] = []
    real_copy = device_copy.copy

    def _spy_copy(site, dst, s, **kwargs):
        if not kwargs.get("unchanged", False):
            row_shapes.append((site, tuple(s.shape), s.is_contiguous()))
        return real_copy(site, dst, s, **kwargs)

    with (
        patch.object(dsa_metadata, "_cuda_runtime", broken_rt),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        patch.object(device_copy, "copy", side_effect=_spy_copy),
    ):
        _async_h2d_copy(dst_fb[:, :3], src_fb, site=CopySite.DSA_BLOCK_TABLE, use_runtime_2d=True)

    assert len(broken_rt.calls) == 1
    assert row_shapes == [(CopySite.DSA_BLOCK_TABLE, (3,), True)] * 4
    assert torch.equal(dst_fb[:, :3], src_fb)
    assert (dst_fb[:, 3:] == -7).all()


def test_subclass_opt_out_subwidth_fallback_and_capture_rejection():
    class _OptOutMetadata(DSAtrtllmAttentionMetadata):
        _use_incremental_ix_bt_shadow = False

    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=3)
    cm.set_request_blocks(10, 0, [5])
    cm.set_request_blocks(11, 1, [6, 7, 8])
    cm.set_request_blocks(12, 2, [9, 10])
    pool = _DummyPool()
    base = _make_metadata(cm, pool, max_num_sequences=6, max_cols=8)
    md = object.__new__(_OptOutMetadata)
    md.__dict__.update(base.__dict__)
    _set_batch(md, [10, 11, 12], [0, 128, 64], [10, 10, 10])

    observed_h2d: list[tuple[object, tuple[int, ...], bool, tuple[int, ...]]] = []
    real_async_copy = dsa_metadata._async_h2d_copy

    def _spy_h2d(dst, src, **kwargs):
        observed_h2d.append(
            (kwargs.get("site"), tuple(src.shape), src.is_contiguous(), tuple(src.stride()))
        )
        return real_async_copy(dst, src, **kwargs)

    with patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_h2d):
        md.prepare_for_indexer_k_cache()

    assert cm.get_pool_calls == 1
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    assert observed_h2d == [(CopySite.DSA_BLOCK_TABLE, (3, 3), True, (3, 1))]
    exp_bt, exp_ix = _reference_tables(cm, [10, 11, 12], [0, 128, 64], [10, 10, 10], 6)
    assert torch.equal(md.block_table[:3, :3], exp_bt[:3, :3])
    assert torch.equal(md.indexer_k_cache_block_offsets[:3], exp_ix[:3])

    # Direct CUDA-graph capture must raise before either table transfer or gather starts.
    cm.get_pool_calls = 0
    md_cap = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md_cap, [10, 11], [0, 128], [1, 1])
    issued_sites: list[object] = []
    real_copy = device_copy.copy

    def _spy_site(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            issued_sites.append(site)
        return real_copy(site, dst, src, **kwargs)

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        patch.object(device_copy, "copy", side_effect=_spy_site),
        pytest.raises(RuntimeError, match="CUDA-graph capture"),
    ):
        md_cap.prepare_for_indexer_k_cache()

    assert cm.get_pool_calls == 0
    assert issued_sites == []
    assert not hasattr(md_cap, "host_block_table")


def test_incremental_prepare_lifecycle_eager_per_table_and_shrink_regrow():
    cm = _DummyCacheManager(
        max_requests=300, max_cols=16, tokens_per_block=64, blocks_in_primary_pool=500, page_scale=4
    )
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=8, max_cols=16)

    cm.set_request_blocks(100, 0, [0, 3])
    cm.set_request_blocks(101, 1, [4, 5, 6])
    cm.set_request_blocks(102, 2, [7])
    cm.set_request_blocks(103, 3, [8, 9])
    cm.set_request_blocks(104, 4, [10])

    issued: list[tuple[object, tuple[int, ...], tuple[int, ...]]] = []
    real_copy = device_copy.copy

    def _spy_copy(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            assert src.is_contiguous()
            issued.append((site, tuple(dst.shape), tuple(src.shape)))
        return real_copy(site, dst, src, **kwargs)

    def _assert_matches(rids, cached, new_toks, target_md=md):
        exp_bt, exp_ix = _reference_tables(
            cm, rids, cached, new_toks, target_md.block_table.shape[0]
        )
        assert torch.equal(target_md.block_table, exp_bt)
        assert torch.equal(target_md.indexer_k_cache_block_offsets, exp_ix)
        assert torch.equal(target_md.host_indexer_k_cache_block_offsets, exp_ix)

    with patch.object(device_copy, "copy", side_effect=_spy_copy):
        # Step 1: initial bulk miss uses manager.num_blocks (no live property lookup).
        rids = [100, 101, 102, 103, 104]
        cached = [64, 128, 0, 64, 0]
        new_toks = [1, 1, 1, 1, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert cm.get_pool_calls == 0
        assert cm.blocks_in_primary_pool_calls == 0
        assert len(issued) > 0
        _assert_matches(rids, cached, new_toks)

        # Step 2: steady-state decode -> zero issued site writes and zero ring slot advances.
        issued.clear()
        ring = pool._dsa_staging_rings[next(iter(pool._dsa_staging_rings))]
        idx_before = ring.next_idx
        cached = [65, 129, 1, 65, 1]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert issued == []
        assert ring.next_idx == idx_before
        _assert_matches(rids, cached, new_toks)

        # Step 3: two requests grow by 1 block -> only 1-element tail deltas via named sites.
        issued.clear()
        cm.set_request_blocks(100, 0, [0, 3, 15])
        cm.set_request_blocks(102, 2, [7, 16])
        cached = [128, 130, 64, 66, 2]
        _set_batch(md, rids, cached, new_toks)
        md.prepare_for_indexer_k_cache()
        assert len(issued) == 4
        assert all(src_shape == (1,) for _, _, src_shape in issued)
        _assert_matches(rids, cached, new_toks)

        # Step 4: primary growth within already-allocated indexer pages issues ZERO indexer writes.
        cm.set_request_blocks(104, 4, [10, 21, 22])
        _set_batch(md, rids, [128, 130, 64, 66, 64], new_toks)
        md.prepare_for_indexer_k_cache()
        issued.clear()
        _set_batch(md, rids, [128, 130, 64, 66, 128], new_toks)
        md.prepare_for_indexer_k_cache()
        assert [s for s, _, _ in issued] == [CopySite.DSA_BLOCK_TABLE]
        _assert_matches(rids, [128, 130, 64, 66, 128], new_toks)

        # Step 5: mutating an indexer-only suffix (p_bt <= col < p_ix) triggers update.
        cm.set_request_blocks(104, 4, [10, 21, 22, 33])
        _set_batch(md, rids, [128, 130, 64, 66, 128], new_toks)
        md.prepare_for_indexer_k_cache()
        issued.clear()
        cm.set_request_blocks(104, 4, [10, 21, 22, 44])
        md.prepare_for_indexer_k_cache()
        assert CopySite.DSA_INDEXER_BLOCK_OFFSETS in [s for s, _, _ in issued]
        _assert_matches(rids, [128, 130, 64, 66, 128], new_toks)

        # Step 6: clean shrink (5 -> 2 rows) uses ordered fills, checks out ZERO staging slots,
        # preserves both 0 / -1 sentinels and retired host offsets, and bounds populated_rows.
        issued.clear()
        idx_before = ring.next_idx
        rids_small = [100, 101]
        cached_small = [129, 131]
        _set_batch(md, rids_small, cached_small, [1, 1])
        md.prepare_for_indexer_k_cache()
        assert issued == []
        assert ring.next_idx == idx_before
        shadow = next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))
        assert shadow["populated_rows"] == 2
        _assert_matches(rids_small, cached_small, [1, 1])

        # Step 7: regrow and switched metadata sharing pool syncs host mirror (including tails).
        md_bucket2 = _make_metadata(
            cm,
            pool,
            max_num_sequences=8,
            max_cols=16,
            block_table=md.block_table,
            indexer_offsets=md.indexer_k_cache_block_offsets,
        )
        md_bucket2.host_indexer_k_cache_block_offsets.fill_(999)
        _set_batch(md_bucket2, rids_small, cached_small, [1, 1])
        issued.clear()
        md_bucket2.prepare_for_indexer_k_cache()
        assert issued == []
        _assert_matches(rids_small, cached_small, [1, 1], target_md=md_bucket2)

        # Step 8: view-height change invalidates and rebuilds cleanly across shrink/regrow.
        shorter_bt = md.block_table[:4]
        shorter_ix = md.indexer_k_cache_block_offsets[:4]
        md_short_view = _make_metadata(
            cm,
            pool,
            max_num_sequences=4,
            max_cols=16,
            block_table=shorter_bt,
            indexer_offsets=shorter_ix,
        )
        _set_batch(md_short_view, rids_small, cached_small, [1, 1])
        md_short_view.prepare_for_indexer_k_cache()
        assert (
            next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))["dev_rows"] == 4
        )
        _assert_matches(rids_small, cached_small, [1, 1], target_md=md_short_view)

        # Step 9: out-of-primary-pool block ID falls back cleanly to get_pool_block_indices().
        cm.set_request_blocks(101, 1, [600])
        cm.pool_override[600] = 77
        _set_batch(md, rids_small, cached_small, [1, 1])
        md.prepare_for_indexer_k_cache()
        assert cm.get_pool_calls == 1
        exp_bt, exp_ix = _reference_tables(cm, rids_small, cached_small, [1, 1], 8)
        assert torch.equal(md.block_table[:2, :3], exp_bt[:2, :3])
        assert torch.equal(md.indexer_k_cache_block_offsets[:2], exp_ix[:2])

    # Per-table sparse vs bulk selection:
    # (a) 20 synchronized 1-block appends -> bulk (2 H2D ops instead of 40 per-row ops).
    cm_bulk = _DummyCacheManager(max_requests=64, max_cols=32, tokens_per_block=64, page_scale=2)
    pool_bulk = _DummyPool()
    md_bulk = _make_metadata(cm_bulk, pool_bulk, max_num_sequences=64, max_cols=32)
    batch_rids = list(range(20))
    for i, rid in enumerate(batch_rids):
        cm_bulk.set_request_blocks(rid, i, [1, 2])
    _set_batch(md_bulk, batch_rids, [64] * 20, [1] * 20)
    md_bulk.prepare_for_indexer_k_cache()
    for i, rid in enumerate(batch_rids):
        cm_bulk.set_request_blocks(rid, i, [1, 2, 3 + i])
    _set_batch(md_bulk, batch_rids, [128] * 20, [1] * 20)
    h2d_calls: list[tuple[object, tuple[int, ...]]] = []
    real_h2d = dsa_metadata._async_h2d_copy

    def _spy_bulk_h2d(dst, src, **kwargs):
        h2d_calls.append((kwargs.get("site"), tuple(src.shape)))
        return real_h2d(dst, src, **kwargs)

    with patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_bulk_h2d):
        md_bulk.prepare_for_indexer_k_cache()
    assert h2d_calls == [
        (CopySite.DSA_INDEXER_BLOCK_OFFSETS, (20, 3)),
        (CopySite.DSA_BLOCK_TABLE, (20, 3)),
    ]

    # (b) 4 one-page replacements in a 64 x 32 batch stay sparse (4 row writes per table, not 64x32 bulk).
    rids64 = list(range(64))
    for i, rid in enumerate(rids64):
        cm_bulk.set_request_blocks(rid, i, [1, 2])
    _set_batch(md_bulk, rids64, [64] * 64, [1] * 64)
    md_bulk.prepare_for_indexer_k_cache()
    for i in range(4):
        cm_bulk.set_request_blocks(i, i, [90 + i, 2])
    h2d_calls.clear()
    with patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_bulk_h2d):
        md_bulk.prepare_for_indexer_k_cache()
    assert len(h2d_calls) == 8  # 4 sparse rows * (ix + bt), not 2 full 64-row bulks
    assert all(shape == (2,) for _, shape in h2d_calls)

    # Opted-in eager caller (cuda_graph_buffers=None): zero gathers, zero transfers, zero slot advances.
    cm_eager = _DummyCacheManager(max_requests=8, max_cols=16, tokens_per_block=64, page_scale=2)
    cm_eager.set_request_blocks(7, 0, [11, 12])
    md_eager = _make_metadata(cm_eager, None, max_num_sequences=4, max_cols=16)
    _set_batch(md_eager, [7], [64], [1])
    md_eager.prepare_for_indexer_k_cache()
    assert cm_eager.get_pool_calls == 0
    eager_ring = md_eager._dsa_staging_rings[next(iter(md_eager._dsa_staging_rings))]
    eager_idx = eager_ring.next_idx
    issued.clear()
    with patch.object(device_copy, "copy", side_effect=_spy_copy):
        md_eager.prepare_for_indexer_k_cache()
    assert cm_eager.get_pool_calls == 0
    assert issued == []
    assert eager_ring.next_idx == eager_idx
    # Replacing eager destination tensor invalidates and rebuilds cleanly.
    md_eager.block_table = torch.full((4, 16), -1, dtype=torch.int32)
    md_eager.prepare_for_indexer_k_cache()
    assert md_eager.block_table[0, :2].tolist() == [11, 12]


def test_invalidate_pool_view_cache_decoupled_from_shadow_and_simplenamespace_safe():
    # Mirrors test_dsa_indexer.py:2012 where _invalidate_pool_view_cache is bound to SimpleNamespace.
    stub = SimpleNamespace(
        _pool_cache_valid=True,
        _group_remap_batched={0: "seeded"},
        _skipped_topk_groups={0: True},
        nvfp4_mla_context_fp8_scratch=object(),
    )
    stub._invalidate_pool_view_cache = (
        DSAtrtllmAttentionMetadata._invalidate_pool_view_cache.__get__(stub, SimpleNamespace)
    )
    stub._invalidate_pool_view_cache()
    assert stub._pool_cache_valid is False
    assert stub._group_remap_batched == {}
    assert stub._skipped_topk_groups == {}
    assert stub.nvfp4_mla_context_fp8_scratch is None

    # On real metadata (e.g. decode_prologue/prologue.py:366), view reset preserves the shadow.
    cm = _DummyCacheManager(max_requests=8, max_cols=8)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=4, max_cols=8)
    cm.set_request_blocks(1, 0, [3, 4])
    _set_batch(md, [1], [64], [1])
    md.prepare_for_indexer_k_cache()
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1
    md._group_remap_batched[0] = "seeded"
    md._invalidate_pool_view_cache()
    assert md._group_remap_batched == {}
    assert md._pool_cache_valid is False
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1


def test_device_copy_check_catches_queued_overlapping_corruption_and_ambiguous_width():
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=4, max_cols=8)
    # Primary uses 2 blocks; authoritative allocated indexer width is 3 blocks.
    cm.set_request_blocks(1, 0, [5, 6, 7], alloc_blocks=3)
    _set_batch(md, [1], [64], [1])
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 0

    # Queue one overlapping corruption into block_table on an all-hit step with CHECK_MODE=True;
    # barrier() lands it and the real checker raises naming dsa_block_table.
    copier = _DeferredCpuCopier({CopySite.ATTN_KV_LENS})
    with (
        patch.object(device_copy, "CHECK_MODE", True),
        device_copy.active(copier),
    ):
        copier.begin()
        copier.copy(
            CopySite.ATTN_KV_LENS,
            md.block_table[0, :1],
            torch.tensor([999], dtype=torch.int32),
        )
        with pytest.raises(RuntimeError, match="DSA_BLOCK_TABLE"):
            md.prepare_for_indexer_k_cache()
        copier.flush()

    # Restore block_table, then queue corruption into the indexer-only column [0, 2];
    # the real checker raises naming DSA_INDEXER_BLOCK_OFFSETS.
    md.block_table[0, 0] = 5
    with (
        patch.object(device_copy, "CHECK_MODE", True),
        device_copy.active(copier),
    ):
        copier.begin()
        copier.copy(
            CopySite.ATTN_KV_LENS,
            md.indexer_k_cache_block_offsets[0, 2:3],
            torch.tensor([888], dtype=torch.int32),
        )
        with pytest.raises(RuntimeError, match="DSA_INDEXER_BLOCK_OFFSETS"):
            md.prepare_for_indexer_k_cache()
        copier.flush()

    # Missing kv_cache_map makes allocated indexer width ambiguous -> falls back to canonical getter.
    shadows_before_amb = set(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS)
    cm_amb = _DummyCacheManager(
        max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2, use_kv_cache_map=False
    )
    cm_amb.set_request_blocks(1, 0, [0, 5, 0])
    md_amb = _make_metadata(cm_amb, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md_amb, [1], [64], [1])
    md_amb.prepare_for_indexer_k_cache()
    assert cm_amb.get_pool_calls == 1
    assert set(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == shadows_before_amb


def test_two_in_process_runners_isolated_pool_and_overlap_forces_named_writes():
    # Part A: Two runners sharing get_memory_buffers() with per-runner forward_scratch_buffers
    # get distinct runner-owned page table pools whose records retire on clear_all().
    global_pool = get_memory_buffers()
    scratch_a, scratch_b = Buffers(), Buffers()
    cm_a = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm_b = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm_a.set_request_blocks(1, 0, [7, 9])
    cm_b.set_request_blocks(2, 0, [42, 43])

    def _make_via_create(cm, scratch):
        md = object.__new__(DSAtrtllmAttentionMetadata)
        md.kv_cache_manager = cm
        md.draft_kv_cache_manager = None
        md.cuda_graph_buffers = global_pool
        md.forward_scratch_buffers = scratch
        md.max_num_sequences = 4
        md.max_num_tokens = 4
        md.max_draft_tokens = 0
        md.num_sms = 1
        md.num_sparse_topk = 4
        md.enable_helix = False
        md.enable_context_mla_with_cached_kv = False
        md.use_fp8_ds_mla = False
        md.beam_width = 1
        md._num_contexts = 0
        md._num_generations = 0
        md.request_ids = []
        md._seq_lens = torch.empty(0, dtype=torch.int32)
        md._seq_lens_kv = md._seq_lens
        md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[], num_extra_kv_tokens=0)
        md.sparse_metadata_params = DSAMetadataParams(
            indexer_max_chunk_size=128,
            max_sparse_topk=4,
            index_head_dim=64,
            enable_indexer_skip=False,
            enable_heuristic_topk=False,
            use_cute_dsl_topk=False,
            use_cute_dsl_paged_mqa_logits=False,
            q_split_threshold=0,
        )
        md.enable_indexer_skip = False
        md.needs_gvr_prior = False
        md.use_expanded_buffers_for_mtp = False
        md.max_num_requests = 4
        md._snapshot_draft_host_copies = False
        md._pool_cache_valid = False
        md._group_remap_batched = {}
        md._skipped_topk_groups = {}
        md.nvfp4_mla_context_fp8_scratch = None
        md.get_empty = (
            lambda pool, shape, cache_name=None, dtype=torch.int32, capture_graph=False: (
                torch.zeros(shape, dtype=dtype)
                if pool is None
                else pool.get_buffer(
                    list(shape),
                    dtype=dtype,
                    buffer_name=cache_name or "buf",
                    reserve_buffer=False,
                )
            )
        )
        md._create_kv_lens_2d_buffer = lambda capture_graph=False: None
        md._create_radix_aux_buffers = lambda capture_graph=False: None
        md.create_expanded_buffers = lambda capture_graph=False: None
        md.create_buffers_for_indexer(capture_graph=False)
        return md

    with (
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
        patch.object(
            Buffers,
            "_allocate_raw",
            staticmethod(
                lambda size, active_capture_pool=None: (
                    torch.empty((size,), dtype=torch.uint8, device="cpu"),
                    active_capture_pool,
                )
            ),
        ),
        patch.object(
            __import__(
                "tensorrt_llm._torch.memory_buffer_utils", fromlist=["_current_cuda_device_index"]
            ),
            "_current_cuda_device_index",
            return_value=-1,
        ),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        md_a = _make_via_create(cm_a, scratch_a)
        md_b = _make_via_create(cm_b, scratch_b)
        # No forward_scratch_buffers with global cuda_graph_buffers also stays isolated.
        md_no_scratch_a = _make_via_create(cm_a, None)
        md_no_scratch_b = _make_via_create(cm_b, None)

    assert not hasattr(md_a, "host_block_table")
    assert md_a.block_table.data_ptr() != md_b.block_table.data_ptr()
    assert (
        md_a.indexer_k_cache_block_offsets.data_ptr()
        != md_b.indexer_k_cache_block_offsets.data_ptr()
    )
    assert md_no_scratch_a._dsa_table_pool is None
    assert md_no_scratch_b._dsa_table_pool is None
    assert md_no_scratch_a.block_table.data_ptr() != md_no_scratch_b.block_table.data_ptr()
    assert (
        md_no_scratch_a.indexer_k_cache_block_offsets.data_ptr()
        != md_no_scratch_b.indexer_k_cache_block_offsets.data_ptr()
    )
    # Proven-private tables skip global writer registry and per-step CUDA Event allocations.
    assert md_a._resolve_table_backing(
        md_a.block_table, md_a.indexer_k_cache_block_offsets, for_incremental=True
    )[4]
    assert md_no_scratch_a._resolve_table_backing(
        md_no_scratch_a.block_table,
        md_no_scratch_a.indexer_k_cache_block_offsets,
        for_incremental=True,
    )[4]

    _set_batch(md_a, [1], [64], [1])
    _set_batch(md_b, [2], [64], [1])
    _set_batch(md_no_scratch_a, [1], [64], [1])
    _set_batch(md_no_scratch_b, [2], [64], [1])
    with patch.object(
        torch.cuda,
        "Event",
        side_effect=AssertionError("proven-private tables must not allocate writer Events"),
    ):
        md_a.prepare_for_indexer_k_cache()
        md_b.prepare_for_indexer_k_cache()
        md_a.prepare_for_indexer_k_cache()
        md_no_scratch_a.prepare_for_indexer_k_cache()
        md_no_scratch_b.prepare_for_indexer_k_cache()
    assert DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY == {}
    assert md_a.block_table[0, :2].tolist() == [7, 9]
    assert md_a.indexer_k_cache_block_offsets[0, :2].tolist() == [14, 18]
    assert md_b.block_table[0, :2].tolist() == [42, 43]
    assert md_b.indexer_k_cache_block_offsets[0, :2].tolist() == [84, 86]
    assert md_no_scratch_a.block_table[0, :2].tolist() == [7, 9]
    assert md_no_scratch_b.block_table[0, :2].tolist() == [42, 43]

    # Releasing pools or calling forget_copy_records while _STORAGE_WRITER_LOCK is held is lock-free.
    with DSAtrtllmAttentionMetadata._STORAGE_WRITER_LOCK:
        md_no_scratch_a.forget_copy_records()
        md_no_scratch_b.forget_copy_records()
        scratch_a.clear_all()
        assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 1
        scratch_b.clear_all()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}

    # Part B: Deliberate storage overlap (A -> B -> A) forces BOTH named writes on fallback
    # and on merged CopyPlan so A's final prepare restores [7, 9] and [14, 18].
    shared_bt = torch.full((4, 8), -1, dtype=torch.int32)
    shared_ix = torch.zeros((4, 8), dtype=torch.int32)
    ov_a = _make_metadata(
        cm_a,
        _DummyPool(),
        max_num_sequences=4,
        max_cols=8,
        block_table=shared_bt,
        indexer_offsets=shared_ix,
    )
    ov_b = _make_metadata(
        cm_b,
        _DummyPool(),
        max_num_sequences=4,
        max_cols=8,
        block_table=shared_bt,
        indexer_offsets=shared_ix,
    )
    _set_batch(ov_a, [1], [64], [1])
    _set_batch(ov_b, [2], [64], [1])
    ov_a.prepare_for_indexer_k_cache()
    ov_b.prepare_for_indexer_k_cache()
    assert shared_bt[0, :2].tolist() == [42, 43]

    issued_final: list[object] = []
    real_copy = device_copy.copy

    def _spy(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            issued_final.append(site)
        return real_copy(site, dst, src, **kwargs)

    with patch.object(device_copy, "copy", side_effect=_spy):
        ov_a.prepare_for_indexer_k_cache()
    assert CopySite.DSA_INDEXER_BLOCK_OFFSETS in issued_final
    assert CopySite.DSA_BLOCK_TABLE in issued_final
    assert shared_bt[0, :2].tolist() == [7, 9]
    assert shared_ix[0, :2].tolist() == [14, 18]

    # Part C: Draft snapshot uses DRAFT_INDEXER_BLOCK_OFFSETS + pre-clamp barrier, keeps
    # draft block_table eager (site=None), and never touches target CopySite.DSA_BLOCK_TABLE state.
    shared_draft_pool = _DummyPool()
    target_md = _make_metadata(cm_a, shared_draft_pool, max_num_sequences=4, max_cols=8)
    _set_batch(target_md, [1], [64], [1])
    draft_md = _make_metadata(cm_a, shared_draft_pool, max_num_sequences=4, max_cols=8)
    draft_md._snapshot_draft_host_copies = True
    _set_batch(draft_md, [1], [64], [1])
    both_sites_copier = _DeferredCpuCopier(
        {
            DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS,
            CopySite.DSA_BLOCK_TABLE,
            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
        }
    )
    with (
        device_copy.active(both_sites_copier),
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
    ):
        both_sites_copier.begin()
        target_md.prepare_for_indexer_k_cache()
        both_sites_copier.flush()
        target_state = target_md._get_copy_state(create=False)
        assert target_state is not None
        assert target_state.copies.has_valid_record(target_md.block_table, CopySite.DSA_BLOCK_TABLE)

        both_sites_copier.issued_sites.clear()
        both_sites_copier.events.clear()
        both_sites_copier.begin()
        draft_md.prepare_for_indexer_k_cache()
        # Draft block_table landed eagerly before flush() without merging into CopySite.DSA_BLOCK_TABLE.
        assert draft_md.block_table[0, :2].tolist() == [7, 9]
        both_sites_copier.flush()
    assert both_sites_copier.issued_sites == [DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS]
    assert "barrier" in both_sites_copier.events
    assert target_state.copies.has_valid_record(target_md.block_table, CopySite.DSA_BLOCK_TABLE)
    assert draft_md.block_table[0, :2].tolist() == [7, 9]
    assert draft_md.indexer_k_cache_block_offsets[0, :2].tolist() == [14, 18]


def test_inference_mode_both_orders_on_staging_ring_and_shadow_growth():
    # Order 1: allocate 2 pages in a 1-slot ring + shadow inside torch.inference_mode(),
    # keep incremental active (no fallback invalidation), then append 1 page outside it
    # on the EXACT same slot and shadow tensors.
    cm = _DummyCacheManager(max_requests=16, max_cols=8, tokens_per_block=64, page_scale=2)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=4, max_cols=8)
    cm.set_request_blocks(1, 0, [3, 4])
    _set_batch(md, [1], [64], [1])

    with patch.object(DSAtrtllmAttentionMetadata, "_RING_SLOTS", 1):
        with torch.inference_mode():
            md.prepare_for_indexer_k_cache()

        ring = pool._dsa_staging_rings[next(iter(pool._dsa_staging_rings))]
        assert len(ring.slots) == 1
        slot0 = ring.slots[0]
        assert slot0.bt is not None and not slot0.bt.is_inference()
        assert slot0.ix is not None and not slot0.ix.is_inference()
        shadow = next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))
        assert not shadow["bt_t"].is_inference()
        assert not shadow["ix_t"].is_inference()
        bt_ptr_before = slot0.bt.data_ptr()
        ix_ptr_before = slot0.ix.data_ptr()
        sh_bt_ptr_before = shadow["bt_t"].data_ptr()
        sh_ix_ptr_before = shadow["ix_t"].data_ptr()

        # Outside inference_mode(): append 1 page reusing the exact slot0 & shadow tensors in place.
        cm.set_request_blocks(1, 0, [3, 4, 9])
        _set_batch(md, [1], [128], [1])
        md.prepare_for_indexer_k_cache()
        assert slot0.bt.data_ptr() == bt_ptr_before
        assert slot0.ix.data_ptr() == ix_ptr_before
        assert shadow["bt_t"].data_ptr() == sh_bt_ptr_before
        assert shadow["ix_t"].data_ptr() == sh_ix_ptr_before
        assert md.block_table[0, :3].tolist() == [3, 4, 9]
        assert md.indexer_k_cache_block_offsets[0, :3].tolist() == [6, 8, 18]

        # Separate fallback ring check: allocate fallback slot inside inference_mode(), reuse outside.
        fb_pool = _DummyPool()
        md_fb = _make_metadata(cm, fb_pool, max_num_sequences=4, max_cols=8)
        md_fb._use_incremental_ix_bt_shadow = False
        _set_batch(md_fb, [1], [64], [1])
        with torch.inference_mode():
            md_fb.prepare_for_indexer_k_cache()
        fb_ring = fb_pool._dsa_staging_rings[next(iter(fb_pool._dsa_staging_rings))]
        fb_slot0 = fb_ring.slots[0]
        assert fb_slot0.bt is not None and not fb_slot0.bt.is_inference()
        fb_bt_ptr = fb_slot0.bt.data_ptr()
        cm.set_request_blocks(1, 0, [11, 12])
        md_fb.prepare_for_indexer_k_cache()
        assert fb_slot0.bt.data_ptr() == fb_bt_ptr
        assert md_fb.block_table[0, :2].tolist() == [11, 12]

    # Order 2 (reverse-order control): allocate outside inference_mode(), then run inside it.
    pool2 = _DummyPool()
    md2 = _make_metadata(cm, pool2, max_num_sequences=4, max_cols=8)
    _set_batch(md2, [1], [64], [1])
    md2.prepare_for_indexer_k_cache()
    cm.set_request_blocks(1, 0, [11, 12, 15])
    _set_batch(md2, [1], [128], [1])
    with torch.inference_mode():
        md2.prepare_for_indexer_k_cache()
    assert md2.block_table[0, :3].tolist() == [11, 12, 15]
    assert md2.indexer_k_cache_block_offsets[0, :3].tolist() == [22, 24, 30]


def test_memset_discard_vs_preserving_restore_merged_and_unmerged():
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [7, 9])

    # (1) Unmerged non-preserving (MEMSET wake zeros tables at the same virtual addresses):
    # must rebuild BOTH operands through their named sites rather than reading zeros.
    md_np = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8, byte_preserving=False)
    _set_batch(md_np, [1], [64], [1])
    md_np.prepare_for_indexer_k_cache()
    bt_ptr, ix_ptr = md_np.block_table.data_ptr(), md_np.indexer_k_cache_block_offsets.data_ptr()
    # Simulate MEMSET wake zeroing backing at identical addresses.
    md_np.block_table.zero_()
    md_np.indexer_k_cache_block_offsets.zero_()
    assert md_np.block_table.data_ptr() == bt_ptr
    assert md_np.indexer_k_cache_block_offsets.data_ptr() == ix_ptr
    md_np.prepare_for_indexer_k_cache()
    assert md_np.block_table[0, :2].tolist() == [7, 9]
    assert md_np.indexer_k_cache_block_offsets[0, :2].tolist() == [14, 18]

    # (2) Merged CopyPlan non-preserving (MEMSET wake): rebuilds both named sites and re-clamps.
    md_m_np = _make_metadata(
        cm, _DummyPool(), max_num_sequences=4, max_cols=8, byte_preserving=False
    )
    _set_batch(md_m_np, [1], [64], [1])
    copier = _DeferredCpuCopier({CopySite.DSA_BLOCK_TABLE, CopySite.DSA_INDEXER_BLOCK_OFFSETS})
    with (
        device_copy.active(copier),
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
    ):
        copier.begin()
        md_m_np.prepare_for_indexer_k_cache()
        copier.flush()
        bt_ptr, ix_ptr = (
            md_m_np.block_table.data_ptr(),
            md_m_np.indexer_k_cache_block_offsets.data_ptr(),
        )
        # Simulate MEMSET zeroing active rows + negative padding corruption.
        md_m_np.block_table.zero_()
        md_m_np.indexer_k_cache_block_offsets.zero_()
        md_m_np.indexer_k_cache_block_offsets[3, 0] = -5
        copier.issued_sites.clear()
        copier.begin()
        md_m_np.prepare_for_indexer_k_cache()
        copier.flush()
    assert md_m_np.block_table.data_ptr() == bt_ptr
    assert md_m_np.indexer_k_cache_block_offsets.data_ptr() == ix_ptr
    assert copier.issued_sites == [CopySite.DSA_INDEXER_BLOCK_OFFSETS, CopySite.DSA_BLOCK_TABLE]
    assert md_m_np.block_table[0, :2].tolist() == [7, 9]
    assert md_m_np.indexer_k_cache_block_offsets[0, :2].tolist() == [14, 18]
    assert int(md_m_np.indexer_k_cache_block_offsets[3, 0].item()) == 0

    # (3) Preserving restore (both unmerged and merged) at identical addresses skips writes.
    md_p = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8, byte_preserving=True)
    _set_batch(md_p, [1], [64], [1])
    md_p.prepare_for_indexer_k_cache()
    bt_saved = md_p.block_table.clone()
    ix_saved = md_p.indexer_k_cache_block_offsets.clone()
    bt_ptr, ix_ptr = md_p.block_table.data_ptr(), md_p.indexer_k_cache_block_offsets.data_ptr()
    # Simulate CPU preserving restore restoring exact bytes at same addresses.
    md_p.block_table.copy_(bt_saved)
    md_p.indexer_k_cache_block_offsets.copy_(ix_saved)
    issued_p: list[object] = []
    real_copy = device_copy.copy

    def _spy(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            issued_p.append(site)
        return real_copy(site, dst, src, **kwargs)

    with patch.object(device_copy, "copy", side_effect=_spy):
        md_p.prepare_for_indexer_k_cache()
    assert md_p.block_table.data_ptr() == bt_ptr
    assert md_p.indexer_k_cache_block_offsets.data_ptr() == ix_ptr
    assert issued_p == []

    # (4) Active sleep pools keep create_buffers_for_indexer() out of byte-preserving mode
    # without mutating virtual_memory's global scope stack.
    md_sleep = object.__new__(DSAtrtllmAttentionMetadata)
    md_sleep.kv_cache_manager = cm
    md_sleep.draft_kv_cache_manager = None
    md_sleep.cuda_graph_buffers = None
    md_sleep.forward_scratch_buffers = None
    md_sleep.max_num_sequences = 4
    md_sleep.max_num_tokens = 4
    md_sleep.max_draft_tokens = 0
    md_sleep.num_sms = 1
    md_sleep.num_sparse_topk = 4
    md_sleep.enable_helix = False
    md_sleep.enable_context_mla_with_cached_kv = False
    md_sleep.use_fp8_ds_mla = False
    md_sleep.beam_width = 1
    md_sleep._num_contexts = 0
    md_sleep._num_generations = 0
    md_sleep.request_ids = []
    md_sleep._seq_lens = torch.empty(0, dtype=torch.int32)
    md_sleep._seq_lens_kv = md_sleep._seq_lens
    md_sleep.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[], num_extra_kv_tokens=0)
    md_sleep.sparse_metadata_params = DSAMetadataParams(
        indexer_max_chunk_size=128,
        max_sparse_topk=4,
        index_head_dim=64,
        enable_indexer_skip=False,
        enable_heuristic_topk=False,
        use_cute_dsl_topk=False,
        use_cute_dsl_paged_mqa_logits=False,
        q_split_threshold=0,
    )
    md_sleep.enable_indexer_skip = False
    md_sleep.needs_gvr_prior = False
    md_sleep.use_expanded_buffers_for_mtp = False
    md_sleep.max_num_requests = 4
    md_sleep._snapshot_draft_host_copies = False
    md_sleep._pool_cache_valid = False
    md_sleep._group_remap_batched = {}
    md_sleep._skipped_topk_groups = {}
    md_sleep.nvfp4_mla_context_fp8_scratch = None
    md_sleep.get_empty = (
        lambda pool, shape, cache_name=None, dtype=torch.int32, capture_graph=False: (
            torch.zeros(shape, dtype=dtype)
        )
    )
    md_sleep._create_kv_lens_2d_buffer = lambda capture_graph=False: None
    md_sleep._create_radix_aux_buffers = lambda capture_graph=False: None
    md_sleep.create_expanded_buffers = lambda capture_graph=False: None
    fake_vm = SimpleNamespace(
        RestoreMode=SimpleNamespace(NONE=0, MEMSET=1, CPU=2),
        _pool_stack=[(None, SimpleNamespace(mode=1), "executor_extra")],
        preserve_contents=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not enter virtual_memory.preserve_contents during allocation")
        ),
    )
    import tensorrt_llm._torch as _tllm_torch

    with (
        patch.dict("sys.modules", {"tensorrt_llm._torch.virtual_memory": fake_vm}),
        patch.object(_tllm_torch, "virtual_memory", fake_vm, create=True),
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
    ):
        md_sleep.create_buffers_for_indexer(capture_graph=False)
        assert getattr(md_sleep, "_dsa_preserving_storages", None) is None
        _set_batch(md_sleep, [1], [64], [1])
        md_sleep.prepare_for_indexer_k_cache()
        md_sleep.block_table.zero_()
        md_sleep.indexer_k_cache_block_offsets.zero_()
        md_sleep.prepare_for_indexer_k_cache()
    assert md_sleep.block_table[0, :2].tolist() == [7, 9]
    assert md_sleep.indexer_k_cache_block_offsets[0, :2].tolist() == [14, 18]


def test_upload_and_cleanup_failure_recovery_windowed_cc_and_finalizers():
    # (1) Primary upload failure + fence failure preserves original error, orphans slot, and rebuilds on retry.
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    pool = _DummyPool()
    md = _make_metadata(cm, pool, max_num_sequences=6, max_cols=8)
    for s, rid in enumerate([1, 2, 3, 4]):
        cm.set_request_blocks(rid, s, [10 + s, 20 + s])
    _set_batch(md, [1, 2, 3, 4], [64] * 4, [1] * 4)

    ring = DSAtrtllmAttentionMetadata._get_owner_staging_ring(
        pool, md.block_table, md.indexer_k_cache_block_offsets
    )
    failing_ev = _FakeEvent(fail_record=RuntimeError("fence failed"))
    ring.slots[0].event = failing_ev
    orig_slot0 = ring.slots[0]
    real_h2d = dsa_metadata._async_h2d_copy

    def _fail_primary(dst, src, **kwargs):
        if kwargs.get("site") is CopySite.DSA_BLOCK_TABLE:
            raise RuntimeError("primary upload failed")
        return real_h2d(dst, src, **kwargs)

    with (
        patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_fail_primary),
        patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)),
        pytest.raises(RuntimeError, match="primary upload failed"),
    ):
        md.prepare_for_indexer_k_cache()

    # Original upload error won over fence error, slot 0 was orphaned (not recycled), shadow invalidated.
    assert ring.slots[0] is not orig_slot0
    assert len(ring._orphaned_buffers) == 1
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}

    # Retry rebuilds both tables cleanly.
    md.prepare_for_indexer_k_cache()
    exp_bt, exp_ix = _reference_tables(cm, [1, 2, 3, 4], [64] * 4, [1] * 4, 6)
    assert torch.equal(md.block_table, exp_bt)
    assert torch.equal(md.indexer_k_cache_block_offsets, exp_ix)

    # (2) Shrink failure on second cleanup op (block_table fill) rebuilds both tables on retry.
    _set_batch(md, [1, 2], [64, 64], [1, 1])
    orig_fill = torch.Tensor.fill_

    def _fail_bt_cleanup(tensor_self, value):
        if value == -1 and tensor_self.shape == (2, 2):
            raise RuntimeError("cleanup fill failed")
        return orig_fill(tensor_self, value)

    with (
        patch.object(torch.Tensor, "fill_", _fail_bt_cleanup),
        pytest.raises(RuntimeError, match="cleanup fill failed"),
    ):
        md.prepare_for_indexer_k_cache()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}

    md.prepare_for_indexer_k_cache()
    exp_bt2, exp_ix2 = _reference_tables(cm, [1, 2], [64, 64], [1, 1], 6)
    assert torch.equal(md.block_table, exp_bt2)
    assert torch.equal(md.indexer_k_cache_block_offsets, exp_ix2)
    assert torch.equal(md.host_indexer_k_cache_block_offsets, exp_ix2)

    # (3) Windowed manager bypasses incremental shadow before allocating or resetting tables.
    shadows_before_win = set(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS)
    cm_win = _DummyCacheManager(
        max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2, windowed=True
    )
    cm_win.set_request_blocks(1, 0, [-1, 5, 6])
    md_win = _make_metadata(cm_win, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md_win, [1], [128], [1])
    md_win.prepare_for_indexer_k_cache()
    assert cm_win.get_pool_calls == 1
    assert set(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == shadows_before_win
    cm_win.set_request_blocks(1, 0, [-1, 5, 9])
    md_win.prepare_for_indexer_k_cache()
    assert cm_win.get_pool_calls == 2
    assert set(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == shadows_before_win
    assert md_win.block_table[0, :3].tolist() == [0, 5, 9]
    assert md_win.indexer_k_cache_block_offsets[0, :3].tolist() == [0, 10, 18]

    # (4) Confidential Compute (prefer_pinned() == False): pageable host offsets skip unpinned ring copy.
    cm_cc = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm_cc.set_request_blocks(1, 0, [3, 4])
    pool_cc = _DummyPool()
    md_cc = _make_metadata(cm_cc, pool_cc, max_num_sequences=4, max_cols=8)
    _set_batch(md_cc, [1], [64], [1])
    with (
        patch.object(dsa_metadata, "prefer_pinned", return_value=False),
        patch.object(torch.Tensor, "is_cuda", property(lambda _s: True)),
        patch.object(torch.Tensor, "is_pinned", lambda _s: False),
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(
            torch.cuda,
            "current_stream",
            return_value=SimpleNamespace(cuda_stream=0, wait_event=lambda _e: None),
        ),
    ):
        md_cc._update_indexer_k_cache_block_offsets()
    assert not hasattr(pool_cc, "_dsa_staging_rings")

    # (5) Finalizers detach cleanly on invalidation (2 cycles), eviction, and GC with isolated registry.
    dev_bt = torch.full((4, 8), -1, dtype=torch.int32)
    dev_ix = torch.zeros((4, 8), dtype=torch.int32)
    p_fin = _DummyPool()
    for _ in range(2):
        sh, _ = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
            cm, p_fin, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
        )
        fins = sh["finalizers"]
        assert len(fins) == 2 and all(f.alive for f in fins)
        DSAtrtllmAttentionMetadata._invalidate_global_ix_bt_shadow(cm, p_fin, dev_bt, dev_ix)
        assert all(not f.alive for f in fins)

    evicted_fins = []
    keep_pools = []
    with patch.object(DSAtrtllmAttentionMetadata, "_MAX_GLOBAL_SHADOWS", 2):
        for _ in range(4):
            p = _DummyPool()
            keep_pools.append(p)
            sh, _ = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
                cm, p, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
            )
            evicted_fins.append(sh["finalizers"])
    assert len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS) == 2
    assert all(not f.alive for f in evicted_fins[0] + evicted_fins[1])
    assert all(f.alive for f in evicted_fins[2] + evicted_fins[3])

    for key in list(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS):
        DSAtrtllmAttentionMetadata._pop_global_ix_bt_shadow(key)
    ephemeral_pool = _DummyPool()
    sh, _ = DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
        cm, ephemeral_pool, dev_bt, dev_ix, 4, num_blocks_total=100, page_scale=2
    )
    fin_mgr, fin_pool = sh["finalizers"]
    del ephemeral_pool
    gc.collect()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}
    assert not fin_mgr.alive and not fin_pool.alive


def test_copy_plan_interop_forget_copy_records_and_tensor_mapper_beam_stride():
    class _TensorOnlyMapper:
        def __init__(self, req_to_row: dict[int, int]):
            self.req_to_row = req_to_row

        def get_copy_index(self, request_ids, num_contexts, beam_width):
            return torch.tensor([self.req_to_row[rid] for rid in request_ids], dtype=torch.int32)

    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.index_mapper = _TensorOnlyMapper(cm.req_to_row)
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

    # Step 2 (active deferred CopyPlan): incremental yields and invalidates; transfers wait for flush().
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

    # Step 3 (unrelated open pack): barrier() lands queued writes before issued site writes run.
    cm.set_request_blocks(1, 0, [3, 4, 9, 15])
    _set_batch(md, [1], [192], [1])
    unrelated_copier = _DeferredCpuCopier({CopySite.ATTN_KV_LENS})
    unrelated_dst = torch.zeros(4, dtype=torch.int32)
    unrelated_src = torch.tensor([11, 22, 33, 44], dtype=torch.int32)
    with device_copy.active(unrelated_copier):
        unrelated_copier.begin()
        device_copy.copy(CopySite.ATTN_KV_LENS, unrelated_dst, unrelated_src)
        assert torch.equal(unrelated_dst, torch.zeros(4, dtype=torch.int32))
        md.prepare_for_indexer_k_cache()
        assert torch.equal(unrelated_dst, unrelated_src)
        unrelated_copier.flush()

    assert unrelated_copier.events[0] == "barrier"
    assert CopySite.DSA_INDEXER_BLOCK_OFFSETS in unrelated_copier.issued_sites
    assert CopySite.DSA_BLOCK_TABLE in unrelated_copier.issued_sites
    assert not state.copies.has_valid_record(md.block_table, CopySite.DSA_BLOCK_TABLE)

    # Step 4: forget_copy_records() releases copy records, clamp marks, and shadow.
    md.forget_copy_records()
    assert DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS == {}

    # Step 5: negative active entry falls back cleanly; max_beam_width > 1 maps slot * max_beam_width.
    cm.set_request_blocks(1, 0, [3, -1])
    _set_batch(md, [1], [64], [1])
    md.prepare_for_indexer_k_cache()
    assert cm.get_pool_calls == 2

    cm_beam = _DummyCacheManager(
        max_requests=8, max_cols=8, tokens_per_block=64, page_scale=3, max_beam_width=2
    )
    cm_beam.set_request_blocks(50, 3, [0, 7])
    md_beam = _make_metadata(cm_beam, _DummyPool(), max_num_sequences=4, max_cols=8)
    _set_batch(md_beam, [50], [64], [1])
    md_beam.prepare_for_indexer_k_cache()
    assert cm_beam.get_pool_calls == 0
    exp_bt, exp_ix = _reference_tables(cm_beam, [50], [64], [1], 4)
    assert torch.equal(md_beam.block_table, exp_bt)
    assert torch.equal(md_beam.indexer_k_cache_block_offsets, exp_ix)


def test_cross_stream_writer_ordering_lockfree_gc_and_pinned_source_lifetimes():
    # (1) Cross-stream ordering: same owner + same stream -> 0 waits; same owner + different
    # stream -> 1 wait; different owner + overlapping byte range -> 1 wait + invalidation.
    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle
            self.waited: list[object] = []

        def wait_event(self, ev: object) -> None:
            self.waited.append(ev)

    owner_a = _DummyPool()
    owner_b = _DummyPool()
    bt_backing = torch.full((4, 8), -1, dtype=torch.int32)
    ix_backing = torch.zeros((4, 8), dtype=torch.int32)
    recorded_events: list[_FakeEvent] = []

    def _make_fake_event():
        ev = _FakeEvent()
        recorded_events.append(ev)
        return ev

    stream_1 = _FakeStream(101)
    stream_2 = _FakeStream(202)
    active_stream = [stream_1]

    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _s: True)),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.cuda, "current_stream", side_effect=lambda _d=None: active_stream[0]),
        patch.object(torch.cuda, "Event", side_effect=_make_fake_event),
    ):
        DSAtrtllmAttentionMetadata._record_writer_access(owner_a, bt_backing, ix_backing)
        assert len(recorded_events) == 1
        ev_a = recorded_events[0]

        # Same owner, same stream: no event wait.
        DSAtrtllmAttentionMetadata._order_and_invalidate_overlapping_writers(
            owner_a, bt_backing, ix_backing, has_overlap=False
        )
        assert stream_1.waited == []

        # Same owner, different stream: waits exactly once on prior event.
        active_stream[0] = stream_2
        DSAtrtllmAttentionMetadata._order_and_invalidate_overlapping_writers(
            owner_a, bt_backing, ix_backing, has_overlap=False
        )
        assert stream_2.waited == [ev_a]

        # Different owner with overlapping slice: waits exactly once on owner_a's event.
        stream_3 = _FakeStream(303)
        active_stream[0] = stream_3
        overlap_bt = bt_backing[1:3]
        overlap_ix = ix_backing[1:3]
        assert DSAtrtllmAttentionMetadata._has_other_writer_overlap(owner_b, overlap_bt, overlap_ix)
        DSAtrtllmAttentionMetadata._order_and_invalidate_overlapping_writers(
            owner_b, overlap_bt, overlap_ix, has_overlap=True
        )
        assert stream_3.waited == [ev_a]

    # (2) GC finalizer never acquires _STORAGE_WRITER_LOCK: safe even if GC runs while locked.
    ephemeral_owner = _DummyPool()
    ephemeral_id = id(ephemeral_owner)
    bt_gc = torch.full((2, 4), -1, dtype=torch.int32)
    ix_gc = torch.zeros((2, 4), dtype=torch.int32)
    DSAtrtllmAttentionMetadata._record_writer_access(ephemeral_owner, bt_gc, ix_gc)
    with DSAtrtllmAttentionMetadata._STORAGE_WRITER_LOCK:
        del ephemeral_owner
        gc.collect()
        assert any(
            oid == ephemeral_id
            for oid, _ in DSAtrtllmAttentionMetadata._PENDING_WRITER_OWNER_RETIREMENTS
        )
    # Next locked operation drains the retirement queue and removes the dead owner.
    assert not DSAtrtllmAttentionMetadata._has_other_writer_overlap(_DummyPool(), bt_gc, ix_gc)
    assert ephemeral_id not in DSAtrtllmAttentionMetadata._STORAGE_WRITER_FINALIZERS
    assert (
        int(bt_gc.untyped_storage().data_ptr())
        not in DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY
    )

    # (3a) Private local host_bt disables raw cudaMemcpy2DAsync so PyTorch tracks source lifetime.
    cm = _DummyCacheManager(max_requests=8, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [5, 6])
    cm.set_request_blocks(2, 1, [7, 8])
    draft_md = _make_metadata(cm, _DummyPool(), max_num_sequences=4, max_cols=8)
    draft_md._snapshot_draft_host_copies = True
    _set_batch(draft_md, [1, 2], [64, 64], [1, 1])
    h2d_calls: list[dict] = []
    real_h2d = dsa_metadata._async_h2d_copy

    def _spy_h2d(dst, src, **kwargs):
        h2d_calls.append(kwargs)
        return real_h2d(dst, src, **kwargs)

    with (
        patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_h2d),
        patch.object(
            dsa_metadata,
            "_cuda_memcpy_2d_h2d_async",
            side_effect=AssertionError("raw cudaMemcpy2DAsync must not run on private host_bt"),
        ),
    ):
        draft_md.prepare_for_indexer_k_cache()
    assert h2d_calls and h2d_calls[-1].get("use_runtime_2d") is False
    assert h2d_calls[-1].get("site") is None
    assert draft_md.block_table[0, :2].tolist() == [5, 6]
    assert draft_md.block_table[1, :2].tolist() == [7, 8]

    # (3b) One-shot overflow staging slot stays retained until its recorded DMA event completes.
    ring = _DSAStagingRing(
        num_slots=1, is_cuda=False, pin=False, bt_dtype=torch.int32, ix_dtype=torch.int32
    )
    oneshot_ev = _FakeEvent(ready_on_query=False)
    orig_new_slot = ring._new_slot

    def _new_slot_with_event():
        s = orig_new_slot()
        s.event = oneshot_ev
        return s

    with (
        patch.object(ring, "_new_slot", side_effect=_new_slot_with_event),
        patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=7)),
    ):
        with ring.checkout(torch.device("cpu")) as _held:
            with ring.checkout(torch.device("cpu")) as overflow:
                overflow.reserve(8, 0)
                buf = overflow.alloc_bt_1d(4)
                buf.fill_(1)
                overflow.submitted = True
    assert len(ring._retired_oneshot_slots) == 1
    assert ring._retired_oneshot_slots[0].bt is not None
    assert ring.allocated_bytes() > 0

    # Still retained while event is in-flight, pruned once event completes.
    with ring.checkout(torch.device("cpu")):
        pass
    assert len(ring._retired_oneshot_slots) == 1
    oneshot_ev.ready = True
    with ring.checkout(torch.device("cpu")):
        pass
    assert ring._retired_oneshot_slots == []

    # (4) Production byte-preservation fallback (when _dsa_tables_byte_preserving is unset).
    prod_pool = _DummyPool()
    prod_md = _make_metadata(cm, prod_pool, max_num_sequences=4, max_cols=8)
    delattr(prod_md, "_dsa_tables_byte_preserving")
    bt_s = prod_md.block_table.untyped_storage()
    ix_s = prod_md.indexer_k_cache_block_offsets.untyped_storage()
    bt_key = (int(bt_s.data_ptr()), int(bt_s.nbytes()))
    ix_key = (int(ix_s.data_ptr()), int(ix_s.nbytes()))

    bt_t = prod_md.block_table
    ix_t = prod_md.indexer_k_cache_block_offsets
    with patch.object(dsa_metadata, "_has_active_or_registered_sleep_pools", return_value=False):
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=True)[2] is False
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=False)[2] is True
    with patch.object(dsa_metadata, "_has_active_or_registered_sleep_pools", return_value=True):
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=True)[2] is False
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=False)[2] is False
        prod_pool._dsa_preserving_storages = {bt_key, ix_key}
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=True)[2] is True
        assert prod_md._resolve_table_backing(bt_t, ix_t, for_incremental=False)[2] is True


def test_shallow_clone_isolation_weakref_mirror_bounded_tail_and_exact_cap():
    cm = _DummyCacheManager(max_requests=32, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [5, 6])
    cm.set_request_blocks(2, 1, [7, 8])

    # (1) Exact shadow cap matches dev_rows (no 64-row minimum floor for small graphs).
    pool_small = _DummyPool()
    md_small = _make_metadata(cm, pool_small, max_num_sequences=4, max_cols=8)
    _set_batch(md_small, [1], [64], [1])
    md_small.prepare_for_indexer_k_cache()
    sh_small = next(iter(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS.values()))
    assert sh_small["cap"] == 4
    assert isinstance(sh_small["last_host_ix_ref"], weakref.ref)

    # (2) Weakref host mirror identity detects replaced host_indexer_k_cache_block_offsets
    # without another device upload even if the old tensor is collected first.
    old_host_ix = md_small.host_indexer_k_cache_block_offsets
    md_small.host_indexer_k_cache_block_offsets = torch.zeros_like(old_host_ix)
    del old_host_ix
    gc.collect()
    assert sh_small["last_host_ix_ref"]() is None
    issued: list[object] = []
    real_copy = device_copy.copy

    def _spy(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            issued.append(site)
        return real_copy(site, dst, src, **kwargs)

    with patch.object(device_copy, "copy", side_effect=_spy):
        md_small.prepare_for_indexer_k_cache()
    assert issued == []
    assert md_small.host_indexer_k_cache_block_offsets[0, :2].tolist() == [10, 12]

    # (3) Shallow clone (create_cuda_graph_metadata pattern) isolates local DSA state from parent.
    parent = _make_metadata(cm, None, max_num_sequences=4, max_cols=8)
    _set_batch(parent, [1], [64], [1])
    parent.prepare_for_indexer_k_cache()
    parent_state = parent._get_copy_state(create=True)
    parent_rings = parent._dsa_staging_rings
    assert parent_state is not None and parent_rings

    clone = copy.copy(parent)
    clone.forget_copy_records()
    assert parent._get_copy_state(create=False) is parent_state
    assert parent._dsa_staging_rings is parent_rings and len(parent_rings) == 1

    clone.block_table = torch.full((4, 8), -1, dtype=torch.int32)
    clone.indexer_k_cache_block_offsets = torch.zeros((4, 8), dtype=torch.int32)
    clone.host_indexer_k_cache_block_offsets = torch.zeros((4, 8), dtype=torch.int32)
    _set_batch(clone, [2], [64], [1])
    clone.prepare_for_indexer_k_cache()
    assert clone._dsa_staging_rings is not parent_rings
    assert clone.block_table[0, :2].tolist() == [7, 8]
    assert parent.block_table[0, :2].tolist() == [5, 6]

    # (4) Bounded host tail clear skips untouched inactive rows on graph-key switches,
    # while fallback marks local extent unknown so the next incremental call clears full tail.
    pool_big = _DummyPool()
    md_big = _make_metadata(cm, pool_big, max_num_sequences=32, max_cols=8)
    md_other = _make_metadata(
        cm,
        pool_big,
        max_num_sequences=32,
        max_cols=8,
        block_table=md_big.block_table,
        indexer_offsets=md_big.indexer_k_cache_block_offsets,
    )
    _set_batch(md_big, [1, 2], [64, 64], [1, 1])
    _set_batch(md_other, [1, 2], [64, 64], [1, 1])
    md_big.prepare_for_indexer_k_cache()
    assert md_big._dsa_host_ix_populated_rows == 2

    # Switch to md_other and back to md_big: sentinel in never-populated row 10 stays untouched.
    md_big.host_indexer_k_cache_block_offsets[10, 0] = 777
    md_other.prepare_for_indexer_k_cache()
    md_big.prepare_for_indexer_k_cache()
    assert int(md_big.host_indexer_k_cache_block_offsets[10, 0].item()) == 777
    assert md_big.host_indexer_k_cache_block_offsets[0, :2].tolist() == [10, 12]

    # Fallback marks extent unknown, so the next incremental call clears the full inactive tail.
    md_big._update_indexer_k_cache_block_offsets()
    assert md_big._dsa_host_ix_populated_rows is None
    md_big.prepare_for_indexer_k_cache()
    assert int(md_big.host_indexer_k_cache_block_offsets[10, 0].item()) == 0
    assert md_big._dsa_host_ix_populated_rows == 2


def test_writer_retirement_shadow_eviction_double_failure_draft_mirror_and_local_ring():
    cm = _DummyCacheManager(max_requests=32, max_cols=8, tokens_per_block=64, page_scale=2)
    cm.set_request_blocks(1, 0, [5, 6])
    cm.set_request_blocks(2, 1, [7, 8])

    # (1) Private tables never enqueue writer retirement records; registered owners are one-shot.
    priv_pool = Buffers()
    priv_md = _make_metadata(cm, priv_pool, max_num_sequences=4, max_cols=8)
    _set_batch(priv_md, [1], [64], [1])
    for _ in range(32):
        priv_md._record_table_storage(
            priv_pool, priv_md.block_table, byte_preserving=True, private=True
        )
        priv_md._record_table_storage(
            priv_pool, priv_md.indexer_k_cache_block_offsets, byte_preserving=True, private=True
        )
        priv_md.prepare_for_indexer_k_cache()
        priv_md.forget_copy_records()
        priv_pool.clear_all()
    assert len(DSAtrtllmAttentionMetadata._PENDING_WRITER_OWNER_RETIREMENTS) == 0
    assert DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY == {}

    # (2) Sleep-capable non-private pool attaches release hook on first writer, cleans up on
    # clear_all(), retains in-flight events across clear/dead-owner/narrowing, and preserves
    # aliased or newer registrations at the same storage address.
    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle
            self.waited: list[object] = []

        def wait_event(self, ev: object) -> None:
            self.waited.append(ev)

    sleep_pool = Buffers()
    other_pool = Buffers()
    events_created: list[_FakeEvent] = []
    stream_a = _FakeStream(11)
    stream_b = _FakeStream(22)
    cur_stream = [stream_a]

    def _new_ev():
        ev = _FakeEvent(ready_on_query=False)
        events_created.append(ev)
        return ev

    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _s: True)),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.cuda, "current_stream", side_effect=lambda _d=None: cur_stream[0]),
        patch.object(torch.cuda, "Event", side_effect=_new_ev),
    ):
        for _ in range(8):
            bt_i = torch.full((4, 8), -1, dtype=torch.int32)
            ix_i = torch.zeros((4, 8), dtype=torch.int32)
            DSAtrtllmAttentionMetadata._record_writer_access(sleep_pool, bt_i, ix_i)
            events_created[-1].ready = True
            sleep_pool.clear_all()
            sleep_pool.clear_all()  # one-shot: duplicate clear queues nothing
        # Drain via a lookup on a disjoint tensor: all 8 cleared registrations are gone.
        probe_bt = torch.full((2, 4), -1, dtype=torch.int32)
        probe_ix = torch.zeros((2, 4), dtype=torch.int32)
        assert not DSAtrtllmAttentionMetadata._has_other_writer_overlap(
            other_pool, probe_bt, probe_ix
        )
        assert DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY == {}

        # Narrowing 4-row -> 1-row while 4-row event is in-flight keeps rows 1..3 covered,
        # and retiring sleep_pool neither drops its in-flight event nor drops other_pool's event.
        shared_bt = torch.full((4, 8), -1, dtype=torch.int32)
        shared_ix = torch.zeros((4, 8), dtype=torch.int32)
        DSAtrtllmAttentionMetadata._record_writer_access(sleep_pool, shared_bt, shared_ix)
        DSAtrtllmAttentionMetadata._record_writer_access(sleep_pool, shared_bt[:1], shared_ix[:1])
        ev_narrow = events_created[-1]
        assert DSAtrtllmAttentionMetadata._has_other_writer_overlap(
            other_pool, shared_bt[2:4], shared_ix[2:4]
        )
        DSAtrtllmAttentionMetadata._record_writer_access(other_pool, shared_bt, shared_ix)
        ev_other = events_created[-1]
        sleep_pool.clear_all()  # queues sleep_pool retirement only; must not delete ev_other
        cur_stream[0] = stream_b
        # Even after sleep_pool clears, in-flight ev_narrow and live ev_other are both waited on.
        assert DSAtrtllmAttentionMetadata._order_and_invalidate_overlapping_writers(
            _DummyPool(), shared_bt[2:4], shared_ix[2:4], has_overlap=False
        )
        assert ev_narrow in stream_b.waited and ev_other in stream_b.waited
        # Once ev_narrow completes, retired sleep_pool entry is pruned while other_pool stays.
        ev_narrow.ready = True
        assert DSAtrtllmAttentionMetadata._has_other_writer_overlap(
            _DummyPool(), shared_bt, shared_ix
        )
        bt_ptr = int(shared_bt.untyped_storage().data_ptr())
        assert id(sleep_pool) not in DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY[bt_ptr]
        assert id(other_pool) in DSAtrtllmAttentionMetadata._STORAGE_WRITER_REGISTRY[bt_ptr]

    # (3) Disjoint 65th-owner eviction between classification and completion keeps live IDs
    # and delayed publication strictly enforces _MAX_GLOBAL_SHADOWS.
    evict_pool = _DummyPool()
    evict_md = _make_metadata(cm, evict_pool, max_num_sequences=4, max_cols=8)
    _set_batch(evict_md, [1], [64], [1])
    evict_md.prepare_for_indexer_k_cache()
    assert evict_md.block_table[0, :2].tolist() == [5, 6]
    assert evict_md.indexer_k_cache_block_offsets[0, :2].tolist() == [10, 12]

    orig_barrier = device_copy.barrier
    filler_refs: list[tuple[object, torch.Tensor, torch.Tensor]] = []

    def _evict_during_prepare(*args, **kwargs):
        for _ in range(DSAtrtllmAttentionMetadata._MAX_GLOBAL_SHADOWS):
            p = _DummyPool()
            bt_f = torch.full((2, 4), -1, dtype=torch.int32)
            ix_f = torch.zeros((2, 4), dtype=torch.int32)
            filler_refs.append((p, bt_f, ix_f))
            DSAtrtllmAttentionMetadata._get_or_create_ix_bt_shadow(
                cm, p, bt_f, ix_f, 2, num_blocks_total=1000, page_scale=2
            )
        return orig_barrier(*args, **kwargs)

    with (
        patch.object(device_copy, "is_open", return_value=True),
        patch.object(device_copy, "barrier", side_effect=_evict_during_prepare),
    ):
        evict_md.prepare_for_indexer_k_cache()
    assert evict_md.block_table[0, :2].tolist() == [5, 6]
    assert evict_md.indexer_k_cache_block_offsets[0, :2].tolist() == [10, 12]
    assert (
        len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS)
        <= DSAtrtllmAttentionMetadata._MAX_GLOBAL_SHADOWS
    )
    # Next prepare publishes cleanly without exceeding the 64-entry cap.
    evict_md.prepare_for_indexer_k_cache()
    assert (
        len(DSAtrtllmAttentionMetadata._GLOBAL_IX_BT_SHADOWS)
        == DSAtrtllmAttentionMetadata._MAX_GLOBAL_SHADOWS
    )

    # (4) Double failure (primary upload + writer event record) preserves original exception
    # and invalidates shadow so the retry rebuilds both tables completely.
    fail_pool = _DummyPool()
    fail_md = _make_metadata(cm, fail_pool, max_num_sequences=4, max_cols=8)
    _set_batch(fail_md, [1], [64], [1])
    fail_md.prepare_for_indexer_k_cache()
    cm.set_request_blocks(1, 0, [15, 16])
    real_h2d = dsa_metadata._async_h2d_copy

    def _fail_primary(dst, src, **kwargs):
        if kwargs.get("site") is CopySite.DSA_BLOCK_TABLE:
            raise RuntimeError("primary upload boom")
        return real_h2d(dst, src, **kwargs)

    with (
        patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_fail_primary),
        patch.object(
            DSAtrtllmAttentionMetadata,
            "_record_writer_access",
            side_effect=RuntimeError("event record boom"),
        ),
        pytest.raises(RuntimeError, match="primary upload boom"),
    ):
        fail_md.prepare_for_indexer_k_cache()
    fail_md.prepare_for_indexer_k_cache()
    assert fail_md.block_table[0, :2].tolist() == [15, 16]
    assert fail_md.indexer_k_cache_block_offsets[0, :2].tolist() == [30, 32]

    # (5) Native draft host-tensor swap preserves target host_ix extent when disjoint from all
    # three draft host outputs, and invalidates before writing when any output aliases it.
    cm.set_request_blocks(1, 0, [5, 6])
    draft_pool = _DummyPool()
    target_md = _make_metadata(cm, draft_pool, max_num_sequences=16, max_cols=8)
    _set_batch(target_md, [1], [64], [1])
    target_md.prepare_for_indexer_k_cache()
    assert target_md._dsa_host_ix_populated_rows == 1
    target_host_ix = target_md.host_indexer_k_cache_block_offsets
    target_host_ix[10, 0] = 555

    # Disjoint draft swap: target extent stays 1, untouched row 10 is not rewritten,
    # and clean target prepare issues zero device writes.
    target_md.host_indexer_k_cache_block_offsets = torch.zeros_like(target_host_ix)
    target_md.host_slot_mapping_fp8 = torch.zeros(16, dtype=torch.int64)
    target_md.host_slot_mapping_scale = torch.zeros(16, dtype=torch.int64)
    target_md._snapshot_draft_host_copies = True
    target_md._mark_local_host_ix_extent_unknown(
        written_tensors=(
            target_md.host_indexer_k_cache_block_offsets,
            target_md.host_slot_mapping_fp8,
            target_md.host_slot_mapping_scale,
        )
    )
    target_md._update_indexer_k_cache_block_offsets()
    target_md._snapshot_draft_host_copies = False
    target_md.host_indexer_k_cache_block_offsets = target_host_ix
    assert target_md._dsa_host_ix_populated_rows == 1
    draft_dev_copies: list[object] = []
    real_dc_copy = device_copy.copy

    def _spy_dc(site, dst, src, **kwargs):
        if not kwargs.get("unchanged", False):
            draft_dev_copies.append(site)
        return real_dc_copy(site, dst, src, **kwargs)

    with patch.object(device_copy, "copy", side_effect=_spy_dc):
        target_md.prepare_for_indexer_k_cache()
    assert int(target_host_ix[10, 0].item()) == 555
    assert (
        len(draft_dev_copies) == 2
    )  # rebuilds device tables only because fallback invalidated shadow
    draft_dev_copies.clear()
    # Second clean target prepare after a disjoint swap where draft targets separate device tables:
    target_dev_bt = target_md.block_table
    target_dev_ix = target_md.indexer_k_cache_block_offsets
    target_md.block_table = torch.full_like(target_dev_bt, -1)
    target_md.indexer_k_cache_block_offsets = torch.zeros_like(target_dev_ix)
    target_md.host_indexer_k_cache_block_offsets = torch.zeros_like(target_host_ix)
    target_md._snapshot_draft_host_copies = True
    target_md._mark_local_host_ix_extent_unknown(
        written_tensors=(
            target_md.host_indexer_k_cache_block_offsets,
            target_md.host_slot_mapping_fp8,
            target_md.host_slot_mapping_scale,
        )
    )
    target_md._update_indexer_k_cache_block_offsets()
    target_md._snapshot_draft_host_copies = False
    target_md.block_table = target_dev_bt
    target_md.indexer_k_cache_block_offsets = target_dev_ix
    target_md.host_indexer_k_cache_block_offsets = target_host_ix
    target_host_ix[10, 0] = 555
    with patch.object(device_copy, "copy", side_effect=_spy_dc):
        target_md.prepare_for_indexer_k_cache()
    assert draft_dev_copies == []
    assert int(target_host_ix[10, 0].item()) == 555

    # Aliased draft slot output (shares storage with target_host_ix): invalidates before writing
    # and rebuilds the host mirror without issuing extra device writes.
    aliased_fp8 = target_host_ix.view(-1)[:8]
    target_md._mark_local_host_ix_extent_unknown(
        written_tensors=(torch.zeros_like(target_host_ix), aliased_fp8, torch.zeros(8))
    )
    assert target_md._dsa_host_ix_populated_rows is None
    with patch.object(device_copy, "copy", side_effect=_spy_dc):
        target_md.prepare_for_indexer_k_cache()
    assert draft_dev_copies == []
    assert int(target_host_ix[10, 0].item()) == 0

    # (6) Metadata-owned staging ring (table_owner is self) disables raw cudaMemcpy2DAsync on
    # both incremental bulk operands and full primary upload so PyTorch tracks source lifetimes.
    local_md = _make_metadata(cm, None, max_num_sequences=4, max_cols=8)
    _set_batch(local_md, [1, 2], [64, 64], [1, 1])
    rt2d_flags: list[tuple[object, object]] = []

    def _spy_rt2d(dst, src, **kwargs):
        rt2d_flags.append((kwargs.get("site"), kwargs.get("use_runtime_2d")))
        return real_h2d(dst, src, **kwargs)

    with (
        patch.object(dsa_metadata, "_async_h2d_copy", side_effect=_spy_rt2d),
        patch.object(
            dsa_metadata,
            "_cuda_memcpy_2d_h2d_async",
            side_effect=AssertionError("metadata-owned ring must not call cudaMemcpy2DAsync"),
        ),
        patch.object(DSAtrtllmAttentionMetadata, "_BULK_DIRTY_ROWS_THRESHOLD", 1),
    ):
        local_md.prepare_for_indexer_k_cache()
        with patch.object(DSAtrtllmAttentionMetadata, "_use_incremental_ix_bt_shadow", False):
            local_md.prepare_for_indexer_k_cache()
    assert len(rt2d_flags) == 3
    assert all(flag is False for _, flag in rt2d_flags)
