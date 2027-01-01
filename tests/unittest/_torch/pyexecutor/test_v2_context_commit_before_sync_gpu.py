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
"""GPU correctness tests for V2 context KV commit before step synchronization.

Exercises real ``KVCacheManagerV2`` pools, CUDA streams, ``torch.cuda.Event``,
and ``SamplerEvent`` to verify prefix-reuse KV integrity, chunked prefill,
sliding-window reclamation, and input-copy fencing before host page-table updates.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import SamplerEvent
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType, LlmRequestType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")

_TOKENS_PER_BLOCK = 4
_MAX_SEQ_LEN = 16


def _build_v2_manager(*, enable_block_reuse: bool = True) -> KVCacheManagerV2:
    """Build a small two-pool V2 manager (one full-attention layer, one SWA layer)."""
    torch.cuda.init()
    return KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            max_gpu_total_bytes=16 << 20,
            max_attention_window=[_MAX_SEQ_LEN, _TOKENS_PER_BLOCK],
        ),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        enable_stats=False,
    )


def _make_request(
    request_id: int, prompt: list[int], *, chunk_size: int | None = None
) -> LlmRequest:
    req = LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=prompt,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=None,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    )
    if chunk_size is not None:
        req.context_chunk_size = chunk_size
    return req


def _make_executor_for_v2_commit(manager: KVCacheManagerV2) -> PyExecutor:
    ex = object.__new__(PyExecutor)
    ex.kv_cache_manager = manager
    ex.draft_kv_cache_manager = None
    ex.enable_joint_kv_cache_reuse = False
    ex.resource_manager = SimpleNamespace(get_resource_manager=lambda _key: None)
    return ex


def _allocated_pages(manager: KVCacheManagerV2, request_id: int, layer_idx: int) -> list[int]:
    pages = manager.get_batch_cache_indices([request_id], layer_idx=layer_idx)[0]
    return [int(p) for p in pages if int(p) != BAD_PAGE_INDEX]


def test_v2_context_commit_before_sampler_sync_preserves_prefix_reuse_and_swa_integrity() -> None:
    """Committing V2 context KV before SamplerEvent.synchronize() keeps KV bytes intact.

    1. Runs chunked prefill for request 1 (two 4-token chunks = 2 blocks) across a
       full-attention layer and a 4-token SWA layer.
    2. Writes distinct GPU sentinel values on the current CUDA stream, records a real
       input-copy event and a real SamplerEvent, fences input-copy, and invokes
       PyExecutor._update_v2_context_resources() BEFORE SamplerEvent.synchronize().
    3. Frees request 1, allocates a competing request 2 with a different prompt, and
       then schedules request 3 with request 1's exact prompt.
    4. Verifies prefix reuse hits on the full-attention layer, exact bitwise KV
       sentinel integrity on GPU, and SWA window reclamation across chunks.
    """
    manager = _build_v2_manager(enable_block_reuse=True)
    try:
        ex = _make_executor_for_v2_commit(manager)
        prompt_a = [10, 11, 12, 13, 14, 15, 16, 17]
        prompt_b = [90, 91, 92, 93, 94, 95, 96, 97]

        req1 = _make_request(1, prompt_a, chunk_size=_TOKENS_PER_BLOCK)
        expected_block_values: dict[int, float] = {}

        for chunk_idx in range(2):
            batch = ScheduledRequests()
            if chunk_idx == 0:
                batch.context_requests_chunking.append(req1)
            else:
                batch.context_requests_last_chunk.append(req1)
            assert manager.prepare_context(req1)
            # Re-apply the chunk budget after prepare_context settles the cursor.
            req1.context_chunk_size = _TOKENS_PER_BLOCK
            assert manager.resize_context(req1, req1.context_chunk_size)
            manager.prepare_resources(batch)

            # Simulate async GPU input copy + attention KV writes on current CUDA stream.
            input_copy_event = torch.cuda.Event()
            input_copy_event.record()
            kv_full = manager.get_buffers(layer_idx=0)
            assert kv_full is not None
            pages_full = _allocated_pages(manager, 1, layer_idx=0)
            assert len(pages_full) == chunk_idx + 1
            page_id = pages_full[chunk_idx]
            sentinel = float(3.25 + chunk_idx * 4.5)
            kv_full[page_id].fill_(sentinel)
            expected_block_values[chunk_idx] = sentinel

            sampler_cuda_event = torch.cuda.Event()
            sampler_cuda_event.record()
            sampler_event = SamplerEvent(cuda_event=sampler_cuda_event)

            # Production non-overlap order: fence input copy, advance chunk, commit V2
            # context resources BEFORE synchronizing SamplerEvent.
            input_copy_event.synchronize()
            req1.move_to_next_context_chunk()
            PyExecutor._update_v2_context_resources(ex, batch)
            assert (
                manager.kv_cache_map[1].num_committed_tokens == (chunk_idx + 1) * _TOKENS_PER_BLOCK
            )

            # SWA layer (window=4 tokens = 1 block) must keep only the active window after chunk 2.
            if chunk_idx == 1:
                swa_pages = _allocated_pages(manager, 1, layer_idx=1)
                assert len(swa_pages) <= 2

            # SamplerEvent query-first synchronize is idempotent and completes cleanly.
            sampler_event.synchronize()
            assert sampler_cuda_event.query() is True
            sampler_event.synchronize()

        manager.free_resources(req1)

        # Competing request with distinct tokens allocates without corrupting cached blocks.
        req2 = _make_request(2, prompt_b)
        batch2 = ScheduledRequests()
        batch2.context_requests_last_chunk.append(req2)
        assert manager.prepare_context(req2)
        assert manager.resize_context(req2, req2.context_chunk_size)
        manager.prepare_resources(batch2)
        kv_full = manager.get_buffers(layer_idx=0)
        assert kv_full is not None
        for p in _allocated_pages(manager, 2, layer_idx=0):
            kv_full[p].fill_(-7.0)
        req2.move_to_next_context_chunk()
        PyExecutor._update_v2_context_resources(ex, batch2)
        torch.cuda.synchronize()

        # Request 3 extends prompt_a by one token so both full blocks committed by
        # request 1 hit prefix reuse with exact bitwise sentinel values preserved.
        req3 = _make_request(3, [*prompt_a, 18])
        batch3 = ScheduledRequests()
        batch3.context_requests_last_chunk.append(req3)
        assert manager.prepare_context(req3)
        assert req3.context_current_position == len(prompt_a)
        assert manager.resize_context(req3, req3.context_chunk_size)
        manager.prepare_resources(batch3)
        torch.cuda.synchronize()

        reused_pages = _allocated_pages(manager, 3, layer_idx=0)
        assert len(reused_pages) >= 2
        for chunk_idx, page_id in enumerate(reused_pages[:2]):
            expected = torch.full_like(kv_full[page_id], expected_block_values[chunk_idx])
            assert torch.equal(kv_full[page_id], expected), (chunk_idx, page_id)

        manager.free_resources(req2)
        manager.free_resources(req3)
    finally:
        manager.shutdown()


class _StreamGate:
    """Hold a CUDA stream on a pinned host flag until released, with a protective timeout."""

    def __init__(self, stream_handle: int, watchdog_seconds: float = 30.0) -> None:
        from cuda.bindings import driver

        self._flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self._stream_handle = stream_handle
        self.tripped = False
        (error,) = driver.cuStreamWaitValue32(
            driver.CUstream(stream_handle),
            driver.CUdeviceptr(self._flag.data_ptr()),
            1,
            driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
        )
        if error == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
            pytest.skip("this device cannot hold a stream on a host flag")
        assert error == driver.CUresult.CUDA_SUCCESS, error
        self._watchdog = threading.Timer(watchdog_seconds, self._on_timeout)
        self._watchdog.start()

    def _on_timeout(self) -> None:
        self.tripped = True
        self._flag.numpy()[0] = 1

    def release(self) -> None:
        self._flag.numpy()[0] = 1
        self._watchdog.cancel()

    def close(self) -> None:
        from cuda.bindings import driver

        self.release()
        self._watchdog.join()
        # Keep the host flag alive until the GPU passes the stream wait.
        (error,) = driver.cuStreamSynchronize(driver.CUstream(self._stream_handle))
        assert error == driver.CUresult.CUDA_SUCCESS, error
        assert not self.tripped, "stream gate watchdog expired before release"


def test_v2_context_commit_with_unfinished_gpu_writer_and_multi_chunk_swa_reclamation() -> None:
    """Verify commit safety with a gated GPU writer and SWA physical slot reuse.

    1. Hold request 1's GPU KV write behind a CUDA stream gate.
       Run ``_update_v2_context_resources`` and allocate a competing request on a
       second stream while ``sampler_cuda_event.query()`` stays ``False``.
    2. Release the gate, synchronize, and free request 1.
       Verify prefix-reuse request 3 recovers the exact sentinel page and bytes.
    3. Run five 32-token chunks on a 32-token SWA layer while chunk 0's GPU write
       stays gated on the manager's execution stream. Force allocator pressure
       on the reclaimed SWA slot and verify no late-write corruption occurs.
    """
    torch.cuda.init()
    exec_stream = torch.cuda.Stream()
    competing_stream = torch.cuda.Stream()
    # Use 512 KiB pages (32 heads x 128 dim x 32 tokens x fp16 x 2) with no host
    # offload tier so 4 MiB holds 8 pages total. Without SWA reclamation, five
    # chunks across both layers need 10 pages and exceed the 8-page pool.
    block_tokens = 32
    manager = KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=True,
            host_cache_size=0,
            max_gpu_total_bytes=4 << 20,
            max_util_for_resume=1.0,
            max_attention_window=[160, block_tokens],
        ),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=32,
        head_dim=128,
        tokens_per_block=block_tokens,
        max_seq_len=160,
        max_batch_size=8,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        enable_stats=False,
        execution_stream=exec_stream,
    )
    try:
        ex = _make_executor_for_v2_commit(manager)
        prompt_a = list(range(200, 200 + block_tokens))
        prompt_b = list(range(300, 300 + block_tokens))

        req1 = _make_request(11, prompt_a, chunk_size=block_tokens)
        batch1 = ScheduledRequests()
        batch1.context_requests_last_chunk.append(req1)
        assert batch1.all_requests() == [req1]
        assert manager.prepare_context(req1)
        req1.context_chunk_size = block_tokens
        assert manager.resize_context(req1, req1.context_chunk_size)
        manager.prepare_resources(batch1)

        kv_full = manager.get_buffers(layer_idx=0)
        kv_swa = manager.get_buffers(layer_idx=1)
        assert kv_full is not None
        assert kv_swa is not None
        req1_pages = _allocated_pages(manager, 11, layer_idx=0)
        assert len(req1_pages) == 1
        page_id = req1_pages[0]

        pinned_src = torch.arange(16, dtype=torch.int32, pin_memory=True)
        device_dst = torch.empty(16, dtype=torch.int32, device="cuda")
        input_copy_event = torch.cuda.Event()
        sampler_cuda_event = torch.cuda.Event()
        sentinel = 6.75

        with torch.cuda.stream(exec_stream):
            device_dst.copy_(pinned_src, non_blocking=True)
            input_copy_event.record(exec_stream)
        input_copy_event.synchronize()

        # Load and initialize the float16 fill_ kernel before holding exec_stream.
        # A cold fill_ under a held stream stalls host module loading or other streams.
        with torch.cuda.stream(exec_stream):
            kv_full[page_id].fill_(0.0)
        exec_stream.synchronize()

        writer_gate = _StreamGate(exec_stream.cuda_stream)
        try:
            with torch.cuda.stream(exec_stream):
                kv_full[page_id].fill_(sentinel)
                sampler_cuda_event.record(exec_stream)

            sampler_event = SamplerEvent(cuda_event=sampler_cuda_event)
            assert sampler_cuda_event.query() is False

            req1.move_to_next_context_chunk()
            PyExecutor._update_v2_context_resources(ex, batch1)
            assert manager.kv_cache_map[11].num_committed_tokens == block_tokens
            assert sampler_cuda_event.query() is False, (
                "GPU KV writer completed prematurely before commit finished"
            )

            # Competing allocation and independent-stream write before writer completes
            # must never steal or overwrite request 1's active page.
            req2 = _make_request(12, prompt_b)
            batch2 = ScheduledRequests()
            batch2.context_requests_last_chunk.append(req2)
            assert manager.prepare_context(req2)
            assert manager.resize_context(req2, req2.context_chunk_size)
            manager.prepare_resources(batch2)
            req2_pages = _allocated_pages(manager, 12, layer_idx=0)
            assert page_id not in req2_pages
            with torch.cuda.stream(competing_stream):
                for p in req2_pages:
                    kv_full[p].fill_(-9.5)
            competing_stream.synchronize()
            assert sampler_cuda_event.query() is False, (
                "GPU KV writer completed before competing allocation and write finished"
            )
            writer_gate.release()
            sampler_event.synchronize()
            assert sampler_cuda_event.query() is True
        finally:
            writer_gate.close()

        manager.free_resources(req1)

        # Prefix-reuse request must reclaim the exact committed page with intact KV bytes.
        req3 = _make_request(13, [*prompt_a, 299])
        batch3 = ScheduledRequests()
        batch3.context_requests_last_chunk.append(req3)
        assert manager.prepare_context(req3)
        assert req3.context_current_position == len(prompt_a)
        assert manager.resize_context(req3, req3.context_chunk_size)
        manager.prepare_resources(batch3)
        torch.cuda.synchronize()
        reused_pages = _allocated_pages(manager, 13, layer_idx=0)
        assert reused_pages[0] == page_id
        assert torch.equal(kv_full[page_id], torch.full_like(kv_full[page_id], sentinel))
        manager.free_resources(req2)
        manager.free_resources(req3)

        # Multi-chunk SWA reclamation under an active writer on exec_stream.
        # Hold chunk 0's GPU write while committing chunks 0..4 across a one-block SWA window.
        # With an 8-page pool across both layers, 5 chunks must physically reuse swa_p0.
        same_physical_pool = kv_full.data_ptr() == kv_swa.data_ptr()
        long_prompt = list(range(500, 500 + 5 * block_tokens))
        req_swa = _make_request(14, long_prompt, chunk_size=block_tokens)
        swa_done_event = torch.cuda.Event()
        swa_gate = _StreamGate(exec_stream.cuda_stream)
        competing_reqs: list[LlmRequest] = []
        reused_swa_p0 = False
        new_owner_id: int | None = None
        req_swa_freed = False
        new_owner_sentinel = -7.25
        try:
            swa_p0 = -1
            for chunk_idx in range(5):
                batch_swa = ScheduledRequests()
                if chunk_idx < 4:
                    batch_swa.context_requests_chunking.append(req_swa)
                else:
                    batch_swa.context_requests_last_chunk.append(req_swa)
                assert manager.prepare_context(req_swa)
                req_swa.context_chunk_size = block_tokens
                assert manager.resize_context(req_swa, req_swa.context_chunk_size)
                manager.prepare_resources(batch_swa)
                raw_swa_indices = [
                    int(p) for p in manager.get_batch_cache_indices([14], layer_idx=1)[0]
                ]
                raw_full_indices = [
                    int(p) for p in manager.get_batch_cache_indices([14], layer_idx=0)[0]
                ]
                if chunk_idx == 0:
                    swa_p0 = raw_swa_indices[0]
                    assert swa_p0 != BAD_PAGE_INDEX
                    with torch.cuda.stream(exec_stream):
                        kv_swa[swa_p0].fill_(3.25)
                        swa_done_event.record(exec_stream)
                    assert swa_done_event.query() is False
                elif (
                    not reused_swa_p0
                    and chunk_idx >= 2
                    and raw_swa_indices[0] == BAD_PAGE_INDEX
                    and (
                        swa_p0 in raw_swa_indices[1:]
                        or (same_physical_pool and swa_p0 in raw_full_indices)
                    )
                ):
                    reused_swa_p0 = True
                    new_owner_id = 14
                    with torch.cuda.stream(exec_stream):
                        kv_swa[swa_p0].fill_(new_owner_sentinel)
                req_swa.move_to_next_context_chunk()
                PyExecutor._update_v2_context_resources(ex, batch_swa)
                assert (
                    manager.kv_cache_map[14].num_committed_tokens == (chunk_idx + 1) * block_tokens
                )
            assert swa_done_event.query() is False
            full_pages_after_5 = _allocated_pages(manager, 14, layer_idx=0)
            swa_pages_after_5 = _allocated_pages(manager, 14, layer_idx=1)
            assert len(full_pages_after_5) == 5
            assert len(swa_pages_after_5) <= 2, (
                f"SWA layer failed to reclaim old pages across 5 chunks: {swa_pages_after_5}"
            )

            # Force allocator pressure while chunk 0's writer remains gated.
            if not reused_swa_p0:
                manager.free_resources(req_swa)
                req_swa_freed = True
                total_swa_pages = int(kv_swa.shape[0])
                for idx in range(total_swa_pages + 2):
                    comp_id = 100 + idx
                    comp_req = _make_request(
                        comp_id,
                        [1000 + idx * block_tokens + j for j in range(block_tokens)],
                        chunk_size=block_tokens,
                    )
                    if not manager.prepare_context(comp_req):
                        break
                    comp_req.context_chunk_size = block_tokens
                    if not manager.resize_context(comp_req, comp_req.context_chunk_size):
                        manager.free_resources(comp_req)
                        break
                    comp_batch = ScheduledRequests()
                    comp_batch.context_requests_last_chunk.append(comp_req)
                    manager.prepare_resources(comp_batch)
                    competing_reqs.append(comp_req)
                    comp_swa_pages = _allocated_pages(manager, comp_id, layer_idx=1)
                    comp_full_pages = (
                        _allocated_pages(manager, comp_id, layer_idx=0)
                        if same_physical_pool
                        else []
                    )
                    if swa_p0 in comp_swa_pages or swa_p0 in comp_full_pages:
                        reused_swa_p0 = True
                        new_owner_id = comp_id
                        with torch.cuda.stream(exec_stream):
                            kv_swa[swa_p0].fill_(new_owner_sentinel)
                        break
            else:
                req_swa_freed = False

            assert reused_swa_p0 is True, (
                f"Allocator did not physically reuse swa_p0={swa_p0} under pool pressure "
                f"(swa_slots={int(kv_swa.shape[0])}, full_slots={int(kv_full.shape[0])})"
            )
            assert new_owner_id is not None
            assert manager.kv_cache_map[new_owner_id].cuda_stream == exec_stream.cuda_stream
            assert swa_done_event.query() is False
            swa_gate.release()
            exec_stream.synchronize()
            assert swa_done_event.query() is True
            assert torch.equal(kv_swa[swa_p0], torch.full_like(kv_swa[swa_p0], new_owner_sentinel))
        finally:
            swa_gate.close()
        for comp_req in competing_reqs:
            manager.free_resources(comp_req)
        if not req_swa_freed:
            manager.free_resources(req_swa)
    finally:
        manager.shutdown()
