# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context worker allocates into the pages of finished requests whose KV closes are deferred.

A send settles while the next forward runs; with deferred context-only closes, its pages come back
only when the pass reaps the send and runs the close, which the late context schedule does before
it schedules. A close still pending when an allocation fails runs then. Real cache manager,
scheduler, coordinator and transfer manager, with the contract fake transceiver. These tests
allocate device memory pools.
"""

import gc
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import Mock

import pytest
import torch
from fake_executor_effects import FakeExecutorEffects, FakeRequestRegistry
from fake_kv_cache_transceiver import FakeKvCacheTransceiver

import tensorrt_llm.bindings
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

TOKENS_PER_BLOCK = 32
MAX_SEQ_LEN = 2048
PROMPT = 1024


@contextmanager
def context_worker_manager() -> Iterator[KVCacheManagerV2]:
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    manager = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(max_tokens=MAX_SEQ_LEN, enable_block_reuse=True),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF,
        vocab_size=32000,
    )
    # As on a context worker that defers context-only closes past the next launch.
    manager.enable_deferred_close(True, include_context_only=True)
    try:
        yield manager
    finally:
        manager.shutdown()
        del manager
        gc.collect()
        torch.cuda.empty_cache()


class _FreeingEffects(FakeExecutorEffects):
    """Terminations release the request's KV cache, as the executor's do."""

    def __init__(self, manager: KVCacheManagerV2) -> None:
        super().__init__()
        self.manager = manager

    def terminate_request(self, request: LlmRequest) -> None:
        super().terminate_request(request)
        self.manager.free_resources(request)


def _scheduler(manager: KVCacheManagerV2) -> KVCacheV2Scheduler:
    return KVCacheV2Scheduler(
        max_batch_size=4,
        max_num_tokens=MAX_SEQ_LEN,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
    )


def _context_request(request_id: int) -> LlmRequest:
    first = request_id * 100_000
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=list(range(first, first + PROMPT)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    )


def _prefill(scheduler: KVCacheV2Scheduler, manager: KVCacheManagerV2, request) -> bool:
    """Run ``request``'s context chunks while the pool admits them; True once its context is done."""
    for _ in range(PROMPT // TOKENS_PER_BLOCK):
        if request.context_remaining_length == 0:
            break
        if not scheduler.schedule_request([request], set()).context_requests:
            return False
        batch = ScheduledRequests()
        batch.append_context_request(request)
        manager.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
    assert request.context_remaining_length == 0
    # As the executor marks a request whose prefill is done.
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return True


@pytest.mark.parametrize("release_at_schedule_point", [False, True])
def test_late_schedule_reuses_pages_of_settled_sends(release_at_schedule_point: bool) -> None:
    with context_worker_manager() as manager:
        scheduler = _scheduler(manager)
        transceiver = FakeKvCacheTransceiver()
        transceiver.has_retired_send_session = lambda req: False
        # The V2 manager keeps a sending request's pages through its open cache, not pins.
        transfers = AsyncTransferManager(
            SimpleNamespace(resource_managers={ResourceManagerType.KV_CACHE_MANAGER: manager}),
            should_store_blocks=False,
        )
        scheduler.set_async_transfer_manager(transfers)
        executor = object.__new__(PyExecutor)
        executor.kv_cache_manager = manager
        executor._disagg_coordinator = DisaggTransferCoordinator(
            transceiver=transceiver,
            transfer_manager=transfers,
            kv_cache_manager=manager,
            dist=Mock(rank=0, tp_size=1, world_size=1, pp_size=1, cp_size=1),
            effects=_FreeingEffects(manager),
            # The response pass already removed the sent requests.
            registry=FakeRequestRegistry([]),
            enable_attention_dp=False,
            is_kv_manager_v2=True,
        )

        # Fill the pool with prefilled requests whose KV is held for their sends.
        sent = []
        for request_id in range(1, 64):
            arrival = _context_request(request_id)
            if not _prefill(scheduler, manager, arrival):
                break
            executor.disagg.send_completed_context([arrival])
            sent.append(arrival)
        else:
            pytest.fail("the pool never filled")
        assert sent
        # The generation worker pulls their KV while the next forward runs.
        for request in sent:
            transceiver.finish_send(request)

        if release_at_schedule_point:
            executor._release_settled_context_sends()
        scheduled = _prefill(scheduler, manager, arrival)
        assert scheduled == release_at_schedule_point
        assert bool(transfers.requests_in_transfer()) != release_at_schedule_point

        # Leave nothing open for the manager's shutdown.
        executor._release_settled_context_sends()
        manager.free_resources(arrival)
        manager.flush_deferred_closes()


def test_failed_allocation_runs_deferred_closes() -> None:
    with context_worker_manager() as manager:
        scheduler = _scheduler(manager)
        # Fill the pool with prefilled requests; their index slots go as at the start of a send.
        finished = []
        for request_id in range(1, 64):
            arrival = _context_request(request_id)
            if not _prefill(scheduler, manager, arrival):
                break
            manager.release_index_slot(request_id)
            finished.append(arrival)
        else:
            pytest.fail("the pool never filled")
        assert finished
        # Their sends are done; the closes wait for the next flush.
        for request in finished:
            manager.free_resources(request)

        assert _prefill(scheduler, manager, arrival)

        manager.free_resources(arrival)
        manager.flush_deferred_closes()
