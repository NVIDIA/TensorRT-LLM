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
"""The attention-DP pad dummy's parked KV cache (RuntimeHooks.adp_pad_reserve) across real ranks.

Two attention-DP ranks, each with its own real KV pools and V2 scheduler, run the executor's own
padding and rollback methods (``_prime_adp_pad_reserve``, ``_pad_empty_attention_dp_batch``,
``_revert_unexecuted_alloc``, ``_finalize_adp_dummy_allocation``) with ``can_queue`` agreed over a
real ``MPIDist``. Rank 0 serves a request every iteration and vetoes every fourth iteration
fleet-wide; rank 1 is idle and pads every iteration. The idle rank must reuse one parked cache
throughout, never holding a page of its own requests twice, and give every page back at the end.
"""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.distributed.communicator import MPIDist
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequestState,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    DFlashDecodingConfig,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, GPU_LEVEL

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

# MPIPoolExecutor leaks a worker thread on first use; keep CI green.
pytestmark = pytest.mark.threadleak(enabled=False)

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

DRAFT_LEN = 5
DUMMY = ATTENTION_DP_DUMMY_REQUEST_ID
REAL = 1000
ITERATIONS = 12
VETO_EVERY = 4


class _AdpRank:
    """A PyExecutor stand-in with the executor's own padding and rollback methods.

    Only the attributes those methods read are set; anything else they reach raises.
    """

    _prime_adp_pad_reserve = PyExecutor._prime_adp_pad_reserve
    _pad_empty_attention_dp_batch = PyExecutor._pad_empty_attention_dp_batch
    _has_adp_dummy_kv_capacity = PyExecutor._has_adp_dummy_kv_capacity
    _should_skip_dummy_for_benchmark_disagg = PyExecutor._should_skip_dummy_for_benchmark_disagg
    _revert_unexecuted_alloc = PyExecutor._revert_unexecuted_alloc
    _finalize_adp_dummy_allocation = PyExecutor._finalize_adp_dummy_allocation

    def __init__(self, dist, target, draft, resources) -> None:
        self.dist = dist
        self.kv_cache_manager = target
        self.draft_kv_cache_manager = draft
        self.resource_manager = resources
        self.kv_connector_manager = None
        self.enable_attention_dp = True
        self._enable_remote_tail_adp = False
        self.enable_joint_kv_cache_reuse = False
        self._is_kv_manager_v2 = True
        self._kv_connector_moves_kv = False
        self._benchmark_fill_phase_active = False
        self.is_warmup = False
        self.expected_num_active_requests = 1
        self.max_num_active_requests = 4
        self.max_total_draft_tokens = DRAFT_LEN
        self._adp_dummy_is_gen = True
        self._pending_adp_dummy_request = None
        self._num_skipped_forward_ctx_chunks = 0
        self._num_reverted_ctx_tokens = 0
        self.active_requests = []

    def _count_schedulable_active_requests(self) -> int:
        return len(self.active_requests)


def _manager(*, is_draft: bool) -> KVCacheManagerV2:
    return KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_gpu_total_bytes=4 << 20),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=4096,
        max_batch_size=4,
        max_num_tokens=128,
        mapping=Mapping(),
        dtype=DataType.HALF,
        spec_config=DFlashDecodingConfig(max_draft_len=DRAFT_LEN, speculative_model="draft"),
        is_draft=is_draft,
        is_disagg=True,
    )


def _pages(manager: KVCacheManagerV2, cache) -> set:
    return {
        (group, int(page))
        for group in range(manager.num_pools)
        for page in cache.get_aggregated_page_indices(group, valid_only=False)
        if int(page) != BAD_PAGE_INDEX
    }


def _available(manager: KVCacheManagerV2) -> list:
    return [int(stats.available) for stats in manager.get_storage_statistics(GPU_LEVEL)]


def _run_rank(world_size: int) -> dict:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    dist = MPIDist(
        Mapping(world_size=world_size, rank=rank, tp_size=world_size, enable_attention_dp=True)
    )
    target = _manager(is_draft=False)
    draft = _manager(is_draft=True)
    try:
        assert target.enable_adp_pad_reserve()
        baseline = _available(target)
        resources = ResourceManager(
            {
                ResourceManagerType.KV_CACHE_MANAGER: target,
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft,
            }
        )
        scheduler = KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=128,
            kv_cache_manager=target,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            draft_kv_cache_manager=draft,
        )
        executor = _AdpRank(dist, target, draft, resources)
        real = None
        if rank == 0:
            real = target.add_dummy_requests(
                [REAL], token_nums=[100], is_gen=True, max_num_draft_tokens=DRAFT_LEN
            )[0]
            executor.active_requests.append(real)

        parked_cache = None
        queued = 0
        for iteration in range(ITERATIONS):
            # The first padding check of _pad_attention_dp_dummy_request.
            executor._prime_adp_pad_reserve()
            if parked_cache is None and target._pad_reserve.parked:
                parked_cache = next(iter(target._pad_reserve.parked.values()))[0]
            output = scheduler.schedule_request(executor.active_requests, set())
            batch = ScheduledRequests()
            batch.context_requests = list(output.context_requests)
            batch.generation_requests = list(output.generation_requests)
            executor._pad_empty_attention_dp_batch(batch)
            dummy = executor._pending_adp_dummy_request
            if dummy is not None:
                assert target.kv_cache_map[DUMMY] is parked_cache, iteration
                if real is not None:
                    assert _pages(target, parked_cache).isdisjoint(
                        _pages(target, target.kv_cache_map[REAL])
                    )
            vetoed = rank == 0 and iteration % VETO_EVERY == VETO_EVERY - 1
            can_queue = all(dist.tp_allgather(batch.batch_size > 0 and not vetoed))
            assert can_queue == (iteration % VETO_EVERY != VETO_EVERY - 1)
            if not can_queue:
                executor._revert_unexecuted_alloc(batch)
            executor._finalize_adp_dummy_allocation(can_queue)
            if not can_queue:
                assert DUMMY not in target.kv_cache_map
                continue
            queued += 1
            resources.prepare_resources(batch)
            # _update_request_states -> _terminate_attention_dp_dummy_requests.
            for request in list(executor.active_requests):
                if getattr(request, "is_attention_dp_dummy", False):
                    request.state = LlmRequestState.GENERATION_COMPLETE
                    resources.free_resources(request)
                    executor.active_requests.remove(request)
            assert DUMMY not in target.kv_cache_map

        stats = dict(target._pad_reserve.stats)
        if real is not None:
            resources.free_resources(real)
            executor.active_requests.remove(real)
        target.release_pad_dummy_reserve()
        assert _available(target) == baseline
        return {"rank": rank, "queued": queued, **stats}
    except Exception:
        traceback.print_exc()
        raise
    finally:
        draft.shutdown()
        target.shutdown()


@pytest.mark.gpu2
def test_idle_adp_rank_reuses_one_parked_pad_dummy() -> None:
    world_size = 2
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    with MPIPoolExecutor(max_workers=world_size) as executor:
        results = sorted(
            executor.map(_run_rank, [world_size] * world_size), key=lambda r: r["rank"]
        )
    busy, idle = results
    queued = ITERATIONS - ITERATIONS // VETO_EVERY
    assert busy["queued"] == idle["queued"] == queued
    # The busy rank never pads; the idle rank primes one cache and takes it back every iteration.
    assert "taken" not in busy, busy
    assert idle["taken"] == ITERATIONS, idle
    assert idle["parked"] == ITERATIONS + 1, idle
    assert not any(key.startswith("closed_") for key in idle), idle
