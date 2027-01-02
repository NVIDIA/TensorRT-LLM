# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode batch below the resident requests (RuntimeHooks.decode_batch_at_graph_cap)."""

import gc

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor._util import v2_scheduler_budget
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, KvCacheConfig
from tensorrt_llm.mapping import Mapping

DRAFT_LEN = 5


DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType
BATCH, RESIDENT, STEPS = 4, 7, 30


def _manager_and_scheduler(resident: int, budget: int):
    manager = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_gpu_total_bytes=4 << 20),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=4096,
        max_batch_size=resident,
        max_num_tokens=256,
        mapping=Mapping(),
        dtype=DataType.HALF,
    )
    scheduler = KVCacheV2Scheduler(
        max_batch_size=resident,
        max_num_tokens=256,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        scheduler_capacity=budget,
        max_resident_requests=resident,
        enable_recompute_pause=False,
    )
    return manager, scheduler


def _replay() -> list:
    """Seven resident requests on a real manager, a decode batch of four: who runs at each pass."""
    manager, scheduler = _manager_and_scheduler(RESIDENT, BATCH)
    requests = {}
    finish_at = {}
    for request_id in range(RESIDENT):
        added = manager.add_dummy_requests(
            [request_id],
            token_nums=[40 + 3 * request_id],
            is_gen=True,
            max_num_draft_tokens=DRAFT_LEN,
        )
        assert added is not None, f"request {request_id} did not fit"
        request = added[0]
        # Requests 0-3 have run; 4-6 are newly ready. Arrival order puts two new ones first.
        request.py_decoding_iter = 2 if request_id < BATCH else 0
        finish_at[request_id] = 6 + 4 * request_id
        requests[request_id] = request
    active = [requests[i] for i in (4, 0, 5, 1, 2, 3, 6)]

    transcript = []
    for step in range(STEPS):
        running = {r.py_request_id for r in active if r.py_decoding_iter > 0}
        output = scheduler.schedule_request(active, set())
        scheduled = [r.py_request_id for r in output.generation_requests]
        assert len(scheduled) <= BATCH
        # Running requests keep their rows; a newly ready one runs only in a row nobody running needs.
        assert running <= set(scheduled) or len(running) > BATCH, (step, running, scheduled)
        assert len(scheduled) == min(BATCH, len(active)), (step, scheduled)
        transcript.append((step, scheduled))
        for request in output.generation_requests:
            request.add_new_token(step, 0)
            request.py_decoding_iter += 1
            if request.py_decoding_iter >= finish_at[request.py_request_id]:
                request.finish_by(FinishReason.LENGTH, 0)
        finished = [r for r in active if r.is_finished]
        active = [r for r in active if not r.is_finished]
        for request in finished:
            manager.free_resources(request)
    for request in active:
        manager.free_resources(request)
    manager.shutdown()
    return transcript


@pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")
def test_decode_batch_below_residency_on_a_real_manager() -> None:
    torch.cuda.init()
    transcript = _replay()
    gc.collect()
    torch.cuda.empty_cache()
    # The first pass runs the four requests that have run, though two new ones arrived ahead of them.
    assert sorted(transcript[0][1]) == [0, 1, 2, 3]
    # The newly ready requests 4, 5, 6 join only as running requests finish, in arrival order.
    joins = []
    for _, rids in transcript:
        joins.extend(rid for rid in rids if rid >= BATCH and rid not in joins)
    assert joins == [4, 5, 6]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="allocates real KV cache pools")
def test_one_row_graph_under_attention_dp_decodes_one_request() -> None:
    """A one-row decode graph on an attention-DP rank holding four requests: two ready ones decode one at a time."""
    torch.cuda.init()
    budget = v2_scheduler_budget(max_batch_size=4, decode_batch=1, attention_dp=True)
    manager, scheduler = _manager_and_scheduler(4, budget)
    ready = [
        manager.add_dummy_requests(
            [request_id], token_nums=[40], is_gen=True, max_num_draft_tokens=DRAFT_LEN
        )[0]
        for request_id in range(2)
    ]
    for _ in range(3):
        output = scheduler.schedule_request(ready, set())
        assert len(output.generation_requests) == 1
        for request in output.generation_requests:
            request.add_new_token(0, 0)
            request.py_decoding_iter += 1
    for request in ready:
        manager.free_resources(request)
    manager.shutdown()
    gc.collect()
    torch.cuda.empty_cache()
