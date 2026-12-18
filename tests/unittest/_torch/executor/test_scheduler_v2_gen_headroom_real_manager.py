# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generation-init headroom gate against a *real* KVCacheManagerV2: it
ENGAGES as the pool fills.

A sliding-window + full-attention manager with no cache tier below GPU (host_cache_size 0, as the served disagg gen
workers run) and a small pool. Generation-init requests arrive one per scheduling pass; each admitted one becomes a
decoding request. With the gate, admissions stop while the pool group still has the growth reserve free, and the
decoding requests keep growing; without it (reserve 0), admissions continue until ``prepare_disagg_gen_init`` itself
fails at an almost empty pool. Also checks the gate's free-page reading against the manager's
storage statistics. Allocates real KV cache pools.
"""

import gc

import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import GPU_LEVEL, KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType
ENV = "TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS"
TPB = 32
WINDOW, MAX_SEQ = 64, 512
PROMPT, MAX_NEW = 300, 96

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)


@pytest.fixture
def manager():
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=4096,
            enable_block_reuse=False,
            host_cache_size=0,
            max_attention_window=[WINDOW, MAX_SEQ],
        ),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=TPB,
        max_seq_len=MAX_SEQ,
        max_batch_size=64,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF,
        vocab_size=32000,
    )
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def free_pages(mgr):
    return min(stat.available for stat in mgr._get_storage_statistics(GPU_LEVEL))


def gen_init(rid):
    req = LlmRequest(
        request_id=rid,
        max_new_tokens=MAX_NEW,
        input_tokens=list(range(PROMPT)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    req.state = LlmRequestState.DISAGG_GENERATION_INIT
    return req


def fill(mgr, monkeypatch, reserve):
    """Offer one generation-init request per pass until one is refused; admitted ones start decoding."""
    monkeypatch.setenv(ENV, str(reserve))
    sched = KVCacheV2Scheduler(
        max_batch_size=64,
        max_num_tokens=8192,
        kv_cache_manager=mgr,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        enable_recompute_pause=False,
    )
    decoding, history = [], []
    for rid in range(1, 64):
        req = gen_init(rid)
        out = sched.schedule_request(decoding + [req], set())
        history.append(
            (rid, free_pages(mgr), [r.py_request_id for r in out.fitting_disagg_gen_init_requests])
        )
        if req not in out.fitting_disagg_gen_init_requests:
            return sched, decoding, req, history
        req.state = LlmRequestState.GENERATION_IN_PROGRESS  # its transfer landed
        decoding.append(req)
    raise AssertionError("the pool never filled")


def test_the_gate_reads_the_real_free_pages(manager):
    assert not manager.has_cache_tier_below_gpu
    sched = KVCacheV2Scheduler(
        max_batch_size=64,
        max_num_tokens=8192,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        enable_recompute_pause=False,
    )
    layout = sched._gen_headroom_layout(manager)
    assert sorted(windows for _, windows in layout.values()) == [
        [WINDOW, None]
    ]  # one shared pool group
    before = free_pages(manager)
    assert [free for free, _ in layout.values()] == [before]
    req = gen_init(1)
    assert manager.prepare_disagg_gen_init(req)
    after = sched._gen_headroom_layout(manager)
    assert [free for free, _ in after.values()] == [free_pages(manager)] and free_pages(
        manager
    ) < before


def test_with_the_gate_admission_stops_with_the_reserve_free_and_decoding_continues(
    manager, monkeypatch
):
    sched, decoding, refused, history = fill(manager, monkeypatch, MAX_NEW)
    assert sched._gen_init_holds >= 1 and len(decoding) >= 2
    left = free_pages(manager)
    # the reserve left free covers every decoding request's MAX_NEW-token reserve (+ 2 sliding pages each)
    reserve = len(decoding) * ((-(-(MAX_NEW + 0) // TPB) + 1) + 2)
    assert left >= reserve, (left, reserve, history)
    # ...and the decoding requests can in fact grow to completion
    for _ in range(MAX_NEW):
        out = sched.schedule_request(decoding + [refused], set())
        assert [r.py_request_id for r in out.generation_requests] == [
            r.py_request_id for r in decoding
        ]
        assert refused not in out.fitting_disagg_gen_init_requests or free_pages(manager) >= 0


def test_without_the_gate_admission_runs_the_pool_dry(manager, monkeypatch):
    sched, decoding, refused, history = fill(manager, monkeypatch, 0)
    gated = len(decoding)
    # the refusal came from prepare_disagg_gen_init itself, with too few pages left for one more prompt
    one_prompt = (-(-PROMPT // TPB) + 1) + (-(-(WINDOW + TPB) // TPB) + 1)
    assert free_pages(manager) < one_prompt, history
    assert sched._gen_init_holds == 0 and gated >= 2
