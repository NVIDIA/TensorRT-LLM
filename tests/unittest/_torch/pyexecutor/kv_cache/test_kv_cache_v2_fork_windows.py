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
"""Fork-window pins on a real KVCacheManagerV2 of a context worker.

These tests allocate device memory pools.
"""

import gc
from contextlib import contextmanager
from typing import Iterator

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import (
    BlockReuseConfig,
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

TOKENS_PER_BLOCK = 32
WINDOW = 64
MAX_SEQ_LEN = 8192
# A prompt of several chunks, and a fork deeper than the prefix wait planner's minimum gain.
OWNER = 4096
FORK = 2560
CHUNK = 512
TURN = 192


@contextmanager
def context_worker_manager() -> Iterator[KVCacheManagerV2]:
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    manager = KVCacheManagerV2(
        kv_cache_config=KvCacheConfig(
            max_tokens=65536,
            # A host tier as on a context worker: held pages can move there, dropped ones cannot.
            host_cache_size=1 << 30,
            enable_block_reuse=True,
            max_attention_window=[WINDOW, MAX_SEQ_LEN],
            block_reuse_config=BlockReuseConfig(
                policy="all_reusable", swa_endpoint_rewind_tokens=TOKENS_PER_BLOCK
            ),
        ),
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
    manager.enable_prefix_window_retention(pin_fork_windows=True)
    try:
        yield manager
    finally:
        manager.shutdown()
        del manager
        gc.collect()
        torch.cuda.empty_cache()


class Prefill:
    """The context phase of one context-only request, one chunk at a time."""

    def __init__(self, manager: KVCacheManagerV2, request_id: int, tokens: list[int]) -> None:
        self.manager = manager
        self.request = LlmRequest(
            request_id=request_id,
            max_new_tokens=1,
            input_tokens=tokens,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        )
        self.scheduler = KVCacheV2Scheduler(
            max_batch_size=4,
            max_num_tokens=CHUNK,
            kv_cache_manager=manager,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, TOKENS_PER_BLOCK),
        )
        self.starts: list[int] = []

    def step(self) -> None:
        request = self.request
        output = self.scheduler.schedule_request([request], set())
        assert [r.py_request_id for r in output.context_requests] == [request.py_request_id]
        batch = ScheduledRequests()
        batch.append_context_request(request)
        self.manager.prepare_resources(batch)
        self.starts.append(request.context_current_position)
        request.move_to_next_context_chunk()
        self.manager.update_context_resources(batch)

    def finish(self) -> int:
        """Complete and free the request; return the reuse its first chunk started from."""
        while self.request.context_remaining_length > 0:
            self.step()
        self.manager.free_resources(self.request)
        return self.starts[0]


def _tokens(base: int, count: int) -> list[int]:
    return [base + i for i in range(count)]


def _follower(prefix: list[int], base: int) -> list[int]:
    return prefix[:FORK] + _tokens(base, TURN)


@pytest.mark.parametrize("kind", ["wait", "fork"])
def test_interior_fork_claims_pinned_windows(kind: str) -> None:
    """A fork inside a prompt claims its prefix after fillers evicted the windows there.

    The pin comes from a waiter of the owner ("wait") or a fork child that computed them ("fork").
    """
    owner = _tokens(1000, OWNER)
    other = _tokens(200_000, OWNER)
    with context_worker_manager() as manager:

        def run(request_id: int, tokens: list[int]) -> int:
            return Prefill(manager, request_id, tokens).finish()

        fillers = iter(range(10_000, 10_100))

        def evict_until_gone(prefix: list[int]) -> None:
            probe = _follower(prefix, 900_000)
            for request_id in fillers:
                if manager.probe_prefix_match_length(probe) < FORK - TOKENS_PER_BLOCK:
                    return
                run(request_id, _tokens(request_id * 10_000, OWNER))
            raise AssertionError("fillers did not evict the windows at the fork")

        if kind == "wait":
            owner_run = Prefill(manager, 1, owner)
            while owner_run.request.context_current_position < FORK // 2:
                owner_run.step()
            # What the prefix wait planner asks for a request that waits for this owner.
            assert manager.request_prefix_snapshot(owner_run.request, FORK)
            owner_run.finish()
        else:
            run(1, owner)
            evict_until_gone(owner)
            assert run(2, _follower(owner, 300_000)) < FORK - TOKENS_PER_BLOCK
        run(3, other)
        evict_until_gone(other)
        # An unpinned fork point loses its windows.
        assert run(4, _follower(other, 400_000)) < FORK - TOKENS_PER_BLOCK
        assert run(5, _follower(owner, 500_000)) == FORK
