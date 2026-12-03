# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated completion reservation in KVCacheManagerV2.

With no eviction tier and a KV connector whose worker declares
``requires_completion_reservation``, or ``kv_cache_config.enable_disagg_completion_reservation``
set, a full-attention disaggregated server reserves the pages an admitted request still needs to
finish: a decode request its output growth, a connector prefill its remaining prompt. A new
request is admitted only if the reservation of every admitted request still fits. Without either
opt-in, admission does not reserve completion pages.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _ConnectorDouble:
    """Connector surface used here: offers no prefix and holds no load."""

    def __init__(self) -> None:
        self.prefix_reservations_enabled = False
        self.capacity_only = False
        self.admission_query_capable = False
        self.requires_block_aligned_reuse = False
        self.worker = SimpleNamespace(requires_completion_reservation=True)

    def release_unstarted_prefix_loads(self, request: LlmRequest) -> None:
        pass

    def has_pending_load(self, request: LlmRequest) -> bool:
        return False

    def release_prefix_reservation(self, request: LlmRequest) -> None:
        pass

    def reset_request_state(self, request: LlmRequest) -> None:
        pass


def _real_manager() -> KVCacheManagerV2:
    """A one-layer manager whose tiny GPU pool makes page pressure reachable; its connector
    declares the reservation."""
    torch.cuda.init()
    return KVCacheManagerV2(
        KvCacheConfig(
            enable_block_reuse=True,
            host_cache_size=0,
            max_gpu_total_bytes=128 << 10,
            max_util_for_resume=1.0,
        ),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=8,
        head_dim=64,
        tokens_per_block=4,
        max_seq_len=65536,
        max_batch_size=4,
        max_num_tokens=4,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=4096,
        is_disagg=True,
        kv_connector_manager=_ConnectorDouble(),
    )


def _gen_init_request(request_id: int, prompt: int, output: int) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=output,
        input_tokens=[request_id] * prompt,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.state = LlmRequestState.DISAGG_GENERATION_INIT
    return request


@gpu
@pytest.mark.parametrize("reserve_growth", [False, True])
def test_disagg_generation_progress_under_real_gpu_page_pressure(reserve_growth: bool) -> None:
    """The guarded path defers a second long prompt; the unguarded control exhausts the pool."""
    manager = _real_manager()
    try:
        assert manager._disagg_completion_pool_counts == {0: 1}
        if not reserve_growth:
            manager._disagg_completion_pool_counts.clear()
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        assert prompt_len >= 8
        # Allocation granularity can make the physical pool larger than the tiny
        # requested byte quota. Keep this pressure probe within the actual table.
        assert 2 * prompt_len < manager.max_seq_len

        first = _gen_init_request(1, prompt_len, prompt_len)
        second = _gen_init_request(2, prompt_len, prompt_len)
        short = _gen_init_request(3, 4, 1)

        assert manager.prepare_disagg_gen_init(first)
        assert manager.kv_cache_map[1].capacity == prompt_len
        assert manager.prepare_disagg_gen_init(second) is not reserve_growth
        first.state = LlmRequestState.GENERATION_IN_PROGRESS
        if reserve_growth:
            assert 2 not in manager.kv_cache_map
            assert 2 not in manager._disagg_completion_limits
            assert manager.prepare_disagg_gen_init(short)
            for _ in range(prompt_len):
                assert manager.try_allocate_generation(first)
            manager.free_resources(first)
            assert 1 not in manager._disagg_completion_limits
            assert manager.prepare_disagg_gen_init(second)
            # Cancellation must return both the physical pages and the logical bound.
            manager.free_resources(second)
            manager.free_resources(short)
            assert not manager._disagg_completion_limits
            assert manager.get_kv_cache_stats().free_num_blocks == total_blocks
        else:
            second.state = LlmRequestState.GENERATION_IN_PROGRESS
            for _ in range(prompt_len):
                first_fits = manager.try_allocate_generation(first)
                second_fits = manager.try_allocate_generation(second)
                if not first_fits and not second_fits:
                    break
            else:
                pytest.fail("The unguarded control did not exhaust its GPU KV pool")
    finally:
        manager.shutdown()
