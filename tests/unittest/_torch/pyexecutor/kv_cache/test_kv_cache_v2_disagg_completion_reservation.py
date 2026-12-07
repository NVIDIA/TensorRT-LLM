# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated completion reservation in KVCacheManagerV2.

With no eviction tier and the model's generation-init opt-in
(``RuntimeHooks.disagg_gen_completion_reservation``), a full-attention disaggregated server
reserves the pages an admitted decode request still needs for its output growth. A new request
is admitted only if the reservation of every admitted request still fits. Without the opt-in,
admission does not reserve completion pages.
"""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    GEN_COMPLETION_RESERVATION_ENV,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _real_manager(gen_completion_reservation: bool = True) -> KVCacheManagerV2:
    """A one-layer manager whose tiny GPU pool makes page pressure reachable; by default it opts
    in to the generation-init reservation."""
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
        gen_completion_reservation=gen_completion_reservation,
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
def test_disagg_generation_progress_under_real_gpu_page_pressure(
    reserve_growth: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarded path defers a second long prompt; the unguarded control exhausts the pool."""
    monkeypatch.delenv(GEN_COMPLETION_RESERVATION_ENV, raising=False)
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


@gpu
@pytest.mark.parametrize(
    ("opt_in", "env"), [(False, None), (True, "0")], ids=["default_off", "env_opt_out"]
)
def test_disagg_completion_reservation_stays_off_without_its_opt_in(
    opt_in: bool, env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the model's opt-in, or with the variable set to 0, admission reserves nothing:
    no completion bound is recorded and a second long prompt is admitted under the same page
    pressure that defers it when the reservation is on."""
    if env is None:
        monkeypatch.delenv(GEN_COMPLETION_RESERVATION_ENV, raising=False)
    else:
        monkeypatch.setenv(GEN_COMPLETION_RESERVATION_ENV, env)
    manager = _real_manager(gen_completion_reservation=opt_in)
    try:
        assert manager._disagg_completion_pool_counts == {}
        total_blocks = manager.get_kv_cache_stats().max_num_blocks
        prompt_len = total_blocks // 3 * manager.tokens_per_block
        first = _gen_init_request(1, prompt_len, prompt_len)
        second = _gen_init_request(2, prompt_len, prompt_len)
        assert manager.prepare_disagg_gen_init(first)
        assert manager.prepare_disagg_gen_init(second)
        assert not manager._disagg_completion_limits
        manager.free_resources(first)
        manager.free_resources(second)
    finally:
        manager.shutdown()
