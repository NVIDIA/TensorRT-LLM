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
"""Async prefix onboarding end to end on KV cache manager v2.

A request whose prefix was evicted to the host tier arrives while another request
decodes. With ``enable_async_prefix_onboarding`` its prefix is staged on a side stream
before admission, and both requests produce the same tokens as without it.
"""

import gc

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.pyexecutor.kv_cache import async_prefix_onboarding
from tensorrt_llm.llmapi import KvCacheConfig, SamplingParams, SchedulerConfig

from ..conftest import llm_models_root

MODEL_PATH = f"{llm_models_root()}/llama-3.2-models/Llama-3.2-1B"
# Llama-3.2-1B holds 32 KiB of bf16 KV per token, so a 32-token block is 1 MiB.
PROMPT_TOKENS = 2048
GPU_TOKENS = 4096
HOST_CACHE_SIZE = 256 << 20
# Thresholds sized for this small model: hold for 16 MiB below the GPU tier, 16 MiB chunks.
MIN_HOLD_BYTES = 16 << 20
FIRST_CHUNK_BYTES = 16 << 20


def _prompt(seed: int, length: int = PROMPT_TOKENS) -> list[int]:
    # Token ids of ordinary vocabulary entries, distinct for each seed.
    return [1000 + (seed * 7919 + i * 31) % 20000 for i in range(length)]


def _run(onboarding: bool, disable_overlap_scheduler: bool, release_reasons: list[str]):
    kv_cache_config = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        enable_block_reuse=True,
        max_tokens=GPU_TOKENS,
        host_cache_size=HOST_CACHE_SIZE,
        enable_async_prefix_onboarding=onboarding,
    )
    with LLM(
        MODEL_PATH,
        kv_cache_config=kv_cache_config,
        scheduler_config=SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION"),
        max_batch_size=4,
        max_seq_len=3072,
        max_num_tokens=1024,
        enable_chunked_prefill=True,
        disable_overlap_scheduler=disable_overlap_scheduler,
    ) as llm:
        one_token = SamplingParams(max_tokens=1, temperature=0.0)
        # The first prompt's blocks are committed, then evicted to the host tier by
        # three later prompts that need the whole GPU pool in turn.
        for seed in range(4):
            llm.generate([_prompt(seed)], sampling_params=one_token)
        decoding = llm.generate_async(
            _prompt(10, 64),
            SamplingParams(max_tokens=256, temperature=0.0, ignore_eos=True),
            streaming=True,
        )
        # Wait until the first request decodes, so the next one finds generation running.
        next(iter(decoding))
        follow_up = llm.generate_async(
            _prompt(0) + _prompt(11, 64), SamplingParams(max_tokens=32, temperature=0.0)
        )
        follow_up_output = follow_up.result()
        decoding_output = decoding.result()
    gc.collect()
    torch.cuda.empty_cache()
    if onboarding:
        assert release_reasons, "the follow-up request was never held"
    return follow_up_output, decoding_output


@pytest.mark.parametrize("disable_overlap_scheduler", [False, True], ids=["overlap", "no_overlap"])
def test_async_prefix_onboarding_matches_admission_onboarding(disable_overlap_scheduler):
    release_reasons = []
    release = async_prefix_onboarding.AsyncPrefixOnboarder._release

    def recording_release(self, request_id, reason):
        release_reasons.append(reason)
        release(self, request_id, reason)

    with pytest.MonkeyPatch.context() as mp:
        # One process, so the thresholds and the release spy reach the executor.
        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        mp.setattr(async_prefix_onboarding, "MIN_HOLD_BYTES", MIN_HOLD_BYTES)
        mp.setattr(async_prefix_onboarding, "FIRST_CHUNK_BYTES", FIRST_CHUNK_BYTES)
        mp.setattr(async_prefix_onboarding.AsyncPrefixOnboarder, "_release", recording_release)
        baseline = _run(False, disable_overlap_scheduler, release_reasons)
        assert not release_reasons
        staged = _run(True, disable_overlap_scheduler, release_reasons)

    assert release_reasons == ["copied"]
    follow_up_base, decoding_base = baseline
    follow_up_staged, decoding_staged = staged
    # The follow-up request reuses its prefix in both runs.
    assert follow_up_base.cached_tokens >= PROMPT_TOKENS - 32
    assert follow_up_staged.cached_tokens == follow_up_base.cached_tokens
    assert follow_up_staged.outputs[0].token_ids == follow_up_base.outputs[0].token_ids
    assert decoding_staged.outputs[0].token_ids == decoding_base.outputs[0].token_ids
