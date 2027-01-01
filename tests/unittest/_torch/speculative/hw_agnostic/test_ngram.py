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

import gc
import unittest

from types import SimpleNamespace

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.ngram import NGramDrafter, NGramPoolManager
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, NGramDecodingConfig

PROMPTS = [
    "The capital of France is",
    "The president of the United States is",
]


def _make_sampling_params() -> SamplingParams:
    return SamplingParams(max_tokens=32, ignore_eos=True)


# NGram does not support overlap scheduling (support_overlap_scheduler() excludes it).
@pytest.mark.parametrize("attn_backend", ["TRTLLM", "FLASHINFER"])
@pytest.mark.high_cuda_memory
def test_llama_ngram(attn_backend: str) -> None:
    """Verify NGram spec decode parity (eager + CUDA graph for TRTLLM, eager for FLASHINFER)."""
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 20:
        pytest.skip("Not enough memory to load target model")

    max_batch_size = 2
    max_draft_len = 4
    use_cuda_graph = attn_backend == "TRTLLM"
    kv_cache_config = KvCacheConfig(enable_block_reuse=False, max_tokens=2048)
    cuda_graph_config = CudaGraphConfig(batch_sizes=[1, len(PROMPTS)]) if use_cuda_graph else None

    llm_common_config = dict(
        model=llm_models_root() / "llama-3.1-model" / "Meta-Llama-3.1-8B",
        backend="pytorch",
        attn_backend=attn_backend,
        disable_overlap_scheduler=True,
        cuda_graph_config=cuda_graph_config,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        max_num_tokens=1024,
    )

    spec_config = NGramDecodingConfig(
        max_draft_len=max_draft_len,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=True,
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm_spec = LLM(**llm_common_config, speculative_config=spec_config)
        try:
            if use_cuda_graph:
                assert isinstance(llm_spec._executor, BaseWorker)
                assert llm_spec._executor.engine is not None
                model_engine = llm_spec._executor.engine.model_engine
                runner = model_engine.cuda_graph_runner
                graphs = model_engine._runner._graphs
                orig_replay = runner.replay
                replayed: list = []

                def _record_spec_replay(key, current_inputs, **kwargs):
                    replayed.append(key)
                    return orig_replay(key, current_inputs, **kwargs)

                patch.setattr(runner, "replay", _record_spec_replay)
                try:
                    spec_graph = [
                        r.outputs[0].text
                        for r in llm_spec.generate(PROMPTS, _make_sampling_params())
                    ]
                    assert replayed, "Expected CUDA graph replay during NGram graph pass"
                    # Clear the public n-gram pool so the eager pass starts cold like a fresh engine.
                    ngram_mgr = llm_spec._executor.engine.resource_manager.get_resource_manager(
                        ResourceManagerType.SPEC_RESOURCE_MANAGER
                    )
                    assert isinstance(ngram_mgr, NGramPoolManager)
                    ngram_mgr.pool.clear()
                    replayed.clear()
                    with graphs.no_cuda_graph():
                        spec_eager = [
                            r.outputs[0].text
                            for r in llm_spec.generate(PROMPTS, _make_sampling_params())
                        ]
                    assert not replayed, "Expected no CUDA graph replay inside no_cuda_graph()"
                finally:
                    patch.setattr(runner, "replay", orig_replay)
            else:
                spec_graph = None
                spec_eager = [
                    r.outputs[0].text for r in llm_spec.generate(PROMPTS, _make_sampling_params())
                ]
        finally:
            llm_spec.shutdown()
            del llm_spec
            gc.collect(2)
            torch.cuda.empty_cache()

        llm_ref = LLM(**llm_common_config)
        try:
            if use_cuda_graph:
                assert isinstance(llm_ref._executor, BaseWorker)
                assert llm_ref._executor.engine is not None
                model_engine = llm_ref._executor.engine.model_engine
                runner = model_engine.cuda_graph_runner
                graphs = model_engine._runner._graphs
                orig_replay = runner.replay
                replayed = []

                def _record_ref_replay(key, current_inputs, **kwargs):
                    replayed.append(key)
                    return orig_replay(key, current_inputs, **kwargs)

                patch.setattr(runner, "replay", _record_ref_replay)
                try:
                    ref_graph = [
                        r.outputs[0].text
                        for r in llm_ref.generate(PROMPTS, _make_sampling_params())
                    ]
                    assert replayed, "Expected CUDA graph replay during reference graph pass"
                    replayed.clear()
                    with graphs.no_cuda_graph():
                        ref_eager = [
                            r.outputs[0].text
                            for r in llm_ref.generate(PROMPTS, _make_sampling_params())
                        ]
                    assert not replayed, "Expected no CUDA graph replay inside no_cuda_graph()"
                finally:
                    patch.setattr(runner, "replay", orig_replay)
            else:
                ref_graph = None
                ref_eager = [
                    r.outputs[0].text for r in llm_ref.generate(PROMPTS, _make_sampling_params())
                ]
        finally:
            llm_ref.shutdown()
            del llm_ref
            gc.collect(2)
            torch.cuda.empty_cache()

    for text_spec, text_ref in zip(spec_eager, ref_eager, strict=True):
        assert text_spec == text_ref
    if use_cuda_graph:
        for text_spec, text_ref in zip(spec_graph, ref_graph, strict=True):
            assert text_spec == text_ref


@pytest.mark.cpu_only
def test_ngram_pool_manager_prunes_all_shorter_matches():
    spec_config = NGramDecodingConfig(
        max_draft_len=5,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=True,
    )
    manager = NGramPoolManager(spec_config=spec_config, max_num_requests=8)
    # Populate pattern (100, 101) with three short matches: (1,), (2,), (3,)
    manager.get_draft_tokens(prefix=[100, 101, 1], request_id=0, max_sequence_length=100)
    manager.get_draft_tokens(prefix=[100, 101, 2], request_id=1, max_sequence_length=100)
    manager.get_draft_tokens(prefix=[100, 101, 3], request_id=2, max_sequence_length=100)

    assert (100, 101) in manager.pool
    assert list(manager.pool[(100, 101)]) == [(1,), (2,), (3,)]

    # Add a longer match (4, 5, 6, 7) for pattern (100, 101)
    manager.get_draft_tokens(prefix=[100, 101, 4, 5, 6, 7], request_id=3, max_sequence_length=100)

    # All three shorter matches must be pruned; none should be skipped due to in-place iterator mutation
    assert list(manager.pool[(100, 101)]) == [(4, 5, 6, 7)]

    # Subsequent draft retrieval should return the longer match [4, 5, 6, 7], not a leaked short match [2]
    draft = manager.get_draft_tokens(prefix=[50, 100, 101], request_id=0, max_sequence_length=100)
    assert draft == [4, 5, 6, 7]


@pytest.mark.cpu_only
def test_ngram_pool_manager_is_keep_all_false_invariant():
    spec_config = NGramDecodingConfig(
        max_draft_len=5,
        max_matching_ngram_size=2,
        is_keep_all=False,
        is_use_oldest=True,
        is_public_pool=True,
    )
    manager = NGramPoolManager(spec_config=spec_config, max_num_requests=4)
    # Initial sequence provides match (1, 2, 3) for pattern (100, 101)
    manager.get_draft_tokens(prefix=[100, 101, 1, 2, 3], request_id=0, max_sequence_length=100)
    assert list(manager.pool[(100, 101)]) == [(1, 2, 3)]

    # Shorter match (1, 2) must NOT be added to pool when is_keep_all=False
    manager.get_draft_tokens(prefix=[100, 101, 1, 2], request_id=1, max_sequence_length=100)
    assert list(manager.pool[(100, 101)]) == [(1, 2, 3)]

    # Longer match (1, 2, 3, 4) replaces the existing match
    manager.get_draft_tokens(prefix=[100, 101, 1, 2, 3, 4], request_id=2, max_sequence_length=100)
    assert list(manager.pool[(100, 101)]) == [(1, 2, 3, 4)]


@pytest.mark.cpu_only
def test_ngram_pool_manager_draft_order():
    # Test is_use_oldest=True vs False
    config_oldest = NGramDecodingConfig(
        max_draft_len=5,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=True,
    )
    manager_oldest = NGramPoolManager(spec_config=config_oldest, max_num_requests=4)
    manager_oldest.get_draft_tokens(prefix=[100, 101, 1, 2], request_id=0, max_sequence_length=100)
    manager_oldest.get_draft_tokens(prefix=[100, 101, 3, 4], request_id=1, max_sequence_length=100)

    draft_oldest = manager_oldest.get_draft_tokens(
        prefix=[50, 100, 101], request_id=2, max_sequence_length=100
    )
    assert draft_oldest == [1, 2]

    config_newest = NGramDecodingConfig(
        max_draft_len=5,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=False,
        is_public_pool=True,
    )
    manager_newest = NGramPoolManager(spec_config=config_newest, max_num_requests=4)
    manager_newest.get_draft_tokens(prefix=[100, 101, 1, 2], request_id=0, max_sequence_length=100)
    manager_newest.get_draft_tokens(prefix=[100, 101, 3, 4], request_id=1, max_sequence_length=100)

    draft_newest = manager_newest.get_draft_tokens(
        prefix=[50, 100, 101], request_id=2, max_sequence_length=100
    )
    assert draft_newest == [3, 4]


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_public_pool", [True, False])
def test_ngram_pool_manager_free_and_update_resources_cleanup(is_public_pool: bool):
    spec_config = NGramDecodingConfig(
        max_draft_len=4,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=is_public_pool,
    )
    manager = NGramPoolManager(spec_config=spec_config, max_num_requests=4)
    manager.get_draft_tokens(prefix=[10, 20, 30, 40, 50], request_id=1, max_sequence_length=100)
    manager.get_draft_tokens(prefix=[10, 20, 60, 70, 80], request_id=2, max_sequence_length=100)
    assert set(manager.start_index.keys()) == {1, 2}

    # Cancelled/aborted request freed via free_resources() must not leak state.
    req1 = SimpleNamespace(request_id=1, state=LlmRequestState.GENERATION_IN_PROGRESS)
    manager.free_resources(req1)
    assert 1 not in manager.start_index
    if not is_public_pool:
        assert 1 not in manager.pool
        assert 2 in manager.pool
    else:
        assert (10, 20) in manager.pool

    # Calling free_resources() twice must be idempotent.
    manager.free_resources(req1)

    # Completed request in update_resources() frees start_index in both modes,
    # and drops the private pool entry in private mode.
    req2 = SimpleNamespace(request_id=2, state=LlmRequestState.GENERATION_COMPLETE)
    batch = SimpleNamespace(all_requests=lambda: [req2])
    manager.update_resources(batch)
    assert 2 not in manager.start_index
    if not is_public_pool:
        assert 2 not in manager.pool
    else:
        assert (10, 20) in manager.pool

    # Reusing a freed request_id must index the new prompt from position 0.
    manager.get_draft_tokens(prefix=[90, 91, 92, 93], request_id=1, max_sequence_length=100)
    draft = manager.get_draft_tokens(prefix=[5, 90, 91], request_id=1, max_sequence_length=100)
    assert draft == [92, 93]

    # shutdown() releases all state while keeping the manager reusable.
    manager.shutdown()
    assert manager.pool == {}
    assert manager.start_index == {}


@pytest.mark.cpu_only
def test_ngram_drafter_sorts_batch_idx_zero_first():
    spec_config = NGramDecodingConfig(
        max_draft_len=2,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=True,
    )
    manager = NGramPoolManager(spec_config=spec_config, max_num_requests=4)
    drafter = NGramDrafter(spec_config=spec_config, ngram_pool_manager=manager)

    # Batch slot 0 has a larger request_id than batch slot 1; because 0 is falsy,
    # `py_batch_idx or request_id` previously sorted slot 0 after slot 1.
    req_slot_0 = SimpleNamespace(
        request_id=100,
        py_batch_idx=0,
        py_orig_prompt_len=4,
        py_max_new_tokens=16,
        py_draft_tokens=[],
        get_tokens=lambda beam: [10, 20, 30, 40],
    )
    req_slot_1 = SimpleNamespace(
        request_id=1,
        py_batch_idx=1,
        py_orig_prompt_len=3,
        py_max_new_tokens=16,
        py_draft_tokens=[],
        get_tokens=lambda beam: [99, 10, 20],
    )
    req_unassigned = SimpleNamespace(
        request_id=0,
        py_batch_idx=None,
        py_orig_prompt_len=3,
        py_max_new_tokens=16,
        py_draft_tokens=[],
        get_tokens=lambda beam: [88, 10, 20],
    )

    visited: list[int] = []
    orig_get_draft_tokens = manager.get_draft_tokens

    def _recording_get_draft_tokens(prefix, request_id, max_sequence_length):
        visited.append(request_id)
        return orig_get_draft_tokens(prefix, request_id, max_sequence_length)

    manager.get_draft_tokens = _recording_get_draft_tokens
    batch = SimpleNamespace(generation_requests=[req_unassigned, req_slot_1, req_slot_0])
    drafter.prepare_draft_tokens(batch)

    assert visited == [100, 1, 0]
    # Because slot 0 ran first, slot 1 sees the (10, 20) -> (30, 40) pattern slot 0 indexed.
    assert req_slot_1.py_draft_tokens == [30, 40]
    assert req_unassigned.py_draft_tokens == [30, 40]


if __name__ == "__main__":
    unittest.main()
