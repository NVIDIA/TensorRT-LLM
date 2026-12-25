# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM
from utils.llm_data import llm_models_root
from utils.util import similar

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.speculative.utils import (
    get_draft_len_for_batch_size,
    resolve_draft_len,
    update_draft_len,
)
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    DraftTargetDecodingConfig,
    KvCacheConfig,
    NGramDecodingConfig,
)
from tensorrt_llm.llmapi.llm_args import PARDDecodingConfig


def _build_tiny_llama_dir(
    tmp_path: Path, name: str = "target", num_layers: int = 2, save_weights: bool = False
) -> Path:
    model_dir = tmp_path / name
    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=256,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    if save_weights:
        torch.manual_seed(42)
        hf_model = HFLlamaForCausalLM(config).to(torch.bfloat16)
        hf_model.save_pretrained(model_dir)
        del hf_model
    else:
        config.save_pretrained(model_dir)
    return model_dir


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


# # ============================================================================
# # Fixture: Force single-worker mode (only for tests that use mocking)
# # ============================================================================
@pytest.fixture(scope="function")
def enforce_single_worker(monkeypatch):
    """Mock functions don't work with multiple processes, so we enforce single worker."""
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    yield


# # ============================================================================
# # test 1:  Generation correctness check
# # ============================================================================
@pytest.mark.parametrize(
    "drafter_type,schedule",
    [
        pytest.param("ngram", {1: 3, 4: 2, 8: 1}, marks=pytest.mark.post_merge),
        ("model_drafter", {1: 3, 4: 2, 8: 1}),
    ],
)
def test_correctness_across_batch_sizes(
    enforce_single_worker,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    drafter_type: str,
    schedule: dict[int, int],
):
    max_batch_size = 8
    max_draft_len = max(schedule.values())  # Use max from schedule

    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False,
        enable_partial_reuse=False,
        max_tokens=1024,
        use_kv_cache_manager_v2=True,
    )

    if drafter_type == "model_drafter":
        # The model_drafter branch asserts runtime schedule transitions across
        # shrinking batch sizes rather than pretrained text quality, so tiny
        # target + draft checkpoints exercise the exact same DraftTarget path.
        target_model = _build_tiny_llama_dir(tmp_path, "target", num_layers=2, save_weights=True)
        draft_model = _build_tiny_llama_dir(tmp_path, "draft", num_layers=1, save_weights=True)
        llm_common_config = dict(
            model=target_model,
            backend="pytorch",
            attn_backend="TRTLLM",
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 4, 8]),
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            max_seq_len=128,
            max_num_tokens=256,
            skip_tokenizer_init=True,
        )
        spec_config = DraftTargetDecodingConfig(
            max_draft_len=max_draft_len,
            speculative_model=str(draft_model),
            draft_len_schedule=schedule,
        )
        prompts = [[1, 3, 5, 7]] * max_batch_size
        sampling_params_list = [
            SamplingParams(
                max_tokens=max_tokens,
                temperature=0,
                seed=42,
                ignore_eos=True,
                end_id=-1,
                top_k=1,
                top_p=1.0,
            )
            for max_tokens in [4] * 4 + [8] * 3 + [12]
        ]

        llm_with_schedule = LLM(**llm_common_config, speculative_config=spec_config)
        runtime_schedule: list[tuple[int, int]] = []
        try:
            assert isinstance(llm_with_schedule._executor, BaseWorker)
            executor = llm_with_schedule._executor.engine
            assert executor is not None
            original_handle_dynamic_draft_len = executor._handle_dynamic_draft_len

            def instrumented_handle_dynamic_draft_len(scheduled_batch):
                original_handle_dynamic_draft_len(scheduled_batch)
                runtime_schedule.append((scheduled_batch.batch_size, executor.runtime_draft_len))

            monkeypatch.setattr(
                executor, "_handle_dynamic_draft_len", instrumented_handle_dynamic_draft_len
            )
            llm_with_schedule.generate(prompts, sampling_params_list)
        finally:
            llm_with_schedule.shutdown()
            del llm_with_schedule
            gc.collect(2)
            torch.cuda.empty_cache()

        for batch_size, runtime_draft_len in runtime_schedule:
            expected_draft_len = get_draft_len_for_batch_size(schedule, batch_size, max_draft_len)
            assert runtime_draft_len == expected_draft_len, (
                f"DraftTarget resolved batch size {batch_size} to draft length "
                f"{runtime_draft_len}, expected {expected_draft_len} from {schedule}"
            )

        runtime_transitions = [
            observation
            for index, observation in enumerate(runtime_schedule)
            if index == 0 or observation != runtime_schedule[index - 1]
        ]
        # Request admission and completion may skip exact batch-size thresholds.
        expected_draft_lengths = set(schedule.values())
        observed_draft_lengths = {draft_len for _, draft_len in runtime_schedule}
        assert expected_draft_lengths.issubset(observed_draft_lengths), (
            f"DraftTarget runtime schedule did not exercise draft lengths {expected_draft_lengths}: "
            f"got {runtime_transitions}"
        )
        return

    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_mem_gb < 20:
        pytest.skip(f"Not enough memory (need 20GB, have {total_mem_gb:.1f}GB)")

    models_path = llm_models_root()
    target_model = f"{models_path}/Qwen3/Qwen3-8B"
    llm_common_config = dict(
        model=target_model,
        backend="pytorch",
        attn_backend="TRTLLM",
        disable_overlap_scheduler=True,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 4, 8]),
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        max_num_tokens=1024,
    )
    spec_config = NGramDecodingConfig(
        max_draft_len=max_draft_len,
        max_matching_ngram_size=2,
        draft_len_schedule=schedule,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=False,
    )

    prompts = [
        "The capital of France is",
        "The president of the United States is",
        "Machine learning is",
        "The future of AI",
        "What is the capital of Australia?",
        "Explain in one sentence why the sky is blue.",
        "Who wrote the book 'Pride and Prejudice'?",
        "List three U.S. national holidays in the year 2025.",
    ]

    # Give each request different max_tokens so they finish at different times
    # This creates batch size transitions to test draft_len_schedule
    sampling_params_list = [
        SamplingParams(
            max_tokens=i + 3,
            temperature=0,
            seed=42,
            ignore_eos=True,  # Prevent early stopping differences
            top_k=1,
            top_p=1.0,
        )
        for i in range(len(prompts))
    ]

    # With dynamic draft_len_schedule
    llm_with_schedule = LLM(**llm_common_config, speculative_config=spec_config)
    try:
        results_with_schedule = llm_with_schedule.generate(prompts, sampling_params_list)
        generated_text_with_schedule = [result.outputs[0].text for result in results_with_schedule]
    finally:
        llm_with_schedule.shutdown()
        del llm_with_schedule
        gc.collect(2)
        torch.cuda.empty_cache()

    # Reference: spec decode with fixed max_draft_len (no schedule)
    spec_config_fixed = NGramDecodingConfig(
        max_draft_len=max_draft_len,
        max_matching_ngram_size=2,
        draft_len_schedule=None,  # No schedule - fixed draft length
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=False,
    )
    llm_fixed = LLM(**llm_common_config, speculative_config=spec_config_fixed)
    try:
        results_fixed = llm_fixed.generate(prompts, sampling_params_list)
        generated_text_fixed = [result.outputs[0].text for result in results_fixed]
    finally:
        llm_fixed.shutdown()
        del llm_fixed
        gc.collect(2)
        torch.cuda.empty_cache()

    # Verify correctness: spec decode with schedule should match spec decode without schedule
    for text_schedule, text_fixed in zip(generated_text_with_schedule, generated_text_fixed):
        assert similar(text_schedule, text_fixed), (
            f"{drafter_type} output with draft_len_schedule should match output with fixed draft_len. Got:\n"
            f"With schedule: {text_schedule}\n"
            f"Fixed:         {text_fixed}"
        )


# # ============================================================================
# # test 2:  Drafting side functionality check
# # ============================================================================
@pytest.mark.parametrize("draft_schedule", [{1: 5, 4: 4, 5: 3, 6: 2, 7: 1}])
def test_draft_len_schedule_functionality(
    enforce_single_worker, tmp_path: Path, draft_schedule: dict[int, int]
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    max_batch_size = 7
    target_model = _build_tiny_llama_dir(tmp_path, "target", num_layers=2)

    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False,
        enable_partial_reuse=False,
        max_tokens=1024,
        use_kv_cache_manager_v2=True,
    )

    llm_common_config = dict(
        model=target_model,
        backend="pytorch",
        attn_backend="TRTLLM",
        disable_overlap_scheduler=True,
        cuda_graph_config=None,
        max_batch_size=max_batch_size,
        kv_cache_config=kv_cache_config,
        max_seq_len=128,
        max_num_tokens=256,
        load_format="dummy",
        skip_tokenizer_init=True,
    )

    spec_config = NGramDecodingConfig(
        max_draft_len=5,
        max_matching_ngram_size=2,
        draft_len_schedule=draft_schedule,
    )
    prompts = [[1, 3, 5, 7, 9, 11] for _ in range(7)]
    # Give each request different max_tokens so they finish at different times
    # This creates batch size transitions: 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1
    sampling_params_list = [
        SamplingParams(
            max_tokens=6 * (i + 1),
            temperature=0,
            seed=42,
            ignore_eos=True,  # Prevent early stopping
            end_id=-1,
            top_k=1,
            top_p=1.0,
        )
        for i in range(7)
    ]

    llm_spec = LLM(**llm_common_config, speculative_config=spec_config)

    assert isinstance(llm_spec._executor, BaseWorker)
    executor = llm_spec._executor.engine
    assert executor is not None
    drafter = executor.drafter
    assert drafter is not None

    iteration_data = []
    # Store original methods
    original_update_max_total_draft_tokens = drafter.update_max_total_draft_tokens
    original_prepare_draft = drafter.prepare_draft_tokens
    original_should_use_spec_decode = drafter.should_use_spec_decode

    # 1. Mock should_use_spec_decode to always return True
    # This isolates draft_len_schedule testing from max_concurrency logic
    def mock_should_use_spec_decode(*args, **kwargs):
        return True  # Always allow speculation (draft_len_schedule controls it)

    drafter.should_use_spec_decode = mock_should_use_spec_decode

    # 2. Instrument update_max_total_draft_tokens to capture when draft_len changes
    def instrumented_update_max_total_draft_tokens(new_max_total_draft_tokens: int):
        batch_size_active = len(executor.active_requests)
        original_update_max_total_draft_tokens(new_max_total_draft_tokens)

        iteration_data.append(
            {
                "batch_size_active": batch_size_active,
                "drafter_max_draft_tokens": new_max_total_draft_tokens,
                "use_spec_decode": None,  # Will be filled after _prepare_and_schedule_batch completes
                "actual_draft_lens": [],  # Will be filled after prepare_draft_tokens
            }
        )

    drafter.update_max_total_draft_tokens = instrumented_update_max_total_draft_tokens

    # 3. Instrument prepare_draft_tokens - where actual draft tokens are produced
    def instrumented_prepare_draft(scheduled_batch, resource_manager):
        result = original_prepare_draft(scheduled_batch, resource_manager)

        if iteration_data and len(iteration_data) > 0:
            iteration_data[-1]["use_spec_decode"] = executor.use_spec_decode

            actual_draft_lens = []
            for req in scheduled_batch.generation_requests:
                draft_len = len(req.py_draft_tokens) if req.py_draft_tokens else 0
                actual_draft_lens.append(draft_len)

            iteration_data[-1]["actual_draft_lens"] = actual_draft_lens

        return result

    drafter.prepare_draft_tokens = instrumented_prepare_draft
    try:
        llm_spec.generate(prompts, sampling_params_list)
    finally:
        drafter.update_max_total_draft_tokens = original_update_max_total_draft_tokens
        drafter.prepare_draft_tokens = original_prepare_draft
        drafter.should_use_spec_decode = original_should_use_spec_decode
        drafter = None
        executor = None
        llm_spec.shutdown()
        del llm_spec
        gc.collect(2)
        torch.cuda.empty_cache()
    # ========================================================================
    # Verification Rule 1: batch_size_active → drafter_max_draft_tokens mapping
    # ========================================================================
    # Hardcoded expected mapping:
    # This matches what the authentic code does: len(executor.active_requests)
    expected_mapping = {
        1: 5,
        2: 5,
        3: 5,
        4: 4,
        5: 3,
        6: 2,
        7: 1,
    }

    assert iteration_data, "Expected at least one scheduled iteration"
    observed_draft_limits = {it["drafter_max_draft_tokens"] for it in iteration_data}
    assert observed_draft_limits >= set(draft_schedule.values()), (
        f"Expected draft limits {sorted(set(draft_schedule.values()))}, "
        f"got {sorted(observed_draft_limits)}"
    )
    for idx, it in enumerate(iteration_data):
        bs = it["batch_size_active"]
        drafter_tokens = it["drafter_max_draft_tokens"]

        expected = expected_mapping.get(bs, 0)
        assert drafter_tokens == expected, (
            f"Iter {idx}: batch_size_gen={bs} → expected {expected} tokens, got {drafter_tokens}"
        )

        if drafter_tokens == 0:
            assert not it["use_spec_decode"], (
                f"Iter {idx}: drafter_max_draft_tokens=0 but use_spec_decode={it['use_spec_decode']}"
            )

    # ========================================================================
    # Verification Rule 2: actual_draft_lens (req.py_draft_tokens) vs drafter_max_draft_tokens
    # ========================================================================
    # NGram drafting length is based on the n-gram context, so it can be
    # shorter than drafter_max_draft_tokens but never longer.
    for idx, it in enumerate(iteration_data):
        drafter_tokens = it["drafter_max_draft_tokens"]
        for req_idx, actual_len in enumerate(it["actual_draft_lens"]):
            assert actual_len <= drafter_tokens, (
                f"Iter {idx}, req {req_idx}: NGram produced {actual_len} > max {drafter_tokens}"
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("config_cls", [DraftTargetDecodingConfig, PARDDecodingConfig])
def test_draft_length_resolution_resyncs_dynamic_buffers(config_cls):
    config = config_cls(max_draft_len=3, speculative_model="dummy", draft_len_schedule={1: 3, 4: 2})
    engine = SimpleNamespace(
        spec_config=config,
        max_draft_len=3,
        max_total_draft_tokens=config.tokens_per_gen_step - 1,
    )
    requests = [
        SimpleNamespace(
            py_draft_tokens=[7, 8, 9] + [0] * (config.tokens_per_gen_step - 4),
            py_needs_onehot_draft_probs=False,
        )
        for _ in range(2)
    ]
    batch = SimpleNamespace(batch_size=2, generation_requests=requests)

    def resolve(**kwargs):
        return resolve_draft_len(config, batch, max_draft_len=3, static_draft_len=3, **kwargs)

    # Normal iteration selects K=2.
    assert update_draft_len(engine, batch) == 2
    assert all(request.py_draft_tokens[:2] == [7, 8] for request in requests)
    # Each explicit warmup shape resynchronizes the buffers and returns its
    # length, even when the batch size is unchanged.
    for draft_len in (0, 3, 1):
        assert resolve(draft_len=draft_len) == draft_len
        assert all(
            len(request.py_draft_tokens) == config.get_runtime_tokens_per_gen_step(draft_len) - 1
            for request in requests
        )
    assert resolve() == 2
    assert resolve(speculation_permanently_disabled=True) == 0
    assert all(request.py_draft_tokens == [] for request in requests)


@pytest.mark.cpu_only
def test_static_draft_length_resolution_preserves_proposals():
    request = SimpleNamespace(py_draft_tokens=[7], py_needs_onehot_draft_probs=False)
    batch = SimpleNamespace(batch_size=1, generation_requests=[request])

    assert resolve_draft_len(None, batch, max_draft_len=3, static_draft_len=5) == 5
    assert request.py_draft_tokens == [7]
    assert not request.py_needs_onehot_draft_probs


@pytest.mark.cpu_only
@pytest.mark.parametrize("schedule", [{4: 4, 8: 2, 32: 1}, {1: 4, 4: 2, 8: 0}, {4: 2}])
def test_drafter_draft_len_matches_schedule_upper_bounds(schedule):
    # Each key is the largest batch size that uses its draft length; past the
    # largest key speculation is off. The two-model path (Drafter) must pick
    # the same draft length as the one-model path.
    from tensorrt_llm._torch.speculative.drafter import Drafter

    drafter = SimpleNamespace(draft_len_schedule=schedule)
    max_draft_len = schedule[min(schedule)]
    for batch_size in range(1, 2 * max(schedule) + 1):
        expected = get_draft_len_for_batch_size(schedule, batch_size, max_draft_len)
        assert Drafter.get_draft_len_for_batch_size(drafter, batch_size) == expected

    if schedule == {4: 4, 8: 2, 32: 1}:
        got = [Drafter.get_draft_len_for_batch_size(drafter, bs) for bs in (1, 4, 5, 8, 9, 32, 33)]
        assert got == [4, 4, 2, 2, 1, 1, 0]

    # An empty batch (no active requests) keeps speculation off, as before.
    assert Drafter.get_draft_len_for_batch_size(drafter, 0) == 0
