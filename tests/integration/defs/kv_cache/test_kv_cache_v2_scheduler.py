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
"""Integration tests for KVCacheV2Scheduler.

Tests cover: basic correctness (V2 vs V1), token budget limits, chunked prefill,
eviction, LoRA/PEFT, MTP draft tokens, block reuse, and overlap scheduler.
"""

import gc

import pytest
import torch

from tensorrt_llm import LLM
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm.executor import request as executor_request
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    SamplingParams,
    SchedulerConfig,
)

from ..conftest import llm_models_root, skip_pre_hopper

# ---------------------------------------------------------------------------
# Shared prompts
# ---------------------------------------------------------------------------
# Short prompts chosen for deterministic, short answers (temperature=0).
SHORT_PROMPTS = [
    "What is 2+2? Answer in one number.",
    "Capital of France? One word.",
    "Largest planet in our solar system? One word.",
    "Who wrote Romeo and Juliet? One name.",
    "Boiling point of water in Celsius? One number.",
    "Language spoken in Brazil? One word.",
    "Name a mammal that can fly. One word.",
    "Largest ocean on Earth? One word.",
    "How many continents are there? One number.",
    "First prime number? One digit.",
]

MEDIUM_PROMPTS = [
    "Describe the process of photosynthesis in detail, including the light-dependent and light-independent reactions.",
    "Explain the theory of general relativity and its implications for our understanding of space and time.",
    "Discuss the major causes and consequences of the French Revolution in European history.",
    "Compare and contrast the economic systems of capitalism and socialism with real-world examples.",
    "Describe the structure and function of DNA, including how it replicates and how mutations occur.",
]

SHARED_PREFIX_PROMPTS = [
    "The following is a summary of a scientific paper about climate change. "
    "Please answer the question below.\nQuestion: What is the main finding?",
    "The following is a summary of a scientific paper about climate change. "
    "Please answer the question below.\nQuestion: What methodology was used?",
    "The following is a summary of a scientific paper about climate change. "
    "Please answer the question below.\nQuestion: What are the limitations?",
    "The following is a summary of a scientific paper about climate change. "
    "Please answer the question below.\nQuestion: How does this compare to prior work?",
    "The following is a summary of a scientific paper about climate change. "
    "Please answer the question below.\nQuestion: What future research is suggested?",
]

# Construct a long prompt (~500 tokens) by repeating text
_LONG_BLOCK = (
    "Artificial intelligence has transformed many industries. "
    "From healthcare to finance, AI systems are becoming increasingly capable. "
    "Machine learning models can now process vast amounts of data. "
    "Natural language processing enables computers to understand human language. "
    "Computer vision allows machines to interpret visual information. "
)

# Cover both BOS and the longer prefix shared by the two "Largest ..." prompts.
# The source spans two blocks, so V1 keeps the first block available when
# copying partial matches. It also fits the token-budget test's prefill limit.
SHORT_PROMPT_WARMUP = f"{SHORT_PROMPTS[2]} {_LONG_BLOCK}"

LONG_PROMPT = _LONG_BLOCK * 12 + "\nBased on the above, summarize the key themes."

# Eviction prompt (~1000 tokens ≈ 32 blocks). Used by chunked-prefill eviction tests
# where chunking naturally creates high concurrency.
EVICTION_PROMPT = _LONG_BLOCK * 24 + "\nSummarize the key themes in one paragraph."

# Short eviction prompts (~307 tokens ≈ 10 blocks each). Used by non-chunked eviction
# tests to allow high concurrency: 12 concurrent × 10 blocks = 120 > 96 GPU blocks.
# Unique PREFIX prevents block_reuse from sharing blocks (radix tree is prefix-based).
EVICTION_PROMPTS_SHORT = [
    f"Topic {i}: " + _LONG_BLOCK * 6 + "\nSummarize the key themes." for i in range(16)
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# Compared V2 runs pin MAX_UTILIZATION, the policy V2 runs unless GUARANTEED_NO_EVICT is set explicitly.
_V2_SCHEDULER_CONFIG = SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION")

# These functional tests construct V1 and V2 LLMs back-to-back. Cap each KV pool
# at ~256 MiB instead of using the 90% default to reduce allocator pressure
# during teardown (Llama-3.2-1B uses ~32 KiB of KV cache per token).
_LLAMA_KV_CACHE_MAX_TOKENS = 8192

# Bound captured CUDA graph batch sizes to the prompt counts used here so each
# comparison does not capture graphs for unused large batch sizes.
_LLAMA_CUDA_GRAPH_CONFIG = CudaGraphConfig(batch_sizes=[1, 2, 4, 8, 12])
_LORA_CUDA_GRAPH_CONFIG = CudaGraphConfig(batch_sizes=[1, 2, 4])
_MTP_CUDA_GRAPH_CONFIG = CudaGraphConfig(batch_sizes=[1, 2, 4, 8, 16])

# ---------------------------------------------------------------------------
# Eviction test parameters.
# Goal: CUDA graph warmup passes AND runtime triggers scheduler eviction.
#
# Model: Llama-3.2-1B (max_position_embeddings=131072, tokens_per_block=32)
# Per-block KV: 16 layers × 8 heads × 64 dim × 2(K+V) × 2(bf16) × 32 = 1 MB
#
# max_seq_len=2048  → per-request max 64 blocks. Caps warmup long dummy.
# max_tokens=3072   → 96 GPU blocks. Warmup: 11 short (11) + 1 long (65) = 76 < 96 ✓
# host_cache_size=32MB → 32 host blocks. Total = 96+32 = 128 blocks.
# max_batch_size=12  → high concurrency.
#
# Non-chunked tests use EVICTION_PROMPTS_SHORT (~256 tokens = 8 blocks each).
# 12 concurrent × 8 blocks = 96 = GPU pool, so any gen growth → eviction.
# Chunked tests use EVICTION_PROMPT (~1189 tokens) where chunking creates
# natural concurrency pressure with incremental block allocation.
# ---------------------------------------------------------------------------
_EVICT_MAX_SEQ_LEN = 2048
_EVICT_MAX_TOKENS = 3072
_EVICT_HOST_CACHE_SIZE = 32 * 1024 * 1024  # 32 MiB
_EVICT_MAX_BATCH_SIZE = 12


def _assert_all_completed(outputs, expected_count=None):
    """Assert all outputs have non-empty generated text."""
    if expected_count is not None:
        assert len(outputs) == expected_count
    for i, out in enumerate(outputs):
        assert len(out.outputs) > 0, f"Output {i} has no outputs"
        assert len(out.outputs[0].token_ids) > 0, f"Output {i} has empty token_ids"


def _assert_outputs_match(outputs_a, outputs_b, label_a="A", label_b="B"):
    """Assert two output lists produce identical tokens and text."""
    assert len(outputs_a) == len(outputs_b), (
        f"Output count mismatch: {label_a}={len(outputs_a)}, {label_b}={len(outputs_b)}"
    )
    for i, (oa, ob) in enumerate(zip(outputs_a, outputs_b)):
        assert (
            oa.outputs[0].token_ids == ob.outputs[0].token_ids
            and oa.outputs[0].text == ob.outputs[0].text
        ), (
            f"Prompt {i}: {label_a} vs {label_b} outputs differ.\n"
            f"{label_a} token IDs: {oa.outputs[0].token_ids}\n"
            f"{label_b} token IDs: {ob.outputs[0].token_ids}\n"
            f"{label_a}: {oa.outputs[0].text[:500]}\n"
            f"{label_b}: {ob.outputs[0].text[:500]}"
        )


def _generate_at_scheduler_boundary(llm, prompts, sampling_params, **generate_kwargs):
    """Submit prompts at a PyExecutor scheduler boundary in single-process mode.

    When running single-process, submitting prompts sequentially via
    ``llm.generate()`` races with the background executor loop and can split
    the initial batch differently between V1 and V2 runs. Holding the scheduler
    with ``control_action()`` until every comparison prompt is queued gives
    both cache managers the same pending prompts on their first fetch while
    preserving all production scheduling and exact output assertions.
    """
    engine = getattr(getattr(llm, "_executor", None), "engine", None)
    control_action = getattr(engine, "control_action", None)
    if len(prompts) <= 1 or not callable(control_action):
        return llm.generate(prompts, sampling_params=sampling_params, **generate_kwargs)
    with control_action():
        futures = [
            llm.generate_async(
                prompt,
                sampling_params=sampling_params,
                streaming=False,
                **generate_kwargs,
            )
            for prompt in prompts
        ]
    return [future.result() for future in futures]


def _run_v1_v2_compare(
    model_path,
    prompts,
    sampling_params,
    kv_extra=None,
    *,
    assert_outputs_match=True,
    warmup_prompt=None,
    v2_scheduler_config=None,
    v2_check=None,
    **llm_kwargs,
):
    """Run same prompts on V1 and V2; optionally assert identical output.

    Args:
        model_path: HF model path.
        prompts: List of prompt strings.
        sampling_params: SamplingParams (should use temperature=0.0).
        kv_extra: Extra kwargs for both V1 and V2 KvCacheConfig (e.g. enable_block_reuse).
        assert_outputs_match: If True, assert V1 and V2 outputs are identical (tokens and text).
            Set False for MTP/speculative tests where scheduler differences can diverge.
        warmup_prompt: Optional prompt to complete before the compared batch, so
            both managers have a reusable source prefix available.
        v2_scheduler_config: Optional V2 scheduler configuration. Defaults to
            MAX_UTILIZATION with prefix-aware scheduling enabled.
        v2_check: Optional callable run on the V2 LLM after the compared batch.
        **llm_kwargs: Extra kwargs for both V1 and V2 LLM (e.g. max_num_tokens).
    """
    kv_extra = kv_extra or {}

    def generate_outputs(llm):
        warmup_outputs = None
        if warmup_prompt is not None:
            # V1 publishes partial source blocks when the request is released;
            # V2 publishes them when context finishes. Complete the same request
            # first so reuse comparisons start with the same cached prefix.
            warmup_outputs = llm.generate(
                [warmup_prompt], sampling_params=SamplingParams(max_tokens=1, temperature=0.0)
            )
            _assert_all_completed(warmup_outputs, expected_count=1)
            assert warmup_outputs[0].cached_tokens == 0
        return (
            _generate_at_scheduler_boundary(llm, prompts, sampling_params),
            warmup_outputs,
        )

    outputs_v1 = None
    warmup_v1 = None
    if assert_outputs_match:
        kv_v1 = KvCacheConfig(use_kv_cache_manager_v2=False, **kv_extra)
        with LLM(model_path, kv_cache_config=kv_v1, **llm_kwargs) as llm:
            outputs_v1, warmup_v1 = generate_outputs(llm)
        gc.collect()
        torch.cuda.empty_cache()

    kv_v2 = KvCacheConfig(use_kv_cache_manager_v2=True, **kv_extra)
    if v2_scheduler_config is None:
        v2_scheduler_config = _V2_SCHEDULER_CONFIG
    with LLM(
        model_path, kv_cache_config=kv_v2, scheduler_config=v2_scheduler_config, **llm_kwargs
    ) as llm:
        outputs_v2, warmup_v2 = generate_outputs(llm)
        if v2_check is not None:
            v2_check(llm)

    _assert_all_completed(outputs_v2, expected_count=len(prompts))
    if assert_outputs_match:
        _assert_all_completed(outputs_v1, expected_count=len(prompts))
        if warmup_prompt is not None:
            _assert_outputs_match(warmup_v1, warmup_v2, "V1 warmup", "V2 warmup")
            cached_tokens = [output.cached_tokens for output in outputs_v1]
            assert all(count > 0 for count in cached_tokens)
            assert cached_tokens == [output.cached_tokens for output in outputs_v2], (
                "V1 and V2 must compare the same reused prompt tokens"
            )
        _assert_outputs_match(outputs_v1, outputs_v2, "V1", "V2")
    return outputs_v1, outputs_v2


def _run_eviction_test(
    model_path,
    prompts,
    sampling_params,
    *,
    enable_block_reuse=False,
    enable_chunked_prefill=False,
    max_num_tokens=2048,
    disable_overlap_scheduler=None,
):
    """Run eviction test: V1 vs V2 comparison with _EVICT_* memory constraints.

    Both V1 and V2 are run with identical tight-memory configs to trigger
    eviction, then greedy outputs are compared for correctness.

    Args:
        model_path: HF model path.
        prompts: List of prompt strings.
        sampling_params: SamplingParams.
        enable_block_reuse: Whether to enable block reuse.
        enable_chunked_prefill: Whether to enable chunked prefill.
        max_num_tokens: Max num tokens for the LLM.
        disable_overlap_scheduler: If not None, set disable_overlap_scheduler.
    """
    kv_extra = dict(
        max_tokens=_EVICT_MAX_TOKENS,
        enable_block_reuse=enable_block_reuse,
        host_cache_size=_EVICT_HOST_CACHE_SIZE,
    )
    llm_kwargs = dict(
        max_batch_size=_EVICT_MAX_BATCH_SIZE,
        max_seq_len=_EVICT_MAX_SEQ_LEN,
        max_num_tokens=max_num_tokens,
        cuda_graph_config=_LLAMA_CUDA_GRAPH_CONFIG,
        enable_autotuner=False,
    )
    if enable_chunked_prefill:
        llm_kwargs["enable_chunked_prefill"] = True
    if disable_overlap_scheduler is not None:
        llm_kwargs["disable_overlap_scheduler"] = disable_overlap_scheduler

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        return _run_v1_v2_compare(
            model_path, prompts, sampling_params, kv_extra=kv_extra, **llm_kwargs
        )


# ===========================================================================
# Functional tests on Llama-3.2-1B
# ===========================================================================
# Each comparison constructs stateful V1 and V2 engines back-to-back. Keep
# their MPI workers private so engine state cannot leak across comparisons.
@pytest.mark.private_mpi_session
class TestKVCacheV2Llama:
    """Functional tests for V2 scheduler using Llama-3.2-1B (1 GPU)."""

    MODEL_PATH = f"{llm_models_root()}/llama-3.2-models/Llama-3.2-1B"

    def _compare(
        self,
        prompts,
        max_tokens=32,
        kv_extra=None,
        *,
        single_process=True,
        **llm_kwargs,
    ):
        """Run V1 vs V2 with greedy sampling; assert outputs match."""
        kv_extra = {
            "max_tokens": _LLAMA_KV_CACHE_MAX_TOKENS,
            **(kv_extra or {}),
        }
        llm_kwargs.setdefault("max_batch_size", _EVICT_MAX_BATCH_SIZE)
        llm_kwargs.setdefault("cuda_graph_config", _LLAMA_CUDA_GRAPH_CONFIG)
        llm_kwargs.setdefault("enable_autotuner", False)
        if single_process:
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
                return _run_v1_v2_compare(
                    self.MODEL_PATH,
                    prompts,
                    SamplingParams(max_tokens=max_tokens, temperature=0.0),
                    kv_extra=kv_extra,
                    **llm_kwargs,
                )
        return _run_v1_v2_compare(
            self.MODEL_PATH,
            prompts,
            SamplingParams(max_tokens=max_tokens, temperature=0.0),
            kv_extra=kv_extra,
            **llm_kwargs,
        )

    # Basic greedy — V2 matches V1 (kept on default multi-process IPC worker path)
    def test_v2_vs_v1_basic(self):
        self._compare(
            SHORT_PROMPTS[:5],
            warmup_prompt=SHORT_PROMPT_WARMUP,
            single_process=False,
        )

    # Token budget limited — V2 matches V1
    def test_token_budget_limited(self):
        max_num_tokens = 64
        _, outputs_v2 = self._compare(
            SHORT_PROMPTS,
            max_num_tokens=max_num_tokens,
            warmup_prompt=SHORT_PROMPT_WARMUP,
            # V1's scheduling estimate counts only full-block reuse. Match its
            # budget accounting to avoid comparing different batch shapes;
            # actual partial reuse remains enabled in both managers.
            v2_scheduler_config=SchedulerConfig(
                capacity_scheduler_policy="MAX_UTILIZATION", enable_prefix_aware_scheduling=False
            ),
        )
        # Reuse must leave enough context work to exercise the token budget.
        assert (
            sum(len(output.prompt_token_ids) - output.cached_tokens for output in outputs_v2)
            > max_num_tokens
        )

    # Chunked prefill — V2 matches V1
    def test_chunked_prefill(self):
        self._compare([LONG_PROMPT], max_tokens=64, enable_chunked_prefill=True, max_num_tokens=128)

    # Chunked prefill multi-request — V2 matches V1
    def test_chunked_prefill_multi_request(self):
        self._compare(
            MEDIUM_PROMPTS,
            max_tokens=64,
            # V2 publishes partial source blocks during context; V1 waits until
            # the request is released to publish them.
            # Disable reuse so both managers compute the same prompt tokens for this
            # output comparison.
            kv_extra={"enable_block_reuse": False},
            enable_chunked_prefill=True,
            max_num_tokens=256,
        )

    # Eviction — V2 matches V1 under tight memory
    @pytest.mark.parametrize("use_cuda_graph", [True, False], ids=["cuda_graph", "no_cuda_graph"])
    def test_eviction(self, use_cuda_graph):
        sampling_params = SamplingParams(max_tokens=64, temperature=0.0)
        if use_cuda_graph:
            _run_eviction_test(
                self.MODEL_PATH,
                EVICTION_PROMPTS_SHORT,
                sampling_params,
            )
        else:
            # No cuda graph + tight memory: V1/V2 scheduling can diverge,
            # so only assert both complete.
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
                _run_v1_v2_compare(
                    self.MODEL_PATH,
                    SHORT_PROMPTS,
                    sampling_params,
                    kv_extra={"max_tokens": 288, "enable_block_reuse": False},
                    max_batch_size=4,
                    max_num_tokens=256,
                    cuda_graph_config=None,
                    enable_autotuner=False,
                    assert_outputs_match=False,
                )

    # GUARANTEED_NO_EVICT — V2 matches V1 in a pool smaller than max_seq_len, and
    # a request that can never fit fails alone.
    def test_guaranteed_no_evict(self):
        def a_request_that_can_never_fit_fails_alone(llm):
            # Only the completion budget rejects a request on V2 here, so this
            # also shows the compared run used the policy, not a fallback.
            doomed = llm.generate_async(
                SHORT_PROMPTS[0], SamplingParams(max_tokens=_EVICT_MAX_SEQ_LEN, temperature=0.0)
            )
            fits = llm.generate_async(
                SHORT_PROMPTS[0], SamplingParams(max_tokens=16, temperature=0.0)
            )
            with pytest.raises(RequestError, match="exceeds its capacity"):
                doomed.result()
            _assert_all_completed([fits.result()], expected_count=1)

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
            _run_v1_v2_compare(
                self.MODEL_PATH,
                EVICTION_PROMPTS_SHORT,
                SamplingParams(max_tokens=64, temperature=0.0),
                kv_extra=dict(max_tokens=1024, enable_block_reuse=False),
                v2_scheduler_config=SchedulerConfig(
                    capacity_scheduler_policy="GUARANTEED_NO_EVICT"
                ),
                v2_check=a_request_that_can_never_fit_fails_alone,
                max_batch_size=_EVICT_MAX_BATCH_SIZE,
                max_seq_len=_EVICT_MAX_SEQ_LEN,
                max_num_tokens=2048,
                cuda_graph_config=_LLAMA_CUDA_GRAPH_CONFIG,
                enable_autotuner=False,
            )

    # Batch size limited — V2 matches V1
    def test_batch_size_limited(self):
        self._compare(
            SHORT_PROMPTS,
            max_batch_size=2,
            max_num_tokens=8192,
            warmup_prompt=SHORT_PROMPT_WARMUP,
        )

    # Overlap / non-overlap scheduler — V2 matches V1
    @pytest.mark.parametrize("disable_overlap", [True, False], ids=["non_overlap", "overlap"])
    def test_overlap_scheduler(self, disable_overlap):
        self._compare(
            SHORT_PROMPTS[:5],
            disable_overlap_scheduler=disable_overlap,
            warmup_prompt=SHORT_PROMPT_WARMUP,
        )

    # Block reuse — V2 matches V1
    def test_block_reuse(self):
        tokens_per_block = 32
        prompts = [_LONG_BLOCK + prompt for prompt in SHARED_PREFIX_PROMPTS]
        outputs_v1, _ = self._compare(
            prompts,
            max_tokens=64,
            kv_extra={
                "tokens_per_block": tokens_per_block,
                "enable_block_reuse": True,
                "enable_partial_reuse": False,
            },
            warmup_prompt=prompts[0],
        )
        cached_tokens = [output.cached_tokens for output in outputs_v1]
        assert all(count > 0 and count % tokens_per_block == 0 for count in cached_tokens)

    # Partial block reuse — V2 matches V1
    def test_partial_block_reuse(self):
        tokens_per_block = 32
        # Extend the source past one block so its first block has a child. V1
        # then copies partial matches instead of consuming the source leaf,
        # keeping the shared prefix available to every compared request.
        outputs_v1, _ = self._compare(
            SHARED_PREFIX_PROMPTS,
            max_tokens=64,
            kv_extra={
                "tokens_per_block": tokens_per_block,
                "enable_block_reuse": True,
                "enable_partial_reuse": True,
            },
            warmup_prompt=f"{SHARED_PREFIX_PROMPTS[0]} {_LONG_BLOCK}",
        )
        cached_tokens = [output.cached_tokens for output in outputs_v1]
        # These requests share a prefix shorter than a block with the warmup,
        # but have different endings: a positive hit must be partial reuse.
        assert all(0 < count < tokens_per_block for count in cached_tokens[1:])

    # Chunked prefill + eviction — V2 matches V1
    def test_chunked_prefill_with_eviction(self):
        _run_eviction_test(
            self.MODEL_PATH,
            [EVICTION_PROMPT] * 16,
            SamplingParams(max_tokens=64, temperature=0.0),
            enable_chunked_prefill=True,
            max_num_tokens=256,
        )

    # Eviction + block reuse — V2 matches V1
    def test_eviction_with_block_reuse(self):
        _run_eviction_test(
            self.MODEL_PATH,
            EVICTION_PROMPTS_SHORT,
            SamplingParams(max_tokens=64, temperature=0.0),
            enable_block_reuse=True,
        )

    # Chunked prefill + eviction + block reuse — V2 matches V1
    @pytest.mark.private_mpi_session
    def test_chunked_prefill_eviction_block_reuse(self):
        _run_eviction_test(
            self.MODEL_PATH,
            EVICTION_PROMPTS_SHORT,
            SamplingParams(max_tokens=64, temperature=0.0),
            enable_block_reuse=True,
            enable_chunked_prefill=True,
            max_num_tokens=256,
        )

    # Eviction + overlap scheduler — V2 matches V1
    def test_eviction_overlap(self):
        _run_eviction_test(
            self.MODEL_PATH,
            EVICTION_PROMPTS_SHORT,
            SamplingParams(max_tokens=64, temperature=0.0),
            disable_overlap_scheduler=False,
        )


# ===========================================================================
# LoRA tests on llama-7b-hf
# ===========================================================================
# 8192 tokens use ~4 GiB for llama-7b-hf, enough for these functional tests
# without scaling the KV allocation with the GPU's available memory.
_LORA_KV_CACHE_MAX_TOKENS = 8192


@pytest.mark.private_mpi_session
@pytest.mark.skip_less_device_memory(40000)
class TestKVCacheV2LoRA:
    """LoRA tests for V2 scheduler using llama-7b-hf (1 GPU, >=40GB)."""

    MODEL_PATH = f"{llm_models_root()}/llama-models/llama-7b-hf"
    LORA_DIR = f"{llm_models_root()}/llama-models/luotuo-lora-7b-0.1"
    LORA_CONFIG = LoraConfig(
        lora_dir=[LORA_DIR],
        max_lora_rank=8,
        max_loras=1,
        max_cpu_loras=1,
        lora_target_modules=["attn_q", "attn_k", "attn_v"],
    )

    def _run_v1_v2_lora(
        self,
        prompts,
        expected_count=None,
        sampling_params=None,
        kv_extra=None,
        label_suffix="",
        *,
        single_process=True,
        **llm_kwargs,
    ):
        """Run V1 then V2 with LoRA; assert outputs match."""
        if expected_count is None:
            expected_count = len(prompts)
        if sampling_params is None:
            sampling_params = SamplingParams(max_tokens=32, temperature=0.0)
        if kv_extra is None:
            kv_extra = {
                "max_tokens": _LORA_KV_CACHE_MAX_TOKENS,
                "free_gpu_memory_fraction": 0.4,
            }
        llm_kwargs.setdefault("max_batch_size", max(4, len(prompts)))
        llm_kwargs.setdefault("cuda_graph_config", _LORA_CUDA_GRAPH_CONFIG)
        llm_kwargs.setdefault("enable_autotuner", False)
        lora_request = executor_request.LoRARequest("lora-0", 0, self.LORA_DIR)

        def _execute():
            kv_v1 = KvCacheConfig(use_kv_cache_manager_v2=False, **kv_extra)
            with LLM(
                self.MODEL_PATH,
                kv_cache_config=kv_v1,
                lora_config=self.LORA_CONFIG,
                **llm_kwargs,
            ) as llm:
                outputs_v1 = _generate_at_scheduler_boundary(
                    llm,
                    prompts,
                    sampling_params,
                    lora_request=lora_request,
                )
            gc.collect()
            torch.cuda.empty_cache()

            kv_v2 = KvCacheConfig(use_kv_cache_manager_v2=True, **kv_extra)
            with LLM(
                self.MODEL_PATH,
                kv_cache_config=kv_v2,
                scheduler_config=_V2_SCHEDULER_CONFIG,
                lora_config=self.LORA_CONFIG,
                **llm_kwargs,
            ) as llm:
                outputs_v2 = _generate_at_scheduler_boundary(
                    llm,
                    prompts,
                    sampling_params,
                    lora_request=lora_request,
                )
            return outputs_v1, outputs_v2

        if single_process:
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
                outputs_v1, outputs_v2 = _execute()
        else:
            outputs_v1, outputs_v2 = _execute()

        _assert_all_completed(outputs_v1, expected_count=expected_count)
        _assert_all_completed(outputs_v2, expected_count=expected_count)
        _assert_outputs_match(
            outputs_v1,
            outputs_v2,
            f"V1-LoRA{label_suffix}",
            f"V2-LoRA{label_suffix}",
        )

    # Single LoRA adapter — V2 matches V1 (kept on default multi-process IPC worker path)
    def test_lora_v2(self):
        self._run_v1_v2_lora(SHORT_PROMPTS[:3], single_process=False)

    # LoRA adapter swapping — V2 matches V1
    def test_lora_multi_adapter_v2(self):
        sampling_params = SamplingParams(max_tokens=32, temperature=0.0)
        lora_request = executor_request.LoRARequest("lora-0", 0, self.LORA_DIR)

        def _run_multi_adapter(kv_config, **extra_llm_kwargs):
            with LLM(
                self.MODEL_PATH,
                kv_cache_config=kv_config,
                lora_config=self.LORA_CONFIG,
                max_batch_size=4,
                cuda_graph_config=_LORA_CUDA_GRAPH_CONFIG,
                enable_autotuner=False,
                **extra_llm_kwargs,
            ) as llm:
                out_lora = _generate_at_scheduler_boundary(
                    llm,
                    SHORT_PROMPTS[:2],
                    sampling_params,
                    lora_request=lora_request,
                )
                out_base = _generate_at_scheduler_boundary(
                    llm,
                    SHORT_PROMPTS[2:4],
                    sampling_params,
                )
            return out_lora, out_base

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
            outs_v1 = _run_multi_adapter(
                KvCacheConfig(
                    use_kv_cache_manager_v2=False,
                    max_tokens=_LORA_KV_CACHE_MAX_TOKENS,
                    free_gpu_memory_fraction=0.4,
                ),
            )
            gc.collect()
            torch.cuda.empty_cache()
            outs_v2 = _run_multi_adapter(
                KvCacheConfig(
                    use_kv_cache_manager_v2=True,
                    max_tokens=_LORA_KV_CACHE_MAX_TOKENS,
                    free_gpu_memory_fraction=0.4,
                ),
                scheduler_config=_V2_SCHEDULER_CONFIG,
            )

        for label, v1, v2, count in [
            ("LoRA", outs_v1[0], outs_v2[0], 2),
            ("base", outs_v1[1], outs_v2[1], 2),
        ]:
            _assert_all_completed(v1, expected_count=count)
            _assert_all_completed(v2, expected_count=count)
            _assert_outputs_match(v1, v2, f"V1-{label}", f"V2-{label}")

    # LoRA + chunked prefill — V2 matches V1
    def test_lora_chunked_prefill(self):
        self._run_v1_v2_lora(
            MEDIUM_PROMPTS[:3],
            enable_chunked_prefill=True,
            max_num_tokens=128,
            label_suffix="-chunked",
        )

    # LoRA + eviction — V2 matches V1
    # NOTE: does not exercise eviction despite its name. The KV pool is large
    # enough that nothing is evicted, so the only assertion is V1/V2 output
    # equality, same as the other LoRA tests. Not in any test list until it is
    # rewritten to size the pool so blocks are evicted, and to assert that.
    def test_lora_eviction(self):
        self._run_v1_v2_lora(
            SHORT_PROMPTS,
            expected_count=10,
            sampling_params=SamplingParams(max_tokens=64, temperature=0.0),
            kv_extra={
                "free_gpu_memory_fraction": 0.2,
                "host_cache_size": 64 * 1024 * 1024,  # 64 MiB host tier
            },
            max_batch_size=8,
            label_suffix="-evict",
        )


# ===========================================================================
# MTP tests on DeepSeek-V3-Lite (2 GPUs)
# ===========================================================================
@skip_pre_hopper
@pytest.mark.skip_less_device_memory(60000)
@pytest.mark.skip_less_device(2)
class TestKVCacheV2DSv3Lite:
    """MTP speculative decoding tests with V2 scheduler on DeepSeek-V3-Lite (2 GPUs)."""

    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V3-Lite/bf16"
    TP_SIZE = 2

    def _compare(self, prompts, max_tokens=32, kv_extra=None, **llm_kwargs):
        """Run V1 vs V2 with MTP; assert both complete (match not asserted — MTP can diverge)."""
        if kv_extra is None:
            kv_extra = {"free_gpu_memory_fraction": 0.3}
        llm_kwargs.setdefault("max_batch_size", max(16, len(prompts)))
        llm_kwargs.setdefault("max_num_tokens", 8192)
        llm_kwargs.setdefault("cuda_graph_config", _MTP_CUDA_GRAPH_CONFIG)
        llm_kwargs.setdefault("enable_autotuner", False)
        sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        return _run_v1_v2_compare(
            self.MODEL_PATH,
            prompts,
            sampling_params,
            kv_extra=kv_extra,
            speculative_config=MTPDecodingConfig(max_draft_len=2),
            tensor_parallel_size=self.TP_SIZE,
            assert_outputs_match=False,
            **llm_kwargs,
        )

    # MTP draft tokens — both V1 and V2 complete (MTP can diverge)
    def test_mtp_draft_tokens(self):
        self._compare(SHORT_PROMPTS[:5])

    # MTP + chunked prefill — both V1 and V2 complete
    def test_mtp_chunked_draft_tokens(self):
        self._compare([LONG_PROMPT], enable_chunked_prefill=True, max_num_tokens=256)

    def test_mtp_eviction(self):
        # Eviction parameters for DeepSeek-V3-Lite MTP (tokens_per_block=32):
        # max_seq_len=512   → per-request max 16 blocks. Caps warmup dummy.
        # max_tokens=8192   → 256 GPU blocks.
        #   Warmup: 15 short(1 block) + 1 long(16 blocks) = 31 < 256 ✓
        # 40 prompts, gen=256 → 16 concurrent × ~9 blocks = 144 at peak.
        #   With draft KV doubling pressure → eviction expected.
        # host_cache_size=512MB → host tier for evicted blocks.
        self._compare(
            SHORT_PROMPTS * 4,  # 40 prompts for memory pressure
            max_tokens=256,  # longer generation to fill KV pool
            kv_extra={
                "free_gpu_memory_fraction": 0.3,
                "max_tokens": 4096,  # constrain KV pool to ~128 blocks
                "host_cache_size": 512 * 1024 * 1024,  # 512 MiB host tier
            },
            max_batch_size=16,
            max_num_tokens=4096,
            max_seq_len=512,  # cap warmup dummy request size
        )
