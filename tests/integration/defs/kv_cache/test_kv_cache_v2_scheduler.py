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
"""Test the V2 scheduler with prefix reuse, eviction, LoRA and speculative decoding."""

import json
from collections.abc import Callable

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm.executor import request as executor_request
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    RequestOutput,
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
_V2_SCHEDULER_CONFIG = SchedulerConfig(capacity_scheduler_policy="MAX_UTILIZATION")

# Limit each KV pool to about 256 MiB for Llama-3.2-1B.
_LLAMA_KV_CACHE_MAX_TOKENS = 8192

# Capture graphs only for batch sizes that the tests use.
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
# Non-chunked prompts use 10 blocks each. Nine fit in the GPU pool.
# Each request needs 12 blocks after 64 decode tokens, so some requests must yield.
# Chunked tests use EVICTION_PROMPT (~1189 tokens) where chunking creates
# natural concurrency pressure with incremental block allocation.
# ---------------------------------------------------------------------------
_EVICT_MAX_SEQ_LEN = 2048
_EVICT_MAX_TOKENS = 3072
_EVICT_HOST_CACHE_SIZE = 32 * 1024 * 1024  # 32 MiB
_EVICT_MAX_BATCH_SIZE = 12


def _llama_recall_batch(count: int) -> tuple[list[str], list[list[int]]]:
    """Put a distinct code in the first chunk and ask for it in the last chunk."""
    # HF Llama-3.2-1B greedy decoding repeats each token pair in both BF16 and FP32.
    codes = [
        ("gold star", [6761, 6917]),
        ("blue sea", [6437, 9581]),
        ("purple flower", [25977, 23153]),
        ("tall tree", [16615, 5021]),
        ("happy day", [6380, 1938]),
        ("black cat", [3776, 8415]),
        ("brown dog", [14198, 5679]),
        ("pink rose", [18718, 16392]),
        ("green light", [6307, 3177]),
        ("red car", [2579, 1841]),
        ("dark forest", [6453, 13952]),
        ("open door", [1825, 6134]),
        ("fresh air", [7878, 3805]),
        ("yellow sun", [14071, 7160]),
        ("mountain lion", [16700, 40132]),
        ("orange juice", [19087, 23661]),
    ]
    assert 0 < count <= len(codes)
    prompts = []
    expected = []
    for phrase, pair in codes[:count]:
        prompts.append(f"Code:{(' ' + phrase) * 50}\n{_LONG_BLOCK * 4}\nCode:")
        expected.append(pair * 32)
    return prompts, expected


def _check_batch(
    outputs: RequestOutput | list[RequestOutput], expected_count: int
) -> list[RequestOutput]:
    """Check the completion status, generated token count and decoded text."""
    assert isinstance(outputs, list)
    assert len(outputs) == expected_count
    for result in outputs:
        assert result.finished
        assert len(result.outputs) == 1
        output = result.outputs[0]
        assert output.finish_reason in ("stop", "length")
        assert 0 < len(output.token_ids) <= result.sampling_params.max_tokens
        if output.finish_reason == "length":
            assert len(output.token_ids) == result.sampling_params.max_tokens
        assert result.tokenizer is not None
        assert output.text == result.tokenizer.decode(output.token_ids, skip_special_tokens=True)
    return outputs


def _generate_at_scheduler_boundary(llm, prompts, sampling_params, **generate_kwargs):
    """Queue each single-process batch before the scheduler fetches its first prompt."""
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


def _run_v2(
    model_path: str,
    prompts: list[str],
    sampling_params: SamplingParams,
    kv_extra: dict,
    *,
    warmup_prompt: str | None = None,
    scheduler_config: SchedulerConfig = _V2_SCHEDULER_CONFIG,
    check: Callable[[LLM], None] | None = None,
    **llm_kwargs,
) -> list[RequestOutput]:
    """Run the V2 scheduler and check prefix hits after an optional warmup."""
    kv_config = KvCacheConfig(use_kv_cache_manager_v2=True, **kv_extra)
    with LLM(
        model_path, kv_cache_config=kv_config, scheduler_config=scheduler_config, **llm_kwargs
    ) as llm:
        warmup_token = None
        if warmup_prompt is not None:
            warmup = llm.generate(
                [warmup_prompt], sampling_params=SamplingParams(max_tokens=1, temperature=0.0)
            )
            warmup = _check_batch(warmup, expected_count=1)
            assert warmup[0].cached_tokens == 0
            warmup_token = warmup[0].outputs[0].token_ids[0]
        outputs = _generate_at_scheduler_boundary(llm, prompts, sampling_params)
        outputs = _check_batch(outputs, expected_count=len(prompts))
        if warmup_prompt is not None:
            for prompt, output in zip(prompts, outputs, strict=True):
                assert 0 < output.cached_tokens <= len(output.prompt_token_ids)
                if prompt == warmup_prompt:
                    assert output.outputs[0].token_ids[0] == warmup_token
        if check is not None:
            check(llm)
    return outputs


def _run_eviction_test(
    model_path: str,
    prompts: list[str],
    sampling_params: SamplingParams,
    *,
    enable_block_reuse: bool = False,
    enable_chunked_prefill: bool = False,
    max_num_tokens: int = 2048,
    check_stats: Callable[[LLM], None] | None = None,
) -> list[RequestOutput]:
    """Exercise eviction with a limited GPU cache and a host tier."""
    kv_extra = dict(
        max_tokens=_EVICT_MAX_TOKENS,
        enable_block_reuse=enable_block_reuse,
        host_cache_size=_EVICT_HOST_CACHE_SIZE,
    )
    llm_kwargs = dict(
        max_batch_size=_EVICT_MAX_BATCH_SIZE,
        disable_overlap_scheduler=False,
        max_seq_len=_EVICT_MAX_SEQ_LEN,
        max_num_tokens=max_num_tokens,
        cuda_graph_config=_LLAMA_CUDA_GRAPH_CONFIG,
        enable_autotuner=False,
    )
    if enable_chunked_prefill:
        llm_kwargs["enable_chunked_prefill"] = True

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        return _run_v2(
            model_path,
            prompts,
            sampling_params,
            kv_extra=kv_extra,
            enable_iter_perf_stats=check_stats is not None,
            check=check_stats,
            **llm_kwargs,
        )


def _check_eviction_stats(llm: LLM) -> None:
    # The single-process worker keeps iteration records in its local buffer.
    worker = llm._executor
    assert isinstance(worker, GenerationExecutorWorker)
    stats = [json.loads(worker._stats_serializer(row)) for row in worker.fetch_stats()]
    assert stats, "The worker did not report iteration statistics"
    assert any(s.get("iterSuspendedRequests", 0) > 0 for s in stats)
    assert any(s.get("iterResumedRequests", 0) > 0 for s in stats)
    windows = [window for s in stats for window in (s.get("kvCacheIterationStats") or {}).values()]
    assert any(w["iterOffloadBlocks"] > 0 for w in windows)
    assert any(w["iterOnboardBlocks"] > 0 for w in windows)


# ===========================================================================
# Functional tests on Llama-3.2-1B
# ===========================================================================
@pytest.mark.private_mpi_session
class TestKVCacheV2Llama:
    """Functional tests for V2 scheduler using Llama-3.2-1B (1 GPU)."""

    MODEL_PATH = f"{llm_models_root()}/llama-3.2-models/Llama-3.2-1B"

    def _run(
        self,
        prompts: list[str],
        max_tokens: int = 32,
        kv_extra: dict | None = None,
        *,
        single_process: bool = True,
        **llm_kwargs,
    ) -> list[RequestOutput]:
        """Generate greedy completions with the V2 scheduler."""
        kv_extra = {
            "max_tokens": _LLAMA_KV_CACHE_MAX_TOKENS,
            **(kv_extra or {}),
        }
        llm_kwargs.setdefault("max_batch_size", _EVICT_MAX_BATCH_SIZE)
        llm_kwargs.setdefault("cuda_graph_config", _LLAMA_CUDA_GRAPH_CONFIG)
        llm_kwargs.setdefault("enable_autotuner", False)
        with pytest.MonkeyPatch.context() as mp:
            if single_process:
                mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
            return _run_v2(
                self.MODEL_PATH,
                prompts,
                SamplingParams(max_tokens=max_tokens, temperature=0.0),
                kv_extra=kv_extra,
                **llm_kwargs,
            )

    def test_greedy_prefix_reuse_ipc(self) -> None:
        outputs = self._run(
            SHORT_PROMPTS[:5],
            warmup_prompt=SHORT_PROMPT_WARMUP,
            single_process=False,
        )
        # HF Llama-3.2-1B starts the answer to the second prompt with " Paris".
        assert outputs[1].outputs[0].token_ids[0] == 12366

    def test_token_budget_limited(self):
        max_num_tokens = 64
        outputs = self._run(
            SHORT_PROMPTS,
            max_num_tokens=max_num_tokens,
            warmup_prompt=SHORT_PROMPT_WARMUP,
            scheduler_config=SchedulerConfig(
                capacity_scheduler_policy="MAX_UTILIZATION", enable_prefix_aware_scheduling=False
            ),
        )
        # Reuse must leave enough context work to exercise the token budget.
        assert (
            sum(len(output.prompt_token_ids) - output.cached_tokens for output in outputs)
            > max_num_tokens
        )

    def test_chunked_prefill(self):
        self._run([LONG_PROMPT], max_tokens=64, enable_chunked_prefill=True, max_num_tokens=128)

    def test_chunked_prefill_multi_request(self) -> None:
        # Keep the last chunk inside the common suffix so the model must recall the code.
        max_num_tokens = 192
        prompts, expected = _llama_recall_batch(5)
        outputs = self._run(
            prompts,
            max_tokens=64,
            kv_extra={"enable_block_reuse": False},
            enable_chunked_prefill=True,
            max_num_tokens=max_num_tokens,
        )
        common_suffix = outputs[0].prompt_token_ids[-max_num_tokens:]
        for output, tokens in zip(outputs, expected, strict=True):
            assert len(output.prompt_token_ids) - output.cached_tokens > max_num_tokens
            assert output.prompt_token_ids[-max_num_tokens:] == common_suffix
            assert list(output.outputs[0].token_ids) == tokens

    @pytest.mark.parametrize("use_cuda_graph", [True, False], ids=["cuda_graph", "no_cuda_graph"])
    def test_eviction(self, use_cuda_graph: bool) -> None:
        sampling_params = SamplingParams(max_tokens=64, temperature=0.0)
        if use_cuda_graph:
            prompts, expected = _llama_recall_batch(16)
            outputs = _run_eviction_test(
                self.MODEL_PATH,
                prompts,
                sampling_params,
                check_stats=_check_eviction_stats,
            )
            for output, tokens in zip(outputs, expected, strict=True):
                assert list(output.outputs[0].token_ids) == tokens
        else:
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
                _run_v2(
                    self.MODEL_PATH,
                    SHORT_PROMPTS,
                    sampling_params,
                    kv_extra={"max_tokens": 288, "enable_block_reuse": False},
                    max_batch_size=4,
                    max_num_tokens=256,
                    cuda_graph_config=None,
                    enable_autotuner=False,
                )

    def test_guaranteed_no_evict(self):
        def a_request_that_can_never_fit_fails_alone(llm: LLM) -> None:
            doomed = llm.generate_async(
                SHORT_PROMPTS[0], SamplingParams(max_tokens=_EVICT_MAX_SEQ_LEN, temperature=0.0)
            )
            fits = llm.generate_async(
                SHORT_PROMPTS[0], SamplingParams(max_tokens=16, temperature=0.0)
            )
            with pytest.raises(RequestError, match="exceeds its capacity"):
                doomed.result()
            fits.result()
            _check_batch([fits], expected_count=1)

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
            _run_v2(
                self.MODEL_PATH,
                EVICTION_PROMPTS_SHORT,
                SamplingParams(max_tokens=64, temperature=0.0),
                kv_extra=dict(max_tokens=1024, enable_block_reuse=False),
                scheduler_config=SchedulerConfig(capacity_scheduler_policy="GUARANTEED_NO_EVICT"),
                check=a_request_that_can_never_fit_fails_alone,
                max_batch_size=_EVICT_MAX_BATCH_SIZE,
                max_seq_len=_EVICT_MAX_SEQ_LEN,
                max_num_tokens=2048,
                cuda_graph_config=_LLAMA_CUDA_GRAPH_CONFIG,
                enable_autotuner=False,
            )

    def test_batch_size_limited(self):
        self._run(
            SHORT_PROMPTS,
            max_batch_size=2,
            max_num_tokens=8192,
            warmup_prompt=SHORT_PROMPT_WARMUP,
        )

    @pytest.mark.parametrize("disable_overlap", [True, False], ids=["non_overlap", "overlap"])
    def test_overlap_scheduler(self, disable_overlap):
        self._run(
            SHORT_PROMPTS[:5],
            disable_overlap_scheduler=disable_overlap,
            warmup_prompt=SHORT_PROMPT_WARMUP,
        )

    def test_block_reuse(self):
        tokens_per_block = 32
        prompts = [_LONG_BLOCK + prompt for prompt in SHARED_PREFIX_PROMPTS]
        outputs = self._run(
            prompts,
            max_tokens=64,
            kv_extra={
                "tokens_per_block": tokens_per_block,
                "enable_block_reuse": True,
                "enable_partial_reuse": False,
            },
            # The fourth prompt has a clear top token for the cold and cached runs.
            warmup_prompt=prompts[3],
        )
        cached_tokens = [output.cached_tokens for output in outputs]
        assert all(count > 0 and count % tokens_per_block == 0 for count in cached_tokens)

    def test_partial_block_reuse(self):
        tokens_per_block = 32
        outputs = self._run(
            SHARED_PREFIX_PROMPTS,
            max_tokens=64,
            kv_extra={
                "tokens_per_block": tokens_per_block,
                "enable_block_reuse": True,
                "enable_partial_reuse": True,
            },
            warmup_prompt=f"{SHARED_PREFIX_PROMPTS[0]} {_LONG_BLOCK}",
        )
        cached_tokens = [output.cached_tokens for output in outputs]
        # These requests share a prefix shorter than a block with the warmup,
        # but have different endings: a positive hit must be partial reuse.
        assert all(0 < count < tokens_per_block for count in cached_tokens[1:])

    def test_chunked_prefill_with_eviction(self):
        _run_eviction_test(
            self.MODEL_PATH,
            [EVICTION_PROMPT] * 16,
            SamplingParams(max_tokens=64, temperature=0.0),
            enable_chunked_prefill=True,
            max_num_tokens=256,
        )

    def test_eviction_with_block_reuse(self):
        _run_eviction_test(
            self.MODEL_PATH,
            EVICTION_PROMPTS_SHORT,
            SamplingParams(max_tokens=64, temperature=0.0),
            enable_block_reuse=True,
        )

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
    # The topic number keeps the long prefixes distinct across requests.
    TOPIC_PROMPTS = [
        f"Topic {i}: {_LONG_BLOCK * 2}\n{prompt}\n" for i, prompt in enumerate(MEDIUM_PROMPTS[:3])
    ]
    LORA_CONFIG = LoraConfig(
        lora_dir=[LORA_DIR],
        max_lora_rank=8,
        max_loras=1,
        max_cpu_loras=1,
        lora_target_modules=["attn_q", "attn_k", "attn_v"],
    )

    def _llm(self, **llm_kwargs) -> LLM:
        return LLM(
            self.MODEL_PATH,
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2=True,
                max_tokens=_LORA_KV_CACHE_MAX_TOKENS,
                free_gpu_memory_fraction=0.4,
            ),
            scheduler_config=_V2_SCHEDULER_CONFIG,
            lora_config=self.LORA_CONFIG,
            max_batch_size=4,
            cuda_graph_config=_LORA_CUDA_GRAPH_CONFIG,
            enable_autotuner=False,
            **llm_kwargs,
        )

    def test_lora_v2(self) -> None:
        with self._llm() as llm:
            outputs = _generate_at_scheduler_boundary(
                llm,
                SHORT_PROMPTS[:3],
                sampling_params=SamplingParams(max_tokens=32, temperature=0.0),
                lora_request=executor_request.LoRARequest("lora-0", 0, self.LORA_DIR),
            )
            _check_batch(outputs, expected_count=3)

    def test_lora_multi_adapter_v2(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        sampling_params = SamplingParams(max_tokens=32, temperature=0.0)
        prompts = self.TOPIC_PROMPTS[:2]
        with self._llm() as llm:
            adapted = _generate_at_scheduler_boundary(
                llm,
                prompts,
                sampling_params=sampling_params,
                lora_request=executor_request.LoRARequest("lora-0", 0, self.LORA_DIR),
            )
            base = _generate_at_scheduler_boundary(llm, prompts, sampling_params)
            adapted = _check_batch(adapted, expected_count=len(prompts))
            base = _check_batch(base, expected_count=len(prompts))
            assert all(
                a.outputs[0].token_ids != b.outputs[0].token_ids
                for a, b in zip(adapted, base, strict=True)
            )

    def test_lora_chunked_prefill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        max_num_tokens = 128
        with self._llm(enable_chunked_prefill=True, max_num_tokens=max_num_tokens) as llm:
            outputs = _generate_at_scheduler_boundary(
                llm,
                self.TOPIC_PROMPTS,
                sampling_params=SamplingParams(max_tokens=32, temperature=0.0),
                lora_request=executor_request.LoRARequest("lora-0", 0, self.LORA_DIR),
            )
            outputs = _check_batch(outputs, expected_count=len(self.TOPIC_PROMPTS))
            # Only the adapted model starts the next topic in HF PEFT greedy decoding.
            for i, output in enumerate(outputs):
                assert len(output.prompt_token_ids) - output.cached_tokens > max_num_tokens
                assert output.outputs[0].text.startswith(f"Topic {i + 1}:")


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

    def _run(
        self,
        prompts: list[str],
        max_tokens: int = 32,
        kv_extra: dict | None = None,
        **llm_kwargs,
    ) -> None:
        if kv_extra is None:
            kv_extra = {"free_gpu_memory_fraction": 0.3}
        llm_kwargs.setdefault("max_batch_size", max(16, len(prompts)))
        llm_kwargs.setdefault("max_num_tokens", 8192)
        llm_kwargs.setdefault("cuda_graph_config", _MTP_CUDA_GRAPH_CONFIG)
        llm_kwargs.setdefault("enable_autotuner", False)
        sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        _run_v2(
            self.MODEL_PATH,
            prompts,
            sampling_params,
            kv_extra=kv_extra,
            speculative_config=MTPDecodingConfig(max_draft_len=2),
            tensor_parallel_size=self.TP_SIZE,
            **llm_kwargs,
        )

    def test_mtp_draft_tokens(self):
        self._run(SHORT_PROMPTS[:5])

    def test_mtp_chunked_draft_tokens(self):
        self._run([LONG_PROMPT], enable_chunked_prefill=True, max_num_tokens=256)

    def test_mtp_eviction(self):
        # Eviction parameters for DeepSeek-V3-Lite MTP (tokens_per_block=32):
        # max_seq_len=512   → per-request max 16 blocks. Caps warmup dummy.
        # max_tokens=8192   → 256 GPU blocks.
        #   Warmup: 15 short(1 block) + 1 long(16 blocks) = 31 < 256 ✓
        # 40 prompts, gen=256 → 16 concurrent × ~9 blocks = 144 at peak.
        #   With draft KV doubling pressure → eviction expected.
        # host_cache_size=512MB → host tier for evicted blocks.
        self._run(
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
