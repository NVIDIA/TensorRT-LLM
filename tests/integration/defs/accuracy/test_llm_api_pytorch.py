# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Optional
from unittest import mock

import pytest
import torch
import torch._inductor.config as inductor_config
from datasets import load_dataset
from defs.conftest import get_sm_version, is_sm_100f, is_sm_120f
from mpi4py.futures import MPIPoolExecutor
from pytest_mock import MockerFixture
from test_common.moe_tactics import (fp8_block_scales_moe_config,
                                     fp8_block_scales_moe_tactic,
                                     skip_unless_moe_tactic_runs_here,
                                     sm100f_moe_tactic_or_auto,
                                     sm100f_moe_tactic_or_cutlass)

from tensorrt_llm import LLM
from tensorrt_llm._torch.model_config import MoeLoadBalancerConfig

# isort: off
from tensorrt_llm.llmapi import (
    AttentionDpConfig, AutoTunerNvMMHConfig, BlockReuseConfig, CudaGraphConfig,
    DFlashDecodingConfig, DSparkDecodingConfig, Eagle3DecodingConfig,
    KvCacheConfig, MambaStateConfig, MiniMaxM3SparseAttentionConfig, MoeConfig,
    MTPDecodingConfig, PrefillCudaGraphBackend, QSASparseAttentionConfig,
    SamplingParams, SchedulerConfig, SkipSoftmaxAttentionConfig,
    SAEnhancerConfig, TorchCompileConfig)
# isort: on
from tensorrt_llm.quantization import QuantAlgo

from ..conftest import (check_device_contain, llm_models_root,
                        parametrize_with_ids, skip_no_hopper,
                        skip_no_mxfp4_swizzle, skip_no_rubin, skip_no_sm100f,
                        skip_no_sm120, skip_post_blackwell, skip_post_hopper,
                        skip_pre_ada, skip_pre_blackwell, skip_pre_hopper,
                        skip_ray, skip_x86)
from ..deepseek_v41_gsm8k import GSM8K_TEST_TIMEOUT, evaluate_gsm8k

# isort: off
from .accuracy_core import (
    GSM8K, MMLU, CnnDailymail, GPQADiamond, GSM8KInferenceX, JsonModeEval,
    QWEN3_5_4B_GSM8K_EVALUATOR_KWARGS, LlmapiAccuracyTestHarness, LongBenchV1,
    LongBenchV2, assert_acceptance_length, assert_acceptance_length_for_llm,
    assert_guided_decoding_regex, assert_kv_cache_reuse_for_llm,
    compute_acceptance_length)

# isort: on


# Keep helper definitions below imports so new imports do not need E402
# suppressions in this legacy test file.
def patch_mpi_pool_session_for_env(mocker, env_vars: dict):
    """Patch MpiPoolSession._start_mpi_pool to propagate environment variables to MPI child processes.

    Uses MPIPoolExecutor's built-in `env` parameter instead of `initializer` to avoid
    segfault issues during process cleanup (UCX memory cache conflicts with PyTorch
    tensor cleanup during Py_FinalizeEx).

    Args:
        mocker: pytest-mock mocker fixture
        env_vars: Dictionary of environment variable name -> value to propagate
    """
    from tensorrt_llm.llmapi.mpi_session import MpiPoolSession

    def patched_start_mpi_pool(self):
        assert not self.mpi_pool, 'MPI session already started'
        self.mpi_pool = MPIPoolExecutor(max_workers=self.n_workers,
                                        path=sys.path,
                                        env=env_vars)

    mocker.patch.object(MpiPoolSession, '_start_mpi_pool',
                        patched_start_mpi_pool)


def _count_prims_ts_phase_calls(mocker):
    """Count PrimTS phase launches while keeping the real kernels installed."""
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts import PrimsTSFmha

    calls = {
        "context": 0,
        "generation": 0,
        "mla_generation": 0,
    }

    def patch_method(method_name, counter_name):
        original = getattr(PrimsTSFmha, method_name)

        def counted(self, params):
            calls[counter_name] += 1
            return original(self, params)

        mocker.patch.object(PrimsTSFmha, method_name, counted)

    patch_method("run_context", "context")
    patch_method("run_generation", "generation")
    patch_method("run_mla_generation", "mla_generation")
    return calls


def _enable_dense_prims_ts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a multi-GPU MLA accuracy case on dense PrimTS attention.

    Dense PrimTS MLA decode is opt-in on SM100 and SM103. The MPI workers read
    TLLM_FMHA_LIBS from this process when the LLM starts them. Other GPUs never
    select PrimTS, so the variable stays unset there: session reuse respawns
    its cached MPI pool whenever the environment changes.
    """
    if is_sm_100f():
        monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")


# The only TestDeepSeekV3Lite four-GPU case on dense PrimTS MLA decode, with
# MTP, attention DP, CUDA graphs and the overlap scheduler. It is registered in
# l0_dgx_b300, l0_gb200_multi_gpus and l0_gb300_multi_gpus.
_DENSE_PRIMS_TS_BF16_4GPUS_ID = (
    "ep4-mtp_nextn=2-attention_dp=True-cuda_graph=True-overlap_scheduler=True-torch_compile=False"
)


# MPI session reuse cannot safely reset Userbuffers between Engines. Tests
# using this helper must keep ``torch_compile=True`` in their node id; tests
# with unconditional compile configs must keep ``piecewise_cuda_graph`` in
# their node id. Keep this contract in sync with
# test_common.session_reuse_hooks._PRIVATE_NODEID_PATTERNS.
def _get_default_torch_compile_config(torch_compile):
    return TorchCompileConfig(enable_fullgraph=True,
                              enable_piecewise_cuda_graph=True,
                              capture_num_tokens=[2048, 8192],
                              max_num_streams=3) if torch_compile else None


def _deepseek_v3_mtp_config(mtp_nextn: int,
                            moe_tactic: str) -> Optional[MTPDecodingConfig]:
    """MTP config for a DeepSeek-V3 case that pins the target by moe_tactic.

    The target's tactic does not reach the MTP layers, whose experts are
    BF16, so the draft pins the same tactic. cutedsl.grouped_gemm is the
    exception: CuTe DSL's BF16 grouped GEMM runs on SM107 only, so those
    cases leave the MTP layers on AUTO, which is CUTLASS for DeepSeek-V3.

    Args:
        mtp_nextn: Draft length; 0 disables MTP.
        moe_tactic: The target's moe_config.tactic.

    Returns:
        The MTP config, or None when mtp_nextn is 0.
    """
    if mtp_nextn == 0:
        return None
    return MTPDecodingConfig(
        max_draft_len=mtp_nextn,
        moe_tactic=None if moe_tactic == "cutedsl.grouped_gemm" else moe_tactic)


def _latest_kv_cache_stats(llm):
    """Cumulative KV cache stats, warmup-adjusted, from the last iteration.

    Requires the LLM to be built with enable_iter_perf_stats=True; without it
    the reuse counters are never populated.
    """
    entries = [
        s["kvCacheStats"] for s in llm.get_stats(timeout=5)
        if s.get("kvCacheStats")
    ]
    assert entries, "No kvCacheStats reported; is enable_iter_perf_stats set?"
    return entries[-1]


def _run_multinode_accuracy(model_path,
                            model_name,
                            *,
                            benchmarks,
                            tp_size=2,
                            pp_size=1,
                            ep_size=1,
                            draft_model_path=None,
                            max_draft_len=2,
                            kv_cache_config=None,
                            max_num_tokens=4096,
                            max_batch_size=1,
                            **llm_kwargs):
    benchmark_task_map = {
        "mmlu": MMLU,
        "gsm8k": GSM8K,
    }
    if kv_cache_config is None:
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        enable_block_reuse=draft_model_path
                                        is None)
    spec_config = None
    if draft_model_path is not None:
        spec_config = Eagle3DecodingConfig(max_draft_len=max_draft_len,
                                           speculative_model=draft_model_path)

    with LLM(model_path,
             tensor_parallel_size=tp_size,
             pipeline_parallel_size=pp_size,
             moe_expert_parallel_size=ep_size,
             max_num_tokens=max_num_tokens,
             max_batch_size=max_batch_size,
             kv_cache_config=kv_cache_config,
             speculative_config=spec_config,
             **llm_kwargs) as llm:
        for benchmark in benchmarks:
            task_cls = benchmark_task_map.get(benchmark)
            if task_cls is None:
                raise ValueError(f"Unsupported benchmark: {benchmark}")
            task = task_cls(model_name)
            task.evaluate(llm)


class TestMinistral8BInstruct(LlmapiAccuracyTestHarness):
    MODEL_NAME = "mistralai/Ministral-8B-Instruct-2410"
    MODEL_PATH = f"{llm_models_root()}/Ministral-8B-Instruct-2410"

    def test_auto_dtype(self):
        with LLM(self.MODEL_PATH) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_ada
    def test_fp8(self):
        # Test with FP8 quantization if pre-quantized model is available
        model_path = f"{llm_models_root()}/Ministral-8B-Instruct-2410-FP8"
        try:
            with LLM(model_path) as llm:
                assert llm.args.quant_config.quant_algo == QuantAlgo.FP8
                task = GSM8K(self.MODEL_NAME)
                task.evaluate(llm)
                task = MMLU(self.MODEL_NAME)
                task.evaluate(llm)
        except (FileNotFoundError, OSError):
            pytest.skip("FP8 pre-quantized Ministral-8B model not available")


class TestApertus8BInstruct(LlmapiAccuracyTestHarness):
    MODEL_NAME = "swiss-ai/Apertus-8B-Instruct-2509"
    MODEL_PATH = f"{llm_models_root()}/Apertus-8B-Instruct-2509"

    def test_auto_dtype(self):
        with LLM(self.MODEL_PATH) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)


class TestApertus1p5_8B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "swiss-ai/Apertus-v1.5-8B"
    MODEL_PATH = f"{llm_models_root()}/Apertus-v1.5-8B"

    def test_auto_dtype(self):
        # The checkpoint's 262144-token context sizes the temporary KV cache
        # for memory profiling to most of a 48 GB GPU's free memory.
        with LLM(self.MODEL_PATH, max_seq_len=8192) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)


# This class has extensively parameterized test methods, which yield totally 200 test cases.
# This is because this model requires high test coverage over the feature combinations.
# Normally we should not parameterize test methods so extensively -- just test on the typical/important feature combinations.
@skip_pre_hopper
class TestDeepSeekV3Lite(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V3-Lite"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V3-Lite/bf16"

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(60000)
    def test_prims_ts_bfloat16(self, mocker):
        if get_sm_version() not in (100, 103):
            pytest.skip("PrimTS requires SM100 or SM103")

        calls = _count_prims_ts_phase_calls(mocker)
        env = {
            "TLLM_FMHA_LIBS": "+prims_ts",
            "TLLM_WORKER_USE_SINGLE_PROCESS": "1",
        }
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.75,
            tokens_per_block=32,
        )
        # Keep the TP=1 worker in this process so the call counter observes the
        # real PrimTS launch. Compile Inductor kernels synchronously because its
        # process-global async reader thread otherwise outlives this test and is
        # reported as a leak; persistent compiler caches remain enabled.
        with (inductor_config.patch(compile_threads=1),
              mock.patch.dict(os.environ, env)):
            with LLM(self.MODEL_PATH,
                     attn_backend="TRTLLM",
                     kv_cache_config=kv_cache_config,
                     disable_overlap_scheduler=True,
                     enable_chunked_prefill=False,
                     enable_attention_dp=False,
                     cuda_graph_config=None,
                     speculative_config=None,
                     max_batch_size=1350) as llm:
                calls.update({name: 0 for name in calls})
                task = GSM8K(self.MODEL_NAME)
                task.evaluate(llm)

        assert calls["mla_generation"] > 0

    @pytest.mark.skip_less_device_memory(60000)
    @parametrize_with_ids("v2_kv_cache", [True, False])
    # Chunked Prefill for MLA can only be enabled on SM100
    @parametrize_with_ids("enable_chunked_prefill", [False, True])
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False), (True, False, False),
                           (False, True, False), (False, False, True),
                           (False, True, True), (True, True, True)])
    # Only Hopper and Blackwell MLA kernel supports MTP
    @parametrize_with_ids("mtp_nextn", [0, 2])
    def test_bfloat16(self, mtp_nextn, attention_dp, cuda_graph,
                      overlap_scheduler, torch_compile, enable_chunked_prefill,
                      v2_kv_cache):
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.75,
            use_kv_cache_manager_v2=v2_kv_cache,
        )
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
        )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=enable_chunked_prefill,
                 max_num_tokens=256 if enable_chunked_prefill else 8192,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config,
                 max_batch_size=1350,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:  # GSM8K has 1319 requests
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            if mtp_nextn > 0:
                acceptance_length = compute_acceptance_length(llm)
                print(f"[AL] test_bfloat16 mtp_nextn={mtp_nextn} "
                      f"acceptance_length = {acceptance_length:.3f}")
                assert_acceptance_length(
                    "TestDeepSeekV3Lite::test_bfloat16",
                    acceptance_length,
                )

    @pytest.mark.skip_less_device_memory(60000)
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True],
                             ids=["unchunked", "chunked"])
    def test_nvfp4_mla(self, monkeypatch: pytest.MonkeyPatch,
                       enable_chunked_prefill: bool) -> None:
        from tensorrt_llm._torch.attention.backends.fp4_mla.config import (
            _fp4_mla_attention_backend, fp4_mla_generation_backend_supported)
        if not fp4_mla_generation_backend_supported(
                get_sm_version(), _fp4_mla_attention_backend()):
            pytest.skip("requires a supported FP4 MLA generation backend")
        from tensorrt_llm._torch.attention.backends.fmha.fp4_mla import \
            Fp4MlaFmha
        from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import \
            Fp4MlaKVCacheManagerV2
        from tensorrt_llm._torch.attention.backends.trtllm import \
            TrtllmAttention
        from tensorrt_llm._torch.attention.mla import MLA

        # Inspect the actual worker's quantization, cache pools and FMHA choice.
        monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        kv_cache_config = KvCacheConfig(dtype="nvfp4",
                                        free_gpu_memory_fraction=0.75,
                                        use_kv_cache_manager_v2=True,
                                        enable_block_reuse=False)
        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only",
                attn_backend="TRTLLM",
                kv_cache_config=kv_cache_config,
                enable_chunked_prefill=enable_chunked_prefill,
                cuda_graph_config=CudaGraphConfig(),
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                max_num_tokens=8192,
                max_batch_size=1350,
        ) as llm:
            executor = llm._executor.engine
            quant_config = executor.model_engine.model.model_config.quant_config
            assert quant_config.quant_algo == QuantAlgo.NVFP4
            assert quant_config.quant_mode.has_fp4_kv_cache()
            manager = executor.kv_cache_manager
            assert isinstance(manager, Fp4MlaKVCacheManagerV2)
            assert manager.fp4_mla_layout.get_mla_v_scale_pool().numel() > 0
            assert manager.fp4_mla_layout.get_fp4_mla_hp_pool().numel() > 0
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            mla_layers = [
                module.mqa for module in executor.model_engine.model.modules()
                if isinstance(module, MLA)
            ]
            assert mla_layers
            for layer in mla_layers:
                assert isinstance(layer, TrtllmAttention)
                assert layer.has_fp4_kv_cache
                assert any(
                    isinstance(fmha, Fp4MlaFmha)
                    for fmha in layer._fmha_manager._cache.values())

    @skip_no_rubin
    @pytest.mark.skip_less_device_memory(60000)
    @parametrize_with_ids("enable_block_reuse,enable_chunked_prefill,mtp_nextn",
                          [(True, False, 0), (False, True, 0), (True, True, 0),
                           (True, True, 3)])
    def test_nvfp4_mla_cached_context(self, monkeypatch,
                                      enable_block_reuse: bool,
                                      enable_chunked_prefill: bool,
                                      mtp_nextn: int):
        """FP4 MLA context attention over a prefix already in the FP4 cache.

        GSM8K prompts share their few-shot examples, so with block reuse most
        requests reuse that prefix; a 512-token budget splits every prompt
        into several chunked-prefill chunks.

        Decode runs with the 4x path dispatcher on, so the decoder CUDA graphs
        are keyed by KV regime. The 16 heads of DeepSeek-V3-Lite fill no
        256-row 4x item, so every graph shape keeps one regime and the
        dispatcher keeps the 2x kernel.
        """
        # env_overrides also sets it in this process; monkeypatch removes it
        # from this process once the test ends.
        env = {"TRTLLM_FP4_MLA_CUTEDSL_4X": "1"}
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        kv_cache_config = KvCacheConfig(dtype="nvfp4",
                                        free_gpu_memory_fraction=0.75,
                                        use_kv_cache_manager_v2=True,
                                        enable_block_reuse=enable_block_reuse)
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                attn_backend="TRTLLM",
                env_overrides=env,
                kv_cache_config=kv_cache_config,
                enable_chunked_prefill=enable_chunked_prefill,
                max_num_tokens=512 if enable_chunked_prefill else 8192,
                speculative_config=mtp_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device_memory(60000)
    @parametrize_with_ids("enable_chunked_prefill", [False, True])
    def test_bfloat16_flashinfer(self, enable_chunked_prefill):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 attn_backend="FLASHINFER",
                 enable_chunked_prefill=enable_chunked_prefill,
                 max_num_tokens=512 if enable_chunked_prefill else 8192) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device_memory(60000)
    @parametrize_with_ids("enable_chunked_prefill", [False, True])
    @parametrize_with_ids("attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False), (True, True, True)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    def test_bfloat16_python_scheduler(self, mtp_nextn, attention_dp,
                                       cuda_graph, overlap_scheduler,
                                       enable_chunked_prefill):
        scheduler_config = SchedulerConfig(use_python_scheduler=True)
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6, )
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            scheduler_config=scheduler_config,
        )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=enable_chunked_prefill,
                 max_num_tokens=256 if enable_chunked_prefill else 8192,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device_memory(60000)
    def test_bfloat16_mtp_sa(self):
        """Accuracy test for MTP + Suffix Automaton (MTP+SA) speculative decoding."""
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(),
        )
        mtp_config = MTPDecodingConfig(max_draft_len=2, use_sa_spec=True)
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 max_num_tokens=8192,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_acc_spec="use_sa_spec")

    @pytest.mark.skip_less_device_memory(60000)
    def test_bfloat16_mtp_sa_global_pool(self):
        """Accuracy test for MTP + Suffix Automaton with global pool enabled."""
        max_batch_size = 32
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        pytorch_config = dict(
            max_batch_size=max_batch_size,
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(max_batch_size=max_batch_size,
                                              enable_padding=True),
        )
        mtp_config = MTPDecodingConfig(
            max_draft_len=2,
            sa_config=SAEnhancerConfig(enable_global_pool=True))
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 max_num_tokens=8192,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_acc_spec="use_sa_spec")

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(60000)
    def test_mtp_dynamic_draft_len(self):
        draft_len_schedule = {50: 4, 200: 3, 350: 2}
        max_draft_len = 4
        cuda_graph_config = CudaGraphConfig(max_batch_size=500)
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=cuda_graph_config,
        )
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        mtp_config = MTPDecodingConfig(
            num_nextn_predict_layers=max_draft_len,
            max_draft_len=max_draft_len,
            draft_len_schedule=draft_len_schedule,
        )
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 max_num_tokens=8192,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(60000)
    def test_mtp_sa_dynamic_draft_len(self):
        """Accuracy test for MTP + SA with dynamic draft length."""
        draft_len_schedule = {50: 4, 200: 3, 350: 2}
        max_draft_len = 4
        cuda_graph_config = CudaGraphConfig(max_batch_size=500)
        pytorch_config = dict(
            max_batch_size=500,
            disable_overlap_scheduler=False,
            cuda_graph_config=cuda_graph_config,
        )
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        mtp_config = MTPDecodingConfig(
            num_nextn_predict_layers=max_draft_len,
            max_draft_len=max_draft_len,
            sa_config=SAEnhancerConfig(enable_global_pool=True),
            draft_len_schedule=draft_len_schedule,
        )
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 max_num_tokens=8192,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_acc_spec="use_sa_spec")

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(60000)
    def test_mtp_eagle_dynamic_draft_len(self):
        draft_len_schedule = {50: 4, 200: 3, 350: 2}
        max_draft_len = 4
        cuda_graph_config = CudaGraphConfig(max_batch_size=500)
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=cuda_graph_config,
        )
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        # Force MTP-Eagle one-model path.
        mtp_config = MTPDecodingConfig(
            num_nextn_predict_layers=max_draft_len,
            max_draft_len=max_draft_len,
            use_mtp_vanilla=False,
            draft_len_schedule=draft_len_schedule,
        )
        with LLM(self.MODEL_PATH,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 max_num_tokens=8192,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("mtp_nextn", [0, 2])
    def test_bfloat16_4gpus_kv_cache_aware_routing(self, mtp_nextn):
        """Accuracy test for attention DP with KV cache-aware routing."""
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=True)
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(),
        )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        attention_dp_config = AttentionDpConfig(
            enable_kv_cache_aware_routing=True, )
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=True,
                 attention_dp_config=attention_dp_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False), (True, False, False),
                           (False, True, False), (False, False, True),
                           (False, True, True), (True, True, True)])
    # Only Hopper and Blackwell MLA kernel supports MTP
    @parametrize_with_ids("mtp_nextn",
                          [0, pytest.param(2, marks=skip_pre_hopper)])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4),
                                                         (2, 2, 1), (1, 4, 1)],
                             ids=["tp4", "ep4", "tp2pp2", "pp4"])
    def test_bfloat16_4gpus(self, request: pytest.FixtureRequest,
                            monkeypatch: pytest.MonkeyPatch, tp_size, pp_size,
                            ep_size, mtp_nextn, attention_dp, cuda_graph,
                            overlap_scheduler, torch_compile):
        if request.node.callspec.id == _DENSE_PRIMS_TS_BF16_4GPUS_ID:
            _enable_dense_prims_ts(monkeypatch)
        if pp_size > 1 and mtp_nextn > 0:
            num_hidden_layers = 30
            pp_partition = [num_hidden_layers // pp_size + 1] * pp_size
            pp_partition[-1] = num_hidden_layers - sum(pp_partition[:-1])
        else:
            pp_partition = None
        free_gpu_memory_fraction = 0.6 if torch_compile else 0.75
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=free_gpu_memory_fraction)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
        )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 pp_partition=pp_partition,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 autotuner_nvmmh_config=(AutoTunerNvMMHConfig()
                                         if pp_size > 1 else None),
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("mtp_nextn",
                          [0, pytest.param(2, marks=skip_pre_hopper)])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4)],
                             ids=["tp4", "ep4"])
    def test_bfloat16_4gpus_python_scheduler(self, tp_size, pp_size, ep_size,
                                             mtp_nextn):
        scheduler_config = SchedulerConfig(use_python_scheduler=True)
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(), )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 scheduler_config=scheduler_config,
                 **pytorch_config,
                 enable_attention_dp=True,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("fp8kv,attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False, False),
                           (True, False, False, False),
                           (False, True, False, False),
                           (False, False, True, False),
                           (False, False, False, True),
                           (True, False, True, True), (True, True, True, True)])
    @parametrize_with_ids("mtp", ["disable", "eagle", "vanilla"])
    def test_fp8_block_scales(self, mtp, fp8kv, attention_dp, cuda_graph,
                              overlap_scheduler, torch_compile):
        if torch_compile and mtp != "disable":
            pytest.skip("https://nvbugs/5252313")
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=fp8_block_scales_moe_config(),
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = None
        mtp_nextn = 2
        if mtp == "eagle":
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                moe_tactic=fp8_block_scales_moe_tactic())
        elif mtp == "vanilla":
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                use_mtp_vanilla=True,
                moe_tactic=fp8_block_scales_moe_tactic())

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:

            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("cuda_graph", [False, True])
    def test_cute_dsl_bf16_bmm(self, cuda_graph):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        pytorch_config = dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            use_cute_dsl_bf16_bmm=True,
        )

        with LLM(
                self.MODEL_PATH,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("cuda_graph", [False, True])
    def test_cute_dsl_bf16_gemm(self, cuda_graph):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        pytorch_config = dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            use_cute_dsl_bf16_gemm=True,
        )

        with LLM(
                self.MODEL_PATH,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    @parametrize_with_ids("mtp_nextn", [0, 2])
    def test_fp8_block_scales_cuda_graph_padding(self, mtp_nextn):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                moe_tactic=fp8_block_scales_moe_tactic())
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(
                max_batch_size=512,
                enable_padding=True,
            ),
            moe_config=fp8_block_scales_moe_config(),
        )
        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_hopper
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids("attention_dp", [False, True])
    def test_fp8_block_scales_cuda_graph_padding_4gpus(self, mtp_nextn,
                                                       attention_dp):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                moe_tactic=fp8_block_scales_moe_tactic())
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(enable_padding=True),
            moe_config=fp8_block_scales_moe_config(),
        )

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                 tensor_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_hopper
    @skip_ray
    @parametrize_with_ids("sampler_async_worker", [True, False])
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("fp8kv,attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False, False),
                           (True, False, False, False),
                           (False, True, False, False),
                           (False, False, True, False),
                           (False, False, False, True),
                           (False, True, True, True), (True, False, True, True),
                           (True, True, True, True)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4),
                                                         (2, 2, 1), (1, 4, 1)],
                             ids=["tp4", "ep4", "tp2pp2", "pp4"])
    def test_fp8_block_scales_4gpus(self, tp_size, pp_size, ep_size, mtp_nextn,
                                    fp8kv, attention_dp, cuda_graph,
                                    overlap_scheduler, torch_compile,
                                    sampler_async_worker):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=fp8_block_scales_moe_config(),
            sampler_force_async_worker=sampler_async_worker,
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                moe_tactic=fp8_block_scales_moe_tactic())

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:

            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_blackwell
    @parametrize_with_ids("cuda_graph", [False, True])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4)],
                             ids=["tp4", "ep4"])
    def test_cute_dsl_bf16_bmm_4gpus(self, tp_size, pp_size, ep_size,
                                     cuda_graph):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        pytorch_config = dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            use_cute_dsl_bf16_bmm=True,
        )

        with LLM(
                self.MODEL_PATH,
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_blackwell
    @parametrize_with_ids("cuda_graph", [False, True])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4)],
                             ids=["tp4", "ep4"])
    def test_cute_dsl_bf16_gemm_4gpus(self, tp_size, pp_size, ep_size,
                                      cuda_graph):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        pytorch_config = dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            use_cute_dsl_bf16_gemm=True,
        )

        with LLM(
                self.MODEL_PATH,
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(60000)
    def test_fp8_block_scales_agg_helix_tp2cp2(self) -> None:
        """GSM8K on aggregated Helix (TP2 x CP2) with FP8 KV and chunked prefill.

        Aggregated because no cache transceiver is configured: one executor
        runs both the context and generation phases on the CP ranks.
        The chunk-aware MLA profile needs a request of 9 x max_num_tokens
        tokens below max_seq_len, which the model caps at 4096.
        max_num_tokens=256 gives a 2304-token profile, so the KV estimation
        measures cached-KV chunk staging instead of subtracting a context-MLA
        workspace reserve.
        """
        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                tensor_parallel_size=2,
                context_parallel_size=2,
                moe_expert_parallel_size=2,
                cp_config={
                    "cp_type": "HELIX",
                    "tokens_per_block": 64
                },
                max_batch_size=32,
                max_num_tokens=256,
                max_seq_len=4096,
                enable_chunked_prefill=True,
                kv_cache_config=KvCacheConfig(
                    dtype="fp8",
                    enable_block_reuse=False,
                    tokens_per_block=64,
                    use_kv_cache_manager_v2=True,
                ),
        ) as llm:
            transceiver = llm.args.cache_transceiver_config
            assert transceiver is None or transceiver.backend is None
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_hopper
    def test_fp8_block_scales_4gpus_static_eplb(self):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)

        num_experts = 72
        num_slots = 80
        first_k_dense_replace = 1
        num_hidden_layers = 30
        initial_global_assignments = {}
        for i in range(first_k_dense_replace, num_hidden_layers):
            initial_global_assignments[i] = [(i + j) % num_experts
                                             for j in range(num_slots)]
        eplb_config = MoeLoadBalancerConfig(
            num_slots=num_slots,
            initial_global_assignments=initial_global_assignments,
            layer_updates_per_iter=0)
        pytorch_backend_options = dict(
            cuda_graph_config=CudaGraphConfig(),
            moe_config=fp8_block_scales_moe_config(load_balancer=eplb_config))
        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 **pytorch_backend_options,
                 enable_attention_dp=True) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @parametrize_with_ids("moe_tactic", ["cutlass", "trtllm_gen"])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    def test_bfloat16_4gpus_online_eplb(self, moe_tactic, mtp_nextn):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7)
        num_slots = 80
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(),
                              moe_config=MoeConfig(tactic=moe_tactic,
                                                   load_balancer=eplb_config))
        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 enable_attention_dp=True,
                 **pytorch_config,
                 speculative_config=mtp_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @parametrize_with_ids("moe_tactic", ["trtllm_gen"])
    @parametrize_with_ids("fp8kv", [True, False])
    def test_nvfp4_4gpus_online_eplb(self, moe_tactic, fp8kv):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7)
        num_slots = 80
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(),
                              moe_config=MoeConfig(tactic=moe_tactic,
                                                   load_balancer=eplb_config))
        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only",
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
                enable_attention_dp=True,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("fp8kv,attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False, False),
                           (True, False, False, False),
                           (False, True, False, False),
                           (False, False, True, False),
                           (False, False, False, True),
                           (True, False, True, True), (True, True, True, True)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids("moe_tactic",
                          ["cutlass", "trtllm_gen", "cutedsl.grouped_gemm"])
    def test_nvfp4(self, fp8kv, attention_dp, cuda_graph, overlap_scheduler,
                   torch_compile, mtp_nextn, moe_tactic):
        skip_unless_moe_tactic_runs_here(moe_tactic)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=MoeConfig(tactic=moe_tactic))
        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids(
        "fp8kv,attention_dp,cuda_graph,overlap_scheduler",
        [(False, False, False, False)],
    )
    def test_cute_dsl_nvfp4(
        self,
        fp8kv,
        attention_dp,
        cuda_graph,
        overlap_scheduler,
        torch_compile,
    ):
        """Test NVFP4 with CuTe DSL blockscaling mm (GEMM+SwiGLU fusion for shared experts)."""
        sm_version = get_sm_version()
        if not is_sm_100f(sm_version):
            pytest.skip("CuTe DSL blockscaling mm only supports SM 100 family")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=MoeConfig(tactic="cutedsl.grouped_gemm"),
            use_cute_dsl_blockscaling_mm=True,
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only",
                kv_cache_config=kv_cache_config,
                **pytorch_config,
                enable_attention_dp=attention_dp,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids(
        "fp8kv,attention_dp,cuda_graph,overlap_scheduler",
        [(False, False, False, False)],
    )
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size",
        [(4, 1, 1), (4, 1, 4), (2, 2, 1), (1, 4, 1)],
        ids=["tp4", "ep4", "tp2pp2", "pp4"],
    )
    def test_cute_dsl_nvfp4_4gpus(
        self,
        tp_size,
        pp_size,
        ep_size,
        fp8kv,
        attention_dp,
        cuda_graph,
        overlap_scheduler,
        torch_compile,
    ):
        """Test NVFP4 4 GPUs with CuTe DSL blockscaling mm (GEMM+SwiGLU fusion for shared experts)."""
        sm_version = get_sm_version()
        if not is_sm_100f(sm_version):
            pytest.skip("CuTe DSL blockscaling mm only supports SM 100 family")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=MoeConfig(tactic="cutedsl.grouped_gemm"),
            use_cute_dsl_blockscaling_mm=True,
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only",
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
                enable_attention_dp=attention_dp,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("v2_kv_cache", [False, True])
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids("fp8kv,cuda_graph,overlap_scheduler",
                          [(False, False, False), (True, True, True)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids(
        "batch_wait_timeout_iters,batch_wait_max_tokens_ratio", [(0, 0),
                                                                 (10, 1.0),
                                                                 (10, 0),
                                                                 (0, 0.75)])
    def test_nvfp4_batch_waiting(self, torch_compile, fp8kv, cuda_graph,
                                 overlap_scheduler, mtp_nextn,
                                 batch_wait_timeout_iters,
                                 batch_wait_max_tokens_ratio, v2_kv_cache):
        moe_tactic = "cutlass"
        # V2 KV cache manager auto-selects the V2 scheduler, which is the
        # path that grows ctx KV during scheduling and needs the
        # delay-batching ctx revert to release pages during the wait window.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        use_kv_cache_manager_v2=v2_kv_cache)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            batch_wait_timeout_iters=batch_wait_timeout_iters,
            batch_wait_max_tokens_ratio=batch_wait_max_tokens_ratio,
            moe_config=MoeConfig(tactic=moe_tactic))
        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)
        if fp8kv:
            kv_cache_config.dtype = "fp8"
        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=False,
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_no_rubin
    @parametrize_with_ids("uses_spcompress", [False, True])
    def test_spcompress_attention(self, uses_spcompress: bool):
        sparse_attention_config = None
        if uses_spcompress:
            sparse_attention_config = SkipSoftmaxAttentionConfig(
                threshold_scale_factor={
                    "prefill": 0,
                    "decode": 0
                },
                uses_spcompress=uses_spcompress)

        kv_cache_config = KvCacheConfig(dtype="fp8",
                                        free_gpu_memory_fraction=0.75)

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                 attn_backend="TRTLLM",
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @skip_pre_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @parametrize_with_ids(
        "fp8kv,attention_dp,cuda_graph,overlap_scheduler,low_precision_combine",
        [
            (False, False, False, False, False),
            (True, False, False, False, False),
            (False, True, False, False, False),
            (False, False, True, False, False),
            (False, False, False, True, False),
            (True, False, True, True, False),
            (True, True, True, True, False),
            (False, True, False, False, True),
            (True, True, True, True, True),
        ])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [(4, 1, 1), (4, 1, 4),
                                                         (2, 2, 1), (1, 4, 1)],
                             ids=["tp4", "ep4", "tp2pp2", "pp4"])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids("moe_tactic",
                          ["cutlass", "trtllm_gen", "cutedsl.grouped_gemm"])
    def test_nvfp4_4gpus(self, fp8kv, attention_dp, cuda_graph,
                         overlap_scheduler, low_precision_combine, tp_size,
                         pp_size, ep_size, torch_compile, mtp_nextn,
                         moe_tactic):
        # create_strategy passes use_low_precision_moe_combine to
        # NVLinkOneSided, NVLinkTwoSided, NcclEP, and DeepEPLowLatency. It
        # returns None or AllGatherReduceScatter, without the flag, when
        # attention DP is off or dp_size == 1, moe_tp_size != 1, or the tactic
        # disallows all-to-all. dp_size is tp_size under attention_dp, and
        # moe_tp_size is tp_size // ep_size.
        tactic_allows_alltoall = moe_tactic != "cutlass"
        if moe_tactic == "cutlass":
            from tensorrt_llm._torch.moe.fused_moe.impl_environment import \
                collect_moe_environment

            # Cutlass NVFP4 issues the fused_moe op, which rejects all-to-all
            # unless the build enables the OSS Cutlass MoE GEMM.
            tactic_allows_alltoall = collect_moe_environment().oss_cutlass_moe
        if low_precision_combine and not (attention_dp and tp_size > 1
                                          and tp_size == ep_size
                                          and tactic_allows_alltoall):
            pytest.skip(
                "use_low_precision_moe_combine is unused unless attention_dp, "
                "dp_size > 1, moe_tp_size == 1, and the tactic allows all-to-all"
            )
        skip_unless_moe_tactic_runs_here(moe_tactic)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        # Picewise Cuda Graph cannot be enabled for nvfp4 attention dp.
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=MoeConfig(
                tactic=moe_tactic,
                use_low_precision_moe_combine=low_precision_combine,
            ),
        )

        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(
                f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                speculative_config=mtp_config,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skipif(get_sm_version() != 107,
                        reason="fine-grained sync requires SM107")
    @parametrize_with_ids("torch_compile", [False])
    @parametrize_with_ids("fp8kv,attention_dp,cuda_graph,overlap_scheduler",
                          [(False, False, False, False),
                           (True, False, True, True), (True, True, True, True)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids("moe_tactic", ["trtllm_gen"])
    @parametrize_with_ids("enable_autotuner", [False, True])
    def test_nvfp4_fine_grained_sync(self, fp8kv: bool, attention_dp: bool,
                                     cuda_graph: bool, overlap_scheduler: bool,
                                     torch_compile: bool, mtp_nextn: int,
                                     moe_tactic: str,
                                     enable_autotuner: bool) -> None:
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config,
            moe_config=MoeConfig(tactic=moe_tactic))
        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        with LLM(f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only_mtp",
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 enable_autotuner=enable_autotuner,
                 use_fine_grained_sync=True,
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    # NOTE: the quant_dtype=nvfp4 + fp8kv=True ids never run. nvfp4 needs SM >= 100
    # (skip_pre_blackwell) and fp8kv=True needs SM == 90 (skip_no_hopper), so no GPU
    # passes both. Do not add them back to a test list.
    @parametrize_with_ids(
        "fp8kv,attention_dp,cuda_graph,overlap_scheduler",
        [(False, False, False, False),
         pytest.param(True, False, False, False, marks=skip_no_hopper),
         (False, True, False, False), (False, False, True, False),
         (False, False, False, True), (False, True, True, True),
         pytest.param(True, True, True, True, marks=skip_no_hopper)])
    @parametrize_with_ids("mtp_nextn", [0, 2])
    @parametrize_with_ids("quant_dtype", [
        pytest.param("none", marks=skip_pre_hopper),
        pytest.param("fp8", marks=skip_no_hopper),
        pytest.param("nvfp4", marks=skip_pre_blackwell)
    ])
    def test_no_kv_cache_reuse(self, quant_dtype, mtp_nextn, fp8kv,
                               attention_dp, cuda_graph, overlap_scheduler):
        if quant_dtype == "nvfp4" and mtp_nextn > 0:
            pytest.skip("MTP is not supported for NVFP4")

        model_path = self.MODEL_PATH
        if quant_dtype == "fp8":
            model_path = f"{llm_models_root()}/DeepSeek-V3-Lite/fp8"
        elif quant_dtype == "nvfp4":
            model_path = f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only"

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=False)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
        )
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)

        if quant_dtype == "none":
            assert not fp8kv
        else:
            if fp8kv:
                kv_cache_config.dtype = "fp8"

        with LLM(model_path,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:
            if quant_dtype == "fp8":
                assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            elif quant_dtype == "nvfp4":
                assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @parametrize_with_ids("fp8kv,overlap_scheduler", [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ])
    @parametrize_with_ids("kv_cache_reuse", [True, False])
    @parametrize_with_ids("quant_dtype", [
        pytest.param("none", marks=skip_pre_hopper),
        pytest.param("fp8", marks=skip_pre_hopper),
        pytest.param("nvfp4", marks=skip_pre_blackwell)
    ])
    # currently, chunked prefill is not supported for fp8 and nvfp4
    def test_chunked_prefill(self, quant_dtype, kv_cache_reuse, fp8kv,
                             overlap_scheduler):
        model_path = self.MODEL_PATH
        if quant_dtype == "fp8":
            model_path = f"{llm_models_root()}/DeepSeek-V3-Lite/fp8"
        elif quant_dtype == "nvfp4":
            model_path = f"{llm_models_root()}/DeepSeek-V3-Lite/nvfp4_moe_only"

        if quant_dtype == "none" and fp8kv:
            pytest.skip("only fp8 and nvfp4 support fp8 kv cache")

        assert_reuse = (quant_dtype == "none" and kv_cache_reuse
                        and overlap_scheduler)
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.6,
            enable_block_reuse=kv_cache_reuse,
            # ADP pads an idle rank with a short dummy request; don't commit
            # that partial block while asserting exact reused-block counts.
            **({
                "enable_partial_reuse": False
            } if assert_reuse else {}),
        )
        pytorch_config = dict(disable_overlap_scheduler=not overlap_scheduler, )
        if quant_dtype == "fp8":
            pytorch_config["moe_config"] = fp8_block_scales_moe_config()
        mtp_config = None

        if quant_dtype == "none":
            assert not fp8kv
        else:
            if fp8kv:
                kv_cache_config.dtype = "fp8"

        with LLM(model_path,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=True,
                 max_num_tokens=512,
                 **pytorch_config,
                 enable_attention_dp=True,
                 autotuner_nvmmh_config=(AutoTunerNvMMHConfig()
                                         if quant_dtype == "nvfp4" else None),
                 speculative_config=mtp_config) as llm:

            if quant_dtype == "fp8":
                assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            elif quant_dtype == "nvfp4":
                assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            if assert_reuse:
                assert_kv_cache_reuse_for_llm(llm, [1] + [42] * 255)

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(2)
    @pytest.mark.skip_less_device_memory(60000)
    @pytest.mark.parametrize("mode",
                             ["reuse", "reuse_preempt", "reuse_host_offload"])
    def test_bfloat16_agg_helix_cp2(self, mode: str) -> None:
        """GSM8K on aggregated Helix (TP1 x CP2) with block reuse.

        Aggregated because no cache transceiver is configured: one executor
        runs both the context and generation phases on the CP ranks. Pure MLA
        with no recurrent layers, so no snapshot alignment is involved.
        Every CP rank must claim the same reuse depth in whole ledger blocks
        (tokens_per_block x cp_size = 128 tokens). max_num_tokens=512 chunks
        the few-shot prompts, so reused prefixes reach the cross-rank
        cached-KV gather. reuse_preempt caps the KV pool at a few requests'
        worth of tokens with no host tier, so requests are recompute-paused
        and re-prefilled while reused blocks are claimed and evicted.
        reuse_host_offload adds a host tier to that small pool, so requests
        are suspended instead, evicted blocks move to host memory and reuse
        hits bring them back. TLLM_HELIX_AGG_CHECK_SCHEDULE=1 makes every CP
        rank compare its schedule with the others each iteration.
        """
        kv_cache_kwargs = {}
        llm_kwargs = {}
        if mode in ("reuse_preempt", "reuse_host_offload"):
            # max_tokens counts global ledger tokens under Helix. A GSM8K
            # request needs at most 4096 + 256 tokens, so one always fits, but
            # 32 concurrent requests do not.
            kv_cache_kwargs["max_tokens"] = 6144
            llm_kwargs["max_seq_len"] = 4352
        if mode == "reuse_preempt":
            # No host tier: under Helix, a request that cannot get pages is
            # recompute-paused rather than suspended to a lower tier.
            kv_cache_kwargs["host_cache_size"] = 0
        if mode == "reuse_host_offload":
            kv_cache_kwargs["host_cache_size"] = 8 << 30
        with LLM(
                self.MODEL_PATH,
                tensor_parallel_size=1,
                context_parallel_size=2,
                moe_expert_parallel_size=2,
                cp_config={
                    "cp_type": "HELIX",
                    "tokens_per_block": 64
                },
                max_batch_size=32,
                max_num_tokens=512,
                enable_chunked_prefill=True,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=True,
                    tokens_per_block=64,
                    use_kv_cache_manager_v2=True,
                    free_gpu_memory_fraction=0.6,
                    **kv_cache_kwargs,
                ),
                enable_iter_perf_stats=True,
                max_stats_len=-1,
                env_overrides={"TLLM_HELIX_AGG_CHECK_SCHEDULE": "1"},
                **llm_kwargs,
        ) as llm:
            transceiver = llm.args.cache_transceiver_config
            assert transceiver is None or transceiver.backend is None
            assert llm.args.kv_cache_config.enable_block_reuse
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            # Count reuse and preemption so a pass is not vacuous: a reuse run
            # that never hit the cache, or a small-pool run that never
            # preempted a request, would pass without exercising either.
            stats = llm.get_stats(timeout=2)
            windows = [
                window for s in stats
                for window in (s.get("kvCacheIterationStats") or {}).values()
            ]
            # Missing counters must fail, not read as zero reuse.
            assert windows, "no KV cache iteration stats were reported"
            assert all("iterReusedBlocks" in w for w in windows)
            reused_blocks = sum(w["iterReusedBlocks"] for w in windows)
            offloaded = sum(w.get("iterOffloadBlocks", 0) for w in windows)
            onboarded = sum(w.get("iterOnboardBlocks", 0) for w in windows)
            suspended = sum(s.get("iterSuspendedRequests", 0) for s in stats)
            resumed = sum(s.get("iterResumedRequests", 0) for s in stats)
            paused = sum((s.get("inflightBatchingStats") or {}
                          ).get("numPausedRequests", 0) for s in stats)
            print(f"[reuse] reused_blocks = {reused_blocks}, "
                  f"suspended = {suspended}, resumed = {resumed}, "
                  f"offloaded = {offloaded}, onboarded = {onboarded}, "
                  f"paused = {paused}")
            assert reused_blocks > 0
            if mode == "reuse_preempt":
                assert paused > 0 and offloaded == 0
            if mode == "reuse_host_offload":
                assert suspended > 0 and resumed > 0
                assert offloaded > 0 and onboarded > 0

    def _evaluate_guided_decoding(self, backend: str, mtp_nextn: int, mocker,
                                  **llm_kwargs):
        mocker.patch.dict(os.environ, {"TRTLLM_XGUIDANCE_LENIENT": "1"})
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        cuda_graph_config = CudaGraphConfig(enable_padding=True)
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        llm = LLM(self.MODEL_PATH,
                  guided_decoding_backend=backend,
                  kv_cache_config=kv_cache_config,
                  cuda_graph_config=cuda_graph_config,
                  enable_chunked_prefill=True,
                  max_num_tokens=256,
                  speculative_config=mtp_config,
                  **llm_kwargs)
        with llm:
            task = JsonModeEval(self.MODEL_NAME)
            task.evaluate(llm)

    @parametrize_with_ids("mtp_nextn",
                          [0, pytest.param(2, marks=skip_pre_hopper)])
    @pytest.mark.parametrize("backend", ["xgrammar", "llguidance"])
    def test_guided_decoding(self, backend: str, mtp_nextn: int, mocker):
        self._evaluate_guided_decoding(backend, mtp_nextn, mocker)

    @skip_pre_hopper
    def test_guided_decoding_breakable_prefill_cuda_graph(self, mocker):
        self._evaluate_guided_decoding(
            "xgrammar",
            2,
            mocker,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)

    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("mtp_nextn",
                          [0, pytest.param(2, marks=skip_pre_hopper)])
    @pytest.mark.parametrize("backend", ["xgrammar", "llguidance"])
    def test_guided_decoding_4gpus(self, backend: str, mtp_nextn: int, mocker):
        mocker.patch.dict(os.environ, {"TRTLLM_XGUIDANCE_LENIENT": "1"})
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75)
        cuda_graph_config = CudaGraphConfig(enable_padding=True)
        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn)
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=4,
                  moe_expert_parallel_size=4,
                  enable_attention_dp=True,
                  guided_decoding_backend=backend,
                  kv_cache_config=kv_cache_config,
                  cuda_graph_config=cuda_graph_config,
                  enable_chunked_prefill=True,
                  max_num_tokens=256,
                  speculative_config=mtp_config)
        with llm:
            task = JsonModeEval(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    def test_dummy_load_format(self):
        llm = LLM(
            f"{llm_models_root()}/DeepSeek-V3-Lite/fp8",
            load_format="dummy",
            moe_config=fp8_block_scales_moe_config(),
        )
        with llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(80000)
class TestDeepSeekR1(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-R1"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1"

    @skip_pre_blackwell
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,mtp_nextn,fp8kv,attention_dp,enable_lm_head_tp_in_adp,cuda_graph,overlap_scheduler,max_batch_size,moe_tactic",
        [
            #  Use a larger batch_size to speed up the tests
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         False,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         False,
                         False,
                         True,
                         True,
                         32,
                         "trtllm_gen",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         True,
                         True,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         True,
                         True,
                         True,
                         True,
                         32,
                         "trtllm_gen",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(4,
                         1,
                         4,
                         3,
                         False,
                         True,
                         True,
                         True,
                         True,
                         16,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(4)),
            pytest.param(8,
                         1,
                         8,
                         0,
                         True,
                         True,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         1,
                         0,
                         True,
                         True,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(4,
                         1,
                         1,
                         0,
                         True,
                         True,
                         False,
                         True,
                         True,
                         16,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(4)),
            pytest.param(8,
                         1,
                         8,
                         1,
                         True,
                         True,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         8,
                         1,
                         True,
                         True,
                         False,
                         True,
                         True,
                         8,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(1,
                         4,
                         1,
                         1,
                         True,
                         True,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(4)),
        ],
        ids=[
            "latency", "latency_trtllmgen", "latency_adp_lmtp",
            "latency_trtllmgen_adp_lmtp", "latency_adp_lmtp_tp4", "throughput",
            "throughput_tp8", "throughput_tp4", "throughput_mtp",
            "throughput_bs8_mtp", "throughput_pp4_mtp"
        ])
    def test_nvfp4_multi_gpus(self, tp_size, pp_size, ep_size, mtp_nextn, fp8kv,
                              attention_dp, enable_lm_head_tp_in_adp,
                              cuda_graph, overlap_scheduler, max_batch_size,
                              moe_tactic):
        skip_unless_moe_tactic_runs_here(moe_tactic)

        # Wrong MTP draft tokens cannot be caught by the accuracy scores:
        # rejected drafts are regenerated by the target model, so accuracy
        # stays intact and the only observable symptom is a collapsed
        # acceptance length (https://nvbugs/6460072). Assert on it for the
        # ADP + LM-head-TP cases, whose draft sampling takes a dedicated path.
        check_acceptance = mtp_nextn > 0 and enable_lm_head_tp_in_adp

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.70)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-FP4",
                 max_batch_size=max_batch_size,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 enable_lm_head_tp_in_adp=enable_lm_head_tp_in_adp,
                 enable_iter_perf_stats=check_acceptance,
                 max_stats_len=-1,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=mtp_config) as llm:

            assert llm.args.moe_config.tactic == moe_tactic
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            # This covers the case with relatively large seqlen in the generation phase.
            task = CnnDailymail(self.MODEL_NAME)
            task.evaluate(llm)
            # Commented out because GPQA takes too long to run
            # task = GPQADiamond(self.MODEL_NAME)
            # task.evaluate(llm,
            #               extra_evaluator_kwargs=dict(apply_chat_template=True))

            if check_acceptance:
                stats = llm.get_stats(timeout=2)
                spec_iters = [
                    stat['specDecodingStats'] for stat in stats
                    if stat.get('specDecodingStats')
                    and stat['specDecodingStats']['numDraftTokens'] > 0
                ]
                assert spec_iters, \
                    "No iterations with speculative decoding stats"
                accepted = sum(s["numAcceptedTokens"] for s in spec_iters)
                reqs = sum(s["numRequestsWithDraftTokens"] for s in spec_iters)
                acceptance_length = (accepted + reqs) / reqs

                assert acceptance_length >= 1.5, (
                    f"MTP acceptance length {acceptance_length:.2f} < 1.5: "
                    "draft tokens are likely wrong in the ADP + LM-head-TP "
                    "sampling path.")

        import gc
        gc.collect()
        torch.cuda.empty_cache()

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(95000)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,mtp_nextn,fp8kv,attention_dp,cuda_graph,overlap_scheduler,max_batch_size,moe_tactic",
        [
            #  Use a larger batch_size to speed up the tests
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         False,
                         True,
                         True,
                         32,
                         "trtllm_gen",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         8,
                         0,
                         True,
                         True,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         1,
                         0,
                         True,
                         True,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(4,
                         1,
                         1,
                         0,
                         True,
                         True,
                         True,
                         True,
                         16,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(4)),
            pytest.param(8,
                         1,
                         8,
                         1,
                         True,
                         True,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8,
                         1,
                         8,
                         1,
                         True,
                         True,
                         True,
                         True,
                         8,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
        ],
        ids=[
            "latency", "latency_trtllmgen", "throughput", "throughput_tp8",
            "throughput_tp4", "throughput_mtp", "throughput_bs8_mtp"
        ])
    def test_nvfp4_multi_gpus_sm120(self, tp_size, pp_size, ep_size, mtp_nextn,
                                    fp8kv, attention_dp, cuda_graph,
                                    overlap_scheduler, max_batch_size,
                                    moe_tactic, mocker):
        skip_unless_moe_tactic_runs_here(moe_tactic)

        # SM120 (96 GB GPUs) is tight on memory for this DeepSeek-R1 NVFP4 config;
        # expandable_segments avoids OOM from cache fragmentation when the autotuner
        # asks for a large contiguous workspace after kv_cache allocation.
        patch_mpi_pool_session_for_env(
            mocker, {"PYTORCH_ALLOC_CONF": "expandable_segments:True"})

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-0528-FP4-v2",
                 max_batch_size=max_batch_size,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:

            assert llm.args.moe_config.tactic == moe_tactic
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            # This covers the case with relatively large seqlen in the generation phase.
            task = CnnDailymail(self.MODEL_NAME)
            task.evaluate(llm)
            # Commented out because GPQA takes too long to run
            # task = GPQADiamond(self.MODEL_NAME)
            # task.evaluate(llm,
            #               extra_evaluator_kwargs=dict(apply_chat_template=True))

    @skip_pre_blackwell
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,mtp_nextn,fp8kv,attention_dp,cuda_graph,overlap_scheduler,max_batch_size,moe_tactic",
        [
            #  Use a larger batch_size to speed up the tests
            pytest.param(8,
                         1,
                         4,
                         3,
                         False,
                         False,
                         True,
                         True,
                         32,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(4,
                         1,
                         1,
                         0,
                         True,
                         True,
                         True,
                         True,
                         16,
                         "cutlass",
                         marks=pytest.mark.skip_less_mpi_world_size(4)),
        ],
        ids=["latency", "throughput_tp4"])
    def test_nvfp4_multi_gpus_chunked_prefill(self, tp_size, pp_size, ep_size,
                                              mtp_nextn, fp8kv, attention_dp,
                                              cuda_graph, overlap_scheduler,
                                              max_batch_size, moe_tactic):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.70)
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = _deepseek_v3_mtp_config(mtp_nextn, moe_tactic)
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-FP4",
                 max_batch_size=max_batch_size,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 enable_chunked_prefill=True,
                 max_num_tokens=512) as llm:

            assert llm.args.moe_config.tactic == moe_tactic
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    def test_nvfp4_multi_gpus_corner_case(self):
        """Test the corner case of the NVFP4 model.

        When using the same value for max_seq_len and max_num_tokens, there will
        be no enough kv block for the dummy requests in CUDA graph warmup when
        creating the py_executor before estimating kv cache. Then CUDA graph
        capture will be triggered when estimating kv cache. This may cause some
        errors. More info in https://nvbugs/5485325.
        """
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.80,
                                        dtype="fp8",
                                        enable_block_reuse=False)
        moe_tactic = sm100f_moe_tactic_or_cutlass("trtllm_gen")
        pytorch_config = dict(disable_overlap_scheduler=False,
                              cuda_graph_config=CudaGraphConfig(
                                  enable_padding=True, max_batch_size=1024),
                              moe_config=MoeConfig(tactic=moe_tactic))

        mtp_config = _deepseek_v3_mtp_config(1, moe_tactic)
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-FP4",
                 tensor_parallel_size=8,
                 pipeline_parallel_size=1,
                 moe_expert_parallel_size=8,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=False,
                 speculative_config=mtp_config,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 max_seq_len=5120,
                 max_num_tokens=5120) as llm:

            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_mpi_world_size(8)
    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(140000)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,mtp_nextn,fp8kv,attention_dp,cuda_graph,overlap_scheduler,max_batch_size,moe_tactic",
        [(8, 1, 4, 3, False, False, True, True, 1, None),
         (8, 1, 8, 0, True, True, True, True, 24, None),
         (8, 1, 8, 1, True, True, True, True, 24, None),
         (8, 1, 8, 1, True, True, True, True, 24, "trtllm_gen")],
        ids=[
            "latency", "throughput", "throughput_mtp", "throughput_mtp_trtllm"
        ])
    def test_fp8_blockscale(self, tp_size, pp_size, ep_size, mtp_nextn, fp8kv,
                            attention_dp, cuda_graph, overlap_scheduler,
                            max_batch_size, moe_tactic):
        # None selects the FP8 block-scale default for this GPU.
        if moe_tactic is None:
            moe_tactic = fp8_block_scales_moe_tactic()
        else:
            skip_unless_moe_tactic_runs_here(moe_tactic)
        if is_sm_100f():
            moe_config = MoeConfig(tactic=moe_tactic, max_num_tokens=16384)
            kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6)
        else:
            moe_config = MoeConfig(tactic=moe_tactic)
            kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=moe_config,
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(max_draft_len=mtp_nextn,
                                           moe_tactic=moe_tactic)
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1",
                 max_batch_size=max_batch_size,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_mpi_world_size(8)
    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(140000)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,mtp_nextn,fp8kv,attention_dp,cuda_graph,overlap_scheduler,max_batch_size",
        [(8, 1, 4, 3, False, False, True, True, 1),
         (8, 1, 8, 0, True, True, True, True, 24)],
        ids=["latency", "throughput"])
    def test_fp8_blockscale_chunked_prefill(self, tp_size, pp_size, ep_size,
                                            mtp_nextn, fp8kv, attention_dp,
                                            cuda_graph, overlap_scheduler,
                                            max_batch_size):
        if is_sm_100f():
            moe_config = fp8_block_scales_moe_config(max_num_tokens=16384)
            kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6)
        else:
            moe_config = MoeConfig()
            kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=moe_config,
        )

        if fp8kv:
            kv_cache_config.dtype = "fp8"

        mtp_config = None
        if mtp_nextn > 0:
            mtp_config = MTPDecodingConfig(
                max_draft_len=mtp_nextn,
                moe_tactic=fp8_block_scales_moe_tactic())
        with LLM(f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1",
                 max_batch_size=max_batch_size,
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 speculative_config=mtp_config,
                 enable_chunked_prefill=True,
                 max_num_tokens=512) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES

            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)


def _make_deepseekv4_eplb_config(model_path, layer_updates_per_iter, ep_size=8):
    """Build a MoeLoadBalancerConfig for DeepSeek V4 from the HF config.

    All V4 layers run MoE (no first_k_dense_replace prefix), so static
    assignments cover every layer in 0..num_hidden_layers-1. Extra slots
    per rank match the TestNemotronV3Super pattern (16 redundant per rank).
    """
    with open(f"{model_path}/config.json") as f:
        cfg = json.load(f)
    num_experts = cfg["n_routed_experts"]
    num_slots = num_experts + 16 * ep_size
    if layer_updates_per_iter > 0:
        return MoeLoadBalancerConfig(
            num_slots=num_slots, layer_updates_per_iter=layer_updates_per_iter)
    num_hidden_layers = cfg["num_hidden_layers"]
    initial_global_assignments = {
        i: [(i + j) % num_experts for j in range(num_slots)]
        for i in range(num_hidden_layers)
    }
    return MoeLoadBalancerConfig(
        num_slots=num_slots,
        initial_global_assignments=initial_global_assignments,
        layer_updates_per_iter=0)


DEEPSEEKV4_TEST_MAX_BATCH_SIZE = 128
# DeepSeek-V4-Pro (~806 GB) fits on 4 GPUs only with 288 GB-class memory.
DEEPSEEKV4_PRO_4GPU_MIN_MEMORY_MB = 250000


@skip_pre_blackwell
@pytest.mark.skip_device_not_contain(["GB300"])
@pytest.mark.timeout(GSM8K_TEST_TIMEOUT)
class TestDeepSeekV41(LlmapiAccuracyTestHarness):
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash"

    # Checkpoint suffix: DeepSeek's MXFP4 experts, NVFP4 experts, and NVFP4 experts with MXFP4 Engram tables.
    @pytest.mark.parametrize("tp_size,attention_dp,checkpoint", [
        pytest.param(4,
                     False,
                     "",
                     id="mxfp4-tp4",
                     marks=pytest.mark.skip_less_mpi_world_size(4)),
        pytest.param(4,
                     False,
                     "-NVFP4",
                     id="nvfp4-tp4",
                     marks=pytest.mark.skip_less_mpi_world_size(4)),
        pytest.param(4,
                     True,
                     "-NVFP4",
                     id="nvfp4-dp4",
                     marks=pytest.mark.skip_less_mpi_world_size(4)),
        pytest.param(8,
                     False,
                     "-NVFP4",
                     id="nvfp4-tp8",
                     marks=pytest.mark.skip_less_mpi_world_size(8)),
        pytest.param(8,
                     True,
                     "-NVFP4",
                     id="nvfp4-dp8",
                     marks=pytest.mark.skip_less_mpi_world_size(8)),
        pytest.param(4,
                     True,
                     "-1017-NVFP4",
                     id="nvfp4-1017-dp4",
                     marks=pytest.mark.skip_less_mpi_world_size(4)),
    ])
    def test_gsm8k_dspark(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                          tp_size: int, attention_dp: bool,
                          checkpoint: str) -> None:
        for name in tuple(os.environ):
            if name.startswith("TRTLLM_V41_"):
                monkeypatch.delenv(name)

        with LLM(
                self.MODEL_PATH + checkpoint,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=tp_size,
                gpus_per_node=4,
                enable_attention_dp=attention_dp,
                custom_tokenizer="deepseek_v41",
                trust_remote_code=True,
                max_seq_len=8192,
                max_num_tokens=8192,
                max_batch_size=64,
                enable_chunked_prefill=True,
                disable_overlap_scheduler=False,
                enable_iter_perf_stats=True,
                cuda_graph_config=CudaGraphConfig(
                    batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True),
                moe_config=MoeConfig(tactic="trtllm_gen"),
                allreduce_strategy="NCCL",
                kv_cache_config=KvCacheConfig(dtype="fp8",
                                              enable_block_reuse=True,
                                              enable_swa_scratch_reuse=False,
                                              tokens_per_block=128,
                                              max_tokens=262144,
                                              free_gpu_memory_fraction=0.5),
                sparse_attention_config={"algorithm": "csa2"},
                speculative_config=DSparkDecodingConfig(max_draft_len=5),
        ) as llm:
            request_outputs = []
            evaluate_gsm8k(llm, tmp_path, request_outputs=request_outputs)
            assert request_outputs
            for output in request_outputs:
                assert output.finished
                assert output.decoding_iter > 0
            # Request metrics include every attention-DP rank.
            acceptance_length = sum(
                output.avg_decoded_tokens_per_iter * output.decoding_iter
                for output in request_outputs) / sum(
                    output.decoding_iter for output in request_outputs)
            print(f"[AL] DS-V4.1{checkpoint} tp={tp_size} "
                  f"attention_dp={attention_dp}: {acceptance_length:.3f}")
            assert acceptance_length >= 3.0, (
                f"DSpark acceptance length {acceptance_length:.3f} < 3.0")

    @pytest.mark.skip_less_device(4)
    @pytest.mark.threadleak(enabled=False)
    def test_breakable_prefill_cuda_graph(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Breakable prefill graphs give eager prefill's greedy tokens on DEP4.

        Bounded replay plans every attention-DP prefill batch, so the 128- and 1,500-token
        prompts both run eagerly with the decoder pass from its own graphs.
        """
        for name in tuple(os.environ):
            if name.startswith("TRTLLM_V41_"):
                monkeypatch.delenv(name)

        # Text keeps the greedy choices well apart; graph and eager rounding differ slightly.
        text = (
            "TensorRT-LLM accelerates reliable large language model inference "
            "with efficient attention, parallelism, and CUDA graphs. ") * 100
        sampling_params = SamplingParams(max_tokens=8,
                                         min_tokens=8,
                                         temperature=0,
                                         ignore_eos=True,
                                         detokenize=False,
                                         add_special_tokens=False)

        def run(backend):
            with LLM(
                    self.MODEL_PATH + "-NVFP4",
                    tensor_parallel_size=4,
                    moe_expert_parallel_size=4,
                    gpus_per_node=4,
                    enable_attention_dp=True,
                    custom_tokenizer="deepseek_v41",
                    trust_remote_code=True,
                    # Breakable prefill graphs serve the checkpoint text-only.
                    disable_mm_encoder=True,
                    max_seq_len=4096,
                    max_num_tokens=2048,
                    max_batch_size=8,
                    cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4, 8],
                                                      enable_padding=True),
                    moe_config=MoeConfig(tactic="trtllm_gen"),
                    kv_cache_config=KvCacheConfig(dtype="fp8",
                                                  enable_block_reuse=False,
                                                  tokens_per_block=128,
                                                  max_tokens=65536,
                                                  free_gpu_memory_fraction=0.5),
                    sparse_attention_config={"algorithm": "csa2"},
                    prefill_cuda_graph_backend=backend,
                    prefill_capture_num_tokens=[128, 256, 512, 1024]) as llm:
                text_ids = llm.tokenizer.encode(text, add_special_tokens=False)
                token_ids = []
                for prompt in (text_ids[:128], text_ids[:1500]):
                    output = llm.generate_async(
                        prompt, sampling_params=sampling_params).result()
                    token_ids.append(output.outputs[0].token_ids)
                return token_ids

        assert run(PrefillCudaGraphBackend.BREAKABLE) == run(
            PrefillCudaGraphBackend.DISABLED)


_DEEPSEEK_V4_GSM8K_SYSTEM_PROMPT = (
    "Solve the problem carefully. End your response with a final line exactly "
    "in the form #### <answer>, using the simplest numeric form without units "
    "or trailing zeros.")

DEEPSEEKV4_PARALLELISM = pytest.mark.parametrize("tp_size,attention_dp", [
    pytest.param(
        4, True, id="dp4", marks=pytest.mark.skip_less_mpi_world_size(4)),
    pytest.param(
        8, True, id="dp8", marks=pytest.mark.skip_less_mpi_world_size(8)),
])


def _skip_unless_deepseekv4_4gpu_memory(tp_size, min_device_memory_for_4gpus):
    """Skip the 4-GPU case on GPUs too small for the checkpoint.

    ``min_device_memory_for_4gpus`` (MB): e.g. DeepSeek-V4-Pro needs 288
    GB-class GPUs. The rank count is DEEPSEEKV4_PARALLELISM's marker.
    """
    if tp_size == 4:
        # Query the GPUs directly: get_device_memory() falls back to host memory
        # when nvidia-smi fails, which says nothing about GPU capacity.
        local_gpus = min(tp_size, torch.cuda.device_count())
        if local_gpus == 0:
            pytest.skip("Cannot determine GPU memory for the 4-GPU DeepSeek-V4 "
                        "configuration")
        gpu_memory_mb = min(
            torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)
            for i in range(local_gpus))
        if gpu_memory_mb < min_device_memory_for_4gpus:
            pytest.skip(
                f"4 GPUs need at least {min_device_memory_for_4gpus} MB "
                "each for this DeepSeek-V4 checkpoint")


def _deepseekv4_pro_agg_llm_kwargs(tp_size=8, attention_dp=True, **overrides):
    kwargs = dict(
        tensor_parallel_size=tp_size,
        moe_expert_parallel_size=tp_size,
        moe_config=MoeConfig(tactic="trtllm_gen"),
        enable_attention_dp=attention_dp,
        max_seq_len=4096,
        max_batch_size=16,
        max_num_tokens=8192,
        custom_tokenizer="deepseek_v4",
        # Cap the KV cache so the padded CUDA-graph capture (batch sizes up to
        # 1024) and other post-KV resources have headroom; without this the
        # default fraction (~0.9) leaves too little and engine init OOMs on
        # large-memory GPUs. These tests need very little KV.
        kv_cache_config=KvCacheConfig(enable_block_reuse=False,
                                      tokens_per_block=128,
                                      dtype="fp8",
                                      host_cache_size=0,
                                      free_gpu_memory_fraction=0.6),
        cuda_graph_config=CudaGraphConfig(batch_sizes=[
            1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 768, 1024
        ],
                                          enable_padding=True),
        speculative_config=MTPDecodingConfig(max_draft_len=1),
    )
    kwargs.update(overrides)
    return kwargs


def _run_deepseekv4_eplb(model_name: str,
                         model_path: str,
                         moe_tactic: str,
                         eplb_config: MoeLoadBalancerConfig,
                         mtp_nextn: int = 0,
                         tensor_parallel_size: int = 4) -> None:
    # Default config targets 4x B300 (~288 GB/GPU): plenty of headroom at
    # TP=4 for V4-Flash NVFP4 (~36 GB/rank weights) or V4-Flash-Base FP8
    # (~71 GB/rank weights), even with EPLB redundancy + DeepGemm MoE
    # workspace + cuda graph capture.
    kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
    pytorch_config = dict(cuda_graph_config=CudaGraphConfig(),
                          moe_config=MoeConfig(tactic=moe_tactic,
                                               load_balancer=eplb_config))
    mtp_config = (MTPDecodingConfig(
        num_nextn_predict_layers=mtp_nextn) if mtp_nextn > 0 else None)
    with LLM(model_path,
             tensor_parallel_size=tensor_parallel_size,
             moe_expert_parallel_size=tensor_parallel_size,
             kv_cache_config=kv_cache_config,
             enable_attention_dp=True,
             max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
             max_seq_len=4096,
             **pytorch_config,
             speculative_config=mtp_config) as llm:
        task = GSM8K(model_name)
        task.evaluate(llm)


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV4Flash(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash"

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_auto_dtype(self):
        # Aggregate (non-disagg, non-EPLB) coverage. NVFP4 weights are ~71
        # GB/rank at TP=2, ~36 GB/rank at TP=4 — TP=4 fits comfortably on
        # 4x B200 178GB. The TRTLLM-Gen MoE is pinned because it serves the
        # V4-Flash MXFP4 routed experts.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 moe_config=MoeConfig(tactic="trtllm_gen"),
                 enable_attention_dp=True,
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 guided_decoding_backend="xgrammar",
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 kv_cache_config=kv_cache_config) as llm:
            assert_guided_decoding_regex(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_nvfp4_kv(self):
        kv_cache_config = KvCacheConfig(dtype="nvfp4",
                                        free_gpu_memory_fraction=0.5)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 moe_config=MoeConfig(tactic="trtllm_gen"),
                 enable_attention_dp=True,
                 enable_chunked_prefill=True,
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 max_num_tokens=512,
                 kv_cache_config=kv_cache_config) as llm:
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_no_rubin
    @pytest.mark.skip_less_mpi_world_size(4)
    def test_nvfp4_plus(self, monkeypatch):
        # Serves the MXFP4 routed experts as NVFP4_PLUS on the CuteDSL MoE:
        # the E8M0 weight scales convert exactly to UE5M3, and activations are
        # quantized to E2M1 with a UE5M3 scale per 32 elements. env_overrides
        # sets the override in this process and on every worker rank;
        # monkeypatch removes it from this process once the test ends.
        env = {"OVERRIDE_QUANT_ALGO": "NVFP4_PLUS"}
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
        with LLM(self.MODEL_PATH,
                 env_overrides=env,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 moe_config=MoeConfig(tactic="cutedsl.grouped_gemm"),
                 enable_attention_dp=True,
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 kv_cache_config=kv_cache_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_acc_spec="moe_quant_algo=NVFP4_PLUS")

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_tep_mtp_separate_draft_kv_cache(self):
        # TEP (attention_dp=False) + one-model MTP exercises the separate draft
        # KV cache manager path. CUDA graphs cover draft capture and replay.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        dtype="fp8")
        with LLM(
                self.MODEL_PATH,
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                moe_config=MoeConfig(tactic="trtllm_gen"),
                enable_attention_dp=False,
                speculative_config=MTPDecodingConfig(max_draft_len=1),
                max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                max_seq_len=4096,
                max_num_tokens=4096,
                cuda_graph_config=CudaGraphConfig(enable_padding=True),
                kv_cache_config=kv_cache_config,
                max_stats_len=-1,
                enable_iter_perf_stats=True,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            assert_acceptance_length_for_llm(
                "TestDeepSeekV4Flash::test_tep_mtp_separate_draft_kv_cache",
                llm,
            )

    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("moe_tactic", ["trtllm_gen", "deepgemm.mega_moe"])
    def test_nvfp4_4gpus_static_eplb(self, moe_tactic):
        eplb_config = _make_deepseekv4_eplb_config(self.MODEL_PATH,
                                                   layer_updates_per_iter=0,
                                                   ep_size=4)
        _run_deepseekv4_eplb(self.MODEL_NAME, self.MODEL_PATH, moe_tactic,
                             eplb_config)

    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("moe_tactic", ["trtllm_gen"])
    @parametrize_with_ids("mtp_nextn", [0, 1])
    def test_nvfp4_4gpus_online_eplb(self, moe_tactic, mtp_nextn):
        eplb_config = _make_deepseekv4_eplb_config(self.MODEL_PATH,
                                                   layer_updates_per_iter=2,
                                                   ep_size=4)
        _run_deepseekv4_eplb(self.MODEL_NAME,
                             self.MODEL_PATH,
                             moe_tactic,
                             eplb_config,
                             mtp_nextn=mtp_nextn)

    @DEEPSEEKV4_PARALLELISM
    @pytest.mark.threadleak(enabled=False)
    def test_mixed_breakable_cuda_graph(self, tp_size, attention_dp):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)
        base_prompt_ids = tokenizer.encode(
            "TensorRT-LLM accelerates reliable large language model inference "
            "with efficient attention, parallelism, and CUDA graphs. ",
            add_special_tokens=False,
        )
        assert base_prompt_ids

        def make_prompt(prompt_length):
            return (base_prompt_ids *
                    ((prompt_length + len(base_prompt_ids) - 1) //
                     len(base_prompt_ids)))[:prompt_length]

        generation_prompt = make_prompt(64)
        context_prompt = make_prompt(129)
        sampling_params = SamplingParams(
            max_tokens=8,
            min_tokens=8,
            seed=42,
            temperature=0,
            ignore_eos=True,
            detokenize=False,
            add_special_tokens=False,
        )
        common_llm_kwargs = dict(
            tensor_parallel_size=tp_size,
            moe_expert_parallel_size=tp_size,
            moe_config=MoeConfig(tactic="trtllm_gen"),
            enable_attention_dp=attention_dp,
            max_batch_size=8,
            max_num_tokens=1024,
            max_seq_len=2048,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                dtype="fp8",
                free_gpu_memory_fraction=0.6,
            ),
            cuda_graph_config=CudaGraphConfig(
                batch_sizes=[1, 2, 4, 6, 8],
                enable_padding=True,
            ),
        )

        def run(backend):
            with LLM(
                    self.MODEL_PATH,
                    **common_llm_kwargs,
                    prefill_cuda_graph_backend=backend,
                    prefill_capture_num_tokens=[128, 256, 512, 1024],
            ) as llm:
                generation_request = llm.generate_async(
                    generation_prompt,
                    sampling_params=sampling_params,
                    streaming=True,
                )
                next(generation_request)
                assert not generation_request.finished

                # Admit a context request while the first request is decoding.
                context_request = llm.generate_async(
                    context_prompt,
                    sampling_params=sampling_params,
                    streaming=False,
                )
                generation_output = generation_request.result()
                context_output = context_request.result()
                return [
                    generation_output.outputs[0].token_ids,
                    context_output.outputs[0].token_ids,
                ]

        eager_token_ids = run(PrefillCudaGraphBackend.DISABLED)
        breakable_token_ids = run(PrefillCudaGraphBackend.BREAKABLE)
        assert breakable_token_ids == eager_token_ids


_DEEPSEEK_V4_GSM8K_SYSTEM_PROMPT = (
    "Solve the problem carefully. End your response with a final line exactly "
    "in the form #### <answer>, using the simplest numeric form without units "
    "or trailing zeros.")


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV4Pro(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Pro"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Pro"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        system_prompt=_DEEPSEEK_V4_GSM8K_SYSTEM_PROMPT,
    )

    @DEEPSEEKV4_PARALLELISM
    def test_gsm8k_full_accuracy(self, tp_size, attention_dp):
        _skip_unless_deepseekv4_4gpu_memory(
            tp_size,
            min_device_memory_for_4gpus=DEEPSEEKV4_PRO_4GPU_MIN_MEMORY_MB)
        with LLM(self.MODEL_PATH,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 **_deepseekv4_pro_agg_llm_kwargs(
                     tp_size=tp_size, attention_dp=attention_dp)) as llm:
            task = GSM8K(self.MODEL_NAME)
            acc_params = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=llm.args.speculative_config.decoding_type)
            assert acc_params.num_samples == GSM8K.NUM_SAMPLES
            with mock.patch.dict(os.environ, {"INTEGRATION_TEST": "0"}):
                task.evaluate(
                    llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV4ProDSpark(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Pro"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Pro-DSpark"
    # NVFP4 export (nvidia/deepseek-v4-pro-nvfp4-dspark) with the embedded
    # DSpark drafter.
    NVFP4_MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Pro-nvfp4-DSpark"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        system_prompt=_DEEPSEEK_V4_GSM8K_SYSTEM_PROMPT,
    )

    @DEEPSEEKV4_PARALLELISM
    def test_gsm8k_megamoe_deepgemm(self, tp_size, attention_dp):
        _skip_unless_deepseekv4_4gpu_memory(
            tp_size,
            min_device_memory_for_4gpus=DEEPSEEKV4_PRO_4GPU_MIN_MEMORY_MB)
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.5)
        # A target tactic does not reach the drafter; pin it to the same
        # implementation.
        moe_tactic = "deepgemm.mega_moe"
        spec_config = DSparkDecodingConfig(max_draft_len=5,
                                           speculative_model=self.MODEL_PATH,
                                           moe_tactic=moe_tactic)
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=tp_size,
                 enable_attention_dp=attention_dp,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 disable_overlap_scheduler=True,
                 custom_tokenizer="deepseek_v4",
                 max_stats_len=-1,
                 enable_iter_perf_stats=True,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=spec_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            acc_params = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=llm.args.speculative_config.decoding_type)
            assert acc_params.num_samples == GSM8K.NUM_SAMPLES
            with mock.patch.dict(os.environ, {"INTEGRATION_TEST": "0"}):
                task.evaluate(
                    llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            acceptance_length = compute_acceptance_length(llm)
            print(f"[AL] test_gsm8k_megamoe_deepgemm[dp{tp_size}] "
                  f"acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length(
                f"TestDeepSeekV4ProDSpark::test_gsm8k_megamoe_deepgemm[dp{tp_size}]",
                acceptance_length)

    @DEEPSEEKV4_PARALLELISM
    def test_gsm8k_megamoe_deepgemm_draft_len_schedule(self, tp_size,
                                                       attention_dp):
        """GSM8K under a schedule that trims, then turns off, verified drafts.

        The evaluation submits every sample up front, so each attention-DP
        rank first runs full batches without speculation and then passes
        through the shorter and the full draft length as it drains, out of
        step with its peers.
        """
        _skip_unless_deepseekv4_4gpu_memory(
            tp_size,
            min_device_memory_for_4gpus=DEEPSEEKV4_PRO_4GPU_MIN_MEMORY_MB)
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.5)
        schedule = {32: 5, 96: 3}
        spec_config = DSparkDecodingConfig(max_draft_len=5,
                                           draft_len_schedule=schedule,
                                           speculative_model=self.MODEL_PATH)
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=tp_size,
                 enable_attention_dp=attention_dp,
                 moe_config=MoeConfig(backend="MEGAMOE_DEEPGEMM"),
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 disable_overlap_scheduler=True,
                 custom_tokenizer="deepseek_v4",
                 max_stats_len=-1,
                 enable_iter_perf_stats=True,
                 speculative_config=spec_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            acc_params = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=llm.args.speculative_config.decoding_type)
            assert acc_params.num_samples == GSM8K.NUM_SAMPLES
            with mock.patch.dict(os.environ, {"INTEGRATION_TEST": "0"}):
                task.evaluate(
                    llm, extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            # The schedule decides how many steps speculate, so the acceptance
            # length has no fixed floor; this still requires that some did.
            acceptance_length = compute_acceptance_length(llm)
            print(f"[AL] draft_len_schedule[dp{tp_size}] "
                  f"acceptance_length = {acceptance_length:.3f}")

    @pytest.mark.skip_less_device_memory(DEEPSEEKV4_PRO_4GPU_MIN_MEMORY_MB)
    @pytest.mark.skip_less_mpi_world_size(4)
    def test_gsm8k_dep4_megamoe_cutedsl(self):
        # MegaMoE CuTe DSL is the backend that serves the NVFP4 export. DEP4
        # doubles the per-rank model footprint relative to DEP8, so bound both
        # the serving and the CUDA-graph batch to what fits without a warmup
        # OOM.
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.5)
        # A target tactic does not reach the drafter; pin it to the same
        # implementation.
        moe_tactic = "cutedsl.mega_moe"
        spec_config = DSparkDecodingConfig(
            max_draft_len=5,
            speculative_model=self.NVFP4_MODEL_PATH,
            moe_tactic=moe_tactic)
        # Build the evaluator (dataset and harness) before the LLM claims the
        # GPUs.
        task = GSM8K(self.MODEL_NAME)
        evaluator = task.create_evaluator(GSM8K.NUM_SAMPLES,
                                          self.EXTRA_EVALUATOR_KWARGS)
        with LLM(self.NVFP4_MODEL_PATH,
                 attn_backend="TRTLLM",
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 enable_attention_dp=True,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 max_batch_size=64,
                 cuda_graph_config=CudaGraphConfig(max_batch_size=64),
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 disable_overlap_scheduler=True,
                 custom_tokenizer="deepseek_v4",
                 max_stats_len=-1,
                 enable_iter_perf_stats=True,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=spec_config) as llm:
            acc_params = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=llm.args.speculative_config.decoding_type)
            assert acc_params.num_samples == GSM8K.NUM_SAMPLES
            with mock.patch.dict(os.environ, {"INTEGRATION_TEST": "0"}):
                task.evaluate(llm, prepared_evaluator=evaluator)
            # Gate on acceptance as well as on the score: a drafter regression
            # on this backend costs speed only, which the accuracy gate
            # cannot see.
            acceptance_length = compute_acceptance_length(llm)
            print(f"[AL] test_gsm8k_dep4_megamoe_cutedsl "
                  f"acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length(
                "TestDeepSeekV4ProDSpark::test_gsm8k_dep4_megamoe_cutedsl",
                acceptance_length)


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV4FlashDSpark(LlmapiAccuracyTestHarness):
    # V4-Flash with its embedded DSpark drafter and NVFP4 routed experts.
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash-nvfp4-DSpark"

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_gsm8k_dep4_confidence_scheduling(self, tmp_path: Path) -> None:
        """Confidence-scheduled DSpark verification keeps GSM8K accuracy on DEP4."""
        batch_sizes = [1, 2, 4, 8, 16, 32, 64]
        # Compact verify windows cost less than native K+1 rows, as in a measured table.
        cost_table = tmp_path / "dspark_costs.json"
        cost_table.write_text(
            json.dumps({
                "schema_version": 3,
                "costs": {
                    "5": {
                        str(g): {
                            "token_counts": [0, 3 * g, 4 * g, 5 * g],
                            "step_time_ms": [10.0, 8.5, 9.0, 9.5],
                        }
                        for g in batch_sizes
                    }
                },
            }))
        spec_config = DSparkDecodingConfig(
            max_draft_len=5,
            speculative_model=self.MODEL_PATH,
            enable_confidence_scheduling=True,
            confidence_cost_table_path=str(cost_table))
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 enable_attention_dp=True,
                 moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL"),
                 max_batch_size=64,
                 cuda_graph_config=CudaGraphConfig(batch_sizes=batch_sizes,
                                                   enable_padding=True),
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 kv_cache_config=KvCacheConfig(enable_block_reuse=False,
                                               free_gpu_memory_fraction=0.5),
                 enable_chunked_prefill=False,
                 disable_overlap_scheduler=True,
                 speculative_config=spec_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            with mock.patch.dict(os.environ, {"INTEGRATION_TEST": "0"}):
                task.evaluate(llm)


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV41FlashDSpark(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash"

    @pytest.mark.skip_less_mpi_world_size(4)
    # nvfp4_1017: the 1017 NVFP4 export, with NVFP4 routed experts and MXFP4 Engram tables.
    @parametrize_with_ids("nvfp4_1017", [False, True])
    @parametrize_with_ids("attention_dp", [False, True])
    @parametrize_with_ids("bounded_replay", [False, True])
    def test_gsm8k_tp4(self, bounded_replay: bool, attention_dp: bool,
                       nvfp4_1017: bool, monkeypatch: pytest.MonkeyPatch,
                       tmp_path: Path) -> None:
        """Full GSM8K with DSpark, block reuse and concurrent requests."""
        env = {
            "TRTLLM_V41_ENCODER_REPLAY": str(int(bounded_replay)),
            "TRTLLM_V41_DECODER_BOUNDED_REPLAY": str(int(bounded_replay)),
            "TLLM_KV_CACHE_MANAGER_V2_BACKEND": "cpp",
            "TLLM_EVAL_MAX_IN_FLIGHT": "128",
            "TLLM_EVAL_PARTIAL_SCORES_EVERY": "64",
        }
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        # Keep the full accuracy gate instead of the one-sample smoke mode.
        monkeypatch.setenv("INTEGRATION_TEST", "0")

        model_path = self.MODEL_PATH + ("-1017-NVFP4" if nvfp4_1017 else "")
        extra_acc_spec = "engram_quant=mxfp4" if nvfp4_1017 else None
        with LLM(model_path,
                 env_overrides=env,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 gpus_per_node=4,
                 enable_attention_dp=attention_dp,
                 custom_tokenizer="deepseek_v41",
                 trust_remote_code=True,
                 max_seq_len=8192,
                 max_num_tokens=8192,
                 max_batch_size=64,
                 enable_chunked_prefill=True,
                 disable_overlap_scheduler=False,
                 enable_iter_perf_stats=True,
                 cuda_graph_config=CudaGraphConfig(
                     batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True),
                 kv_cache_config=KvCacheConfig(dtype="fp8",
                                               enable_block_reuse=True,
                                               enable_swa_scratch_reuse=False,
                                               tokens_per_block=128,
                                               max_tokens=262144,
                                               free_gpu_memory_fraction=0.5),
                 sparse_attention_config={"algorithm": "csa2"},
                 speculative_config=DSparkDecodingConfig(
                     max_draft_len=5, speculative_model=model_path)) as llm:
            task = GSM8K(self.MODEL_NAME)
            acc_params = task.get_hypothesis_testing_params(
                dtype=llm.args.dtype,
                quant_algo=llm.args.quant_config.quant_algo,
                kv_cache_quant_algo=llm.args.quant_config.kv_cache_quant_algo,
                spec_dec_algo=llm.args.speculative_config.decoding_type,
                extra_acc_spec=extra_acc_spec)
            assert acc_params.num_samples == 1319
            task.EVALUATE_KWARGS = dict(
                task.EVALUATE_KWARGS,
                sampling_override=True,
                scores_filter="exact_match,flexible-extract")
            evaluator_kwargs = dict(
                num_fewshot=5,
                random_seed=0,
                apply_chat_template=True,
                chat_template_kwargs={"thinking": False},
                system_prompt=_DEEPSEEK_V4_GSM8K_SYSTEM_PROMPT,
                log_samples=True,
                output_path=str(tmp_path / "results"),
                output_dir=str(tmp_path / "outputs"))
            score = task.evaluate(llm,
                                  extra_acc_spec=extra_acc_spec,
                                  extra_evaluator_kwargs=evaluator_kwargs,
                                  sampling_params=SamplingParams(
                                      max_tokens=256,
                                      truncate_prompt_tokens=4096,
                                      temperature=0,
                                      seed=0))

        with (tmp_path / "results" / "samples_gsm8k.json").open() as stream:
            results = json.load(stream)
        assert results["n-samples"]["gsm8k"]["effective"] == 1319
        for filter_name in ("strict-match", "flexible-extract"):
            rows = [
                row for row in results["samples"]["gsm8k"]
                if row["filter"] == filter_name
            ]
            assert len(rows) == 1319
            assert len({row["doc_id"] for row in rows}) == 1319
        assert score > 91.0, (
            f"GSM8K flexible exact match {score:.4f}% must exceed 91%; "
            f"bounded_replay={bounded_replay}, results={tmp_path}")


@pytest.mark.timeout(14400)
@pytest.mark.skip_less_device_memory(140000)
@skip_pre_blackwell
class TestDeepSeekV4FlashBase(LlmapiAccuracyTestHarness):
    MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash-Base"
    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4-Flash-Base"

    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("moe_tactic", ["deepgemm.grouped_gemm", "trtllm_gen"])
    def test_auto_dtype(self, moe_tactic):
        # Aggregate (non-disagg, non-EPLB) smoke test. FP8 weights ~71 GB/rank
        # at TP=4 — fits on 4x B300 (~288 GB/GPU). 1-sample smoke. CUTLASS is
        # Hopper-only on Blackwell and skipped here.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 enable_attention_dp=True,
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_seq_len=4096,
                 kv_cache_config=kv_cache_config) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_fp8_chunked_prefill(self):
        kv_cache_config = KvCacheConfig(dtype="fp8",
                                        free_gpu_memory_fraction=0.5,
                                        enable_block_reuse=False)
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 moe_config=MoeConfig(tactic="deepgemm.grouped_gemm"),
                 cuda_graph_config=CudaGraphConfig(
                     max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                     enable_padding=True),
                 enable_attention_dp=True,
                 enable_chunked_prefill=True,
                 max_batch_size=DEEPSEEKV4_TEST_MAX_BATCH_SIZE,
                 max_num_tokens=128,
                 max_seq_len=4096,
                 kv_cache_config=kv_cache_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    # CUTLASS is omitted: V4 Flash-Base FP8 block-scale weights take a
    # Hopper-only wgmma kernel path (CutlassFp8BlockScaleGemmRunner::moeGemm)
    # that has no SM100/SM103 implementation. The deepgemm.grouped_gemm tactic
    # runs the same weights through DeepGEMM's grouped GEMM on B200/B300.
    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("moe_tactic", ["deepgemm.grouped_gemm"])
    def test_fp8_4gpus_static_eplb(self, moe_tactic):
        eplb_config = _make_deepseekv4_eplb_config(self.MODEL_PATH,
                                                   layer_updates_per_iter=0,
                                                   ep_size=4)
        _run_deepseekv4_eplb(self.MODEL_NAME, self.MODEL_PATH, moe_tactic,
                             eplb_config)

    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("moe_tactic", ["deepgemm.grouped_gemm"])
    def test_fp8_4gpus_online_eplb(self, moe_tactic):
        eplb_config = _make_deepseekv4_eplb_config(self.MODEL_PATH,
                                                   layer_updates_per_iter=2,
                                                   ep_size=4)
        _run_deepseekv4_eplb(self.MODEL_NAME, self.MODEL_PATH, moe_tactic,
                             eplb_config)


@pytest.mark.timeout(10800)
@pytest.mark.skip_less_device_memory(100000)
class TestKimiK25(LlmapiAccuracyTestHarness):

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skip_less_device_memory(120000)
    @pytest.mark.parametrize(
        "ep_size,attention_dp",
        [(1, False), (1, True), (8, False), (8, True)],
        ids=["tp8", "tp8_attn_dp", "ep8", "dep8"],
    )
    def test_nvfp4(self, ep_size, attention_dp):
        model_name = "moonshotai/Kimi-K2.5"
        model_path = f"{llm_models_root()}/Kimi-K2.5-NVFP4"
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8)

        with LLM(model_path,
                 tensor_parallel_size=8,
                 max_batch_size=16,
                 pipeline_parallel_size=1,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 enable_attention_dp=attention_dp,
                 trust_remote_code=True,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=None) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = MMLU(model_name)
            task.evaluate(llm)
            task = GSM8K(model_name)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skip_less_device_memory(183000)
    @pytest.mark.timeout(14400)
    @pytest.mark.filterwarnings(
        "ignore:.*Calling super.*encode.*add_special_tokens.*:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:.*configuration is not supported by the fused routing kernel.*:UserWarning"
    )
    def test_nvfp4_longseq_trtllm_moe_stress(self, mocker):
        """Long-sequence MoE stress test with PDL enabled.

        RCCA: https://nvbugspro.nvidia.com/bug/5661741

        Note: the original repro used Kimi-K2-Thinking NVFP4. The model was
        switched to Kimi-K2.5-NVFP4 because Kimi-K2-Thinking NVFP4 is low
        priority, so this is not the original repro configuration.
        """
        patch_mpi_pool_session_for_env(mocker, {"TRTLLM_ENABLE_PDL": "1"})
        model_path = f"{llm_models_root()}/Kimi-K2.5-NVFP4"
        target_len = 250000
        kv_cache_config = KvCacheConfig(
            dtype="fp8",
            free_gpu_memory_fraction=0.75,
            enable_block_reuse=True,
            enable_partial_reuse=False,
            event_buffer_max_size=1024,
        )

        with LLM(
                model_path,
                tensor_parallel_size=8,
                moe_expert_parallel_size=4,
                moe_config=MoeConfig(tactic="trtllm_gen"),
                enable_chunked_prefill=True,
                trust_remote_code=True,
                kv_cache_config=kv_cache_config,
                max_num_tokens=8192,
                max_seq_len=262144,
                max_batch_size=32,
                enable_attention_dp=True,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            # Build long token sequences from dataset
            tokenizer = llm.tokenizer
            dataset_path = f"{llm_models_root()}/datasets/Crystalcareai/Code-feedback-sharegpt-renamed"
            dataset = load_dataset(dataset_path, split="train[:2000]")
            long_token_list = []
            for row in dataset:
                msg = row["messages"][0]["value"]
                tokens = tokenizer.encode(msg, add_special_tokens=False)
                if not tokens:
                    continue
                repeat = target_len // len(tokens) + 1
                long_tokens = (tokens * repeat)[:target_len]
                long_token_list.append(long_tokens)
            assert len(long_token_list) > 0, "No valid samples found"

            samples_per_batch = 8
            sampling_params_greedy = SamplingParams(max_tokens=8)
            sampling_params_sampling = SamplingParams(max_tokens=8,
                                                      temperature=0.8,
                                                      top_p=0.95)

            num_samples = len(long_token_list)
            max_batch_count = 15

            for batch_idx in range(max_batch_count):
                start_idx = (batch_idx * samples_per_batch) % num_samples
                indices = [(start_idx + i) % num_samples
                           for i in range(samples_per_batch)]
                batch_inputs = [long_token_list[i] for i in indices]

                for output in llm.generate(
                        batch_inputs, sampling_params=sampling_params_greedy):
                    token_ids = output.outputs[0].token_ids
                    assert len(token_ids) > 0
                    assert not all(tid == 0 for tid in token_ids)

                for output in llm.generate(
                        batch_inputs, sampling_params=sampling_params_sampling):
                    token_ids = output.outputs[0].token_ids
                    assert len(token_ids) > 0
                    assert not all(tid == 0 for tid in token_ids)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skip_less_device_memory(183000)
    @pytest.mark.timeout(14400)
    @pytest.mark.filterwarnings(
        "ignore:.*Calling super.*encode.*add_special_tokens.*:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:.*configuration is not supported by the fused routing kernel.*:UserWarning"
    )
    def test_nvfp4_longseq_trtllm_moe_async_cancel(self, mocker):
        """Long-sequence MoE async streaming test with cancellation.

        RCCA: https://nvbugspro.nvidia.com/bug/5661741

        Note: the original repro used Kimi-K2-Thinking NVFP4. The model was
        switched to Kimi-K2.5-NVFP4 because Kimi-K2-Thinking NVFP4 is low
        priority, so this is not the original repro configuration.
        """
        patch_mpi_pool_session_for_env(mocker, {"TRTLLM_ENABLE_PDL": "1"})
        model_path = f"{llm_models_root()}/Kimi-K2.5-NVFP4"
        target_len = 250000
        kv_cache_config = KvCacheConfig(
            dtype="fp8",
            free_gpu_memory_fraction=0.75,
            enable_block_reuse=True,
            enable_partial_reuse=False,
            event_buffer_max_size=1024,
        )

        with LLM(
                model_path,
                tensor_parallel_size=8,
                moe_expert_parallel_size=4,
                moe_config=MoeConfig(tactic="trtllm_gen"),
                enable_chunked_prefill=True,
                trust_remote_code=True,
                kv_cache_config=kv_cache_config,
                max_num_tokens=4096,
                max_seq_len=262144,
                max_batch_size=8,
                enable_attention_dp=True,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            # Build long token sequences from dataset
            tokenizer = llm.tokenizer
            dataset_path = f"{llm_models_root()}/datasets/Crystalcareai/Code-feedback-sharegpt-renamed"
            dataset = load_dataset(dataset_path, split="train[:2000]")
            long_token_list = []
            for row in dataset:
                msg = row["messages"][0]["value"]
                tokens = tokenizer.encode(msg, add_special_tokens=False)
                if not tokens:
                    continue
                repeat = target_len // len(tokens) + 1
                long_tokens = (tokens * repeat)[:target_len]
                long_token_list.append(long_tokens)
            assert len(long_token_list) > 0, "No valid samples found"

            async_batch_size = 6
            num_async_batches = 3
            cancel_ratio = 0.5
            num_samples = len(long_token_list)

            async def handle_one_request(async_gen, should_cancel):
                chunks_received = 0
                max_chunks_before_cancel = 5
                try:
                    async for chunk in async_gen:
                        chunks_received += 1
                        if chunk.outputs:
                            token_ids = chunk.outputs[0].token_ids
                            assert len(token_ids) > 0
                            assert not all(tid == 0 for tid in token_ids)
                        if should_cancel and chunks_received >= max_chunks_before_cancel:
                            break
                except Exception:
                    if not should_cancel:
                        raise

            async def run_streaming_with_cancellation():
                for async_batch_idx in range(num_async_batches):
                    start_idx = (async_batch_idx *
                                 async_batch_size) % num_samples
                    indices = [(start_idx + i) % num_samples
                               for i in range(async_batch_size)]
                    batch_inputs = [long_token_list[i] for i in indices]

                    sampling_params = SamplingParams(max_tokens=50,
                                                     temperature=0.8,
                                                     top_p=0.95)
                    async_results = [
                        llm.generate_async(inp,
                                           sampling_params=sampling_params,
                                           streaming=True)
                        for inp in batch_inputs
                    ]

                    tasks = [
                        asyncio.create_task(
                            handle_one_request(
                                gen, idx < async_batch_size * cancel_ratio))
                        for idx, gen in enumerate(async_results)
                    ]

                    await asyncio.wait_for(asyncio.gather(*tasks), timeout=300)

            asyncio.run(run_streaming_with_cancellation())

            # Verify LLM still works after cancellations (bug 5661741 symptom check)
            verify_batch_size = 4
            verify_inputs = [
                long_token_list[i % num_samples]
                for i in range(verify_batch_size)
            ]
            verify_params = SamplingParams(max_tokens=16)

            for output in llm.generate(verify_inputs,
                                       sampling_params=verify_params):
                token_ids = output.outputs[0].token_ids
                assert len(token_ids) > 0
                assert not all(tid == 0 for tid in token_ids)


class TestQwen3_4B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-4B"

    def test_eagle3(self):
        "RCCA: https://nvbugspro.nvidia.com/bug/5698434"
        pytorch_config = dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig(),
        )
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.6,
        )

        eagle_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-4B_eagle3/"
        target_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-4B"

        draft_len = 3
        spec_config = Eagle3DecodingConfig(
            max_draft_len=draft_len, speculative_model_dir=eagle_model_dir)

        with LLM(model=target_model_dir,
                 **pytorch_config,
                 kv_cache_config=kv_cache_config,
                 speculative_config=spec_config,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            acceptance_length = compute_acceptance_length(llm)
            print(
                f"[AL] test_eagle3 acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length("TestQwen3_4B::test_eagle3",
                                     acceptance_length)


@skip_no_sm120
class TestGemma4_E4B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "google/gemma-4-E4B-it"
    MODEL_PATH = f"{llm_models_root()}/gemma/gemma-4-E4B-it"
    MTP_MODEL_PATH = f"{llm_models_root()}/gemma/gemma-4-E4B-it-assistant"
    # Gemma 4 GSM8K: chat template with thinking off, a final-answer format prompt, and room for
    # the full answer (256 tokens cuts many off).
    GSM8K_MAX_OUTPUT_LEN = 1024
    GSM8K_EVALUATOR_KWARGS = {
        "apply_chat_template":
        True,
        "system_prompt":
        ("Solve each math problem. End your answer with exactly one final "
         "line in this format: #### <number>"),
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
    }

    def test_bf16_mtp(self, monkeypatch):
        """MTP assistant with the overlap scheduler and CUDA graphs on FlashInfer."""
        monkeypatch.setattr(GSM8K, "MAX_OUTPUT_LEN", self.GSM8K_MAX_OUTPUT_LEN)
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.8)
        with LLM(self.MODEL_PATH,
                 max_batch_size=32,
                 max_seq_len=GSM8K.MAX_INPUT_LEN + self.GSM8K_MAX_OUTPUT_LEN,
                 disable_mm_encoder=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                   enable_padding=True),
                 prefill_cuda_graph_backend="breakable",
                 prefill_capture_num_tokens=[512, 1024, 2048, 4096],
                 speculative_config=MTPDecodingConfig(
                     max_draft_len=3, speculative_model=self.MTP_MODEL_PATH),
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.GSM8K_EVALUATOR_KWARGS)
            assert_acceptance_length_for_llm("TestGemma4_E4B::test_bf16_mtp",
                                             llm)


class TestQwen3_8B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-8B"

    @skip_pre_hopper
    @pytest.mark.parametrize("tp_size,pp_size,ep_size,attention_dp",
                             [(1, 1, 1, False)],
                             ids=["latency"])
    def test_fp8_block_scales(self, tp_size, pp_size, ep_size, attention_dp):
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(
            max_batch_size=32, enable_padding=True))

        with LLM(f"{llm_models_root()}/Qwen3/Qwen3-8B-FP8",
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 max_batch_size=32) as llm:
            task = CnnDailymail(self.MODEL_NAME)
            task.evaluate(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    def test_fp8_block_scales_early_first_token_response(self):
        """Accuracy with overlap scheduler + early first-token emission."""
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            enable_early_first_token_response=True,
            cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                              max_batch_size=32),
        )
        kv_cache_config = KvCacheConfig(enable_block_reuse=False)

        with LLM(f"{llm_models_root()}/Qwen3/Qwen3-8B-FP8",
                 **pytorch_config,
                 kv_cache_config=kv_cache_config,
                 enable_chunked_prefill=False,
                 max_batch_size=32) as llm:
            task = CnnDailymail(self.MODEL_NAME)
            task.evaluate(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    def test_dummy_load_format(self):
        llm = LLM(
            f"{llm_models_root()}/Qwen3/Qwen3-8B-FP8",
            load_format="dummy",
        )
        with llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler,is_cached",
        [(1, 1, 1, False, True, True, True),
         pytest.param(8,
                      1,
                      1,
                      False,
                      True,
                      True,
                      True,
                      marks=(pytest.mark.skip_less_mpi_world_size(8),
                             pytest.mark.timeout(7200)))],
        ids=["latency", "multi_gpus_no_cache"])
    def test_bf16(self, tp_size, pp_size, ep_size, attention_dp, cuda_graph,
                  overlap_scheduler, is_cached):
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig(
                enable_padding=True, max_batch_size=32) if cuda_graph else None)

        with LLM(f"{llm_models_root()}/Qwen3/Qwen3-8B"
                 if is_cached else "Qwen/Qwen3-8B",
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 max_batch_size=32,
                 **pytorch_config,
                 enable_attention_dp=attention_dp) as llm:
            task = CnnDailymail(self.MODEL_NAME)
            task.evaluate(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"],
                             ids=["bf16-kv", "fp8-kv"])
    def test_prims_ts_bfloat16(self, mocker, kv_cache_dtype):
        if get_sm_version() not in (100, 103, 107):
            pytest.skip("PrimTS requires SM100, SM103, or SM107")

        calls = _count_prims_ts_phase_calls(mocker)
        env = {
            "TLLM_FMHA_LIBS": "+prims_ts",
            "TLLM_WORKER_USE_SINGLE_PROCESS": "1",
        }
        kv_cache_config = KvCacheConfig(
            dtype=kv_cache_dtype,
            free_gpu_memory_fraction=0.75,
            tokens_per_block=32,
            use_kv_cache_manager_v2=True,
        )
        with mock.patch.dict(os.environ, env):
            with LLM(f"{llm_models_root()}/Qwen3/Qwen3-8B",
                     attn_backend="TRTLLM",
                     kv_cache_config=kv_cache_config,
                     disable_overlap_scheduler=True,
                     cuda_graph_config=None) as llm:
                if kv_cache_dtype == "fp8":
                    assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
                calls.update({name: 0 for name in calls})
                task = CnnDailymail(self.MODEL_NAME)
                task.evaluate(llm)

        assert calls["context"] > 0
        assert calls["generation"] > 0

    @parametrize_with_ids(
        "eagle3_one_model,enable_chunked_prefill,enable_max_concurrency,enable_draft_len_schedule",
        [
            # Base coverage: enable_chunked_prefill on/off.
            (True, True, False, False),
            (True, False, False, False),
            # Test max_concurrency control and draft_len_schedule.
            (True, False, False, True),
            (True, False, True, False),
        ])
    def test_eagle3(self, eagle3_one_model, enable_chunked_prefill,
                    enable_max_concurrency, enable_draft_len_schedule):
        max_concurrency = 16 if enable_max_concurrency else None
        draft_len_schedule = {
            4: 4,
            16: 2,
            32: 1,
        } if enable_draft_len_schedule else None
        cuda_graph_config = (CudaGraphConfig(
            enable_padding=True, max_batch_size=32) if enable_draft_len_schedule
                             or enable_max_concurrency else None)

        max_draft_len = 4
        pytorch_config = dict(
            disable_overlap_scheduler=False,
            cuda_graph_config=cuda_graph_config,
        )
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.6,
        )

        eagle_model_dir = f"{llm_models_root()}/Qwen3/qwen3_8b_eagle3"
        target_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-8B"

        spec_config = Eagle3DecodingConfig(
            max_draft_len=max_draft_len,
            speculative_model=eagle_model_dir,
            max_concurrency=max_concurrency,
            draft_len_schedule=draft_len_schedule)

        llm = LLM(model=target_model_dir,
                  **pytorch_config,
                  kv_cache_config=kv_cache_config,
                  enable_chunked_prefill=enable_chunked_prefill,
                  max_num_tokens=256 if enable_chunked_prefill else 8192,
                  max_batch_size=32,
                  speculative_config=spec_config)

        with llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    def test_dflash(self):
        pytorch_config = dict(
            max_batch_size=8,
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(max_batch_size=8,
                                              enable_padding=True),
        )
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.6)

        dflash_model_dir = f"{llm_models_root()}/Qwen3-8B-DFlash-b16"
        target_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-8B"

        spec_config = DFlashDecodingConfig(max_draft_len=4,
                                           speculative_model=dflash_model_dir)

        with LLM(model=target_model_dir,
                 **pytorch_config,
                 kv_cache_config=kv_cache_config,
                 speculative_config=spec_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    @pytest.mark.parametrize(
        "attention_backend",
        ["VANILLA", pytest.param("TRTLLM", marks=skip_pre_blackwell)])
    def test_dspark(self, attention_backend):
        """Standalone DSpark drafter on Qwen3-8B, 0-shot chat.

        Acceptance length is the gate here. DSpark drafters are distilled on
        the target's own chat-mode generations, so the harness default (5-shot
        completion) is out of distribution for the drafter and understates
        acceptance: 4.42 there against 6.26 here, on the same checkpoints.
        GSM8K accuracy is not meaningful in this regime and is not gated --
        see the extra_acc_spec entry in references/gsm8k.yaml.

        Both block-decode backends run: TRTLLM is what deployments use, and
        it is the one the acceptance number above was measured on, but it
        needs SM100/SM103 so H100 only covers VANILLA. The two differ
        numerically (GSM8K 28.9 vs 28.1) while landing the same acceptance
        length, so they share one reference.
        """
        pytorch_config = dict(
            max_batch_size=8,
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig(max_batch_size=8,
                                              enable_padding=True),
        )
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        free_gpu_memory_fraction=0.6)

        # DeepSeek's official DSpark head for this target (block_size 7,
        # markov_rank 256, confidence head). Head tensors are named after the
        # submodules that own them (markov_head.*, confidence_head.proj.*),
        # which is the spelling the drafter loader has to resolve.
        dspark_model_dir = (
            f"{llm_models_root()}/dspark/dspark_qwen3_8b_block7")
        target_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-8B"

        spec_config = DSparkDecodingConfig(max_draft_len=7,
                                           speculative_model=dspark_model_dir,
                                           attention_backend=attention_backend)

        with LLM(model=target_model_dir,
                 **pytorch_config,
                 kv_cache_config=kv_cache_config,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True,
                 speculative_config=spec_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            # 0-shot chat, not the harness default 5-shot completion: a DSpark
            # drafter is distilled on the target's chat-mode output, so the
            # default prompt is out of distribution for it and understates
            # acceptance (4.42 vs 6.26 on these same checkpoints). Only the AL
            # is gated -- extra_acc_spec selects a gsm8k.yaml entry whose
            # reference accuracy is 0, i.e. run the task, do not gate on it.
            task.evaluate(llm,
                          extra_acc_spec="zero_shot_al_only",
                          extra_evaluator_kwargs=dict(
                              num_fewshot=0,
                              apply_chat_template=True,
                              chat_template_kwargs={"enable_thinking": False},
                          ))
            acceptance_length = compute_acceptance_length(llm)
            print(f"[AL] test_dspark[{attention_backend}] acceptance_length "
                  f"= {acceptance_length:.3f}")
            assert_acceptance_length("TestQwen3_8B::test_dspark",
                                     acceptance_length)

    _DSPARK_SAMPLED_SYSTEM_PROMPT = (
        "You are a careful math tutor. Read the problem, identify the "
        "quantities it gives and the quantity it asks for, and solve it step "
        "by step. Show each intermediate calculation on its own line, check "
        "the arithmetic once more before answering, and keep the explanation "
        "short and concrete. Do not restate the problem, do not introduce "
        "variables you do not use, and do not round intermediate results. "
        "When a problem involves money, keep two decimal places; when it "
        "involves time, convert everything to the same unit before adding. "
        "End your response with a final line exactly in the form "
        "#### <answer>, using the simplest numeric form without units.")
    _DSPARK_SAMPLED_QUESTIONS = (
        "Natalia sold clips to 48 of her friends in April, and then she sold "
        "half as many clips in May. How many clips did Natalia sell "
        "altogether in April and May?",
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 "
        "minutes of babysitting. How much did she earn?",
        "Betty is saving money for a new wallet which costs $100. Betty has "
        "only half of the money she needs. Her parents decided to give her "
        "$15 for that purpose, and her grandparents twice as much as her "
        "parents. How much more money does Betty need to buy the wallet?",
        "James writes a 3-page letter to 2 different friends twice a week. "
        "How many pages does he write a year?",
        "Mark has a garden with flowers. He planted plants of three different "
        "colors in it. Ten of them are yellow, and there are 80% more of "
        "those in purple. There are only 25% as many green flowers as there "
        "are yellow and purple flowers. How many flowers does Mark have in "
        "his garden?",
        "Albert buys 2 large pizzas and 2 small pizzas. A large pizza has 16 "
        "slices and a small pizza has 8 slices. If he eats it all, how many "
        "pieces does he eat that day?",
        "Ken created a care package to send to his brother. He placed a box "
        "on a scale and poured in enough jelly beans to bring the weight to "
        "2 pounds. Then he added enough brownies to cause the weight to "
        "triple. Next, he added another 2 pounds of jelly beans. Finally, he "
        "added enough gummy worms to double the weight once again. What was "
        "the final weight of the box of goodies, in pounds?",
        "Alexis is applying for a new job and bought a new set of business "
        "clothes to wear to the interview. She went to a department store "
        "with a budget of $200 and spent $30 on a button-up shirt, $46 on "
        "suit pants, $38 on a suit coat, $11 on socks, and $18 on a belt. "
        "She also purchased a pair of shoes, but lost the receipt for them. "
        "She has $16 left from her budget. How much did Alexis pay for the "
        "shoes?",
    )

    @skip_pre_hopper
    @pytest.mark.parametrize(
        "rejection_sample_method,fused_chain,context_recompute_tail",
        [("standard", True, None), ("block", False, 64)],
        ids=["standard-fused_chain", "block-per_position"])
    def test_dspark_rejection_sampling(self, rejection_sample_method,
                                       fused_chain, context_recompute_tail):
        """Sampled DSpark drafts under rejection sampling, with prefix reuse.

        The two ancestral draft paths run end to end: a no_topk_no_topp
        deployment takes the fused Markov chain, and filtered drafts with
        use_ancestral_draft_sampling take the per-position sampler. They pair
        with token-level and block verification. Every prompt runs twice, so
        the repeat takes a prefix-cache hit and the target recomputes the
        drafter's context tail: None resolves from this drafter's unwindowed
        layer to -1, a full re-prefill, and 64 reuses all but the last 64
        prompt tokens. Both passes must finish every request with an
        acceptance length a broken draft distribution would not reach.
        """
        dspark_model_dir = (
            f"{llm_models_root()}/dspark/dspark_qwen3_8b_block7")
        target_model_dir = f"{llm_models_root()}/Qwen3/Qwen3-8B"
        spec_config = DSparkDecodingConfig(
            max_draft_len=7,
            speculative_model=dspark_model_dir,
            attention_backend="VANILLA",
            use_rejection_sampling=True,
            rejection_sample_method=rejection_sample_method,
            advanced_sampling_mode=("no_topk_no_topp"
                                    if fused_chain else "full"),
            use_ancestral_draft_sampling=not fused_chain,
            context_recompute_tail=context_recompute_tail)
        kv_cache_config = KvCacheConfig(enable_block_reuse=True,
                                        free_gpu_memory_fraction=0.6)
        # Qwen3's recommended non-thinking sampling; the no_topk_no_topp
        # deployment samples by temperature alone.
        filters = {} if fused_chain else dict(top_k=20, top_p=0.8)
        sampling_params = SamplingParams(max_tokens=256,
                                         temperature=0.7,
                                         seed=0,
                                         **filters)

        with LLM(model=target_model_dir,
                 max_batch_size=8,
                 disable_overlap_scheduler=True,
                 cuda_graph_config=CudaGraphConfig(max_batch_size=8,
                                                   enable_padding=True),
                 kv_cache_config=kv_cache_config,
                 speculative_config=spec_config) as llm:
            resolved_tail = llm.args.speculative_config.context_recompute_tail
            assert resolved_tail == (context_recompute_tail or -1)
            prompts = [
                llm.tokenizer.apply_chat_template(
                    [{
                        "role": "system",
                        "content": self._DSPARK_SAMPLED_SYSTEM_PROMPT
                    }, {
                        "role": "user",
                        "content": question
                    }],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False)
                for question in self._DSPARK_SAMPLED_QUESTIONS
            ]
            for repeat in (False, True):
                outputs = llm.generate(prompts, sampling_params)
                for output in outputs:
                    assert output.outputs[0].finish_reason in ("stop", "length")
                    assert output.outputs[0].text.strip()
                    assert output.decoding_iter > 0
                if repeat:
                    # A full re-prefill claims no cached tokens; a positive
                    # tail reuses the prompt up to the tail.
                    assert all((output.cached_tokens > 0) == (resolved_tail > 0)
                               for output in outputs)
                    # The claim stops at least the tail short of the prompt end
                    # (lower for block alignment).
                    assert all(
                        output.cached_tokens <= len(output.prompt_token_ids) -
                        resolved_tail for output in outputs
                        if resolved_tail > 0)
                acceptance_length = sum(
                    output.avg_decoded_tokens_per_iter * output.decoding_iter
                    for output in outputs) / sum(output.decoding_iter
                                                 for output in outputs)
                print(f"[AL] test_dspark_rejection_sampling"
                      f"[{rejection_sample_method}] repeat={repeat}: "
                      f"{acceptance_length:.3f}")
                # 4.94-5.09 on RTX PRO 6000 (VANILLA), both passes.
                assert acceptance_length >= 4.0, (
                    f"acceptance length {acceptance_length:.3f} < 4.0 "
                    f"(repeat={repeat})")

    @skip_pre_blackwell
    @pytest.mark.parametrize("tp_size,pp_size,ep_size,attention_dp",
                             [(1, 1, 1, False)],
                             ids=["latency"])
    @pytest.mark.parametrize("activation_dtype", ["fp8", "mxfp8"])
    def test_w4a8_mxfp4(self, tp_size, pp_size, ep_size, attention_dp,
                        activation_dtype):
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(
            enable_padding=True, max_batch_size=32))

        llm = LLM(
            f"{llm_models_root()}/mxfp4-qwen3/saved_models_Qwen3-8B_w4a8_mxfp4_{activation_dtype}_kv_none_hf",
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            moe_expert_parallel_size=ep_size,
            max_batch_size=32,
            **pytorch_config,
            enable_attention_dp=attention_dp)
        with llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)


class TestQwen3_30B_A3B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-30B-A3B"

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(140000)
    @pytest.mark.parametrize("use_dynamic_tree", [False, True],
                             ids=["linear", "dynamic"])
    def test_eagle3_accuracy(self, use_dynamic_tree):
        """Check Qwen3 MoE EAGLE-3 accuracy and acceptance length."""
        spec_config_kwargs = dict(
            max_draft_len=4,
            speculative_model=f"{llm_models_root()}/Qwen3/Qwen3-30B-eagle3",
        )
        if use_dynamic_tree:
            spec_config_kwargs.update(
                use_dynamic_tree=True,
                dynamic_tree_max_topK=4,
                max_total_draft_tokens=16,
            )
        spec_config = Eagle3DecodingConfig(**spec_config_kwargs)

        with LLM(
                f"{llm_models_root()}/Qwen3/Qwen3-30B-A3B",
                disable_overlap_scheduler=True,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    free_gpu_memory_fraction=0.5,
                ),
                max_batch_size=32,
                max_num_tokens=4096,
                max_seq_len=8192,
                max_stats_len=-1,
                enable_iter_perf_stats=True,
                cuda_graph_config=None,
                speculative_config=spec_config,
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            tree_mode = "dynamic" if use_dynamic_tree else "linear"
            assert_acceptance_length_for_llm(
                f"TestQwen3_30B_A3B::test_eagle3_accuracy[{tree_mode}]",
                llm,
            )

    @skip_pre_hopper
    @skip_post_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @pytest.mark.parametrize("tp_size,ep_size,attention_dp,cuda_graph",
                             [(1, 1, False, False)],
                             ids=["latency"])
    def test_fp8_block_scales(self, tp_size, ep_size, attention_dp, cuda_graph,
                              torch_compile):
        torch_compile_config = _get_default_torch_compile_config(torch_compile)

        pytorch_config = dict(
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            torch_compile_config=torch_compile_config)

        with LLM(f"{llm_models_root()}/Qwen3/Qwen3-30B-A3B-FP8",
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 **pytorch_config,
                 enable_attention_dp=attention_dp) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    def test_dummy_load_format(self):
        # The CUTLASS family has no FP8 block-scale GEMM on Blackwell
        # datacenter GPUs (SM 100/103), so pin the TRTLLM-Gen MoE there.
        # SM 120/121 is excluded because TRTLLM-Gen MoE is
        # unsupported on those architectures (see other tests in this file).
        sm_version = get_sm_version()
        if is_sm_120f(sm_version):
            pytest.skip(
                "FP8 block-scales MoE has no supported backend on SM 120 family"
            )
        # TorchLlmArgs.moe_config is non-Optional with a default factory, so
        # only forward an explicit override on architectures that need it.
        llm_kwargs = {}
        if sm_version in (100, 103):
            llm_kwargs["moe_config"] = MoeConfig(tactic="trtllm_gen")
        llm = LLM(
            f"{llm_models_root()}/Qwen3/Qwen3-30B-A3B-FP8",
            load_format="dummy",
            **llm_kwargs,
        )
        with llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, is_integration_test=True)

    @skip_pre_ada
    @parametrize_with_ids("torch_compile", [False, True])
    @pytest.mark.parametrize("tp_size,ep_size", [(1, 1)], ids=["latency"])
    def test_fp8(self, tp_size, ep_size, torch_compile):
        "RCCA: https://nvbugspro.nvidia.com/bug/5284463"
        "Need to check Ada support"
        torch_compile_config = _get_default_torch_compile_config(torch_compile)

        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(
            max_batch_size=32, enable_padding=True),
                              torch_compile_config=torch_compile_config)
        # Piecewise CUDA-graph capture (torch_compile=True) needs extra
        # workspace beyond what the default KV-cache fraction reserves on
        # 44 GiB L40S; lower the fraction in that case to avoid executor OOM.
        if torch_compile:
            pytorch_config["kv_cache_config"] = KvCacheConfig(
                free_gpu_memory_fraction=0.6)
        guided_decoding_args = ({
            "guided_decoding_backend": "xgrammar"
        } if not torch_compile else {})

        with LLM(f"{llm_models_root()}/Qwen3/saved_models_Qwen3-30B-A3B_fp8_hf",
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 max_batch_size=32,
                 **pytorch_config,
                 **guided_decoding_args,
                 enable_attention_dp=True) as llm:
            if not torch_compile:
                assert_guided_decoding_regex(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @parametrize_with_ids("torch_compile", [False, True])
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,moe_tactic",
        [
            pytest.param(1, 1, 1, False, "cutlass", id="latency_moe_cutlass"),
            pytest.param(1, 1, 1, False, "trtllm_gen", id="latency_moe_trtllm"),
            pytest.param(4,
                         1,
                         4,
                         True,
                         "cutlass",
                         id="dep4_latency_moe_cutlass",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         1,
                         4,
                         True,
                         "trtllm_gen",
                         id="dep4_latency_moe_trtllm",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         1,
                         4,
                         False,
                         "cutlass",
                         id="tep4_latency_moe_cutlass",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         1,
                         4,
                         False,
                         "trtllm_gen",
                         id="tep4_latency_moe_trtllm",
                         marks=pytest.mark.skip_less_device(4)),
        ],
    )
    def test_nvfp4(
        self,
        tp_size,
        pp_size,
        ep_size,
        attention_dp,
        moe_tactic,
        torch_compile,
    ):

        skip_unless_moe_tactic_runs_here(moe_tactic)

        torch_compile_config = _get_default_torch_compile_config(torch_compile)
        pytorch_config = dict(
            cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                              enable_padding=True),
            moe_config=MoeConfig(tactic=moe_tactic),
            torch_compile_config=torch_compile_config,
        )

        with LLM(
                f"{llm_models_root()}/Qwen3/saved_models_Qwen3-30B-A3B_nvfp4_hf",
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                max_batch_size=32,
                kv_cache_config=KvCacheConfig(
                    free_gpu_memory_fraction=0.8)) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    @skip_post_blackwell
    @pytest.mark.skip_less_device(2)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler",
        [(2, 1, 1, False, False, True)],
        ids=["tp2_ep1"])
    def test_w4a8(
        self,
        tp_size: int,
        pp_size: int,
        ep_size: int,
        attention_dp: bool,
        cuda_graph: bool,
        overlap_scheduler: bool,
    ) -> None:
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None)

        llm = LLM(
            f"{llm_models_root()}/Qwen3/saved_models_Qwen3-30B-A3B_w4a8_hf",
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            moe_expert_parallel_size=ep_size,
            **pytorch_config,
            enable_attention_dp=attention_dp)
        with llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.parametrize("moe_tactic", ["cutlass", "trtllm_gen"])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size", [
        (1, 1, 1),
        (2, 1, 2),
        (4, 1, 4),
    ],
                             ids=["latency", "ep2", "ep4"])
    @pytest.mark.parametrize("activation_dtype", ["static_fp8", "mxfp8"],
                             ids=["fp8", "mxfp8"])
    def test_w4a8_mxfp4(self, moe_tactic, tp_size, pp_size, ep_size,
                        activation_dtype):
        if get_sm_version() < 100:
            pytest.skip("W4A8 MXFP4 MoE requires Blackwell or newer.")
        skip_unless_moe_tactic_runs_here(moe_tactic)
        if activation_dtype == "static_fp8" and not is_sm_100f():
            pytest.skip("W4A8_MXFP4_FP8 MoE has implementations on the SM100 "
                        "family only.")

        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(
            enable_padding=True, max_batch_size=32))

        llm = LLM(
            f"{llm_models_root()}/mxfp4-qwen3/saved_models_Qwen3-30B-A3B_w4a8_mxfp4_{activation_dtype}_kv_none_hf_moeonly",
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            moe_expert_parallel_size=ep_size,
            max_batch_size=32,
            **pytorch_config,
            enable_attention_dp=False,
            moe_config=MoeConfig(tactic=moe_tactic))
        with llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    # TritonFusedMoE has no MoE implementation id, so it is selected by the
    # TRITON backend (tactic "triton" names a different kernel, the Triton FP8
    # block-scale GEMM); the other case pins its implementation by tactic.
    @pytest.mark.parametrize("moe_kwargs", [
        pytest.param({"backend": "TRITON"}, id="TRITON", marks=skip_no_hopper),
        pytest.param(
            {"tactic": "trtllm_gen"}, id="trtllm_gen", marks=skip_no_sm100f)
    ])
    @pytest.mark.parametrize("tp_size,pp_size,ep_size,attention_dp", [
        (1, 1, 1, False),
    ],
                             ids=["latency"])
    def test_w4a16_mxfp4(self, tp_size, pp_size, ep_size, attention_dp,
                         moe_kwargs):
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(
            enable_padding=True, max_batch_size=32),
                              moe_config=MoeConfig(**moe_kwargs))

        llm = LLM(
            f"{llm_models_root()}/mxfp4-qwen3/saved_models_Qwen3-30B-A3B_w4a16_mxfp4_kv_none_hf_moeonly",
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            moe_expert_parallel_size=ep_size,
            max_batch_size=32,
            enable_attention_dp=attention_dp,
            **pytorch_config)
        with llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skipif(get_sm_version() != 107,
                        reason="fine-grained sync requires SM107")
    @pytest.mark.parametrize("enable_autotuner", [False, True],
                             ids=["no_autotuner", "autotuner"])
    @pytest.mark.parametrize("activation_dtype", ["mxfp8"], ids=["mxfp8"])
    @pytest.mark.parametrize("cuda_graph,overlap_scheduler", [
        (False, False),
        (True, True),
    ])
    def test_w4a8_mxfp4_fine_grained_sync(self, enable_autotuner: bool,
                                          activation_dtype: str,
                                          cuda_graph: bool,
                                          overlap_scheduler: bool) -> None:
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic="trtllm_gen"))

        with LLM(
                f"{llm_models_root()}/mxfp4-qwen3/saved_models_Qwen3-30B-A3B_w4a8_mxfp4_{activation_dtype}_kv_none_hf_moeonly",
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                moe_expert_parallel_size=1,
                **pytorch_config,
                enable_autotuner=enable_autotuner,
                use_fine_grained_sync=True) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skipif(get_sm_version() != 107,
                        reason="fine-grained sync requires SM107")
    @pytest.mark.parametrize("enable_autotuner", [False, True],
                             ids=["no_autotuner", "autotuner"])
    @pytest.mark.parametrize("cuda_graph,overlap_scheduler", [
        (False, False),
        (True, True),
    ])
    def test_w4a16_mxfp4_fine_grained_sync(self, enable_autotuner: bool,
                                           cuda_graph: bool,
                                           overlap_scheduler: bool) -> None:
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic="trtllm_gen"))

        with LLM(
                f"{llm_models_root()}/mxfp4-qwen3/saved_models_Qwen3-30B-A3B_w4a16_mxfp4_kv_none_hf_moeonly",
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                moe_expert_parallel_size=1,
                **pytorch_config,
                enable_autotuner=enable_autotuner,
                use_fine_grained_sync=True) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)


class TestQwen3_235B_A22B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-235B-A22B"

    @skip_pre_hopper
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler",
        [(8, 1, 8, False, True, True), (8, 1, 8, True, True, True)],
        ids=["latency", "throughput_latency"])
    def test_fp8(self, tp_size, pp_size, ep_size, attention_dp, cuda_graph,
                 overlap_scheduler):
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None)

        free_gpu_memory_fraction = 0.6 if attention_dp else 0.3
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=free_gpu_memory_fraction)
        with mock.patch.dict(os.environ, {"TRTLLM_DEEP_EP_TOKEN_LIMIT": "256"}):
            with LLM(
                    f"{llm_models_root()}/Qwen3/saved_models_Qwen3-235B-A22B_fp8_hf",
                    tensor_parallel_size=tp_size,
                    pipeline_parallel_size=pp_size,
                    moe_expert_parallel_size=ep_size,
                    **pytorch_config,
                    enable_attention_dp=attention_dp,
                    kv_cache_config=kv_cache_config) as llm:
                task = MMLU(self.MODEL_NAME)
                task.evaluate(llm)
                task = GSM8K(self.MODEL_NAME)
                task.evaluate(llm)

    # Stays on backend literals: on Hopper both DEEPGEMM and TRTLLM rely on the
    # backend's CUTLASS fallback, which a tactic does not do.
    @skip_pre_hopper
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.parametrize("tp_size,pp_size,ep_size,attention_dp,moe_backend",
                             [(8, 1, 8, True, "DEEPGEMM"),
                              (8, 1, 8, False, "DEEPGEMM"),
                              (8, 1, 8, True, "TRTLLM"),
                              (8, 1, 8, False, "TRTLLM")],
                             ids=[
                                 "latency_deepgemm",
                                 "throughput_latency_deepgemm",
                                 "latency_trtllm", "throughput_latency_trtllm"
                             ])
    def test_fp8_block_scales(self, tp_size, pp_size, ep_size, attention_dp,
                              moe_backend):
        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(),
                              moe_config=MoeConfig(backend=moe_backend))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6)
        with LLM(f"{llm_models_root()}/Qwen3/Qwen3-235B-A22B-FP8",
                 tensor_parallel_size=tp_size,
                 pipeline_parallel_size=pp_size,
                 moe_expert_parallel_size=ep_size,
                 **pytorch_config,
                 enable_attention_dp=attention_dp,
                 kv_cache_config=kv_cache_config) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,moe_tactic,eagle3",
        [
            (8, 1, 8, True, "cutlass", False),
            (8, 1, 8, False, "trtllm_gen", False),
            (8, 1, 8, True, "trtllm_gen", False),
            (8, 1, 8, False, "trtllm_gen", True),
            (8, 1, 8, True, "trtllm_gen", True),
        ],
        ids=[
            "latency_moe_cutlass",
            "latency_moe_trtllm",
            "latency_moe_trtllm_attention_dp",
            "latency_moe_trtllm_eagle3",
            "latency_moe_trtllm_eagle3_attention_dp",
        ],
    )
    def test_nvfp4(self, tp_size, pp_size, ep_size, attention_dp, moe_tactic,
                   eagle3):

        skip_unless_moe_tactic_runs_here(moe_tactic)

        pytorch_config = dict(cuda_graph_config=CudaGraphConfig(),
                              moe_config=MoeConfig(tactic=moe_tactic))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=not eagle3)
        spec_config = None
        if eagle3:
            spec_config = Eagle3DecodingConfig(
                max_draft_len=2,
                speculative_model=f"{llm_models_root()}/Qwen3/qwen3-235B-eagle3/"
            )
        with LLM(
                f"{llm_models_root()}/Qwen3/saved_models_Qwen3-235B-A22B_nvfp4_hf",
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                kv_cache_config=kv_cache_config,
                speculative_config=spec_config) as llm:

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler,moe_tactic,eagle3",
        [
            (4, 1, 4, False, False, False, "trtllm_gen",
             True),  # TP8 has bug when we use TRTLLM moe backend and eagle3
            (4, 1, 4, False, False, False, "cutlass", False),
            (4, 1, 4, False, False, False, "cutlass", True),
        ],
        ids=[
            "latency_moe_trtllm_eagle3",
            "latency_moe_cutlass",
            "latency_moe_cutlass_eagle3",
        ],
    )
    def test_nvfp4_4gpus(self, tp_size, pp_size, ep_size, attention_dp,
                         cuda_graph, overlap_scheduler, moe_tactic, eagle3):
        # Off the SM100 family the test lists run latency_moe_cutlass only,
        # not the eagle3 case.
        skip_unless_moe_tactic_runs_here(moe_tactic)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=not eagle3)
        spec_config = None
        if eagle3:
            spec_config = Eagle3DecodingConfig(
                max_draft_len=2,
                speculative_model=f"{llm_models_root()}/Qwen3/qwen3-235B-eagle3/"
            )
        with LLM(
                f"{llm_models_root()}/Qwen3/saved_models_Qwen3-235B-A22B_nvfp4_hf",
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                kv_cache_config=kv_cache_config,
                speculative_config=spec_config) as llm:

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(2)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler,moe_tactic,eagle3",
        [
            (2, 1, 2, False, False, False, "cutlass", False),
            (2, 1, 2, False, False, False, "cutlass", True),
            (2, 1, 2, False, True, True, "cutlass", False),
            (2, 1, 2, True, False, False, "cutlass", False),
        ],
        ids=[
            "latency_moe_cutlass",
            "latency_moe_cutlass_eagle3",
            "latency_moe_cutlass_cuda_graph_overlap",
            "latency_moe_cutlass_attention_dp",
        ],
    )
    def test_nvfp4_2gpus(self, tp_size, pp_size, ep_size, attention_dp,
                         cuda_graph, overlap_scheduler, moe_tactic, eagle3):

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=not eagle3)
        _run_multinode_accuracy(
            f"{llm_models_root()}/Qwen3/saved_models_Qwen3-235B-A22B_nvfp4_hf",
            self.MODEL_NAME,
            benchmarks=["mmlu"],
            tp_size=tp_size,
            pp_size=pp_size,
            ep_size=ep_size,
            draft_model_path=(f"{llm_models_root()}/Qwen3/qwen3-235B-eagle3/"
                              if eagle3 else None),
            kv_cache_config=kv_cache_config,
            enable_attention_dp=attention_dp,
            **pytorch_config)


class TestQwen3_30B_A3B_Instruct_2507(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen3/Qwen3-30B-A3B-Instruct-2507"
    MODEL_PATH = f"{llm_models_root()}/{MODEL_NAME}"

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("fp8kv", [False, True])
    @pytest.mark.parametrize(
        "target_sparsity,thr_prefill,thr_decode",
        [
            (0.0, 0.0, 0.0),
            (0.5, 587.18, 16.52),
            (0.9, 18471.56, 852.20),
        ],
        ids=[
            "target_sparsity_0.0", "target_sparsity_0.5", "target_sparsity_0.9"
        ],
    )
    def test_skip_softmax_attention(self, target_sparsity: float,
                                    thr_prefill: float, thr_decode: float,
                                    fp8kv: bool):
        sparse_attention_config = SkipSoftmaxAttentionConfig(
            threshold_scale_factor={
                "prefill": thr_prefill,
                "decode": thr_decode,
            })
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=False,
                                        dtype="fp8" if fp8kv else "auto")

        moe_tactic = sm100f_moe_tactic_or_auto("trtllm_gen")
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 moe_config=MoeConfig(tactic=moe_tactic),
                 max_batch_size=256,
                 max_num_tokens=100000,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config) as llm:
            task = LongBenchV1(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_acc_spec=f"target_sparsity={target_sparsity}")

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(140000)
    def test_skip_softmax_attention_kv_cache_manager_v1(self):
        """Skip Softmax on KVCacheManager V1, which the C++ transceiver needs."""
        sparse_attention_config = SkipSoftmaxAttentionConfig(
            threshold_scale_factor={
                "prefill": 18471.56,
                "decode": 852.20,
            })
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=False,
                                        dtype="fp8",
                                        use_kv_cache_manager_v2=False)

        moe_tactic = sm100f_moe_tactic_or_auto("trtllm_gen")
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 moe_config=MoeConfig(tactic=moe_tactic),
                 max_batch_size=256,
                 max_num_tokens=100000,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config) as llm:
            task = LongBenchV1(self.MODEL_NAME)
            task.evaluate(llm, extra_acc_spec="target_sparsity=0.9")

    @skip_pre_hopper
    @pytest.mark.skip_less_device(4)
    @parametrize_with_ids("fp8kv", [False, True])
    @pytest.mark.parametrize(
        "target_sparsity,thr_prefill,thr_decode",
        [
            (0.0, 0.0, 0.0),
            (0.5, 587.18, 16.52),
            (0.9, 18471.56, 852.20),
        ],
        ids=[
            "target_sparsity_0.0", "target_sparsity_0.5", "target_sparsity_0.9"
        ],
    )
    def test_skip_softmax_attention_4gpus(self, target_sparsity: float,
                                          thr_prefill: float, thr_decode: float,
                                          fp8kv: bool):
        sparse_attention_config = SkipSoftmaxAttentionConfig(
            threshold_scale_factor={
                "prefill": thr_prefill,
                "decode": thr_decode,
            })
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=False,
                                        dtype="fp8" if fp8kv else "auto")

        moe_tactic = sm100f_moe_tactic_or_auto("trtllm_gen")
        with LLM(self.MODEL_PATH,
                 attn_backend="TRTLLM",
                 moe_config=MoeConfig(tactic=moe_tactic),
                 max_batch_size=256,
                 max_num_tokens=100000,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 enable_attention_dp=True,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config) as llm:
            task = LongBenchV1(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_acc_spec=f"target_sparsity={target_sparsity}")


# The moe_config of each MoE implementation the TestGPTOSS cases run.
# TritonFusedMoE has no MoE implementation id, so it is selected by the TRITON
# backend (tactic "triton" names a different kernel, the Triton FP8 block-scale
# GEMM); the other cases pin their implementation by tactic.
GPT_OSS_MOE_KWARGS = [
    pytest.param({"tactic": "cutlass"}, id="cutlass"),
    pytest.param({"tactic": "trtllm_gen"}, id="trtllm", marks=skip_no_sm100f),
    pytest.param({"backend": "TRITON"}, id="triton", marks=skip_no_hopper),
]
# GPT_OSS_MOE_KWARGS for the cases whose Triton run also needs the MXFP4
# swizzle.
GPT_OSS_MOE_KWARGS_SWIZZLED_TRITON = [
    *GPT_OSS_MOE_KWARGS[:2],
    pytest.param({"backend": "TRITON"},
                 id="triton",
                 marks=[skip_no_hopper, skip_no_mxfp4_swizzle]),
]


@skip_pre_hopper
@pytest.mark.skip_less_device_memory(80000)
class TestGPTOSS(LlmapiAccuracyTestHarness):
    extra_evaluator_kwargs = {
        "fewshot_as_multiturn": True,
        "apply_chat_template": True,
    }

    MODEL_PATH = f"{llm_models_root()}/gpt_oss/gpt-oss-120b"

    def _fixed_date_evaluator_kwargs(self, llm: LLM) -> dict:
        chat_template = llm.tokenizer.get_chat_template()
        date_expression = 'strftime_now("%Y-%m-%d")'
        assert chat_template.count(date_expression) == 1
        chat_template = chat_template.replace(date_expression, '"2026-10-21"')
        return {
            **self.extra_evaluator_kwargs,
            "chat_template_kwargs": {
                "chat_template": chat_template
            },
        }

    def _create_1gpu_llm(self, kv_cache_config: KvCacheConfig,
                         moe_config: MoeConfig, **kwargs) -> LLM:
        return LLM(self.MODEL_PATH,
                   tensor_parallel_size=1,
                   pipeline_parallel_size=1,
                   moe_expert_parallel_size=1,
                   kv_cache_config=kv_cache_config,
                   moe_config=moe_config,
                   **kwargs)

    def test_guided_decoding(self):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        dtype="auto",
                                        use_kv_cache_manager_v2=True)
        with self._create_1gpu_llm(
                kv_cache_config=kv_cache_config,
                moe_config=MoeConfig(tactic="cutlass"),
                guided_decoding_backend="xgrammar",
                max_batch_size=1,
                max_num_tokens=128,
                max_seq_len=128,
                cuda_graph_config=CudaGraphConfig(batch_sizes=[1])) as llm:
            assert_guided_decoding_regex(llm)

    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS_SWIZZLED_TRITON)
    @pytest.mark.parametrize("cuda_graph,overlap_scheduler", [
        (True, True),
    ])
    @pytest.mark.parametrize("v2_kv_cache", [True, False],
                             ids=["v2_kv_cache", "v1_kv_cache"])
    def test_w4_1gpu(self, kv_cache_dtype, moe_kwargs, cuda_graph,
                     overlap_scheduler, mocker, v2_kv_cache):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        dtype=kv_cache_dtype,
                                        use_kv_cache_manager_v2=v2_kv_cache)

        # https://nvbugs/6529792: batch 512 avoids OOM; seq +128 is GSM8K headroom.
        llm = self._create_1gpu_llm(kv_cache_config=kv_cache_config,
                                    moe_config=MoeConfig(**moe_kwargs),
                                    max_batch_size=512,
                                    max_seq_len=GSM8K.MAX_INPUT_LEN +
                                    GSM8K.MAX_OUTPUT_LEN + 128,
                                    **pytorch_config)

        with llm:
            model_name = "GPT-OSS/20B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

    @skip_no_hopper
    @skip_no_mxfp4_swizzle
    @pytest.mark.skip_less_device(8)
    def test_w4_1gpu_piecewise_cuda_graph(self, mocker):
        # Regression test for https://nvbugs/5880745. GPT-OSS with TRITON MoE
        # backend + fullgraph torch.compile + piecewise CUDA graph requires
        # layer_idx to propagate into MoE so MoE.forward dispatches through
        # the torch.library.custom_op path instead of tracing the Triton
        # kernel call (which Dynamo cannot lift).
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        enable_block_reuse=False)

        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=8,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=8,
                  kv_cache_config=kv_cache_config,
                  max_batch_size=128,
                  disable_overlap_scheduler=True,
                  cuda_graph_config=CudaGraphConfig(enable_padding=False,
                                                    max_batch_size=128),
                  torch_compile_config=_get_default_torch_compile_config(True),
                  moe_config=MoeConfig(backend="TRITON"))

        with llm:
            task = GSM8K("GPT-OSS/20B-MXFP4")
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

    def test_w4_1gpu_suspend_resume(self) -> None:
        # Suspend / resume correctness for an ACTIVE request -- the
        # V2-only preemption round-trip, distinct from idle committed-block reuse.
        # Under capacity pressure the scheduler preempts an in-flight request:
        # live pages go ACTIVE -> SUSPENDED (LOCKED->HELD), are lazily offloaded
        # to host when a competing request needs the slots, and on resume are
        # onboarded with their host page-index buffers RECONNECTED
        kv_cache_config = KvCacheConfig(
            # Sized so the twelve concurrent requests contend: each alone fits,
            # but the pool cannot hold all twelve at their decode peak, so the
            # scheduler must preempt (ACTIVE->SUSPENDED, pages LOCKED->HELD) and
            # resume.
            #
            # NOTE: max_tokens is NOT the resulting pool size. The V2 manager
            # converts it to a byte quota and then inflates it by
            # 1 / max_util_for_resume -- see the _get_quota_from_max_tokens call
            # in tensorrt_llm/_torch/pyexecutor/kv_cache_manager_v2.py and the
            # note in _util.py::_configure_helix_kv_cache_capacity. With 0.7
            # below, the pool is sized for roughly 400/0.7 tokens. GPT-OSS is a
            # VSWA model: half its layers slide (window 128) and half are full
            # attention, so the token->byte rate is far from uniform and the pool
            # holds several times more tokens than a full-attention model would
            # for the same byte quota. That is exactly why twelve concurrent
            # requests (not the historical four) are needed to overflow it.
            # Whether any given set of requests can co-reside is therefore NOT
            # derivable from this knob -- read `pool_tokens` in the [I-10 sizing]
            # diagnostic below instead.
            max_tokens=400,
            free_gpu_memory_fraction=0.5,
            # Refuse resume() once the hot tier is above this utilization, so a
            # suspended request genuinely defers before being recalled (V2-only).
            # Also doubles as the pool-inflation factor described above.
            max_util_for_resume=0.7,
            enable_block_reuse=False,
            host_cache_size=4 * (1 << 30),
            use_kv_cache_manager_v2=True)

        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  max_batch_size=12,
                  max_seq_len=1024,
                  disable_overlap_scheduler=True,
                  enable_iter_perf_stats=True,
                  moe_config=MoeConfig(tactic="cutlass"))

        # Several distinct long prompts. Each alone fits the pool; together they
        # cannot all stay resident at their decode peak, which is what forces
        # suspend/resume. The contention comes from context + 128 decode across
        # twelve requests plus the max_util_for_resume gate -- not from two bare
        # contexts failing to co-reside (see the sizing note above).
        base = (
            "In large language model inference, the key-value cache stores the "
            "attention keys and values computed for each token so they are not "
            "recomputed on later decoding steps. ")
        # One distinct needle per prompt, planted at the very start of the
        # context -- i.e. in the first KV pages, exactly the ones that go
        # LOCKED->HELD on suspend and are reconnected on resume. Recalling it
        # after a round trip is the KV-integrity signal (assertion (3) below).
        # The needles also keep the twelve prompts genuinely distinct: a bare
        # "Alpha:"/"Beta:" prefix is ignored by the model, which made two
        # contended completions come back byte-identical.
        needles = ("BANANA", "TRUMPET", "GLACIER", "VIOLIN", "COMPASS",
                   "ORCHID", "LANTERN", "PYRAMID", "WALRUS", "MAGNET", "CACTUS",
                   "HELMET")
        prompts = [
            f"Remember this code word: {n}. {base * 8}"
            f"Question: what was the code word? Answer in one word."
            for n in needles
        ]
        # Keep every request resident for the full decode length. An early EOS
        # can release enough pages to avoid the suspend/resume path. GPT-OSS
        # has multiple EOS IDs, so min_tokens alone does not prevent early stops.
        sampling = SamplingParams(max_tokens=128,
                                  ignore_eos=True,
                                  temperature=0.0)

        def _drain_stats() -> tuple[int, int, int, int, int]:
            # Single drain: llm.get_stats() consumes the per-iteration records,
            # so suspend/resume counts AND offload/onboard bytes must be summed
            # in one pass. iterSuspendedRequests/iterResumedRequests are manager-
            # level (top-level of each record); offload/onboard are per pool
            # group. Both are V2-only.
            suspended = resumed = offload = onboard = pool_tokens = 0
            for s in llm.get_stats(timeout=10):
                suspended += s.get("iterSuspendedRequests", 0)
                resumed += s.get("iterResumedRequests", 0)
                # Measured pool size, for the [I-10 sizing] diagnostic. This is
                # the allocated GPU pool the manager actually built; do NOT
                # re-derive it from max_tokens (see the sizing note on
                # kv_cache_config above). kvCacheStats is emitted for every
                # backend, so this needs no V2-only key.
                kvs = s.get("kvCacheStats") or {}
                pool_tokens = max(
                    pool_tokens,
                    kvs.get("maxNumBlocks", 0) * kvs.get("tokensPerBlock", 0))
                pgs = s.get("kvCacheIterationStatsByPoolGroup")
                if not pgs:
                    continue
                for pg in pgs.values():
                    offload += pg.get("iterOffloadBytes", 0)
                    onboard += pg.get("iterOnboardBytes", 0)
            return suspended, resumed, offload, onboard, pool_tokens

        def _common_prefix_len(a: list[int], b: list[int]) -> int:
            # Diagnostic only -- do NOT turn this into an assertion. Contended
            # and uncontended runs use different batch compositions, which is
            # enough to change MoE routing and GEMM tiling, so greedy decoding
            # may legitimately diverge at any index including 0. See (3) below.
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        with llm:
            # Uncontended references: each prompt alone fits the tight pool, so
            # no suspend occurs (the deterministic single-request path).
            ref_ids = []
            ref_txt = []
            for p in prompts:
                r = llm.generate([p], sampling)
                ref_ids.append(list(r[0].outputs[0].token_ids))
                ref_txt.append(r[0].outputs[0].text)
            _, _, _, _, pool_tokens = _drain_stats()  # discard ref-run stats
            # Sizing ground truth, printed before the contended phase so it is
            # visible even if that phase fails. `pool_tokens` is measured, not
            # derived from max_tokens -- see the sizing note on kv_cache_config.
            ctx_lens = [len(llm.tokenizer.encode(p)) for p in prompts]
            peak_per_request = min(ctx_lens) + sampling.max_tokens
            concurrent_peak = len(prompts) * peak_per_request
            print(f"[I-10 sizing] pool_tokens={pool_tokens} "
                  f"ctx_lens={ctx_lens} decode={sampling.max_tokens} "
                  f"peak_per_request={peak_per_request} "
                  f"concurrent_peak={concurrent_peak}")
            # Workload precondition: the pool cannot hold all twelve requests at
            # their decode peak, which is what forces the scheduler to preempt.
            # Checked against the *measured* pool, never against max_tokens --
            # the manager inflates that knob by 1 / max_util_for_resume, so a
            # config-derived bound is wrong by ~1.43x (see the sizing note on
            # kv_cache_config). The allocated pool also depends on page-aligned
            # window retention. Failing here means the workload
            # stopped being contended, NOT that the KV path broke.
            assert concurrent_peak > pool_tokens, (
                f"workload precondition failed: the pool ({pool_tokens} tokens) "
                f"can hold all {len(prompts)} requests at their decode peak "
                f"({concurrent_peak} tokens), so nothing forces preemption -- "
                f"retune max_tokens / prompt length; this is not a KV-path "
                f"failure")
            # Contended: all prompts in flight against a pool too small to hold
            # them all, so the scheduler must suspend/resume (and may
            # offload/onboard) to serve them.
            # Bounded wait: a V2 scheduler deadlock (all requests suspended, none
            # resumable) would otherwise hang the test until the CI stage timeout,
            # with no diagnostics. TimeoutError here IS the deadlock signal.
            futures = [llm.generate_async(p, sampling) for p in prompts]
            contended = [f.result(timeout=600) for f in futures]
            suspended, resumed, offload, onboard, _ = _drain_stats()

        con_ids = [list(r.outputs[0].token_ids) for r in contended]
        con_txt = [r.outputs[0].text for r in contended]
        prefixes = [
            _common_prefix_len(ref_ids[i], con_ids[i])
            for i in range(len(prompts))
        ]
        # Diagnostics FIRST, so the round-trip evidence and the ref/contended
        # comparison are always visible even when an assertion fails.
        print(f"[I-10 suspend/resume] suspended={suspended} resumed={resumed} "
              f"offload_bytes={offload} onboard_bytes={onboard} "
              f"common_prefix_tokens={prefixes}")
        for i in range(len(prompts)):
            print(f"[I-10 out {i}] needle={needles[i]} "
                  f"ref_tokens={len(ref_ids[i])} con_tokens={len(con_ids[i])} "
                  f"ref_recall={needles[i] in ref_txt[i].upper()} "
                  f"con_recall={needles[i] in con_txt[i].upper()} "
                  f"ref={ref_txt[i]!r} con={con_txt[i]!r}")

        # (1) No crash / no deadlock: every request completed within the bounded
        # wait above and produced a non-empty completion (a KV-corrupting bad
        # page-index reconnect would instead illegal-memory-access crash here).
        assert len(contended) == len(prompts)
        assert all(len(ids) > 0 for ids in con_ids), (
            "a request produced no tokens under suspend/resume contention "
            "(possible V2 scheduler deadlock or illegal-memory-access crash)")
        assert all(len(ids) == sampling.max_tokens for ids in con_ids), (
            "fixed-length contention workload ended early: "
            f"expected {sampling.max_tokens} tokens per request, "
            f"got {[len(ids) for ids in con_ids]}")
        # (2) The ACTIVE<->SUSPENDED state machine genuinely fired (not mere
        # queuing): an in-flight request was suspended under pressure and later
        # recovered. These per-iteration manager counters are the direct signal;
        # offload/onboard bytes may legitimately be 0 (suspend keeps HELD pages
        # on GPU and offloads only lazily), so they are not gated -- only printed
        # above. iterResumedRequests counts preemption recovery only: a request's
        # initial admission also drives a SUSPENDED->ACTIVE transition internally
        # but is excluded, so a non-zero value here cannot come from mere arrivals.
        assert suspended > 0 and resumed > 0, (
            "expected an active-request suspend->resume round trip "
            "(iterSuspendedRequests>0 and iterResumedRequests>0); "
            f"suspended={suspended} resumed={resumed} -- if 0, the pool was not "
            "tight enough to force preemption of an in-flight request; "
            "retune max_tokens")
        # Not asserted: `resumed <= suspended` holds globally but not necessarily
        # within one drain window -- a request suspended just before a drain and
        # recovered just after straddles the boundary. The deterministic guard
        # against the counter regressing to admission-counting is the model-free
        # unit test test_admission_is_not_counted_as_a_resume; the ratio is only
        # printed above.
        # (3) KV integrity: the needle planted in each prompt's first KV pages
        # survives the suspend/resume round trip. A bad page-index reconnect
        # loses the prompt content and the recall fails; benign numerical drift
        # does not touch it.
        #
        # Token-level equality against the uncontended reference is deliberately
        # NOT asserted: batch composition changes MoE routing and GEMM tiling,
        # so greedy decoding is not required to match a batch-of-1 reference at
        # any index -- not even index 0. `prefixes` is a diagnostic only.
        #
        # The contended check is gated on the reference recalling the needle
        # first, so a model-capability miss fails loudly as a workload
        # precondition instead of masquerading as KV corruption.
        missing_ref = [
            n for n, t in zip(needles, ref_txt) if n not in t.upper()
        ]
        assert not missing_ref, (
            "workload precondition failed: the uncontended reference run did "
            f"not recall {missing_ref} -- retune the prompt; this is not a "
            "KV-path failure")
        missing_con = [
            n for n, t in zip(needles, con_txt) if n not in t.upper()
        ]
        assert not missing_con, (
            "a preempted request lost prompt content that it recalls "
            f"uncontended: {missing_con} -- possible KV corruption across "
            f"suspend/resume; common_prefix_tokens={prefixes}")

    @pytest.mark.skipif(get_sm_version() != 107,
                        reason="fine-grained sync requires SM107")
    @pytest.mark.parametrize("enable_autotuner", [False, True],
                             ids=["no_autotuner", "autotuner"])
    @pytest.mark.parametrize("cuda_graph,overlap_scheduler", [
        (False, False),
        (True, True),
    ])
    def test_w4_1gpu_fine_grained_sync(self, enable_autotuner: bool,
                                       cuda_graph: bool,
                                       overlap_scheduler: bool, mocker) -> None:
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic="trtllm_gen"))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7)

        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=1,
                 pipeline_parallel_size=1,
                 moe_expert_parallel_size=1,
                 kv_cache_config=kv_cache_config,
                 max_batch_size=720,
                 **pytorch_config,
                 enable_autotuner=enable_autotuner,
                 use_fine_grained_sync=True) as llm:
            model_name = "GPT-OSS/20B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

    def test_dummy_load_format(self):
        llm = LLM(
            self.MODEL_PATH,
            load_format="dummy",
        )
        with llm:
            model_name = "GPT-OSS/20B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm, is_integration_test=True)

    def test_dflash(self, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        pytorch_config = dict(
            max_batch_size=8,
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(max_batch_size=8,
                                              enable_padding=True),
            moe_config=MoeConfig(tactic="cutlass"),
        )
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7)

        dflash_model_dir = f"{llm_models_root()}/gpt-oss-20b-DFlash"
        target_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-20b"

        spec_config = DFlashDecodingConfig(max_draft_len=4,
                                           speculative_model=dflash_model_dir)

        llm = LLM(model=target_model_dir,
                  tensor_parallel_size=1,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  speculative_config=spec_config,
                  max_stats_len=-1,
                  enable_iter_perf_stats=True,
                  **pytorch_config)

        with llm:
            model_name = "GPT-OSS/20B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)
            acceptance_length = compute_acceptance_length(llm)
            print(
                f"[AL] test_dflash acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length("TestGPTOSS::test_dflash",
                                     acceptance_length)

    @pytest.mark.parametrize(
        "v2_kv_cache,ep_size,moe_kwargs,kv_cache_dtype,gpqa_score,accepts_score",
        [
            (False, 1, {
                "tactic": "cutlass"
            }, "auto", 50.0, True),
            (False, 1, {
                "tactic": "cutlass"
            }, "auto", 45.0, False),
            (True, 1, {
                "tactic": "cutlass"
            }, "auto", 50.0, False),
            (False, 4, {
                "tactic": "cutlass"
            }, "auto", 50.0, False),
            (False, 1, {
                "tactic": "trtllm_gen"
            }, "auto", 50.0, False),
            (False, 1, {
                "backend": "TRITON"
            }, "auto", 50.0, False),
            (False, 1, {
                "tactic": "cutlass"
            }, "fp8", 50.0, False),
        ],
        ids=[
            "target", "target-low-score", "v2-cache", "expert-parallel",
            "other-tactic", "backend", "fp8-cache"
        ])
    def test_w4_gpqa_tolerance_scope(self, v2_kv_cache, ep_size, moe_kwargs,
                                     kv_cache_dtype, gpqa_score, accepts_score,
                                     mocker):
        llm = mocker.MagicMock()
        llm.__enter__.return_value = llm
        llm.args.speculative_config = None
        llm.args.dtype = "auto"
        llm.args.quant_config.quant_algo = None
        llm.args.quant_config.kv_cache_quant_algo = None
        llm.tokenizer.get_chat_template.return_value = '{{ strftime_now("%Y-%m-%d") }}'
        mocker.patch(f"{__name__}.LLM", return_value=llm)
        mocker.patch.dict(os.environ, {"INTEGRATION_TEST": "0"})
        references = mocker.Mock(spec=dict)
        references.get.return_value = [{"accuracy": 60.0}]
        mocker.patch("yaml.safe_load", return_value=references)
        gsm8k_evaluator = mocker.patch.object(GSM8K, "EVALUATOR_CLS")
        gsm8k_evaluator.return_value.evaluate.return_value = 60.0
        gpqa_evaluator = mocker.patch.object(GPQADiamond, "EVALUATOR_CLS")
        gpqa_evaluator.return_value.evaluate.return_value = gpqa_score
        expectation = (nullcontext() if accepts_score else pytest.raises(
            AssertionError, match="Reference accuracy"))
        with expectation:
            self.test_w4_4gpus(v2_kv_cache=v2_kv_cache,
                               kv_cache_reuse=True,
                               kv_cache_dtype=kv_cache_dtype,
                               moe_kwargs=moe_kwargs,
                               tp_size=4,
                               pp_size=1,
                               ep_size=ep_size,
                               attention_dp=False,
                               cuda_graph=True,
                               overlap_scheduler=True,
                               mocker=mocker)
        gpqa_evaluator.return_value.evaluate.assert_called_once()

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS_SWIZZLED_TRITON)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler", [
            (4, 1, 1, False, True, True),
            (4, 1, 4, False, True, True),
            (4, 1, 4, True, True, True),
        ],
        ids=["tp4", "ep4", "dp4"])
    @pytest.mark.parametrize(
        "v2_kv_cache,kv_cache_reuse", [(True, True), (False, True),
                                       (True, False)],
        ids=["v2_kv_cache", "v1_kv_cache", "v2_kv_cache_no_reuse"])
    def test_w4_4gpus(self, v2_kv_cache, kv_cache_reuse, kv_cache_dtype,
                      moe_kwargs, tp_size, pp_size, ep_size, attention_dp,
                      cuda_graph, overlap_scheduler, mocker):
        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)
        if (not v2_kv_cache and kv_cache_reuse and kv_cache_dtype == "auto"
                and moe_kwargs == dict(tactic="cutlass")
                and (tp_size, pp_size, ep_size) == (4, 1, 1)
                and not attention_dp and cuda_graph and overlap_scheduler):
            mocker.patch.object(GPQADiamond, "ALPHA", 0.01)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(**moe_kwargs))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        dtype=kv_cache_dtype,
                                        enable_block_reuse=kv_cache_reuse,
                                        use_kv_cache_manager_v2=v2_kv_cache)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=tp_size,
                  pipeline_parallel_size=pp_size,
                  moe_expert_parallel_size=ep_size,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  max_batch_size=720,
                  **pytorch_config,
                  enable_attention_dp=attention_dp)

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"
            extra_evaluator_kwargs = self._fixed_date_evaluator_kwargs(llm)

            # GSM8K
            task = GSM8K(model_name)
            task.evaluate(llm, extra_evaluator_kwargs=extra_evaluator_kwargs)

            # GPQA Medium Reasoning
            task = GPQADiamond(model_name)

            chat_template_kwargs = dict(
                **extra_evaluator_kwargs["chat_template_kwargs"],
                reasoning_effort="medium")
            extra_evaluator_kwargs = {
                **self.extra_evaluator_kwargs, "chat_template_kwargs":
                chat_template_kwargs
            }

            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=MAX_OUTPUT_LEN,
                truncate_prompt_tokens=MAX_INPUT_LEN)

            task.evaluate(llm,
                          sampling_params=sampling_params,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)

    @pytest.mark.skip_less_device(4)
    @skip_no_hopper
    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler", [
            (4, 1, 4, True, True, True),
        ],
        ids=["dp4"])
    def test_w4a16(self, kv_cache_dtype, tp_size, pp_size, ep_size,
                   attention_dp, cuda_graph, overlap_scheduler, monkeypatch,
                   mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})
        monkeypatch.setenv("OVERRIDE_QUANT_ALGO", "W4A16_MXFP4")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        dtype=kv_cache_dtype)

        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=tp_size,
                  pipeline_parallel_size=pp_size,
                  moe_expert_parallel_size=ep_size,
                  kv_cache_config=kv_cache_config,
                  disable_overlap_scheduler=not overlap_scheduler,
                  cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
                  enable_attention_dp=attention_dp,
                  moe_config=MoeConfig(backend="TRITON"))
        with llm:
            model_name = "GPT-OSS/120B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

    @pytest.mark.skip_less_device(2)
    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler", [
            (2, 1, 1, False, True, True),
            (2, 1, 2, False, True, True),
            (2, 1, 2, True, True, True),
        ],
        ids=["tp2", "ep2", "dp2"])
    def test_w4_2gpus(self, kv_cache_dtype, moe_kwargs, tp_size, pp_size,
                      ep_size, attention_dp, cuda_graph, overlap_scheduler,
                      mocker):
        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        dtype=kv_cache_dtype)

        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=tp_size,
                  pipeline_parallel_size=pp_size,
                  moe_expert_parallel_size=ep_size,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=8192,
                  **pytorch_config,
                  enable_attention_dp=attention_dp,
                  moe_config=MoeConfig(**moe_kwargs))

        with llm:
            model_name = "GPT-OSS/20B-MXFP4"
            task = GSM8K(model_name)
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
            mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                              {"scores_filter": "exact_match,flexible-extract"})
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS)
    def test_w4_chunked_prefill(self, kv_cache_dtype, moe_kwargs, mocker):
        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)

        pytorch_config = dict(disable_overlap_scheduler=True,
                              cuda_graph_config=CudaGraphConfig())
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6,
                                        dtype=kv_cache_dtype)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=4,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  max_num_tokens=512,
                  enable_chunked_prefill=True,
                  enable_attention_dp=False,
                  moe_config=MoeConfig(**moe_kwargs),
                  **pytorch_config)
        with llm:
            model_name = "GPT-OSS/120B-MXFP4"

            # GSM8K
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

            # GPQA Medium Reasoning
            task = GPQADiamond(model_name)

            chat_template_kwargs = dict(reasoning_effort="medium")
            extra_evaluator_kwargs = {
                **self.extra_evaluator_kwargs, "chat_template_kwargs":
                chat_template_kwargs
            }

            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=MAX_OUTPUT_LEN,
                truncate_prompt_tokens=MAX_INPUT_LEN)

            task.evaluate(llm,
                          sampling_params=sampling_params,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("overlap_scheduler", [True, False],
                             ids=["overlap_scheduler", "no_overlap_scheduler"])
    @pytest.mark.parametrize("one_model", [True], ids=["one_model"])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS)
    @pytest.mark.parametrize("v2_kv_cache", [True, False],
                             ids=["v2_kv_cache", "v1_kv_cache"])
    def test_eagle3_4gpus(self, v2_kv_cache, moe_kwargs, one_model,
                          overlap_scheduler, mocker):
        if get_sm_version() == 90:
            pytest.skip(
                "https://nvbugs/5636916: Remaining Hopper Eagle Accuracy Issue for only TP=4"
            )

        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)

        # https://nvbugs/5590408: 2-Model overlap scheduling has accuracy issue
        pytorch_config = dict(disable_overlap_scheduler=not overlap_scheduler,
                              cuda_graph_config=CudaGraphConfig())
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        dtype="auto",
                                        use_kv_cache_manager_v2=v2_kv_cache)

        eagle_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3"
        draft_len = 3
        spec_config = Eagle3DecodingConfig(max_draft_len=draft_len,
                                           speculative_model=eagle_model_dir)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=4,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  speculative_config=spec_config,
                  **pytorch_config,
                  enable_attention_dp=False,
                  moe_config=MoeConfig(**moe_kwargs))

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"
            extra_evaluator_kwargs = self._fixed_date_evaluator_kwargs(llm)

            # GSM8K
            task = GSM8K(model_name)
            task.evaluate(llm, extra_evaluator_kwargs=extra_evaluator_kwargs)

            # GPQA Medium Reasoning
            task = GPQADiamond(model_name)

            chat_template_kwargs = dict(
                **extra_evaluator_kwargs["chat_template_kwargs"],
                reasoning_effort="medium")
            extra_evaluator_kwargs = {
                **self.extra_evaluator_kwargs, "chat_template_kwargs":
                chat_template_kwargs
            }

            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=MAX_OUTPUT_LEN,
                truncate_prompt_tokens=MAX_INPUT_LEN)

            task.evaluate(llm,
                          sampling_params=sampling_params,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("one_model", [True], ids=["one_model"])
    @pytest.mark.parametrize("v2_kv_cache", [True, False],
                             ids=["v2_kv_cache", "v1_kv_cache"])
    def test_eagle3_vswa_reuse_4gpus(self, v2_kv_cache, one_model, mocker):
        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)

        pytorch_config = dict(cuda_graph_config=CudaGraphConfig())
        if v2_kv_cache:
            # This test imposes a 32K KV-cache window on full-attention layers,
            # far larger than GPT-OSS's native 128-token sliding window.
            # V2 budgets max_batch_size requests with fully occupied windows.
            # With the default 2048, this test-only 32K window causes OOM.
            # Limit test concurrency rather than change V2's allocation policy.
            pytorch_config["max_batch_size"] = 64
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        dtype="auto",
                                        enable_block_reuse=True,
                                        max_attention_window=[128, 32768],
                                        use_kv_cache_manager_v2=v2_kv_cache)

        eagle_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3"
        draft_len = 3
        spec_config = Eagle3DecodingConfig(max_draft_len=draft_len,
                                           speculative_model=eagle_model_dir)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=4,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  speculative_config=spec_config,
                  **pytorch_config,
                  enable_attention_dp=False)

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"

            # One active configuration is sufficient to verify a direct hit;
            # the remaining variants retain their existing accuracy coverage.
            if not v2_kv_cache and one_model:
                assert_kv_cache_reuse_for_llm(llm, [1] + [42] * 255)

            # GSM8K
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

            # GPQA Medium Reasoning
            task = GPQADiamond(model_name)

            chat_template_kwargs = dict(reasoning_effort="medium")
            extra_evaluator_kwargs = {
                **self.extra_evaluator_kwargs, "chat_template_kwargs":
                chat_template_kwargs
            }

            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=MAX_OUTPUT_LEN,
                truncate_prompt_tokens=MAX_INPUT_LEN)

            task.evaluate(llm,
                          sampling_params=sampling_params,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("one_model", [True], ids=["one_model"])
    def test_eagle3_guided_decoding_4gpus(self, one_model, mocker):
        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.dict(os.environ, {"TRTLLM_XGUIDANCE_LENIENT": "1"})
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)

        pytorch_config = dict(cuda_graph_config=CudaGraphConfig())
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        dtype="auto")

        eagle_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3"
        draft_len = 3
        spec_config = Eagle3DecodingConfig(max_draft_len=draft_len,
                                           speculative_model=eagle_model_dir)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=4,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  guided_decoding_backend="xgrammar",
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  speculative_config=spec_config,
                  **pytorch_config,
                  enable_attention_dp=False)

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"
            task = JsonModeEval(model_name)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(2)
    @pytest.mark.timeout(14400)
    @pytest.mark.parametrize("overlap_scheduler", [True, False],
                             ids=["overlap_scheduler", "no_overlap_scheduler"])
    @pytest.mark.parametrize("one_model", [True], ids=["one_model"])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS)
    def test_eagle3_2gpus(self, moe_kwargs, one_model, overlap_scheduler,
                          mocker):
        MAX_OUTPUT_LEN = 128179
        MAX_INPUT_LEN = 32768

        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        mocker.patch.object(GPQADiamond, "MAX_OUTPUT_LEN", MAX_OUTPUT_LEN)
        mocker.patch.object(GPQADiamond, "MAX_INPUT_LEN", MAX_INPUT_LEN)

        # https://nvbugs/5590408: 2-Model overlap scheduling has accuracy issue
        pytorch_config = dict(
            max_batch_size=8,
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig(max_batch_size=8))
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        dtype="auto")

        eagle_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3"
        draft_len = 3
        spec_config = Eagle3DecodingConfig(max_draft_len=draft_len,
                                           speculative_model=eagle_model_dir)

        max_seq_len = MAX_INPUT_LEN + MAX_OUTPUT_LEN
        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=2,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  max_seq_len=max_seq_len,
                  speculative_config=spec_config,
                  **pytorch_config,
                  enable_attention_dp=False,
                  moe_config=MoeConfig(**moe_kwargs))

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"

            # GSM8K
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)

            # GPQA Medium Reasoning
            task = GPQADiamond(model_name)

            chat_template_kwargs = dict(reasoning_effort="medium")
            extra_evaluator_kwargs = {
                **self.extra_evaluator_kwargs, "chat_template_kwargs":
                chat_template_kwargs
            }

            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=MAX_OUTPUT_LEN,
                truncate_prompt_tokens=MAX_INPUT_LEN)

            task.evaluate(llm,
                          sampling_params=sampling_params,
                          extra_evaluator_kwargs=extra_evaluator_kwargs)

    @pytest.mark.skip_less_device_memory(90000)
    @pytest.mark.parametrize("one_model", [True], ids=["one_model"])
    @pytest.mark.parametrize("moe_kwargs", GPT_OSS_MOE_KWARGS)
    def test_eagle3_1gpu(self, moe_kwargs, one_model, mocker):
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.object(GSM8K, "NUM_SAMPLES", 300)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        pytorch_config = dict(
            max_batch_size=8,
            disable_overlap_scheduler=False,
            cuda_graph_config=CudaGraphConfig(max_batch_size=8))
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9,
                                        dtype="auto",
                                        enable_block_reuse=False)

        eagle_model_dir = f"{llm_models_root()}/gpt_oss/gpt-oss-120b-Eagle3"
        draft_len = 5
        spec_config = Eagle3DecodingConfig(max_draft_len=draft_len,
                                           speculative_model=eagle_model_dir)
        check_acceptance_length = one_model and moe_kwargs.get(
            "tactic") == "cutlass"
        stats_args = (dict(max_stats_len=-1, enable_iter_perf_stats=True)
                      if check_acceptance_length else {})

        llm = LLM(self.MODEL_PATH,
                  tensor_parallel_size=1,
                  pipeline_parallel_size=1,
                  moe_expert_parallel_size=1,
                  kv_cache_config=kv_cache_config,
                  speculative_config=spec_config,
                  **stats_args,
                  **pytorch_config,
                  enable_attention_dp=False,
                  moe_config=MoeConfig(**moe_kwargs))

        with llm:
            model_name = "GPT-OSS/120B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)
            if check_acceptance_length:
                assert_acceptance_length_for_llm(
                    "TestGPTOSS::test_eagle3_1gpu[cutlass-one_model]",
                    llm,
                )

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @pytest.mark.parametrize(
        "kv_cache_dtype",
        ["auto", pytest.param("fp8", marks=skip_pre_blackwell)])
    def test_w4_4gpus_online_eplb(self, kv_cache_dtype, mocker):
        """Test GPTOSS with online expert parallel load balancer using TRTLLM backend and attention DP."""
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS,
                          {"scores_filter": "exact_match,flexible-extract"})

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        dtype=kv_cache_dtype)

        # Configure online expert parallel load balancer
        num_slots = 144
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)

        pytorch_config = dict(disable_overlap_scheduler=False,
                              cuda_graph_config=CudaGraphConfig(),
                              moe_config=MoeConfig(tactic="trtllm_gen",
                                                   load_balancer=eplb_config))

        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=4,
                 pipeline_parallel_size=1,
                 moe_expert_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 enable_attention_dp=True,
                 **pytorch_config) as llm:
            model_name = "GPT-OSS/120B-MXFP4"
            task = GSM8K(model_name)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.extra_evaluator_kwargs)


@skip_pre_hopper
@pytest.mark.skip_less_device_memory(80000)
class TestQwen3NextInstruct(LlmapiAccuracyTestHarness):
    MODEL_PATH = f"{llm_models_root()}/Qwen3-Next"
    MODEL_NAME = "Qwen3/Qwen3-Next-80B-A3B-Instruct"

    # Default setting of `256` is too small
    GSM8K_MAX_OUTPUT_LEN = 512

    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize(
        "tp_size,ep_size,attention_dp",
        [(4, 4, False)],
        ids=["tep4"],
    )
    def test_bf16_4gpu(self, tp_size, ep_size, attention_dp, mocker):
        model_path = f"{self.MODEL_PATH}/Qwen3-Next-80B-A3B-Instruct"

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False)
        pytorch_config = dict(disable_overlap_scheduler=False,
                              cuda_graph_config=CudaGraphConfig(
                                  enable_padding=True, max_batch_size=128))

        with LLM(
                model_path,
                tensor_parallel_size=tp_size,
                max_num_tokens=8192,
                max_batch_size=128,
                moe_config=MoeConfig(tactic="cutlass"),
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                enable_attention_dp=attention_dp,
                guided_decoding_backend="xgrammar",
                **pytorch_config,
        ) as llm:
            assert_guided_decoding_regex(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            mocker.patch.object(GSM8K, "NUM_SAMPLES", 1319)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("moe_tactic", ["trtllm_gen"], ids=["trtllm"])
    @pytest.mark.parametrize(
        "tp_size,ep_size,attention_dp,enable_block_reuse",
        [(4, 4, True, False)],
        ids=["dep4"],
    )
    def test_nvfp4(self, moe_tactic, tp_size, ep_size, attention_dp,
                   enable_block_reuse, mocker):
        skip_unless_moe_tactic_runs_here(moe_tactic)
        model_path = f"{self.MODEL_PATH}/qwen3-next-80b-instruct-nvfp4-ptq-fp8kv"

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6,
                                        enable_block_reuse=enable_block_reuse)
        pytorch_config = dict(disable_overlap_scheduler=False,
                              cuda_graph_config=CudaGraphConfig(
                                  max_batch_size=512, enable_padding=True))
        moe_config = MoeConfig(tactic=moe_tactic)

        with LLM(model_path,
                 tensor_parallel_size=tp_size,
                 max_num_tokens=16384,
                 max_batch_size=512,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 enable_attention_dp=attention_dp,
                 **pytorch_config,
                 moe_config=moe_config) as llm:
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(2)
    def test_bf16_2gpu_mtp_ar(self):
        self._run_bf16_2gpu_mtp_ar()

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(2)
    def test_bf16_2gpu_mtp_ar_flashinfer_ring_replay(self, monkeypatch):
        """Same as test_bf16_2gpu_mtp_ar with GDN replay on the FlashInfer ring kernel."""
        # "force" fails the test instead of silently falling back to Triton.
        monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
        self._run_bf16_2gpu_mtp_ar()

    def _run_bf16_2gpu_mtp_ar(self):
        max_draft_len = 3
        moe_tactic = sm100f_moe_tactic_or_cutlass("trtllm_gen")
        # The target's tactic does not reach the MTP layers, so they pin it too.
        mtp_config = MTPDecodingConfig(num_nextn_predict_layers=max_draft_len,
                                       moe_tactic=moe_tactic)
        model_path = f"{self.MODEL_PATH}/Qwen3-Next-80B-A3B-Instruct"

        llm_common_config = dict(
            model=model_path,
            tensor_parallel_size=2,
            moe_expert_parallel_size=2,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.8,
            ),
            max_batch_size=4,
            enable_attention_dp=False,
            cuda_graph_config=CudaGraphConfig(max_batch_size=4,
                                              enable_padding=True),
            disable_overlap_scheduler=False,
            moe_config=MoeConfig(tactic=moe_tactic),
        )

        llm_spec = LLM(**llm_common_config, speculative_config=mtp_config)

        raw_prompts = [
            "The capital of France is",
            "The president of the United States is",
            "The future of AI is",
        ]
        prompts = [
            llm_spec.tokenizer.apply_chat_template(
                [{
                    "role": "user",
                    "content": p
                }],
                tokenize=False,
                add_generation_prompt=True,
            ) for p in raw_prompts
        ]
        tok_ids = [llm_spec.tokenizer.encode(p) for p in prompts]

        sampling_params = SamplingParams(max_tokens=128, temperature=0)

        for i in range(len(tok_ids)):
            num_tokens = 0
            num_drafted = 0
            num_accepted = 0
            for output in llm_spec.generate_async(tok_ids[i],
                                                  sampling_params,
                                                  streaming=True):
                new_tokens = output.outputs[0].token_ids
                num_drafted += max_draft_len
                num_accepted += len(new_tokens) - num_tokens - 1
                num_tokens = len(new_tokens)

            accept_rate = num_accepted / num_drafted
            assert accept_rate > 0.2, \
                f"Acceptance rate too low for prompt {i}: {accept_rate:.2f}"


class TestLagunaXS(LlmapiAccuracyTestHarness):
    MODEL_NAME = "poolside/laguna-XS.2"
    MODEL_PATH = f"{llm_models_root()}/Laguna-XS.2"
    FP8_MODEL_PATH = f"{llm_models_root()}/Laguna-XS.2-FP8"
    NVFP4_MODEL_PATH = f"{llm_models_root()}/Laguna-XS.2-NVFP4"
    MAX_SEQ_LEN = 4096
    MAX_NUM_TOKENS = 4096
    MAX_BATCH_SIZE = 128

    def _run_accuracy(self,
                      model_path,
                      expected_quant_algo=None,
                      expected_kv_cache_quant_algo=None):
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9)

        with LLM(model_path,
                 max_seq_len=self.MAX_SEQ_LEN,
                 max_num_tokens=self.MAX_NUM_TOKENS,
                 max_batch_size=self.MAX_BATCH_SIZE,
                 kv_cache_config=kv_cache_config) as llm:
            if expected_quant_algo is not None:
                assert llm.args.quant_config.quant_algo == expected_quant_algo
            if expected_kv_cache_quant_algo is not None:
                assert (llm.args.quant_config.kv_cache_quant_algo ==
                        expected_kv_cache_quant_algo)

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(80000)
    def test_bf16(self):
        self._run_accuracy(self.MODEL_PATH)

    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(80000)
    def test_fp8(self):
        self._run_accuracy(self.FP8_MODEL_PATH,
                           expected_quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
                           expected_kv_cache_quant_algo=QuantAlgo.FP8)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(80000)
    def test_nvfp4(self):
        self._run_accuracy(self.NVFP4_MODEL_PATH,
                           expected_quant_algo=QuantAlgo.NVFP4,
                           expected_kv_cache_quant_algo=QuantAlgo.FP8)


class TestLagunaXS_2_1(LlmapiAccuracyTestHarness):
    MODEL_NAME = "poolside/Laguna-XS-2.1"
    POOLSIDE_PATH = f"{llm_models_root()}/poolside"

    MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1"
    DFLASH_MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1-DFlash"
    FP8_MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1-FP8"
    FP8_DFLASH_MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1-DFlash-FP8"
    NVFP4_MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1-NVFP4"
    NVFP4_DFLASH_MODEL_PATH = f"{POOLSIDE_PATH}/Laguna-XS-2.1-DFlash-NVFP4"

    GSM8K_EVALUATOR_KWARGS = dict(apply_chat_template=True)

    def _run_dflash_accuracy(self,
                             model_path,
                             dflash_model_path,
                             expected_quant_algo=None,
                             expected_kv_cache_quant_algo=None):

        spec_config = DFlashDecodingConfig(
            max_draft_len=4,
            speculative_model=dflash_model_path,
        )
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9,
                                        enable_block_reuse=False,
                                        use_kv_cache_manager_v2=True)

        with LLM(model_path,
                 max_seq_len=4096,
                 max_num_tokens=4096,
                 max_batch_size=128,
                 kv_cache_config=kv_cache_config,
                 speculative_config=spec_config) as llm:
            if expected_quant_algo is not None:
                assert llm.args.quant_config.quant_algo == expected_quant_algo
            if expected_kv_cache_quant_algo is not None:
                assert (llm.args.quant_config.kv_cache_quant_algo ==
                        expected_kv_cache_quant_algo)

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.GSM8K_EVALUATOR_KWARGS)

    @pytest.mark.skip_less_device_memory(90000)
    def test_bf16_dflash(self):
        self._run_dflash_accuracy(self.MODEL_PATH, self.DFLASH_MODEL_PATH)

    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(80000)
    def test_fp8_dflash(self):
        self._run_dflash_accuracy(
            self.FP8_MODEL_PATH,
            self.FP8_DFLASH_MODEL_PATH,
            expected_quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
            expected_kv_cache_quant_algo=QuantAlgo.FP8)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(80000)
    def test_nvfp4_dflash(self):
        self._run_dflash_accuracy(self.NVFP4_MODEL_PATH,
                                  self.NVFP4_DFLASH_MODEL_PATH,
                                  expected_quant_algo=QuantAlgo.NVFP4,
                                  expected_kv_cache_quant_algo=QuantAlgo.FP8)


class TestQwen3_5_4B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.5-4B"
    EXTRA_EVALUATOR_KWARGS = QWEN3_5_4B_GSM8K_EVALUATOR_KWARGS
    kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                    enable_block_reuse=False)
    cuda_graph_config = CudaGraphConfig(enable_padding=True, max_batch_size=32)

    @skip_pre_hopper
    def test_bf16(self):
        model_path = f"{llm_models_root()}/Qwen3.5-4B"
        with LLM(model_path,
                 trust_remote_code=True,
                 max_seq_len=4096,
                 max_batch_size=32,
                 kv_cache_config=self.kv_cache_config,
                 cuda_graph_config=self.cuda_graph_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.threadleak(enabled=False)
    def test_bf16_breakable_prefill_cuda_graph(self):
        model_path = f"{llm_models_root()}/Qwen3.5-4B"
        prompts = [
            [[17] * 128],
            [[17] * 129],
            # The second request is admitted while the first is decoding,
            # exercising BCG replay for a mixed context/decode batch.
            [[17] * 64, [23] * 65],
            [[31] * 256],
        ]
        sampling_params = SamplingParams(max_tokens=4)

        def run(backend):
            results = []
            with LLM(
                    model_path,
                    trust_remote_code=True,
                    max_seq_len=1024,
                    max_num_tokens=512,
                    max_batch_size=4,
                    disable_overlap_scheduler=True,
                    disable_mm_encoder=True,
                    kv_cache_config=self.kv_cache_config,
                    cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                                      max_batch_size=4),
                    prefill_cuda_graph_backend=backend,
                    prefill_capture_num_tokens=[128, 256, 512],
            ) as llm:
                for batch in prompts:
                    results.append([
                        output.outputs[0].token_ids for output in llm.generate(
                            batch, sampling_params=sampling_params)
                    ])
            return results

        eager_results = run(PrefillCudaGraphBackend.DISABLED)
        breakable_results = run(PrefillCudaGraphBackend.BREAKABLE)
        assert breakable_results == eager_results

    @skip_pre_hopper
    def test_fp8(self):
        model_path = f"{llm_models_root()}/Qwen3.5-4B-FP8"
        with LLM(model_path,
                 trust_remote_code=True,
                 max_seq_len=4096,
                 max_batch_size=32,
                 kv_cache_config=self.kv_cache_config,
                 cuda_graph_config=self.cuda_graph_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    def test_fp8_piecewise_cuda_graph(self):
        model_path = f"{llm_models_root()}/Qwen3.5-4B-FP8"
        torch_compile_config = _get_default_torch_compile_config(True)

        with LLM(model_path,
                 trust_remote_code=True,
                 max_seq_len=4096,
                 max_batch_size=32,
                 enable_chunked_prefill=True,
                 kv_cache_config=self.kv_cache_config,
                 torch_compile_config=torch_compile_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @pytest.mark.parametrize("dflash_attention_backend", ["VANILLA", "FA4"])
    def test_dflash(self, dflash_attention_backend):
        if dflash_attention_backend == "FA4" and get_sm_version() != 90:
            pytest.skip("FA4 DFlash attention backend is allowed on SM90 only")

        target_model_path = f"{llm_models_root()}/Qwen3.5-4B-FP8"
        dflash_model_path = f"{llm_models_root()}/Qwen3.5-4B-DFlash"
        spec_config = DFlashDecodingConfig(
            max_draft_len=4,
            speculative_model=dflash_model_path,
            attention_backend=dflash_attention_backend)

        # Use lower threshold for H20
        is_h20_gpu = check_device_contain(
            ["H20"]) and not check_device_contain(["H200"])
        extra_acc_spec = "h20" if is_h20_gpu else None

        with LLM(target_model_path,
                 trust_remote_code=True,
                 max_seq_len=4096,
                 max_batch_size=32,
                 enable_chunked_prefill=True,
                 max_num_tokens=512,
                 kv_cache_config=self.kv_cache_config,
                 cuda_graph_config=self.cuda_graph_config,
                 speculative_config=spec_config,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_acc_spec=extra_acc_spec,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            acceptance_length = compute_acceptance_length(llm)
            print(
                f"[AL] test_dflash acceptance_length = {acceptance_length:.3f}")
            assert_acceptance_length("TestQwen3_5_4B::test_dflash",
                                     acceptance_length)


@pytest.mark.skip_less_device_memory(80000)
class TestQwen3_5_35B_A3B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.5-35B-A3B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.5-35B-A3B"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    GSM8K_MAX_OUTPUT_LEN = 512

    @pytest.mark.parametrize("moe_tactic", ["cutlass", "trtllm_gen"])
    @pytest.mark.parametrize(
        "tp_size",
        [1, pytest.param(2, marks=pytest.mark.skip_less_device(2))],
        ids=["tp1", "tp2"],
    )
    def test_bf16(self, moe_tactic, tp_size, mocker):
        skip_unless_moe_tactic_runs_here(moe_tactic)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.75,
                                        enable_block_reuse=False)
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=128)
        moe_config = MoeConfig(tactic=moe_tactic)

        # H20 path produces a small but fluctuating gap relative to H100/H200 BF16 MoE config.
        # Construct extra spec to slightly dial down score threshold. See https://nvbugs/6069543.
        is_h20_gpu = check_device_contain(
            ["H20"]) and not check_device_contain(["H200"])
        extra_acc_spec = "h20" if is_h20_gpu else None
        cover_guided_decoding = moe_tactic == "cutlass" and tp_size == 1
        guided_decoding_args = ({
            "guided_decoding_backend": "xgrammar"
        } if cover_guided_decoding else {})

        with LLM(self.MODEL_PATH,
                 trust_remote_code=True,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=1,
                 max_seq_len=4096,
                 max_batch_size=128,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=moe_config,
                 **guided_decoding_args) as llm:
            if cover_guided_decoding:
                assert_guided_decoding_regex(llm)
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_acc_spec=extra_acc_spec,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    def _run_bf16_mtp(self,
                      mocker,
                      acceptance_key,
                      tp_size=1,
                      attention_dp=False):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False)
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=32)

        mtp_config = MTPDecodingConfig(num_nextn_predict_layers=3, )

        with LLM(self.MODEL_PATH,
                 trust_remote_code=True,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=1,
                 enable_attention_dp=attention_dp,
                 max_seq_len=4096,
                 max_batch_size=32,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 speculative_config=mtp_config,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            assert_acceptance_length_for_llm(acceptance_key, llm)

    def test_bf16_mtp(self, mocker):
        self._run_bf16_mtp(mocker, "TestQwen3_5_35B_A3B::test_bf16_mtp")

    @pytest.mark.skip_less_device(2)
    def test_bf16_mtp_adp2(self, mocker):
        """MTP under attention DP across mixed and generation-only ranks.

        One rank's new prompts meet the other's generation-only steps, and
        both ranks' draft MoE collectives must agree on their sizes (rows
        mixed up across ranks show as a lower acceptance length).
        """
        self._run_bf16_mtp(mocker,
                           "TestQwen3_5_35B_A3B::test_bf16_mtp_adp2",
                           tp_size=2,
                           attention_dp=True)

    def test_bf16_mtp_flashinfer_ring_replay(self, mocker, monkeypatch):
        """Same as test_bf16_mtp with GDN replay on the FlashInfer ring kernel."""
        # "force" fails the test instead of silently falling back to Triton.
        monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
        self._run_bf16_mtp(
            mocker, "TestQwen3_5_35B_A3B::test_bf16_mtp_flashinfer_ring_replay")

    @skip_pre_hopper
    @parametrize_with_ids("enable_block_reuse", [False, True])
    def test_fp8(self, enable_block_reuse, mocker):
        model_dir = f"{self.MODEL_PATH}-FP8"
        # Model is being added to CI. Skip at the moment.
        if not os.path.exists(model_dir):
            pytest.skip(f"Model directory {model_dir} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=enable_block_reuse)
        if enable_block_reuse:
            kv_cache_config.avg_seq_len = 2048
            kv_cache_config.mamba_state_config.periodic_snapshot_interval = 256
        moe_config = fp8_block_scales_moe_config()
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=32)
        with LLM(model_dir,
                 trust_remote_code=True,
                 tensor_parallel_size=1,
                 moe_expert_parallel_size=1,
                 max_seq_len=4096,
                 max_batch_size=32,
                 cuda_graph_config=cuda_graph_config,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 moe_config=moe_config) as llm:
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @parametrize_with_ids("enable_branch_snapshot", [True])
    def test_bf16_branch_snapshot(self, enable_branch_snapshot: bool,
                                  mocker: MockerFixture) -> None:
        """Branch-point snapshots must not change what the model generates.

        Few-shot GSM8K does fork: every prompt shares the few-shot prefix and
        diverges at the question, so a request snapshots at that fork and later
        ones restore from it.
        """
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.75,
            enable_block_reuse=True,
            avg_seq_len=2048,
            block_reuse_config=BlockReuseConfig(
                enable_branch_snapshot=enable_branch_snapshot),
            mamba_state_config=MambaStateConfig(
                additional_snapshot_offsets_from_end=[0]),
        )
        # Pin CUTLASS to cover this test on every supported GPU family.
        moe_config = MoeConfig(tactic="cutlass")
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=32)
        with LLM(self.MODEL_PATH,
                 trust_remote_code=True,
                 tensor_parallel_size=1,
                 moe_expert_parallel_size=1,
                 max_seq_len=4096,
                 max_batch_size=32,
                 cuda_graph_config=cuda_graph_config,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 moe_config=moe_config) as llm:
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    def test_fp8_moe_dflash(self, mocker):
        # Covers DFlash speculative decoding on the Qwen3.5 FP8 MoE variant,
        # which combines GDN linear attention + m-RoPE + MoE. See https://nvbugs/6140226.
        target_model_path = f"{llm_models_root()}/Qwen3.5-35B-A3B-FP8"
        dflash_model_path = f"{llm_models_root()}/Qwen3.5-35B-A3B-DFlash"
        if not os.path.exists(target_model_path) or not os.path.exists(
                dflash_model_path):
            pytest.skip("Qwen3.5-35B-A3B FP8 target or DFlash draft model "
                        "directory does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False)
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=8)
        moe_config = fp8_block_scales_moe_config()
        spec_config = DFlashDecodingConfig(max_draft_len=4,
                                           speculative_model=dflash_model_path)

        with LLM(target_model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=1,
                 moe_expert_parallel_size=1,
                 max_seq_len=4096,
                 max_batch_size=8,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=moe_config,
                 speculative_config=spec_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            assert llm.args.speculative_config.decoding_type == 'DFlash'
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)


@pytest.mark.skip_less_device_memory(80000)
@skip_pre_blackwell
class TestQwen3_6_35B_A3B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.6-35B-A3B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.6-35B-A3B-NVFP4"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    GSM8K_MAX_OUTPUT_LEN = 512

    def _run_gsm8k(self, model_path: str, moe_tactic: str,
                   chunked_prefill: bool, mocker: MockerFixture) -> None:
        """Run single-GPU GSM8K on an NVFP4 checkpoint."""
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False)
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=128)
        moe_config = MoeConfig(tactic=moe_tactic)

        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=1,
                 moe_expert_parallel_size=1,
                 max_seq_len=4096,
                 max_batch_size=128,
                 max_num_tokens=512 if chunked_prefill else 8192,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 enable_chunked_prefill=chunked_prefill,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 moe_config=moe_config) as llm:
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @pytest.mark.parametrize("moe_tactic",
                             ["trtllm_gen", "cutedsl.grouped_gemm"])
    def test_nvfp4(self, moe_tactic, mocker):
        # TRTLLM-Gen / CuteDSL NVFP4 MoE backends only support SM100/103 family
        if get_sm_version() not in (100, 103):
            pytest.skip("Qwen3.6-35B-A3B NVFP4 MoE test runs on SM100/103 only")

        self._run_gsm8k(self.MODEL_PATH, moe_tactic, False, mocker)

    @skip_no_sm120
    def test_nvfp4_w4a16(self, mocker):
        self._run_gsm8k(self.MODEL_PATH, "b12x", True, mocker)

    @pytest.mark.parametrize("dflash_attention_backend", ["VANILLA", "TRTLLM"])
    def test_nvfp4_dflash(self, mocker, dflash_attention_backend):
        if get_sm_version() not in (100, 103):
            pytest.skip(
                "Qwen3.6-35B-A3B NVFP4 DFlash test runs on SM100/SM103 only")

        dflash_model_path = f"{llm_models_root()}/Qwen3.6-35B-A3B-DFlash"
        if not os.path.exists(
                self.MODEL_PATH) or not os.path.exists(dflash_model_path):
            pytest.skip("Qwen3.6-35B-A3B NVFP4 target or DFlash draft model "
                        "directory does not exist")

        mocker.patch.dict(os.environ, {"TRTLLM_USE_GDN_REPLAY": "1"})
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.8,
            enable_block_reuse=False,
            dtype="fp8",
            mamba_ssm_cache_dtype="bfloat16",
        )
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=8)
        spec_config = DFlashDecodingConfig(
            max_draft_len=7,
            speculative_model=dflash_model_path,
            attention_backend=dflash_attention_backend)

        with LLM(self.MODEL_PATH,
                 trust_remote_code=True,
                 tensor_parallel_size=1,
                 moe_expert_parallel_size=1,
                 max_seq_len=8192,
                 max_batch_size=8,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=MoeConfig(tactic="trtllm_gen"),
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=spec_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            assert llm.args.speculative_config.decoding_type == 'DFlash'
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @pytest.mark.timeout(3600)
    @skip_no_sm100f
    @pytest.mark.parametrize("mode", ["baseline", "mtp3", "dflash7"])
    def test_gpqa_diamond(
        self,
        mode: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Evaluate sampled reasoning with CUDA graphs and speculative decoding."""
        model_root = Path(llm_models_root())
        model_path = Path(self.MODEL_PATH)
        assert model_path.is_dir(), f"Missing target checkpoint: {model_path}"

        spec_config = None
        if mode == "mtp3":
            spec_config = MTPDecodingConfig(num_nextn_predict_layers=3,
                                            use_rejection_sampling=False)
        elif mode == "dflash7":
            draft_path = model_root / "Qwen3.6-35B-A3B-DFlash"
            assert draft_path.is_dir(
            ), f"Missing DFlash checkpoint: {draft_path}"
            spec_config = DFlashDecodingConfig(
                speculative_model=str(draft_path), max_draft_len=7)

        monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "0")
        max_seq_len = GPQADiamond.MAX_INPUT_LEN + GPQADiamond.MAX_OUTPUT_LEN
        with LLM(
                str(model_path),
                trust_remote_code=True,
                tensor_parallel_size=1,
                moe_expert_parallel_size=1,
                max_batch_size=16,
                max_seq_len=max_seq_len,
                max_num_tokens=8192,
                enable_chunked_prefill=True,
                cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                                  max_batch_size=16),
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    free_gpu_memory_fraction=0.9,
                    dtype="fp8",
                    mamba_ssm_cache_dtype="bfloat16",
                    use_kv_cache_manager_v2=False,
                ),
                moe_config=MoeConfig(backend="TRTLLM"),
                speculative_config=spec_config,
        ) as llm:
            task = GPQADiamond(self.MODEL_NAME)
            # Caller temperature and top_p take precedence over the task's greedy defaults.
            task.EVALUATE_KWARGS = dict(getattr(task, "EVALUATE_KWARGS", {}),
                                        sampling_override=True)
            task.evaluate(
                llm,
                sampling_params=SamplingParams(
                    temperature=1.0,
                    top_p=0.95,
                    seed=0,
                    max_tokens=GPQADiamond.MAX_OUTPUT_LEN,
                    truncate_prompt_tokens=GPQADiamond.MAX_INPUT_LEN,
                ),
                extra_evaluator_kwargs=dict(
                    apply_chat_template=True,
                    chat_template_kwargs=dict(enable_thinking=True),
                ),
            )


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(183000)
@pytest.mark.timeout(14400)
class TestQwen3_5_397B_A17B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.5-397B-A17B"
    GSM8K_MAX_OUTPUT_LEN = 512
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize(
        "tp_size,ep_size,attention_dp,moe_tactic,enable_block_reuse",
        [
            (4, 4, False, "cutedsl.grouped_gemm", False),
            (4, 4, True, "cutedsl.grouped_gemm", False),
            (4, 4, False, "trtllm_gen", False),
            (4, 4, True, "trtllm_gen", False),
            (4, 4, False, "cutedsl.grouped_gemm", True),
        ],
        ids=[
            "tep4_cutedsl",
            "adp4_cutedsl",
            "tep4_trtllm",
            "adp4_trtllm",
            "tep4_block_reuse",
        ],
    )
    def test_nvfp4(self, tp_size, ep_size, attention_dp, moe_tactic,
                   enable_block_reuse, mocker):
        skip_unless_moe_tactic_runs_here(moe_tactic)
        model_path = f"{llm_models_root()}/Qwen3.5-397B-A17B-NVFP4"

        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.9,
                                        enable_block_reuse=enable_block_reuse)
        if enable_block_reuse:
            kv_cache_config.avg_seq_len = 2048
            kv_cache_config.mamba_state_config.periodic_snapshot_interval = 256
        cuda_graph_config = CudaGraphConfig(max_batch_size=256,
                                            enable_padding=True)

        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=tp_size,
                 max_num_tokens=16384,
                 max_batch_size=256,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 enable_attention_dp=attention_dp,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 cuda_graph_config=cuda_graph_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @pytest.mark.skip_less_device(4)
    def test_nvfp4_mtp3_gdn_replay_tep4(self, mocker):
        model_path = f"{llm_models_root()}/Qwen3.5-397B-A17B-NVFP4"
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        replay_env = {"TRTLLM_USE_GDN_REPLAY": "1"}
        mocker.patch.dict(os.environ, replay_env)

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False,
                                        use_kv_cache_manager_v2=True,
                                        dtype="fp8",
                                        mamba_ssm_cache_dtype="bfloat16")
        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=128)
        moe_tactic = "trtllm_gen"
        # The target's tactic does not reach the MTP layer, so it pins it too.
        mtp_config = MTPDecodingConfig(max_draft_len=3, moe_tactic=moe_tactic)

        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=4,
                 pipeline_parallel_size=1,
                 moe_expert_parallel_size=4,
                 max_num_tokens=16384,
                 max_batch_size=128,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 enable_attention_dp=False,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    def _run_nvfp4_4gpus_eplb(self, eplb_config: MoeLoadBalancerConfig,
                              moe_tactic: str, mocker: MockerFixture) -> None:
        skip_unless_moe_tactic_runs_here(moe_tactic)
        model_path = f"{llm_models_root()}/Qwen3.5-397B-A17B-NVFP4"
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        enable_block_reuse=False)
        cuda_graph_config = CudaGraphConfig(max_batch_size=32,
                                            enable_padding=True)
        moe_config = MoeConfig(tactic=moe_tactic, load_balancer=eplb_config)
        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=4,
                 max_num_tokens=16384,
                 max_batch_size=32,
                 moe_expert_parallel_size=4,
                 kv_cache_config=kv_cache_config,
                 moe_config=moe_config,
                 enable_attention_dp=True,
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 cuda_graph_config=cuda_graph_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @pytest.mark.skip_less_device(4)
    @skip_pre_blackwell
    @parametrize_with_ids("moe_tactic", ["cutedsl.grouped_gemm", "trtllm_gen"])
    def test_nvfp4_4gpus_static_eplb(self, moe_tactic, mocker):
        model_path = f"{llm_models_root()}/Qwen3.5-397B-A17B-NVFP4"
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")
        with open(f"{model_path}/config.json") as f:
            model_cfg = json.load(f)
        text_cfg = model_cfg.get("text_config", model_cfg)
        num_experts = text_cfg.get("num_experts", model_cfg.get("num_experts"))
        num_hidden_layers = text_cfg.get("num_hidden_layers",
                                         model_cfg.get("num_hidden_layers"))
        ep_size = 4
        # num_slots must be >= num_experts and divisible by ep_size; add 16
        # redundant expert slots per rank.
        num_slots = num_experts + 16 * ep_size
        # Qwen3.5 places a MoE block in every decoder layer (no dense/mlp-only
        # layers), so assign initial slots for all layers.
        initial_global_assignments = {
            i: [(i + j) % num_experts for j in range(num_slots)]
            for i in range(num_hidden_layers)
        }
        eplb_config = MoeLoadBalancerConfig(
            num_slots=num_slots,
            initial_global_assignments=initial_global_assignments,
            layer_updates_per_iter=0)
        self._run_nvfp4_4gpus_eplb(eplb_config, moe_tactic, mocker)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @parametrize_with_ids("moe_tactic", ["cutedsl.grouped_gemm", "trtllm_gen"])
    def test_nvfp4_4gpus_online_eplb(self, moe_tactic, mocker):
        # Qwen3.5-397B-A17B has 512 routed experts.
        num_experts = 512
        ep_size = 4
        num_slots = num_experts + 16 * ep_size
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)
        self._run_nvfp4_4gpus_eplb(eplb_config, moe_tactic, mocker)


@pytest.mark.timeout(28800)
class TestQwen3_8_2_4T_A95B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.8-2.4T-A95B"
    GSM8K_MAX_OUTPUT_LEN = 512
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        system_prompt=("Use at most three short reasoning sentences, then "
                       "end with `#### NUMBER`. Do not restate the problem."),
        chat_template_kwargs=dict(enable_thinking=True,
                                  reasoning_effort="xhigh"),
    )

    def _run_fp8_block_scales(self, tensor_parallel_size: int,
                              pipeline_parallel_size: int, ep_size: int,
                              attention_dp: bool, moe_tactic: str,
                              max_draft_len: Optional[int],
                              mocker: MockerFixture) -> None:
        model_path = f"{llm_models_root()}/Qwen3.8-2.4T-A95B-FP8"
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        max_batch_size = 4 if attention_dp else 32
        kv_cache_fraction = 0.5 if max_draft_len is not None else 0.75
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=kv_cache_fraction,
            enable_block_reuse=False,
            mamba_ssm_cache_dtype="bfloat16")
        cuda_graph_config = CudaGraphConfig(max_batch_size=max_batch_size,
                                            enable_padding=True)
        if max_draft_len is None:
            mtp_config = None
        else:
            # The target's tactic does not reach the MTP layer, so it pins
            # it too.
            mtp_config = MTPDecodingConfig(max_draft_len=max_draft_len,
                                           moe_tactic=moe_tactic)

        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=tensor_parallel_size,
                 pipeline_parallel_size=pipeline_parallel_size,
                 moe_expert_parallel_size=ep_size,
                 max_seq_len=8192,
                 max_num_tokens=8192,
                 max_batch_size=max_batch_size,
                 enable_attention_dp=attention_dp,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_x86
    @pytest.mark.skip_less_mpi_world_size(16)
    @pytest.mark.skipif(
        get_sm_version() not in (100, 103, 107),
        reason="This test is supported only on SM100, SM103 and SM107")
    def test_fp8_tp16_mtp3_trtllm(self, mocker):
        # The default AUTO uses MNNVL only when all TP ranks share one NVL72 fabric.
        self._run_fp8_block_scales(tensor_parallel_size=16,
                                   pipeline_parallel_size=1,
                                   ep_size=1,
                                   attention_dp=False,
                                   moe_tactic="trtllm_gen",
                                   max_draft_len=3,
                                   mocker=mocker)

    @skip_x86
    @pytest.mark.skip_less_mpi_world_size(16)
    @pytest.mark.skipif(get_sm_version() not in (103, 107),
                        reason="This test is supported only on SM103 and SM107")
    def test_fp8_adp16_deepgemm(self, mocker):
        self._run_fp8_block_scales(tensor_parallel_size=16,
                                   pipeline_parallel_size=1,
                                   ep_size=16,
                                   attention_dp=True,
                                   moe_tactic="deepgemm.grouped_gemm",
                                   max_draft_len=None,
                                   mocker=mocker)

    def _run_nvfp4(self, tensor_parallel_size: int, ep_size: int,
                   attention_dp: bool, moe_tactic: str,
                   max_draft_len: Optional[int], mocker: MockerFixture) -> None:
        model_path = f"{llm_models_root()}/Inferact-Qwen3.8-2.4T-A95B-NVFP4"
        if not os.path.exists(model_path):
            pytest.fail(f"Model directory {model_path} does not exist")

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=False,
                                        mamba_ssm_cache_dtype="bfloat16")
        max_batch_size = 4 if attention_dp else 32
        cuda_graph_config = CudaGraphConfig(max_batch_size=max_batch_size,
                                            enable_padding=True)
        if max_draft_len is None:
            mtp_config = None
        else:
            # The target's tactic does not reach the MTP layer, so it pins
            # it too.
            mtp_config = MTPDecodingConfig(max_draft_len=max_draft_len,
                                           moe_tactic=moe_tactic)

        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=tensor_parallel_size,
                 moe_expert_parallel_size=ep_size,
                 max_seq_len=8192,
                 max_num_tokens=8192,
                 max_batch_size=max_batch_size,
                 enable_attention_dp=attention_dp,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=cuda_graph_config,
                 moe_config=MoeConfig(tactic=moe_tactic),
                 autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                 speculative_config=mtp_config) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_x86
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skipif(get_sm_version() not in (103, 107),
                        reason="This test is supported only on SM103 and SM107")
    def test_nvfp4_tp8_mtp3_trtllm(self, mocker):
        self._run_nvfp4(tensor_parallel_size=8,
                        ep_size=1,
                        attention_dp=False,
                        moe_tactic="trtllm_gen",
                        max_draft_len=3,
                        mocker=mocker)

    @skip_x86
    @pytest.mark.skip_less_mpi_world_size(16)
    @pytest.mark.skipif(get_sm_version() not in (103, 107),
                        reason="This test is supported only on SM103 and SM107")
    def test_nvfp4_adp16_cutedsl(self, mocker):
        self._run_nvfp4(tensor_parallel_size=16,
                        ep_size=16,
                        attention_dp=True,
                        moe_tactic="cutedsl.grouped_gemm",
                        max_draft_len=None,
                        mocker=mocker)


@pytest.mark.timeout(28800)
class TestQwen3_8_Flash_Next(LlmapiAccuracyTestHarness):
    """Qwen3.8-Flash-Next: Gated-DeltaNet + QSA hybrid with MoE, PLE, and MTP3."""

    MODEL_NAME = "Qwen/Qwen3.8-Flash-Next"
    MAX_NUM_TOKENS = 8192
    MAX_BATCH_SIZE = 16
    GSM8K_MAX_OUTPUT_LEN = 512
    GSM8K_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        system_prompt=("Use at most three short reasoning sentences, then "
                       "end with `#### NUMBER`. Do not restate the problem."),
        chat_template_kwargs=dict(enable_thinking=True,
                                  reasoning_effort="xhigh"),
    )

    MMLU_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        system_prompt=("Answer with a single letter: A, B, C, or D. "
                       "Output only that letter and nothing else."),
        chat_template_kwargs=dict(enable_thinking=False),
    )

    def _build_llm(
        self,
        model_path: str,
        tensor_parallel_size: int,
        moe_backend: str,
        max_draft_len: Optional[int],
        check_acceptance_length: bool,
        moe_expert_parallel_size: int = 1,
        enable_attention_dp: bool = False,
        cover_guided_decoding: bool = False,
        enable_block_reuse: bool = False,
        sparse_attention_config: Optional[QSASparseAttentionConfig] = None,
        kv_cache_dtype: str = "auto",
        enable_nvmmh: bool = False,
    ) -> LLM:
        """Construct the engine shared by both evaluation tasks.

        Leaving `sparse_attention_config` unset keeps the model default, which
        is QSA with every indexer knob at its default.
        """
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        enable_block_reuse=enable_block_reuse,
                                        dtype=kv_cache_dtype,
                                        mamba_ssm_cache_dtype="bfloat16")
        if enable_block_reuse:
            # Attention pages alone cannot restore GDN or PLE state, so the
            # runtime turns reuse back off without a snapshot policy.
            kv_cache_config.mamba_state_config.periodic_snapshot_interval = 256
        cuda_graph_config = CudaGraphConfig(max_batch_size=self.MAX_BATCH_SIZE,
                                            enable_padding=True)
        mtp_config = (None if max_draft_len is None else MTPDecodingConfig(
            max_draft_len=max_draft_len))
        stats_args = (dict(max_stats_len=-1, enable_iter_perf_stats=True)
                      if check_acceptance_length else {})
        guided_decoding_args = ({
            "guided_decoding_backend": "xgrammar"
        } if cover_guided_decoding else {})
        sparse_args = ({} if sparse_attention_config is None else {
            "sparse_attention_config": sparse_attention_config
        })
        return LLM(
            model_path,
            trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size,
            moe_expert_parallel_size=moe_expert_parallel_size,
            enable_attention_dp=enable_attention_dp,
            max_num_tokens=self.MAX_NUM_TOKENS,
            enable_chunked_prefill=True,
            max_batch_size=self.MAX_BATCH_SIZE,
            kv_cache_config=kv_cache_config,
            cuda_graph_config=cuda_graph_config,
            # Stays on backend literals: on SM103 the default
            # modeling_v2 routes the NVFP4 checkpoint to the
            # Qwen3.8-Flash-Next target, which honors no tactic, so a
            # tactic would build the built-in model instead.
            moe_config=MoeConfig(backend=moe_backend),
            autotuner_nvmmh_config=(AutoTunerNvMMHConfig()
                                    if enable_nvmmh else None),
            speculative_config=mtp_config,
            **sparse_args,
            **stats_args,
            **guided_decoding_args)

    def _run_evals(
            self,
            model_path: str,
            tensor_parallel_size: int,
            moe_backend: str,
            max_draft_len: Optional[int],
            expected_quant_algo: Optional[QuantAlgo],
            monkeypatch: pytest.MonkeyPatch,
            mocker,
            moe_expert_parallel_size: int = 1,
            enable_attention_dp: bool = False,
            cover_guided_decoding: bool = False,
            enable_block_reuse: bool = False,
            sparse_attention_config: Optional[QSASparseAttentionConfig] = None,
            acceptance_length_key: Optional[str] = None,
            kv_cache_dtype: str = "auto",
            ple_host_offload: bool = True,
            enable_nvmmh: bool = False) -> None:
        if not os.path.exists(model_path):
            pytest.skip(f"Model directory {model_path} does not exist")

        monkeypatch.setenv("TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD",
                           "1" if ple_host_offload else "0")

        # A case opts into the acceptance-length guard by naming its own entry
        # in references/acceptance_length.yaml.
        check_acceptance_length = acceptance_length_key is not None
        with self._build_llm(model_path,
                             tensor_parallel_size,
                             moe_backend,
                             max_draft_len,
                             check_acceptance_length,
                             moe_expert_parallel_size=moe_expert_parallel_size,
                             enable_attention_dp=enable_attention_dp,
                             cover_guided_decoding=cover_guided_decoding,
                             enable_block_reuse=enable_block_reuse,
                             sparse_attention_config=sparse_attention_config,
                             kv_cache_dtype=kv_cache_dtype,
                             enable_nvmmh=enable_nvmmh) as llm:
            assert llm.args.quant_config.quant_algo == expected_quant_algo
            if cover_guided_decoding:
                assert_guided_decoding_regex(llm)
            mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN",
                                self.GSM8K_MAX_OUTPUT_LEN)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.GSM8K_EVALUATOR_KWARGS)
            if check_acceptance_length:
                assert_acceptance_length_for_llm(
                    f"TestQwen3_8_Flash_Next::{acceptance_length_key}",
                    llm,
                )
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.MMLU_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(100000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_bf16_tep4_cutlass(self, monkeypatch: pytest.MonkeyPatch,
                               mocker) -> None:
        """BF16 TEP4, no MTP, PLE offloaded to pinned host memory."""
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next",
                        tensor_parallel_size=4,
                        moe_backend="CUTLASS",
                        max_draft_len=None,
                        expected_quant_algo=None,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        cover_guided_decoding=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(82000)
    @pytest.mark.skip_less_host_memory(98304)
    def test_fp8_adp4_mtp3_trtllm_ple_offload(self,
                                              monkeypatch: pytest.MonkeyPatch,
                                              mocker) -> None:
        """Block-FP8 on four GPUs with attention DP, MTP3 and PLE offload."""
        self._run_evals(
            f"{llm_models_root()}/Qwen3.8-Flash-Next-FP8",
            tensor_parallel_size=4,
            moe_backend="TRTLLM",
            max_draft_len=3,
            expected_quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
            monkeypatch=monkeypatch,
            mocker=mocker,
            moe_expert_parallel_size=4,
            enable_attention_dp=True,
            acceptance_length_key="test_fp8_adp4_mtp3_trtllm_ple_offload")

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(82000)
    @pytest.mark.skip_less_host_memory(98304)
    def test_fp8_adp4_mtp3_prefix_cache(self, monkeypatch: pytest.MonkeyPatch,
                                        mocker) -> None:
        """test_fp8_adp4_mtp3_trtllm_ple_offload with block reuse enabled.

        A reused prefix restores the Gated DeltaNet and PLE state from a
        recurrent-state snapshot instead of recomputing it, so accuracy holds
        only if the snapshot carries every role in the recurrent page.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-FP8",
                        tensor_parallel_size=4,
                        moe_backend="TRTLLM",
                        max_draft_len=3,
                        expected_quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        enable_attention_dp=True,
                        enable_block_reuse=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(70000)
    def test_nvfp4_adp4_mtp3_trtllm(self, monkeypatch: pytest.MonkeyPatch,
                                    mocker) -> None:
        """NVFP4 on four GPUs with attention DP, MTP3 and the PLE table on GPU.

        Blackwell-only, so the GVR Top-K prerequisites hold. This is the case
        that keeps both indexer options under accuracy guard: the heuristic
        Top-K, and the draft loop reusing one selection.

        The checkpoint stores the PLE n-gram table as scaled FP8. Under
        attention DP each rank owns a row slice of it and masks the rows it
        does not own before the reduce-scatter, while the rows are still FP8.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=4,
                        moe_backend="TRTLLM",
                        max_draft_len=3,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        enable_attention_dp=True,
                        sparse_attention_config=QSASparseAttentionConfig(
                            enable_heuristic_topk=True,
                            index_share_for_mtp_iteration=True),
                        acceptance_length_key="test_nvfp4_adp4_mtp3_trtllm",
                        ple_host_offload=False,
                        enable_nvmmh=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(70000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_nvfp4_adp4_cutlass_ple_offload(self,
                                            monkeypatch: pytest.MonkeyPatch,
                                            mocker) -> None:
        """NVFP4 with attention DP4, expert EP4, and PLE host offload."""
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=4,
                        moe_backend="CUTLASS",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        enable_attention_dp=True,
                        enable_nvmmh=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(100000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_nvfp4_1gpu_cutedsl_ple_offload(self,
                                            monkeypatch: pytest.MonkeyPatch,
                                            mocker) -> None:
        """NVFP4 on one GPU without MTP and the PLE table offloaded to host.

        CuteDSL serves NVFP4 but not the FP8 block scales of the MTP layer's
        experts, so this checkpoint only fits the backend without MTP.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=1,
                        moe_backend="CUTEDSL",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        enable_nvmmh=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(2)
    @pytest.mark.skip_less_device_memory(100000)
    @pytest.mark.skip_less_host_memory(98304)
    def test_nvfp4_tp2_cutedsl(self, monkeypatch: pytest.MonkeyPatch,
                               mocker) -> None:
        """CuteDSL cannot serve the MTP layer's FP8 experts, so run without MTP."""
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=2,
                        moe_backend="CUTEDSL",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=2,
                        ple_host_offload=False)

    @skip_pre_hopper
    @pytest.mark.skip_less_mpi_world_size(2)
    @pytest.mark.skip_less_device_memory(100000)
    @pytest.mark.skip_less_host_memory(98304)
    def test_fp8_tp2_cutlass(self, monkeypatch: pytest.MonkeyPatch,
                             mocker) -> None:
        """MTP at TP2 fails in the FP8 block-scale GEMM (K=320), so run without MTP."""
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-FP8",
                        tensor_parallel_size=2,
                        moe_backend="CUTLASS",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=2,
                        ple_host_offload=False)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(70000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_nvfp4_adp4_megamoe_cutedsl_ple_offload(
            self, monkeypatch: pytest.MonkeyPatch, mocker) -> None:
        """NVFP4 on four GPUs with attention DP on the fused-comm MegaMoE kernel.

        MegaMoE-CuteDSL serves NVFP4 only, so the MTP layer's FP8 block-scale
        experts keep this checkpoint on the no-MTP configuration.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=4,
                        moe_backend="MEGAMOE_CUTEDSL",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        enable_attention_dp=True,
                        enable_nvmmh=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(70000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_nvfp4_tep4_fp8kv_trtllm_ple_offload(
            self, monkeypatch: pytest.MonkeyPatch, mocker) -> None:
        """NVFP4 with TEP4 and an FP8 KV cache.

        Each rank holds one KV head, so an FP8 K/V page is the size of a QSA
        index-K page.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=4,
                        moe_backend="TRTLLM",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        kv_cache_dtype="fp8",
                        enable_nvmmh=True)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(70000)
    @pytest.mark.skip_less_host_memory(131072)
    def test_nvfp4_adp4_nvfp4kv_trtllm_ple_offload(
            self, monkeypatch: pytest.MonkeyPatch, mocker) -> None:
        """NVFP4 on four GPUs with attention DP and an NVFP4 KV cache.

        Each rank holds both KV heads, so an NVFP4 K/V page is the size of a
        QSA index-K page. QSA attention runs on the regular backend for an
        NVFP4 KV cache.
        """
        self._run_evals(f"{llm_models_root()}/Qwen3.8-Flash-Next-NVFP4",
                        tensor_parallel_size=4,
                        moe_backend="TRTLLM",
                        max_draft_len=None,
                        expected_quant_algo=QuantAlgo.MIXED_PRECISION,
                        monkeypatch=monkeypatch,
                        mocker=mocker,
                        moe_expert_parallel_size=4,
                        enable_attention_dp=True,
                        kv_cache_dtype="nvfp4",
                        enable_nvmmh=True)


@pytest.mark.skip_less_device_memory(80000)
class TestQwen3_8_27B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Qwen/Qwen3.8-27B"
    MODEL_PATH = f"{llm_models_root()}/Qwen3.8-27B"
    DFLASH2_MODEL_PATH = f"{llm_models_root()}/Qwen3.8-27B-DFlash2"
    EXTRA_EVALUATOR_KWARGS = dict(
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        chat_template_kwargs=dict(enable_thinking=False),
    )

    @skip_pre_hopper
    @pytest.mark.parametrize("dflash_attention_backend", ["VANILLA"])
    def test_dflash2(self, dflash_attention_backend):
        """DFlash 2 drafter (incoai/Qwen3.8-27B-DFlash2) on its bf16 target.

        Runs the DFlash 2 additions end to end: the per-sublayer block
        convolutions, the non-causal symmetric sliding window, and the
        candidate selector's path through the block. Acceptance length is
        gated alongside GSM8K, since a drafter that silently degrades to
        plain DFlash still passes the accuracy check. The drafter is trained
        on chat generations, so the harness applies the chat template with
        thinking off, like the other Qwen3.5-family DFlash tests.
        max_draft_len=7 matches the checkpoint's block_size=8.
        """
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        enable_block_reuse=False)
        spec_config = DFlashDecodingConfig(
            max_draft_len=7,
            speculative_model=self.DFLASH2_MODEL_PATH,
            attention_backend=dflash_attention_backend)

        with LLM(self.MODEL_PATH,
                 trust_remote_code=True,
                 max_seq_len=4096,
                 max_batch_size=8,
                 enable_chunked_prefill=True,
                 max_num_tokens=512,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                                   max_batch_size=8),
                 speculative_config=spec_config,
                 max_stats_len=-1,
                 enable_iter_perf_stats=True) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            assert_acceptance_length_for_llm("TestQwen3_8_27B::test_dflash2",
                                             llm)

    def _evaluate_gsm8k(self, model_path, tensor_parallel_size=1):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.7,
                                        enable_block_reuse=False)
        with LLM(model_path,
                 trust_remote_code=True,
                 tensor_parallel_size=tensor_parallel_size,
                 max_batch_size=32,
                 enable_chunked_prefill=True,
                 kv_cache_config=kv_cache_config,
                 cuda_graph_config=CudaGraphConfig(enable_padding=True,
                                                   max_batch_size=32)) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    def test_nvfp4(self):
        self._evaluate_gsm8k(f"{llm_models_root()}/Qwen3.8-27B-NVFP4")

    @pytest.mark.skip_less_mpi_world_size(2)
    def test_auto_dtype_2gpus(self):
        self._evaluate_gsm8k(self.MODEL_PATH, tensor_parallel_size=2)


class TestSeedOss_36B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "ByteDance-Seed/Seed-OSS-36B-Instruct"
    MODEL_PATH = f"{llm_models_root()}/Seed-OSS/Seed-OSS-36B-Instruct"

    gsm8k_sampling_params = SamplingParams(temperature=1.1,
                                           top_p=0.95,
                                           max_tokens=16384)

    @skip_pre_hopper
    @pytest.mark.timeout(14400)
    @pytest.mark.skip_less_device_memory(140000)
    def test_auto_dtype(self):
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        use_kv_cache_manager_v2=True)
        chat_template_kwargs = dict(thinking_budget=-1)

        with LLM(self.MODEL_PATH, kv_cache_config=kv_cache_config) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          sampling_params=self.gsm8k_sampling_params,
                          extra_evaluator_kwargs=dict(
                              apply_chat_template=True,
                              chat_template_kwargs=chat_template_kwargs))


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(183000)
@pytest.mark.timeout(28800)
class TestDeepSeekR1LongBenchV2(LlmapiAccuracyTestHarness):
    MODEL_NAME = "DeepSeek-R1-0528"

    @pytest.mark.skip_less_mpi_world_size(8)
    def test_fp8_8gpus(self):
        model_dir = f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-0528"
        if not os.path.exists(model_dir):
            pytest.skip(f"Model directory {model_dir} does not exist")

        # Configure model settings
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=True,
                                        enable_partial_reuse=False,
                                        dtype="fp8")

        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=32)

        mtp_config = MTPDecodingConfig(max_draft_len=3,
                                       moe_tactic=fp8_block_scales_moe_tactic())

        moe_config = fp8_block_scales_moe_config(max_num_tokens=32000)

        pytorch_config = dict(cuda_graph_config=cuda_graph_config,
                              kv_cache_config=kv_cache_config,
                              speculative_config=mtp_config,
                              moe_config=moe_config,
                              enable_chunked_prefill=True,
                              enable_autotuner=True)

        # Create LLM instance and evaluate
        with LLM(model_dir,
                 tensor_parallel_size=8,
                 moe_expert_parallel_size=8,
                 max_num_tokens=32000,
                 max_batch_size=32,
                 **pytorch_config) as llm:

            task = LongBenchV2(self.MODEL_NAME)

            sampling_params = SamplingParams(
                max_tokens=32000,
                truncate_prompt_tokens=128000,
            )

            task.evaluate(llm, sampling_params=sampling_params)

    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.private_mpi_session
    def test_nvfp4_4gpus(self):
        model_dir = f"{llm_models_root()}/DeepSeek-R1/DeepSeek-R1-0528-FP4"
        if not os.path.exists(model_dir):
            pytest.skip(f"Model directory {model_dir} does not exist")

        # Configure model settings (no MOE config for FP4 version)
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.8,
                                        enable_block_reuse=True,
                                        enable_partial_reuse=False,
                                        dtype="fp8")

        cuda_graph_config = CudaGraphConfig(enable_padding=True,
                                            max_batch_size=32)

        mtp_config = MTPDecodingConfig(max_draft_len=3)

        pytorch_config = dict(cuda_graph_config=cuda_graph_config,
                              kv_cache_config=kv_cache_config,
                              speculative_config=mtp_config,
                              enable_chunked_prefill=True,
                              enable_autotuner=True)

        # Create LLM instance and evaluate
        with LLM(model_dir,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 max_num_tokens=32000,
                 max_batch_size=32,
                 **pytorch_config) as llm:

            assert llm.args.quant_config.quant_algo == QuantAlgo.NVFP4

            task = LongBenchV2(self.MODEL_NAME)

            sampling_params = SamplingParams(
                max_tokens=32000,
                truncate_prompt_tokens=128000,
            )

            task.evaluate(llm, sampling_params=sampling_params)


class TestMistralLarge3_675B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "mistral/Mistral-Large-3-675B"

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.skip_less_device_memory(183000)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler,moe_tactic,eagle3",
        [
            (4, 1, 4, False, True, True, "trtllm_gen", False),
            (4, 1, 4, False, True, True, "trtllm_gen", True),
        ],
        ids=[
            "latency_moe_trtllm",
            "latency_moe_trtllm_eagle",
        ],
    )
    def test_nvfp4_4gpus(self, tp_size, pp_size, ep_size, attention_dp,
                         cuda_graph, overlap_scheduler, moe_tactic, eagle3):

        skip_unless_moe_tactic_runs_here(moe_tactic)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=not eagle3)
        spec_config = None
        if eagle3:
            spec_config = Eagle3DecodingConfig(
                max_draft_len=2,
                speculative_model=
                f"{llm_models_root()}/Mistral-Large-3-675B/Mistral-Large-3-675B-Instruct-2512-Eagle/",
                eagle3_model_arch="mistral_large3")
        with LLM(
                f"{llm_models_root()}/Mistral-Large-3-675B/Mistral-Large-3-675B-Instruct-2512-NVFP4/",
                checkpoint_format="mistral_large_3",
                disable_mm_encoder=True,
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                kv_cache_config=kv_cache_config,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                speculative_config=spec_config) as llm:

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skip_less_device_memory(183000)
    @pytest.mark.parametrize(
        "tp_size,pp_size,ep_size,attention_dp,cuda_graph,overlap_scheduler,moe_tactic,eagle3",
        [
            (8, 1, 8, False, True, True, "deepgemm.grouped_gemm", False),
        ],
        ids=[
            "latency_moe_deepgemm",
        ],
    )
    def test_fp8(self, tp_size, pp_size, ep_size, attention_dp, cuda_graph,
                 overlap_scheduler, moe_tactic, eagle3):

        skip_unless_moe_tactic_runs_here(moe_tactic)

        pytorch_config = dict(
            disable_overlap_scheduler=not overlap_scheduler,
            cuda_graph_config=CudaGraphConfig() if cuda_graph else None,
            moe_config=MoeConfig(tactic=moe_tactic))

        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=not eagle3)
        spec_config = None
        if eagle3:
            spec_config = Eagle3DecodingConfig(
                max_draft_len=2,
                speculative_model=
                f"{llm_models_root()}/Mistral-Large-3-675B/Mistral-Large-3-675B-Instruct-2512-Eagle/",
                eagle3_model_arch="mistral_large3")
        with LLM(
                f"{llm_models_root()}/Mistral-Large-3-675B/Mistral-Large-3-675B-Instruct-2512/",
                checkpoint_format="mistral_large_3",
                disable_mm_encoder=True,
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                moe_expert_parallel_size=ep_size,
                **pytorch_config,
                enable_attention_dp=attention_dp,
                kv_cache_config=kv_cache_config,
                speculative_config=spec_config) as llm:

            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)


class TestNemotronV3Nano(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-3-Nano"
    # Test with no thinking to save time.
    EXTRA_EVALUATOR_KWARGS = dict(chat_template_kwargs=dict(
        enable_thinking=False))

    @pytest.mark.skip_less_device_memory(80000)
    def test_auto_dtype(self):
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float32",
                ),
                max_batch_size=8 if get_sm_version() == 121 else 32,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @pytest.mark.skip_less_device_memory(40000)
    def test_fp8(self):
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float32",
                ),
                max_batch_size=32,
                guided_decoding_backend="xgrammar",
        ) as llm:
            assert_guided_decoding_regex(llm)
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device_memory(40000)
    def test_nvfp4(self):
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                ),
                max_batch_size=32,
                moe_config=MoeConfig(backend="CUTLASS"),
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_ada
    @skip_post_hopper
    @pytest.mark.skip_less_device_memory(45000)
    @parametrize_with_ids("tp_size", [
        1,
        pytest.param(2, marks=pytest.mark.skip_less_mpi_world_size(2)),
        pytest.param(4, marks=pytest.mark.skip_less_mpi_world_size(4)),
        pytest.param(8, marks=pytest.mark.skip_less_mpi_world_size(8)),
    ])
    def test_nvfp4_marlin_multi_gpus(self, tp_size):
        ep_size = tp_size
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                ),
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                max_batch_size=32,
                moe_config=MoeConfig(tactic="marlin"),
                nvfp4_gemm_config={"allowed_backends": ["marlin"]},
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)


class TestNemotronV3Nano4B(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-3-Nano-4B"
    EXTRA_EVALUATOR_KWARGS = dict(chat_template_kwargs=dict(
        enable_thinking=False))

    def _evaluate(self, model_dir):
        with LLM(
                model_dir,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float32",
                ),
                max_batch_size=32,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    def test_auto_dtype(self):
        self._evaluate(f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-4B-BF16")

    @skip_pre_hopper
    def test_fp8(self):
        self._evaluate(f"{llm_models_root()}/NVIDIA-Nemotron-3-Nano-4B-FP8")


class TestNemotronV3Super(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-Super-V3"
    # No thinking mode for now.
    EXTRA_EVALUATOR_KWARGS = dict(chat_template_kwargs=dict(
        enable_thinking=False))

    def _run_nvfp4_4gpus_eplb(self, moe_tactic: str,
                              eplb_config: MoeLoadBalancerConfig,
                              model_path: str) -> None:
        # The cutlass case covers the other GPUs.
        skip_unless_moe_tactic_runs_here(moe_tactic)
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            mamba_ssm_cache_dtype="float16",
            free_gpu_memory_fraction=0.5,
        )
        max_batch_size = 32
        cuda_graph_config = CudaGraphConfig(max_batch_size=max_batch_size,
                                            enable_padding=True)
        moe_config = MoeConfig(tactic=moe_tactic, load_balancer=eplb_config)
        pytorch_config = dict(cuda_graph_config=cuda_graph_config,
                              moe_config=moe_config)
        with LLM(
                model_path,
                kv_cache_config=kv_cache_config,
                max_batch_size=max_batch_size,
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                enable_attention_dp=True,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                **pytorch_config,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.skip_less_device_memory(80000)
    @parametrize_with_ids("moe_tactic",
                          ["trtllm_gen", "cutlass", "cutedsl.grouped_gemm"])
    def test_nvfp4_4gpus_static_eplb(self, moe_tactic):
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
        with open(f"{model_path}/config.json") as f:
            model_cfg = json.load(f)
        num_experts = model_cfg["n_routed_experts"]
        # num_slots should be larger than or equal to num_experts and should be divisible by parallel_size.
        # Assign extra 16 expert slots per rank.
        extra_num_slots = 16 * 4
        num_slots = num_experts + extra_num_slots
        hybrid_pattern = model_cfg["hybrid_override_pattern"]
        moe_layer_indices = [
            i for i, ch in enumerate(hybrid_pattern) if ch == 'E'
        ]
        initial_global_assignments = {}
        for i in moe_layer_indices:
            initial_global_assignments[i] = [(i + j) % num_experts
                                             for j in range(num_slots)]
        eplb_config = MoeLoadBalancerConfig(
            num_slots=num_slots,
            initial_global_assignments=initial_global_assignments,
            layer_updates_per_iter=0)
        self._run_nvfp4_4gpus_eplb(moe_tactic, eplb_config, model_path)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @parametrize_with_ids("moe_tactic",
                          ["trtllm_gen", "cutlass", "cutedsl.grouped_gemm"])
    def test_nvfp4_4gpus_online_eplb(self, moe_tactic):
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
        num_experts = 512  # 512 experts per token for Nemotron V3 Super.
        # num_slots should be larger than or equal to num_experts and should be divisible by parallel_size.
        # Assign extra 16 expert slots per rank.
        extra_num_slots = 16 * 4
        num_slots = num_experts + extra_num_slots
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)
        self._run_nvfp4_4gpus_eplb(moe_tactic, eplb_config, model_path)

    @skip_pre_hopper
    @skip_post_hopper
    @pytest.mark.skip_less_device_memory(80000)
    @pytest.mark.skip_less_mpi_world_size(8)
    @parametrize_with_ids("tp_size",
                          [2, 4, 8])  # starting from TP=2 to avoid OOM
    def test_nvfp4_marlin_multi_gpus(self, tp_size):
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
        kv_cache_config = KvCacheConfig(enable_block_reuse=False)
        ep_size = tp_size
        with LLM(model_path,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 moe_config=MoeConfig(tactic="marlin"),
                 kv_cache_config=kv_cache_config,
                 max_batch_size=16,
                 nvfp4_gemm_config={"allowed_backends": ["marlin"]}) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @skip_post_hopper
    @pytest.mark.skip_less_device_memory(80000)
    @pytest.mark.skip_less_mpi_world_size(4)
    @parametrize_with_ids("mtp_nextn", [3])
    def test_nvfp4_marlin_adp_4gpus(self, mtp_nextn):
        """Accuracy guard for MARLIN under attention DP + EP with MTP.

        The NVFP4 checkpoint is MIXED_PRECISION with deliberately-unquantized
        MTP draft layers, so this also guards the per-layer
        MARLIN -> Cutlass degradation in ``moe_resolution.resolve_moe_impl``
        while the main-model expert layers stay on MARLIN. Attention DP exercises the
        external-comm dispatch path with scheduler-precomputed routing.
        """
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
        mtp_config = MTPDecodingConfig(num_nextn_predict_layers=mtp_nextn)
        with LLM(model_path,
                 tensor_parallel_size=4,
                 moe_expert_parallel_size=4,
                 enable_attention_dp=True,
                 moe_config=MoeConfig(backend="MARLIN"),
                 kv_cache_config=KvCacheConfig(
                     enable_block_reuse=False,
                     mamba_ssm_cache_dtype="float16",
                     free_gpu_memory_fraction=0.8,
                 ),
                 max_batch_size=32,
                 cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                   enable_padding=True),
                 speculative_config=mtp_config,
                 nvfp4_gemm_config={"allowed_backends": ["marlin"]}) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.skip_less_device_memory(40000)
    @pytest.mark.parametrize(
        "attention_dp",
        [
            False,
            True,
        ],
        ids=[
            "attention_dp_off",
            "attention_dp_on",
        ],
    )
    def test_fp8_4gpus(self, attention_dp):
        self._run_fp8(tp_size=4, attention_dp=attention_dp)

    @skip_pre_hopper
    @pytest.mark.skip_less_mpi_world_size(2)
    @pytest.mark.skip_less_device_memory(80000)
    def test_fp8_2gpus(self):
        # CUDA graphs with the overlap scheduler hang across two DGX Spark nodes.
        self._run_fp8(tp_size=2, attention_dp=False, overlap_scheduler=False)

    def _run_fp8(self, tp_size, attention_dp, overlap_scheduler=True):
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-FP8",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                    free_gpu_memory_fraction=0.5,
                    use_kv_cache_manager_v2=True,
                ),
                max_batch_size=32,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=tp_size,
                enable_attention_dp=attention_dp,
                cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                  enable_padding=True),
                disable_overlap_scheduler=not overlap_scheduler,
                moe_config=MoeConfig(tactic="cutlass"),
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.parametrize(
        "tp_size, ep_size, periodic_snapshot_interval, attention_dp, use_mtp",
        [
            pytest.param(1, 1, 256, False, False, id="TP1"),
            pytest.param(4,
                         1,
                         256,
                         False,
                         True,
                         id="TP4_MTP",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         4,
                         256,
                         False,
                         False,
                         id="TEP4",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         4,
                         256,
                         True,
                         False,
                         id="DEP4_MTP_OFF",
                         marks=pytest.mark.skip_less_device(4)),
            pytest.param(4,
                         4,
                         512,
                         True,
                         True,
                         id="DEP4_MTP_ON",
                         marks=pytest.mark.skip_less_device(4)),
        ],
    )
    def test_nvfp4_4gpus_block_reuse(self, tp_size, ep_size,
                                     periodic_snapshot_interval, attention_dp,
                                     use_mtp):
        moe_tactic = sm100f_moe_tactic_or_cutlass("trtllm_gen")
        # The target's tactic does not reach the MTP layers. Their BF16
        # experts, 2688 wide, meet TRTLLM-Gen's 128-element alignment only
        # when MoE TP leaves them whole, so TP4_MTP (672 per rank) runs them
        # on CUTLASS.
        mtp_config = MTPDecodingConfig(
            num_nextn_predict_layers=3,
            moe_tactic=moe_tactic if tp_size == ep_size else "cutlass")
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=True,
                    avg_seq_len=2048,
                    mamba_ssm_cache_dtype="float16",
                    mamba_state_config=MambaStateConfig(
                        periodic_snapshot_interval=periodic_snapshot_interval),
                    free_gpu_memory_fraction=0.7,
                ),
                max_batch_size=32,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                pipeline_parallel_size=1,
                enable_attention_dp=attention_dp,
                cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic=moe_tactic),
                speculative_config=mtp_config if use_mtp else None,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                max_stats_len=-1,
                enable_iter_perf_stats=True,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            if use_mtp:
                acceptance_length = compute_acceptance_length(llm)
                print("[AL] test_nvfp4_4gpus_block_reuse "
                      f"acceptance_length = {acceptance_length:.3f}")
                assert_acceptance_length(
                    "TestNemotronV3Super::test_nvfp4_4gpus_block_reuse",
                    acceptance_length,
                )

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.parametrize(
        "tp_size, ep_size, pp_size, attention_dp",
        [
            (4, 1, 2, False),
            (4, 4, 2, False),
            (8, 1, 1, False),
            (8, 8, 1, False),
            (8, 1, 1, True),
        ],
        ids=["TP4_PP2", "TEP4_PP2", "TP8_PP1", "TEP8_PP1", "TP8_PP1_ADP"],
    )
    def test_nvfp4_parallelism(self, tp_size, ep_size, pp_size, attention_dp):
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                    free_gpu_memory_fraction=0.8,
                ),
                max_batch_size=32,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                pipeline_parallel_size=pp_size,
                enable_attention_dp=attention_dp,
                cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(
                    tactic=sm100f_moe_tactic_or_cutlass("trtllm_gen")),
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    def test_nvfp4_8gpus_mtp(self):
        # Test MTP (Multi-Token Prediction) accuracy with nvfp4-fp8kv model.
        # This test uses MTP with max_draft_len=3 and one_model mode.
        mtp_config = MTPDecodingConfig(max_draft_len=3, moe_tactic="cutlass")
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
        with LLM(
                model_path,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=True,
                    avg_seq_len=2048,
                    mamba_ssm_cache_dtype="float16",
                    mamba_state_config=MambaStateConfig(
                        periodic_snapshot_interval=256),
                    free_gpu_memory_fraction=0.5,
                ),
                max_batch_size=32,
                tensor_parallel_size=8,
                moe_expert_parallel_size=8,
                pipeline_parallel_size=1,
                enable_attention_dp=False,
                cuda_graph_config=CudaGraphConfig(max_batch_size=32,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic="cutlass"),
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                speculative_config=mtp_config,
        ) as llm:
            assert isinstance(llm.args.speculative_config, MTPDecodingConfig)
            assert llm.args.speculative_config.max_draft_len == 3
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(80000)
    def test_nvfp4_4gpu_mtp_ar(self):
        max_draft_len = 7
        mtp_config = MTPDecodingConfig(max_draft_len=max_draft_len,
                                       moe_tactic="cutlass")
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"

        llm_common_config = dict(
            model=model_path,
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                mamba_ssm_cache_dtype="float16",
                free_gpu_memory_fraction=0.5,
            ),
            max_batch_size=64,
            enable_attention_dp=True,
            cuda_graph_config=CudaGraphConfig(max_batch_size=64,
                                              enable_padding=True),
            disable_overlap_scheduler=False,
            moe_config=MoeConfig(tactic="cutlass"),
            autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
        )

        with LLM(**llm_common_config,
                 speculative_config=mtp_config) as llm_spec:
            raw_prompts = [
                "The capital of France is",
                "The president of the United States is",
                "The future of AI is",
            ]
            prompts = [
                llm_spec.tokenizer.apply_chat_template(
                    [{
                        "role": "user",
                        "content": p
                    }],
                    tokenize=False,
                    add_generation_prompt=True,
                ) for p in raw_prompts
            ]
            tok_ids = [llm_spec.tokenizer.encode(p) for p in prompts]

            sampling_params = SamplingParams(max_tokens=128, temperature=0)

            for i in range(len(tok_ids)):
                num_tokens = 0
                num_drafted = 0
                num_accepted = 0
                for output in llm_spec.generate_async(tok_ids[i],
                                                      sampling_params,
                                                      streaming=True):
                    new_tokens = output.outputs[0].token_ids
                    num_drafted += max_draft_len
                    num_accepted += len(new_tokens) - num_tokens - 1
                    num_tokens = len(new_tokens)

                accept_rate = num_accepted / num_drafted
                assert accept_rate > 0.2, \
                    f"Acceptance rate too low for prompt {i}: {accept_rate:.2f}"

    @skip_pre_blackwell
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(80000)
    def test_nvfp4_4gpu_mtp_ar_custom_op(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_MAMBA2_MTP_USE_CUSTOM_OP", "1")
        max_draft_len = 7
        mtp_config = MTPDecodingConfig(num_nextn_predict_layers=max_draft_len,
                                       moe_tactic="cutlass")
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"

        llm_common_config = dict(
            model=model_path,
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                mamba_ssm_cache_dtype="float16",
                free_gpu_memory_fraction=0.5,
            ),
            max_batch_size=4,
            enable_attention_dp=True,
            cuda_graph_config=CudaGraphConfig(max_batch_size=4,
                                              enable_padding=True),
            disable_overlap_scheduler=False,
            moe_config=MoeConfig(tactic="cutlass"),
            autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
        )

        with LLM(**llm_common_config,
                 speculative_config=mtp_config) as llm_spec:
            raw_prompts = [
                "The capital of France is",
                "The president of the United States is",
                "The future of AI is",
            ]
            prompts = [
                llm_spec.tokenizer.apply_chat_template(
                    [{
                        "role": "user",
                        "content": p
                    }],
                    tokenize=False,
                    add_generation_prompt=True,
                ) for p in raw_prompts
            ]
            tok_ids = [llm_spec.tokenizer.encode(p) for p in prompts]

            sampling_params = SamplingParams(max_tokens=128, temperature=0)

            for i in range(len(tok_ids)):
                num_tokens = 0
                num_drafted = 0
                num_accepted = 0
                for output in llm_spec.generate_async(tok_ids[i],
                                                      sampling_params,
                                                      streaming=True):
                    new_tokens = output.outputs[0].token_ids
                    num_drafted += max_draft_len
                    num_accepted += len(new_tokens) - num_tokens - 1
                    num_tokens = len(new_tokens)

                accept_rate = num_accepted / num_drafted
                assert accept_rate > 0.2, \
                    f"Acceptance rate too low for prompt {i}: {accept_rate:.2f}"


# Reading this 352 GB checkpoint cold over a slow model-store link takes most of
# an hour before evaluation starts. A test-list TIMEOUT still takes precedence.
@pytest.mark.timeout(7200)
class TestNemotronV3Ultra(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-Ultra-V3"
    MODEL_PATH = f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"
    # No thinking mode for now.
    EXTRA_EVALUATOR_KWARGS = dict(chat_template_kwargs=dict(
        enable_thinking=False))

    def _run_nvfp4_4gpus_eplb(self, moe_tactic: str,
                              eplb_config: MoeLoadBalancerConfig,
                              model_path: str) -> None:
        # The cutlass case covers the other GPUs.
        skip_unless_moe_tactic_runs_here(moe_tactic)
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            mamba_ssm_cache_dtype="float16",
            free_gpu_memory_fraction=0.5,
        )
        max_batch_size = 32
        cuda_graph_config = CudaGraphConfig(max_batch_size=max_batch_size,
                                            enable_padding=True)
        moe_config = MoeConfig(tactic=moe_tactic, load_balancer=eplb_config)
        pytorch_config = dict(cuda_graph_config=cuda_graph_config,
                              moe_config=moe_config)
        with LLM(
                model_path,
                kv_cache_config=kv_cache_config,
                max_batch_size=max_batch_size,
                tensor_parallel_size=4,
                moe_expert_parallel_size=4,
                enable_attention_dp=True,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                **pytorch_config,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_hopper
    @skip_post_hopper
    @pytest.mark.skip_less_device_memory(80000)
    @pytest.mark.skip_less_mpi_world_size(8)
    def test_nvfp4_marlin_8gpus(self):
        kv_cache_config = KvCacheConfig(enable_block_reuse=False,
                                        mamba_ssm_cache_dtype="float16",
                                        free_gpu_memory_fraction=0.5)

        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=8,
                 moe_expert_parallel_size=8,
                 moe_config=MoeConfig(tactic="marlin"),
                 kv_cache_config=kv_cache_config,
                 max_batch_size=8,
                 nvfp4_gemm_config={"allowed_backends": ["marlin"]}) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.skip_less_device_memory(80000)
    @parametrize_with_ids("moe_tactic",
                          ["trtllm_gen", "cutlass", "cutedsl.grouped_gemm"])
    def test_nvfp4_4gpus_static_eplb(self, moe_tactic):
        from transformers import AutoConfig
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"
        model_cfg = AutoConfig.from_pretrained(model_path,
                                               trust_remote_code=True)
        num_experts = model_cfg.n_routed_experts
        # num_slots should be larger than or equal to num_experts and should be divisible by parallel_size.
        # Assign extra 16 expert slots per rank.
        extra_num_slots = 16 * 4
        num_slots = num_experts + extra_num_slots
        hybrid_pattern = model_cfg.hybrid_override_pattern
        moe_layer_indices = [
            i for i, ch in enumerate(hybrid_pattern) if ch == 'E'
        ]
        initial_global_assignments = {}
        for i in moe_layer_indices:
            initial_global_assignments[i] = [(i + j) % num_experts
                                             for j in range(num_slots)]
        eplb_config = MoeLoadBalancerConfig(
            num_slots=num_slots,
            initial_global_assignments=initial_global_assignments,
            layer_updates_per_iter=0)
        self._run_nvfp4_4gpus_eplb(moe_tactic, eplb_config, model_path)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_device_not_contain(["GB200"])
    @parametrize_with_ids("moe_tactic",
                          ["trtllm_gen", "cutlass", "cutedsl.grouped_gemm"])
    def test_nvfp4_4gpus_online_eplb(self, moe_tactic):
        model_path = f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"
        num_experts = 512  # 512 experts per token for Nemotron V3 Ultra.
        # num_slots should be larger than or equal to num_experts and should be divisible by parallel_size.
        # Assign extra 16 expert slots per rank.
        extra_num_slots = 16 * 4
        num_slots = num_experts + extra_num_slots
        eplb_config = MoeLoadBalancerConfig(num_slots=num_slots,
                                            layer_updates_per_iter=2)
        self._run_nvfp4_4gpus_eplb(moe_tactic, eplb_config, model_path)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.parametrize("moe_tactic",
                             ["trtllm_gen", "cutlass", "cutedsl.grouped_gemm"],
                             ids=["trtllm", "cutlass", "cutedsl"])
    @pytest.mark.parametrize(
        "attention_dp",
        [
            False,
            True,
        ],
        ids=[
            "attention_dp_off",
            "attention_dp_on",
        ],
    )
    def test_nvfp4_8gpus(self, attention_dp, moe_tactic):
        # No test list runs the cutlass case, so this test does not run off
        # the SM100 family.
        skip_unless_moe_tactic_runs_here(moe_tactic)
        max_batch_size = 4 if attention_dp else 32
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                    free_gpu_memory_fraction=0.5,
                ),
                max_batch_size=max_batch_size,
                tensor_parallel_size=8,
                moe_expert_parallel_size=8,
                pipeline_parallel_size=1,
                enable_attention_dp=attention_dp,
                cuda_graph_config=CudaGraphConfig(max_batch_size=max_batch_size,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic=moe_tactic),
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.parametrize(
        "tp_size, ep_size, periodic_snapshot_interval, attention_dp, use_mtp",
        [
            (4, 1, 256, False, True),
            (4, 4, 256, False, False),
            (4, 4, 256, True, False),
            (4, 4, 512, True, True),
        ],
        ids=["TP4_MTP", "TEP4", "ADP4", "ADP4_MTP"],
    )
    def test_nvfp4_4gpus_block_reuse(self, tp_size, ep_size,
                                     periodic_snapshot_interval, attention_dp,
                                     use_mtp):
        moe_tactic = sm100f_moe_tactic_or_cutlass("trtllm_gen")
        # The target's tactic does not reach the MTP layers, so they pin it too.
        mtp_config = MTPDecodingConfig(num_nextn_predict_layers=3,
                                       moe_tactic=moe_tactic)
        max_batch_size = 4 if attention_dp else 32
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=True,
                    avg_seq_len=2048,
                    mamba_ssm_cache_dtype="float16",
                    mamba_state_config=MambaStateConfig(
                        periodic_snapshot_interval=periodic_snapshot_interval),
                    free_gpu_memory_fraction=0.5,
                ),
                max_batch_size=max_batch_size,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                pipeline_parallel_size=1,
                enable_attention_dp=attention_dp,
                autotuner_nvmmh_config=AutoTunerNvMMHConfig(),
                cuda_graph_config=CudaGraphConfig(max_batch_size=max_batch_size,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic=moe_tactic),
                speculative_config=mtp_config if use_mtp else None,
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_pre_blackwell
    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.parametrize(
        "tp_size, ep_size, pp_size, attention_dp",
        [
            (2, 1, 2, False),
            (2, 2, 2, False),
            (2, 2, 2, True),
        ],
        ids=["TP2_PP2", "TEP2_PP2", "ADP2_PP2"],
    )
    def test_nvfp4_parallelism(self, tp_size, ep_size, pp_size, attention_dp):
        max_batch_size = 8 if attention_dp else 32
        with LLM(
                f"{llm_models_root()}/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float16",
                    free_gpu_memory_fraction=0.6,
                ),
                max_batch_size=max_batch_size,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                pipeline_parallel_size=pp_size,
                enable_attention_dp=attention_dp,
                cuda_graph_config=CudaGraphConfig(max_batch_size=max_batch_size,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic=sm100f_moe_tactic_or_cutlass(
                    "cutedsl.grouped_gemm")),
        ) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(140000)
class TestLlama4SpeculativeDecoding(LlmapiAccuracyTestHarness):
    MODEL_NAME = "meta-llama/Llama-4-Maverick-17B-128E-Instruct"
    MODEL_PATH = (f"{llm_models_root()}/llama4-models/nvidia/"
                  "Llama-4-Maverick-17B-128E-Instruct-FP8")

    def _create_llm(self, **kwargs):
        return LLM(
            self.MODEL_PATH,
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            disable_overlap_scheduler=True,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.5,
            ),
            max_batch_size=32,
            max_num_tokens=4096,
            max_seq_len=8192,
            cuda_graph_config=None,
            **kwargs,
        )

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_guided_decoding(self):
        with self._create_llm(guided_decoding_backend="xgrammar") as llm:
            assert_guided_decoding_regex(llm)

    @pytest.mark.skip_less_mpi_world_size(4)
    @pytest.mark.parametrize("use_dynamic_tree", [False, True],
                             ids=["linear", "dynamic"])
    def test_llama4_eagle3(self, use_dynamic_tree):
        spec_config_kwargs = dict(
            max_draft_len=4,
            speculative_model=(
                f"{llm_models_root()}/Llama-4-Maverick-17B-128E-Eagle3"),
        )
        if use_dynamic_tree:
            spec_config_kwargs.update(
                use_dynamic_tree=True,
                dynamic_tree_max_topK=4,
                max_total_draft_tokens=16,
            )

        with self._create_llm(
                max_stats_len=-1,
                enable_iter_perf_stats=True,
                speculative_config=Eagle3DecodingConfig(**spec_config_kwargs),
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            tree_mode = "dynamic" if use_dynamic_tree else "linear"
            assert_acceptance_length_for_llm(
                f"TestLlama4SpeculativeDecoding::"
                f"test_llama4_eagle3[{tree_mode}]",
                llm,
            )


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(140000)
class TestStep3p7SpeculativeDecoding(LlmapiAccuracyTestHarness):
    MODEL_NAME = "stepfun-ai/Step-3.7-Flash"
    MODEL_PATH = f"{llm_models_root()}/Step-3.7-Flash-FP8"

    def _create_llm(self, **kwargs):
        return LLM(
            self.MODEL_PATH,
            trust_remote_code=True,
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            moe_config=MoeConfig(tactic="trtllm_gen"),
            disable_overlap_scheduler=True,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.5,
            ),
            max_batch_size=32,
            max_num_tokens=4096,
            max_seq_len=8192,
            **kwargs,
        )

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_guided_decoding(self):
        with self._create_llm(attn_backend="FLASHINFER",
                              guided_decoding_backend="xgrammar") as llm:
            assert_guided_decoding_regex(llm)

    @pytest.mark.skip_less_mpi_world_size(4)
    def test_step3p7_mtp(self):
        with self._create_llm(
                max_stats_len=-1,
                enable_iter_perf_stats=True,
                speculative_config=MTPDecodingConfig(max_draft_len=3),
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            assert_acceptance_length_for_llm(
                "TestStep3p7SpeculativeDecoding::test_step3p7_mtp",
                llm,
            )


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(140000)
class TestGlm4MoeSpeculativeDecoding(LlmapiAccuracyTestHarness):
    MODEL_NAME = "zai-org/GLM-4.7"
    MODEL_PATH = f"{llm_models_root()}/GLM-4.7"

    def _create_llm(self, **kwargs):
        return LLM(
            self.MODEL_PATH,
            tensor_parallel_size=8,
            moe_expert_parallel_size=8,
            disable_overlap_scheduler=True,
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False,
                free_gpu_memory_fraction=0.5,
            ),
            max_batch_size=32,
            max_num_tokens=4096,
            max_seq_len=8192,
            **kwargs,
        )

    @pytest.mark.skip_less_mpi_world_size(8)
    def test_glm4_moe_mtp(self):
        with self._create_llm(
                max_stats_len=-1,
                enable_iter_perf_stats=True,
                speculative_config=MTPDecodingConfig(max_draft_len=1),
        ) as llm:
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)
            assert_acceptance_length_for_llm(
                "TestGlm4MoeSpeculativeDecoding::test_glm4_moe_mtp",
                llm,
            )

    @pytest.mark.skip_less_mpi_world_size(8)
    def test_guided_decoding(self):
        with self._create_llm(attn_backend="FLASHINFER",
                              guided_decoding_backend="xgrammar") as llm:
            assert_guided_decoding_regex(llm)


class TestNemotron35Lightning(LlmapiAccuracyTestHarness):
    MODEL_NAME = "nvidia/Nemotron-3.5-Lightning"
    MODEL_PATH = f"{llm_models_root()}/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
    # Test with no thinking to save time.
    EXTRA_EVALUATOR_KWARGS = dict(chat_template_kwargs=dict(
        enable_thinking=False))

    def _run_mtp3_chunked_prefill(
            self,
            moe_tactic: str,
            nvfp4_gemm_config: Optional[dict[str, list[str]]] = None) -> None:
        """Evaluate the MTP=3 + chunked-prefill combination on one MoE tactic.

        The checkpoint is MIXED_PRECISION: routed experts, shared experts and
        lm_head are W4A16_NVFP4, the Mamba projections are FP8 and the MTP
        layers are left unquantized. Chunked prefill, CUDA graphs and the
        overlap scheduler are enabled together so the combination with MTP
        drafting is covered end to end. Only the MoE tactic and the NVFP4
        dense GEMM backend differ between callers; everything else is held
        fixed so the two runs are comparable against the same accuracy
        references.
        """
        max_batch_size = 32
        mtp_config = MTPDecodingConfig(max_draft_len=3)
        extra_args = {}
        if nvfp4_gemm_config is not None:
            extra_args["nvfp4_gemm_config"] = nvfp4_gemm_config
        with LLM(
                self.MODEL_PATH,
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False,
                    mamba_ssm_cache_dtype="float32",
                    free_gpu_memory_fraction=0.7,
                ),
                max_batch_size=max_batch_size,
                # Chunk size below the evaluation prompt lengths so the
                # multi-chunk Mamba/attention prefill path is actually taken.
                enable_chunked_prefill=True,
                max_num_tokens=1024,
                cuda_graph_config=CudaGraphConfig(max_batch_size=max_batch_size,
                                                  enable_padding=True),
                disable_overlap_scheduler=False,
                moe_config=MoeConfig(tactic=moe_tactic),
                speculative_config=mtp_config,
                **extra_args,
        ) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm,
                          extra_evaluator_kwargs=self.EXTRA_EVALUATOR_KWARGS)

    @skip_no_hopper
    def test_nvfp4_marlin_mtp3_chunked_prefill(self):
        self._run_mtp3_chunked_prefill(
            moe_tactic="marlin",
            nvfp4_gemm_config={"allowed_backends": ["marlin"]})

    @skip_no_sm120
    def test_nvfp4_cutedsl_mtp3_chunked_prefill(self):
        # The W4A16_NVFP4 experts have a CuteDSL implementation on SM120/SM121
        # only (the FlashInfer b12x kernels).
        self._run_mtp3_chunked_prefill(moe_tactic="b12x")


@skip_pre_blackwell
class TestMiniMaxM3(LlmapiAccuracyTestHarness):
    # MiniMax-M3 is a block-sparse MoE model whose checkpoint is published with
    # the multimodal architecture (``MiniMaxM3SparseForConditionalGeneration``);
    # text-only GSM8K / MMLU exercise the text-decoder path. The custom HF
    # config requires ``trust_remote_code`` and the runtime requires the
    # MiniMax-M3 sparse attention backend + matching KV-cache manager v2
    # (selected by ``sparse_attention_config``). Blackwell-only (SM100+).
    # Three checkpoints are covered: the upstream BF16 checkpoint, the
    # NVIDIA MXFP8 checkpoint (weights in MXFP8, activations / KV cache
    # remain BF16), and the NVIDIA NVFP4 checkpoint (MXFP8 base layers +
    # NVFP4 routed experts); the runtime path is identical aside from the
    # quant config.
    MODEL_NAME = "MiniMaxAI/MiniMax-M3"
    MODEL_PATH = f"{llm_models_root()}/MiniMax-M3"

    @pytest.mark.skip_less_mpi_world_size(8)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("tp_size,ep_size", [(8, 8)])
    def test_auto_dtype(self, tp_size, ep_size):
        # Sparse-path block reuse is not yet validated; disable to match the
        # configuration the M3 bring-up evaluated against the SGLang reference.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6,
                                        enable_block_reuse=False)
        sparse_attention_config = MiniMaxM3SparseAttentionConfig()
        with LLM(self.MODEL_PATH,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config,
                 max_seq_len=4096,
                 trust_remote_code=True) as llm:
            task = MMLU(self.MODEL_NAME)
            task.evaluate(llm)
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("use_msa", [False, True])
    def test_mxfp8(self, use_msa):
        # MXFP8 checkpoint: weights are MXFP8 (e4m3 + UE8M0 1x32 block
        # scales) with MXFP8 dynamic activations; the KV cache stays in
        # BF16.
        tp_size = ep_size = 4
        model_name = "MiniMaxAI/MiniMax-M3-MXFP8"
        model_path = f"{llm_models_root()}/MiniMax-M3-MXFP8"
        # Halving TP from the BF16 reference (TP=8) doubles per-rank
        # model + KV footprint; cap KV cache at 0.4 of free memory and
        # constrain batch / token budget so the runtime allocator stays
        # under the PyTorch cap.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.4,
                                        enable_block_reuse=False)
        sparse_attention_config = MiniMaxM3SparseAttentionConfig(
            implementation="msa" if use_msa else "triton")
        with LLM(model_path,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config,
                 max_seq_len=4096,
                 max_batch_size=32,
                 max_num_tokens=4096,
                 trust_remote_code=True,
                 guided_decoding_backend="xgrammar") as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MXFP8
            assert_guided_decoding_regex(llm)
            task = MMLU(model_name)
            task.evaluate(llm)
            task = GSM8K(model_name)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("use_msa", [True])
    def test_mxfp8_piecewise_cuda_graph(self, use_msa):
        tp_size = ep_size = 4
        model_name = "MiniMaxAI/MiniMax-M3-MXFP8"
        model_path = f"{llm_models_root()}/MiniMax-M3-MXFP8"
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5,
                                        enable_block_reuse=False,
                                        dtype="fp8" if use_msa else "auto")
        sparse_attention_config = MiniMaxM3SparseAttentionConfig(
            implementation="msa" if use_msa else "triton")
        cuda_graph_config = CudaGraphConfig(
            enable_padding=True, batch_sizes=[1, 2, 4, 8, 12, 16, 24, 32])
        torch_compile_config = TorchCompileConfig(
            enable_piecewise_cuda_graph=True,
            capture_num_tokens=[1, 8192],
            max_num_streams=3)

        with LLM(
                model_path,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                enable_attention_dp=True,
                # Stays on the TRTLLM literal: TRTLLM-Gen has no MXFP8
                # implementation, so this relies on the backend's CUTLASS
                # fallback, which a tactic does not do.
                moe_config=MoeConfig(backend="TRTLLM"),
                kv_cache_config=kv_cache_config,
                sparse_attention_config=sparse_attention_config,
                cuda_graph_config=cuda_graph_config,
                torch_compile_config=torch_compile_config,
                max_seq_len=2048,
                max_num_tokens=8192,
                max_batch_size=32,
                trust_remote_code=True) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MXFP8
            task = GSM8K(model_name)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("kv_dtype", ["fp8", "nvfp4"])
    @parametrize_with_ids("use_msa", [False, True])
    def test_nvfp4(self, use_msa, kv_dtype):
        if kv_dtype == "nvfp4" and not use_msa:
            pytest.skip("NVFP4 KV cache requires the MSA backend")
        self._run_nvfp4(use_msa, kv_dtype=kv_dtype)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("fuse_qkv_index_projection", [False, True])
    def test_nvfp4_piecewise_cuda_graph(
            self, fuse_qkv_index_projection: bool) -> None:
        """Check PCG accuracy with separate or fused QKV and index projections."""
        self._run_nvfp4(True,
                        piecewise=True,
                        fuse_qkv_index_projection=fuse_qkv_index_projection)

    def _run_nvfp4(self,
                   use_msa: bool,
                   *,
                   kv_dtype: str = "fp8",
                   piecewise: bool = False,
                   fuse_qkv_index_projection: bool = False) -> None:
        """Run the shared four-GPU NVFP4 M3 accuracy workload."""
        tp_size = ep_size = 4
        model_name = "nvidia/MiniMax-M3-NVFP4"
        model_path = f"{llm_models_root()}/MiniMax-M3-NVFP4"
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6,
                                        enable_block_reuse=False,
                                        dtype=kv_dtype if use_msa else "auto")
        sparse_attention_config = MiniMaxM3SparseAttentionConfig(
            implementation="msa" if use_msa else "triton",
            indexer_kv_dtype="fp8" if use_msa else "bf16",
            fuse_qkv_index_projection=fuse_qkv_index_projection)
        moe_config = MoeConfig(tactic="cutlass")
        with LLM(model_path,
                 tensor_parallel_size=tp_size,
                 moe_expert_parallel_size=ep_size,
                 kv_cache_config=kv_cache_config,
                 sparse_attention_config=sparse_attention_config,
                 moe_config=moe_config,
                 prefill_cuda_graph_backend=(PrefillCudaGraphBackend.PIECEWISE
                                             if piecewise else
                                             PrefillCudaGraphBackend.DISABLED),
                 prefill_capture_num_tokens=[128, 512, 2048]
                 if piecewise else None,
                 torch_compile_config=TorchCompileConfig()
                 if piecewise else None,
                 max_seq_len=4096,
                 modeling_v2="off",
                 trust_remote_code=True) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            if kv_dtype == "nvfp4":
                assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
            task = MMLU(model_name)
            task.evaluate(llm)
            task = GSM8K(model_name)
            task.evaluate(llm)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("kv_dtype", ["fp8", "nvfp4"])
    @parametrize_with_ids("eval_mode", ["default", "inferencex"])
    @parametrize_with_ids("fuse_qkv_index_projection", [False, True])
    @parametrize_with_ids("overlap_scheduler", [False, True])
    @parametrize_with_ids("attention_dp", [False, True])
    @parametrize_with_ids("tp_size,ep_size", [(4, 4)])
    def test_nvfp4_eagle3(self, tp_size, ep_size, attention_dp,
                          overlap_scheduler, fuse_qkv_index_projection,
                          eval_mode, kv_dtype):
        self._run_nvfp4_eagle3(tp_size,
                               ep_size,
                               attention_dp,
                               overlap_scheduler,
                               fuse_qkv_index_projection,
                               eval_mode,
                               kv_dtype=kv_dtype)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(140000)
    @parametrize_with_ids("fuse_qkv_index_projection", [False, True])
    def test_nvfp4_eagle3_piecewise_cuda_graph(
            self, fuse_qkv_index_projection: bool) -> None:
        """Check accuracy and draft acceptance from piecewise prefill to decode."""
        self._run_nvfp4_eagle3(
            4,
            4,
            attention_dp=True,
            overlap_scheduler=True,
            fuse_qkv_index_projection=fuse_qkv_index_projection,
            eval_mode="default",
            kv_dtype="nvfp4",
            piecewise=True)

    def _run_nvfp4_eagle3(self,
                          tp_size: int,
                          ep_size: int,
                          attention_dp: bool,
                          overlap_scheduler: bool,
                          fuse_qkv_index_projection: bool,
                          eval_mode: str,
                          *,
                          kv_dtype: str = "fp8",
                          piecewise: bool = False) -> None:
        # One-model Eagle3 uses the selected main cache dtype and CUDA graphs.
        # Dense/shared draft layers keep FP8 KV. MMLU + GSM8K, or
        # InferenceX GSM8K, plus a chat-GSM8K acceptance probe, since accuracy
        # alone does not notice a corrupted drafter KV.
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import \
            msa_package_available
        if not msa_package_available():
            pytest.skip("MSA kernels (fmha_sm100) not available")
        model_name = "nvidia/MiniMax-M3-NVFP4"
        model_path = f"{llm_models_root()}/MiniMax-M3-NVFP4"
        inferencex = eval_mode == "inferencex"
        max_draft_len = 3
        spec_config = Eagle3DecodingConfig(
            max_draft_len=max_draft_len,
            speculative_model=f"{llm_models_root()}/MiniMax-M3-EAGLE3-GQA",
        )
        # Sparse target layers use the selected dtype; dense/draft stay FP8.
        kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.6,
                                        enable_block_reuse=False,
                                        dtype=kv_dtype)
        # InferenceX mode: 16k context for thinking output, batch 64 (the
        # InferenceX default). Otherwise fmha_sm100 caps total_q x heads at
        # 65536; with 4 verify tokens per row that is 512 (256 unsharded).
        if inferencex:
            max_seq_len, max_batch_size = 16384, 64
        else:
            max_seq_len = 4096
            max_batch_size = 256 if attention_dp else 512
        cuda_graph_max_batch_size = 64 if (inferencex or attention_dp) else 128
        piecewise_kwargs = {}
        if piecewise:
            # With ADP's 64 query heads, at most 32 requests keep MSA's
            # short-query plans (up to 32 tokens/request) within 65536.
            # The 2K/4K many-request warmups then use the long-prefill path.
            max_batch_size = 32
            cuda_graph_max_batch_size = max_batch_size
            # Cover the entire scheduler token budget so these evaluations
            # exercise captured prefill, rather than falling back above the
            # capture ceiling. Generation-only steps still take the eager
            # model path, including the Eagle3 epilogue and decode graphs.
            piecewise_kwargs = dict(
                prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE,
                prefill_capture_num_tokens=[128, 512, 2048, 4096],
                torch_compile_config=TorchCompileConfig(),
                max_num_tokens=4096,
            )
        with LLM(
                model_path,
                tensor_parallel_size=tp_size,
                moe_expert_parallel_size=ep_size,
                kv_cache_config=kv_cache_config,
                sparse_attention_config=MiniMaxM3SparseAttentionConfig(
                    implementation="msa",
                    indexer_kv_dtype="fp8",
                    fuse_qkv_index_projection=fuse_qkv_index_projection),
                moe_config=MoeConfig(tactic="cutlass"),
                max_seq_len=max_seq_len,
                max_batch_size=max_batch_size,
                speculative_config=spec_config,
                cuda_graph_config=CudaGraphConfig(
                    enable_padding=True,
                    max_batch_size=cuda_graph_max_batch_size,
                ),
                disable_overlap_scheduler=not overlap_scheduler,
                enable_attention_dp=attention_dp,
                enable_iter_perf_stats=True,
                # Keep the whole acceptance probe: the default buffer holds
                # only the latest 1000 iterations.
                max_stats_len=5000,
                modeling_v2="off",
                trust_remote_code=True,
                **piecewise_kwargs) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            if kv_dtype == "nvfp4":
                assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4

            def drain_spec_stats(llm):
                drafted = accepted = steps = 0
                for s in llm.get_stats(timeout=2):
                    s = json.loads(s) if isinstance(s, str) else s
                    sd = s.get("specDecodingStats") or {}
                    drafted += sd.get("numDraftTokens", 0)
                    accepted += sd.get("numAcceptedTokens", 0)
                    steps += sd.get("numRequestsWithDraftTokens", 0)
                return drafted, accepted, steps

            if inferencex:
                # InferenceX serves M3 with thinking forced on.
                task = GSM8KInferenceX(model_name)
                task.evaluate(llm,
                              extra_evaluator_kwargs={
                                  "chat_template_kwargs": {
                                      "thinking_mode": "enabled"
                                  }
                              })
            else:
                task = MMLU(model_name)
                task.evaluate(llm)
                task = GSM8K(model_name)
                task.evaluate(llm)

            # Acceptance probe: 200 chat-format GSM8K questions, greedy, 512 tokens.
            questions = [
                r["question"]
                for r in load_dataset(GSM8K.DATASET_DIR, "main", split="test")
            ][:200]
            chat_prompts = [
                llm.tokenizer.apply_chat_template([{
                    "role": "user",
                    "content": q
                }],
                                                  tokenize=False,
                                                  add_generation_prompt=True)
                for q in questions
            ]
            drain_spec_stats(llm)
            llm.generate(chat_prompts,
                         SamplingParams(max_tokens=512, temperature=0))
            drafted, accepted, steps = drain_spec_stats(llm)
            assert steps > 0, "no speculative iterations recorded"
            chat_rate = accepted / drafted
            chat_length = 1 + accepted / steps
            # FP8 reference: the MHA drafter card (Inferact/MiniMax-M3-EAGLE3)
            # reports 0.839 / 3.518; the GQA head measures 0.838 / 3.515 here.
            # NVFP4 KV: TP4/EP4 B200 default/InferenceX probes on 2026-09-22
            # measured 0.832/3.497 and 0.835/3.506. Retain 0.78/3.3 as
            # regression floors with margin for batch/scheduling variation.
            print(
                f"MiniMax-M3 Eagle3 chat-GSM8K acceptance (KV={kv_dtype}): rate="
                f"{chat_rate:.3f}, mean acceptance length="
                f"{chat_length:.3f} ({accepted}/{drafted} draft tokens accepted, "
                f"{steps} spec iterations)")
            min_rate = 0.78 if kv_dtype == "nvfp4" else 0.80
            min_length = 3.3 if kv_dtype == "nvfp4" else 3.4
            assert chat_rate > min_rate, \
                f"Eagle3 chat-GSM8K acceptance rate too low: {chat_rate:.3f} " \
                f"(threshold {min_rate}, KV={kv_dtype})"
            assert chat_length > min_length, \
                f"Eagle3 chat-GSM8K acceptance length too low: " \
                f"{chat_length:.3f} (threshold {min_length}, KV={kv_dtype})"
