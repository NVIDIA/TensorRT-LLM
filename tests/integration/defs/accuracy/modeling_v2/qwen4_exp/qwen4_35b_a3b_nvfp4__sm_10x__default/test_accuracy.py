# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accuracy tests of the qwen4_exp ModelCore qwen4_35b_a3b_nvfp4__sm_10x__default.

``TestModelingV2Qwen435bA3bNvfp4Sm10xDefault`` covers Qwen4-35B-A3B NVFP4 (`MIXED_PRECISION`)
on sm_103 (GB300) and sm_107 (Vera Rubin). Four deployments cover every feature with one model
load per deployment:

- ``test_tp1_mtp3_gsm8k_mmmu_long_context`` (1 GPU): BF16 KV, MTP3 (BF16 draft experts), host-
  offloaded PLE, chunked prefill, block reuse, GSM8K + AL, MMMU (images), video, 3k-30k pass keys.
- ``test_tp1_high_throughput_gsm8k`` (1 GPU): NVFP4 KV, per-conversation block reuse, breakable
  prefill CUDA graph, QSA IndexShare over MTP3 (NVFP4 draft MoE + MXFP8 draft head on sm_103),
  8 GiB host KV tier, GSM8K + AL, multi-turn reuse.
- ``test_tp4_low_latency_gsm8k_long_context`` (4 GPUs): TP4, FP8 KV, MTP3, chunked prefill, block
  reuse, GSM8K + AL, 3k-30k pass keys.
- ``test_disaggregated_tp1`` (2 GPUs): 1P1D (TP1 chunked CTX + TP1 MTP3 GEN over Python NIXL).
"""

import pytest

from tensorrt_llm.llmapi import MTPDecodingConfig, SamplingParams
from tensorrt_llm.quantization import QuantAlgo

from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness
from ....test_disaggregated_serving import launch_disaggregated_llm, run_accuracy_test
from .._qwen4_35b_a3b import (
    GSM8K_EVALUATOR_KWARGS,
    GSM8K_MAX_OUTPUT_LEN,
    MODEL_NAME,
    NVFP4_PATH,
    assert_resend_reuses_conversation,
    curated_config,
    curated_engine,
    deferred_checks,
    gsm8k,
    launch,
    mmmu,
    passkeys,
    skip_unless_sm_10x,
    stochastic_passkey,
    video,
)

_RANK_LOG = "modeling_v2 qwen4_exp qwen4_35b_a3b_nvfp4__sm_10x__default: rank"


@skip_unless_sm_10x
class TestModelingV2Qwen435bA3bNvfp4Sm10xDefault(LlmapiAccuracyTestHarness):
    """qwen4_35b_a3b_nvfp4 / sm_10x / default: tp1, tp4 and disaggregated tp1 deployments."""

    MODEL_NAME = MODEL_NAME
    MODEL_PATH = NVFP4_PATH

    ACCEPTANCE_TP1 = "ModelingV2Qwen435bA3bNvfp4Sm10xDefault::tp1_mtp3"
    ACCEPTANCE_TP1_LONG_CONTEXT = "ModelingV2Qwen435bA3bNvfp4Sm10xDefault::tp1_mtp3_long_context"
    ACCEPTANCE_TP4 = "ModelingV2Qwen435bA3bNvfp4Sm10xDefault::tp4_mtp3"
    ACCEPTANCE_TP4_LONG_CONTEXT = "ModelingV2Qwen435bA3bNvfp4Sm10xDefault::tp4_mtp3_long_context"
    ACCEPTANCE_TP1_NVFP4_KV = "ModelingV2Qwen435bA3bNvfp4Sm10xDefault::tp1_mtp3_nvfp4_kv"

    def test_tp1_mtp3_gsm8k_mmmu_long_context(self):
        """General TP1 engine with MTP3, chunked prefill, block reuse, GSM8K, MMMU, video, pass keys."""
        engine = curated_engine("qwen4-35b-a3b-fp8.yaml")
        with deferred_checks("nvfp4 tp1 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            gsm8k(check, llm, "nvfp4 tp1 mtp3", self.ACCEPTANCE_TP1)
            mmmu(check, llm, "nvfp4 tp1 mtp3")
            video(check, llm, "nvfp4 tp1 mtp3")
            passkeys(check, llm, "nvfp4 tp1 mtp3", self.ACCEPTANCE_TP1_LONG_CONTEXT)

    @pytest.mark.skip_less_device(4)
    def test_tp4_low_latency_gsm8k_long_context(self):
        """Low-latency TP4 engine over FP8 KV cache with MTP3, GSM8K, and 3k-30k pass keys."""
        engine = curated_engine(
            "qwen4-35b-a3b-fp8-tp4-low-latency.yaml", kv_cache_config={"dtype": "fp8"}
        )
        with (
            deferred_checks("nvfp4 tp4 fp8 kv mtp3") as check,
            launch(self.MODEL_PATH, engine) as llm,
        ):
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
            gsm8k(check, llm, "nvfp4 tp4 fp8 kv mtp3", self.ACCEPTANCE_TP4)
            passkeys(check, llm, "nvfp4 tp4 fp8 kv mtp3", self.ACCEPTANCE_TP4_LONG_CONTEXT)
            stochastic_passkey(check, llm, "nvfp4 tp4 fp8 kv mtp3", include_temperature_only=True)

    def test_tp1_high_throughput_gsm8k(self):
        """High-throughput TP1 engine: NVFP4 KV, IndexShare, breakable prefill graph, host KV tier."""
        import torch

        spec_overrides = {"draft_moe_dtype": "nvfp4"}
        if torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)):
            spec_overrides["draft_lm_head_dtype"] = "mxfp8"
        engine = curated_engine(
            "qwen4-35b-a3b-fp8-high-throughput.yaml",
            kv_cache_config={"host_cache_size": 8 << 30},
            speculative_config=spec_overrides,
        )
        with (
            deferred_checks("nvfp4 tp1 high throughput") as check,
            launch(self.MODEL_PATH, engine) as llm,
        ):
            assert llm.args.quant_config.quant_algo == QuantAlgo.MIXED_PRECISION
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.NVFP4
            gsm8k(check, llm, "nvfp4 tp1 nvfp4 kv", self.ACCEPTANCE_TP1_NVFP4_KV)
            check(
                "nvfp4 tp1 nvfp4 kv conversation reuse",
                assert_resend_reuses_conversation,
                llm,
                "qwen4-nvfp4-high-throughput",
            )
            stochastic_passkey(check, llm, "nvfp4 tp1 nvfp4 kv")

    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(2)
    def test_disaggregated_tp1(self):
        """One TP1 context worker and one TP1 generation worker (MTP3) over Python NIXL."""
        ctx_server_config = curated_config("qwen3.8-flash-next-disagg-ctx.yaml")
        gen_server_config = curated_config("qwen3.8-flash-next-disagg-gen.yaml")
        for config in (ctx_server_config, gen_server_config):
            config["modeling_v2"] = "require"
            config["moe_config"]["backend"] = "AUTO"
        ctx_server_config["enable_chunked_prefill"] = True
        gen_server_config["speculative_config"] = {"decoding_type": "MTP", "max_draft_len": 3}
        from ..qwen3_8_flash_next_fp8__sm_10x__default.test_accuracy import (
            _DISAGG_WORKER_ENV,
            _disagg_server_config,
        )

        with launch_disaggregated_llm(
            _disagg_server_config(),
            ctx_server_config,
            gen_server_config,
            self.MODEL_PATH,
            max_workers=128,
            extra_env=_DISAGG_WORKER_ENV,
            assert_worker_log_contains=_RANK_LOG,
        ) as llm:
            llm.args.quant_config.quant_algo = QuantAlgo.MIXED_PRECISION
            llm.args.speculative_config = MTPDecodingConfig(max_draft_len=3)
            run_accuracy_test(
                llm,
                MODEL_NAME,
                ["GSM8K"],
                extra_evaluator_kwargs={GSM8K: GSM8K_EVALUATOR_KWARGS},
                sampling_params=SamplingParams(max_tokens=GSM8K_MAX_OUTPUT_LEN),
                timeout=3000,
            )
