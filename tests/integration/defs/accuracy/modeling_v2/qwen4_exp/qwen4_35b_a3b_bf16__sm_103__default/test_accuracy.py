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
"""Accuracy tests of the qwen4_exp ModelCore qwen4_35b_a3b_bf16__sm_103__default.

``TestModelingV2Qwen435bA3bBf16Sm103Default``: Qwen4-35B-A3B with the checkpoint's BF16
weights as stored, on sm_103 GPUs. Each test is one deployment, the curated BF16 configuration's
engine or a variant of it, and runs every check that deployment carries on it
(``.._qwen4_35b_a3b``).
"""

import pytest

from tensorrt_llm.quantization import QuantAlgo

from ....accuracy_core import LlmapiAccuracyTestHarness
from .._qwen4_35b_a3b import (
    BF16_PATH,
    MODEL_NAME,
    curated_engine,
    deferred_checks,
    gsm8k,
    launch,
    mmmu,
    skip_unless_sm_103,
)


@skip_unless_sm_103
class TestModelingV2Qwen435bA3bBf16Sm103Default(LlmapiAccuracyTestHarness):
    """qwen4_35b_a3b_bf16 / sm_103 / default: tp1 and tp4 deployments."""

    MODEL_NAME = MODEL_NAME
    MODEL_PATH = BF16_PATH

    # The acceptance-length floors in references/acceptance_length.yaml, by deployment and
    # workload: GSM8K over bf16 K/V, and over an FP8 KV cache with an fp32 recurrent state.
    ACCEPTANCE_TP1 = "ModelingV2Qwen435bA3bBf16Sm103Default::tp1_mtp3"
    ACCEPTANCE_TP1_FP8_KV_FP32_STATE = (
        "ModelingV2Qwen435bA3bBf16Sm103Default::tp1_mtp3_fp8_kv_fp32_state"
    )
    ACCEPTANCE_TP4 = "ModelingV2Qwen435bA3bBf16Sm103Default::tp4_mtp3"

    # The breakable prefill CUDA graph, up to the chunk budget (max_num_tokens 8192).
    BREAKABLE_PREFILL = dict(
        prefill_cuda_graph_backend="breakable",
        prefill_capture_num_tokens=[512, 1024, 2048, 4096, 8192],
    )

    def test_tp1_mtp3_gsm8k_mmmu(self):
        """The BF16 deployment, qwen4-35b-a3b-bf16.yaml, on one GPU.

        Three MTP drafts; each prompt prefilled whole (up to 32768 tokens a step) without block
        reuse; bf16 K/V and recurrent state. GSM8K with its acceptance length, then MMMU (the
        vision tower).
        """
        engine = curated_engine("qwen4-35b-a3b-bf16.yaml")
        with deferred_checks("bf16 tp1 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo is None
            gsm8k(check, llm, "bf16 tp1 mtp3", self.ACCEPTANCE_TP1)
            mmmu(check, llm, "bf16 tp1 mtp3")

    def test_tp1_mtp3_fp8_kv_fp32_state_gsm8k(self):
        """The BF16 deployment with the opt-in cache choices, on one GPU.

        Three MTP drafts, chunked prefill over 8192-token chunks, block reuse with a
        recurrent-state snapshot every 256 tokens, an FP8 KV cache, an fp32 recurrent state
        (served at tp1 only) and the breakable prefill CUDA graph. GSM8K against the FP8-KV MTP
        row, with its acceptance length.
        """
        engine = curated_engine(
            "qwen4-35b-a3b-bf16.yaml",
            enable_chunked_prefill=True,
            max_num_tokens=8192,
            kv_cache_config={
                "dtype": "fp8",
                "mamba_ssm_cache_dtype": "float32",
                "enable_block_reuse": True,
                "mamba_state_config": {"periodic_snapshot_interval": 256},
            },
            **self.BREAKABLE_PREFILL,
        )
        label = "bf16 tp1 mtp3 fp8 kv fp32 state"
        with deferred_checks(label) as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo is None
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
            gsm8k(check, llm, label, self.ACCEPTANCE_TP1_FP8_KV_FP32_STATE)

    @pytest.mark.skip_less_device(4)
    def test_tp4_gsm8k(self):
        """The BF16 deployment split by TP4 (attention and experts) over four GPUs.

        The curated BF16 engine with three MTP drafts; GSM8K with its acceptance length.
        """
        engine = curated_engine("qwen4-35b-a3b-bf16.yaml", tensor_parallel_size=4)
        with deferred_checks("bf16 tp4 mtp3") as check, launch(self.MODEL_PATH, engine) as llm:
            assert llm.args.quant_config.quant_algo is None
            gsm8k(check, llm, "bf16 tp4 mtp3", self.ACCEPTANCE_TP4)
