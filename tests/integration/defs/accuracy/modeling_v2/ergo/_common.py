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
"""One full-model GSM8K protocol for the Ergo SM103 deployments."""

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from ....conftest import llm_models_root
from ...accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    acceptance_length_from_iteration_stats,
    assert_acceptance_length,
)
from .._env import scoped_env_overrides

skip_not_sm103 = pytest.mark.skipif(
    get_sm_version() != 103, reason="These Ergo ModelCores require SM103"
)


class _ErgoTarget(LlmapiAccuracyTestHarness):
    MODEL_NAME = "Amazon-FMR/Ergo"
    MODEL_PATH = f"{llm_models_root()}/Ergo/Ergo"
    DRAFTER_PATH = f"{llm_models_root()}/Ergo/Ergo-dspark"
    DSPARK8_KEY = "ModelingV2ErgoMxfp4Sm103Default::dspark8"

    def _evaluate_gsm8k(
        self,
        monkeypatch: pytest.MonkeyPatch,
        world_size: int,
        attention_dp: bool = False,
        *,
        dspark: bool = False,
        mixed_kv: bool = False,
        **llm_kwargs: object,
    ) -> None:
        # A short response can end inside the thinking span. Grade the final answer with flexible extraction.
        monkeypatch.setattr(GSM8K, "MAX_OUTPUT_LEN", 8192)
        monkeypatch.setitem(GSM8K.EVALUATE_KWARGS, "scores_filter", "exact_match,flexible-extract")
        settings = {MODELING_V2_VALIDATE_ENV: "1"}
        task = GSM8K(self.MODEL_NAME)
        if mixed_kv:
            settings["TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE"] = "fp8"
            # Mixed storage reports no model-wide KV quantization. Apply the existing FP8 DSpark
            # accuracy requirement to this deployment without changing the reference file.
            task = GSM8K(
                self.MODEL_NAME,
                reference=[
                    dict(row, kv_cache_quant_algo=None)
                    for row in task.reference
                    if row.get("spec_dec_algo") == "DSpark"
                    and row.get("kv_cache_quant_algo") == "FP8"
                ],
            )
        with (
            scoped_env_overrides(settings) as rank_env,
            LLM(
                self.MODEL_PATH,
                tensor_parallel_size=world_size,
                moe_tensor_parallel_size=1,
                moe_expert_parallel_size=world_size,
                enable_attention_dp=attention_dp,
                modeling_v2="require",
                env_overrides=rank_env,
                **llm_kwargs,
            ) as llm,
        ):
            task.evaluate(
                llm,
                extra_evaluator_kwargs=dict(apply_chat_template=True, fewshot_as_multiturn=True),
            )
            if dspark:
                # The worker serializes the entire GSM8K iteration history in one RPC.
                stats = llm.get_stats(timeout=30)
                acceptance_length = acceptance_length_from_iteration_stats(stats)
                print(f"[AL] {self.DSPARK8_KEY} acceptance_length = {acceptance_length:.6f}")
                assert_acceptance_length(self.DSPARK8_KEY, acceptance_length)

    def _bf16_gsm8k(
        self, monkeypatch: pytest.MonkeyPatch, world_size: int, attention_dp: bool
    ) -> None:
        self._evaluate_gsm8k(
            monkeypatch,
            world_size,
            attention_dp,
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.7),
            cuda_graph_config=CudaGraphConfig(),
        )
