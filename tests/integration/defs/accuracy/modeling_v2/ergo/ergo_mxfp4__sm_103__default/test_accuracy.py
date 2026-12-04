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
"""Whole-model gate for the Ergo modeling_v2 ModelCore ergo_mxfp4__sm_103__default.

The architecture has no built-in implementation, so ``modeling_v2="require"`` changes
nothing about which model is built; it is passed so that a configuration the route
declines fails here with the route's reason.
"""

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, DSparkDecodingConfig, KvCacheConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness, assert_acceptance_length_for_llm
from ..._env import scoped_env_overrides

skip_not_sm103 = pytest.mark.skipif(
    get_sm_version() != 103,
    reason="ergo_mxfp4__sm_103__default is certified on sm_103 only",
)


class TestModelingV2ErgoMxfp4Sm103Default(LlmapiAccuracyTestHarness):
    """Ergo with MXFP4 routed experts on sm_103, at the layouts its routing admits.

    Four GPUs are one GB300 tray or half a B300 node; eight and sixteen ranks span two and
    four trays.
    """

    MODEL_NAME = "Amazon-FMR/Ergo"
    MODEL_PATH = f"{llm_models_root()}/Ergo/Ergo"
    DRAFTER_PATH = f"{llm_models_root()}/Ergo/Ergo-dspark"

    # The anchor of the DSpark gate. It names the ModelCore and the variant: eight draft tokens
    # a step, the drafter checkpoint's block size.
    DSPARK8_KEY = "ModelingV2ErgoMxfp4Sm103Default::dspark8"

    # Ergo is a reasoning model: it answers after a thinking span and not in the strict
    # "#### N" form, so the protocol applies the chat template (thinking on, the template's
    # default) and gives the model room to reason.
    extra_evaluator_kwargs = {
        "apply_chat_template": True,
        "fewshot_as_multiturn": True,
    }

    def _evaluate_gsm8k(
        self, mocker, world_size=4, attention_dp=False, acceptance_key=None, **llm_kwargs
    ):
        # The stock 256 tokens end inside the thinking span. The score is the flexible
        # extraction: the strict "#### N" match is not the form this model answers in.
        mocker.patch.object(GSM8K, "MAX_OUTPUT_LEN", 8192)
        mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})

        with (
            scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env,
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
            task = GSM8K(self.MODEL_NAME)
            task.evaluate(llm, extra_evaluator_kwargs=self.extra_evaluator_kwargs)
            if acceptance_key is not None:
                assert_acceptance_length_for_llm(acceptance_key, llm)

    @skip_not_sm103
    @pytest.mark.parametrize(
        "world_size, attention_dp",
        [
            pytest.param(4, False, id="tep4", marks=pytest.mark.skip_less_device(4)),
            pytest.param(4, True, id="dep4", marks=pytest.mark.skip_less_device(4)),
            pytest.param(8, False, id="tep8", marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(8, True, id="dep8", marks=pytest.mark.skip_less_mpi_world_size(8)),
            pytest.param(16, True, id="dep16", marks=pytest.mark.skip_less_mpi_world_size(16)),
        ],
    )
    def test_gsm8k(self, mocker, world_size, attention_dp):
        """GSM8K over a bf16 KV cache, without speculative decoding, from CUDA graphs.

        Attention TP and attention DP shard the weights and move the tokens differently, and
        a TP group that spans trays sums over multi-node NVLink.
        """
        self._evaluate_gsm8k(
            mocker,
            world_size=world_size,
            attention_dp=attention_dp,
            kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.7),
            cuda_graph_config=CudaGraphConfig(),
        )

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_dspark8_fp8_kv_gsm8k_and_acceptance(self, mocker):
        """DSpark with the `Ergo-dspark` drafter over an FP8 KV cache, from CUDA graphs.

        Strict acceptance makes a wrong draft slower, not wrong: GSM8K stays green while
        every draft is rejected, so the acceptance length is the gate on the draft path.
        """
        self._evaluate_gsm8k(
            mocker,
            acceptance_key=self.DSPARK8_KEY,
            kv_cache_config=KvCacheConfig(dtype="fp8", free_gpu_memory_fraction=0.7),
            cuda_graph_config=CudaGraphConfig(enable_padding=True),
            speculative_config=DSparkDecodingConfig(
                max_draft_len=8, speculative_model=self.DRAFTER_PATH
            ),
            # The KV cache manager sizes the sliding-window scratch of the drafter's layers by
            # the batch bound: at the default of 2048 sequences it does not fit beside the model.
            max_batch_size=32,
            enable_iter_perf_stats=True,
            max_stats_len=-1,
        )
