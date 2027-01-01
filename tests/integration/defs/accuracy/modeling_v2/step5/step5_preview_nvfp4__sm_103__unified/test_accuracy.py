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
"""Whole-model text and image checks for Step-5-Preview-NVFP4 with native BF16 KV."""

import pytest

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from .....conftest import llm_models_root
from ....accuracy_core import GSM8K, MMMU, LlmapiAccuracyTestHarness
from ..._env import scoped_env_overrides

# The target is certified on sm_103 only.
skip_not_sm103 = pytest.mark.skipif(
    get_sm_version() != 103, reason="the step5 modeling_v2 target is certified on sm_103 only"
)

# Check the target's step contract on the first forward, against metadata the
# engine prepared; the flag has to reach the worker ranks.
_VALIDATE = {MODELING_V2_VALIDATE_ENV: "1"}


def _layout(layout_id, world_size, moe_tp_size, moe_ep_size, attention_dp):
    """One parallel layout as a pytest param, with the device count it needs."""
    return pytest.param(
        dict(
            tensor_parallel_size=world_size,
            moe_tensor_parallel_size=moe_tp_size,
            moe_expert_parallel_size=moe_ep_size,
            enable_attention_dp=attention_dp,
        ),
        id=layout_id,
        marks=pytest.mark.skip_less_device(world_size),
    )


# The layouts the target's routing admits (`_LAYOUTS` in models/step5/routing.py).
_TP4 = _layout("tp4", 4, 4, 1, False)
_TEP4 = _layout("tep4", 4, 1, 4, False)
_DEP4 = _layout("dep4", 4, 1, 4, True)
_DEP2 = _layout("dep2", 2, 1, 2, True)

# One GB300 tray: each attention path (heads split across ranks, or whole per
# rank under attention DP) and each expert split (MoE TP, or EP).
_TRAY_LAYOUTS = [_TP4, _TEP4, _DEP4]


class _Step5MMMU(MMMU):
    # The evaluator otherwise sets truncate_prompt_tokens even for short prompts.
    # A token-level cut could split the image spans that Step-5 expands into tiles.
    MAX_INPUT_LEN = None


class TestModelingV2Step5PreviewNvfp4Sm103Unified(LlmapiAccuracyTestHarness):
    """Check GSM8K with chunked prefill, prefix reuse and padded CUDA graphs.

    Few-shot prompts share a prefix across requests. The evaluator averages
    strict match and flexible extraction over the full test split.
    """

    MODEL_NAME = "stepfun-ai/Step-5-Preview-NVFP4"
    MODEL_PATH = f"{llm_models_root()}/Step-5-Preview-NVFP4"

    ENGINE = dict(
        max_seq_len=9216,
        max_batch_size=128,
        max_num_tokens=8192,
        enable_chunked_prefill=True,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=128),
    )

    def _evaluate(
        self, parallel: dict[str, int | bool], *, images: bool = False, **engine: int
    ) -> None:
        with (
            scoped_env_overrides(_VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                kv_cache_config=KvCacheConfig(
                    free_gpu_memory_fraction=0.7, enable_block_reuse=True
                ),
                modeling_v2="require",
                env_overrides=rank_env,
                **{**self.ENGINE, **engine},
                **parallel,
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(llm)
            if images:
                _Step5MMMU(self.MODEL_NAME).evaluate(
                    llm,
                    sampling_params=SamplingParams(
                        max_tokens=MMMU.MAX_OUTPUT_LEN,
                        temperature=0,
                        stop="<|endoftext|>",
                    ),
                )

    @skip_not_sm103
    @pytest.mark.parametrize("parallel", [*_TRAY_LAYOUTS, _DEP2])
    def test_gsm8k(self, parallel: dict[str, int | bool]) -> None:
        """Run each layout as one aggregated deployment with a native BF16 KV cache."""
        # Reuse the TEP4 engine for the image tower and multi-image prompts.
        tep4 = not parallel["enable_attention_dp"] and parallel["moe_expert_parallel_size"] == 4
        self._evaluate(parallel, images=tep4)

    @skip_not_sm103
    @pytest.mark.parametrize("parallel", _TRAY_LAYOUTS)
    def test_gsm8k_chunked_prefill(self, parallel: dict[str, int | bool]) -> None:
        """Check that later chunks can read SWA, sparse keys and summaries across boundaries."""
        self._evaluate(parallel, max_num_tokens=512)
