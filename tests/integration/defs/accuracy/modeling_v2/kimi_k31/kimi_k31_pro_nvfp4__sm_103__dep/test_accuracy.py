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
"""Whole-model gate for the kimi_k31 modeling_v2 target kimi_k31_pro_nvfp4__sm_103__dep.

The NVFP4 checkpoint, sparse-attention recipe and DSpark drafter path are in ``../_common.py``.
"""

import os

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    DeepSeekSparseAttentionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    MoeConfig,
)

from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness
from ..._env import scoped_env_overrides
from .._common import (
    NVFP4_MODEL_NAME,
    NVFP4_PATH,
    _K31Target,
    nvfp4_kv_cache,
    nvfp4_sparse_attention,
    skip_not_sm103,
)


def _dep16_kwargs(speculative_config=None) -> dict:
    """DEP16 NVFP4 deployment on GB300 (SM 10.3) with FP8 KV, FP8 DSA indexer, and BF16 MoE combine."""
    kwargs = dict(
        tensor_parallel_size=16,
        moe_expert_parallel_size=16,
        enable_attention_dp=True,
        modeling_v2="require",
        max_batch_size=8,
        max_num_tokens=8192,
        max_seq_len=8192,
        trust_remote_code=True,
        cuda_graph_config=CudaGraphConfig(max_batch_size=8, enable_padding=True),
        kv_cache_config=KvCacheConfig(**nvfp4_kv_cache()),
        moe_config=MoeConfig(backend="MEGAMOE_CUTEDSL", use_low_precision_moe_combine=False),
        sparse_attention_config=DeepSeekSparseAttentionConfig(**nvfp4_sparse_attention()),
        enable_iter_perf_stats=True,
    )
    if speculative_config is not None:
        kwargs["speculative_config"] = speculative_config
    return kwargs


@skip_not_sm103
@pytest.mark.usefixtures("require_multicast")
class TestModelingV2KimiK31ProNvfp4Sm103Dep(LlmapiAccuracyTestHarness):
    """``kimi_k31_pro_nvfp4__sm_103__dep``: GB300 attention-DP and MoE-EP over 16 ranks."""

    MODEL_NAME = NVFP4_MODEL_NAME
    MODEL_PATH = NVFP4_PATH
    DSPARK_PATH = _K31Target.DSPARK_PATH

    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_mpi_world_size(16)
    @pytest.mark.skip_less_device_memory(250000)
    def test_gsm8k_dspark_dep16(self):
        """GSM8K on DEP16 with standalone GQA DSpark w5 (block rejection sampling)."""
        for path in (self.MODEL_PATH, self.DSPARK_PATH):
            if not os.path.isdir(path):
                pytest.skip(f"Checkpoint not staged at {path}")
        spec_config = DSparkDecodingConfig(
            max_draft_len=5,
            block_size=5,
            speculative_model=self.DSPARK_PATH,
            use_rejection_sampling=True,
            rejection_sample_method="block",
        )
        with (
            scoped_env_overrides({MODELING_V2_VALIDATE_ENV: "1"}) as rank_env,
            LLM(self.MODEL_PATH, env_overrides=rank_env, **_dep16_kwargs(spec_config)) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(llm)
