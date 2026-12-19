# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GSM8K gate for the MXFP4 Kimi K3 target kimi_k3_mxfp4__sm_107__dep16 (SM107).

Attention DP over 16 ranks and routed experts over EP16, BF16 latent KV cache, no speculative decoding. The two
legs are the two deployments of the target: fine-grained sync on (the default) and off (``TRTLLM_KIMI_K3_FGS=0``).
Both read the same GSM8K reference.
"""

import pytest

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from ....accuracy_core import GSM8K, LlmapiAccuracyTestHarness
from ..._env import scoped_env_overrides
from .._common import _MODEL_NAME, _MODEL_PATH

_SM107_ONLY = pytest.mark.skipif(
    get_sm_version() != 107, reason="This modeling_v2 Kimi K3 target requires SM107."
)

_MAX_BATCH_SIZE = 64


@_SM107_ONLY
@pytest.mark.skip_less_mpi_world_size(16)
@pytest.mark.timeout(10800)
class TestModelingV2KimiK3Mxfp4Sm107Dep16(LlmapiAccuracyTestHarness):
    """Attention DP over 16 ranks with routed experts over EP16."""

    MODEL_NAME = _MODEL_NAME
    MODEL_PATH = _MODEL_PATH

    @pytest.mark.parametrize("fgs", ["1", "0"], ids=["fgs_on", "fgs_off"])
    def test_gsm8k(self, fgs: str) -> None:
        with (
            scoped_env_overrides(
                {MODELING_V2_VALIDATE_ENV: "1", "TRTLLM_ENABLE_PDL": "1", "TRTLLM_KIMI_K3_FGS": fgs}
            ) as rank_env,
            LLM(
                self.MODEL_PATH,
                tensor_parallel_size=16,
                pipeline_parallel_size=1,
                moe_tensor_parallel_size=1,
                moe_expert_parallel_size=16,
                enable_attention_dp=True,
                modeling_v2="require",
                trust_remote_code=True,
                max_batch_size=_MAX_BATCH_SIZE,
                max_num_tokens=8192,
                max_seq_len=8192,
                enable_chunked_prefill=False,
                kv_cache_config=KvCacheConfig(
                    dtype="auto",
                    tokens_per_block=64,
                    enable_block_reuse=False,
                    use_kv_cache_manager_v2=True,
                    mamba_ssm_cache_dtype="float32",
                    free_gpu_memory_fraction=0.5,
                ),
                cuda_graph_config=CudaGraphConfig(
                    batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True
                ),
                env_overrides=rank_env,
            ) as llm,
        ):
            GSM8K(self.MODEL_NAME).evaluate(llm)
