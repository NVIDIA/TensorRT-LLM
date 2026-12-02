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
"""GSM8K gates for the hyv4_flash target on sm_103, one model load per deployment.

tp4, dep4 and tep8 run the core. tep4 runs it with chunked prefill and KV block reuse, with DFly2
(which also gates the acceptance length), and with an FP8 KV cache.
"""

import pytest

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.quantization import QuantAlgo

from .....conftest import llm_models_root
from ....accuracy_core import (
    GSM8K,
    LlmapiAccuracyTestHarness,
    assert_acceptance_length_for_llm,
    assert_kv_cache_reuse_for_llm,
)
from ..._env import scoped_env_overrides
from ._common import (
    DEP4,
    GSM8K_EVALUATOR_KWARGS,
    KV_CACHE_FRACTION,
    TEP4,
    TEP8,
    TP4,
    VALIDATE,
    assert_target_engine,
    dfly2,
    engine,
    sampling,
    skip_not_sm103,
)


@pytest.fixture(autouse=True)
def _score_flexible_extract(mocker):
    """The reference rows are flexible-extract scores; the checkpoint seldom writes ``#### N``."""
    mocker.patch.dict(GSM8K.EVALUATE_KWARGS, {"scores_filter": "exact_match,flexible-extract"})


# The core at the layouts no feature test covers; tep4 runs under each feature test below.
_LAYOUTS = [
    pytest.param(TP4, id="tp4", marks=pytest.mark.skip_less_device(4)),
    pytest.param(DEP4, id="dep4", marks=pytest.mark.skip_less_device(4)),
    pytest.param(TEP8, id="tep8", marks=pytest.mark.skip_less_mpi_world_size(8)),
]

# The Engram tables live in host memory beside the weights.
_HOST_MEMORY_MB = 204800

# Token ids no GSM8K prompt starts with, so the cold run reuses nothing. 513 tokens: with 512-token
# chunks the cold run computes the last prompt row alone over 512 cached tokens, the same step the
# warm run takes after reusing the first 512. Steps with other row counts pick other GEMM, MoE and
# attention kernels, and their rounding can change a greedy token, so equal shapes are what make
# identical tokens the expected result.
_REUSE_PROMPT = list(range(2000, 2513))


class TestModelingV2Hy4FlashFp8Sm103Default(LlmapiAccuracyTestHarness):
    MODEL_NAME = "tencent/Hy4-flash-FP8"
    MODEL_PATH = f"{llm_models_root()}/Hy4-flash-FP8"
    ACCEPTANCE_KEY = "ModelingV2Hy4FlashFp8Sm103Default::dfly2_w5"

    def _evaluate(self, llm) -> float:
        return GSM8K(self.MODEL_NAME).evaluate(
            llm, extra_evaluator_kwargs=GSM8K_EVALUATOR_KWARGS, sampling_params=sampling()
        )

    @skip_not_sm103
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(_HOST_MEMORY_MB)
    @pytest.mark.parametrize("parallel", _LAYOUTS)
    def test_gsm8k(self, parallel):
        with (
            scoped_env_overrides(VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                env_overrides=rank_env,
                **engine(),
                **parallel,
            ) as llm,
        ):
            assert_target_engine(llm)
            self._evaluate(llm)

    @skip_not_sm103
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(_HOST_MEMORY_MB)
    def test_chunked_reuse_gsm8k(self):
        """Chunked prefill and KV block reuse in one deployment.

        512-token chunks make most prompts prefill over several steps. Reuse is checked on a
        repeated prompt before GSM8K's shared few-shot prefixes reuse blocks.
        """
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=KV_CACHE_FRACTION, enable_block_reuse=True
        )
        with (
            scoped_env_overrides(VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                env_overrides=rank_env,
                **engine(
                    enable_chunked_prefill=True,
                    max_num_tokens=512,
                    kv_cache_config=kv_cache_config,
                ),
                **TEP4,
            ) as llm,
        ):
            assert_target_engine(llm)
            assert_kv_cache_reuse_for_llm(llm, _REUSE_PROMPT)
            self._evaluate(llm)

    @skip_not_sm103
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(_HOST_MEMORY_MB)
    def test_dflash_gsm8k(self):
        with (
            scoped_env_overrides(VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                env_overrides=rank_env,
                speculative_config=dfly2(),
                max_stats_len=-1,
                enable_iter_perf_stats=True,
                **engine(),
                **TEP4,
            ) as llm,
        ):
            assert_target_engine(llm)
            self._evaluate(llm)
            assert_acceptance_length_for_llm(self.ACCEPTANCE_KEY, llm)

    @skip_not_sm103
    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(145000)
    @pytest.mark.skip_less_host_memory(_HOST_MEMORY_MB)
    def test_kv_fp8_gsm8k(self):
        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=KV_CACHE_FRACTION, enable_block_reuse=False, dtype="fp8"
        )
        with (
            scoped_env_overrides(VALIDATE) as rank_env,
            LLM(
                self.MODEL_PATH,
                modeling_v2="require",
                env_overrides=rank_env,
                **engine(kv_cache_config=kv_cache_config),
                **TEP4,
            ) as llm,
        ):
            assert_target_engine(llm)
            assert llm.args.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
            self._evaluate(llm)
