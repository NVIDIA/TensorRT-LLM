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
"""Whole-model gate for the deepseek_v41 modeling_v2 target flash_mxfp4__sm_120__tp4_moe_tp2_ep2.

The harness is in ``../_common.py``.
"""

import pytest

from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MoeConfig

from .....conftest import llm_models_root
from ....accuracy_core import assert_kv_cache_reuse_for_llm
from .._common import _DeepseekV41Gate, skip_not_sm120


class TestModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2(_DeepseekV41Gate):
    """deepseek-v4.1-flash (native release, MXFP4 experts) / sm_120 / tp4, MoE tp2 x ep2.

    One node of four RTX PRO 6000. The decode CUDA graphs cover 1..128 rows and the batch reaches 128, so the
    concurrent GSM8K requests run every decode token-count range the target serves, from one row to 128.
    """

    MODEL_PATH = f"{llm_models_root()}/DeepSeek-V4.1-Flash"
    # The target selects with the engine's exact top-k.
    SPARSE_ATTENTION_CONFIG = {"algorithm": "csa2"}

    @staticmethod
    def _engine(kv_cache_config, max_seq_len=8192, graph_batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128)):
        return dict(
            tensor_parallel_size=4,
            moe_expert_parallel_size=2,
            enable_attention_dp=False,
            moe_config=MoeConfig(backend="CUTLASS"),
            cuda_graph_config=CudaGraphConfig(
                batch_sizes=list(graph_batch_sizes), enable_padding=True
            ),
            max_batch_size=max(graph_batch_sizes),
            max_num_tokens=8192,
            max_seq_len=max_seq_len,
            kv_cache_config=kv_cache_config,
        )

    @skip_not_sm120
    @pytest.mark.skip_less_device(4)
    @pytest.mark.timeout(7200)
    def test_gsm8k(self, mocker):
        self._gsm8k(
            mocker,
            **self._engine(
                KvCacheConfig(
                    dtype="fp8_ds_mla",
                    tokens_per_block=128,
                    enable_block_reuse=False,
                    free_gpu_memory_fraction=0.5,
                )
            ),
        )

    @skip_not_sm120
    @pytest.mark.skip_less_device(4)
    @pytest.mark.timeout(3600)
    def test_block_reuse_encoder_recovery(self):
        """A repeated prompt with KV block reuse reuses blocks and produces the cold request's tokens.

        The warm request claims the cached prefix and recovers its Encoder rows (`csa2_encoder_recovery`) before its
        chunk. 34,816 tokens is the prompt that faulted before the ratio-2 compressor started each request at its
        owner start (`test_modeling_v2_replay_compression.py` covers that arithmetic on the CPU). The host KV tier is
        off: on a node whose IOMMU is in translated mode, its fill fails in the shared KV cache manager.
        """
        kv_cache_config = KvCacheConfig(
            dtype="fp8_ds_mla",
            tokens_per_block=128,
            enable_block_reuse=True,
            host_cache_size=0,
            free_gpu_memory_fraction=0.5,
        )
        with self._llm(
            **self._engine(kv_cache_config, max_seq_len=36864, graph_batch_sizes=(1,))
        ) as llm:
            # Counting text: its continuation is certain, so the cold and warm greedy tokens agree only if the warm
            # request attends over the recovered prefix correctly.
            text = " ".join(str(i) for i in range(30000))
            prompt = llm.tokenizer.encode(text, add_special_tokens=False)[:34816]
            assert len(prompt) == 34816
            assert_kv_cache_reuse_for_llm(llm, prompt)
