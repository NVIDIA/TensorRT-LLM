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
"""Four-tray TEP16 with one request and mixed global target KV storage."""

import pytest

from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    PrefillCudaGraphBackend,
)

from .._common import _ErgoTarget, skip_not_sm103


class TestModelingV2ErgoMxfp4Sm103Tep16(_ErgoTarget):
    DSPARK8_KEY = "ModelingV2ErgoMxfp4Sm103Tep16::dspark8"

    @skip_not_sm103
    @pytest.mark.skip_less_mpi_world_size(16)
    def test_dspark8_gsm8k_and_acceptance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._evaluate_gsm8k(
            monkeypatch,
            16,
            dspark=True,
            mixed_kv=True,
            attn_backend="TRTLLM",
            max_batch_size=1,
            max_num_tokens=8192,
            max_seq_len=16384,
            enable_chunked_prefill=True,
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
            prefill_capture_num_tokens=[1024, 2048, 4096],
            cuda_graph_config=CudaGraphConfig(batch_sizes=[1], enable_padding=True),
            kv_cache_config=KvCacheConfig(
                free_gpu_memory_fraction=0.7,
                use_kv_cache_manager_v2=True,
                tokens_per_block=32,
                enable_swa_scratch_reuse=False,
                enable_kv_pool_rebalance=False,
            ),
            speculative_config=DSparkDecodingConfig(
                max_draft_len=8,
                speculative_model=self.DRAFTER_PATH,
                attention_backend="TRTLLM",
            ),
            enable_iter_perf_stats=True,
            max_stats_len=-1,
        )
