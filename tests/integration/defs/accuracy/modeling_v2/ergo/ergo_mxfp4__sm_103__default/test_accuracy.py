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
"""One-tray Ergo accuracy and acceptance checks."""

import pytest

from tensorrt_llm.llmapi import CudaGraphConfig, DSparkDecodingConfig, KvCacheConfig

from .._common import _ErgoTarget, skip_not_sm103


class TestModelingV2ErgoMxfp4Sm103Default(_ErgoTarget):
    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("attention_dp", [False, True], ids=["tep4", "dep4"])
    def test_gsm8k(self, monkeypatch: pytest.MonkeyPatch, attention_dp: bool) -> None:
        self._bf16_gsm8k(monkeypatch, 4, attention_dp)

    @skip_not_sm103
    @pytest.mark.skip_less_device(4)
    def test_dspark8_fp8_kv_gsm8k_and_acceptance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._evaluate_gsm8k(
            monkeypatch,
            4,
            dspark=True,
            kv_cache_config=KvCacheConfig(dtype="fp8", free_gpu_memory_fraction=0.7),
            cuda_graph_config=CudaGraphConfig(enable_padding=True),
            speculative_config=DSparkDecodingConfig(
                max_draft_len=8, speculative_model=self.DRAFTER_PATH
            ),
            max_batch_size=32,
            enable_iter_perf_stats=True,
            max_stats_len=-1,
        )
