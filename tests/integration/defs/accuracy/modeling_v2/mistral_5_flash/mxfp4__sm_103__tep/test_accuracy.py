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
"""Whole-model accuracy gate for ``mistral_5_flash`` target ``mxfp4__sm_103__tep``.

Covers boot and greedy text generation, MTP speculative acceptance, GSM8K (5-shot and
24-shot long-context), MMMU multimodal accuracy, guided decoding, and >2048-token passkey
retrieval on GB300 (SM103) attention-TP / TEP deployments.
"""

from __future__ import annotations

import pytest

from tensorrt_llm._utils import get_sm_version

from .._common import (
    PROFILES,
    _Mistral5FlashTarget,
    pytest_generate_tests,  # noqa: F401
)

skip_not_sm103 = pytest.mark.skipif(
    get_sm_version() != 103,
    reason="mistral_5_flash mxfp4__sm_103__tep target requires GB300 (SM103) GPUs",
)


class TestModelingV2Mistral5FlashMxfp4Sm103Tep(_Mistral5FlashTarget):
    """Mistral 5 Flash MXFP4 / sm_103 / TEP target gate."""

    pytestmark = skip_not_sm103

    DEPLOYMENTS = {
        "test_accuracy": ("tep4", "tp4", "tep8"),
        "test_llguidance": ("tep4", "tep8"),
        "test_boot_smoke": ("tep4", "tep8"),
        "test_mtp_acceptance_smoke": ("tep4", "tep8"),
        "test_gsm8k": ("tp4", "tep4", "tep8"),
        "test_mmmu": ("tep4", "tep8"),
        "test_long_context_passkey_sparse_topk": ("tep4", "tep8", "tep8_long"),
        "test_gsm8k_24shot_sparse_topk": ("tep4", "tep8"),
    }

    @pytest.mark.timeout(7200)
    @pytest.mark.skip_less_device(4)
    @pytest.mark.parametrize("profile", PROFILES)
    def test_accuracy(self, deployment, profile, tmp_path):
        self._test_accuracy(deployment, profile, tmp_path)

    @pytest.mark.timeout(2700)
    @pytest.mark.skip_less_device(4)
    def test_llguidance(self, deployment, tmp_path):
        self._test_llguidance(deployment, tmp_path)

    @pytest.mark.timeout(1800)
    @pytest.mark.skip_less_device(4)
    def test_boot_smoke(self, deployment):
        self._test_boot_smoke(deployment)

    @pytest.mark.timeout(2400)
    @pytest.mark.skip_less_device(4)
    def test_mtp_acceptance_smoke(self, deployment, tmp_path):
        self._test_mtp_acceptance_smoke(deployment, tmp_path)

    @pytest.mark.timeout(5400)
    @pytest.mark.skip_less_device(4)
    def test_gsm8k(self, deployment):
        self._test_gsm8k(deployment, num_fewshot=5, reasoning_effort="low")

    @pytest.mark.timeout(7200)
    @pytest.mark.skip_less_device(4)
    def test_mmmu(self, deployment, tmp_path):
        self._test_mmmu(deployment, tmp_path, reasoning_effort="low", run_panel=True)

    @pytest.mark.timeout(3600)
    @pytest.mark.skip_less_device(4)
    def test_long_context_passkey_sparse_topk(self, deployment):
        self._test_long_context_passkey(deployment)

    @pytest.mark.timeout(7200)
    @pytest.mark.skip_less_device(4)
    def test_gsm8k_24shot_sparse_topk(self, deployment):
        self._test_gsm8k(
            deployment,
            num_fewshot=24,
            reasoning_effort="low",
            require_sparse_topk=True,
        )
