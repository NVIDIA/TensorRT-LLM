# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model accuracy gate for ``mistral_5_flash`` target ``mxfp4__sm_10x__default``.

Covers boot and greedy text generation, MTP speculative acceptance, GSM8K (5-shot and
24-shot long-context), MMMU multimodal accuracy, and >2048-token passkey retrieval with
explicit ``sparse_topk_exceeded`` verification.
"""

from __future__ import annotations

import pytest

from .._common import (
    PROFILES,
    _Mistral5FlashTarget,
    pytest_generate_tests,  # noqa: F401
    skip_not_sm10x,
)


class TestModelingV2Mistral5FlashMxfp4Sm10xDefault(_Mistral5FlashTarget):
    """Mistral 5 Flash MXFP4 / sm_10x / default target gate."""

    pytestmark = skip_not_sm10x

    DEPLOYMENTS = {
        "test_accuracy": ("tep4", "dep4", "tp4", "tep8", "dep8"),
        "test_llguidance": ("tep4", "tp4", "tep8"),
        "test_boot_smoke": ("tep4", "tep8"),
        "test_mtp_acceptance_smoke": ("tep4", "dep4", "tep8", "dep8"),
        "test_gsm8k": ("tp4", "tep4", "dep4", "tep8"),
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
