# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from tensorrt_llm.llmapi import MTPDecodingConfig

from .....conftest import skip_pre_blackwell
from .._common import ShortcutTextAccuracy, assert_mtp_greedy_matches_ordinary_decode
from .._engine import skip_no_sm10x

pytestmark = [skip_pre_blackwell, skip_no_sm10x, pytest.mark.skip_less_device(4)]


class TestShortcutNvfp4(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    def test_gsm8k(self):
        self.evaluate_gsm8k(tp=4, check_long_context=True)

    @pytest.mark.skip_device_not_contain(["GB200", "GB300"])
    def test_gsm8k_dep4_mtp2_long_context(self) -> None:
        # One load verifies DEP4 attention-DP, MTP2 with FP16 GDP replay, breakable
        # prefill graphs, GSM8K accuracy, acceptance length, and long-context passkey.
        self.evaluate_gsm8k(
            tensor_parallel_size=4,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=4,
            enable_attention_dp=True,
            speculative_config=MTPDecodingConfig(max_draft_len=2),
            enable_iter_perf_stats=True,
            acceptance_key="ModelingV2NemotronShortcutNvfp4::dep4_mtp2_gsm8k",
            check_long_context=True,
            prefill_cuda_graph_backend="breakable",
            prefill_capture_num_tokens=[512, 1024, 2048, 4096],
        )

    @pytest.mark.skip_device_not_contain(["GB200", "GB300"])
    def test_gsm8k_online_eplb(self) -> None:
        # One load verifies NVFP4 online migration, attention DP (dep4), and MTP2 draft migration.
        self.evaluate_gsm8k_online_eplb(
            attention_dp=True,
            speculative_config=MTPDecodingConfig(max_draft_len=2),
            enable_iter_perf_stats=True,
            acceptance_key="ModelingV2NemotronShortcutNvfp4::dep4_mtp2_gsm8k",
        )


def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, record_property: Callable[[str, object], None]
) -> None:
    assert_mtp_greedy_matches_ordinary_decode(model_root, record_property, tp=4)
