# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from pathlib import Path

import pytest

from tensorrt_llm.llmapi import MTPDecodingConfig

from .....conftest import skip_no_hopper
from .._common import ShortcutTextAccuracy, assert_mtp_greedy_matches_ordinary_decode
from .._engine import H200_OR_BLACKWELL_MEMORY_MB, hopper_quantized_tp_params

pytestmark = skip_no_hopper


class TestShortcutNvfp4Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    @pytest.mark.parametrize("tp", hopper_quantized_tp_params())
    def test_gsm8k(self, tp: int):
        self.evaluate_gsm8k(tp=tp, check_long_context=True)

    @pytest.mark.skip_less_device(4)
    @pytest.mark.skip_less_device_memory(H200_OR_BLACKWELL_MEMORY_MB)
    def test_gsm8k_tp4_mtp4_rejection(self) -> None:
        # One load verifies MTP4 with standard rejection sampling at TP4 (MoE TP4): GSM8K accuracy
        # and acceptance length. GSM8K decodes greedily, so it does not check the acceptance rule
        # of sampled requests.
        self.evaluate_gsm8k(
            tp=4,
            moe_tensor_parallel_size=4,
            moe_expert_parallel_size=1,
            speculative_config=MTPDecodingConfig(
                max_draft_len=4,
                use_rejection_sampling=True,
                rejection_sample_method="standard",
            ),
            enable_iter_perf_stats=True,
            acceptance_key="ModelingV2NemotronShortcutNvfp4Sm90::tp4_mtp4_rejection_gsm8k",
        )


@pytest.mark.parametrize("tp", hopper_quantized_tp_params())
def test_mtp_greedy_matches_ordinary_decode(
    model_root: Path, tp: int, record_property: Callable[[str, object], None]
) -> None:
    assert_mtp_greedy_matches_ordinary_decode(model_root, record_property, tp=tp)
