# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from tensorrt_llm.llmapi import MTPDecodingConfig

from .....conftest import skip_no_hopper
from .._common import ShortcutTextAccuracy
from .._engine import hopper_quantized_tp_params

pytestmark = skip_no_hopper


class TestShortcutMxfp8Sm90(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/mxfp8"

    @pytest.mark.parametrize("tp", hopper_quantized_tp_params())
    def test_gsm8k(self, tp: int):
        self.evaluate_gsm8k(tp=tp)

    @pytest.mark.parametrize(
        "tp", [param for param in hopper_quantized_tp_params() if param.id == "tp4"]
    )
    def test_gsm8k_mtp(self, tp: int):
        # Attention TP4 with MoE TP4 and six MTP draft tokens of a fixed length. Routing selects
        # the W8A8 recipe and the chunked GDP prefill of this ModelCore only for this deployment.
        self.evaluate_gsm8k(
            tp=tp,
            moe_tensor_parallel_size=4,
            moe_expert_parallel_size=1,
            speculative_config=MTPDecodingConfig(max_draft_len=6),
        )
