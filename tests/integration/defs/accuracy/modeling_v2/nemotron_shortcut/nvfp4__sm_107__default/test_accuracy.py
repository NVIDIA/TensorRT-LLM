# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm.llmapi import MTPDecodingConfig

from .....conftest import skip_pre_blackwell
from .._common import ShortcutTextAccuracy

skip_no_sm107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Requires Rubin SM107 GPU",
)

pytestmark = [skip_pre_blackwell, skip_no_sm107, pytest.mark.skip_less_device(4)]


class TestShortcutNvfp4Sm107(ShortcutTextAccuracy):
    MODEL_NAME = "nemotron_shortcut/nvfp4"

    def test_gsm8k_dep4_mtp3_long_context(self) -> None:
        # One load verifies DEP4 attention-DP, MTP3 with FP16 GDP replay, breakable
        # prefill graphs, GSM8K accuracy, acceptance length, and long-context passkey.
        self.evaluate_gsm8k(
            tensor_parallel_size=4,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=4,
            enable_attention_dp=True,
            speculative_config=MTPDecodingConfig(max_draft_len=3),
            enable_iter_perf_stats=True,
            max_stats_len=-1,
            per_request_spec_decode_stats=True,
            check_third_draft=True,
            acceptance_key="ModelingV2NemotronShortcutNvfp4Sm107::dep4_mtp3_gsm8k",
            check_long_context=True,
            prefill_cuda_graph_backend="breakable",
            prefill_capture_num_tokens=[512, 1024, 2048, 4096],
        )
