# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Require review of changes to parser names excluded from telemetry."""

import pytest

from tensorrt_llm.llmapi.llm_args import BaseLlmArgs
from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
from tensorrt_llm.usage.llmapi_config import _get_telemetry_metadata

pytestmark = pytest.mark.cpu_only

KNOWN_UNREPORTED = {
    "beam_harmony_text",
    "deepseek_v4",
    "deepseek_v41",
    "glm",
    "glm45",
    "glm47",
    "glm_moe_dsa",
    "inkling",
    "kimi_k3",
    "kimi_k31",
    "minimax_m3",
    "mistral_large_4",
    "musespark",
    "nemotron-v3",
    "qwen4",
}


def test_unreported_reasoning_parsers() -> None:
    metadata = _get_telemetry_metadata(BaseLlmArgs.model_fields["reasoning_parser"])
    assert metadata is not None
    unreported = set(ReasoningParserFactory.keys()) - set(metadata["allowed_values"])
    assert unreported == KNOWN_UNREPORTED, (
        "Review the reasoning_parser telemetry allow-list and KNOWN_UNREPORTED "
        "with the usage telemetry owners."
    )
