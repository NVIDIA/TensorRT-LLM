# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for tensorrt_llm.llmapi.reasoning. Add new code there."""

import warnings

from tensorrt_llm.llmapi.reasoning.base import (BaseReasoningParser,
                                                IdentityReasoningParser,
                                                ReasoningParserResult)
from tensorrt_llm.llmapi.reasoning.beam_harmony_text import \
    BeamHarmonyTextParser
from tensorrt_llm.llmapi.reasoning.deepseek_r1 import DeepSeekR1Parser
from tensorrt_llm.llmapi.reasoning.deepseek_v4 import DeepSeekV4ReasoningParser
from tensorrt_llm.llmapi.reasoning.deepseek_v41 import \
    DeepSeekV41ReasoningParser
from tensorrt_llm.llmapi.reasoning.gemma4 import Gemma4ReasoningParser
from tensorrt_llm.llmapi.reasoning.glm import GlmReasoningParser
from tensorrt_llm.llmapi.reasoning.inkling import InklingReasoningParser
from tensorrt_llm.llmapi.reasoning.kimi_k2 import KimiK2ReasoningParser
from tensorrt_llm.llmapi.reasoning.kimi_k3 import KimiK3ReasoningParser
from tensorrt_llm.llmapi.reasoning.kimi_k31 import KimiK31ReasoningParser
from tensorrt_llm.llmapi.reasoning.minimax_m3 import MiniMaxM3ReasoningParser
from tensorrt_llm.llmapi.reasoning.mistral_large_4 import \
    MistralLarge4ReasoningParser
from tensorrt_llm.llmapi.reasoning.musespark import MuseSparkReasoningParser
from tensorrt_llm.llmapi.reasoning.nemotron_v3 import NemotronV3ReasoningParser
from tensorrt_llm.llmapi.reasoning.poolside_v1 import PoolsideV1ReasoningParser
from tensorrt_llm.llmapi.reasoning.qwen3_5 import Qwen35ReasoningParser
from tensorrt_llm.llmapi.reasoning.qwen4 import Qwen4ReasoningParser
from tensorrt_llm.llmapi.reasoning.registry import (
    MODEL_TYPE_TO_REASONING_PARSER, ReasoningParserFactory,
    detect_auto_reasoning_parser, register_reasoning_parser,
    resolve_auto_reasoning_parser)
from tensorrt_llm.llmapi.reasoning.resolvers import (
    DEEPSEEK_R1_ONLY_MODEL_TYPES, AutoReasoningParserResult)

warnings.warn(
    "tensorrt_llm.llmapi.reasoning_parser has moved to "
    "tensorrt_llm.llmapi.reasoning and will be removed in a future release.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    'ReasoningParserResult', 'BaseReasoningParser', 'IdentityReasoningParser',
    'DeepSeekR1Parser', 'GlmReasoningParser', 'Qwen4ReasoningParser',
    'Qwen35ReasoningParser', 'DeepSeekV4ReasoningParser',
    'DeepSeekV41ReasoningParser', 'PoolsideV1ReasoningParser',
    'MiniMaxM3ReasoningParser', 'NemotronV3ReasoningParser',
    'Gemma4ReasoningParser', 'KimiK2ReasoningParser', 'KimiK3ReasoningParser',
    'BeamHarmonyTextParser', 'KimiK31ReasoningParser',
    'MistralLarge4ReasoningParser', 'MuseSparkReasoningParser',
    'InklingReasoningParser', 'DEEPSEEK_R1_ONLY_MODEL_TYPES',
    'AutoReasoningParserResult', 'register_reasoning_parser',
    'ReasoningParserFactory', 'MODEL_TYPE_TO_REASONING_PARSER',
    'detect_auto_reasoning_parser', 'resolve_auto_reasoning_parser'
]
