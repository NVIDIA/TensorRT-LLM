# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Optional, Type

from .base_tool_parser import BaseToolParser
from .deepseekv3_parser import DeepSeekV3Parser
from .deepseekv4_parser import DeepSeekV4Parser
from .deepseekv31_parser import DeepSeekV31Parser
from .deepseekv32_parser import DeepSeekV32Parser
from .deepseekv41_parser import DeepSeekV41Parser
from .gemma4_parser import Gemma4ToolParser
from .glm4_parser import Glm4ToolParser
from .glm47_parser import Glm47ToolParser
from .inkling_tool_parser import InklingToolParser
from .kimi_k2_tool_parser import KimiK2ToolParser
from .kimi_k3_tool_parser import KimiK3ToolParser
from .minimax_m2_parser import MiniMaxM2ToolParser
from .minimax_m3_parser import MiniMaxM3ToolParser
from .mistral_large_4_parser import MistralLarge4ToolParser
from .musespark_parser import MuseSparkToolParser
from .poolside_v1_parser import PoolsideV1ToolParser
from .qwen3_coder_parser import Qwen3CoderToolParser, Qwen4ToolParser
from .qwen3_tool_parser import Qwen3ToolParser

MODEL_TYPE_TO_TOOL_PARSER: dict[str, str] = {
    "qwen2": "qwen3",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3",
    "qwen3_5": "qwen3",
    "qwen3_5_moe": "qwen3",
    "qwen3_next": "qwen3",
    "deepseek_v3": "deepseek_v3",
    "deepseek_v32": "deepseek_v32",
    "deepseek_v4": "deepseek_v4",
    "deepseek_v41": "deepseek_v41",
    "deepseek_v41_text": "deepseek_v41",
    "kimi_k2": "kimi_k2",
    "kimi_k25": "kimi_k2",
    "kimi_k3": "kimi_k3",
    "kimi_k31": "kimi_k3",
    "glm4": "glm4",
    "glm4_moe": "glm47",
    "glm4_moe_lite": "glm47",
    "glm_moe_dsa": "glm47",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "inkling2": "inkling",
    "laguna": "poolside_v1",
    "minimax_m3_vl": "minimax_m3",
    "mistral_large_4": "mistral_large_4",
    "muse_spark": "musespark",
    # Nemotron 3.5 Super VL. Its chat template instructs the model to emit
    # the Qwen3-Coder <tool_call><function=...><parameter=...> XML shape,
    # not JSON, so it shares that parser.
    "nemotron_h_omni": "qwen3_coder",
    # Nemotron 3 Nano/Super. Nemotron Nano 2 shares the type but emits
    # <TOOLCALL> JSON, so the chat template decides; see below.
    "nemotron_h": "qwen3_coder",
    "qwen4_moe": "qwen4",
}

# The Qwen3-Coder XML call shape, as Nemotron 3 chat templates write it.
_QWEN3_CODER_FUNCTION_TAG = "<function="


def resolve_auto_tool_parser(model: str) -> Optional[str]:
    """Resolve 'auto' tool parser by reading the model's HF config."""
    config_path = Path(model) / "config.json"
    if not config_path.exists():
        return None

    with open(config_path) as f:
        config = json.load(f)

    model_type = config.get("model_type", "")
    if model_type == "nemotron_h":
        return _resolve_nemotron_h_tool_parser(model)
    return MODEL_TYPE_TO_TOOL_PARSER.get(model_type)


def _resolve_nemotron_h_tool_parser(model: str) -> Optional[str]:
    """Pick ``qwen3_coder`` for Nemotron 3, None for other ``nemotron_h``.

    Nemotron 3 Nano and Super templates have the model call tools in the
    Qwen3-Coder ``<function=...>`` XML shape. Nemotron Nano 2 also reports
    ``nemotron_h`` but uses ``<TOOLCALL>`` JSON, which no parser here reads.
    """
    from tensorrt_llm.llmapi.reasoning_parser import _read_chat_template

    chat_template = _read_chat_template(model)
    if chat_template and _QWEN3_CODER_FUNCTION_TAG in chat_template:
        return MODEL_TYPE_TO_TOOL_PARSER["nemotron_h"]
    return None


class ToolParserFactory:
    parsers: dict[str, Type[BaseToolParser]] = {
        "qwen3": Qwen3ToolParser,
        "qwen3_coder": Qwen3CoderToolParser,
        "qwen4": Qwen4ToolParser,
        "kimi_k2": KimiK2ToolParser,
        "kimi_k3": KimiK3ToolParser,
        "deepseek_v3": DeepSeekV3Parser,
        "deepseek_v31": DeepSeekV31Parser,
        "deepseek_v32": DeepSeekV32Parser,
        "deepseek_v4": DeepSeekV4Parser,
        "deepseek_v41": DeepSeekV41Parser,
        "gemma4": Gemma4ToolParser,
        "inkling": InklingToolParser,
        "glm4": Glm4ToolParser,
        "glm47": Glm47ToolParser,
        "minimax_m2": MiniMaxM2ToolParser,
        "minimax_m3": MiniMaxM3ToolParser,
        "mistral_large_4": MistralLarge4ToolParser,
        "musespark": MuseSparkToolParser,
        "poolside_v1": PoolsideV1ToolParser,
    }

    @staticmethod
    def create_tool_parser(
        tool_parser: str, *, grammar_constrained: bool = False
    ) -> BaseToolParser:
        try:
            tool_parser_class = ToolParserFactory.parsers[tool_parser.lower()]
        except KeyError as e:
            raise ValueError(
                f"Invalid tool_parser: {tool_parser}\n"
                f"Supported parsers: {list(ToolParserFactory.parsers.keys())}"
            ) from e
        parser = tool_parser_class()
        parser.grammar_constrained = grammar_constrained
        return parser
