# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Registration and automatic selection of tool parsers."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from tensorrt_llm.llmapi._name_registry import NameRegistry, Resolver

if TYPE_CHECKING:
    from .base_tool_parser import BaseToolParser

_Parser = TypeVar("_Parser", bound="BaseToolParser")

# Import order determines the order of choices shown by the CLI.
_BUILTIN_MODULES = (
    "tensorrt_llm.serve.parsers.tool.qwen3_tool_parser",
    "tensorrt_llm.serve.parsers.tool.qwen3_coder_parser",
    "tensorrt_llm.serve.parsers.tool.kimi_k2_tool_parser",
    "tensorrt_llm.serve.parsers.tool.kimi_k3_tool_parser",
    "tensorrt_llm.serve.parsers.tool.deepseekv3_parser",
    "tensorrt_llm.serve.parsers.tool.deepseekv31_parser",
    "tensorrt_llm.serve.parsers.tool.deepseekv32_parser",
    "tensorrt_llm.serve.parsers.tool.deepseekv4_parser",
    "tensorrt_llm.serve.parsers.tool.deepseekv41_parser",
    "tensorrt_llm.serve.parsers.tool.gemma4_parser",
    "tensorrt_llm.serve.parsers.tool.inkling_tool_parser",
    "tensorrt_llm.serve.parsers.tool.glm4_parser",
    "tensorrt_llm.serve.parsers.tool.glm47_parser",
    "tensorrt_llm.serve.parsers.tool.minimax_m2_parser",
    "tensorrt_llm.serve.parsers.tool.minimax_m3_parser",
    "tensorrt_llm.serve.parsers.tool.mistral_large_4_parser",
    "tensorrt_llm.serve.parsers.tool.musespark_parser",
    "tensorrt_llm.serve.parsers.tool.poolside_v1_parser",
    "tensorrt_llm.serve.parsers.tool.ergo_parser",
)
TOOL_PARSERS = NameRegistry["type[BaseToolParser]"](
    "tool parser", builtin_package=__package__, builtin_modules=_BUILTIN_MODULES
)
MODEL_TYPE_TO_TOOL_PARSER = TOOL_PARSERS.model_type_names


def register_tool_parser(
    name: str, *, model_types: Iterable[str] = (), resolver: Resolver | None = None
) -> Callable[[type[_Parser]], type[_Parser]]:
    """Register a tool parser and its optional checkpoint selection rules."""
    normalized_name = name.lower()

    def decorate(cls: type[_Parser]) -> type[_Parser]:
        TOOL_PARSERS.register(
            normalized_name,
            cls,
            origin=f"{cls.__module__}.{cls.__qualname__}",
            model_types=model_types,
            resolver=resolver,
        )
        return cls

    return decorate


def resolve_auto_tool_parser(model: str) -> str | None:
    """Resolve 'auto' tool parser by reading the model's HF config."""
    config_path = Path(model) / "config.json"
    if not config_path.exists():
        return None

    with open(config_path) as f:
        config = json.load(f)

    model_type = config.get("model_type", "")
    return TOOL_PARSERS.resolve(model_type, model)
