# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reasoning parser discovery and selection contracts."""

import inspect
import pkgutil
from importlib import import_module
from pathlib import Path

import pytest
from click.testing import CliRunner

from tensorrt_llm.commands.serve import serve
from tensorrt_llm.llmapi import reasoning
from tensorrt_llm.llmapi.reasoning import (
    REASONING_PARSERS,
    BaseReasoningParser,
    IdentityReasoningParser,
    ReasoningParserFactory,
    register_reasoning_parser,
)
from tensorrt_llm.llmapi.reasoning.registry import MODEL_TYPE_TO_REASONING_PARSER

pytestmark = pytest.mark.cpu_only


def test_parser_discovery() -> None:
    REASONING_PARSERS.load_builtins()
    registered = {cls for cls, _ in REASONING_PARSERS.table.values()}
    for info in pkgutil.iter_modules(reasoning.__path__, reasoning.__name__ + "."):
        for cls in vars(import_module(info.name)).values():
            if (
                inspect.isclass(cls)
                and cls.__module__ == info.name
                and issubclass(cls, BaseReasoningParser)
                and cls is not IdentityReasoningParser
                and not inspect.isabstract(cls)
            ):
                assert info.name in REASONING_PARSERS.builtin_modules, (
                    f"Add {info.name} to _BUILTIN_MODULES"
                )
                assert cls in registered, f"Add @register_reasoning_parser to {cls}"
    assert MODEL_TYPE_TO_REASONING_PARSER is REASONING_PARSERS.model_type_names
    assert set(MODEL_TYPE_TO_REASONING_PARSER.values()) <= set(ReasoningParserFactory.keys())


def test_cli(tmp_path: Path) -> None:
    option = next(param for param in serve.params if param.name == "reasoning_parser")
    assert list(option.type.choices) == ["auto", *REASONING_PARSERS.names()]
    (tmp_path / "config.json").write_text('{"model_type":"not_a_model"}')
    result = CliRunner().invoke(serve, [str(tmp_path), "--reasoning_parser", "auto"])
    assert result.exit_code == 2, result.output
    assert all(name in result.output for name in REASONING_PARSERS.model_types())
    assert str(REASONING_PARSERS.names()) in result.output


def test_override_before_first_lookup() -> None:
    with REASONING_PARSERS.isolated(fresh=True):
        assert not REASONING_PARSERS.table

        @register_reasoning_parser("qwen3", "custom", model_types=("custom_type",))
        class Custom(IdentityReasoningParser):
            needs_raw_special_tokens = True
            compact_special_tokens = True

        assert isinstance(ReasoningParserFactory.create_reasoning_parser("qwen3"), Custom)
        assert REASONING_PARSERS.resolve("custom_type", "") == "qwen3"
        assert ReasoningParserFactory.compacts_special_tokens("custom")
        assert REASONING_PARSERS.has_resolver("qwen3")
        assert REASONING_PARSERS.resolve("deepseek_v32", "DeepSeek-R1") == "deepseek-r1"
        assert REASONING_PARSERS.resolve("deepseek_v32", "DeepSeek-V3") is None
