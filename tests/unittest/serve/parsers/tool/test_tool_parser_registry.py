# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for tool-parser discovery and the CLI."""

import inspect
import pkgutil
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from tensorrt_llm.commands.serve import serve
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_server import _configure_parser_special_token_decoding
from tensorrt_llm.serve.parsers import tool
from tensorrt_llm.serve.parsers.tool import TOOL_PARSERS, ToolParserFactory, register_tool_parser
from tensorrt_llm.serve.parsers.tool.base_tool_parser import BaseToolParser
from tensorrt_llm.serve.parsers.tool.qwen3_tool_parser import Qwen3ToolParser
from tensorrt_llm.serve.parsers.tool.registry import MODEL_TYPE_TO_TOOL_PARSER

pytestmark = pytest.mark.cpu_only


def test_parser_discovery() -> None:
    for info in pkgutil.iter_modules(tool.__path__, tool.__name__ + "."):
        module = import_module(info.name)
        for cls in vars(module).values():
            if (
                inspect.isclass(cls)
                and cls.__module__ == info.name
                and issubclass(cls, BaseToolParser)
                and not inspect.isabstract(cls)
            ):
                assert info.name in TOOL_PARSERS.builtin_modules, (
                    f"Add {info.name} to _BUILTIN_MODULES"
                )
                assert cls in TOOL_PARSERS.table.values(), f"Add @register_tool_parser to {cls}"
    assert MODEL_TYPE_TO_TOOL_PARSER is TOOL_PARSERS.model_type_names
    assert set(MODEL_TYPE_TO_TOOL_PARSER.values()) <= set(TOOL_PARSERS.names())
    assert ToolParserFactory.parsers is TOOL_PARSERS.table


def test_cli(tmp_path: Path) -> None:
    option = next(param for param in serve.params if param.name == "tool_parser")
    assert list(option.type.choices) == ["auto", *TOOL_PARSERS.names()]
    (tmp_path / "config.json").write_text('{"model_type":"not_a_model"}')
    result = CliRunner().invoke(serve, [str(tmp_path), "--tool_parser", "auto"])
    assert result.exit_code == 2, result.output
    assert ", ".join(TOOL_PARSERS.model_types()) in result.output
    assert str(TOOL_PARSERS.names()) in result.output


def test_override_before_first_lookup() -> None:
    module = sys.modules[Qwen3ToolParser.__module__]
    table = ToolParserFactory.parsers
    with TOOL_PARSERS.isolated(fresh=True):
        assert not table

        @register_tool_parser("qwen3")
        class Custom(Qwen3ToolParser):
            pass

        assert TOOL_PARSERS.get("qwen3") is Custom
        assert not TOOL_PARSERS.is_builtin("qwen3")
        assert TOOL_PARSERS.resolve("qwen2", "") == "qwen3"
        assert sys.modules[module.__name__] is not module
    assert sys.modules[module.__name__] is module
    assert table is TOOL_PARSERS.table
    assert table["qwen3"] is Qwen3ToolParser


def test_legacy_registration_and_decoding_flags() -> None:
    class Compact(Qwen3ToolParser):
        needs_raw_special_tokens = True
        needs_compact_special_tokens = True

    class Raw:
        needs_raw_special_tokens = True

    with patch.dict(ToolParserFactory.parsers, {"custom": Compact, "raw": Raw}):
        assert isinstance(ToolParserFactory.create_tool_parser("CUSTOM"), Compact)
        for name in ("custom", "raw"):
            params = SamplingParams(spaces_between_special_tokens=True)
            _configure_parser_special_token_decoding(params, None, name, True)
            assert not params.skip_special_tokens
            assert params.spaces_between_special_tokens == (name == "raw")
