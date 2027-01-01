# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for tool-parser discovery and the CLI."""

import inspect
import json
import pkgutil
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from tensorrt_llm.commands.serve import serve
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam, FunctionDefinition
from tensorrt_llm.serve.openai_server import _configure_parser_special_token_decoding
from tensorrt_llm.serve.parsers import tool
from tensorrt_llm.serve.parsers.tool import TOOL_PARSERS, ToolParserFactory, register_tool_parser
from tensorrt_llm.serve.parsers.tool.base_tool_parser import BaseToolParser
from tensorrt_llm.serve.parsers.tool.qwen3_tool_parser import Qwen3ToolParser
from tensorrt_llm.serve.parsers.tool.registry import (
    MODEL_TYPE_TO_TOOL_PARSER,
    resolve_auto_tool_parser,
)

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
    assert MODEL_TYPE_TO_TOOL_PARSER["mistral_5_flash"] == "mistral_large_4"
    assert set(MODEL_TYPE_TO_TOOL_PARSER.values()) <= set(TOOL_PARSERS.names())
    assert ToolParserFactory.parsers is TOOL_PARSERS.table


def test_cli(tmp_path: Path) -> None:
    option = next(param for param in serve.params if param.name == "tool_parser")
    assert isinstance(option.type, click.Choice)
    assert list(option.type.choices) == ["auto", *TOOL_PARSERS.names()]
    (tmp_path / "config.json").write_text('{"model_type":"not_a_model"}')
    result = CliRunner().invoke(serve, [str(tmp_path), "--tool_parser", "auto"])
    assert result.exit_code == 2, result.output
    assert ", ".join(TOOL_PARSERS.model_types()) in result.output
    assert str(TOOL_PARSERS.names()) in result.output


def test_cli_custom_module_dirs_runs_before_parser_selection(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"plugin_tool_type"}')
    pkg_name = "plugin_tool_cli_pkg"
    plugin_dir = tmp_path / pkg_name
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text(
        "from tensorrt_llm.serve.parsers.tool import register_tool_parser\n"
        "from tensorrt_llm.serve.parsers.tool.qwen3_tool_parser import Qwen3ToolParser\n"
        "@register_tool_parser('plugin_tool_parser', model_types=('plugin_tool_type',))\n"
        "class PluginToolParser(Qwen3ToolParser):\n"
        "    pass\n"
    )
    stop_sentinel = RuntimeError("stop-after-parser-selection")
    parent_dirs = {str(tmp_path), str(plugin_dir.resolve().parent)}
    for parser_arg in ("plugin_tool_parser", "auto"):
        try:
            with TOOL_PARSERS.isolated():
                assert TOOL_PARSERS.get("plugin_tool_parser") is None
                with patch(
                    "tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                    side_effect=stop_sentinel,
                ):
                    result = CliRunner().invoke(
                        serve,
                        [
                            str(model_dir),
                            "--tool_parser",
                            parser_arg,
                            "--custom_module_dirs",
                            str(plugin_dir),
                        ],
                    )
                assert result.exception is stop_sentinel, result.output
        finally:
            for mod_name in [
                name for name in sys.modules if name == pkg_name or name.startswith(f"{pkg_name}.")
            ]:
                sys.modules.pop(mod_name, None)
            for parent_dir in parent_dirs:
                while parent_dir in sys.path:
                    sys.path.remove(parent_dir)
    with TOOL_PARSERS.isolated():
        invalid = CliRunner().invoke(serve, [str(model_dir), "--tool_parser", "no_such_parser"])
        assert invalid.exit_code == 2, invalid.output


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


def test_register_normalizes_mixed_case_name() -> None:
    with TOOL_PARSERS.isolated():

        @register_tool_parser("MixedCasePlugin", model_types=("mixed_case_tool_model",))
        class MixedCaseToolParser(Qwen3ToolParser):
            needs_raw_special_tokens = True

        assert "mixedcaseplugin" in TOOL_PARSERS.names()
        assert "MixedCasePlugin" not in TOOL_PARSERS.names()
        assert TOOL_PARSERS.resolve("mixed_case_tool_model", "") == "mixedcaseplugin"
        assert isinstance(
            ToolParserFactory.create_tool_parser("MixedCasePlugin"), MixedCaseToolParser
        )
        assert isinstance(
            ToolParserFactory.create_tool_parser("mixedcaseplugin"), MixedCaseToolParser
        )
        params = SamplingParams(spaces_between_special_tokens=True)
        _configure_parser_special_token_decoding(params, None, "MixedCasePlugin", True)
        assert not params.skip_special_tokens


# Tool-call lines from the Hugging Face chat templates of each format.
_QWEN_XML_TEMPLATE = "{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
_QWEN_JSON_TEMPLATE = '{{- \'<tool_call>\\n{"name": "\' }}{{- tool_call.name }}'


@pytest.mark.parametrize(
    ("model_type", "jinja", "tokenizer_template", "expected"),
    [
        # Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints.
        ("qwen3_5", _QWEN_XML_TEMPLATE, None, "qwen3_coder"),
        ("qwen3_5_moe", _QWEN_XML_TEMPLATE, None, "qwen3_coder"),
        ("qwen3_5", None, _QWEN_XML_TEMPLATE, "qwen3_coder"),
        # Qwen3-Coder and Qwen3-Coder-Next checkpoints.
        ("qwen3_moe", _QWEN_XML_TEMPLATE, None, "qwen3_coder"),
        ("qwen3_next", _QWEN_XML_TEMPLATE, None, "qwen3_coder"),
        # Qwen2.5 and Qwen3 checkpoints, and fine-tunes with a JSON template.
        ("qwen2", None, _QWEN_JSON_TEMPLATE, "qwen3"),
        ("qwen3", None, _QWEN_JSON_TEMPLATE, "qwen3"),
        ("qwen3_5", _QWEN_JSON_TEMPLATE, None, "qwen3"),
        ("qwen3_5", "{# <function=x> #}" + _QWEN_JSON_TEMPLATE, None, "qwen3"),
        ("qwen3_5", None, None, "qwen3"),
        # Named templates: "tool_use" has priority over "default".
        (
            "qwen3_5",
            None,
            [
                {"name": "default", "template": _QWEN_JSON_TEMPLATE},
                {"name": "tool_use", "template": _QWEN_XML_TEMPLATE},
            ],
            "qwen3_coder",
        ),
        (
            "qwen3_5",
            None,
            [
                {"name": "default", "template": _QWEN_XML_TEMPLATE},
                {"name": "tool_use", "template": _QWEN_JSON_TEMPLATE},
            ],
            "qwen3",
        ),
        ("qwen3_5", None, [{"name": "tool_use", "template": _QWEN_XML_TEMPLATE}], "qwen3_coder"),
        ("qwen3_5", None, [{"name": "default", "template": _QWEN_XML_TEMPLATE}], "qwen3_coder"),
    ],
)
def test_auto_qwen_tool_parser_follows_chat_template(
    tmp_path: Path, model_type: str, jinja, tokenizer_template, expected: str
) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    if jinja is not None:
        (tmp_path / "chat_template.jinja").write_text(jinja)
    if tokenizer_template is not None:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": tokenizer_template})
        )
    assert resolve_auto_tool_parser(str(tmp_path)) == expected


def test_auto_qwen3_8_tool_parser_returns_tool_calls(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_5"}')
    (tmp_path / "chat_template.jinja").write_text(_QWEN_XML_TEMPLATE)
    parser = ToolParserFactory.create_tool_parser(resolve_auto_tool_parser(str(tmp_path)))
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="get_weather",
                parameters={"type": "object", "properties": {"city": {"type": "string"}}},
            ),
        )
    ]
    text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    result = parser.detect_and_parse(text, tools)
    assert [call.name for call in result.calls] == ["get_weather"]
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}
