# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reasoning parser discovery and selection contracts."""

import inspect
import pkgutil
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import click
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
    assert MODEL_TYPE_TO_REASONING_PARSER["mistral_5_flash"] == "mistral_large_4"
    assert set(MODEL_TYPE_TO_REASONING_PARSER.values()) <= set(ReasoningParserFactory.keys())


def test_cli(tmp_path: Path) -> None:
    option = next(param for param in serve.params if param.name == "reasoning_parser")
    assert isinstance(option.type, click.Choice)
    assert list(option.type.choices) == ["auto", *REASONING_PARSERS.names()]
    (tmp_path / "config.json").write_text('{"model_type":"not_a_model"}')
    result = CliRunner().invoke(serve, [str(tmp_path), "--reasoning_parser", "auto"])
    assert result.exit_code == 2, result.output
    assert all(name in result.output for name in REASONING_PARSERS.model_types())
    assert str(REASONING_PARSERS.names()) in result.output


def test_cli_custom_module_dirs_runs_before_parser_selection(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"plugin_reason_type"}')
    pkg_name = "plugin_reasoning_cli_pkg"
    plugin_dir = tmp_path / pkg_name
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text(
        "from tensorrt_llm.llmapi.reasoning import IdentityReasoningParser, register_reasoning_parser\n"
        "@register_reasoning_parser('plugin_reasoner', model_types=('plugin_reason_type',))\n"
        "class PluginReasoner(IdentityReasoningParser):\n"
        "    pass\n"
    )
    stop_sentinel = RuntimeError("stop-after-parser-selection")
    parent_dirs = {str(tmp_path), str(plugin_dir.resolve().parent)}
    for parser_arg in ("plugin_reasoner", "auto"):
        try:
            with REASONING_PARSERS.isolated():
                assert REASONING_PARSERS.get("plugin_reasoner") is None
                with patch(
                    "tensorrt_llm.commands.serve.get_is_diffusion_only_model",
                    side_effect=stop_sentinel,
                ):
                    result = CliRunner().invoke(
                        serve,
                        [
                            str(model_dir),
                            "--reasoning_parser",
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
    with REASONING_PARSERS.isolated():
        invalid = CliRunner().invoke(
            serve, [str(model_dir), "--reasoning_parser", "no_such_parser"]
        )
        assert invalid.exit_code == 2, invalid.output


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
        assert ReasoningParserFactory.needs_raw_special_tokens("custom")
        assert REASONING_PARSERS.has_resolver("qwen3")
        assert REASONING_PARSERS.resolve("deepseek_v32", "DeepSeek-R1") == "deepseek-r1"
        assert REASONING_PARSERS.resolve("deepseek_v32", "DeepSeek-V3") is None
    restored = REASONING_PARSERS.get("qwen3")
    assert restored is not None and restored[0] is not Custom
    assert REASONING_PARSERS.get("custom") is None


def test_legacy_register_forwards_resolver_and_model_types() -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        from tensorrt_llm.llmapi.reasoning_parser import (
            register_reasoning_parser as legacy_register,
        )

    sentinel_resolver = object()
    sentinel_models = ("legacy_a",)
    with REASONING_PARSERS.isolated():

        @legacy_register(
            "legacy_kw_parser",
            resolver=sentinel_resolver,
            model_types=sentinel_models,
        )
        class LegacyKwParser(IdentityReasoningParser):
            def __init__(self, *, resolver, model_types=(), chat_template_kwargs=None):
                super().__init__(chat_template_kwargs=chat_template_kwargs)
                self.resolver = resolver
                self.model_types = model_types

        created = ReasoningParserFactory.create_reasoning_parser("legacy_kw_parser")
        assert isinstance(created, LegacyKwParser)
        assert created.resolver is sentinel_resolver
        assert created.model_types == sentinel_models

        def callback(model_path: str) -> str:
            return model_path

        @legacy_register("legacy_varkw_parser", resolver=callback)
        class LegacyVarKwParser(IdentityReasoningParser):
            def __init__(self, **kwargs):
                self.resolver = kwargs.pop("resolver")
                super().__init__(**kwargs)

        created_var = ReasoningParserFactory.create_reasoning_parser("legacy_varkw_parser")
        assert isinstance(created_var, LegacyVarKwParser)
        assert created_var.resolver is callback

        @register_reasoning_parser(
            "modern_opt_resolver",
            model_types=("modern_opt_type",),
            resolver=lambda _path: "other_target",
        )
        class ModernOptResolver(IdentityReasoningParser):
            def __init__(self, *, resolver=None, chat_template_kwargs=None):
                super().__init__(chat_template_kwargs=chat_template_kwargs)
                self.resolver = resolver

        assert REASONING_PARSERS.resolve("modern_opt_type", "") == "other_target"
        created_mod = ReasoningParserFactory.create_reasoning_parser("modern_opt_resolver")
        assert isinstance(created_mod, ModernOptResolver)
        assert created_mod.resolver is None

        @register_reasoning_parser(
            "modern_none_resolver",
            model_types=("modern_none_type",),
            resolver=None,
        )
        class ModernNoneResolver(IdentityReasoningParser):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        assert REASONING_PARSERS.resolve("modern_none_type", "") == "modern_none_resolver"
        created_none = ReasoningParserFactory.create_reasoning_parser("modern_none_resolver")
        assert isinstance(created_none, ModernNoneResolver)


def test_register_normalizes_mixed_case_keys() -> None:
    with REASONING_PARSERS.isolated():

        @register_reasoning_parser(
            "MixedCaseReasoner",
            "MixedAlias",
            model_types=("mixed_case_reason_model",),
        )
        class MixedCaseReasoner(IdentityReasoningParser):
            needs_raw_special_tokens = True

        assert "mixedcasereasoner" in REASONING_PARSERS.names()
        assert "mixedalias" in REASONING_PARSERS.names()
        assert "MixedCaseReasoner" not in REASONING_PARSERS.names()
        assert "MixedAlias" not in REASONING_PARSERS.names()
        assert REASONING_PARSERS.resolve("mixed_case_reason_model", "") == "mixedcasereasoner"
        assert isinstance(
            ReasoningParserFactory.create_reasoning_parser("MixedCaseReasoner"),
            MixedCaseReasoner,
        )
        assert isinstance(
            ReasoningParserFactory.create_reasoning_parser("mixedcasereasoner"),
            MixedCaseReasoner,
        )
        assert isinstance(
            ReasoningParserFactory.create_reasoning_parser("MixedAlias"),
            MixedCaseReasoner,
        )
        assert ReasoningParserFactory.needs_raw_special_tokens("MixedCaseReasoner")
        assert ReasoningParserFactory.needs_raw_special_tokens("MixedAlias")
