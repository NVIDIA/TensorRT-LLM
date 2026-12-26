# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Identity, FutureWarning and old-path-import checks of the kept serve shims.

Each row checks object identity, the warning and imports of the old path.
"""

import ast
import importlib
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
from test_common.serve.shims import ShimRow, check_identity, check_warnings, find_old_path_imports

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]

# Rows are added only by the pull requests that create the kept shims.
_SERVE_SHIM_ROWS: tuple[ShimRow, ...] = (
    # tensorrt_llm/commands/serve.py stays the trtllm-serve entry point and re-exports the public
    # names that moved into commands/serve_cli/ lazily: each warns on its first read, never at import.
    ShimRow(
        "tensorrt_llm.commands.serve",
        "DisaggWorkerEnvs",
        "tensorrt_llm.commands.serve_cli._disagg_fleet",
        retire_in="a future release",
    ),
    ShimRow(
        "tensorrt_llm.commands.serve",
        "set_cuda_device",
        "tensorrt_llm.commands.serve_cli.disaggregated",
        retire_in="a future release",
    ),
)

_TOOL_EXPORTS = {
    "": ("ToolParserFactory",),
    ".base_tool_parser": ("warn_if_tool_call_unparsed", "BaseToolParser"),
    ".core_types": ("ToolCallItem", "StreamingParseResult", "StructureInfo"),
    ".deepseekv31_parser": ("DeepSeekV31Parser",),
    ".deepseekv32_parser": ("DeepSeekV32Parser",),
    ".deepseekv3_parser": ("DeepSeekV3Parser",),
    ".deepseekv41_parser": ("DeepSeekV41Parser",),
    ".deepseekv4_parser": ("DeepSeekV4Parser",),
    ".gemma4_parser": ("BOT_TOKEN", "EOT_TOKEN", "STRING_DELIM", "CALL_PREFIX", "Gemma4ToolParser"),
    ".glm47_parser": ("Glm47ToolParser",),
    ".glm4_parser": (
        "parse_argument_text",
        "get_argument_type",
        "parse_arguments",
        "parse_argument_pairs",
        "Glm4ToolParser",
    ),
    ".inkling_tool_parser": ("InklingToolParser",),
    ".kimi_k2_tool_parser": ("KimiK2ToolParser",),
    ".kimi_k3_tool_parser": ("KimiK3ToolParser",),
    ".minimax_m2_parser": ("MiniMaxM2ToolParser",),
    ".minimax_m3_parser": ("MiniMaxM3ToolParser",),
    ".mistral_large_4_parser": ("TOOL_CALLS", "ARGS", "EOS", "MistralLarge4ToolParser"),
    ".musespark_parser": ("MuseSparkToolParser",),
    ".poolside_v1_parser": (
        "TOOL_CALL_START",
        "TOOL_CALL_END",
        "ARG_KEY_START",
        "ARG_KEY_END",
        "ARG_VALUE_START",
        "ARG_VALUE_END",
        "PoolsideV1ToolParser",
    ),
    ".qwen3_coder_parser": ("Qwen3CoderToolParser", "Qwen4ToolParser"),
    ".qwen3_tool_parser": ("Qwen3ToolParser",),
    ".tool_parser_factory": (
        "MODEL_TYPE_TO_TOOL_PARSER",
        "resolve_auto_tool_parser",
        "ToolParserFactory",
    ),
    ".utils": (
        "find_common_prefix",
        "partial_json_loads",
        "is_complete_json",
        "infer_type_from_json_schema",
    ),
}

_REASONING_EXPORTS = {
    "base": ("ReasoningParserResult", "BaseReasoningParser", "IdentityReasoningParser"),
    "deepseek_r1": ("DeepSeekR1Parser",),
    "glm": ("GlmReasoningParser",),
    "qwen4": ("Qwen4ReasoningParser",),
    "qwen3_5": ("Qwen35ReasoningParser",),
    "deepseek_v4": ("DeepSeekV4ReasoningParser",),
    "deepseek_v41": ("DeepSeekV41ReasoningParser",),
    "poolside_v1": ("PoolsideV1ReasoningParser",),
    "minimax_m3": ("MiniMaxM3ReasoningParser",),
    "nemotron_v3": ("NemotronV3ReasoningParser",),
    "gemma4": ("Gemma4ReasoningParser",),
    "kimi_k2": ("KimiK2ReasoningParser",),
    "kimi_k3": ("KimiK3ReasoningParser",),
    "beam_harmony_text": ("BeamHarmonyTextParser",),
    "kimi_k31": ("KimiK31ReasoningParser",),
    "mistral_large_4": ("MistralLarge4ReasoningParser",),
    "musespark": ("MuseSparkReasoningParser",),
    "inkling": ("InklingReasoningParser",),
    "resolvers": ("DEEPSEEK_R1_ONLY_MODEL_TYPES", "AutoReasoningParserResult"),
    "registry": (
        "register_reasoning_parser",
        "ReasoningParserFactory",
        "MODEL_TYPE_TO_REASONING_PARSER",
        "detect_auto_reasoning_parser",
        "resolve_auto_reasoning_parser",
    ),
}

SHIM_ROWS: tuple[ShimRow, ...] = (
    _SERVE_SHIM_ROWS
    + tuple(
        ShimRow(
            f"tensorrt_llm.serve.tool_parser{suffix}",
            name,
            f"tensorrt_llm.serve.parsers.tool{suffix}",
            "a future release",
        )
        for suffix, names in _TOOL_EXPORTS.items()
        for name in names
    )
    + tuple(
        ShimRow(
            "tensorrt_llm.llmapi.reasoning_parser",
            name,
            f"tensorrt_llm.llmapi.reasoning.{module}",
            "a future release",
        )
        for module, names in _REASONING_EXPORTS.items()
        for name in names
    )
)

# Entry-point modules keep lazy __getattr__ re-exports and are not pure shim files.
_LAZY_SHIM_MODULES = frozenset({row.old_module for row in _SERVE_SHIM_ROWS})


def test_pure_shims() -> None:
    modules = {row.old_module for row in SHIM_ROWS} - _LAZY_SHIM_MODULES
    root = REPO_ROOT / "tensorrt_llm/serve/tool_parser"
    assert {p.stem for p in root.glob("*.py")} == {
        suffix.lstrip(".") or "__init__" for suffix in _TOOL_EXPORTS
    }
    for module in modules:
        path = REPO_ROOT.joinpath(*module.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        exports = {row.name for row in SHIM_ROWS if row.old_module == module}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                assert set(ast.literal_eval(node.value)) == exports
                continue
            assert isinstance(node, ast.Expr) and (
                isinstance(node.value, ast.Constant)
                or isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "warnings.warn"
            ), f"{module} is a compatibility shim. Move implementations to the new package."


def test_shim_identity():
    assert check_identity(SHIM_ROWS) == []


def test_shim_warnings():
    assert check_warnings(SHIM_ROWS) == []


def test_serve_shims_warn_lazily_on_first_read():
    """Each serve.py shim stays lazy: silent at import, warns on first read, silent on second."""
    module_name = "tensorrt_llm.commands.serve"
    parent_name = "tensorrt_llm.commands"
    serve_rows = [row for row in SHIM_ROWS if row.old_module == module_name]
    assert {row.name for row in serve_rows} == {"DisaggWorkerEnvs", "set_cuda_device"}

    missing = object()
    saved_module = sys.modules.pop(module_name, missing)
    parent = sys.modules.get(parent_name)
    saved_parent_attr = vars(parent).get("serve", missing) if parent is not None else missing
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = importlib.import_module(module_name)
            import_warnings = [
                str(r.message)
                for r in caught
                if issubclass(r.category, FutureWarning) and str(r.message).startswith(module_name)
            ]
            assert import_warnings == [], (
                f"importing `{module_name}` emitted unexpected FutureWarning(s): {import_warnings}"
            )
            lazy_names = getattr(module, "_LAZY_NAMES", None)
            assert isinstance(lazy_names, dict), f"`{module_name}` must define `_LAZY_NAMES`"

            for row in serve_rows:
                assert row.name in lazy_names, (
                    f"`{row.name}` must stay in `{module_name}._LAZY_NAMES` instead of being "
                    "eagerly re-exported"
                )
                assert row.name not in vars(module), (
                    f"`{row.name}` was eagerly bound on `{module_name}` at import time"
                )
                expected = (
                    f"{row.old_module}.{row.name} has moved to {row.new_module} "
                    f"and will be removed in {row.retire_in}."
                )
                before_first = len(caught)
                first_value = getattr(module, row.name)
                first_warnings = [
                    str(r.message)
                    for r in caught[before_first:]
                    if issubclass(r.category, FutureWarning)
                    and str(r.message).startswith(f"{module_name}.{row.name} ")
                ]
                assert first_warnings == [expected]

                before_second = len(caught)
                second_value = getattr(module, row.name)
                second_warnings = [
                    str(r.message)
                    for r in caught[before_second:]
                    if issubclass(r.category, FutureWarning)
                    and str(r.message).startswith(f"{module_name}.{row.name} ")
                ]
                assert second_warnings == []
                assert first_value is second_value
    finally:
        if saved_module is missing:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = saved_module  # type: ignore[assignment]
        restored_parent = sys.modules.get(parent_name)
        if restored_parent is not None:
            if saved_parent_attr is missing:
                vars(restored_parent).pop("serve", None)
            else:
                setattr(restored_parent, "serve", saved_parent_attr)


def test_no_old_path_imports():
    assert find_old_path_imports(SHIM_ROWS, REPO_ROOT) == []


# ---------------------------------------------------------------------------
# Self-test on a synthetic package: each check must be able to fail.
# ---------------------------------------------------------------------------


@pytest.fixture
def shim_package(tmp_path, monkeypatch):
    """A synthetic package with good, silent, copying, lazy and interface shims."""
    pkg = "shim_selftest_pkg"
    root = tmp_path / pkg
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "new.py").write_text(
        textwrap.dedent(
            """
            class X:
                pass

            TABLE = {"a": 1}

            def main():
                pass
            """
        )
    )
    (root / "good.py").write_text(
        textwrap.dedent(
            f"""
            import warnings

            from {pkg}.new import TABLE, X

            warnings.warn(
                "{pkg}.good has moved to {pkg}.new and will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
            __all__ = ["TABLE", "X"]
            """
        )
    )
    (root / "silent.py").write_text(f"from {pkg}.new import X\n__all__ = ['X']\n")
    (root / "bad.py").write_text("class X:\n    pass\n__all__ = ['X']\n")
    (root / "lazy.py").write_text(
        textwrap.dedent(
            f"""
            import warnings

            from {pkg}.new import main

            _LAZY_NAMES = {{"X": "{pkg}.new"}}

            def __getattr__(name):
                if name in _LAZY_NAMES:
                    warnings.warn(
                        f"{pkg}.lazy.{{name}} has moved to {pkg}.new "
                        "and will be removed in a future release.",
                        FutureWarning,
                        stacklevel=2,
                    )
                    import importlib

                    value = getattr(importlib.import_module(_LAZY_NAMES[name]), name)
                    globals()[name] = value  # warn once: later reads skip __getattr__
                    return value
                raise AttributeError(name)
            """
        )
    )
    (root / "iface.py").write_text(
        textwrap.dedent(
            f"""
            def __getattr__(name):
                if name == "X":
                    from {pkg}.new import X

                    return X
                raise AttributeError(name)
            """
        )
    )
    sub = root / "sub"
    sub.mkdir()
    (sub / "__init__.py").write_text(
        textwrap.dedent(
            f"""
            import warnings

            from {pkg}.new import X

            warnings.warn(
                "{pkg}.sub has moved to {pkg}.new and will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
            __all__ = ["X"]
            """
        )
    )
    (sub / "mod.py").write_text(
        textwrap.dedent(
            f"""
            import warnings

            from {pkg}.new import X

            warnings.warn(
                "{pkg}.sub.mod has moved to {pkg}.new and will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )
            __all__ = ["X"]
            """
        )
    )
    (root / "importer.py").write_text(f"from {pkg}.good import X\n")
    (root / "module_user.py").write_text(
        f"from {pkg} import good\n\n\ndef use():\n    return good.X\n"
    )
    (root / "other_name_user.py").write_text(
        f"from {pkg} import good\n\n\ndef use():\n    return good.TABLE\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield pkg, tmp_path
    for name in list(sys.modules):
        if name == pkg or name.startswith(pkg + "."):
            del sys.modules[name]


def _row(pkg, module, name, **kwargs):
    retire_in = kwargs.pop("retire_in", "a future release")
    return ShimRow(f"{pkg}.{module}", name, f"{pkg}.new", retire_in=retire_in, **kwargs)


def test_identity_check_passes_and_fails(shim_package):
    pkg, _ = shim_package
    good_rows = [_row(pkg, "good", "X"), _row(pkg, "good", "TABLE")]
    assert check_identity(good_rows) == []
    problems = check_identity([_row(pkg, "bad", "X")])
    assert len(problems) == 1 and "not the same object" in problems[0]
    problems = check_identity([_row(pkg, "good", "GONE")])
    assert len(problems) == 1 and "no longer exists" in problems[0]


def test_warning_check_passes_for_shim_styles(shim_package):
    pkg, _ = shim_package
    rows = [
        _row(pkg, "good", "X"),
        _row(pkg, "good", "TABLE"),
        _row(pkg, "lazy", "X"),  # warns on the first read only
        _row(pkg, "lazy", "main"),  # eager name: never warns
        _row(pkg, "iface", "X", warns=False, ban_old_path=False, retire_in="not retired"),
        # A fresh import of a shim submodule also imports (and warns for) its
        # parent shim package; the message filter must not count that warning.
        _row(pkg, "sub.mod", "X"),
    ]
    assert f"{pkg}.sub" not in sys.modules
    assert check_warnings(rows) == []


def test_warning_check_reports_silent_and_wrong_release(shim_package):
    pkg, _ = shim_package
    problems = check_warnings([_row(pkg, "silent", "X")])
    assert len(problems) == 1 and "emitted no FutureWarning" in problems[0]
    wrong_release = ShimRow(f"{pkg}.good", "X", f"{pkg}.new", retire_in="9.9.9")
    problems = check_warnings([wrong_release])
    assert len(problems) == 1 and "names the new location and the removal release" in problems[0]


def test_warning_check_restores_sys_modules(shim_package):
    pkg, _ = shim_package
    import importlib

    before = importlib.import_module(f"{pkg}.good")
    assert check_warnings([_row(pkg, "good", "X")]) == []
    assert sys.modules[f"{pkg}.good"] is before
    assert getattr(sys.modules[pkg], "good") is before


def test_old_path_import_scan(shim_package):
    pkg, tmp_path = shim_package
    rows = [_row(pkg, "good", "X")]
    problems = find_old_path_imports(rows, tmp_path, roots=(pkg,))
    importing_lines = [p for p in problems if "importer.py" in p]
    module_attribute_lines = [p for p in problems if "module_user.py" in p]
    other_name_lines = [p for p in problems if "other_name_user.py" in p]
    assert len(importing_lines) == 1, problems
    assert f"import it from `{pkg}.new`" in importing_lines[0]
    # `from <pkg> import good` + `good.X` loads the shim as surely as a from-import.
    assert len(module_attribute_lines) == 1, problems
    # Reading another name of the module is not banned by this row.
    assert other_name_lines == [], problems
    # The shim's own file is exempt.
    assert not any("good.py" in p for p in problems), problems
