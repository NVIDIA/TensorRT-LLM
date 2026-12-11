# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 tp4 ModelCore's sources, read as text (no import, CPU only): the ModelCore's behavior is fixed, so no
module of it reads a switch from the environment, and it imports no sibling ModelCore."""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7] / (
    "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp4"
)
# Environment variables of the engine (not of this ModelCore) that its modules read or set.
_ENGINE_ENV = frozenset(
    {"TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "TRTLLM_ENABLE_PDL", "TRTLLM_FORCE_MNNVL_AR"}
)


def _sources():
    files = sorted(_ROOT.rglob("*.py"))
    assert files, f"no sources under {_ROOT}"
    return files


def _is_environ(node: ast.AST) -> bool:
    """``os.environ`` or ``os``."""
    if isinstance(node, ast.Name):
        return node.id == "os"
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _env_names(tree: ast.AST):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault", "getenv")
            and _is_environ(node.func.value)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value


@pytest.mark.parametrize("path", _sources(), ids=lambda p: str(p.relative_to(_ROOT)))
def test_no_switch_reads(path) -> None:
    tree = ast.parse(path.read_text())
    names = set(_env_names(tree))
    assert names <= _ENGINE_ENV, (
        f"{path.name} reads environment switches {sorted(names - _ENGINE_ENV)}"
    )
    text = path.read_text()
    assert "m31_disabled(" not in text and "m31_enabled(" not in text


@pytest.mark.parametrize("path", _sources(), ids=lambda p: str(p.relative_to(_ROOT)))
def test_no_sibling_modelcore_import(path) -> None:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        module = node.module if isinstance(node, ast.ImportFrom) else None
        if module and "__sm_" in module and "minimax_m3_1_flash_nvfp4__sm_103__tp4" not in module:
            pytest.fail(f"{path.name} imports another ModelCore: {module}")
