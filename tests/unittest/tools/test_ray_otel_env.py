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
"""CPU-only checks for Ray OpenTelemetry defaults in test conftests."""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENV_KEY = "RAY_enable_open_telemetry"


def _parse(rel_path: str) -> ast.Module:
    path = _REPO_ROOT / rel_path
    return ast.parse(path.read_text(encoding="utf-8"), str(path))


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _is_otel_setdefault_stmt(stmt: ast.stmt) -> bool:
    if not (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "setdefault"
        and _is_os_environ(stmt.value.func.value)
        and len(stmt.value.args) == 2
        and not stmt.value.keywords
    ):
        return False
    key, val = stmt.value.args
    return (
        isinstance(key, ast.Constant)
        and key.value == _ENV_KEY
        and isinstance(val, ast.Constant)
        and val.value == "0"
    )


def _is_otel_overwrite(node: ast.AST) -> bool:
    if not isinstance(node, ast.Assign):
        return False
    for target in node.targets:
        if (
            isinstance(target, ast.Subscript)
            and _is_os_environ(target.value)
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == _ENV_KEY
        ):
            return True
    return False


def _imports_ray(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Import) and any(
            alias.name == "ray" or alias.name.startswith("ray.") for alias in child.names
        ):
            return True
        if isinstance(child, ast.ImportFrom) and (
            child.module == "ray" or (child.module or "").startswith("ray.")
        ):
            return True
    return False


def _calls_ray_init(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "init"
        and isinstance(child.func.value, ast.Name)
        and child.func.value.id == "ray"
        for child in ast.walk(node)
    )


def _find_func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    raise AssertionError(f"Function {name!r} not found")


def _first_stmt_index(stmts: list[ast.stmt], predicate, *, skip_defs: bool = False) -> int | None:
    for idx, stmt in enumerate(stmts):
        if skip_defs and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if predicate(stmt):
            return idx
    return None


def test_conftests_disable_ray_open_telemetry_with_setdefault_before_ray() -> None:
    """Verify test conftests disable Ray OpenTelemetry via setdefault before Ray imports."""
    for rel_path in (
        "tests/unittest/conftest.py",
        "tests/unittest/_torch/ray_orchestrator/conftest.py",
        "tests/integration/defs/conftest.py",
    ):
        tree = _parse(rel_path)
        assert not any(_is_otel_overwrite(node) for node in ast.walk(tree)), (
            f"{rel_path} must use os.environ.setdefault so explicit overrides work"
        )

    # 1. tests/unittest/conftest.py sets the default before top-level `import ray`
    #    and before `ray.init()` in setup_ray_cluster.
    ut_tree = _parse("tests/unittest/conftest.py")
    ut_set_idx = _first_stmt_index(ut_tree.body, _is_otel_setdefault_stmt, skip_defs=True)
    ut_ray_idx = _first_stmt_index(ut_tree.body, _imports_ray, skip_defs=True)
    assert ut_set_idx is not None and ut_ray_idx is not None
    assert ut_set_idx < ut_ray_idx

    setup_ray = _find_func(ut_tree, "setup_ray_cluster")
    setup_set_idx = _first_stmt_index(setup_ray.body, _is_otel_setdefault_stmt)
    setup_init_idx = _first_stmt_index(setup_ray.body, _calls_ray_init)
    assert setup_set_idx is not None and setup_init_idx is not None
    assert setup_set_idx < setup_init_idx

    # 2. tests/unittest/_torch/ray_orchestrator/conftest.py sets the default at
    #    module load (without importing ray) and before `import ray` in ray_cluster.
    orch_tree = _parse("tests/unittest/_torch/ray_orchestrator/conftest.py")
    assert _first_stmt_index(orch_tree.body, _imports_ray, skip_defs=True) is None
    assert _first_stmt_index(orch_tree.body, _is_otel_setdefault_stmt, skip_defs=True) is not None

    ray_cluster = _find_func(orch_tree, "ray_cluster")
    cluster_set_idx = _first_stmt_index(ray_cluster.body, _is_otel_setdefault_stmt)
    cluster_ray_idx = _first_stmt_index(ray_cluster.body, _imports_ray)
    cluster_init_idx = _first_stmt_index(ray_cluster.body, _calls_ray_init)
    assert cluster_set_idx is not None and cluster_ray_idx is not None
    assert cluster_init_idx is not None
    assert cluster_set_idx < cluster_ray_idx < cluster_init_idx

    # 3. tests/integration/defs/conftest.py does not import ray at load time and
    #    sets the default in pytest_configure.
    integ_tree = _parse("tests/integration/defs/conftest.py")
    assert _first_stmt_index(integ_tree.body, _imports_ray, skip_defs=True) is None
    integ_cfg = _find_func(integ_tree, "pytest_configure")
    assert _first_stmt_index(integ_cfg.body, _is_otel_setdefault_stmt) is not None
