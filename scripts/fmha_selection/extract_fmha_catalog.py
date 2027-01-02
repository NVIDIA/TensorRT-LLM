#!/usr/bin/env python3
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

"""Extract static FMHA backend metadata from ``backends/fmha/`` using Python AST only."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

FMHA_BACKEND_REL_DIR = Path("tensorrt_llm/_torch/attention/backends/fmha")
PERF_TABLES_REL_DIR = FMHA_BACKEND_REL_DIR / "perf_tables"
REGISTRY_REL_PATH = FMHA_BACKEND_REL_DIR / "registry.py"

_PHASE_METHODS = {
    "run_context": "context",
    "run_generation": "generation",
    "run_mla_context": "mla_context",
    "run_mla_generation": "mla_generation",
}


def find_repo_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / REGISTRY_REL_PATH).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate TensorRT-LLM repository root containing {REGISTRY_REL_PATH} from {current}."
    )


def _eval_literal(node: ast.AST, constants: dict[str, Any]) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        pass
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_eval_literal(elt, constants) for elt in node.elts]
        if all(item is not None for item in items):
            return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                return None
            k = _eval_literal(k_node, constants)
            v = _eval_literal(v_node, constants)
            if k is None or v is None:
                return None
            out[k] = v
        return out
    return None


def _collect_constants(tree: ast.Module) -> dict[str, Any]:
    constants: dict[str, Any] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            val = _eval_literal(stmt.value, constants)
            if val is not None:
                constants[stmt.targets[0].id] = val
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            val = _eval_literal(stmt.value, constants)
            if val is not None:
                constants[stmt.target.id] = val
    return constants


def parse_registry(repo_root: Path) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Parse ``DEFAULT_FMHA_LIBS`` and ``FMHA_LIB_GROUPS`` from ``registry.py``."""
    reg_path = repo_root / REGISTRY_REL_PATH
    tree = ast.parse(reg_path.read_text(encoding="utf-8"), filename=str(reg_path))
    constants = _collect_constants(tree)
    defaults = tuple(str(x) for x in constants.get("DEFAULT_FMHA_LIBS", ()))
    raw_groups = constants.get("FMHA_LIB_GROUPS", {})
    groups = {str(k): tuple(str(m) for m in v) for k, v in raw_groups.items()}
    return defaults, groups


def _extract_decorator_lib_name(cls: ast.ClassDef, constants: dict[str, Any]) -> str | None:
    for dec in cls.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        func = dec.func
        is_fmha_lib = (isinstance(func, ast.Name) and func.id == "fmha_lib") or (
            isinstance(func, ast.Attribute) and func.attr == "fmha_lib"
        )
        if not is_fmha_lib:
            continue
        arg_node: ast.AST | None = dec.args[0] if dec.args else None
        if arg_node is None:
            for kw in dec.keywords:
                if kw.arg == "name":
                    arg_node = kw.value
                    break
        if arg_node is not None:
            val = _eval_literal(arg_node, constants)
            if isinstance(val, str):
                return val
    return None


def _resolve_compile_cost(cls: ast.ClassDef, bases: list[str]) -> str:
    for stmt in cls.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            target_name, value_node = stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name, value_node = stmt.target.id, stmt.value
        if target_name == "compile_cost" and value_node is not None:
            return ast.unparse(value_node).rsplit(".", 1)[-1].upper()
    if "PrimsTS" in cls.name or any("PrimsTS" in b for b in bases):
        return "SLOW_JIT"
    return "PREBUILT"


def extract_fmha_catalog(
    repo_root: Path,
    *,
    selected_libs: list[str] | None = None,
) -> dict[str, Any]:
    """Scan all ``@fmha_lib`` classes under ``backends/fmha/`` and return a structured catalog."""
    defaults, groups = parse_registry(repo_root)
    default_rank = {name: idx for idx, name in enumerate(defaults)}
    fmha_dir = repo_root / FMHA_BACKEND_REL_DIR
    libraries: dict[str, dict[str, Any]] = {}

    for py_file in sorted(fmha_dir.glob("*.py")):
        rel_path = py_file.relative_to(repo_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        constants = _collect_constants(tree)

        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef):
                continue
            lib_name = _extract_decorator_lib_name(stmt, constants)
            if lib_name is None:
                continue
            bases = [ast.unparse(b) for b in stmt.bases]
            phases = [
                _PHASE_METHODS[m.name]
                for m in stmt.body
                if isinstance(m, ast.FunctionDef) and m.name in _PHASE_METHODS
            ]
            libraries[lib_name] = {
                "name": lib_name,
                "class_name": stmt.name,
                "file": rel_path,
                "compile_cost": _resolve_compile_cost(stmt, bases),
                "in_default_libs": lib_name in default_rank,
                "default_rank": default_rank.get(lib_name),
                "phases_served": phases,
            }

    if selected_libs is not None:
        expanded: list[str] = []
        for item in selected_libs:
            for member in groups.get(item, (item,)):
                if member not in expanded:
                    expanded.append(member)
        unknown = [n for n in expanded if n not in libraries]
        if unknown:
            raise ValueError(f"Unknown FMHA library name(s): {unknown}.")
        libraries = {n: libraries[n] for n in expanded}

    return {
        "default_fmha_libs": list(defaults),
        "fmha_lib_groups": {k: list(v) for k, v in groups.items()},
        "libraries": libraries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract static FMHA backend catalog.")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--libs", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    selected = [t.strip() for t in args.libs.split(",") if t.strip()] if args.libs else None
    text = json.dumps(extract_fmha_catalog(repo_root, selected_libs=selected), indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
