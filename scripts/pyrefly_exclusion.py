#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Apply path and symbol filters to Pyrefly JSON reports."""

import argparse
import ast
import importlib.util
import json
import os
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

NAME_PATTERN = re.compile(r"`([^`]+)`|\"([^\"]+)\"")
SYMBOL_PATTERN = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\.\*)?")
MODULE_OWNER_PATTERN = re.compile(
    r"^(?:(?:No attribute|Could not import) `([^`]+)` (?:in module|from)|Cannot find module) `([^`]+)`$"
)
MISSING_ATTRIBUTE_PATTERN = re.compile(
    r"^(?:Object of (?:class|type)|Class) `([^`]+)` has no (?:class )?attribute `([^`]+)`$"
)
UNEXPECTED_KEYWORD_PATTERN = re.compile(
    r"^Unexpected keyword argument `([^`]+)` in function `([^`]+)`$"
)
UNINFORMATIVE_MISSING_ATTRIBUTE_TYPES = frozenset(
    {
        "None",
        "NoneType",
        "types.NoneType",
        "object",
        "builtins.object",
        "Tensor",
        "torch.Tensor",
        "torch._tensor.Tensor",
        "Module",
        "torch.nn.Module",
        "torch.nn.modules.module.Module",
        "FunctionType",
        "types.FunctionType",
        "ModuleType",
        "types.ModuleType",
    }
)
TRITON_LAUNCH_KWARGS = frozenset(
    {
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "enable_warp_specialization",
        "enable_fp_fusion",
        "launch_cooperative_grid",
        "launch_pdl",
        "extern_libs",
        "warmup",
    }
)


def uninstalled_dependencies(project_root: Path) -> set[str]:
    """Find declared dependency roots unavailable in a lightweight lint environment."""
    names = set()
    for filename in ("requirements.txt", "requirements-dev.txt"):
        path = project_root / filename
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[|[<>=!~;\s]|$)", line)
            if match:
                names.add(match[1].lower().replace("-", "_"))
    aliases = {
        "_pytest": ("pytest",),
        "yaml": ("pyyaml",),
        "PIL": ("pillow",),
        "sklearn": ("scikit_learn",),
        "pynvml": ("nvidia_ml_py",),
        "flashinfer": ("flashinfer_python",),
        "fla": ("fla_core", "flash_linear_attention"),
    }
    names.update(
        module
        for module, distributions in aliases.items()
        if any(distribution in names for distribution in distributions)
    )
    missing = set()
    for name in names:
        try:
            installed = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            installed = False
        if not installed:
            missing.add(name)
    return missing


def has_local_import(search_path: Path, module: str) -> bool:
    """Recognize local modules/packages without treating every directory as one."""
    candidate = search_path
    for part in module.split("."):
        candidate = candidate / part
        if (
            candidate.with_suffix(".py").is_file()
            or candidate.with_suffix(".pyi").is_file()
            or (candidate / "__init__.py").is_file()
            or (candidate / "__init__.pyi").is_file()
        ):
            return True
    # A namespace package is local only if the requested path exists. A test
    # directory sharing just the dependency's root name does not supply it.
    return candidate.is_dir()


def is_uninstalled_dependency(error: dict, missing: set[str], project_root: Path) -> bool:
    """Suppress missing optional distributions in test file-list checks, not local modules."""
    if error.get("name") != "missing-import":
        return False
    match = re.fullmatch(r"Cannot find module `([^`]+)`", error.get("concise_description", ""))
    if match is None:
        return False
    root = match[1].split(".")[0]
    if root not in missing:
        return False
    # Fallback search also finds sibling helpers and packages in ancestor directories.
    diagnostic_path = project_root / error.get("path", "")
    for parent in diagnostic_path.resolve().parents:
        if not parent.is_relative_to(project_root.resolve()):
            break
        if has_local_import(parent, match[1]):
            return False
    config = tomllib.loads((project_root / "pyproject.toml").read_text())
    for section in ("pyrefly", "pyrefly-tests"):
        native = config.get("tool", {}).get(section, {})
        for entry in native.get("search-path", []):
            if has_local_import(project_root / entry, match[1]):
                return False
    return True


def load_exclusions(config_path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Load custom symbol patterns and fully qualified module names."""
    config = tomllib.loads(config_path.read_text())
    exclusions = config.get("tool", {}).get("pyrefly-exclusions")
    if not isinstance(exclusions, dict):
        raise ValueError(f"{config_path}: expected a [tool.pyrefly-exclusions] table")
    unknown_keys = exclusions.keys() - {"symbols", "modules"}
    if unknown_keys:
        keys = ", ".join(sorted(unknown_keys))
        raise ValueError(f"{config_path}: unknown keys in [tool.pyrefly-exclusions]: {keys}")
    entries = exclusions.get("symbols")
    if not isinstance(entries, list) or any(
        not isinstance(entry, str) or not entry or entry != entry.strip() for entry in entries
    ):
        raise ValueError(f"{config_path}: symbols must be an array of nonempty strings")
    if len(entries) != len(set(entries)):
        raise ValueError(f"{config_path}: duplicate entry in symbols")
    for pattern in entries:
        if SYMBOL_PATTERN.fullmatch(pattern) is None:
            raise ValueError(f"{config_path}: invalid symbol pattern: {pattern}")
    modules = exclusions.get("modules", [])
    if not isinstance(modules, list) or any(
        not isinstance(module, str) or not all(part.isidentifier() for part in module.split("."))
        for module in modules
    ):
        raise ValueError(f"{config_path}: modules must contain dotted Python module names")
    if len(modules) != len(set(modules)):
        raise ValueError(f"{config_path}: duplicate entry in modules")
    return tuple(entries), tuple(modules)


def load_excluded_paths(config_path: Path) -> set[Path]:
    """Expand project-excludes globs relative to the Pyrefly configuration."""
    config = tomllib.loads(config_path.read_text())
    patterns = config.get("tool", {}).get("pyrefly", {}).get("project-excludes", [])
    if not isinstance(patterns, list) or any(
        not isinstance(pattern, str) or not pattern for pattern in patterns
    ):
        raise ValueError(f"{config_path}: project-excludes must contain nonempty strings")
    return {path.resolve() for pattern in patterns for path in config_path.parent.glob(pattern)}


def relative_source_path(source_path: str, project_root: Path) -> Path | None:
    """Return a source path relative to the project root, if it is inside it."""
    path = Path(source_path)
    resolved = path.resolve() if path.is_absolute() else (project_root / path).resolve()
    try:
        return resolved.relative_to(project_root.resolve())
    except ValueError:
        return None


def is_excluded_path(source_path: str, project_root: Path, excluded_paths: set[Path]) -> bool:
    relative_path = relative_source_path(source_path, project_root)
    if relative_path is None:
        return False
    path = (project_root / relative_path).resolve()
    return path in excluded_paths or any(parent in excluded_paths for parent in path.parents)


def filter_input_paths(
    input_path: Path, output_path: Path, config_path: Path, project_root: Path
) -> None:
    """Keep supplied paths that are not excluded, preserving NUL separators."""
    excluded_paths = load_excluded_paths(config_path)
    paths = (os.fsdecode(path) for path in input_path.read_bytes().split(b"\0") if path)
    output_path.write_bytes(
        b"".join(
            os.fsencode(path) + b"\0"
            for path in paths
            if not is_excluded_path(path, project_root, excluded_paths)
        )
    )


class ImportScope:
    """Imports and local bindings in a Python lexical scope."""

    def __init__(self, node: ast.AST) -> None:
        self.start = getattr(node, "lineno", 0)
        self.end = getattr(node, "end_lineno", 2**31)
        self.imports: dict[str, list[tuple[int, str]]] = {}
        self.other_bindings: set[str] = set()
        self.children: list[ImportScope] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            self.other_bindings.update(
                argument.arg for argument in ast.walk(node.args) if isinstance(argument, ast.arg)
            )

        def visit(child: ast.AST) -> None:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                if hasattr(child, "name"):
                    self.other_bindings.add(child.name)
                self.children.append(ImportScope(child))
                return
            if isinstance(child, ast.Import):
                for alias in child.names:
                    local_name = alias.asname or alias.name.split(".")[0]
                    target = alias.name if alias.asname else local_name
                    self.imports.setdefault(local_name, []).append((child.lineno, target))
                return
            if isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    if child.level == 0 and child.module:
                        target = f"{child.module}.{alias.name}"
                        self.imports.setdefault(local_name, []).append((child.lineno, target))
                    else:
                        self.other_bindings.add(local_name)
                return
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                self.other_bindings.add(child.id)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                self.other_bindings.add(child.name)
            for descendant in ast.iter_child_nodes(child):
                visit(descendant)

        for child in ast.iter_child_nodes(node):
            visit(child)

    def resolve(self, name: str, line: int) -> str | None:
        scopes = [self]
        while True:
            child = next(
                (item for item in scopes[-1].children if item.start <= line <= item.end), None
            )
            if child is None:
                break
            scopes.append(child)
        for scope in reversed(scopes):
            if name in scope.other_bindings:
                return None
            imports = scope.imports.get(name)
            if imports is not None:
                targets = {target for _, target in imports}
                if len(targets) == 1 and any(import_line <= line for import_line, _ in imports):
                    return next(iter(targets))
                return None
        return None


def load_import_scope(source_path: Path) -> ImportScope | None:
    try:
        return ImportScope(ast.parse(source_path.read_text()))
    except (OSError, SyntaxError, UnicodeError):
        return None


def matches_symbol(name: str, patterns: tuple[str, ...]) -> bool:
    exact = {pattern for pattern in patterns if not pattern.endswith(".*")}
    prefixes = tuple(pattern[:-1] for pattern in patterns if pattern.endswith(".*"))
    return name in exact or name.startswith(prefixes)


def matches_symbol_reference(name: str, patterns: tuple[str, ...]) -> bool:
    """Match a symbol in a qualified name, including callable descriptions."""
    if matches_symbol(name, patterns):
        return True
    parts = name.split(".")
    for pattern in patterns:
        if pattern.endswith(".*"):
            prefix = pattern[:-2].split(".")
            if any(
                parts[index : index + len(prefix)] == prefix and len(parts) > index + len(prefix)
                for index in range(len(parts))
            ):
                return True
            continue
        target = pattern.split(".")
        if any(parts[index : index + len(target)] == target for index in range(len(parts))):
            return True
    return False


def is_module_symbol(name: str, modules: tuple[str, ...]) -> bool:
    """Match a qualified reference by its owning module, including generic types."""
    if not any(name.startswith(f"{module}.") for module in modules):
        return False
    if "[" not in name:
        return SYMBOL_PATTERN.fullmatch(name) is not None
    try:
        reference = ast.parse(name, mode="eval").body
    except (SyntaxError, ValueError):
        return False
    while isinstance(reference, (ast.Attribute, ast.Subscript)):
        reference = reference.value
    return isinstance(reference, ast.Name)


def is_excluded_symbol(
    error: dict[str, Any],
    patterns: tuple[str, ...],
    project_root: Path,
    scopes_by_path: dict[str, ImportScope | None],
    modules: tuple[str, ...] = (),
) -> bool:
    description = str(error.get("concise_description") or error.get("description", ""))
    owner = MODULE_OWNER_PATTERN.fullmatch(description)
    if owner:
        member, module = owner.groups()
        if module in modules or is_module_symbol(module, modules):
            return True
        if member and matches_symbol(f"{module}.{member}", patterns):
            return True

    def matches_reference(name: str) -> bool:
        return matches_symbol_reference(name, patterns) or (
            owner is None and is_module_symbol(name, modules)
        )

    line = error.get("line")
    path = str(error.get("path", ""))
    for first, second in NAME_PATTERN.findall(description):
        name = first or second
        if matches_reference(name):
            return True
        if error.get("name") not in (
            "missing-import",
            "missing-module-attribute",
            "unknown-name",
        ):
            continue
        local_name, separator, remainder = name.partition(".")
        if path not in scopes_by_path:
            source_path = relative_source_path(path, project_root)
            scopes_by_path[path] = (
                load_import_scope(project_root / source_path) if source_path is not None else None
            )
        scope = scopes_by_path[path]
        imported_name = scope.resolve(local_name, line) if scope and isinstance(line, int) else None
        resolved_name = imported_name + separator + remainder if imported_name else None
        if resolved_name and matches_reference(resolved_name):
            return True
    return False


TRITON_JIT = {"triton.jit", "triton.runtime.jit.jit", "triton.experimental.gluon.jit"}
CUTE_JIT = {"cutlass.cute.kernel", "cutlass.cute.jit"}


class KernelSource(NamedTuple):
    grid_keywords: set[tuple[int, int]]
    triton_kernels: set[str]
    jit_lines: set[int]


def load_kernel_source(source_path: Path) -> KernelSource:
    """Index Triton launch options and the bodies of Triton and CuTe specializations."""
    sites = KernelSource(set(), set(), set())
    try:
        tree = ast.parse(source_path.read_text())
    except (OSError, SyntaxError, UnicodeError):
        return sites
    imports = ImportScope(tree)
    # Some modules guard the CuTe import or unpack it from a shared kernel namespace.
    imports_cute = any(
        isinstance(node, ast.Import)
        and any(alias.name == "cutlass.cute" and alias.asname == "cute" for alias in node.names)
        for node in ast.walk(tree)
    )

    def qualified_name(fn: ast.expr) -> str | None:
        root, dot, name = ast.unparse(fn).partition(".")
        module = imports.resolve(root, fn.lineno)
        if module is None and root == "cute" and imports_cute:
            module = "cutlass.cute"
        return module + dot + name if module else None

    # A local decorator factory can retry triton.jit with different options.
    def is_triton_factory(node: ast.FunctionDef) -> bool:
        returns = [item.value for item in ast.walk(node) if isinstance(item, ast.Return)]
        return bool(returns) and all(
            isinstance(value, ast.Call) and qualified_name(value.func) in TRITON_JIT
            for value in returns
        )

    factories = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and not node.decorator_list and is_triton_factory(node)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            sites.grid_keywords.update(
                (kw.lineno, kw.col_offset + 1)
                for kw in node.keywords
                if kw.arg is None or kw.arg in TRITON_LAUNCH_KWARGS
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lines = range(node.body[0].lineno, (node.end_lineno or node.lineno) + 1)
            # A nested Python helper has its own scope, even inside a JIT body.
            sites.jit_lines.difference_update(lines)
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                fn = decorator.func if isinstance(decorator, ast.Call) else decorator
                name = qualified_name(fn)
                if name in TRITON_JIT or (
                    isinstance(decorator, ast.Call)
                    and isinstance(fn, ast.Name)
                    and fn.id in factories
                ):
                    sites.triton_kernels.add(node.name)
                elif name not in CUTE_JIT:
                    continue
                sites.jit_lines.update(lines)
                break
    return sites


def _union_members(receiver: ast.expr) -> list[str]:
    if isinstance(receiver, ast.BinOp) and isinstance(receiver.op, ast.BitOr):
        return _union_members(receiver.left) + _union_members(receiver.right)
    return [ast.unparse(receiver)]


def exclude_uninformative_missing_attribute(
    error: dict[str, Any], symbols: tuple[str, ...], modules: tuple[str, ...] = ()
) -> bool:
    """Suppress missing-attribute when every concrete receiver type is low-signal or excluded."""
    if error.get("name") != "missing-attribute":
        return False
    description = str(error.get("concise_description") or error.get("description", ""))
    match = MISSING_ATTRIBUTE_PATTERN.fullmatch(description)
    if match is None:
        return False
    receiver = match[1]
    if "[" in receiver and "|" in receiver:
        # A union inside a type argument does not introduce another receiver.
        try:
            members = _union_members(ast.parse(receiver, mode="eval").body)
        except (SyntaxError, ValueError):
            return False
    else:
        members = [part.strip() for part in receiver.split("|")]
    matched_concrete = False
    for member in members:
        if member == "Unknown":
            continue
        if (
            member in UNINFORMATIVE_MISSING_ATTRIBUTE_TYPES
            or matches_symbol_reference(member, symbols)
            or is_module_symbol(member, modules)
        ):
            matched_concrete = True
            continue
        return False
    return matched_concrete


def exclude_kernel_diagnostic(
    error: dict[str, Any],
    project_root: Path,
    source_info: Callable[[Path], KernelSource],
) -> bool:
    """Handle constexpr guards in JIT bodies and launch options at Triton grid calls."""
    if error.get("name") not in ("unbound-name", "unexpected-keyword"):
        return False
    line = error.get("line")
    path = str(error.get("path", ""))
    if not isinstance(line, int) or not path:
        return False
    relative = relative_source_path(path, project_root)
    if relative is None:
        return False
    source_path = project_root / relative
    if error["name"] == "unbound-name":
        return line in source_info(source_path).jit_lines
    description = str(error.get("concise_description") or error.get("description", ""))
    match = UNEXPECTED_KEYWORD_PATTERN.fullmatch(description)
    if match is None or match.group(1) not in TRITON_LAUNCH_KWARGS:
        return False
    if (line, error.get("column")) not in source_info(source_path).grid_keywords:
        return False
    parts = match.group(2).split(".")
    if not all(part.isidentifier() for part in parts):
        return False
    # Pyrefly reports the defining module for an imported kernel, even when it was aliased.
    definition = source_path
    if len(parts) > 1:
        module = project_root.joinpath(*parts[:-1])
        package_init = module / "__init__.py"
        definition = package_init if package_init.is_file() else module.with_suffix(".py")
    return parts[-1] in source_info(definition).triton_kernels


def filter_report(
    input_path: Path,
    output_path: Path,
    config_path: Path,
    project_root: Path,
    pyrefly_exit_code: int,
    stderr_path: Path | None,
    ignore_uninstalled_dependencies: bool = False,
) -> int:
    """Filter excluded diagnostics and save a deterministic JSON report."""
    output = input_path.read_text(errors="replace")
    stderr = stderr_path.read_text(errors="replace") if stderr_path else ""
    try:
        result = json.loads(output)
        if not isinstance(result, dict) or not isinstance(result.get("errors"), list):
            raise ValueError("Pyrefly JSON output must contain an errors array")
        symbols, modules = load_exclusions(config_path)
        excluded_paths = load_excluded_paths(config_path)
        scopes_by_path: dict[str, ImportScope | None] = {}
        kernel_source = cache(load_kernel_source)
        missing_dependencies = (
            uninstalled_dependencies(project_root) if ignore_uninstalled_dependencies else set()
        )
        filtered_errors = []
        excluded_count = 0
        for error in result["errors"]:
            if not isinstance(error, dict):
                raise ValueError("Pyrefly errors must be JSON objects")
            excluded_path = is_excluded_path(
                str(error.get("path", "")), project_root, excluded_paths
            )
            if (
                excluded_path
                or exclude_uninformative_missing_attribute(error, symbols, modules)
                or exclude_kernel_diagnostic(error, project_root, kernel_source)
                or is_excluded_symbol(error, symbols, project_root, scopes_by_path, modules)
                or is_uninstalled_dependency(error, missing_dependencies, project_root)
            ):
                excluded_count += 1
            else:
                filtered_errors.append(error)
        result["errors"] = filtered_errors
        report: dict[str, Any] = {
            "tool": "pyrefly",
            "pyrefly_exit_code": pyrefly_exit_code,
            "excluded_diagnostic_count": excluded_count,
            "remaining_diagnostic_count": len(filtered_errors),
            "result": result,
        }
        if stderr:
            report["stderr"] = stderr
    except (OSError, ValueError, json.JSONDecodeError) as error:
        report = {
            "tool": "pyrefly",
            "pyrefly_exit_code": pyrefly_exit_code,
            "report_error": str(error),
            "stdout": output,
            "stderr": stderr,
        }
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    matches_parser = subparsers.add_parser("matches")
    matches_parser.add_argument("source", type=str)
    matches_parser.add_argument("config", type=Path)
    matches_parser.add_argument("--project-root", type=Path, required=True)
    paths_parser = subparsers.add_parser("filter-input-paths")
    paths_parser.add_argument("input", type=Path)
    paths_parser.add_argument("output", type=Path)
    paths_parser.add_argument("config", type=Path)
    paths_parser.add_argument("--project-root", type=Path, required=True)
    report_parser = subparsers.add_parser("filter-report")
    report_parser.add_argument("input", type=Path)
    report_parser.add_argument("output", type=Path)
    report_parser.add_argument("config", type=Path)
    report_parser.add_argument("--project-root", type=Path, required=True)
    report_parser.add_argument("--pyrefly-exit-code", type=int, required=True)
    report_parser.add_argument("--stderr", type=Path)
    report_parser.add_argument("--ignore-uninstalled-dependencies", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "matches":
            excluded_paths = load_excluded_paths(args.config)
            return 0 if is_excluded_path(args.source, args.project_root, excluded_paths) else 1
        if args.command == "filter-input-paths":
            filter_input_paths(args.input, args.output, args.config, args.project_root)
            return 0
        return filter_report(
            args.input,
            args.output,
            args.config,
            args.project_root,
            args.pyrefly_exit_code,
            args.stderr,
            args.ignore_uninstalled_dependencies,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
