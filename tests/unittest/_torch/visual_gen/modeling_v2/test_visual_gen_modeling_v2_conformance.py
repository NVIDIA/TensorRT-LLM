# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic conformance checks for all VisualGen Modeling V2 families and targets."""

from __future__ import annotations

import ast
import fnmatch
import importlib
import importlib.util
import inspect
import re
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import pytest
import torch
import yaml

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[5]
_VG_REL = Path("tensorrt_llm/_torch/visual_gen")
_V2_REL = _VG_REL / "modeling_v2"
_MODELS_REL = _V2_REL / "models"
_UNIT_ROOT_REL = Path("tests/unittest/_torch/visual_gen/modeling_v2")
_UNIT_MODELS_REL = _UNIT_ROOT_REL / "models"
_TEST_DB_REL = Path("tests/integration/test_lists/test-db")
_GPU_TEST_SUBDIRS = frozenset({"ops", "kernels", "multi_gpu"})
_GPU_SKIP_TOKENS = (
    "cuda",
    "gpu",
    "get_sm_version",
    "device_capability",
    "device_count",
    "sm100",
    "sm103",
    "sm107",
    "sm120",
    "blackwell",
    "hopper",
)
_CERTIFIED_CELLS_RE = re.compile(
    r"certified_cells\(\s*[\w.]+,\s*\w*(?:TARGET_CELLS|target_cells)\s*\)"
)

_VG_PACKAGE = "tensorrt_llm._torch.visual_gen"
_V2_PACKAGE = f"{_VG_PACKAGE}.modeling_v2"
_MODELS_PACKAGE = f"{_V2_PACKAGE}.models"
_PUBLIC_BOUNDARY_PREFIXES = (
    f"{_VG_PACKAGE}.",
    "tensorrt_llm._torch.modeling_v2.catalog.",
)
# Explicit allowlist for private VisualGen runtime and catalog symbols shared by families.
_ALLOWED_PRIVATE_IMPORTS = frozenset(
    {
        f"{_VG_PACKAGE}.pipeline._PipelineUlyssesCEContext",
        f"{_V2_PACKAGE}._native",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
    }
)
_OS_ENV_ATTRS = frozenset({"environ", "environb", "getenv", "getenvb", "putenv", "unsetenv"})
_STANDARD_RUNTIME_ENV_VARS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
    }
)
# Model-owner-approved operator and migration switches under visual_gen/modeling_v2/.
_ALLOWED_ENV_VARS = frozenset(
    {
        # Catalog FA4: opt out of SM107 2-CTA forward ("1" disables).
        "FA_DISABLE_2CTA",
        # MiniMax-H3 FMHA registry: comma-separated FMHA library allowlist (default unset).
        "TLLM_FMHA_LIBS",
        # MiniMax-H3 router: force Modeling V2 or V1 during migration (default unset).
        "TLLM_VISUALGEN_MODELING2_H3",
        # MiniMax-H3 TRTLLM context attention: print skip-softmax stats ("1" enables).
        "TRTLLM_PRINT_SKIP_SOFTMAX_STAT",
        # MiniMax-H3 SOL attention: raise on ineligibility instead of dense fallback ("1" enables).
        "TRTLLM_SOL_ATTN_STRICT",
        # MiniMax-H3 router: opt into CuTe DSL FP8 per-tensor GEMM ("1" enables).
        "USE_CUTE_DSL_FP8_PER_TENSOR_MM",
    }
)


def _load_cbts_source_helper() -> ModuleType:
    helper_path = _REPO / "jenkins/scripts/cbts/cbts/rules/modeling_v2_source.py"
    spec = importlib.util.spec_from_file_location("_vg_cbts_modeling_v2_source", helper_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SOURCE = _load_cbts_source_helper()


def _families(repo: Path = _REPO) -> list[Path]:
    models_root = repo / _MODELS_REL
    return sorted(
        p
        for p in models_root.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "__init__.py").is_file()
    )


def _routed_targets_for_family(family_dir: Path, repo: Path = _REPO) -> set[str]:
    router_file = family_dir / "pipeline_registry.py"
    if not router_file.is_file():
        return set()
    tree = ast.parse(router_file.read_text(encoding="utf-8"))
    returns = _SOURCE.route_returns(tree, function_name="route")
    where = router_file.relative_to(repo)
    if not returns:
        raise AssertionError(f"{where} defines no static returns in route()")
    unresolved = [node.lineno for node, target in returns if target is None]
    if unresolved:
        raise AssertionError(f"{where}:{unresolved[0]} returns an unresolved target from route()")
    return {target for _, target in returns if target is not None}


def _module_package(path: Path, repo: Path = _REPO) -> str:
    return ".".join(path.parent.relative_to(repo).parts)


def _module_name(path: Path, repo: Path = _REPO) -> str:
    rel = path.relative_to(repo).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imported_names(path: Path, repo: Path = _REPO) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, _ = _SOURCE.imported_names(tree, _module_package(path, repo))
    return names


def _is_allowed_private_import(name: str) -> bool:
    return any(
        name == allowed or name.startswith(f"{allowed}.") for allowed in _ALLOWED_PRIVATE_IMPORTS
    )


def _reexported_target_symbols(
    family_dir: Path, family_pkg: str, targets: set[str]
) -> tuple[dict[str, str], set[str]]:
    family_root = family_pkg.rstrip(".")
    reexports: dict[str, str] = {}
    init_reexported_targets: set[str] = set()
    for filename, prefix in (
        ("__init__.py", family_pkg),
        ("pipeline_registry.py", f"{family_pkg}pipeline_registry."),
    ):
        file_path = family_dir / filename
        if not file_path.is_file():
            continue
        is_init = filename == "__init__.py"
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                base = _SOURCE.resolve(node.module or "", node.level, family_root)
                if base is None:
                    continue
                if base.startswith(family_pkg):
                    top = base[len(family_pkg) :].split(".")[0]
                    if top in targets:
                        if is_init:
                            init_reexported_targets.add(top)
                        for alias in node.names:
                            if alias.name != "*":
                                bound = alias.asname or alias.name
                                reexports[f"{prefix}{bound}"] = top
                elif base == family_root:
                    for alias in node.names:
                        if alias.name in targets:
                            if is_init:
                                init_reexported_targets.add(alias.name)
                            bound = alias.asname or alias.name
                            reexports[f"{prefix}{bound}"] = alias.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(family_pkg):
                        top = alias.name[len(family_pkg) :].split(".")[0]
                        if top in targets:
                            if is_init:
                                init_reexported_targets.add(top)
                            if alias.asname:
                                reexports[f"{prefix}{alias.asname}"] = top
    return reexports, init_reexported_targets


def _imports_family_package(path: Path, family_root: str, repo: Path = _REPO) -> bool:
    pkg = _module_package(path, repo)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    loaders = _SOURCE.import_loaders(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == family_root for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            base = _SOURCE.resolve(node.module or "", node.level, pkg)
            if base is None:
                continue
            if base == family_root and any(alias.name == "*" for alias in node.names):
                return True
            if any(
                f"{base}.{alias.name}" == family_root for alias in node.names if alias.name != "*"
            ):
                return True
        elif isinstance(node, ast.Call):
            if _SOURCE.dynamic_import(node, pkg, loaders) == family_root:
                return True
    return False


def _find_cross_family_violations(repo: Path = _REPO) -> list[str]:
    families = {f.name for f in _families(repo)}
    violations: list[str] = []
    for family_dir in _families(repo):
        family = family_dir.name
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(repo)
            for name in _imported_names(path, repo):
                if name.startswith(f"{_MODELS_PACKAGE}."):
                    owner = name[len(_MODELS_PACKAGE) + 1 :].split(".")[0]
                    if owner in families and owner != family:
                        violations.append(f"{where} imports {name}")
    return violations


def _find_target_reach_violations(repo: Path = _REPO) -> list[str]:
    violations: list[str] = []
    for family_dir in _families(repo):
        family = family_dir.name
        targets = _routed_targets_for_family(family_dir, repo)
        if not targets:
            continue
        family_pkg = f"{_MODELS_PACKAGE}.{family}."
        family_root = family_pkg.rstrip(".")
        reexports, init_reexported_targets = _reexported_target_symbols(
            family_dir, family_pkg, targets
        )
        for path in sorted(family_dir.rglob("*.py")):
            rel = path.relative_to(family_dir)
            if rel in (Path("pipeline_registry.py"), Path("__init__.py")):
                continue
            others = targets - {rel.parts[0]}
            where = path.relative_to(repo)
            for name in _imported_names(path, repo):
                if name.startswith(family_pkg):
                    top = name[len(family_pkg) :].split(".")[0]
                    if top in others:
                        violations.append(f"{where} imports {name}")
                        continue
                owner_target = reexports.get(name)
                if owner_target is not None and owner_target in others:
                    violations.append(
                        f"{where} imports {name} (re-exported from sibling target {owner_target})"
                    )
            sibling_init_targets = init_reexported_targets & others
            if sibling_init_targets and _imports_family_package(path, family_root, repo):
                violations.append(
                    f"{where} imports {family_root} "
                    f"(family __init__.py re-exports sibling target(s): "
                    f"{', '.join(sorted(sibling_init_targets))})"
                )
    return violations


def _find_private_boundary_violations(repo: Path = _REPO) -> list[str]:
    violations: list[str] = []
    for family_dir in _families(repo):
        family_root = f"{_MODELS_PACKAGE}.{family_dir.name}"
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(repo)
            for name in _imported_names(path, repo):
                if name == family_root or name.startswith(f"{family_root}."):
                    continue
                if _is_allowed_private_import(name):
                    continue
                for prefix in _PUBLIC_BOUNDARY_PREFIXES:
                    if name.startswith(prefix):
                        suffix = name[len(prefix) :]
                        if any(
                            seg.startswith("_") and not seg.startswith("__")
                            for seg in suffix.split(".")
                        ):
                            violations.append(f"{where} imports private symbol {name}")
                        break
    return violations


def _resolve_repo_module_path(repo: Path, module_name: str) -> Path | None:
    parts = module_name.split(".")
    py_path = repo.joinpath(*parts).with_suffix(".py")
    if py_path.is_file():
        return py_path
    init_path = repo.joinpath(*parts, "__init__.py")
    if init_path.is_file():
        return init_path
    return None


def _assigned_target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_assigned_target_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _assigned_target_names(target.value)
    return []


def _invalidate_nested_bindings(node: ast.AST, consts: dict[str, str]) -> None:
    """Drop module constants rebound inside module-level control flow."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            consts.pop(cur.name, None)
            continue
        if isinstance(cur, ast.Lambda):
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            consts.pop(cur.id, None)
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            consts.pop(cur.name, None)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                if alias.name != "*":
                    consts.pop(alias.asname or alias.name.split(".")[0], None)
        stack.extend(ast.iter_child_nodes(cur))


def _module_string_constants(
    path: Path,
    repo: Path,
    cache: dict[Path, dict[str, str]],
    visiting: set[Path],
) -> dict[str, str]:
    resolved = path.resolve()
    if resolved in cache:
        return cache[resolved]
    if resolved in visiting:
        return {}
    visiting.add(resolved)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consts: dict[str, str] = {}
    pkg = _module_package(path, repo)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            is_str_literal = isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            )
            for target in node.targets:
                if is_str_literal and isinstance(target, ast.Name):
                    assert isinstance(node.value, ast.Constant)
                    assert isinstance(node.value.value, str)
                    consts[target.id] = node.value.value
                else:
                    for name in _assigned_target_names(target):
                        consts.pop(name, None)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    consts[node.target.id] = node.value.value
                elif node.value is not None:
                    consts.pop(node.target.id, None)
        elif isinstance(node, ast.AugAssign):
            for name in _assigned_target_names(node.target):
                consts.pop(name, None)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                for name in _assigned_target_names(target):
                    consts.pop(name, None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            consts.pop(node.name, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                consts.pop(alias.asname or alias.name.split(".")[0], None)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    consts.pop(alias.asname or alias.name, None)
            mod_name = _SOURCE.resolve(node.module or "", node.level, pkg)
            if not mod_name or not mod_name.startswith("tensorrt_llm."):
                continue
            src_path = _resolve_repo_module_path(repo, mod_name)
            if src_path is None:
                continue
            imported_consts = _module_string_constants(src_path, repo, cache, visiting)
            for alias in node.names:
                if alias.name in imported_consts:
                    consts[alias.asname or alias.name] = imported_consts[alias.name]
        else:
            _invalidate_nested_bindings(node, consts)
    visiting.remove(resolved)
    cache[resolved] = consts
    return consts


def _arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _function_local_bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    declared_globals: set[str] = set()
    locals_found = _arg_names(fn.args)
    stack = list(fn.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            locals_found.add(cur.name)
            continue
        if isinstance(cur, ast.Lambda):
            continue
        if isinstance(cur, ast.Global):
            declared_globals.update(cur.names)
        elif isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            locals_found.add(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            locals_found.add(cur.name)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                if alias.name != "*":
                    locals_found.add(alias.asname or alias.name.split(".")[0])
        stack.extend(ast.iter_child_nodes(cur))
    return locals_found - declared_globals


def _shadowed_names_at(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> set[str]:
    shadowed: set[str] = set()
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            shadowed.update(_function_local_bindings(cur))
        elif isinstance(cur, ast.Lambda):
            shadowed.update(_arg_names(cur.args))
        elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in cur.generators:
                shadowed.update(_assigned_target_names(gen.target))
        cur = parents.get(cur)
    return shadowed


def _extract_env_read_key_expr(
    ref: ast.AST,
    canonical: str,
    parents: dict[ast.AST, ast.AST],
) -> tuple[bool, ast.AST | None]:
    parent = parents.get(ref)
    if canonical == "environ":
        if isinstance(parent, ast.Subscript) and parent.value is ref:
            if isinstance(parent.ctx, ast.Load):
                return True, parent.slice
            return False, None
        if isinstance(parent, ast.Attribute) and parent.value is ref and parent.attr == "get":
            call = parents.get(parent)
            if isinstance(call, ast.Call) and call.func is parent:
                if call.args:
                    return True, call.args[0]
                kw_expr = next((kw.value for kw in call.keywords if kw.arg == "key"), None)
                return True, kw_expr
            return False, None
        if (
            isinstance(parent, ast.Compare)
            and len(parent.ops) == 1
            and isinstance(parent.ops[0], (ast.In, ast.NotIn))
            and parent.comparators[0] is ref
        ):
            return True, parent.left
        return False, None
    if canonical == "getenv":
        if isinstance(parent, ast.Call) and parent.func is ref:
            if call_args := parent.args:
                return True, call_args[0]
            kw_expr = next((kw.value for kw in parent.keywords if kw.arg == "key"), None)
            return True, kw_expr
        return False, None
    return False, None


def _find_env_var_violations(
    repo: Path = _REPO,
    allowed: frozenset[str] = _ALLOWED_ENV_VARS,
    standard: frozenset[str] = _STANDARD_RUNTIME_ENV_VARS,
) -> tuple[list[str], list[str]]:
    v2_root = repo / _V2_REL
    violations: list[str] = []
    used_keys: set[str] = set()
    const_cache: dict[Path, dict[str, str]] = {}

    for path in sorted(v2_root.rglob("*.py")):
        where = path.relative_to(repo)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        os_aliases: set[str] = set()
        direct_env_aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "os":
                        os_aliases.add(alias.asname or "os")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(f"{where}:{node.lineno} uses 'from os import *'")
                    elif alias.name in _OS_ENV_ATTRS:
                        direct_env_aliases[alias.asname or alias.name] = alias.name
        if not os_aliases and not direct_env_aliases:
            continue

        consts = _module_string_constants(path, repo, const_cache, set())
        parents: dict[ast.AST, ast.AST] = {
            child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
        }
        refs: list[tuple[ast.AST, str, int]] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in os_aliases
                and node.attr in _OS_ENV_ATTRS
            ):
                refs.append((node, node.attr, node.lineno))
            elif (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in direct_env_aliases
            ):
                refs.append((node, direct_env_aliases[node.id], node.lineno))

        for ref, canonical, lineno in sorted(refs, key=lambda item: item[2]):
            is_allowed_read, key_expr = _extract_env_read_key_expr(ref, canonical, parents)
            if not is_allowed_read:
                violations.append(
                    f"{where}:{lineno} uses os.{canonical} outside an explicit static read "
                    f"(remove temporary switches or register owner-approved reads in _ALLOWED_ENV_VARS)"
                )
                continue
            key: str | None = None
            if isinstance(key_expr, ast.Constant) and isinstance(key_expr.value, str):
                key = key_expr.value
            elif (
                isinstance(key_expr, ast.Name)
                and key_expr.id in consts
                and key_expr.id not in _shadowed_names_at(ref, parents)
            ):
                key = consts[key_expr.id]
            if key is None:
                violations.append(
                    f"{where}:{lineno} reads a dynamic environment variable key "
                    f"(remove temporary switches or use a static key in _ALLOWED_ENV_VARS)"
                )
                continue
            used_keys.add(key)
            if key not in standard and key not in allowed:
                violations.append(
                    f"{where}:{lineno} reads unallowlisted environment variable {key!r} "
                    f"(remove temporary switches before merge or register owner-approved switches in _ALLOWED_ENV_VARS)"
                )

    stale_allowed = sorted(allowed - used_keys)
    return violations, stale_allowed


def test_families_do_not_reach_each_other() -> None:
    violations = _find_cross_family_violations()
    assert not violations, "\n".join(violations)


def test_only_routing_reaches_into_targets() -> None:
    violations = _find_target_reach_violations()
    assert not violations, "\n".join(violations)


def test_family_code_imports_only_public_catalog_and_runtime_names() -> None:
    violations = _find_private_boundary_violations()
    assert not violations, "\n".join(violations)


def test_modeling_v2_env_vars_are_explicitly_allowlisted() -> None:
    violations, stale_allowed = _find_env_var_violations()
    assert not violations, "\n".join(violations)
    assert not stale_allowed, "Remove unused entries from _ALLOWED_ENV_VARS: " + ", ".join(
        stale_allowed
    )


def test_routed_targets_have_mirrored_unit_test_directories() -> None:
    unit_models_root = _REPO / _UNIT_MODELS_REL
    missing: list[str] = []
    for family_dir in _families():
        family = family_dir.name
        for target in sorted(_routed_targets_for_family(family_dir)):
            unit_dir = unit_models_root / family / target
            if not unit_dir.is_dir() or not any(unit_dir.rglob("test_*.py")):
                missing.append(
                    f"{family}/{target} missing mirrored unit tests under "
                    f"{unit_dir.relative_to(_REPO)}"
                )
    assert not missing, "\n".join(missing)


def _at_or_under(path: str, where: str) -> bool:
    where = where.rstrip("/")
    return path == where or path.startswith(where + "/")


def _test_db_runs(entry: str, path: str) -> bool:
    where, *options = entry.split()
    if not _at_or_under(path, where.split("::")[0]):
        return False
    for token in options:
        if token.startswith("--ignore=") and _at_or_under(path, token[len("--ignore=") :]):
            return False
        if token.startswith("--ignore-glob=") and fnmatch.fnmatch(
            path, token[len("--ignore-glob=") :]
        ):
            return False
    return True


def _load_test_db_entries(test_db_dir: Path) -> tuple[list[str], list[str]]:
    cpu_entries: list[str] = []
    gpu_entries: list[str] = []
    for yml in sorted(test_db_dir.glob("*.yml")):
        target = cpu_entries if "cpu" in yml.stem else gpu_entries
        for blocks in (yaml.safe_load(yml.read_text()) or {}).values():
            if isinstance(blocks, list):
                target.extend(test for block in blocks for test in (block.get("tests") or []))
    return cpu_entries, gpu_entries


def _is_gpu_unit_test(path: Path, unit_root: Path) -> bool:
    rel = path.relative_to(unit_root)
    if any(part in _GPU_TEST_SUBDIRS for part in rel.parts):
        return True
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        attr = (
            fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
        )
        if attr in ("skipif", "skip"):
            call_text = ast.unparse(node).lower()
            if any(tok in call_text for tok in _GPU_SKIP_TOKENS):
                return True
    return False


def _find_test_db_registration_gaps(repo: Path = _REPO) -> list[str]:
    unit_root = repo / _UNIT_ROOT_REL
    tests_root = repo / "tests"
    cpu_entries, gpu_entries = _load_test_db_entries(repo / _TEST_DB_REL)
    violations: list[str] = []
    for test_file in sorted(unit_root.rglob("test_*.py")):
        rel = str(test_file.relative_to(tests_root))
        in_cpu = any(_test_db_runs(entry, rel) for entry in cpu_entries)
        in_gpu = any(_test_db_runs(entry, rel) for entry in gpu_entries)
        if not (in_cpu or in_gpu):
            violations.append(f"{rel}: missing from tests/integration/test_lists/test-db/*.yml")
        elif _is_gpu_unit_test(test_file, unit_root) and not in_gpu:
            violations.append(
                f"{rel}: GPU unit test is registered only in CPU test lists; add it to a GPU test-db"
            )
    return violations


def _source_drives_cells(src: str) -> bool:
    if _CERTIFIED_CELLS_RE.search(src):
        return True
    if ".CELLS" not in src:
        return False
    tree = ast.parse(src)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "CELLS":
            cur: ast.AST = node
            while cur in parents and not isinstance(cur, ast.stmt):
                cur = parents[cur]
            if not isinstance(cur, ast.Assert):
                return True
    return False


def _owning_unit_test_files(entry: Path, v2_root: Path, unit_root: Path) -> list[Path]:
    owner = entry.parent.relative_to(v2_root)
    if owner.parts and owner.parts[0] == "catalog":
        mirror = unit_root / owner / f"test_{entry.name}"
        return [mirror] if mirror.is_file() else []
    if "ops" in owner.parts:
        owner = Path(*owner.parts[: owner.parts.index("ops")])
    test_dir = unit_root / owner
    return sorted(test_dir.rglob("test_*.py")) if test_dir.is_dir() else []


def _find_undriven_cells_entries(repo: Path = _REPO) -> list[str]:
    v2_root = repo / _V2_REL
    unit_root = repo / _UNIT_ROOT_REL
    test_src_cache: dict[Path, tuple[str, bool]] = {}
    undriven: list[str] = []
    for entry in sorted(v2_root.rglob("*.py")):
        if entry.name == "__init__.py" or "__pycache__" in entry.parts:
            continue
        src = entry.read_text()
        if "OpWrapper" not in src or "Cell(" not in src:
            continue
        tree = ast.parse(src, filename=str(entry))
        has_op_wrapper = any(
            isinstance(node, ast.ClassDef)
            and any(
                (isinstance(base, ast.Name) and base.id == "OpWrapper")
                or (isinstance(base, ast.Attribute) and base.attr == "OpWrapper")
                for base in node.bases
            )
            for node in tree.body
        )
        if not has_op_wrapper:
            continue
        driven = False
        for tf in _owning_unit_test_files(entry, v2_root, unit_root):
            cached = test_src_cache.get(tf)
            if cached is None:
                tf_src = tf.read_text()
                cached = (tf_src, _source_drives_cells(tf_src))
                test_src_cache[tf] = cached
            tf_src, drives = cached
            if entry.stem in tf_src and drives:
                driven = True
                break
        if not driven:
            undriven.append(str(entry.relative_to(repo)))
    return undriven


def test_visual_gen_unit_tests_are_registered_in_test_db() -> None:
    violations = _find_test_db_registration_gaps()
    assert not violations, "\n".join(violations)


def test_visual_gen_cells_entries_are_driven_by_tests() -> None:
    undriven = _find_undriven_cells_entries()
    assert not undriven, (
        "OpWrapper modules with CELLS must have a test that drives .CELLS outside assert: "
        + ", ".join(undriven)
    )


def _callable_signature(raw: object) -> inspect.Signature | None:
    if isinstance(raw, staticmethod):
        return inspect.signature(raw.__func__)
    if isinstance(raw, classmethod):
        fn = raw.__func__
    elif inspect.isfunction(raw):
        fn = raw
    else:
        return None
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    return sig.replace(parameters=params[1:]) if params else sig


def _override_incompatibility(
    override_sig: inspect.Signature,
    base_sig: inspect.Signature,
) -> str | None:
    """Return why a call valid for base_sig fails on override_sig, or None."""
    o_params = list(override_sig.parameters.values())
    b_params = list(base_sig.parameters.values())
    b_has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in b_params)
    b_has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in b_params)
    b_concrete = [
        p
        for p in b_params
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    # Generic abstract stub such as BasePipeline.forward(*args, **kwargs).
    if not b_concrete and b_has_var_pos and b_has_var_kw:
        return None

    o_has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in o_params)
    o_has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in o_params)
    if b_has_var_pos and not o_has_var_pos:
        return "drops *args accepted by base"
    if b_has_var_kw and not o_has_var_kw:
        return "drops **kwargs accepted by base"

    b_pos = [
        p
        for p in b_concrete
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    o_pos = [
        p
        for p in o_params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    o_by_name = {
        p.name: p
        for p in o_params
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }

    for idx, bp in enumerate(b_pos):
        if idx >= len(o_pos):
            if bp.kind is inspect.Parameter.POSITIONAL_ONLY and o_has_var_pos:
                continue
            if (
                bp.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                and o_has_var_pos
                and o_has_var_kw
            ):
                continue
            return f"missing positional parameter {bp.name!r} at index {idx}"
        op = o_pos[idx]
        if bp.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            if op.name != bp.name:
                return (
                    f"positional parameter {idx} renamed or reordered ({bp.name!r} -> {op.name!r})"
                )
            if op.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
                return f"parameter {bp.name!r} no longer accepts keyword calls"
        if bp.default is not inspect.Parameter.empty and op.default is inspect.Parameter.empty:
            return f"drops default for parameter {bp.name!r}"

    matched_pos_names = {o_pos[i].name for i in range(min(len(b_pos), len(o_pos)))}
    for bp in b_concrete:
        if bp.kind is not inspect.Parameter.KEYWORD_ONLY:
            continue
        op = o_by_name.get(bp.name)
        if op is None:
            if o_has_var_kw:
                continue
            return f"missing keyword-only parameter {bp.name!r}"
        if op.kind is inspect.Parameter.POSITIONAL_ONLY:
            return f"keyword-only parameter {bp.name!r} became positional-only"
        if op.name in matched_pos_names:
            return f"keyword-only parameter {bp.name!r} collides with positional slot"
        if bp.default is not inspect.Parameter.empty and op.default is inspect.Parameter.empty:
            return f"drops default for keyword-only parameter {bp.name!r}"

    matched_override_names = matched_pos_names | {
        bp.name for bp in b_concrete if bp.kind is inspect.Parameter.KEYWORD_ONLY
    }
    for op in o_params:
        if op.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if op.name not in matched_override_names and op.default is inspect.Parameter.empty:
            return f"adds required parameter {op.name!r}"
    return None


def test_target_override_signatures_match_base() -> None:
    violations: list[str] = []
    seen: set[type] = set()
    for family_dir in _families():
        family = family_dir.name
        for target in sorted(_routed_targets_for_family(family_dir)):
            target_dir = family_dir / target
            target_pkg = f"{_MODELS_PACKAGE}.{family}.{target}"
            for path in sorted(target_dir.rglob("*.py")):
                if path.name == "__init__.py":
                    continue
                mod = importlib.import_module(_module_name(path))
                for _, cls in inspect.getmembers(mod, inspect.isclass):
                    if not cls.__module__.startswith(target_pkg) or cls in seen:
                        continue
                    seen.add(cls)
                    for attr_name, raw in cls.__dict__.items():
                        if attr_name.startswith("__"):
                            continue
                        over_sig = _callable_signature(raw)
                        if over_sig is None:
                            continue
                        base_sig = None
                        base_cls = None
                        for parent in cls.__mro__[1:]:
                            if parent.__module__.startswith(target_pkg):
                                continue
                            if not parent.__module__.startswith(f"{_VG_PACKAGE}."):
                                continue
                            if attr_name in parent.__dict__:
                                base_sig = _callable_signature(parent.__dict__[attr_name])
                                base_cls = parent
                                break
                        if base_sig is None or base_cls is None:
                            continue
                        reason = _override_incompatibility(over_sig, base_sig)
                        if reason is not None:
                            violations.append(
                                f"{cls.__module__}.{cls.__name__}.{attr_name} incompatible with "
                                f"{base_cls.__module__}.{base_cls.__name__}.{attr_name}: {reason}"
                            )
    assert not violations, "\n".join(violations)


def _extract_static_trtllm_op_calls(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        inner = node.value
        if (
            isinstance(inner, ast.Attribute)
            and inner.attr == "trtllm"
            and isinstance(inner.value, ast.Attribute)
            and inner.value.attr == "ops"
            and isinstance(inner.value.value, ast.Name)
            and inner.value.value.id == "torch"
        ):
            found.append((node.lineno, node.attr))
    return found


def _extract_registered_trtllm_ops(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        func_name = (
            func.attr
            if isinstance(func, ast.Attribute)
            else (func.id if isinstance(func, ast.Name) else None)
        )
        if func_name != "custom_op":
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            if first.value.startswith("trtllm::"):
                found.append((node.lineno, first.value))
    return found


def test_all_routed_targets_coexist_and_resolve_torch_ops() -> None:
    target_modules: list[str] = []
    for family_dir in _families():
        for target in sorted(_routed_targets_for_family(family_dir)):
            pipeline_file = family_dir / target / "pipeline.py"
            if pipeline_file.is_file():
                target_modules.append(_module_name(pipeline_file))
    assert target_modules, "Expected at least one routed VisualGen Modeling V2 target"

    # Single-process import in registry order; static scan guards against duplicate op definitions.
    for mod_name in target_modules:
        importlib.import_module(mod_name)

    defined_in: dict[str, set[Path]] = defaultdict(set)
    missing_ops: list[str] = []
    for family_dir in _families():
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(_REPO)
            for _, op_qualname in _extract_registered_trtllm_ops(path):
                defined_in[op_qualname].add(where)
            for lineno, op_name in _extract_static_trtllm_op_calls(path):
                if not hasattr(torch.ops.trtllm, op_name):
                    missing_ops.append(
                        f"{where}:{lineno} calls unregistered torch.ops.trtllm.{op_name}"
                    )
    duplicate_ops = [
        f"{op} defined in multiple files: {', '.join(str(p) for p in sorted(paths))}"
        for op, paths in sorted(defined_in.items())
        if len(paths) > 1
    ]
    assert not duplicate_ops, "\n".join(duplicate_ops)
    assert not missing_ops, "\n".join(missing_ops)


@pytest.mark.parametrize(
    "router_code",
    [
        "def route(cfg):\n    pass\n",
        "from .a.pipeline import A\nfrom .b.pipeline import B\n"
        "def route(cfg):\n    return A if cfg else B\n",
    ],
)
def test_routed_targets_rejects_unresolved_router(tmp_path: Path, router_code: str) -> None:
    family_dir = tmp_path / _MODELS_REL / "demo"
    family_dir.mkdir(parents=True)
    (family_dir / "__init__.py").write_text("", encoding="utf-8")
    (family_dir / "pipeline_registry.py").write_text(router_code, encoding="utf-8")
    with pytest.raises(AssertionError):
        _routed_targets_for_family(family_dir, repo=tmp_path)


@pytest.mark.parametrize(
    "init_reexport",
    [
        "from .target_a.pipeline import PipelineA\n",
        f"from {_MODELS_PACKAGE}.demo.target_a.pipeline import PipelineA\n",
    ],
)
def test_reexported_sibling_target_and_private_runtime_imports_are_rejected(
    tmp_path: Path, init_reexport: str
) -> None:
    family_dir = tmp_path / _MODELS_REL / "demo"
    (family_dir / "target_a").mkdir(parents=True)
    (family_dir / "target_b").mkdir(parents=True)
    (family_dir / "target_c").mkdir(parents=True)
    (family_dir / "__init__.py").write_text(init_reexport, encoding="utf-8")
    (family_dir / "packing.py").write_text("X = 1\n", encoding="utf-8")
    (family_dir / "pipeline_registry.py").write_text(
        "from .target_a.pipeline import PipelineA\n"
        "from .target_b.pipeline import PipelineB\n"
        "from .target_c.pipeline import PipelineC\n"
        "def route(cfg):\n"
        "    if cfg == 1:\n"
        "        return PipelineA\n"
        "    if cfg == 2:\n"
        "        return PipelineB\n"
        "    return PipelineC\n",
        encoding="utf-8",
    )
    (family_dir / "target_a" / "pipeline.py").write_text(
        "from .. import packing\nclass PipelineA: pass\n", encoding="utf-8"
    )
    (family_dir / "target_b" / "pipeline.py").write_text(
        "from .. import PipelineA\n"
        "from tensorrt_llm._torch.visual_gen.pipeline import _PrivateHelper\n"
        "class PipelineB: pass\n",
        encoding="utf-8",
    )
    (family_dir / "target_c" / "pipeline.py").write_text(
        f"from {_MODELS_PACKAGE} import demo as family\nclass PipelineC: pass\n",
        encoding="utf-8",
    )
    reach = _find_target_reach_violations(repo=tmp_path)
    assert any("target_b/pipeline.py" in msg and "PipelineA" in msg for msg in reach), reach
    assert any(
        "target_c/pipeline.py" in msg
        and f"imports {_MODELS_PACKAGE}.demo (family __init__.py re-exports sibling target(s): target_a)"
        in msg
        for msg in reach
    ), reach
    assert not any("target_a/pipeline.py" in msg for msg in reach), reach
    priv = _find_private_boundary_violations(repo=tmp_path)
    assert any("_PrivateHelper" in msg for msg in priv), priv


def test_env_var_allowlist_checks_static_imported_dynamic_and_stale_entries(
    tmp_path: Path,
) -> None:
    v2_root = tmp_path / _V2_REL
    (tmp_path / "tensorrt_llm/_torch").mkdir(parents=True)
    (tmp_path / "tensorrt_llm/_torch/shared_consts.py").write_text(
        'IMPORTED_ENV = "ALLOW_IMPORTED"\n', encoding="utf-8"
    )
    (v2_root / "catalog").mkdir(parents=True)
    (v2_root / "models/demo").mkdir(parents=True)
    (v2_root / "catalog/good.py").write_text(
        "import os\n"
        "from os import environ, getenv\n"
        "from tensorrt_llm._torch.shared_consts import IMPORTED_ENV\n"
        'LOCAL_ENV = "ALLOW_LOCAL"\n'
        'A = os.environ.get(IMPORTED_ENV, "0")\n'
        "B = environ[LOCAL_ENV]\n"
        'C = "ALLOW_LOCAL" in os.environ\n'
        'D = getenv("RANK", "0")\n'
        "def read_module_const() -> str | None:\n"
        "    return os.getenv(LOCAL_ENV)\n",
        encoding="utf-8",
    )
    violations, stale = _find_env_var_violations(
        repo=tmp_path,
        allowed=frozenset({"ALLOW_IMPORTED", "ALLOW_LOCAL", "STALE_KEY"}),
    )
    assert not violations, violations
    assert stale == ["STALE_KEY"]

    (v2_root / "models/demo/bad.py").write_text(
        "import os as _os\n"
        "from os import environ as _env\n"
        'REBOUND_KEY = "ALLOW_LOCAL"\n'
        'REBOUND_KEY = "UN" + "LISTED"\n'
        'SHADOWED_KEY = "ALLOW_LOCAL"\n'
        "V_REBOUND = _os.getenv(REBOUND_KEY)\n"
        "def read_param_shadow(SHADOWED_KEY: str) -> str | None:\n"
        "    return _os.getenv(SHADOWED_KEY)\n"
        "def read_local_shadow() -> str | None:\n"
        '    SHADOWED_KEY = "UNLISTED_LOCAL"\n'
        "    return _os.getenv(SHADOWED_KEY)\n"
        "def f(key: str) -> None:\n"
        '    _ = _os.getenv("UNLISTED_SWITCH")\n'
        '    _ = "UNLISTED_IN" in _env\n'
        "    _ = _os.environ.get(key)\n"
        "    alias = _os.environ\n"
        '    _os.environ.setdefault("ALLOW_LOCAL", "1")\n'
        '    _env["ALLOW_LOCAL"] = "1"\n',
        encoding="utf-8",
    )
    violations, _ = _find_env_var_violations(
        repo=tmp_path,
        allowed=frozenset({"ALLOW_IMPORTED", "ALLOW_LOCAL"}),
    )
    assert len(violations) == 9, violations
    assert any("UNLISTED_SWITCH" in msg for msg in violations)
    assert any("UNLISTED_IN" in msg for msg in violations)
    assert sum("dynamic environment variable key" in msg for msg in violations) == 4
    assert sum("outside an explicit static read" in msg for msg in violations) == 3


def _sig(params_src: str) -> inspect.Signature:
    ns: dict[str, object] = {}
    exec(f"def fn({params_src}): pass", ns)
    return inspect.signature(ns["fn"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("base_params", "override_params", "should_fail"),
    [
        # Incompatible cases
        ("ckpt, dev, skip_components=None, **kwargs", "ckpt, dev, skip=None, **kwargs", True),
        ("value=0", "value", True),
        ("*, value", "value, /", True),
        ("a, b", "b, a", True),
        ("a, b", "a, *, b", True),
        ("a, **kwargs", "a", True),
        ("", "required_extra", True),
        ("a, /, *, b", "b", True),
        ("value", "*args, extra, **kwargs", True),
        ("value", "*args, value, **kwargs", True),
        # Compatible cases
        ("a, b=1", "a, b=1, extra=2, *, kw=3, **kwargs", False),
        ("a", "a=None", False),
        ("a, /", "renamed, extra=1", False),
        ("*, value=1", "value=1", False),
        ("*args, **kwargs", "req, opt=1", False),
        ("value", "*args, **kwargs", False),
        ("a, b", "a, *args, **kwargs", False),
    ],
)
def test_override_incompatibility_cases(
    base_params: str, override_params: str, should_fail: bool
) -> None:
    reason = _override_incompatibility(_sig(override_params), _sig(base_params))
    if should_fail:
        assert reason is not None, (
            f"expected incompatibility for ({base_params}) -> ({override_params})"
        )
    else:
        assert reason is None, f"unexpected incompatibility: {reason}"


def test_test_db_registration_check_catches_unlisted_and_cpu_only_gpu_tests(tmp_path: Path) -> None:
    unit_dir = tmp_path / _UNIT_ROOT_REL / "models" / "fam" / "target"
    (unit_dir / "ops").mkdir(parents=True)
    (unit_dir / "test_cpu.py").write_text("def test_ok():\n    assert True\n")
    (unit_dir / "test_unlisted.py").write_text("def test_missing():\n    assert True\n")
    (unit_dir / "ops" / "test_gpu_op.py").write_text(
        "import pytest\n"
        "@pytest.mark.skipif(True, reason='Requires SM100 CUDA')\n"
        "def test_op():\n"
        "    pass\n"
    )
    test_db = tmp_path / _TEST_DB_REL
    test_db.mkdir(parents=True)
    (test_db / "l0_cpu.yml").write_text(
        "suite:\n"
        "  - tests:\n"
        "      - unittest/_torch/visual_gen/modeling_v2/models/fam/target/test_cpu.py\n"
        "      - unittest/_torch/visual_gen/modeling_v2/models/fam/target/ops/test_gpu_op.py\n"
    )
    violations = _find_test_db_registration_gaps(tmp_path)
    assert any("test_unlisted.py" in v and "missing from" in v for v in violations)
    assert any("test_gpu_op.py" in v and "GPU test-db" in v for v in violations)
    assert not any("test_cpu.py" in v for v in violations)

    (test_db / "l0_b200.yml").write_text(
        "suite:\n  - tests:\n      - unittest/_torch/visual_gen/modeling_v2/models/fam/target/ops\n"
    )
    violations_after = _find_test_db_registration_gaps(tmp_path)
    assert not any("test_gpu_op.py" in v for v in violations_after)


def test_cells_drive_check_rejects_bare_assert_and_accepts_parametrize(tmp_path: Path) -> None:
    op_dir = tmp_path / _V2_REL / "models" / "fam" / "target" / "ops"
    op_dir.mkdir(parents=True)
    (op_dir / "my_op.py").write_text(
        "class MyOp(OpWrapper):\n    CELLS = (Cell(why='a', spec={}),)\n"
    )
    test_dir = tmp_path / _UNIT_ROOT_REL / "models" / "fam" / "target"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_my_op.py"
    test_file.write_text("import my_op\ndef test_shell():\n    assert my_op.op.CELLS\n")
    assert _find_undriven_cells_entries(tmp_path) == [
        str((op_dir / "my_op.py").relative_to(tmp_path))
    ]
    test_file.write_text(
        "import pytest, my_op\n"
        "@pytest.mark.parametrize('cell', my_op.op.CELLS)\n"
        "def test_driven(cell):\n"
        "    assert cell\n"
    )
    assert _find_undriven_cells_entries(tmp_path) == []
