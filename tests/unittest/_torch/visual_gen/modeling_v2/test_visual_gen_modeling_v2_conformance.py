# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic conformance checks for all VisualGen Modeling V2 families and targets."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
from pathlib import Path
from types import ModuleType

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[5]
_VG_ROOT = _REPO / "tensorrt_llm/_torch/visual_gen"
_V2_ROOT = _VG_ROOT / "modeling_v2"
_MODELS_ROOT = _V2_ROOT / "models"
_UNIT_MODELS_ROOT = _REPO / "tests/unittest/_torch/visual_gen/modeling_v2/models"

_VG_PACKAGE = "tensorrt_llm._torch.visual_gen"
_V2_PACKAGE = f"{_VG_PACKAGE}.modeling_v2"
_MODELS_PACKAGE = f"{_V2_PACKAGE}.models"
_PUBLIC_BOUNDARY_PREFIXES = (
    f"{_V2_PACKAGE}.catalog.",
    "tensorrt_llm._torch.modeling_v2.catalog.",
)
# Runtime internal types explicitly shared by VisualGen pipelines.
_ALLOWED_PRIVATE_IMPORTS = frozenset(
    {
        f"{_VG_PACKAGE}.pipeline._PipelineUlyssesCEContext",
        f"{_V2_PACKAGE}._native.load_native_op",
        "tensorrt_llm._torch.modeling_v2.catalog._op",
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


def _families() -> list[Path]:
    return sorted(
        p
        for p in _MODELS_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "__init__.py").is_file()
    )


def _routed_targets_for_family(family_dir: Path) -> set[str]:
    router_file = family_dir / "pipeline_registry.py"
    if not router_file.is_file():
        return set()
    tree = ast.parse(router_file.read_text(encoding="utf-8"))
    targets = _SOURCE.routed_targets(tree, function_name="route")
    return set(targets) if targets else set()


def _module_package(path: Path) -> str:
    return ".".join(path.parent.relative_to(_REPO).parts)


def _module_name(path: Path) -> str:
    rel = path.relative_to(_REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imported_symbols(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, _ = _SOURCE.imported_names(tree, _module_package(path))
    return names


def test_families_do_not_reach_each_other() -> None:
    families = {f.name for f in _families()}
    violations: list[str] = []
    for family_dir in _families():
        family = family_dir.name
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(_REPO)
            for name in _imported_symbols(path):
                if name.startswith(f"{_MODELS_PACKAGE}."):
                    owner = name[len(_MODELS_PACKAGE) + 1 :].split(".")[0]
                    if owner in families and owner != family:
                        violations.append(f"{where} imports {name}")
    assert not violations, "\n".join(violations)


def test_only_routing_reaches_into_targets() -> None:
    violations: list[str] = []
    for family_dir in _families():
        family = family_dir.name
        targets = _routed_targets_for_family(family_dir)
        if not targets:
            continue
        family_pkg = f"{_MODELS_PACKAGE}.{family}."
        for path in sorted(family_dir.rglob("*.py")):
            rel = path.relative_to(family_dir)
            if rel in (Path("pipeline_registry.py"), Path("__init__.py")):
                continue
            others = targets - {rel.parts[0]}
            where = path.relative_to(_REPO)
            for name in _imported_symbols(path):
                if name.startswith(family_pkg):
                    top = name[len(family_pkg) :].split(".")[0]
                    if top in others:
                        violations.append(f"{where} imports {name}")
    assert not violations, "\n".join(violations)


def test_targets_do_not_import_private_catalog_symbols() -> None:
    violations: list[str] = []
    for family_dir in _families():
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(_REPO)
            for name in _imported_symbols(path):
                if name in _ALLOWED_PRIVATE_IMPORTS:
                    continue
                if any(name.startswith(prefix) for prefix in _PUBLIC_BOUNDARY_PREFIXES):
                    leaf = name.rsplit(".", 1)[-1]
                    if leaf.startswith("_") and not leaf.startswith("__"):
                        violations.append(f"{where} imports private symbol {name}")
    assert not violations, "\n".join(violations)


def test_routed_targets_have_mirrored_unit_test_directories() -> None:
    missing: list[str] = []
    for family_dir in _families():
        family = family_dir.name
        for target in sorted(_routed_targets_for_family(family_dir)):
            unit_dir = _UNIT_MODELS_ROOT / family / target
            if not unit_dir.is_dir() or not any(unit_dir.rglob("test_*.py")):
                missing.append(
                    f"{family}/{target} missing mirrored unit tests under "
                    f"{unit_dir.relative_to(_REPO)}"
                )
    assert not missing, "\n".join(missing)


def _signature_accepts_base(
    override_sig: inspect.Signature,
    base_sig: inspect.Signature,
) -> str | None:
    o_params = list(override_sig.parameters.values())
    b_params = list(base_sig.parameters.values())
    # Skip generic abstract stubs such as BasePipeline.forward(self, *args, **kwargs).
    b_concrete = [
        p
        for p in b_params[1:]
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if not b_concrete:
        return None
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in o_params)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in o_params)
    o_by_name = {p.name: p for p in o_params}

    # Check every base parameter can be passed by the caller.
    o_pos = [
        p
        for p in o_params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    b_pos = [
        p
        for p in b_params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not has_var_pos and len(o_pos) < len(b_pos):
        return f"fewer positional parameters ({len(o_pos)} < {len(b_pos)})"

    for bp in b_params:
        if bp.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if bp.kind is inspect.Parameter.KEYWORD_ONLY:
            if bp.name not in o_by_name and not has_var_kw:
                return f"missing keyword-only parameter {bp.name!r}"
        elif bp.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            if bp.name not in o_by_name and not has_var_kw:
                return f"missing parameter {bp.name!r}"

    # Check the override does not add new required parameters absent from base.
    b_names = {p.name for p in b_params}
    for op in o_params:
        if op.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if op.name not in b_names and op.default is inspect.Parameter.empty:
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
                        if isinstance(raw, (staticmethod, classmethod)):
                            fn = raw.__func__
                        elif inspect.isfunction(raw):
                            fn = raw
                        else:
                            continue
                        base_fn = None
                        base_cls = None
                        for parent in cls.__mro__[1:]:
                            if parent.__module__.startswith(target_pkg):
                                continue
                            if not parent.__module__.startswith(f"{_VG_PACKAGE}."):
                                continue
                            if attr_name in parent.__dict__:
                                parent_raw = parent.__dict__[attr_name]
                                if isinstance(parent_raw, (staticmethod, classmethod)):
                                    base_fn = parent_raw.__func__
                                elif inspect.isfunction(parent_raw):
                                    base_fn = parent_raw
                                base_cls = parent
                                break
                        if base_fn is None or base_cls is None:
                            continue
                        reason = _signature_accepts_base(
                            inspect.signature(fn), inspect.signature(base_fn)
                        )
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


def test_all_routed_targets_coexist_and_resolve_torch_ops() -> None:
    target_modules: list[str] = []
    for family_dir in _families():
        for target in sorted(_routed_targets_for_family(family_dir)):
            pipeline_file = family_dir / target / "pipeline.py"
            if pipeline_file.is_file():
                target_modules.append(_module_name(pipeline_file))
    assert target_modules, "Expected at least one routed VisualGen Modeling V2 target"

    # Import in forward and reverse order in the same process to catch op/registry collisions.
    for mod_name in target_modules:
        importlib.import_module(mod_name)
    for mod_name in reversed(target_modules):
        importlib.import_module(mod_name)

    missing_ops: list[str] = []
    for family_dir in _families():
        for path in sorted(family_dir.rglob("*.py")):
            where = path.relative_to(_REPO)
            for lineno, op_name in _extract_static_trtllm_op_calls(path):
                if not hasattr(torch.ops.trtllm, op_name):
                    missing_ops.append(
                        f"{where}:{lineno} calls unregistered torch.ops.trtllm.{op_name}"
                    )
    assert not missing_ops, "\n".join(missing_ops)
