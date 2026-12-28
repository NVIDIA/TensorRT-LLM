# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic conformance checks for all VisualGen Modeling V2 families and targets."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import pytest
import torch

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[5]
_VG_REL = Path("tensorrt_llm/_torch/visual_gen")
_V2_REL = _VG_REL / "modeling_v2"
_MODELS_REL = _V2_REL / "models"
_UNIT_MODELS_REL = Path("tests/unittest/_torch/visual_gen/modeling_v2/models")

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
) -> dict[str, str]:
    reexports: dict[str, str] = {}
    for filename, prefix in (
        ("__init__.py", family_pkg),
        ("pipeline_registry.py", f"{family_pkg}pipeline_registry."),
    ):
        file_path = family_dir / filename
        if not file_path.is_file():
            continue
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                top = node.module.split(".")[0]
                if top in targets:
                    for alias in node.names:
                        if alias.name != "*":
                            bound = alias.asname or alias.name
                            reexports[f"{prefix}{bound}"] = top
    return reexports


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
        reexports = _reexported_target_symbols(family_dir, family_pkg, targets)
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


def test_families_do_not_reach_each_other() -> None:
    violations = _find_cross_family_violations()
    assert not violations, "\n".join(violations)


def test_only_routing_reaches_into_targets() -> None:
    violations = _find_target_reach_violations()
    assert not violations, "\n".join(violations)


def test_family_code_imports_only_public_catalog_and_runtime_names() -> None:
    violations = _find_private_boundary_violations()
    assert not violations, "\n".join(violations)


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


def test_reexported_sibling_target_and_private_runtime_imports_are_rejected(tmp_path: Path) -> None:
    family_dir = tmp_path / _MODELS_REL / "demo"
    (family_dir / "target_a").mkdir(parents=True)
    (family_dir / "target_b").mkdir(parents=True)
    (family_dir / "__init__.py").write_text(
        "from .target_a.pipeline import PipelineA\n", encoding="utf-8"
    )
    (family_dir / "pipeline_registry.py").write_text(
        "from .target_a.pipeline import PipelineA\n"
        "from .target_b.pipeline import PipelineB\n"
        "def route(cfg):\n"
        "    if cfg:\n"
        "        return PipelineA\n"
        "    return PipelineB\n",
        encoding="utf-8",
    )
    (family_dir / "target_a" / "pipeline.py").write_text(
        "class PipelineA: pass\n", encoding="utf-8"
    )
    (family_dir / "target_b" / "pipeline.py").write_text(
        "from .. import PipelineA\n"
        "from tensorrt_llm._torch.visual_gen.pipeline import _PrivateHelper\n"
        "class PipelineB: pass\n",
        encoding="utf-8",
    )
    reach = _find_target_reach_violations(repo=tmp_path)
    assert any("PipelineA" in msg and "target_a" in msg for msg in reach), reach
    priv = _find_private_boundary_violations(repo=tmp_path)
    assert any("_PrivateHelper" in msg for msg in priv), priv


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
        # Compatible cases
        ("a, b=1", "a, b=1, extra=2, *, kw=3, **kwargs", False),
        ("a", "a=None", False),
        ("a, /", "renamed, extra=1", False),
        ("*, value=1", "value=1", False),
        ("*args, **kwargs", "req, opt=1", False),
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
