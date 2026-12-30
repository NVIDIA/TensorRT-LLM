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

"""Static AST-based extractor for TensorRT-LLM FMHA libraries and selection constraints.

Runs without GPU, PyTorch, or compiled C++ bindings so coding agents and CI
workflows can inspect the exact FMHA library registry, capabilities, phase
coverage, selection-method signatures, and source fingerprints anywhere.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FMHA_BACKEND_REL_DIR = Path("tensorrt_llm/_torch/attention/backends/fmha")
PERF_TABLES_REL_DIR = FMHA_BACKEND_REL_DIR / "perf_tables"
REGISTRY_REL_PATH = FMHA_BACKEND_REL_DIR / "registry.py"
DEFAULT_FINGERPRINTS_REL_PATH = Path("scripts/fmha_selection/backend_fingerprints.json")

SELECTION_METHOD_NAMES = frozenset(
    {
        "_is_available",
        "_is_supported",
        "_is_supported_with_reason",
        "_is_perf_favorable",
        "_is_default_policy",
        "_is_supported_without_kv_cache",
        "is_phase_supported",
        "serves_mixed_generation_rows",
        "selection_cache_key",
        "plan_step",
        "can_prewarm",
    }
)

CAPABILITY_ATTR_PREFIXES = ("supports_",)
CAPABILITY_ATTR_NAMES = frozenset(
    {
        "compile_cost",
        "pairs_with_whole_batch_context",
        "requires_uniform_generation_rows",
        "step_stats_field",
        "op_is_supported",
    }
)

PHASE_METHOD_MAP = {
    "run_context": "context",
    "run_generation": "generation",
    "run_mla_context": "mla_context",
    "run_mla_generation": "mla_generation",
}

NATIVE_CPP_SOURCES: dict[str, list[str]] = {
    "trtllm_gen": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
        "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.cpp",
    ],
    "flash_mla": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
    ],
    "xqa": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
        "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/decoderXQAImplJIT.cpp",
    ],
    "fmha_v2": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
        "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fused_multihead_attention_v2.cpp",
    ],
    "mmha": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
    ],
    "unfused": [
        "cpp/tensorrt_llm/thop/attentionVariant.h",
        "cpp/tensorrt_llm/thop/attentionOp.cpp",
    ],
}


@dataclass
class SymbolFingerprint:
    name: str
    lineno: int
    end_lineno: int
    ast_sha256: str


@dataclass
class FmhaLibraryRecord:
    name: str
    class_name: str
    file: str
    file_sha256: str
    base_classes: list[str]
    docstring: str
    in_default_libs: bool
    default_rank: int | None
    capabilities: dict[str, Any] = field(default_factory=dict)
    compile_cost: str = "PREBUILT"
    phases_served: list[str] = field(default_factory=list)
    selection_symbols: dict[str, SymbolFingerprint] = field(default_factory=dict)
    native_cpp_sources: list[str] = field(default_factory=list)


def find_repo_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / REGISTRY_REL_PATH).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate TensorRT-LLM repository root containing {REGISTRY_REL_PATH}."
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_eval_literal(node: ast.AST, module_constants: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in module_constants:
        return module_constants[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[Any] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                val = _safe_eval_literal(elt.value, module_constants)
                if isinstance(val, (list, tuple)):
                    out.extend(val)
                else:
                    return None
            else:
                val = _safe_eval_literal(elt, module_constants)
                if val is None and not (isinstance(elt, ast.Constant) and elt.value is None):
                    return None
                out.append(val)
        return tuple(out) if isinstance(node, ast.Tuple) else out
    if isinstance(node, ast.Subscript):
        base = _safe_eval_literal(node.value, module_constants)
        key = _safe_eval_literal(node.slice, module_constants)
        if isinstance(base, dict) and key in base:
            return base[key]
    if isinstance(node, ast.Dict):
        result: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                return None
            k = _safe_eval_literal(k_node, module_constants)
            v = _safe_eval_literal(v_node, module_constants)
            if k is None or v is None:
                return None
            result[k] = v
        return result
    return None


def _collect_module_constants(tree: ast.Module) -> dict[str, Any]:
    constants: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            val = _safe_eval_literal(stmt.value, constants)
            if val is not None:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            val = _safe_eval_literal(stmt.value, constants)
            if val is not None:
                constants[stmt.target.id] = val
    return constants


def parse_registry(repo_root: Path) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]], str]:
    """Parse ``DEFAULT_FMHA_LIBS`` and ``FMHA_LIB_GROUPS`` from ``fmha/registry.py``."""
    reg_path = repo_root / REGISTRY_REL_PATH
    source = reg_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(reg_path))
    constants = _collect_module_constants(tree)
    groups_raw = constants.get("FMHA_LIB_GROUPS", {})
    groups = {str(k): tuple(str(m) for m in v) for k, v in groups_raw.items()}
    defaults = tuple(str(m) for m in constants.get("DEFAULT_FMHA_LIBS", ()))
    return defaults, groups, file_sha256(reg_path)


def _extract_fmha_lib_decorator_name(
    cls_node: ast.ClassDef, module_constants: dict[str, Any]
) -> str | None:
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call):
            func = dec.func
            is_fmha_lib = (isinstance(func, ast.Name) and func.id == "fmha_lib") or (
                isinstance(func, ast.Attribute) and func.attr == "fmha_lib"
            )
            if is_fmha_lib and dec.args:
                val = _safe_eval_literal(dec.args[0], module_constants)
                if isinstance(val, str):
                    return val
    return None


def _ast_node_sha256(node: ast.AST) -> str:
    dumped = ast.dump(node, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def _extract_phases(cls_node: ast.ClassDef) -> list[str]:
    phases: list[str] = []
    seen: set[str] = set()
    for stmt in cls_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in PHASE_METHOD_MAP:
            phase = PHASE_METHOD_MAP[stmt.name]
            if phase not in seen:
                seen.add(phase)
                phases.append(phase)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id in PHASE_METHOD_MAP:
                    phase = PHASE_METHOD_MAP[target.id]
                    if phase not in seen:
                        seen.add(phase)
                        phases.append(phase)
    # Also scan _is_supported / _is_supported_with_reason for explicit FmhaPhase references.
    if not phases:
        phase_refs: set[str] = set()
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "FmhaPhase":
                    if node.attr == "CONTEXT":
                        phase_refs.add("context")
                    elif node.attr == "GENERATION":
                        phase_refs.add("generation")
        phases = sorted(phase_refs)
    return phases


def _extract_class_capabilities(
    cls_node: ast.ClassDef, module_constants: dict[str, Any]
) -> dict[str, Any]:
    caps: dict[str, Any] = {}
    for stmt in cls_node.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            target_name = stmt.targets[0].id
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            value_node = stmt.value
        if target_name is None or value_node is None:
            continue
        if target_name.startswith(CAPABILITY_ATTR_PREFIXES) or target_name in CAPABILITY_ATTR_NAMES:
            val = _safe_eval_literal(value_node, module_constants)
            caps[target_name] = val if val is not None else ast.unparse(value_node)
    return caps


def _resolve_compile_cost(class_name: str, caps: dict[str, Any], base_classes: list[str]) -> str:
    raw = caps.get("compile_cost")
    if isinstance(raw, str) and raw:
        return raw.rsplit(".", 1)[-1].upper()
    if "PrimsTS" in class_name or any("PrimsTS" in base for base in base_classes):
        return "SLOW_JIT"
    return "PREBUILT"


def extract_fmha_catalog(
    repo_root: Path,
    *,
    selected_libs: list[str] | None = None,
) -> dict[str, Any]:
    """Scan all ``@fmha_lib`` classes under ``backends/fmha/`` and return a structured catalog."""
    defaults, groups, registry_sha = parse_registry(repo_root)
    default_rank_map = {name: idx for idx, name in enumerate(defaults)}

    fmha_dir = repo_root / FMHA_BACKEND_REL_DIR
    records: dict[str, FmhaLibraryRecord] = {}

    for py_file in sorted(fmha_dir.glob("*.py")):
        rel_path = py_file.relative_to(repo_root).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        constants = _collect_module_constants(tree)
        f_sha = file_sha256(py_file)

        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef):
                continue
            lib_name = _extract_fmha_lib_decorator_name(stmt, constants)
            if lib_name is None:
                continue

            bases = [ast.unparse(base) for base in stmt.bases]
            doc = (ast.get_docstring(stmt) or "").splitlines()[0] if ast.get_docstring(stmt) else ""
            caps = _extract_class_capabilities(stmt, constants)
            compile_cost = _resolve_compile_cost(stmt.name, caps, bases)
            phases = _extract_phases(stmt)

            symbols: dict[str, SymbolFingerprint] = {}
            for member in stmt.body:
                if isinstance(member, ast.FunctionDef) and member.name in SELECTION_METHOD_NAMES:
                    symbols[member.name] = SymbolFingerprint(
                        name=member.name,
                        lineno=member.lineno,
                        end_lineno=member.end_lineno or member.lineno,
                        ast_sha256=_ast_node_sha256(member),
                    )

            native_cpp = [
                p for p in NATIVE_CPP_SOURCES.get(lib_name, []) if (repo_root / p).is_file()
            ]
            records[lib_name] = FmhaLibraryRecord(
                name=lib_name,
                class_name=stmt.name,
                file=rel_path,
                file_sha256=f_sha,
                base_classes=bases,
                docstring=doc,
                in_default_libs=lib_name in default_rank_map,
                default_rank=default_rank_map.get(lib_name),
                capabilities=caps,
                compile_cost=compile_cost,
                phases_served=phases,
                selection_symbols=symbols,
                native_cpp_sources=native_cpp,
            )

    if selected_libs is not None:
        expanded: list[str] = []
        seen: set[str] = set()
        for item in selected_libs:
            for member in groups.get(item, (item,)):
                if member not in seen:
                    seen.add(member)
                    expanded.append(member)
        unknown = [name for name in expanded if name not in records]
        if unknown:
            raise ValueError(f"Unknown FMHA library name(s): {unknown}.")
        filtered = {name: records[name] for name in expanded}
    else:
        filtered = records

    return {
        "registry_file": REGISTRY_REL_PATH.as_posix(),
        "registry_sha256": registry_sha,
        "default_fmha_libs": list(defaults),
        "fmha_lib_groups": {k: list(v) for k, v in groups.items()},
        "libraries": {
            name: {
                **asdict(rec),
                "selection_symbols": {
                    s_name: asdict(sym) for s_name, sym in rec.selection_symbols.items()
                },
            }
            for name, rec in filtered.items()
        },
    }


def format_catalog_markdown(catalog: dict[str, Any]) -> str:
    """Render an FMHA catalog as a concise Markdown table + symbol inventory for agents."""
    lines = [
        "# FMHA Library Capability Catalog",
        "",
        f"- Registry: `{catalog['registry_file']}` (`{catalog['registry_sha256'][:12]}`)",
        f"- Libraries included: {len(catalog['libraries'])}",
        "",
        "| Name | Class | Default Rank | Phases | File | Key Selection Symbols |",
        "|---|---|---:|---|---|---|",
    ]
    for name, info in catalog["libraries"].items():
        rank = str(info["default_rank"]) if info["default_rank"] is not None else "opt-in"
        phases = ", ".join(info["phases_served"]) or "general"
        syms = ", ".join(
            f"`{s}` (L{d['lineno']}-{d['end_lineno']})"
            for s, d in info["selection_symbols"].items()
        )
        lines.append(
            f"| `{name}` | `{info['class_name']}` | {rank} | {phases} | `{info['file']}` | {syms} |"
        )
    lines.append("")
    for name, info in catalog["libraries"].items():
        lines.append(f"## `{name}` (`{info['class_name']}`)")
        if info["docstring"]:
            lines.append(f"- Summary: {info['docstring']}")
        lines.append(f"- File: `{info['file']}` (sha256: `{info['file_sha256'][:12]}`)")
        if info["capabilities"]:
            cap_str = ", ".join(f"`{k}={v}`" for k, v in info["capabilities"].items())
            lines.append(f"- Capabilities: {cap_str}")
        if info["native_cpp_sources"]:
            cpp_str = ", ".join(f"`{p}`" for p in info["native_cpp_sources"])
            lines.append(f"- Native C++ sources: {cpp_str}")
        lines.append("")
    return "\n".join(lines)


def build_tracked_sources_snapshot(
    repo_root: Path,
    catalog: dict[str, Any],
    lib_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Build the ``tracked_sources`` section for an ``fmha_rules.json`` file."""
    tracked: dict[str, dict[str, Any]] = {
        catalog["registry_file"]: {
            "sha256": catalog["registry_sha256"],
            "libraries": ["__registry__"],
            "symbols": {},
        }
    }
    groups = catalog["fmha_lib_groups"]
    expanded: list[str] = []
    for item in lib_names:
        for member in groups.get(item, (item,)):
            if member not in expanded:
                expanded.append(member)

    for lib_name in expanded:
        info = catalog["libraries"].get(lib_name)
        if info is None:
            continue
        file_entry = tracked.setdefault(
            info["file"],
            {"sha256": info["file_sha256"], "libraries": [], "symbols": {}},
        )
        if lib_name not in file_entry["libraries"]:
            file_entry["libraries"].append(lib_name)
        for sym_name, sym_data in info["selection_symbols"].items():
            file_entry["symbols"][f"{info['class_name']}.{sym_name}"] = sym_data["ast_sha256"]
        for cpp_rel in info["native_cpp_sources"]:
            cpp_path = repo_root / cpp_rel
            if cpp_path.is_file():
                cpp_entry = tracked.setdefault(
                    cpp_rel,
                    {"sha256": file_sha256(cpp_path), "libraries": [], "symbols": {}},
                )
                if lib_name not in cpp_entry["libraries"]:
                    cpp_entry["libraries"].append(lib_name)
    return tracked


def build_backend_fingerprints(
    repo_root: Path,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a per-backend source fingerprint snapshot for drift detection."""
    cat = catalog if catalog is not None else extract_fmha_catalog(repo_root)
    backends: dict[str, dict[str, Any]] = {}
    for lib_name, info in sorted(cat["libraries"].items()):
        cpp_hashes: dict[str, str] = {}
        for cpp_rel in info["native_cpp_sources"]:
            cpp_path = repo_root / cpp_rel
            if cpp_path.is_file():
                cpp_hashes[cpp_rel] = file_sha256(cpp_path)
        backends[lib_name] = {
            "class_name": info["class_name"],
            "file": info["file"],
            "file_sha256": info["file_sha256"],
            "compile_cost": info.get("compile_cost", "PREBUILT"),
            "in_default_libs": bool(info.get("in_default_libs", False)),
            "phases_served": list(info.get("phases_served", [])),
            "selection_symbols": {
                sym_name: sym_data["ast_sha256"]
                for sym_name, sym_data in sorted(info.get("selection_symbols", {}).items())
            },
            "native_cpp_sha256": cpp_hashes,
        }
    return {
        "schema_version": 1,
        "registry_file": cat["registry_file"],
        "registry_sha256": cat["registry_sha256"],
        "default_fmha_libs": list(cat["default_fmha_libs"]),
        "fmha_lib_groups": {k: list(v) for k, v in sorted(cat["fmha_lib_groups"].items())},
        "backends": backends,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract static FMHA library metadata and selection constraints."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the TensorRT-LLM repository root (auto-detected by default).",
    )
    parser.add_argument(
        "--libs",
        type=str,
        default=None,
        help="Comma-separated list of candidate FMHA library names/groups (e.g. prims_ts,cute_dsl_mla,fallback).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--tracked-sources-only",
        action="store_true",
        help="Emit only the tracked_sources JSON snapshot for the selected --libs.",
    )
    parser.add_argument(
        "--fingerprints-only",
        action="store_true",
        help="Emit per-backend source fingerprint JSON for drift detection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (stdout if omitted).",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    selected = [tok.strip() for tok in args.libs.split(",") if tok.strip()] if args.libs else None
    catalog = extract_fmha_catalog(repo_root, selected_libs=selected)

    if args.fingerprints_only:
        output_text = json.dumps(build_backend_fingerprints(repo_root, catalog), indent=2) + "\n"
    elif args.tracked_sources_only:
        target_libs = selected if selected is not None else list(catalog["libraries"].keys())
        output_text = (
            json.dumps(build_tracked_sources_snapshot(repo_root, catalog, target_libs), indent=2)
            + "\n"
        )
    elif args.format == "markdown":
        output_text = format_catalog_markdown(catalog)
    else:
        output_text = json.dumps(catalog, indent=2) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")
    else:
        sys.stdout.write(output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
