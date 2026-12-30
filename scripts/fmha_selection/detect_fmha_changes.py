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

"""Detect FMHA backend & dependency updates and generate per-backend perf-table sync plans.

Exit codes:
    0: No FMHA backend performance/capability changes requiring perf-table updates.
    2: One or more FMHA backends changed and require perf-table / selection updates.
    1: Invalid arguments or runtime error.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import (
        DEFAULT_FINGERPRINTS_REL_PATH,
        FMHA_BACKEND_REL_DIR,
        PERF_TABLES_REL_DIR,
        REGISTRY_REL_PATH,
        build_backend_fingerprints,
        extract_fmha_catalog,
        find_repo_root,
    )
    from .validate_perf_tables import (
        SCHEMA_VERSION,
        canonicalize_signature,
        discover_perf_table_files,
        signature_key,
    )
else:
    from extract_fmha_catalog import (
        DEFAULT_FINGERPRINTS_REL_PATH,
        FMHA_BACKEND_REL_DIR,
        PERF_TABLES_REL_DIR,
        REGISTRY_REL_PATH,
        build_backend_fingerprints,
        extract_fmha_catalog,
        find_repo_root,
    )
    from validate_perf_tables import (
        SCHEMA_VERSION,
        canonicalize_signature,
        discover_perf_table_files,
        signature_key,
    )

WATCHED_FMHA_GLOBS: tuple[str, ...] = (
    "tensorrt_llm/_torch/attention/backends/fmha/*.py",
    "tensorrt_llm/_torch/attention/backends/prims_ts/*.py",
    "tensorrt_llm/_torch/attention/backends/fp4_mla/*.py",
    "cpp/tensorrt_llm/thop/*attention*.h",
    "cpp/tensorrt_llm/thop/*attention*.cpp",
    "cpp/tensorrt_llm/thop/*fmha*.h",
    "cpp/tensorrt_llm/thop/*fmha*.cpp",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/*",
    "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/*",
    "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/*",
    "cpp/kernels/xqa/*",
    "requirements.txt",
    "3rdparty/vendor_sources.lock.yaml",
    "3rdparty/vendor_patches/flashinfer-prims-ts.patch",
    "3rdparty/fetch_content.json",
    "3rdparty/patches/flashmla*.patch",
)

# Infrastructure/selector modules under backends/fmha/ that are NOT individual FMHA backends.
_NON_BACKEND_FMHA_MODULES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "combined.py",
        "global_selector.py",
        "interface.py",
        "manager.py",
        "perf_table.py",
        "phased.py",
        "registry.py",
        "selection.py",
        "thop_dispatch.py",
        "utils.py",
    }
)

_DIFF_FILTERED_EXTERNAL_DEP_FILES: frozenset[str] = frozenset(
    {
        "requirements.txt",
        "3rdparty/vendor_sources.lock.yaml",
        "3rdparty/fetch_content.json",
    }
)

_EXTERNAL_DEP_PACKAGE_LIBS: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (
        re.compile(r"\bflashinfer(?:-python)?\b", re.IGNORECASE),
        "flashinfer-python",
        (
            "flashinfer_sparse_mla",
            "prims_ts",
            "prims_ts_block_sparse",
            "prims_ts_sparse_mla",
            "prims_ts_dsa_sparse_mla",
        ),
    ),
    (
        re.compile(r"\bnvidia-cutlass-dsl\b", re.IGNORECASE),
        "nvidia-cutlass-dsl",
        (
            "cute_dsl_mla",
            "prims_ts",
            "prims_ts_block_sparse",
            "prims_ts_sparse_mla",
            "prims_ts_dsa_sparse_mla",
            "flash_attn4_generation",
            "fp4_mla",
        ),
    ),
    (
        re.compile(r"^triton\b", re.IGNORECASE),
        "triton",
        ("triton_custom_mask",),
    ),
)

_VENDOR_LOCK_LIBS: dict[str, tuple[str, ...]] = {
    "flashinfer-prims-ts": (
        "prims_ts",
        "prims_ts_block_sparse",
        "prims_ts_sparse_mla",
        "prims_ts_dsa_sparse_mla",
    ),
}

_FETCH_CONTENT_LIBS: dict[str, tuple[str, ...]] = {
    "flashmla": ("flash_mla",),
    "cutlass": ("trtllm_gen", "cute_dsl_mla", "fmha_v2", "flash_attn4_generation"),
}

DEFAULT_SM_VERSIONS: tuple[int, ...] = (100, 103, 107)
DEFAULT_BATCH_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_KV_GRID: tuple[int, ...] = (1024, 4096, 16384, 65536)

_PERF_METHOD_PREFIXES: tuple[str, ...] = (
    "run_",
    "forward",
    "_forward",
    "_run_",
    "_launch_",
    "_prepare_",
    "prepare_",
    "_is_perf_favorable",
    "plan_step",
)
_SUPPORT_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "_is_available",
        "_is_supported",
        "_is_supported_with_reason",
        "_is_default_policy",
        "_is_supported_without_kv_cache",
        "is_phase_supported",
        "serves_mixed_generation_rows",
        "selection_cache_key",
    }
)
_SM_DIR_RE = re.compile(r"^sm(\d+)$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def is_watched_fmha_path(rel_path: str) -> bool:
    """Return whether ``rel_path`` matches any watched FMHA backend or dependency glob."""
    normalized = rel_path.replace("\\", "/")
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in WATCHED_FMHA_GLOBS)


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _extract_diff_code_lines(git_diff: str) -> list[str]:
    lines: list[str] = []
    for raw in git_diff.splitlines():
        if raw.startswith(("+++", "---", "@@")):
            continue
        if raw.startswith(("+", "-")):
            stripped = raw[1:].strip()
            if stripped and not stripped.startswith("#"):
                lines.append(stripped)
    return lines


def _extract_changed_line_numbers(git_diff: str) -> tuple[set[int], set[int]]:
    """Return ``(old_lines, new_lines)`` touched by a unified diff."""
    old_lines: set[int] = set()
    new_lines: set[int] = set()
    old_cur = 0
    new_cur = 0
    for line in git_diff.splitlines():
        m = _HUNK_HEADER_RE.match(line)
        if m:
            old_cur = int(m.group(1))
            new_cur = int(m.group(3))
            continue
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("-"):
            old_lines.add(old_cur)
            old_cur += 1
        elif line.startswith("+"):
            new_lines.add(new_cur)
            new_cur += 1
        else:
            old_cur += 1
            new_cur += 1
    return old_lines, new_lines


def map_external_dep_change_to_libs(rel_path: str, git_diff: str) -> tuple[list[str], list[str]]:
    """Map an external dependency or vendored FMHA patch diff to affected FMHA backends."""
    normalized = rel_path.replace("\\", "/")
    libs: list[str] = []
    deps: list[str] = []

    def _add(dep_label: str, dep_libs: tuple[str, ...]) -> None:
        if dep_label not in deps:
            deps.append(dep_label)
        for lib in dep_libs:
            if lib not in libs:
                libs.append(lib)

    if normalized == "requirements.txt":
        for line in _extract_diff_code_lines(git_diff):
            for pat, dep_label, dep_libs in _EXTERNAL_DEP_PACKAGE_LIBS:
                if pat.search(line):
                    _add(dep_label, dep_libs)
        return libs, deps

    if normalized == "3rdparty/vendor_sources.lock.yaml":
        diff_lower = git_diff.lower()
        for vendor_key, dep_libs in _VENDOR_LOCK_LIBS.items():
            if vendor_key in diff_lower:
                _add(vendor_key, dep_libs)
        return libs, deps

    if normalized == "3rdparty/fetch_content.json":
        diff_lower = git_diff.lower()
        for fc_key, dep_libs in _FETCH_CONTENT_LIBS.items():
            if f'"{fc_key}"' in diff_lower or f"/{fc_key}" in diff_lower:
                _add(fc_key, dep_libs)
        return libs, deps

    if normalized == "3rdparty/vendor_patches/flashinfer-prims-ts.patch":
        _add("flashinfer-prims-ts.patch", _VENDOR_LOCK_LIBS["flashinfer-prims-ts"])
        return libs, deps

    if fnmatch.fnmatch(normalized, "3rdparty/patches/flashmla*.patch"):
        _add("flashmla.patch", ("flash_mla",))
        return libs, deps

    if normalized.startswith("tensorrt_llm/_torch/attention/backends/prims_ts/"):
        _add(
            "prims_ts_kernels",
            ("prims_ts", "prims_ts_block_sparse", "prims_ts_sparse_mla", "prims_ts_dsa_sparse_mla"),
        )
        return libs, deps

    if normalized.startswith("tensorrt_llm/_torch/attention/backends/fp4_mla/"):
        _add("fp4_mla_kernels", ("fp4_mla",))
        return libs, deps

    return libs, deps


def _map_cpp_path_to_libs(rel_path: str) -> tuple[list[str], list[str]]:
    """Map a native C++ FMHA kernel or thop path to ``(libs, phases)``."""
    n = rel_path.replace("\\", "/")
    if "trtllmGenKernels/fmha" in n:
        return ["trtllm_gen"], ["context", "generation"]
    if "contextFusedMultiHeadAttention" in n:
        return ["fmha_v2"], ["context"]
    if "decoderMaskedMultiheadAttention" in n:
        return ["xqa", "mmha"], ["generation"]
    if "cpp/kernels/xqa" in n:
        return ["xqa"], ["generation"]
    if "cpp/tensorrt_llm/thop/" in n:
        return ["trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused"], [
            "context",
            "generation",
        ]
    return [], []


def _is_non_functional_py_diff(git_diff: str) -> bool:
    """Return True if every changed Python line is a comment, blank line, docstring, or logger call."""
    code_lines = _extract_diff_code_lines(git_diff)
    if not code_lines:
        return True
    non_func_patterns = (
        re.compile(r'^["\']{1,3}.*["\']{0,3},?$'),
        re.compile(r"^logger\.(debug|info|warning|error)\b"),
    )
    return all(any(pat.match(line) for pat in non_func_patterns) for line in code_lines)


def _classify_python_file_diff(
    source_path: Path,
    git_diff: str,
) -> tuple[str, list[str], list[str]]:
    """Classify a changed Python FMHA backend file via AST line mapping.

    Returns ``(classification, changed_symbols, affected_phases)``.
    """
    if _is_non_functional_py_diff(git_diff):
        return "non_functional", [], []

    _, new_lines = _extract_changed_line_numbers(git_diff)
    if not source_path.is_file():
        return "removed_backend", [], ["context", "generation"]

    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    except SyntaxError:
        return "potential_perf_change", [], ["context", "generation"]

    changed_symbols: list[str] = []
    affected_phases: set[str] = set()
    has_perf = False
    has_support = False
    has_compile_cost = False

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                m_start = getattr(member, "lineno", 0)
                m_end = getattr(member, "end_lineno", m_start) or m_start
                if not any(m_start <= ln <= m_end for ln in new_lines):
                    continue
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sym = f"{node.name}.{member.name}"
                    if sym not in changed_symbols:
                        changed_symbols.append(sym)
                    if member.name.startswith(_PERF_METHOD_PREFIXES):
                        has_perf = True
                        if "context" in member.name:
                            affected_phases.add("context")
                        elif "generation" in member.name:
                            affected_phases.add("generation")
                        else:
                            affected_phases.update(("context", "generation"))
                    elif member.name in _SUPPORT_METHOD_NAMES:
                        has_support = True
                        affected_phases.update(("context", "generation"))
                    else:
                        has_perf = True
                        affected_phases.update(("context", "generation"))
                elif isinstance(member, (ast.Assign, ast.AnnAssign)):
                    targets = member.targets if isinstance(member, ast.Assign) else [member.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            sym = f"{node.name}.{tgt.id}"
                            if sym not in changed_symbols:
                                changed_symbols.append(sym)
                            if tgt.id == "compile_cost":
                                has_compile_cost = True
                            elif tgt.id.startswith("supports_"):
                                has_support = True
                                affected_phases.update(("context", "generation"))
                            else:
                                has_perf = True
                                affected_phases.update(("context", "generation"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Module-level kernel helpers (e.g. @triton.jit / @cute.kernel).
            m_start = getattr(node, "lineno", 0)
            m_end = getattr(node, "end_lineno", m_start) or m_start
            if any(m_start <= ln <= m_end for ln in new_lines):
                is_kernel = any(
                    "jit" in ast.unparse(dec) or "kernel" in ast.unparse(dec)
                    for dec in node.decorator_list
                )
                if is_kernel or node.name.startswith(("_", "launch", "run")):
                    has_perf = True
                    affected_phases.update(("context", "generation"))
                    if node.name not in changed_symbols:
                        changed_symbols.append(node.name)

    if has_perf:
        return (
            "potential_perf_change",
            changed_symbols,
            sorted(affected_phases or {"context", "generation"}),
        )
    if has_compile_cost:
        return "compile_cost_change", changed_symbols, sorted(affected_phases)
    if has_support:
        return (
            "support_change",
            changed_symbols,
            sorted(affected_phases or {"context", "generation"}),
        )
    # Conservative fallback for top-level constant changes (e.g., perf thresholds/tile sizes).
    return "potential_perf_change", changed_symbols, ["context", "generation"]


def _resolve_table_backend_name(lib_name: str, groups: dict[str, list[str]]) -> str:
    """Map individual fallback members to ``fallback`` perf table; keep others as-is."""
    fallback_members = set(groups.get("fallback", ()))
    if lib_name in fallback_members:
        return "fallback"
    return lib_name


def _discover_available_sms(perf_tables_dir: Path, explicit_sms: list[int] | None) -> list[int]:
    if explicit_sms:
        return sorted(set(int(sm) for sm in explicit_sms))
    if perf_tables_dir.is_dir():
        found = []
        for p in sorted(perf_tables_dir.iterdir()):
            m = _SM_DIR_RE.match(p.name)
            if p.is_dir() and m:
                found.append(int(m.group(1)))
        if found:
            return found
    return list(DEFAULT_SM_VERSIONS)


def _canonical_sweeps_for_new_backend(
    backend_name: str,
    lib_info: dict[str, Any] | None,
    sm_version: int,
    affected_phases: list[str],
    perf_tables_dir: Path,
) -> list[dict[str, Any]]:
    """Synthesize benchmark sweeps for a backend with no existing perf table on ``sm_version``."""
    is_mla_hint = "mla" in backend_name or (
        lib_info is not None and any("mla" in p for p in lib_info.get("phases_served", []))
    )
    sm_dir = perf_tables_dir / f"sm{sm_version}"
    phase_filter = set(affected_phases) if affected_phases else {"context", "generation"}

    # Prefer reusing real signatures from peer tables in the same SM directory.
    if sm_dir.is_dir():
        seen_sigs: set[tuple[Any, ...]] = set()
        sweeps: list[dict[str, Any]] = []
        for peer_file in sorted(sm_dir.glob("*.json")):
            try:
                peer_data = json.loads(peer_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if peer_data.get("schema_version") != SCHEMA_VERSION:
                continue
            for prof in peer_data.get("profiles", []):
                raw_sig = prof.get("static_signature")
                if not isinstance(raw_sig, dict):
                    continue
                sig = canonicalize_signature(raw_sig)
                if sig["sm_version"] != sm_version:
                    continue
                if bool(sig["is_mla"]) != bool(is_mla_hint):
                    continue
                if sig["phase"] not in phase_filter:
                    continue
                s_key = signature_key(sig)
                if s_key in seen_sigs:
                    continue
                seen_sigs.add(s_key)
                batches = sorted({int(s["batch_size"]) for s in prof.get("samples", [])})
                kv_lens = sorted({int(s["kv_len"]) for s in prof.get("samples", [])})
                sweeps.append(
                    {
                        **sig,
                        "candidate_libs": [backend_name],
                        "batch_sizes": batches or list(DEFAULT_BATCH_GRID),
                        "kv_lens": kv_lens or list(DEFAULT_KV_GRID),
                    }
                )
        if sweeps:
            return sweeps

    # Fallback canonical sweeps when perf_tables/ is empty or not yet present on main.
    sweeps = []
    if is_mla_hint:
        for phase in sorted(phase_filter):
            for fp8 in (False, True):
                sweeps.append(
                    {
                        "sm_version": sm_version,
                        "is_mla": True,
                        "num_heads": 128,
                        "num_kv_heads": 1,
                        "head_dim": 576 if phase == "generation" else 192,
                        "v_head_dim": 512 if phase == "generation" else 128,
                        "has_fp8_kv_cache": fp8,
                        "has_fp4_kv_cache": False,
                        "q_dtype": "bfloat16",
                        "output_dtype": "bfloat16",
                        "tokens_per_block": 64,
                        "sparse_algorithm": "",
                        "phase": phase,
                        "seq_len_q": 0 if phase == "context" else 1,
                        "candidate_libs": [backend_name],
                        "batch_sizes": list(DEFAULT_BATCH_GRID),
                        "kv_lens": list(DEFAULT_KV_GRID),
                    }
                )
    else:
        for phase in sorted(phase_filter):
            sweeps.append(
                {
                    "sm_version": sm_version,
                    "is_mla": False,
                    "num_heads": 32,
                    "num_kv_heads": 8,
                    "head_dim": 128,
                    "v_head_dim": 128,
                    "has_fp8_kv_cache": False,
                    "has_fp4_kv_cache": False,
                    "q_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "tokens_per_block": 32,
                    "sparse_algorithm": "",
                    "phase": phase,
                    "seq_len_q": 0 if phase == "context" else 1,
                    "candidate_libs": [backend_name],
                    "batch_sizes": list(DEFAULT_BATCH_GRID),
                    "kv_lens": list(DEFAULT_KV_GRID),
                }
            )
    return sweeps


def build_benchmark_plan(
    manifest: dict[str, Any],
    perf_tables_dir: Path,
    catalog: dict[str, Any],
    *,
    sm_versions: list[int] | None = None,
) -> dict[str, Any]:
    """Build a targeted per-SM, per-backend GPU benchmark plan from a change manifest."""
    target_sms = _discover_available_sms(perf_tables_dir, sm_versions)
    groups = catalog.get("fmha_lib_groups", {})
    plans_by_sm: list[dict[str, Any]] = []

    benchmark_backends = [b for b in manifest["affected_backends"] if b["needs_benchmark"]]
    if not benchmark_backends:
        return {
            "schema_version": 2,
            "needs_benchmark": False,
            "target_sms": target_sms,
            "plans": [],
        }

    for sm in target_sms:
        sm_sweeps: list[dict[str, Any]] = []
        sm_backends: list[str] = []
        sm_table_files: list[str] = []

        for entry in benchmark_backends:
            table_backend = entry["table_backend"]
            affected_phases = set(entry.get("affected_phases") or ("context", "generation"))
            table_path = perf_tables_dir / f"sm{sm}" / f"{table_backend}.json"

            # Candidate lib to pass to FmhaManager: fallback expands via group alias.
            candidate_lib = table_backend
            if table_backend not in sm_backends:
                sm_backends.append(table_backend)
            sm_table_files.append(str(table_path))

            if table_path.is_file():
                try:
                    data = json.loads(table_path.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                for prof in data.get("profiles", []):
                    raw_sig = prof.get("static_signature")
                    if not isinstance(raw_sig, dict):
                        continue
                    sig = canonicalize_signature(raw_sig)
                    if sig["phase"] not in affected_phases and sig["phase"] != "any":
                        continue
                    batches = sorted({int(s["batch_size"]) for s in prof.get("samples", [])})
                    kv_lens = sorted({int(s["kv_len"]) for s in prof.get("samples", [])})
                    sm_sweeps.append(
                        {
                            **sig,
                            "candidate_libs": [candidate_lib],
                            "batch_sizes": batches or list(DEFAULT_BATCH_GRID),
                            "kv_lens": kv_lens or list(DEFAULT_KV_GRID),
                        }
                    )
            else:
                lib_info = catalog["libraries"].get(entry["backend"])
                if lib_info is None and table_backend == "fallback":
                    members = groups.get("fallback", [])
                    lib_info = catalog["libraries"].get(members[0]) if members else None
                sm_sweeps.extend(
                    _canonical_sweeps_for_new_backend(
                        candidate_lib,
                        lib_info,
                        sm,
                        sorted(affected_phases),
                        perf_tables_dir,
                    )
                )

        if sm_sweeps:
            plans_by_sm.append(
                {
                    "sm_version": sm,
                    "sm_versions": [sm],
                    "changed_backends": sm_backends,
                    "target_perf_tables": sorted(set(sm_table_files)),
                    "sweeps": sm_sweeps,
                }
            )

    return {
        "schema_version": 2,
        "needs_benchmark": bool(plans_by_sm),
        "target_sms": target_sms,
        "plans": plans_by_sm,
    }


def detect_changes(
    repo_root: Path,
    *,
    base_ref: str | None = None,
    head_ref: str = "HEAD",
    perf_tables_dir: Path | None = None,
    fingerprints_path: Path | None = None,
    sm_versions: list[int] | None = None,
) -> dict[str, Any]:
    """Detect FMHA backend changes via git diff and/or source fingerprint drift."""
    catalog = extract_fmha_catalog(repo_root)
    groups = catalog["fmha_lib_groups"]
    tables_dir = (
        perf_tables_dir if perf_tables_dir is not None else (repo_root / PERF_TABLES_REL_DIR)
    )
    fp_path = (
        fingerprints_path
        if fingerprints_path is not None
        else (repo_root / DEFAULT_FINGERPRINTS_REL_PATH)
    )

    file_to_libs: dict[str, list[str]] = {}
    for lib_name, info in catalog["libraries"].items():
        file_to_libs.setdefault(info["file"], []).append(lib_name)

    changed_sources: list[dict[str, Any]] = []
    # backend -> aggregated change record
    backend_impacts: dict[str, dict[str, Any]] = {}

    def _record_backend_impact(
        lib_name: str,
        *,
        classification: str,
        reason: str,
        source_file: str,
        changed_symbols: list[str] | None = None,
        phases: list[str] | None = None,
        needs_benchmark: bool = False,
        git_diff: str = "",
    ) -> None:
        table_backend = _resolve_table_backend_name(lib_name, groups)
        rec = backend_impacts.setdefault(
            table_backend,
            {
                "backend": lib_name,
                "table_backend": table_backend,
                "member_backends": [],
                "classifications": [],
                "reasons": [],
                "source_files": [],
                "changed_symbols": [],
                "affected_phases": [],
                "needs_benchmark": False,
                "action": "update_perf_table",
                "target_perf_tables": [],
            },
        )
        if lib_name not in rec["member_backends"]:
            rec["member_backends"].append(lib_name)
        if classification not in rec["classifications"]:
            rec["classifications"].append(classification)
        if reason not in rec["reasons"]:
            rec["reasons"].append(reason)
        if source_file not in rec["source_files"]:
            rec["source_files"].append(source_file)
        for sym in changed_symbols or []:
            if sym not in rec["changed_symbols"]:
                rec["changed_symbols"].append(sym)
        for ph in phases or []:
            if ph not in rec["affected_phases"]:
                rec["affected_phases"].append(ph)
        if needs_benchmark:
            rec["needs_benchmark"] = True
        if classification == "removed_backend":
            rec["action"] = "remove_perf_table"
        elif classification == "new_backend" and rec["action"] != "remove_perf_table":
            rec["action"] = "create_perf_table"

        changed_sources.append(
            {
                "file": source_file,
                "backend": lib_name,
                "table_backend": table_backend,
                "classification": classification,
                "reason": reason,
                "changed_symbols": list(changed_symbols or []),
                "affected_phases": list(phases or []),
                "needs_benchmark": needs_benchmark,
                "git_diff": git_diff[:4000],
            }
        )

    # Mode 1: Git diff triage (--base .. --head).
    if base_ref is not None:
        raw_status = _run_git(repo_root, ["diff", "--name-status", f"{base_ref}..{head_ref}"])
        for line in raw_status.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            status = parts[0]
            rel_path = parts[-1].replace("\\", "/")
            if not is_watched_fmha_path(rel_path):
                continue

            diff_text = _run_git(
                repo_root, ["diff", "-U3", f"{base_ref}..{head_ref}", "--", rel_path]
            )

            # 1a. External dependency files or vendored kernel trees.
            if rel_path in _DIFF_FILTERED_EXTERNAL_DEP_FILES or rel_path.startswith(
                (
                    "3rdparty/",
                    "tensorrt_llm/_torch/attention/backends/prims_ts/",
                    "tensorrt_llm/_torch/attention/backends/fp4_mla/",
                )
            ):
                ext_libs, ext_deps = map_external_dep_change_to_libs(rel_path, diff_text)
                for lib_name in ext_libs:
                    _record_backend_impact(
                        lib_name,
                        classification="external_dep_perf_change",
                        reason=f"External dependency/kernel update ({', '.join(ext_deps)})",
                        source_file=rel_path,
                        phases=["context", "generation"],
                        needs_benchmark=True,
                        git_diff=diff_text,
                    )
                continue

            # 1b. Native C++ FMHA kernels / thops.
            if rel_path.startswith("cpp/"):
                cpp_libs, cpp_phases = _map_cpp_path_to_libs(rel_path)
                for lib_name in cpp_libs:
                    _record_backend_impact(
                        lib_name,
                        classification="potential_perf_change",
                        reason=f"Native C++ FMHA source changed ({rel_path})",
                        source_file=rel_path,
                        phases=cpp_phases,
                        needs_benchmark=True,
                        git_diff=diff_text,
                    )
                continue

            # 1c. Registry changes (added/removed backend in DEFAULT_FMHA_LIBS or groups).
            if rel_path == REGISTRY_REL_PATH.as_posix():
                if _is_non_functional_py_diff(diff_text):
                    continue
                for code_line in _extract_diff_code_lines(diff_text):
                    for lib_name in catalog["libraries"]:
                        if f'"{lib_name}"' in code_line or f"'{lib_name}'" in code_line:
                            _record_backend_impact(
                                lib_name,
                                classification="support_change",
                                reason="FMHA registry order/group modified",
                                source_file=rel_path,
                                phases=["context", "generation"],
                                needs_benchmark=False,
                                git_diff=diff_text,
                            )
                continue

            # 1d. Python files under tensorrt_llm/_torch/attention/backends/fmha/.
            if rel_path.startswith(FMHA_BACKEND_REL_DIR.as_posix() + "/"):
                fname = Path(rel_path).name
                if fname in _NON_BACKEND_FMHA_MODULES:
                    continue

                libs_in_file = file_to_libs.get(rel_path, [])
                if status.startswith("D"):
                    # Backend file deleted.
                    deleted_name = Path(rel_path).stem
                    _record_backend_impact(
                        deleted_name,
                        classification="removed_backend",
                        reason=f"FMHA backend module deleted ({rel_path})",
                        source_file=rel_path,
                        needs_benchmark=False,
                        git_diff=diff_text,
                    )
                    continue

                if status.startswith("A"):
                    for lib_name in libs_in_file or [Path(rel_path).stem]:
                        info = catalog["libraries"].get(lib_name)
                        phases = (
                            [
                                "context" if "context" in p else "generation"
                                for p in info.get("phases_served", [])
                            ]
                            if info
                            else ["context", "generation"]
                        )
                        _record_backend_impact(
                            lib_name,
                            classification="new_backend",
                            reason=f"New FMHA backend added ({rel_path})",
                            source_file=rel_path,
                            phases=sorted(set(phases)) or ["context", "generation"],
                            needs_benchmark=True,
                            git_diff=diff_text,
                        )
                    continue

                classification, syms, phases = _classify_python_file_diff(
                    repo_root / rel_path, diff_text
                )
                if classification == "non_functional":
                    continue
                for lib_name in libs_in_file or [Path(rel_path).stem]:
                    _record_backend_impact(
                        lib_name,
                        classification=classification,
                        reason=f"FMHA backend updated ({classification})",
                        source_file=rel_path,
                        changed_symbols=syms,
                        phases=phases,
                        needs_benchmark=(classification == "potential_perf_change"),
                        git_diff=diff_text,
                    )

    # Mode 2: Source fingerprint drift detection (runs when base_ref is None and fingerprints exist).
    elif fp_path.is_file():
        old_fp = json.loads(fp_path.read_text(encoding="utf-8"))
        cur_fp = build_backend_fingerprints(repo_root, catalog)
        old_backends: dict[str, Any] = old_fp.get("backends", {})
        cur_backends: dict[str, Any] = cur_fp.get("backends", {})

        for lib_name in sorted(set(cur_backends) - set(old_backends)):
            info = cur_backends[lib_name]
            _record_backend_impact(
                lib_name,
                classification="new_backend",
                reason="Backend newly registered since last fingerprint snapshot",
                source_file=info["file"],
                phases=["context", "generation"],
                needs_benchmark=True,
            )

        for lib_name in sorted(set(old_backends) - set(cur_backends)):
            info = old_backends[lib_name]
            _record_backend_impact(
                lib_name,
                classification="removed_backend",
                reason="Backend removed since last fingerprint snapshot",
                source_file=info["file"],
                needs_benchmark=False,
            )

        for lib_name in sorted(set(cur_backends) & set(old_backends)):
            o = old_backends[lib_name]
            c = cur_backends[lib_name]
            if o.get("compile_cost") != c.get("compile_cost"):
                _record_backend_impact(
                    lib_name,
                    classification="compile_cost_change",
                    reason=f"compile_cost changed {o.get('compile_cost')} -> {c.get('compile_cost')}",
                    source_file=c["file"],
                    changed_symbols=[f"{c['class_name']}.compile_cost"],
                    needs_benchmark=False,
                )
            elif o.get("file_sha256") != c.get("file_sha256") or o.get(
                "native_cpp_sha256"
            ) != c.get("native_cpp_sha256"):
                changed_syms = [
                    f"{c['class_name']}.{sym}"
                    for sym, h in c.get("selection_symbols", {}).items()
                    if o.get("selection_symbols", {}).get(sym) != h
                ]
                _record_backend_impact(
                    lib_name,
                    classification="potential_perf_change",
                    reason="Backend source hash drifted from fingerprint snapshot",
                    source_file=c["file"],
                    changed_symbols=changed_syms,
                    phases=["context", "generation"],
                    needs_benchmark=True,
                )

    # Populate concrete target perf-table paths for each affected backend.
    target_sms = _discover_available_sms(tables_dir, sm_versions)
    affected_backends: list[dict[str, Any]] = []
    for table_backend, rec in sorted(backend_impacts.items()):
        rec["target_perf_tables"] = [
            str(tables_dir / f"sm{sm}" / f"{table_backend}.json") for sm in target_sms
        ]
        affected_backends.append(rec)

    existing_tables = [str(p) for p in discover_perf_table_files(tables_dir)]
    needs_update = bool(affected_backends)
    needs_benchmark = any(b["needs_benchmark"] for b in affected_backends)

    return {
        "schema_version": 2,
        "base_ref": base_ref,
        "head_ref": head_ref,
        "perf_tables_dir": str(tables_dir),
        "existing_perf_table_count": len(existing_tables),
        "target_sms": target_sms,
        "needs_update": needs_update,
        "needs_benchmark": needs_benchmark,
        "affected_backends": affected_backends,
        "changed_sources": changed_sources,
    }


def format_manifest_markdown(manifest: dict[str, Any]) -> str:
    """Render an FMHA change detection manifest as Markdown for CI summaries and PR comments."""
    lines = [
        "## FMHA Kernel Selection Sync Triage",
        "",
        f"- Base/Head: `{manifest.get('base_ref') or '(fingerprint)'}` -> `{manifest.get('head_ref')}`",
        f"- Needs perf-table update: `{manifest['needs_update']}`",
        f"- Needs GPU re-benchmark: `{manifest['needs_benchmark']}`",
        f"- Target SMs: `{', '.join(f'sm{sm}' for sm in manifest['target_sms'])}`",
        "",
    ]
    if not manifest["affected_backends"]:
        lines.append("No FMHA backend capability or performance changes detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Perf Table Backend | Changed Libs | Classification | Action | Phases | Benchmark? |",
            "|---|---|---|---|---|---|",
        ]
    )
    for b in manifest["affected_backends"]:
        members = ", ".join(f"`{m}`" for m in b["member_backends"])
        cls = ", ".join(b["classifications"])
        phases = ", ".join(b["affected_phases"]) or "all"
        bench = "yes" if b["needs_benchmark"] else "no"
        lines.append(
            f"| `{b['table_backend']}.json` | {members} | `{cls}` | `{b['action']}` | `{phases}` | {bench} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA backend changes and emit per-backend perf-table sync manifests."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--base", type=str, default=None, help="Git base ref/SHA for diff triage.")
    parser.add_argument(
        "--head", type=str, default="HEAD", help="Git head ref/SHA (default: HEAD)."
    )
    parser.add_argument("--perf-tables-dir", type=Path, default=None)
    parser.add_argument("--fingerprints", type=Path, default=None)
    parser.add_argument(
        "--sm-versions",
        type=str,
        default=None,
        help="Optional comma-separated SM versions to target (e.g. 100,103,107).",
    )
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--benchmark-plan-output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    sm_list = (
        [
            int(tok.strip().lower().removeprefix("sm"))
            for tok in args.sm_versions.split(",")
            if tok.strip()
        ]
        if args.sm_versions
        else None
    )
    manifest = detect_changes(
        repo_root,
        base_ref=args.base,
        head_ref=args.head,
        perf_tables_dir=args.perf_tables_dir,
        fingerprints_path=args.fingerprints,
        sm_versions=sm_list,
    )

    if args.benchmark_plan_output is not None:
        catalog = extract_fmha_catalog(repo_root)
        tables_dir = (
            args.perf_tables_dir
            if args.perf_tables_dir is not None
            else (repo_root / PERF_TABLES_REL_DIR)
        )
        plan = build_benchmark_plan(manifest, tables_dir, catalog, sm_versions=sm_list)
        args.benchmark_plan_output.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_plan_output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    out_text = (
        json.dumps(manifest, indent=2) + "\n"
        if args.format == "json"
        else format_manifest_markdown(manifest)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)

    return 2 if manifest["needs_update"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
