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

"""Detect FMHA backend/dependency updates from a git diff and emit per-backend sync plans.

Exit codes:
    0: No FMHA backend changes requiring perf-table synchronization.
    2: One or more FMHA backends changed and require perf-table / selection updates.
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
        FMHA_BACKEND_REL_DIR,
        PERF_TABLES_REL_DIR,
        REGISTRY_REL_PATH,
        extract_fmha_catalog,
        find_repo_root,
    )
    from .perf_tables import SCHEMA_VERSION, canonicalize_signature, signature_key
else:
    from extract_fmha_catalog import (
        FMHA_BACKEND_REL_DIR,
        PERF_TABLES_REL_DIR,
        REGISTRY_REL_PATH,
        extract_fmha_catalog,
        find_repo_root,
    )
    from perf_tables import SCHEMA_VERSION, canonicalize_signature, signature_key

WATCHED_FMHA_GLOBS: tuple[str, ...] = (
    "tensorrt_llm/_torch/attention/backends/fmha/*.py",
    "tensorrt_llm/_torch/attention/backends/prims_ts/*.py",
    "tensorrt_llm/_torch/attention/backends/fp4_mla/*.py",
    "tensorrt_llm/_torch/attention/kernels/blackwell/mla/*.py",
    "tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py",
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

_NON_BACKEND_MODULES: frozenset[str] = frozenset(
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

_PRIMS_TS_LIBS = (
    "prims_ts",
    "prims_ts_block_sparse",
    "prims_ts_sparse_mla",
    "prims_ts_dsa_sparse_mla",
)
_EXTERNAL_DEP_RULES: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (
        re.compile(r"\bflashinfer(?:-python)?\b", re.IGNORECASE),
        "flashinfer-python",
        ("flashinfer_sparse_mla", *_PRIMS_TS_LIBS),
    ),
    (
        re.compile(r"\bnvidia-cutlass-dsl\b", re.IGNORECASE),
        "nvidia-cutlass-dsl",
        ("cute_dsl_mla", *_PRIMS_TS_LIBS, "flash_attn4_generation", "fp4_mla"),
    ),
    (re.compile(r"^triton\b", re.IGNORECASE), "triton", ("triton_custom_mask",)),
)
_FETCH_CONTENT_LIBS = {
    "flashmla": ("flash_mla",),
    "cutlass": ("trtllm_gen", "cute_dsl_mla", "fmha_v2", "flash_attn4_generation"),
}

DEFAULT_SM_VERSIONS: tuple[int, ...] = (100, 103, 107)
DEFAULT_BATCH_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_KV_GRID: tuple[int, ...] = (1024, 4096, 16384, 65536)

_PERF_PREFIXES = (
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
_SUPPORT_METHODS = frozenset(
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
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_CUTE_DSL_CUSTOM_OPS_PATH = "tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py"
_CUTE_DSL_MLA_KERNEL_DIR = "tensorrt_llm/_torch/attention/kernels/blackwell/mla/"
_CUTE_DSL_MLA_SYMBOL_RE = re.compile(
    r"^(?:CuteDSL.*Mla.*Runner|cute_dsl_mla_decode_.*)$",
    re.IGNORECASE,
)


def is_watched_fmha_path(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/")
    return any(fnmatch.fnmatch(normalized, pat) for pat in WATCHED_FMHA_GLOBS)


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _diff_code_lines(git_diff: str) -> list[str]:
    out: list[str] = []
    for raw in git_diff.splitlines():
        if raw.startswith(("+++", "---", "@@")):
            continue
        if raw.startswith(("+", "-")):
            s = raw[1:].strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def _changed_new_line_numbers(git_diff: str) -> set[int]:
    new_lines: set[int] = set()
    cur = 0
    for line in git_diff.splitlines():
        m = _HUNK_RE.match(line)
        if m:
            cur = int(m.group(2))
        elif line.startswith(("+++", "---")):
            continue
        elif line.startswith("-"):
            if cur > 0:
                new_lines.add(cur)
        elif line.startswith("+"):
            new_lines.add(cur)
            cur += 1
        else:
            cur += 1
    return new_lines


def _iter_module_statements(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Flatten top-level statements and blocks inside conditional/try wrappers."""
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            out.extend(_iter_module_statements(stmt.body))
            out.extend(_iter_module_statements(stmt.orelse))
        elif isinstance(stmt, ast.Try):
            out.extend(_iter_module_statements(stmt.body))
            for handler in stmt.handlers:
                out.extend(_iter_module_statements(handler.body))
            out.extend(_iter_module_statements(stmt.orelse))
            out.extend(_iter_module_statements(stmt.finalbody))
        else:
            out.append(stmt)
    return out


def _find_changed_scoped_symbols(
    source_path: Path,
    git_diff: str,
    symbol_re: re.Pattern[str],
    *,
    source_text: str | None = None,
) -> list[str]:
    """Return changed symbol names matching ``symbol_re`` within a shared Python module."""
    if _is_non_functional_py_diff(git_diff):
        return []
    if source_text is None:
        if not source_path.is_file():
            return []
        source_text = source_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source_text, filename=str(source_path))
    except SyntaxError:
        return ["<unparsed>"]

    changed_lines = _changed_new_line_numbers(git_diff)
    if not changed_lines:
        return []

    matched: list[str] = []
    for node in _iter_module_statements(tree.body):
        if isinstance(node, ast.ClassDef) and symbol_re.match(node.name):
            cls_start = getattr(node, "lineno", 0)
            cls_end = getattr(node, "end_lineno", cls_start) or cls_start
            if not any(cls_start <= ln <= cls_end for ln in changed_lines):
                continue
            member_hits: list[str] = []
            for member in node.body:
                m_start = getattr(member, "lineno", 0)
                m_end = getattr(member, "end_lineno", m_start) or m_start
                if not any(m_start <= ln <= m_end for ln in changed_lines):
                    continue
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    member_hits.append(f"{node.name}.{member.name}")
                elif isinstance(member, (ast.Assign, ast.AnnAssign)):
                    targets = member.targets if isinstance(member, ast.Assign) else [member.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            member_hits.append(f"{node.name}.{tgt.id}")
            for sym in member_hits or [node.name]:
                if sym not in matched:
                    matched.append(sym)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and symbol_re.match(
            node.name
        ):
            fn_start = getattr(node, "lineno", 0)
            fn_end = getattr(node, "end_lineno", fn_start) or fn_start
            if any(fn_start <= ln <= fn_end for ln in changed_lines):
                if node.name not in matched:
                    matched.append(node.name)
    return matched


def map_external_dep_change_to_libs(rel_path: str, git_diff: str) -> tuple[list[str], list[str]]:
    n = rel_path.replace("\\", "/")
    libs: list[str] = []
    deps: list[str] = []

    def _add(label: str, items: tuple[str, ...]) -> None:
        if label not in deps:
            deps.append(label)
        for lib in items:
            if lib not in libs:
                libs.append(lib)

    if n == "requirements.txt":
        for line in _diff_code_lines(git_diff):
            for pat, label, items in _EXTERNAL_DEP_RULES:
                if pat.search(line):
                    _add(label, items)
    elif n == "3rdparty/vendor_sources.lock.yaml":
        if "flashinfer-prims-ts" in git_diff.lower():
            _add("flashinfer-prims-ts", _PRIMS_TS_LIBS)
    elif n == "3rdparty/fetch_content.json":
        low = git_diff.lower()
        for key, items in _FETCH_CONTENT_LIBS.items():
            if f'"{key}"' in low or f"/{key}" in low:
                _add(key, items)
    elif n == "3rdparty/vendor_patches/flashinfer-prims-ts.patch":
        _add("flashinfer-prims-ts.patch", _PRIMS_TS_LIBS)
    elif fnmatch.fnmatch(n, "3rdparty/patches/flashmla*.patch"):
        _add("flashmla.patch", ("flash_mla",))
    elif n.startswith("tensorrt_llm/_torch/attention/backends/prims_ts/"):
        _add("prims_ts_kernels", _PRIMS_TS_LIBS)
    elif n.startswith("tensorrt_llm/_torch/attention/backends/fp4_mla/"):
        _add("fp4_mla_kernels", ("fp4_mla",))
    return libs, deps


def _map_cpp_path_to_libs(rel_path: str) -> tuple[list[str], list[str]]:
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
    code_lines = _diff_code_lines(git_diff)
    if not code_lines:
        return True
    non_func = (
        re.compile(r'^["\']{1,3}.*["\']{0,3},?$'),
        re.compile(r"^logger\.(debug|info|warning|error)\b"),
    )
    return all(any(p.match(line) for p in non_func) for line in code_lines)


def _classify_python_file_diff(
    source_path: Path, git_diff: str, *, source_text: str | None = None
) -> tuple[str, list[str], list[str]]:
    if _is_non_functional_py_diff(git_diff):
        return "non_functional", [], []
    if source_text is None:
        if not source_path.is_file():
            return "removed_backend", [], ["context", "generation"]
        source_text = source_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source_text, filename=str(source_path))
    except SyntaxError:
        return "potential_perf_change", [], ["context", "generation"]

    new_lines = _changed_new_line_numbers(git_diff)
    changed_symbols: list[str] = []
    affected_phases: set[str] = set()
    has_perf = has_support = has_compile_cost = False

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                start = getattr(member, "lineno", 0)
                end = getattr(member, "end_lineno", start) or start
                if not any(start <= ln <= end for ln in new_lines):
                    continue
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    changed_symbols.append(f"{node.name}.{member.name}")
                    if member.name.startswith(_PERF_PREFIXES):
                        has_perf = True
                        if "context" in member.name:
                            affected_phases.add("context")
                        elif "generation" in member.name:
                            affected_phases.add("generation")
                        else:
                            affected_phases.update(("context", "generation"))
                    elif member.name in _SUPPORT_METHODS:
                        has_support = True
                        affected_phases.update(("context", "generation"))
                    else:
                        has_perf = True
                        affected_phases.update(("context", "generation"))
                elif isinstance(member, (ast.Assign, ast.AnnAssign)):
                    targets = member.targets if isinstance(member, ast.Assign) else [member.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            changed_symbols.append(f"{node.name}.{tgt.id}")
                            if tgt.id == "compile_cost":
                                has_compile_cost = True
                            elif tgt.id.startswith("supports_"):
                                has_support = True
                                affected_phases.update(("context", "generation"))
                            else:
                                has_perf = True
                                affected_phases.update(("context", "generation"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = getattr(node, "lineno", 0)
            end = getattr(node, "end_lineno", start) or start
            if any(start <= ln <= end for ln in new_lines):
                has_perf = True
                affected_phases.update(("context", "generation"))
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
    return "potential_perf_change", changed_symbols, ["context", "generation"]


def _discover_sms(perf_tables_dir: Path, explicit: list[int] | None) -> list[int]:
    if explicit:
        return sorted(set(explicit))
    if perf_tables_dir.is_dir():
        found = [
            int(m.group(1))
            for p in sorted(perf_tables_dir.iterdir())
            if p.is_dir() and (m := _SM_DIR_RE.match(p.name))
        ]
        if found:
            return found
    return list(DEFAULT_SM_VERSIONS)


def _sweeps_for_new_backend(
    backend_name: str,
    lib_info: dict[str, Any] | None,
    sm_version: int,
    phases: set[str],
    perf_tables_dir: Path,
) -> list[dict[str, Any]]:
    is_mla = "mla" in backend_name or (
        lib_info is not None and any("mla" in p for p in lib_info.get("phases_served", []))
    )
    sm_dir = perf_tables_dir / f"sm{sm_version}"
    if sm_dir.is_dir():
        seen: set[tuple[Any, ...]] = set()
        sweeps: list[dict[str, Any]] = []
        for peer in sorted(sm_dir.glob("*.json")):
            try:
                data = json.loads(peer.read_text(encoding="utf-8"))
            except Exception:
                continue
            if data.get("schema_version") != SCHEMA_VERSION:
                continue
            for prof in data.get("profiles", []):
                if not isinstance(prof.get("static_signature"), dict):
                    continue
                sig = canonicalize_signature(prof["static_signature"])
                if (
                    sig["sm_version"] != sm_version
                    or bool(sig["is_mla"]) != is_mla
                    or sig["phase"] not in phases
                ):
                    continue
                key = signature_key(sig)
                if key in seen:
                    continue
                seen.add(key)
                sweeps.append(
                    {
                        **sig,
                        "candidate_libs": [backend_name],
                        "batch_sizes": sorted(
                            {int(s["batch_size"]) for s in prof.get("samples", [])}
                        )
                        or list(DEFAULT_BATCH_GRID),
                        "kv_lens": sorted({int(s["kv_len"]) for s in prof.get("samples", [])})
                        or list(DEFAULT_KV_GRID),
                    }
                )
        if sweeps:
            return sweeps

    return [
        {
            "sm_version": sm_version,
            "is_mla": is_mla,
            "num_heads": 128 if is_mla else 32,
            "num_kv_heads": (1 if ph == "generation" else 128) if is_mla else 8,
            "head_dim": (576 if ph == "generation" else 192) if is_mla else 128,
            "v_head_dim": (512 if ph == "generation" else 128) if is_mla else 128,
            "has_fp8_kv_cache": False,
            "has_fp4_kv_cache": False,
            "q_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "tokens_per_block": 64 if is_mla else 32,
            "sparse_algorithm": "",
            "phase": ph,
            "seq_len_q": 0 if ph == "context" else 1,
            "candidate_libs": [backend_name],
            "batch_sizes": list(DEFAULT_BATCH_GRID),
            "kv_lens": list(DEFAULT_KV_GRID),
        }
        for ph in sorted(phases)
    ]


def build_benchmark_plan(
    manifest: dict[str, Any],
    perf_tables_dir: Path,
    catalog: dict[str, Any],
    *,
    sm_versions: list[int] | None = None,
) -> dict[str, Any]:
    """Build a targeted per-SM, per-backend Schema v2 benchmark plan."""
    target_sms = _discover_sms(perf_tables_dir, sm_versions)
    bench_backends = [b for b in manifest["affected_backends"] if b["needs_benchmark"]]
    if not bench_backends:
        return {
            "schema_version": 2,
            "needs_benchmark": False,
            "target_sms": target_sms,
            "plans": [],
        }

    plans: list[dict[str, Any]] = []
    for sm in target_sms:
        sm_sweeps: list[dict[str, Any]] = []
        sm_backends: list[str] = []
        for entry in bench_backends:
            tb = entry["table_backend"]
            phases = set(entry.get("affected_phases") or ("context", "generation"))
            table_path = perf_tables_dir / f"sm{sm}" / f"{tb}.json"
            if tb not in sm_backends:
                sm_backends.append(tb)
            if table_path.is_file():
                data = json.loads(table_path.read_text(encoding="utf-8"))
                for prof in data.get("profiles", []):
                    if not isinstance(prof.get("static_signature"), dict):
                        continue
                    sig = canonicalize_signature(prof["static_signature"])
                    if sig["phase"] not in phases and sig["phase"] != "any":
                        continue
                    sm_sweeps.append(
                        {
                            **sig,
                            "candidate_libs": [tb],
                            "batch_sizes": sorted(
                                {int(s["batch_size"]) for s in prof.get("samples", [])}
                            )
                            or list(DEFAULT_BATCH_GRID),
                            "kv_lens": sorted({int(s["kv_len"]) for s in prof.get("samples", [])})
                            or list(DEFAULT_KV_GRID),
                        }
                    )
            else:
                sm_sweeps.extend(
                    _sweeps_for_new_backend(
                        tb, catalog["libraries"].get(entry["backend"]), sm, phases, perf_tables_dir
                    )
                )
        if sm_sweeps:
            plans.append(
                {
                    "sm_version": sm,
                    "sm_versions": [sm],
                    "changed_backends": sm_backends,
                    "sweeps": sm_sweeps,
                }
            )

    return {
        "schema_version": 2,
        "needs_benchmark": bool(plans),
        "target_sms": target_sms,
        "plans": plans,
    }


def detect_changes(
    repo_root: Path,
    *,
    base_ref: str,
    head_ref: str = "HEAD",
    perf_tables_dir: Path | None = None,
    sm_versions: list[int] | None = None,
) -> dict[str, Any]:
    """Detect FMHA backend changes between ``base_ref`` and ``head_ref``."""
    catalog = extract_fmha_catalog(repo_root)
    fallback_members = set(catalog["fmha_lib_groups"].get("fallback", ()))
    tables_dir = perf_tables_dir or (repo_root / PERF_TABLES_REL_DIR)
    file_to_libs: dict[str, list[str]] = {}
    for name, info in catalog["libraries"].items():
        file_to_libs.setdefault(info["file"], []).append(name)

    changed_sources: list[dict[str, Any]] = []
    impacts: dict[str, dict[str, Any]] = {}

    def _record(
        lib: str,
        *,
        classification: str,
        reason: str,
        source_file: str,
        changed_symbols: list[str] | None = None,
        phases: list[str] | None = None,
        needs_benchmark: bool = False,
    ) -> None:
        tb = "fallback" if lib in fallback_members else lib
        rec = impacts.setdefault(
            tb,
            {
                "backend": lib,
                "table_backend": tb,
                "member_backends": [],
                "classifications": [],
                "reasons": [],
                "source_files": [],
                "changed_symbols": [],
                "affected_phases": [],
                "needs_benchmark": False,
                "action": "update_perf_table",
            },
        )
        for field, val in (
            ("member_backends", lib),
            ("classifications", classification),
            ("reasons", reason),
            ("source_files", source_file),
        ):
            if val not in rec[field]:
                rec[field].append(val)
        for sym in changed_symbols or ():
            if sym not in rec["changed_symbols"]:
                rec["changed_symbols"].append(sym)
        for ph in phases or ():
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
                "backend": lib,
                "table_backend": tb,
                "classification": classification,
            }
        )

    for line in _run_git(
        repo_root, ["diff", "--name-status", f"{base_ref}..{head_ref}"]
    ).splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status, rel_path = parts[0], parts[-1].replace("\\", "/")
        if not is_watched_fmha_path(rel_path):
            continue
        diff_text = _run_git(repo_root, ["diff", "-U3", f"{base_ref}..{head_ref}", "--", rel_path])

        if rel_path in {
            "requirements.txt",
            "3rdparty/vendor_sources.lock.yaml",
            "3rdparty/fetch_content.json",
        } or rel_path.startswith(
            (
                "3rdparty/",
                "tensorrt_llm/_torch/attention/backends/prims_ts/",
                "tensorrt_llm/_torch/attention/backends/fp4_mla/",
            )
        ):
            ext_libs, ext_deps = map_external_dep_change_to_libs(rel_path, diff_text)
            for lib in ext_libs:
                _record(
                    lib,
                    classification="external_dep_perf_change",
                    reason=f"External dependency/kernel update ({', '.join(ext_deps)})",
                    source_file=rel_path,
                    phases=["context", "generation"],
                    needs_benchmark=True,
                )
        elif rel_path == _CUTE_DSL_CUSTOM_OPS_PATH:
            try:
                head_source = _run_git(repo_root, ["show", f"{head_ref}:{rel_path}"])
            except RuntimeError:
                head_source = None
            matched_syms = _find_changed_scoped_symbols(
                repo_root / rel_path,
                diff_text,
                _CUTE_DSL_MLA_SYMBOL_RE,
                source_text=head_source,
            )
            if matched_syms:
                _record(
                    "cute_dsl_mla",
                    classification="potential_perf_change",
                    reason="CuTe DSL MLA AutoTuner runner/op updated",
                    source_file=rel_path,
                    changed_symbols=matched_syms,
                    phases=["generation"],
                    needs_benchmark=True,
                )
        elif rel_path.startswith(_CUTE_DSL_MLA_KERNEL_DIR):
            if not _is_non_functional_py_diff(diff_text):
                _record(
                    "cute_dsl_mla",
                    classification="potential_perf_change",
                    reason=f"CuTe DSL MLA kernel source changed ({rel_path})",
                    source_file=rel_path,
                    phases=["generation"],
                    needs_benchmark=True,
                )
        elif rel_path.startswith("cpp/"):
            cpp_libs, cpp_phases = _map_cpp_path_to_libs(rel_path)
            for lib in cpp_libs:
                _record(
                    lib,
                    classification="potential_perf_change",
                    reason=f"Native C++ FMHA source changed ({rel_path})",
                    source_file=rel_path,
                    phases=cpp_phases,
                    needs_benchmark=True,
                )
        elif rel_path == REGISTRY_REL_PATH.as_posix():
            if not _is_non_functional_py_diff(diff_text):
                for code_line in _diff_code_lines(diff_text):
                    for lib in catalog["libraries"]:
                        if f'"{lib}"' in code_line or f"'{lib}'" in code_line:
                            _record(
                                lib,
                                classification="support_change",
                                reason="FMHA registry modified",
                                source_file=rel_path,
                            )
        elif rel_path.startswith(FMHA_BACKEND_REL_DIR.as_posix() + "/"):
            if Path(rel_path).name in _NON_BACKEND_MODULES:
                continue
            libs_in_file = file_to_libs.get(rel_path, []) or [Path(rel_path).stem]
            if status.startswith("D"):
                _record(
                    Path(rel_path).stem,
                    classification="removed_backend",
                    reason=f"Backend deleted ({rel_path})",
                    source_file=rel_path,
                )
            elif status.startswith("A"):
                for lib in libs_in_file:
                    info = catalog["libraries"].get(lib)
                    phases = (
                        sorted(
                            {
                                "context" if "context" in p else "generation"
                                for p in info.get("phases_served", [])
                            }
                        )
                        if info
                        else ["context", "generation"]
                    )
                    _record(
                        lib,
                        classification="new_backend",
                        reason=f"New backend added ({rel_path})",
                        source_file=rel_path,
                        phases=phases or ["context", "generation"],
                        needs_benchmark=True,
                    )
            else:
                try:
                    head_source = _run_git(repo_root, ["show", f"{head_ref}:{rel_path}"])
                except RuntimeError:
                    head_source = None
                cls, syms, phases = _classify_python_file_diff(
                    repo_root / rel_path, diff_text, source_text=head_source
                )
                if cls != "non_functional":
                    for lib in libs_in_file:
                        _record(
                            lib,
                            classification=cls,
                            reason=f"FMHA backend updated ({cls})",
                            source_file=rel_path,
                            changed_symbols=syms,
                            phases=phases,
                            needs_benchmark=(cls == "potential_perf_change"),
                        )

    target_sms = _discover_sms(tables_dir, sm_versions)
    affected = sorted(impacts.values(), key=lambda r: r["table_backend"])
    for rec in affected:
        rec["target_perf_tables"] = [
            str(tables_dir / f"sm{sm}" / f"{rec['table_backend']}.json") for sm in target_sms
        ]

    return {
        "schema_version": 2,
        "base_ref": base_ref,
        "head_ref": head_ref,
        "target_sms": target_sms,
        "needs_update": bool(affected),
        "needs_benchmark": any(b["needs_benchmark"] for b in affected),
        "affected_backends": affected,
        "changed_sources": changed_sources,
    }


def format_manifest_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        "## FMHA Kernel Selection Sync Triage",
        "",
        f"- Range: `{manifest['base_ref']}` -> `{manifest['head_ref']}`",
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
            "| Perf Table | Changed Libs | Classification | Action | Phases | Benchmark? |",
            "|---|---|---|---|---|---|",
        ]
    )
    for b in manifest["affected_backends"]:
        lines.append(
            f"| `{b['table_backend']}.json` | {', '.join(f'`{m}`' for m in b['member_backends'])} | "
            f"`{', '.join(b['classifications'])}` | `{b['action']}` | "
            f"`{', '.join(b['affected_phases']) or 'all'}` | {'yes' if b['needs_benchmark'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA backend changes and build Schema v2 benchmark plans."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--base", type=str, required=True, help="Git base ref/SHA.")
    parser.add_argument("--head", type=str, default="HEAD", help="Git head ref/SHA.")
    parser.add_argument("--perf-tables-dir", type=Path, default=None)
    parser.add_argument("--sm-versions", type=str, default=None)
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--benchmark-plan-output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    sm_list = (
        [
            int(t.strip().lower().removeprefix("sm"))
            for t in args.sm_versions.split(",")
            if t.strip()
        ]
        if args.sm_versions
        else None
    )
    manifest = detect_changes(
        repo_root,
        base_ref=args.base,
        head_ref=args.head,
        perf_tables_dir=args.perf_tables_dir,
        sm_versions=sm_list,
    )

    if args.benchmark_plan_output is not None:
        tables_dir = args.perf_tables_dir or (repo_root / PERF_TABLES_REL_DIR)
        plan = build_benchmark_plan(
            manifest, tables_dir, extract_fmha_catalog(repo_root), sm_versions=sm_list
        )
        args.benchmark_plan_output.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_plan_output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    out = (
        json.dumps(manifest, indent=2) + "\n"
        if args.format == "json"
        else format_manifest_markdown(manifest)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    return 2 if manifest["needs_update"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
