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

"""Detect FMHA source code updates and compute incremental impact on rule files.

Exit codes:
    0: All discovered FMHA rule files are up to date with FMHA sources.
    2: One or more FMHA rule files are stale and require incremental updates.
    1: Invalid arguments or runtime error.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import (
        REGISTRY_REL_PATH,
        build_tracked_sources_snapshot,
        extract_fmha_catalog,
        file_sha256,
        find_repo_root,
    )
    from .validate_rules import expand_lib_names
else:
    from extract_fmha_catalog import (
        REGISTRY_REL_PATH,
        build_tracked_sources_snapshot,
        extract_fmha_catalog,
        file_sha256,
        find_repo_root,
    )
    from validate_rules import expand_lib_names

WATCHED_FMHA_GLOBS: tuple[str, ...] = (
    "tensorrt_llm/_torch/attention/backends/fmha/*.py",
    "tensorrt_llm/_torch/attention/backends/fmha/**/*.py",
    "tensorrt_llm/_torch/attention/backends/prims_ts/**/*.py",
    "tensorrt_llm/_torch/attention/backends/fp4_mla/**/*.py",
    "cpp/tensorrt_llm/thop/*attention*.h",
    "cpp/tensorrt_llm/thop/*attention*.cpp",
    "cpp/tensorrt_llm/thop/*fmha*.h",
    "cpp/tensorrt_llm/thop/*fmha*.cpp",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/**/*",
    "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/**/*",
    "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/**/*",
    "cpp/kernels/xqa/**/*",
    "requirements.txt",
    "3rdparty/vendor_sources.lock.yaml",
    "3rdparty/vendor_patches/flashinfer-prims-ts.patch",
    "3rdparty/fetch_content.json",
    "3rdparty/patches/flashmla*.patch",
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
        ("flashinfer_trtllm_gen", "prims_ts", "prims_ts_block_sparse"),
    ),
    (
        re.compile(r"\bnvidia-cutlass-dsl\b", re.IGNORECASE),
        "nvidia-cutlass-dsl",
        ("cute_dsl_mla", "prims_ts", "prims_ts_block_sparse", "flash_attn4_generation", "fp4_mla"),
    ),
    (
        re.compile(r"^triton\b", re.IGNORECASE),
        "triton",
        ("triton_custom_mask",),
    ),
)

_VENDOR_LOCK_LIBS: dict[str, tuple[str, ...]] = {
    "flashinfer-prims-ts": ("prims_ts", "prims_ts_block_sparse"),
}

_FETCH_CONTENT_LIBS: dict[str, tuple[str, ...]] = {
    "flashmla": ("flash_mla",),
    "cutlass": ("trtllm_gen", "cute_dsl_mla", "fmha_v2", "flash_attn4_generation"),
}

DEFAULT_RULE_SEARCH_GLOBS: tuple[str, ...] = (
    "tensorrt_llm/_torch/modeling_v2/models/**/fmha_rules.json",
    "scripts/fmha_selection/examples/*fmha_rules.json",
)


def is_watched_fmha_path(rel_path: str) -> bool:
    """Return whether ``rel_path`` matches any watched FMHA code glob."""
    normalized = rel_path.replace("\\", "/")
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in WATCHED_FMHA_GLOBS)


def discover_rule_files(
    repo_root: Path,
    explicit_rules: list[Path] | None = None,
    *,
    include_examples: bool = False,
) -> list[Path]:
    """Locate ``fmha_rules.json`` files under the repository."""
    if explicit_rules:
        resolved: list[Path] = []
        for path in explicit_rules:
            full = path if path.is_absolute() else (repo_root / path)
            if full.is_dir():
                resolved.extend(sorted(full.rglob("*fmha_rules.json")))
            elif full.is_file():
                resolved.append(full)
            else:
                raise FileNotFoundError(f"Rule path not found: {path}")
        return sorted(set(resolved))

    patterns = DEFAULT_RULE_SEARCH_GLOBS if include_examples else DEFAULT_RULE_SEARCH_GLOBS[:1]
    found: set[Path] = set()
    for pattern in patterns:
        found.update(repo_root.glob(pattern))
    return sorted(found)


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


def map_external_dep_change_to_libs(rel_path: str, git_diff: str) -> tuple[list[str], list[str]]:
    """Map an external dependency or vendored FMHA helper diff to affected FMHA libraries.

    Returns ``(affected_libs, matched_dep_labels)``. For shared dependency manifests such as
    ``requirements.txt``, ``3rdparty/vendor_sources.lock.yaml``, and ``3rdparty/fetch_content.json``,
    unrelated package bumps return empty lists so they do not trigger false-positive rule updates.
    """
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
            if line.startswith("#"):
                continue
            for pattern, label, dep_libs in _EXTERNAL_DEP_PACKAGE_LIBS:
                if pattern.search(line):
                    _add(label, dep_libs)
        return libs, deps

    if normalized == "3rdparty/vendor_sources.lock.yaml":
        current_vendor: str | None = None
        for raw in git_diff.splitlines():
            if raw.startswith(("+++", "---")):
                continue
            if raw.startswith("@@"):
                current_vendor = None
                for vname in _VENDOR_LOCK_LIBS:
                    if vname in raw:
                        current_vendor = vname
                continue
            vendor_match = re.match(r"^[ +-]\s{2}([a-zA-Z0-9_-]+):\s*$", raw)
            if vendor_match:
                current_vendor = vendor_match.group(1)
                if raw.startswith(("+", "-")) and current_vendor in _VENDOR_LOCK_LIBS:
                    _add(f"vendor:{current_vendor}", _VENDOR_LOCK_LIBS[current_vendor])
                continue
            if raw.startswith(("+", "-")):
                if current_vendor in _VENDOR_LOCK_LIBS:
                    _add(f"vendor:{current_vendor}", _VENDOR_LOCK_LIBS[current_vendor])
                else:
                    for vname, dep_libs in _VENDOR_LOCK_LIBS.items():
                        if vname in raw:
                            _add(f"vendor:{vname}", dep_libs)
        return libs, deps

    if normalized == "3rdparty/fetch_content.json":
        current_name: str | None = None
        for raw in git_diff.splitlines():
            if raw.startswith(("+++", "---")):
                continue
            if raw.startswith("@@"):
                current_name = None
                for key in _FETCH_CONTENT_LIBS:
                    if key in raw.lower():
                        current_name = key
                continue
            name_match = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
            if name_match:
                current_name = name_match.group(1).lower()
                if raw.startswith(("+", "-")) and current_name in _FETCH_CONTENT_LIBS:
                    _add(f"fetch_content:{current_name}", _FETCH_CONTENT_LIBS[current_name])
                continue
            if raw.startswith(("+", "-")):
                if current_name in _FETCH_CONTENT_LIBS:
                    _add(f"fetch_content:{current_name}", _FETCH_CONTENT_LIBS[current_name])
                else:
                    low = raw.lower()
                    for key, dep_libs in _FETCH_CONTENT_LIBS.items():
                        if f'"{key}"' in low or f"/{key}" in low:
                            _add(f"fetch_content:{key}", dep_libs)
        return libs, deps

    if normalized == "3rdparty/vendor_patches/flashinfer-prims-ts.patch" or normalized.startswith(
        "tensorrt_llm/_torch/attention/backends/prims_ts/"
    ):
        _add("prims_ts_kernel", ("prims_ts", "prims_ts_block_sparse"))
        return libs, deps

    if normalized.startswith("tensorrt_llm/_torch/attention/backends/fp4_mla/"):
        _add("fp4_mla_kernel", ("fp4_mla",))
        return libs, deps

    if fnmatch.fnmatch(normalized, "3rdparty/patches/flashmla*.patch"):
        _add("flashmla_patch", ("flash_mla",))
        return libs, deps

    return libs, deps


def collect_git_changed_fmha_files(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    staged: bool = False,
    max_diff_chars: int = 4000,
) -> dict[str, dict[str, Any]]:
    """Collect changed watched FMHA files and unified diff excerpts from git."""
    if staged:
        diff_args = ["diff", "--cached", "--name-status"]
        patch_args = ["diff", "--cached", "--unified=8", "--"]
    elif base is not None:
        rev_range = f"{base}...{head}" if head else base
        diff_args = ["diff", "--name-status", rev_range]
        patch_args = ["diff", "--unified=8", rev_range, "--"]
    else:
        return {}

    changed: dict[str, dict[str, Any]] = {}
    for line in _run_git(repo_root, diff_args).splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0]
        rel_path = parts[-1].replace("\\", "/")
        if not is_watched_fmha_path(rel_path):
            continue
        full_patch = _run_git(repo_root, [*patch_args, rel_path])
        ext_libs, ext_deps = map_external_dep_change_to_libs(rel_path, full_patch)
        if rel_path in _DIFF_FILTERED_EXTERNAL_DEP_FILES and not ext_libs:
            continue
        patch = full_patch
        if len(patch) > max_diff_chars:
            patch = patch[:max_diff_chars] + "\n... [diff truncated]"
        entry: dict[str, Any] = {
            "status": status,
            "diff": patch,
        }
        if ext_libs:
            entry["external_dep_libs"] = ext_libs
            entry["external_deps"] = ext_deps
        changed[rel_path] = entry
    return changed


_PERF_DIFF_KEYWORDS = re.compile(
    r"\b("
    r"tile|tiler|split_kv|num_splits|max_split|num_warps|num_stages|cluster|"
    r"tma|mma|smem|shared_mem|occupancy|cta|schedule|fused|fuse|prefetch|"
    r"pipeline\w*|pipelining|wave|chunk_size|block_size|kernel|triton|cute|"
    r"unroll|vectoriz\w*|register|warp|launch|autotun\w*|perf_min_batch|"
    r"is_perf_favorable|kv_tile|piece_cost|min_tiles"
    r")\b",
    re.IGNORECASE,
)

_SUPPORT_SYMBOLS = {
    "_is_available",
    "is_available",
    "_is_supported",
    "is_supported",
    "_is_supported_with_reason",
}

_PERF_GATE_SYMBOLS = {
    "_is_perf_favorable",
    "is_perf_favorable",
}

_KERNEL_EXEC_SYMBOL_RE = re.compile(
    r"(^|\.)(_?run_|_?launch_|_?plan_|_?build_.*kernel|_?forward|_?dispatch|"
    r".*_kernel$|.*_mla_decode|.*_context|.*_generation)",
    re.IGNORECASE,
)

_CPP_KERNEL_PREFIXES = (
    "cpp/tensorrt_llm/kernels/",
    "cpp/kernels/xqa/",
    "cpp/tensorrt_llm/thop/",
)

_DEFAULT_BENCHMARK_BATCH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
)

_DEFAULT_BENCHMARK_KV_SEQ_LENS: tuple[int, ...] = (1024, 4096, 16384)


def _extract_diff_code_lines(git_diff: str) -> list[str]:
    """Return added/removed non-header lines from a unified diff."""
    lines: list[str] = []
    for raw in git_diff.splitlines():
        if raw.startswith(("+++", "---", "@@")):
            continue
        if raw.startswith(("+", "-")):
            content = raw[1:].strip()
            if content:
                lines.append(content)
    return lines


def _is_comment_or_log_only(code_lines: list[str]) -> bool:
    """Return True when all modified diff lines are comments, docstrings, or logging."""
    if not code_lines:
        return False
    for line in code_lines:
        if line.startswith(("#", "//", "/*", "*", "*/", '"""', "'''")):
            continue
        if re.match(r"^(logger|logging)\.(debug|info|warning|error)\(", line):
            continue
        return False
    return True


def _infer_phases_from_diff(rel_path: str, changed_symbols: list[str], git_diff: str) -> list[str]:
    """Infer whether a change affects context, generation, or both phases."""
    text = f"{rel_path} {' '.join(changed_symbols)} {git_diff}".lower()
    has_gen = any(
        tok in text
        for tok in (
            "generation",
            "decode",
            "spec_dec",
            "mtp",
            "seq_len_q",
            "split_kv",
            "xqa",
            "mmha",
        )
    )
    has_ctx = any(tok in text for tok in ("context", "prefill", "chunked_prefill"))
    if has_gen and not has_ctx:
        return ["generation"]
    if has_ctx and not has_gen:
        return ["context"]
    return ["generation", "context"]


def classify_source_change(
    rel_path: str,
    changed_symbols: list[str],
    git_diff: str,
    affected_libraries: list[str],
) -> dict[str, Any]:
    """Classify an FMHA source change to determine if GPU benchmarking is warranted."""
    code_lines = _extract_diff_code_lines(git_diff)
    if code_lines and _is_comment_or_log_only(code_lines):
        return {
            "file": rel_path,
            "categories": ["non_functional"],
            "needs_benchmark": False,
            "affected_libraries": affected_libraries,
            "affected_phases": [],
            "perf_signals": [],
            "rationale": "Diff modifies only comments, docstrings, or logging statements.",
        }

    categories: list[str] = []
    perf_signals: list[str] = []
    short_syms = {sym.split(".")[-1] for sym in changed_symbols}

    if rel_path == REGISTRY_REL_PATH.as_posix() or (short_syms & _SUPPORT_SYMBOLS):
        categories.append("support_change")
    if short_syms & _PERF_GATE_SYMBOLS:
        categories.append("perf_gate_change")
        perf_signals.append("symbol:_is_perf_favorable")

    ext_libs, ext_deps = map_external_dep_change_to_libs(rel_path, git_diff)
    if ext_libs:
        categories.append("external_dep_perf_change")
        perf_signals.extend(f"external_dep:{dep}" for dep in ext_deps)

    is_cpp_kernel = rel_path.startswith(_CPP_KERNEL_PREFIXES)
    if is_cpp_kernel:
        categories.append("kernel_perf_change")
        perf_signals.append(f"cpp_kernel:{rel_path}")

    for sym in changed_symbols:
        if _KERNEL_EXEC_SYMBOL_RE.search(sym):
            if "kernel_perf_change" not in categories:
                categories.append("kernel_perf_change")
            perf_signals.append(f"symbol:{sym}")

    # Inspect diff text for kernel/performance tuning signals (or fallback when diff is absent
    # on a Python kernel file whose non-support body changed).
    matched_kw = sorted(
        {m.group(0).lower() for m in _PERF_DIFF_KEYWORDS.finditer("\n".join(code_lines))}
    )
    if matched_kw:
        perf_signals.extend(f"kw:{kw}" for kw in matched_kw[:8])
        if (
            "kernel_perf_change" not in categories
            and "perf_gate_change" not in categories
            and "external_dep_perf_change" not in categories
        ):
            categories.append("kernel_perf_change")
    elif not changed_symbols and not git_diff and rel_path != REGISTRY_REL_PATH.as_posix():
        # File SHA changed outside parsed selection symbols (e.g. Triton/CuTeDSL kernel body
        # or top-level tuning constants) without a git diff — treat conservatively as potential
        # kernel perf change so Slurm GPU benchmarking can verify.
        categories.append("kernel_perf_change")
        perf_signals.append("file_body_outside_selection_symbols")

    if not categories:
        categories.append("support_change")

    needs_benchmark = any(
        cat in ("kernel_perf_change", "perf_gate_change", "external_dep_perf_change")
        for cat in categories
    ) and bool(affected_libraries)
    phases = _infer_phases_from_diff(rel_path, changed_symbols, git_diff) if needs_benchmark else []
    rationale_parts = []
    if "external_dep_perf_change" in categories:
        rationale_parts.append(
            f"external FMHA dependency or vendored kernel upgraded ({', '.join(ext_deps)})"
        )
    if "kernel_perf_change" in categories:
        rationale_parts.append("kernel implementation or tuning parameters modified")
    if "perf_gate_change" in categories:
        rationale_parts.append("hardcoded performance gate modified")
    if "support_change" in categories:
        rationale_parts.append("support/availability logic modified")

    return {
        "file": rel_path,
        "categories": categories,
        "needs_benchmark": needs_benchmark,
        "affected_libraries": affected_libraries,
        "affected_phases": phases,
        "perf_signals": perf_signals,
        "rationale": "; ".join(rationale_parts) or "source modified",
    }


def build_benchmark_plan_for_impact(
    data: dict[str, Any],
    rel_rule_path: str,
    catalog: dict[str, Any],
    perf_signals: list[dict[str, Any]],
    affected_rule_ids: list[str],
) -> dict[str, Any] | None:
    """Build a targeted GPU benchmark sweep plan from a policy and diff perf signals."""
    perf_items = [s for s in perf_signals if s["needs_benchmark"]]
    if not perf_items:
        return None

    groups: dict[str, list[str]] = catalog["fmha_lib_groups"]
    policy_libs = data.get("fmha_libs") or list(catalog["libraries"].keys())
    expanded_libs = list(expand_lib_names(policy_libs, groups))
    changed_libs = sorted({lib for item in perf_items for lib in item["affected_libraries"]})
    affected_phases = sorted({p for item in perf_items for p in item["affected_phases"]}) or [
        "generation"
    ]

    # Exclude unfused reference kernel from latency sweeps when fast backends exist.
    candidate_libs = [lib for lib in expanded_libs if lib != "unfused"] or expanded_libs
    rules = data.get("rules", [])
    affected_id_set = set(affected_rule_ids)
    relevant_rules = [
        r
        for r in rules
        if r.get("enabled", True)
        and (not affected_id_set or r.get("id") in affected_id_set)
        and (r.get("phase") is None or r.get("phase") in affected_phases)
    ]
    if not relevant_rules:
        relevant_rules = [r for r in rules if r.get("enabled", True)]

    sm_versions = sorted(
        {int(sm) for r in relevant_rules for sm in (r.get("when", {}).get("sm_versions") or [])}
    )
    is_mla_flags = {
        r.get("when", {}).get("is_mla")
        for r in relevant_rules
        if r.get("when", {}).get("is_mla") is not None
    }
    is_mla = (
        next(iter(is_mla_flags))
        if len(is_mla_flags) == 1
        else any("mla" in lib for lib in candidate_libs)
    )

    # Group sweep scenarios by static attention shape (phase, num_heads, has_fp8_kv_cache, seq_len_q).
    sweeps_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rule in relevant_rules:
        when = rule.get("when") or {}
        phase = rule.get("phase") or "generation"
        if phase not in affected_phases:
            continue
        head_list = when.get("num_heads") or ([128] if is_mla else [32])
        has_fp8_kv = bool(when.get("has_fp8_kv_cache", False))
        min_q = when.get("min_generation_seq_len_q")
        max_q = when.get("max_generation_seq_len_q")
        if phase == "generation":
            if min_q is not None and max_q is not None and min_q == max_q:
                q_lens = [int(min_q)]
            elif min_q is not None or max_q is not None:
                q_lens = sorted({int(v) for v in (min_q, max_q) if v is not None})
            else:
                q_lens = [1, 2, 4]
        else:
            q_lens = [1024, 4096]

        rule_thresholds = [
            int(v)
            for k in (
                "min_generation_batch_size",
                "max_generation_batch_size",
                "min_context_batch_size",
                "max_context_batch_size",
            )
            if (v := when.get(k)) is not None
        ]

        for num_heads in head_list:
            for q_len in q_lens:
                key = (phase, int(num_heads), has_fp8_kv, int(q_len))
                entry = sweeps_by_key.get(key)
                if entry is None:
                    entry = {
                        "phase": phase,
                        "is_mla": bool(when.get("is_mla", is_mla)),
                        "num_heads": int(num_heads),
                        "has_fp8_kv_cache": has_fp8_kv,
                        "seq_len_q": int(q_len),
                        "kv_seq_lens": list(_DEFAULT_BENCHMARK_KV_SEQ_LENS),
                        "batch_sizes": set(_DEFAULT_BENCHMARK_BATCH_SIZES),
                        "existing_thresholds": set(),
                        "rule_ids": [],
                        "candidate_libs": list(candidate_libs),
                    }
                    sweeps_by_key[key] = entry
                for thr in rule_thresholds:
                    entry["existing_thresholds"].add(thr)
                    for delta in (-1, 0, 1):
                        if thr + delta > 0:
                            entry["batch_sizes"].add(thr + delta)
                if rule.get("id") and rule["id"] not in entry["rule_ids"]:
                    entry["rule_ids"].append(rule["id"])

    # Fallback default sweep if rules had no explicit shape predicates.
    if not sweeps_by_key:
        for phase in affected_phases:
            sweeps_by_key[
                (phase, 128 if is_mla else 32, False, 1 if phase == "generation" else 1024)
            ] = {
                "phase": phase,
                "is_mla": bool(is_mla),
                "num_heads": 128 if is_mla else 32,
                "has_fp8_kv_cache": False,
                "seq_len_q": 1 if phase == "generation" else 1024,
                "kv_seq_lens": list(_DEFAULT_BENCHMARK_KV_SEQ_LENS),
                "batch_sizes": set(_DEFAULT_BENCHMARK_BATCH_SIZES),
                "existing_thresholds": set(),
                "rule_ids": list(affected_rule_ids),
                "candidate_libs": list(candidate_libs),
            }

    sweeps = []
    for key in sorted(sweeps_by_key.keys()):
        item = sweeps_by_key[key]
        sweeps.append(
            {
                **item,
                "batch_sizes": sorted(item["batch_sizes"]),
                "existing_thresholds": sorted(item["existing_thresholds"]),
            }
        )

    return {
        "rule_file": rel_rule_path,
        "policy_name": data.get("name", ""),
        "model_target": data.get("model_target"),
        "sm_versions": sm_versions,
        "is_mla": bool(is_mla),
        "changed_libs": changed_libs,
        "candidate_libs": candidate_libs,
        "affected_phases": affected_phases,
        "bypass_perf_gates": True,
        "sweeps": sweeps,
    }


def _file_to_libs_map(catalog: dict[str, Any]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {catalog["registry_file"]: ["__registry__"]}
    for lib_name, info in catalog["libraries"].items():
        mapping.setdefault(info["file"], []).append(lib_name)
        for cpp_rel in info.get("native_cpp_sources", []):
            mapping.setdefault(cpp_rel, []).append(lib_name)
    return mapping


def _rule_is_affected(
    rule: dict[str, Any],
    changed_files: set[str],
    changed_symbol_refs: set[str],
    affected_libs: set[str],
    groups: dict[str, list[str]],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for ref in rule.get("derived_from", []):
        if "::" in ref:
            ref_file, ref_sym = ref.split("::", 1)
            if ref in changed_symbol_refs:
                reasons.append(f"derived_from symbol changed: {ref}")
            elif ref_file in changed_files and not any(
                s.startswith(f"{ref_file}::") for s in changed_symbol_refs
            ):
                # File changed outside parsed Python selection symbols (e.g. C++ or module constants).
                reasons.append(f"derived_from file changed: {ref_file}")
            elif ref_file in changed_files and ref_sym not in {
                s.split("::", 1)[1] for s in changed_symbol_refs if s.startswith(f"{ref_file}::")
            }:
                # Different symbol changed in same file: only flag if the file has no symbol map.
                pass
        elif ref in changed_files:
            reasons.append(f"derived_from file changed: {ref}")

    if not reasons:
        rule_libs = set(expand_lib_names(rule.get("prefer", []), groups)) | set(
            expand_lib_names(rule.get("exclude", []), groups)
        )
        overlap = sorted(rule_libs & affected_libs)
        if overlap:
            reasons.append(f"references affected library(s): {', '.join(overlap)}")

    return bool(reasons), reasons


def analyze_rule_file_impact(
    repo_root: Path,
    rule_path: Path,
    catalog: dict[str, Any],
    git_changes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute incremental update impact for one ``fmha_rules.json`` file."""
    data = json.loads(rule_path.read_text(encoding="utf-8"))
    rel_rule_path = (
        rule_path.relative_to(repo_root).as_posix()
        if rule_path.is_relative_to(repo_root)
        else str(rule_path)
    )
    groups: dict[str, list[str]] = catalog["fmha_lib_groups"]
    policy_libs = data.get("fmha_libs") or list(catalog["libraries"].keys())
    expanded_policy_libs = set(expand_lib_names(policy_libs, groups))
    current_tracked = build_tracked_sources_snapshot(repo_root, catalog, policy_libs)
    recorded_tracked: dict[str, dict[str, Any]] = data.get("tracked_sources") or {}

    file_to_libs = _file_to_libs_map(catalog)
    changed_sources: list[dict[str, Any]] = []
    changed_files: set[str] = set()
    changed_symbol_refs: set[str] = set()
    affected_libs: set[str] = set()

    # 1. Compare recorded tracked_sources against current disk fingerprints and AST symbols.
    all_tracked_paths = sorted(set(recorded_tracked.keys()) | set(current_tracked.keys()))
    for rel_path in all_tracked_paths:
        rec = recorded_tracked.get(rel_path)
        cur = current_tracked.get(rel_path)
        if rec is None and cur is not None:
            changed_files.add(rel_path)
            libs = [lib for lib in cur.get("libraries", []) if lib != "__registry__"]
            affected_libs.update(libs)
            changed_sources.append(
                {
                    "file": rel_path,
                    "reason": "untracked_source_added",
                    "old_sha256": None,
                    "new_sha256": cur["sha256"],
                    "affected_libraries": libs,
                    "changed_symbols": sorted(cur.get("symbols", {}).keys()),
                    "added_symbols": sorted(cur.get("symbols", {}).keys()),
                    "removed_symbols": [],
                    "git_diff": git_changes.get(rel_path, {}).get("diff", ""),
                }
            )
            for sym in cur.get("symbols", {}):
                changed_symbol_refs.add(f"{rel_path}::{sym}")
            continue

        if rec is not None and cur is None:
            disk_path = repo_root / rel_path
            cur_sha = file_sha256(disk_path) if disk_path.is_file() else None
            if cur_sha != rec.get("sha256"):
                changed_files.add(rel_path)
                libs = [lib for lib in rec.get("libraries", []) if lib != "__registry__"]
                affected_libs.update(libs)
                changed_sources.append(
                    {
                        "file": rel_path,
                        "reason": "tracked_source_removed_or_changed",
                        "old_sha256": rec.get("sha256"),
                        "new_sha256": cur_sha,
                        "affected_libraries": libs,
                        "changed_symbols": [],
                        "added_symbols": [],
                        "removed_symbols": sorted((rec.get("symbols") or {}).keys()),
                        "git_diff": git_changes.get(rel_path, {}).get("diff", ""),
                    }
                )
            continue

        assert rec is not None and cur is not None
        if rec.get("sha256") != cur.get("sha256") or rel_path in git_changes:
            old_syms: dict[str, str] = rec.get("symbols") or {}
            new_syms: dict[str, str] = cur.get("symbols") or {}
            added_syms = sorted(set(new_syms) - set(old_syms))
            removed_syms = sorted(set(old_syms) - set(new_syms))
            modified_syms = sorted(
                s for s in set(old_syms) & set(new_syms) if old_syms[s] != new_syms[s]
            )
            all_changed_syms = sorted(set(added_syms) | set(removed_syms) | set(modified_syms))
            for sym in all_changed_syms:
                changed_symbol_refs.add(f"{rel_path}::{sym}")

            libs = [lib for lib in cur.get("libraries", []) if lib != "__registry__"]
            changed_files.add(rel_path)
            affected_libs.update(libs)
            changed_sources.append(
                {
                    "file": rel_path,
                    "reason": (
                        "fingerprint_and_git_diff"
                        if (rec.get("sha256") != cur.get("sha256") and rel_path in git_changes)
                        else (
                            "fingerprint_drift"
                            if rec.get("sha256") != cur.get("sha256")
                            else "git_diff"
                        )
                    ),
                    "old_sha256": rec.get("sha256"),
                    "new_sha256": cur.get("sha256"),
                    "affected_libraries": libs,
                    "changed_symbols": all_changed_syms,
                    "added_symbols": added_syms,
                    "removed_symbols": removed_syms,
                    "git_diff": git_changes.get(rel_path, {}).get("diff", ""),
                }
            )

    # 2. Check watched git changes outside tracked_sources that may introduce new FMHA libraries,
    #    modify shared FMHA infrastructure, or upgrade external FMHA dependencies / vendored kernels.
    shared_infra_changes: list[dict[str, Any]] = []
    external_dep_changes: list[dict[str, Any]] = []
    for rel_path, info in sorted(git_changes.items()):
        if rel_path in changed_files:
            continue
        ext_libs = info.get("external_dep_libs")
        if ext_libs is None:
            ext_libs, ext_deps = map_external_dep_change_to_libs(rel_path, info.get("diff", ""))
        else:
            ext_deps = info.get("external_deps", [])
        if ext_libs:
            relevant_ext_libs = [lib for lib in ext_libs if lib in expanded_policy_libs]
            if relevant_ext_libs:
                changed_files.add(rel_path)
                affected_libs.update(relevant_ext_libs)
                external_dep_changes.append(
                    {
                        "file": rel_path,
                        "status": info["status"],
                        "external_deps": ext_deps,
                        "affected_libraries": relevant_ext_libs,
                        "git_diff": info["diff"],
                    }
                )
            continue

        mapped_libs = file_to_libs.get(rel_path, [])
        relevant_libs = [lib for lib in mapped_libs if lib in expanded_policy_libs]
        if relevant_libs or rel_path in {
            "tensorrt_llm/_torch/attention/backends/fmha/interface.py",
            "tensorrt_llm/_torch/attention/backends/fmha/manager.py",
            "tensorrt_llm/_torch/attention/backends/fmha/phased.py",
            "tensorrt_llm/_torch/attention/backends/fmha/selection.py",
            REGISTRY_REL_PATH.as_posix(),
        }:
            changed_files.add(rel_path)
            affected_libs.update(relevant_libs)
            shared_infra_changes.append(
                {
                    "file": rel_path,
                    "status": info["status"],
                    "affected_libraries": relevant_libs,
                    "git_diff": info["diff"],
                }
            )

    # 3. Classify each rule in the policy as affected vs preserved.
    affected_rules: list[dict[str, Any]] = []
    preserved_rule_ids: list[str] = []
    for rule in data.get("rules", []):
        rule_id = str(rule.get("id", ""))
        is_hit, reasons = _rule_is_affected(
            rule, changed_files, changed_symbol_refs, affected_libs, groups
        )
        if is_hit:
            affected_rules.append({"id": rule_id, "reasons": reasons})
        else:
            preserved_rule_ids.append(rule_id)

    # 4. Classify whether changed FMHA sources represent potential kernel performance changes
    #    and build a targeted GPU benchmark sweep plan when needed.
    perf_signals: list[dict[str, Any]] = []
    for src in changed_sources:
        perf_signals.append(
            classify_source_change(
                src["file"],
                src.get("changed_symbols", []),
                src.get("git_diff", ""),
                src.get("affected_libraries", []),
            )
        )
    for infra in shared_infra_changes:
        if infra.get("affected_libraries"):
            perf_signals.append(
                classify_source_change(
                    infra["file"],
                    [],
                    infra.get("git_diff", ""),
                    infra.get("affected_libraries", []),
                )
            )
    for ext in external_dep_changes:
        perf_signals.append(
            classify_source_change(
                ext["file"],
                [],
                ext.get("git_diff", ""),
                ext.get("affected_libraries", []),
            )
        )

    affected_rule_ids = [r["id"] for r in affected_rules]
    benchmark_plan = build_benchmark_plan_for_impact(
        data, rel_rule_path, catalog, perf_signals, affected_rule_ids
    )
    perf_triage = {
        "needs_benchmark": benchmark_plan is not None,
        "perf_candidate_libs": sorted(
            {lib for s in perf_signals if s["needs_benchmark"] for lib in s["affected_libraries"]}
        ),
        "affected_phases": sorted(
            {p for s in perf_signals if s["needs_benchmark"] for p in s["affected_phases"]}
        ),
        "signals": perf_signals,
    }

    stale = bool(changed_sources or shared_infra_changes or external_dep_changes)
    return {
        "rule_file": rel_rule_path,
        "policy_name": data.get("name", ""),
        "model_target": data.get("model_target"),
        "fmha_libs": policy_libs,
        "stale": stale,
        "affected_libraries": sorted(affected_libs),
        "changed_sources": changed_sources,
        "shared_infra_changes": shared_infra_changes,
        "external_dep_changes": external_dep_changes,
        "affected_rules": affected_rules,
        "affected_rule_ids": affected_rule_ids,
        "preserved_rule_ids": preserved_rule_ids,
        "perf_triage": perf_triage,
        "benchmark_plan": benchmark_plan,
        "next_tracked_sources": current_tracked,
    }


def detect_changes(
    repo_root: Path,
    *,
    rule_paths: list[Path] | None = None,
    include_examples: bool = False,
    base: str | None = None,
    head: str | None = None,
    staged: bool = False,
) -> dict[str, Any]:
    """Run full change detection and build the incremental update manifest."""
    catalog = extract_fmha_catalog(repo_root)
    git_changes = collect_git_changed_fmha_files(repo_root, base=base, head=head, staged=staged)
    discovered = discover_rule_files(
        repo_root, explicit_rules=rule_paths, include_examples=include_examples
    )
    impacts = [
        analyze_rule_file_impact(repo_root, path, catalog, git_changes) for path in discovered
    ]
    stale_impacts = [item for item in impacts if item["stale"]]
    benchmark_plans = [
        item["benchmark_plan"] for item in stale_impacts if item.get("benchmark_plan") is not None
    ]
    return {
        "repo_root": str(repo_root),
        "git_mode": "staged"
        if staged
        else (f"{base}...{head or 'WORKTREE'}" if base else "fingerprint_only"),
        "watched_git_changed_files": sorted(git_changes.keys()),
        "total_rule_files": len(impacts),
        "stale_rule_files": len(stale_impacts),
        "needs_update": bool(stale_impacts),
        "needs_benchmark": bool(benchmark_plans),
        "benchmark_plans": benchmark_plans,
        "impacts": impacts,
    }


def format_manifest_markdown(manifest: dict[str, Any]) -> str:
    """Render an incremental update manifest as a concise Markdown summary."""
    lines = [
        "# FMHA Selection Rule Incremental Update Report",
        "",
        f"- Mode: `{manifest['git_mode']}`",
        f"- Rule files scanned: {manifest['total_rule_files']}",
        f"- Rule files needing incremental update: {manifest['stale_rule_files']}",
    ]
    if manifest["watched_git_changed_files"]:
        lines.append(
            "- Changed FMHA files (git): "
            + ", ".join(f"`{f}`" for f in manifest["watched_git_changed_files"])
        )
    lines.append("")

    if not manifest["needs_update"]:
        lines.append("All FMHA selection rule files are up to date.")
        return "\n".join(lines) + "\n"

    for impact in manifest["impacts"]:
        if not impact["stale"]:
            continue
        lines.append(
            f"## `{impact['rule_file']}` (`{impact['model_target'] or impact['policy_name']}`)"
        )
        lines.append(
            "- Affected libraries: "
            + (", ".join(f"`{lib}`" for lib in impact["affected_libraries"]) or "(registry/shared)")
        )
        affected_summary = (
            ", ".join(f"`{rid}`" for rid in impact["affected_rule_ids"])
            or "(none — refresh tracked_sources or check new libs)"
        )
        lines.append(f"- Affected rules to review/update: {affected_summary}")
        lines.append(
            "- Unaffected rules to preserve verbatim: "
            + (", ".join(f"`{rid}`" for rid in impact["preserved_rule_ids"]) or "(none)")
        )
        lines.append("- Changed sources:")
        for src in impact["changed_sources"]:
            syms = ", ".join(f"`{s}`" for s in src["changed_symbols"]) or "file-level"
            lines.append(f"  - `{src['file']}` ({src['reason']}): {syms}")
        for infra in impact["shared_infra_changes"]:
            lines.append(f"  - `{infra['file']}` (shared infra, status={infra['status']})")
        for ext in impact.get("external_dep_changes", []):
            deps = ", ".join(f"`{d}`" for d in ext.get("external_deps", [])) or "external_dep"
            lines.append(
                f"  - `{ext['file']}` (external dependency {deps}, "
                f"libs={ext.get('affected_libraries', [])})"
            )
        triage = impact.get("perf_triage") or {}
        if triage.get("needs_benchmark"):
            plan = impact.get("benchmark_plan") or {}
            lines.append(
                "- GPU benchmark recommended: **yes** "
                f"(libs={triage.get('perf_candidate_libs')}, "
                f"phases={triage.get('affected_phases')}, "
                f"sm={plan.get('sm_versions')}, "
                f"sweeps={len(plan.get('sweeps', []))})"
            )
        else:
            lines.append("- GPU benchmark recommended: no")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA code changes and compute incremental rule update impact."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--rules",
        action="append",
        type=Path,
        default=None,
        help="Specific fmha_rules.json file(s) or directory to scan (repeatable).",
    )
    parser.add_argument(
        "--include-examples",
        action="store_true",
        help="Also scan scripts/fmha_selection/examples/*fmha_rules.json.",
    )
    parser.add_argument("--base", type=str, default=None, help="Git base revision for diff mode.")
    parser.add_argument("--head", type=str, default=None, help="Git head revision for diff mode.")
    parser.add_argument("--staged", action="store_true", help="Inspect staged git changes.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write manifest to file.")
    parser.add_argument(
        "--benchmark-plan-output",
        type=Path,
        default=None,
        help="Optional path to write extracted GPU benchmark plans as JSON.",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    manifest = detect_changes(
        repo_root,
        rule_paths=args.rules,
        include_examples=args.include_examples,
        base=args.base,
        head=args.head,
        staged=args.staged,
    )

    if args.benchmark_plan_output is not None:
        args.benchmark_plan_output.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_plan_output.write_text(
            json.dumps(
                {
                    "repo_root": manifest["repo_root"],
                    "git_mode": manifest["git_mode"],
                    "needs_benchmark": manifest["needs_benchmark"],
                    "plans": manifest["benchmark_plans"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    text = (
        format_manifest_markdown(manifest)
        if args.format == "markdown"
        else json.dumps(manifest, indent=2) + "\n"
    )
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)

    return 2 if manifest["needs_update"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
