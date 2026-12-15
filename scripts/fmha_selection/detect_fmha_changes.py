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
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    "cpp/tensorrt_llm/thop/*attention*.h",
    "cpp/tensorrt_llm/thop/*attention*.cpp",
    "cpp/tensorrt_llm/thop/*fmha*.h",
    "cpp/tensorrt_llm/thop/*fmha*.cpp",
    "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/**/*",
    "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/**/*",
    "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/**/*",
    "cpp/kernels/xqa/**/*",
)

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
        patch_args = ["diff", "--cached", "--unified=3", "--"]
    elif base is not None:
        rev_range = f"{base}...{head}" if head else base
        diff_args = ["diff", "--name-status", rev_range]
        patch_args = ["diff", "--unified=3", rev_range, "--"]
    else:
        return {}

    changed: dict[str, dict[str, Any]] = {}
    for line in _run_git(repo_root, diff_args).splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0]
        rel_path = parts[-1]
        if not is_watched_fmha_path(rel_path):
            continue
        patch = _run_git(repo_root, [*patch_args, rel_path])
        if len(patch) > max_diff_chars:
            patch = patch[:max_diff_chars] + "\n... [diff truncated]"
        changed[rel_path] = {
            "status": status,
            "diff": patch,
        }
    return changed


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

    # 2. Check watched git changes outside tracked_sources that may introduce new FMHA libraries
    #    or modify shared FMHA infrastructure (manager.py, interface.py, phased.py, selection.py).
    shared_infra_changes: list[dict[str, Any]] = []
    for rel_path, info in sorted(git_changes.items()):
        if rel_path in changed_files:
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

    stale = bool(changed_sources or shared_infra_changes)
    return {
        "rule_file": rel_rule_path,
        "policy_name": data.get("name", ""),
        "model_target": data.get("model_target"),
        "fmha_libs": policy_libs,
        "stale": stale,
        "affected_libraries": sorted(affected_libs),
        "changed_sources": changed_sources,
        "shared_infra_changes": shared_infra_changes,
        "affected_rules": affected_rules,
        "affected_rule_ids": [r["id"] for r in affected_rules],
        "preserved_rule_ids": preserved_rule_ids,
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
    return {
        "repo_root": str(repo_root),
        "git_mode": "staged"
        if staged
        else (f"{base}...{head or 'WORKTREE'}" if base else "fingerprint_only"),
        "watched_git_changed_files": sorted(git_changes.keys()),
        "total_rule_files": len(impacts),
        "stale_rule_files": len(stale_impacts),
        "needs_update": bool(stale_impacts),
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
