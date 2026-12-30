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

"""Validate per-backend FMHA Schema v2 performance tables and simulate winner diffs.

Runs with Python standard library only (no GPU or PyTorch required) so CI workflows
and coding agents can verify every ``perf_tables/sm<N>/<backend>.json`` file and
compute exact before-vs-after kernel selection winner flips across all ``(B, KV)``
workload coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root
else:
    from extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root

SCHEMA_VERSION = 2

REQUIRED_SIGNATURE_FIELDS: tuple[str, ...] = (
    "sm_version",
    "is_mla",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "v_head_dim",
    "has_fp8_kv_cache",
    "has_fp4_kv_cache",
    "q_dtype",
    "output_dtype",
    "tokens_per_block",
    "sparse_algorithm",
    "phase",
    "seq_len_q",
)

OPTIONAL_SIGNATURE_DEFAULTS: dict[str, Any] = {
    "sliding_window": 0,
    "has_sinks": False,
    "is_cross": False,
    "is_chunked_prefill": False,
    "kv_replicas": 1,
}

VALID_PHASES: frozenset[str] = frozenset({"context", "generation", "any"})
_SM_DIR_RE = re.compile(r"^sm(\d+)$")


def canonicalize_signature(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a static_signature dict to canonical Schema v2 field types."""
    sig: dict[str, Any] = {
        "sm_version": int(raw["sm_version"]),
        "is_mla": bool(raw["is_mla"]),
        "num_heads": int(raw["num_heads"]),
        "num_kv_heads": int(raw["num_kv_heads"]),
        "head_dim": int(raw["head_dim"]),
        "v_head_dim": int(raw["v_head_dim"]),
        "has_fp8_kv_cache": bool(raw["has_fp8_kv_cache"]),
        "has_fp4_kv_cache": bool(raw["has_fp4_kv_cache"]),
        "q_dtype": str(raw["q_dtype"]),
        "output_dtype": str(raw["output_dtype"]),
        "tokens_per_block": int(raw["tokens_per_block"]),
        "sparse_algorithm": str(raw["sparse_algorithm"]),
        "phase": str(raw["phase"]).strip().lower(),
        "seq_len_q": int(raw["seq_len_q"]),
    }
    for key, default in OPTIONAL_SIGNATURE_DEFAULTS.items():
        val = raw.get(key, default)
        if isinstance(default, bool):
            sig[key] = bool(val)
        elif isinstance(default, int):
            sig[key] = int(val)
        else:
            sig[key] = val
    return sig


def signature_key(sig: Mapping[str, Any]) -> tuple[Any, ...]:
    """Hashable canonical key for a normalized static_signature."""
    c = canonicalize_signature(sig)
    return tuple(c[k] for k in (*REQUIRED_SIGNATURE_FIELDS, *OPTIONAL_SIGNATURE_DEFAULTS))


def compact_signature_dict(sig: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize a static_signature omitting optional fields that equal their defaults."""
    c = canonicalize_signature(sig)
    out = {k: c[k] for k in REQUIRED_SIGNATURE_FIELDS}
    for k, default in OPTIONAL_SIGNATURE_DEFAULTS.items():
        if c[k] != default:
            out[k] = c[k]
    return out


def format_signature_label(sig: Mapping[str, Any]) -> str:
    """Human-readable compact label for a static_signature."""
    c = canonicalize_signature(sig)
    kind = "MLA" if c["is_mla"] else "GQA"
    kv = "fp4" if c["has_fp4_kv_cache"] else ("fp8" if c["has_fp8_kv_cache"] else "bf16")
    parts = [
        f"sm{c['sm_version']}",
        kind,
        c["phase"],
        f"H={c['num_heads']}/{c['num_kv_heads']}",
        f"D={c['head_dim']}/{c['v_head_dim']}",
        f"kv={kv}",
        f"q={c['seq_len_q']}",
    ]
    if c["sparse_algorithm"]:
        parts.append(f"sparse={c['sparse_algorithm']}")
    if c["sliding_window"] > 0:
        parts.append(f"win={c['sliding_window']}")
    if c["has_sinks"]:
        parts.append("sinks")
    if c["is_chunked_prefill"]:
        parts.append("chunked")
    if c["kv_replicas"] > 1:
        parts.append(f"rep={c['kv_replicas']}")
    return " ".join(parts)


def discover_perf_table_files(target: Path) -> list[Path]:
    """Collect per-backend Schema v2 ``*.json`` files from a file, flat dir, or multi-SM dir."""
    if target.is_file():
        return [target]
    if not target.is_dir():
        return []
    files = sorted(target.glob("*.json"))
    for subdir in sorted(p for p in target.iterdir() if p.is_dir() and _SM_DIR_RE.match(p.name)):
        files.extend(sorted(subdir.glob("*.json")))
    return files


def validate_perf_table_file(
    path: Path,
    *,
    known_backends: set[str] | None = None,
    spike_ratio_warn: float = 5.0,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Validate a single per-backend Schema v2 perf-table JSON file.

    Returns ``(errors, warnings, summary)``.
    """
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict[str, Any] = {
        "file": str(path),
        "backend": None,
        "profiles": 0,
        "samples": 0,
        "sm_versions": [],
    }

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid JSON: {exc}")
        return errors, warnings, summary

    if not isinstance(data, dict):
        errors.append("Top-level JSON value must be an object.")
        return errors, warnings, summary

    schema_version = data.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        errors.append(f"Expected schema_version={SCHEMA_VERSION}, got {schema_version!r}.")

    backend = data.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        errors.append("Missing or empty string 'backend' field.")
    else:
        summary["backend"] = backend
        if path.stem != backend:
            errors.append(f"Filename stem {path.stem!r} does not match backend {backend!r}.")
        if known_backends is not None and backend not in known_backends:
            warnings.append(
                f"Backend {backend!r} is not registered in the current FMHA AST catalog."
            )

    parent_sm: int | None = None
    m = _SM_DIR_RE.match(path.parent.name)
    if m:
        parent_sm = int(m.group(1))

    profiles = data.get("profiles")
    if not isinstance(profiles, list):
        errors.append("'profiles' must be a list.")
        return errors, warnings, summary

    seen_sigs: set[tuple[Any, ...]] = set()
    sm_versions: set[int] = set()
    total_samples = 0

    for idx, prof in enumerate(profiles):
        if not isinstance(prof, dict):
            errors.append(f"profiles[{idx}] must be an object.")
            continue
        raw_sig = prof.get("static_signature")
        if not isinstance(raw_sig, dict):
            errors.append(f"profiles[{idx}].static_signature must be an object.")
            continue
        missing = [k for k in REQUIRED_SIGNATURE_FIELDS if k not in raw_sig]
        if missing:
            errors.append(f"profiles[{idx}].static_signature missing fields: {missing}.")
            continue
        try:
            sig = canonicalize_signature(raw_sig)
        except (TypeError, ValueError) as exc:
            errors.append(f"profiles[{idx}].static_signature invalid field value: {exc}.")
            continue

        if sig["phase"] not in VALID_PHASES:
            errors.append(f"profiles[{idx}] has invalid phase {sig['phase']!r}.")
        if sig["sm_version"] <= 0:
            errors.append(
                f"profiles[{idx}] must have positive sm_version, got {sig['sm_version']}."
            )
        if parent_sm is not None and sig["sm_version"] != parent_sm:
            errors.append(
                f"profiles[{idx}] sm_version={sig['sm_version']} does not match directory "
                f"'{path.parent.name}'."
            )
        if sig["num_heads"] <= 0 or sig["head_dim"] <= 0:
            errors.append(
                f"profiles[{idx}] requires positive num_heads and head_dim "
                f"(got num_heads={sig['num_heads']}, head_dim={sig['head_dim']})."
            )
        sm_versions.add(sig["sm_version"])

        s_key = signature_key(sig)
        if s_key in seen_sigs:
            errors.append(
                f"profiles[{idx}] duplicates static_signature ({format_signature_label(sig)})."
            )
        seen_sigs.add(s_key)

        samples = prof.get("samples")
        if not isinstance(samples, list) or not samples:
            errors.append(f"profiles[{idx}].samples must be a non-empty list.")
            continue

        seen_coords: set[tuple[int, int]] = set()
        by_batch: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for s_idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                errors.append(f"profiles[{idx}].samples[{s_idx}] must be an object.")
                continue
            try:
                b = int(sample["batch_size"])
                kv = int(sample["kv_len"])
                lat = float(sample["latency_us"])
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"profiles[{idx}].samples[{s_idx}] malformed sample: {exc}.")
                continue
            if b <= 0 or kv <= 0:
                errors.append(
                    f"profiles[{idx}].samples[{s_idx}] requires positive (batch_size, kv_len), "
                    f"got ({b}, {kv})."
                )
            if not math.isfinite(lat) or lat <= 0.0:
                errors.append(
                    f"profiles[{idx}].samples[{s_idx}] requires positive finite latency_us, "
                    f"got {lat!r}."
                )
            coord = (b, kv)
            if coord in seen_coords:
                errors.append(
                    f"profiles[{idx}] has duplicate sample coordinate (batch_size={b}, kv_len={kv})."
                )
            seen_coords.add(coord)
            by_batch[b].append((kv, lat))
            total_samples += 1

        # Flag suspicious isolated single-point latency spikes within a batch row.
        for b, pts in by_batch.items():
            pts.sort()
            for i in range(1, len(pts) - 1):
                prev_lat = pts[i - 1][1]
                cur_lat = pts[i][1]
                next_lat = pts[i + 1][1]
                neighbor_max = max(prev_lat, next_lat)
                if neighbor_max > 0 and cur_lat > neighbor_max * spike_ratio_warn:
                    warnings.append(
                        f"profiles[{idx}] ({format_signature_label(sig)}) B={b} KV={pts[i][0]} "
                        f"latency {cur_lat:.3f}us is >{spike_ratio_warn:.1f}x its neighbors "
                        f"({prev_lat:.3f}us, {next_lat:.3f}us)."
                    )

    summary["profiles"] = len(profiles)
    summary["samples"] = total_samples
    summary["sm_versions"] = sorted(sm_versions)
    return errors, warnings, summary


def load_perf_table_index(
    directory: Path,
) -> dict[tuple[Any, ...], dict[str, dict[tuple[int, int], float]]]:
    """Load all Schema v2 perf tables under ``directory`` into ``sig_key -> backend -> (B,KV) -> us``."""
    index: dict[tuple[Any, ...], dict[str, dict[tuple[int, int], float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for json_file in discover_perf_table_files(directory):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            continue
        backend = str(data.get("backend", json_file.stem))
        for prof in data.get("profiles", []):
            raw_sig = prof.get("static_signature")
            if not isinstance(raw_sig, dict):
                continue
            s_key = signature_key(raw_sig)
            coords = index[s_key][backend]
            for sample in prof.get("samples", []):
                b = int(sample["batch_size"])
                kv = int(sample["kv_len"])
                lat = float(sample["latency_us"])
                if math.isfinite(lat) and lat > 0:
                    coords[(b, kv)] = lat
    return index


def load_signature_labels(directory: Path) -> dict[tuple[Any, ...], str]:
    """Map ``sig_key`` to human-readable labels for all profiles under ``directory``."""
    labels: dict[tuple[Any, ...], str] = {}
    for json_file in discover_perf_table_files(directory):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            continue
        for prof in data.get("profiles", []):
            raw_sig = prof.get("static_signature")
            if isinstance(raw_sig, dict):
                s_key = signature_key(raw_sig)
                labels.setdefault(s_key, format_signature_label(raw_sig))
    return labels


def diff_perf_table_dirs(
    base_dir: Path,
    new_dir: Path,
    *,
    tie_break_margin: float = 0.02,
) -> dict[str, Any]:
    """Compare kernel selection winners across all shared coordinates between two perf-table dirs."""
    base_index = load_perf_table_index(base_dir)
    new_index = load_perf_table_index(new_dir)
    labels = {**load_signature_labels(base_dir), **load_signature_labels(new_dir)}

    all_sigs = sorted(set(base_index) | set(new_index))
    winner_flips: list[dict[str, Any]] = []
    latency_changes: list[dict[str, Any]] = []
    evaluated_coords = 0

    for s_key in all_sigs:
        base_backends = base_index.get(s_key, {})
        new_backends = new_index.get(s_key, {})
        all_coords: set[tuple[int, int]] = set()
        for coords in base_backends.values():
            all_coords.update(coords)
        for coords in new_backends.values():
            all_coords.update(coords)

        for b, kv in sorted(all_coords):
            old_scores = {
                lib: coords[(b, kv)] for lib, coords in base_backends.items() if (b, kv) in coords
            }
            new_scores = {
                lib: coords[(b, kv)] for lib, coords in new_backends.items() if (b, kv) in coords
            }
            if not new_scores:
                continue
            evaluated_coords += 1

            for lib, new_us in sorted(new_scores.items()):
                old_us = old_scores.get(lib)
                if old_us is not None and abs(new_us - old_us) / old_us >= 1e-6:
                    latency_changes.append(
                        {
                            "signature": labels.get(s_key, str(s_key)),
                            "backend": lib,
                            "batch_size": b,
                            "kv_len": kv,
                            "old_us": round(old_us, 3),
                            "new_us": round(new_us, 3),
                            "speedup_pct": round((old_us - new_us) / old_us * 100.0, 2),
                        }
                    )

            if not old_scores:
                continue
            old_winner, old_best_us = min(old_scores.items(), key=lambda kv_pair: kv_pair[1])
            new_winner, new_best_us = min(new_scores.items(), key=lambda kv_pair: kv_pair[1])
            if old_winner != new_winner:
                old_winner_new_us = new_scores.get(old_winner, old_best_us)
                rel_gain = (
                    (old_winner_new_us - new_best_us) / old_winner_new_us
                    if old_winner_new_us > 0
                    else 0.0
                )
                if rel_gain >= tie_break_margin:
                    winner_flips.append(
                        {
                            "signature": labels.get(s_key, str(s_key)),
                            "batch_size": b,
                            "kv_len": kv,
                            "old_winner": old_winner,
                            "old_winner_us": round(old_winner_new_us, 3),
                            "new_winner": new_winner,
                            "new_winner_us": round(new_best_us, 3),
                            "gain_pct": round(rel_gain * 100.0, 2),
                        }
                    )

    return {
        "evaluated_coordinates": evaluated_coords,
        "latency_changes": latency_changes,
        "winner_flips": winner_flips,
    }


def format_diff_markdown(diff_report: dict[str, Any], *, max_rows: int = 40) -> str:
    """Render a before-vs-after winner-flip diff report as Markdown."""
    flips = diff_report["winner_flips"]
    changes = diff_report["latency_changes"]
    lines = [
        "### FMHA Perf-Table Selection Diff",
        "",
        f"- Coordinates evaluated: `{diff_report['evaluated_coordinates']}`",
        f"- Sample latency updates: `{len(changes)}`",
        f"- Winner flips: `{len(flips)}`",
        "",
    ]
    if flips:
        lines.extend(
            [
                "| Signature | Batch | KV Len | Old Winner | New Winner | Gain |",
                "|---|---:|---:|---|---|---:|",
            ]
        )
        for item in flips[:max_rows]:
            lines.append(
                f"| `{item['signature']}` | {item['batch_size']} | {item['kv_len']} | "
                f"`{item['old_winner']}` ({item['old_winner_us']:.2f}us) | "
                f"`{item['new_winner']}` ({item['new_winner_us']:.2f}us) | "
                f"+{item['gain_pct']:.1f}% |"
            )
        if len(flips) > max_rows:
            lines.append(f"\n_...and {len(flips) - max_rows} additional winner flips._")
    else:
        lines.append("_No selection winner flips across shared coordinates._")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate FMHA Schema v2 per-backend perf tables and simulate winner diffs."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Perf-table JSON file(s) or directories (defaults to packaged perf_tables/).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the TensorRT-LLM repository root.",
    )
    parser.add_argument(
        "--check-catalog",
        action="store_true",
        help="Warn when a perf-table backend name is not registered in the FMHA AST catalog.",
    )
    parser.add_argument(
        "--diff-base",
        type=Path,
        default=None,
        help="Optional baseline perf-tables directory to compute winner flips against.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format (default: text).",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    known_backends: set[str] | None = None
    if args.check_catalog:
        catalog = extract_fmha_catalog(repo_root)
        known_backends = set(catalog["libraries"]) | set(catalog["fmha_lib_groups"])

    targets = list(args.paths) if args.paths else [repo_root / PERF_TABLES_REL_DIR]
    files: list[Path] = []
    for target in targets:
        resolved = target if target.is_absolute() else (repo_root / target)
        files.extend(discover_perf_table_files(resolved))
    files = sorted(set(files))

    if not files:
        sys.stderr.write("No Schema v2 FMHA perf-table files found to validate.\n")
        return 0

    all_errors: dict[str, list[str]] = {}
    all_warnings: dict[str, list[str]] = {}
    summaries: list[dict[str, Any]] = []
    for fpath in files:
        errs, warns, summary = validate_perf_table_file(fpath, known_backends=known_backends)
        summaries.append(summary)
        if errs:
            all_errors[str(fpath)] = errs
        if warns:
            all_warnings[str(fpath)] = warns

    diff_report: dict[str, Any] | None = None
    if args.diff_base is not None:
        compare_dir = targets[0] if targets[0].is_absolute() else (repo_root / targets[0])
        diff_report = diff_perf_table_dirs(args.diff_base, compare_dir)

    if args.format == "json":
        payload: dict[str, Any] = {
            "files_checked": len(files),
            "valid": not all_errors,
            "errors": all_errors,
            "warnings": all_warnings,
            "summaries": summaries,
        }
        if diff_report is not None:
            payload["diff"] = diff_report
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        for summary in summaries:
            fpath = summary["file"]
            status = "FAIL" if fpath in all_errors else "OK"
            sys.stdout.write(
                f"[{status}] {fpath} (backend={summary['backend']}, "
                f"profiles={summary['profiles']}, samples={summary['samples']})\n"
            )
            for err in all_errors.get(fpath, []):
                sys.stdout.write(f"  ERROR: {err}\n")
            for warn in all_warnings.get(fpath, []):
                sys.stdout.write(f"  WARN: {warn}\n")
        if diff_report is not None:
            sys.stdout.write("\n" + format_diff_markdown(diff_report))

    return 1 if all_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
