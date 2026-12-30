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

"""Incrementally merge GPU benchmark results into per-backend Schema v2 perf tables.

Updates ONLY the ``perf_tables/sm<N>/<backend>.json`` file(s) for changed backends,
leaving unaffected backends and untouched workload signatures verbatim. Supports
hysteresis gating (``--min-rel-delta``, ``--min-sigma``) to prevent noisy git churn
on unchanged coordinates while always adding newly measured points.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import PERF_TABLES_REL_DIR, find_repo_root
    from .validate_perf_tables import (
        SCHEMA_VERSION,
        canonicalize_signature,
        compact_signature_dict,
        diff_perf_table_dirs,
        format_diff_markdown,
        signature_key,
        validate_perf_table_file,
    )
else:
    from extract_fmha_catalog import PERF_TABLES_REL_DIR, find_repo_root
    from validate_perf_tables import (
        SCHEMA_VERSION,
        canonicalize_signature,
        compact_signature_dict,
        diff_perf_table_dirs,
        format_diff_markdown,
        signature_key,
        validate_perf_table_file,
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_perf_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _parse_benchmark_record_signature(rec: Mapping[str, Any], default_sm: int) -> dict[str, Any]:
    phase = str(rec.get("phase", "")).strip().lower() or "any"
    raw_q_dtype = rec.get("q_dtype")
    q_dtype = str(raw_q_dtype) if raw_q_dtype is not None else "bfloat16"
    if "output_dtype" in rec and rec["output_dtype"] is not None:
        output_dtype = str(rec["output_dtype"])
    else:
        output_dtype = q_dtype
    return canonicalize_signature(
        {
            "sm_version": int(rec.get("sm_version", default_sm) or default_sm),
            "is_mla": bool(rec.get("is_mla", False)),
            "num_heads": int(rec.get("num_heads", 0) or 0),
            "num_kv_heads": int(rec.get("num_kv_heads", rec.get("num_heads", 0)) or 0),
            "head_dim": int(rec.get("head_dim", 0) or 0),
            "v_head_dim": int(rec.get("v_head_dim", rec.get("head_dim", 0)) or 0),
            "has_fp8_kv_cache": bool(rec.get("has_fp8_kv_cache", False)),
            "has_fp4_kv_cache": bool(rec.get("has_fp4_kv_cache", False)),
            "q_dtype": q_dtype,
            "output_dtype": output_dtype,
            "tokens_per_block": int(rec.get("tokens_per_block", 0) or 0),
            "sparse_algorithm": str(rec.get("sparse_algorithm") or ""),
            "phase": phase,
            "seq_len_q": 0 if phase == "context" else int(rec.get("seq_len_q", 1) or 1),
            "sliding_window": max(0, int(rec.get("sliding_window", 0) or 0)),
            "has_sinks": bool(rec.get("has_sinks", False)),
            "is_cross": bool(rec.get("is_cross", False)),
            "is_chunked_prefill": bool(rec.get("is_chunked_prefill", False)),
            "kv_replicas": max(1, int(rec.get("kv_replicas", 1) or 1)),
        }
    )


def _should_accept_update(
    old_us: float | None,
    new_us: float,
    std_us: float,
    *,
    min_rel_delta: float,
    min_sigma: float,
) -> tuple[bool, str]:
    """Decide whether a new sample should replace an existing coordinate."""
    if not math.isfinite(new_us) or new_us <= 0.0:
        return False, "invalid_latency"
    if old_us is None:
        return True, "added"
    rel_delta = abs(new_us - old_us) / old_us
    if rel_delta < min_rel_delta:
        return False, "below_hysteresis_rel_delta"
    if min_sigma > 0.0 and std_us > 0.0:
        sigma = abs(new_us - old_us) / std_us
        if sigma < min_sigma:
            return False, "below_hysteresis_sigma"
    return True, "updated"


def update_perf_tables_from_results(
    results_data: Mapping[str, Any],
    perf_tables_dir: Path,
    *,
    only_backends: set[str] | None = None,
    remove_backends: set[str] | None = None,
    min_rel_delta: float = 0.03,
    min_sigma: float = 2.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge benchmark results into ``perf_tables_dir/sm<N>/<backend>.json`` incrementally.

    Returns a structured update summary including per-file counts and winner-flip diff.
    """
    meta = results_data.get("metadata", {})
    default_sm = int(meta.get("sm_version", 0) or 0)

    # Group incoming points by (sm_version, backend) -> sig_key -> (sig, {(B, KV): (us, std)})
    _SigSamples = tuple[dict[str, Any], dict[tuple[int, int], tuple[float, float]]]
    incoming: dict[tuple[int, str], dict[tuple[Any, ...], _SigSamples]] = defaultdict(dict)
    for rec in results_data.get("records", ()):
        if not isinstance(rec, Mapping):
            continue
        sig = _parse_benchmark_record_signature(rec, default_sm)
        sm = sig["sm_version"]
        if sm <= 0:
            continue
        batch_size = int(rec.get("batch_size", 0) or 0)
        kv_len = int(rec.get("kv_len", 0) or 0)
        if batch_size <= 0 or kv_len <= 0:
            continue
        s_key = signature_key(sig)
        candidates = rec.get("candidates", {})
        if not isinstance(candidates, Mapping):
            continue
        for backend_name, stats in candidates.items():
            backend = str(backend_name)
            if only_backends is not None and backend not in only_backends:
                continue
            if not isinstance(stats, Mapping) or not stats.get("supported", True):
                continue
            median_us = stats.get("median_us")
            if median_us is None:
                continue
            lat = float(median_us)
            std_us = float(stats.get("std_us", 0.0) or 0.0)
            if not math.isfinite(lat) or lat <= 0.0:
                continue
            bucket = incoming[(sm, backend)]
            if s_key not in bucket:
                bucket[s_key] = (sig, {})
            bucket[s_key][1][(batch_size, kv_len)] = (round(lat, 3), std_us)

    # Snapshot existing perf_tables_dir into a temp dir so we can compute exact winner flips.
    with tempfile.TemporaryDirectory(prefix="fmha_perf_base_") as tmp_dir_str:
        base_snapshot = Path(tmp_dir_str) / "base"
        if perf_tables_dir.is_dir():
            shutil.copytree(perf_tables_dir, base_snapshot)
        else:
            base_snapshot.mkdir(parents=True, exist_ok=True)

        modified_files: list[dict[str, Any]] = []
        removed_files: list[str] = []
        total_added = 0
        total_updated = 0
        total_skipped = 0

        for (sm, backend), sig_map in sorted(incoming.items()):
            target_path = perf_tables_dir / f"sm{sm}" / f"{backend}.json"
            existing_profiles: dict[
                tuple[Any, ...], tuple[dict[str, Any], dict[tuple[int, int], float]]
            ] = {}
            env_fp = ""
            if target_path.is_file():
                existing = json.loads(target_path.read_text(encoding="utf-8"))
                env_fp = str(existing.get("env_fingerprint", ""))
                for prof in existing.get("profiles", []):
                    raw_sig = prof.get("static_signature")
                    if not isinstance(raw_sig, dict):
                        continue
                    c_sig = canonicalize_signature(raw_sig)
                    coords = {
                        (int(s["batch_size"]), int(s["kv_len"])): float(s["latency_us"])
                        for s in prof.get("samples", [])
                    }
                    existing_profiles[signature_key(c_sig)] = (c_sig, coords)

            file_added = 0
            file_updated = 0
            file_skipped = 0

            for s_key, (sig, new_coords) in sig_map.items():
                if s_key not in existing_profiles:
                    existing_profiles[s_key] = (sig, {})
                _, coords = existing_profiles[s_key]
                for coord, (new_us, std_us) in sorted(new_coords.items()):
                    old_us = coords.get(coord)
                    accepted, reason = _should_accept_update(
                        old_us,
                        new_us,
                        std_us,
                        min_rel_delta=min_rel_delta,
                        min_sigma=min_sigma,
                    )
                    if accepted:
                        coords[coord] = new_us
                        if reason == "added":
                            file_added += 1
                        else:
                            file_updated += 1
                    else:
                        file_skipped += 1

            total_added += file_added
            total_updated += file_updated
            total_skipped += file_skipped

            if file_added == 0 and file_updated == 0:
                continue

            profiles_out = []
            for s_key in sorted(existing_profiles):
                c_sig, coords = existing_profiles[s_key]
                if not coords:
                    continue
                profiles_out.append(
                    {
                        "static_signature": compact_signature_dict(c_sig),
                        "samples": [
                            {"batch_size": b, "kv_len": kv, "latency_us": lat}
                            for (b, kv), lat in sorted(coords.items())
                        ],
                    }
                )

            payload = {
                "schema_version": SCHEMA_VERSION,
                "backend": backend,
                "env_fingerprint": env_fp,
                "profiles": profiles_out,
            }
            if not dry_run:
                _atomic_write_json(target_path, payload)
                errs, _, _ = validate_perf_table_file(target_path)
                if errs:
                    raise ValueError(f"Generated invalid perf table {target_path}: {errs}")

            modified_files.append(
                {
                    "file": str(target_path),
                    "sm_version": sm,
                    "backend": backend,
                    "added": file_added,
                    "updated": file_updated,
                    "skipped_hysteresis": file_skipped,
                }
            )

        if remove_backends and perf_tables_dir.is_dir():
            for sm_dir in sorted(p for p in perf_tables_dir.iterdir() if p.is_dir()):
                for backend in sorted(remove_backends):
                    candidate = sm_dir / f"{backend}.json"
                    if candidate.is_file():
                        if not dry_run:
                            candidate.unlink()
                        removed_files.append(str(candidate))

        diff_report = (
            diff_perf_table_dirs(base_snapshot, perf_tables_dir)
            if not dry_run and perf_tables_dir.is_dir()
            else {"evaluated_coordinates": 0, "latency_changes": [], "winner_flips": []}
        )

    return {
        "dry_run": dry_run,
        "added_samples": total_added,
        "updated_samples": total_updated,
        "skipped_hysteresis_samples": total_skipped,
        "modified_files": modified_files,
        "removed_files": removed_files,
        "selection_diff": diff_report,
    }


def format_update_summary_markdown(report: dict[str, Any]) -> str:
    """Format an incremental perf-table update report as Markdown for PR bodies."""
    lines = [
        "### Incremental Perf-Table Update Summary",
        "",
        f"- Samples added: `{report['added_samples']}`",
        f"- Samples updated (passed hysteresis): `{report['updated_samples']}`",
        f"- Samples kept unchanged (within noise floor): `{report['skipped_hysteresis_samples']}`",
        "",
    ]
    if report["modified_files"]:
        lines.extend(
            [
                "| File | SM | Backend | Added | Updated | Kept (Hysteresis) |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for item in report["modified_files"]:
            lines.append(
                f"| `{item['file']}` | `sm{item['sm_version']}` | `{item['backend']}` | "
                f"{item['added']} | {item['updated']} | {item['skipped_hysteresis']} |"
            )
        lines.append("")
    if report["removed_files"]:
        lines.append("Removed stale perf tables for deleted backends:")
        for r in report["removed_files"]:
            lines.append(f"- `{r}`")
        lines.append("")
    if report.get("selection_diff"):
        lines.append(format_diff_markdown(report["selection_diff"]))
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Incrementally merge GPU benchmark results into per-backend Schema v2 perf tables."
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to benchmark_results.json emitted by benchmark_fmha_candidates.py.",
    )
    parser.add_argument(
        "--perf-tables-dir",
        type=Path,
        default=None,
        help="Root perf_tables/ directory (defaults to tensorrt_llm/_torch/attention/backends/fmha/perf_tables).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the TensorRT-LLM repository root.",
    )
    parser.add_argument(
        "--only-backends",
        type=str,
        default=None,
        help="Comma-separated allowlist of backend names permitted to be updated.",
    )
    parser.add_argument(
        "--remove-backends",
        type=str,
        default=None,
        help="Comma-separated list of deleted backend names whose perf tables should be removed.",
    )
    parser.add_argument(
        "--min-rel-delta",
        type=float,
        default=0.03,
        help="Minimum relative latency change required to overwrite an existing sample (default: 0.03 = 3%%).",
    )
    parser.add_argument(
        "--min-sigma",
        type=float,
        default=2.0,
        help="Minimum delta/std significance when std_us > 0 (default: 2.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute merge statistics without modifying files on disk.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional path to write JSON update report.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional path to write Markdown update summary.",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    perf_tables_dir = (
        args.perf_tables_dir
        if args.perf_tables_dir is not None
        else (repo_root / PERF_TABLES_REL_DIR)
    )
    results_data = json.loads(args.results.read_text(encoding="utf-8"))
    only_set = (
        {tok.strip() for tok in args.only_backends.split(",") if tok.strip()}
        if args.only_backends
        else None
    )
    remove_set = (
        {tok.strip() for tok in args.remove_backends.split(",") if tok.strip()}
        if args.remove_backends
        else None
    )

    report = update_perf_tables_from_results(
        results_data,
        perf_tables_dir,
        only_backends=only_set,
        remove_backends=remove_set,
        min_rel_delta=args.min_rel_delta,
        min_sigma=args.min_sigma,
        dry_run=args.dry_run,
    )
    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_update_summary_markdown(report)
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
