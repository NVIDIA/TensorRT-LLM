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

"""Validate, diff, and incrementally update Schema v2 FMHA performance tables.

Pure Python standard library (no GPU or PyTorch required). Supports three subcommands:
- ``validate``: verify ``perf_tables/sm<N>/<backend>.json`` schema invariants & spike outliers.
- ``diff``: compare kernel selection winner flips between two perf-table directories.
- ``update``: incrementally merge ``benchmark_results.json`` into ONLY ``--only-backends``
  with hysteresis gating (``--min-rel-delta``, ``--min-sigma``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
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
        sig[key] = bool(val) if isinstance(default, bool) else int(val)
    return sig


def signature_key(sig: Mapping[str, Any]) -> tuple[Any, ...]:
    c = canonicalize_signature(sig)
    return tuple(c[k] for k in (*REQUIRED_SIGNATURE_FIELDS, *OPTIONAL_SIGNATURE_DEFAULTS))


def compact_signature_dict(sig: Mapping[str, Any]) -> dict[str, Any]:
    c = canonicalize_signature(sig)
    out = {k: c[k] for k in REQUIRED_SIGNATURE_FIELDS}
    for k, default in OPTIONAL_SIGNATURE_DEFAULTS.items():
        if c[k] != default:
            out[k] = c[k]
    return out


def format_signature_label(sig: Mapping[str, Any]) -> str:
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
        return [f"Invalid JSON: {exc}"], warnings, summary

    if not isinstance(data, dict):
        return ["Top-level JSON value must be an object."], warnings, summary
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Expected schema_version={SCHEMA_VERSION}, got {data.get('schema_version')!r}."
        )

    backend = data.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        errors.append("Missing or empty string 'backend' field.")
    else:
        summary["backend"] = backend
        if path.stem != backend:
            errors.append(f"Filename stem {path.stem!r} does not match backend {backend!r}.")
        if known_backends is not None and backend not in known_backends:
            warnings.append(f"Backend {backend!r} is not registered in the FMHA AST catalog.")

    m = _SM_DIR_RE.match(path.parent.name)
    parent_sm = int(m.group(1)) if m else None

    profiles = data.get("profiles")
    if not isinstance(profiles, list):
        return [*errors, "'profiles' must be a list."], warnings, summary

    seen_sigs: set[tuple[Any, ...]] = set()
    sm_versions: set[int] = set()
    total_samples = 0

    for idx, prof in enumerate(profiles):
        if not isinstance(prof, dict) or not isinstance(prof.get("static_signature"), dict):
            errors.append(f"profiles[{idx}] must be an object with 'static_signature'.")
            continue
        raw_sig = prof["static_signature"]
        missing = [k for k in REQUIRED_SIGNATURE_FIELDS if k not in raw_sig]
        if missing:
            errors.append(f"profiles[{idx}].static_signature missing fields: {missing}.")
            continue
        try:
            sig = canonicalize_signature(raw_sig)
        except (TypeError, ValueError) as exc:
            errors.append(f"profiles[{idx}].static_signature invalid value: {exc}.")
            continue

        if sig["phase"] not in VALID_PHASES:
            errors.append(f"profiles[{idx}] invalid phase {sig['phase']!r}.")
        if sig["sm_version"] <= 0:
            errors.append(f"profiles[{idx}] must have positive sm_version.")
        if parent_sm is not None and sig["sm_version"] != parent_sm:
            errors.append(
                f"profiles[{idx}] sm_version={sig['sm_version']} does not match directory "
                f"'{path.parent.name}'."
            )
        if sig["num_heads"] <= 0 or sig["head_dim"] <= 0:
            errors.append(f"profiles[{idx}] requires positive num_heads and head_dim.")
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
                b, kv, lat = (
                    int(sample["batch_size"]),
                    int(sample["kv_len"]),
                    float(sample["latency_us"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"profiles[{idx}].samples[{s_idx}] malformed sample: {exc}.")
                continue
            if b <= 0 or kv <= 0:
                errors.append(
                    f"profiles[{idx}].samples[{s_idx}] requires positive (batch_size, kv_len)."
                )
            if not math.isfinite(lat) or lat <= 0.0:
                errors.append(
                    f"profiles[{idx}].samples[{s_idx}] requires positive finite latency_us."
                )
            if (b, kv) in seen_coords:
                errors.append(
                    f"profiles[{idx}] duplicate sample coordinate (batch_size={b}, kv_len={kv})."
                )
            seen_coords.add((b, kv))
            by_batch[b].append((kv, lat))
            total_samples += 1

        for b, pts in by_batch.items():
            pts.sort()
            for i in range(1, len(pts) - 1):
                prev_lat, cur_lat, next_lat = pts[i - 1][1], pts[i][1], pts[i + 1][1]
                neighbor_max = max(prev_lat, next_lat)
                if neighbor_max > 0 and cur_lat > neighbor_max * spike_ratio_warn:
                    warnings.append(
                        f"profiles[{idx}] ({format_signature_label(sig)}) B={b} KV={pts[i][0]} "
                        f"latency {cur_lat:.3f}us is >{spike_ratio_warn:.1f}x its neighbors "
                        f"({prev_lat:.3f}us, {next_lat:.3f}us)."
                    )

    summary.update(
        {"profiles": len(profiles), "samples": total_samples, "sm_versions": sorted(sm_versions)}
    )
    return errors, warnings, summary


def _load_perf_index(
    directory: Path,
) -> tuple[
    dict[tuple[Any, ...], dict[str, dict[tuple[int, int], float]]], dict[tuple[Any, ...], str]
]:
    index: dict[tuple[Any, ...], dict[str, dict[tuple[int, int], float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    labels: dict[tuple[Any, ...], str] = {}
    for fpath in discover_perf_table_files(directory):
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            continue
        backend = str(data.get("backend", fpath.stem))
        for prof in data.get("profiles", []):
            raw_sig = prof.get("static_signature")
            if not isinstance(raw_sig, dict):
                continue
            s_key = signature_key(raw_sig)
            labels.setdefault(s_key, format_signature_label(raw_sig))
            coords = index[s_key][backend]
            for s in prof.get("samples", []):
                lat = float(s["latency_us"])
                if math.isfinite(lat) and lat > 0:
                    coords[(int(s["batch_size"]), int(s["kv_len"]))] = lat
    return index, labels


def diff_perf_table_dirs(
    base_dir: Path,
    new_dir: Path,
    *,
    tie_break_margin: float = 0.02,
) -> dict[str, Any]:
    """Compare kernel selection winners across shared ``(B, KV)`` coordinates."""
    base_idx, base_labels = _load_perf_index(base_dir)
    new_idx, new_labels = _load_perf_index(new_dir)
    labels = {**base_labels, **new_labels}

    winner_flips: list[dict[str, Any]] = []
    latency_changes: list[dict[str, Any]] = []
    evaluated_coords = 0

    for s_key in sorted(set(base_idx) | set(new_idx)):
        b_map, n_map = base_idx.get(s_key, {}), new_idx.get(s_key, {})
        all_coords = {c for coords in (*b_map.values(), *n_map.values()) for c in coords}
        for b, kv in sorted(all_coords):
            old_scores = {lib: c[(b, kv)] for lib, c in b_map.items() if (b, kv) in c}
            new_scores = {lib: c[(b, kv)] for lib, c in n_map.items() if (b, kv) in c}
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
            old_w, old_best = min(old_scores.items(), key=lambda p: p[1])
            new_w, new_best = min(new_scores.items(), key=lambda p: p[1])
            if old_w != new_w:
                old_w_new = new_scores.get(old_w, old_best)
                rel_gain = (old_w_new - new_best) / old_w_new if old_w_new > 0 else 0.0
                if rel_gain >= tie_break_margin:
                    winner_flips.append(
                        {
                            "signature": labels.get(s_key, str(s_key)),
                            "batch_size": b,
                            "kv_len": kv,
                            "old_winner": old_w,
                            "old_winner_us": round(old_w_new, 3),
                            "new_winner": new_w,
                            "new_winner_us": round(new_best, 3),
                            "gain_pct": round(rel_gain * 100.0, 2),
                        }
                    )
    return {
        "evaluated_coordinates": evaluated_coords,
        "latency_changes": latency_changes,
        "winner_flips": winner_flips,
    }


def format_diff_markdown(diff_report: dict[str, Any], *, max_rows: int = 40) -> str:
    flips = diff_report["winner_flips"]
    lines = [
        "### FMHA Perf-Table Selection Diff",
        "",
        f"- Coordinates evaluated: `{diff_report['evaluated_coordinates']}`",
        f"- Sample latency updates: `{len(diff_report['latency_changes'])}`",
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
                f"`{item['new_winner']}` ({item['new_winner_us']:.2f}us) | +{item['gain_pct']:.1f}% |"
            )
    else:
        lines.append("_No selection winner flips across shared coordinates._")
    return "\n".join(lines) + "\n"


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


def _parse_record_signature(rec: Mapping[str, Any], default_sm: int) -> dict[str, Any]:
    phase = str(rec.get("phase", "")).strip().lower() or "any"
    q_dtype = str(rec.get("q_dtype") or "bfloat16")
    output_dtype = str(rec.get("output_dtype") or q_dtype)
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
    """Incrementally merge ``benchmark_results.json`` into ``perf_tables_dir/sm<N>/<backend>.json``."""
    default_sm = int(results_data.get("metadata", {}).get("sm_version", 0) or 0)
    _SigSamples = tuple[dict[str, Any], dict[tuple[int, int], tuple[float, float]]]
    incoming: dict[tuple[int, str], dict[tuple[Any, ...], _SigSamples]] = defaultdict(dict)

    for rec in results_data.get("records", ()):
        if not isinstance(rec, Mapping):
            continue
        sig = _parse_record_signature(rec, default_sm)
        sm, b, kv = (
            sig["sm_version"],
            int(rec.get("batch_size", 0) or 0),
            int(rec.get("kv_len", 0) or 0),
        )
        if sm <= 0 or b <= 0 or kv <= 0:
            continue
        s_key = signature_key(sig)
        for backend, stats in (rec.get("candidates") or {}).items():
            backend_name = str(backend)
            if only_backends is not None and backend_name not in only_backends:
                continue
            if (
                not isinstance(stats, Mapping)
                or not stats.get("supported", True)
                or stats.get("median_us") is None
            ):
                continue
            lat, std_us = float(stats["median_us"]), float(stats.get("std_us", 0.0) or 0.0)
            if not math.isfinite(lat) or lat <= 0.0:
                continue
            bucket = incoming[(sm, backend_name)]
            bucket.setdefault(s_key, (sig, {}))[1][(b, kv)] = (round(lat, 3), std_us)

    with tempfile.TemporaryDirectory(prefix="fmha_perf_base_") as tmp_str:
        base_snapshot = Path(tmp_str) / "base"
        if perf_tables_dir.is_dir():
            shutil.copytree(perf_tables_dir, base_snapshot)
        else:
            base_snapshot.mkdir(parents=True, exist_ok=True)

        modified_files: list[dict[str, Any]] = []
        removed_files: list[str] = []
        totals = {"added": 0, "updated": 0, "skipped": 0}

        for (sm, backend), sig_map in sorted(incoming.items()):
            target = perf_tables_dir / f"sm{sm}" / f"{backend}.json"
            existing_profiles: dict[
                tuple[Any, ...], tuple[dict[str, Any], dict[tuple[int, int], float]]
            ] = {}
            env_fp = ""
            if target.is_file():
                existing = json.loads(target.read_text(encoding="utf-8"))
                env_fp = str(existing.get("env_fingerprint", ""))
                for prof in existing.get("profiles", []):
                    if isinstance(prof.get("static_signature"), dict):
                        c_sig = canonicalize_signature(prof["static_signature"])
                        coords = {
                            (int(s["batch_size"]), int(s["kv_len"])): float(s["latency_us"])
                            for s in prof.get("samples", [])
                        }
                        existing_profiles[signature_key(c_sig)] = (c_sig, coords)

            f_added = f_updated = f_skipped = 0
            for s_key, (sig, new_coords) in sig_map.items():
                _, coords = existing_profiles.setdefault(s_key, (sig, {}))
                for coord, (new_us, std_us) in sorted(new_coords.items()):
                    old_us = coords.get(coord)
                    if old_us is None:
                        coords[coord] = new_us
                        f_added += 1
                    elif abs(new_us - old_us) / old_us < min_rel_delta or (
                        min_sigma > 0 and std_us > 0 and abs(new_us - old_us) / std_us < min_sigma
                    ):
                        f_skipped += 1
                    else:
                        coords[coord] = new_us
                        f_updated += 1

            totals["added"] += f_added
            totals["updated"] += f_updated
            totals["skipped"] += f_skipped
            if f_added == 0 and f_updated == 0:
                continue

            payload = {
                "schema_version": SCHEMA_VERSION,
                "backend": backend,
                "env_fingerprint": env_fp,
                "profiles": [
                    {
                        "static_signature": compact_signature_dict(c_sig),
                        "samples": [
                            {"batch_size": b, "kv_len": kv, "latency_us": lat}
                            for (b, kv), lat in sorted(coords.items())
                        ],
                    }
                    for s_key in sorted(existing_profiles)
                    for c_sig, coords in (existing_profiles[s_key],)
                    if coords
                ],
            }
            if not dry_run:
                _atomic_write_json(target, payload)
                errs, _, _ = validate_perf_table_file(target)
                if errs:
                    raise ValueError(f"Generated invalid perf table {target}: {errs}")

            modified_files.append(
                {
                    "file": str(target),
                    "sm_version": sm,
                    "backend": backend,
                    "added": f_added,
                    "updated": f_updated,
                    "skipped_hysteresis": f_skipped,
                }
            )

        if remove_backends and perf_tables_dir.is_dir():
            for sm_dir in sorted(p for p in perf_tables_dir.iterdir() if p.is_dir()):
                for backend in sorted(remove_backends):
                    cand = sm_dir / f"{backend}.json"
                    if cand.is_file():
                        if not dry_run:
                            cand.unlink()
                        removed_files.append(str(cand))

        diff_report = (
            diff_perf_table_dirs(base_snapshot, perf_tables_dir)
            if not dry_run and perf_tables_dir.is_dir()
            else {"evaluated_coordinates": 0, "latency_changes": [], "winner_flips": []}
        )

    return {
        "dry_run": dry_run,
        "added_samples": totals["added"],
        "updated_samples": totals["updated"],
        "skipped_hysteresis_samples": totals["skipped"],
        "modified_files": modified_files,
        "removed_files": removed_files,
        "selection_diff": diff_report,
    }


def format_update_summary_markdown(report: dict[str, Any]) -> str:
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
            ["| File | SM | Backend | Added | Updated | Kept |", "|---|---:|---|---:|---:|---:|"]
        )
        for item in report["modified_files"]:
            lines.append(
                f"| `{item['file']}` | `sm{item['sm_version']}` | `{item['backend']}` | "
                f"{item['added']} | {item['updated']} | {item['skipped_hysteresis']} |"
            )
        lines.append("")
    if report["removed_files"]:
        lines.extend(
            ["Removed stale perf tables:", *[f"- `{r}`" for r in report["removed_files"]], ""]
        )
    if report.get("selection_diff"):
        lines.append(format_diff_markdown(report["selection_diff"]))
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, diff, and update Schema v2 FMHA perf tables."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate Schema v2 perf-table files.")
    p_val.add_argument("paths", nargs="*", type=Path)
    p_val.add_argument("--repo-root", type=Path, default=None)
    p_val.add_argument("--check-catalog", action="store_true")

    p_diff = sub.add_parser(
        "diff", help="Simulate winner flips between two perf-table directories."
    )
    p_diff.add_argument("base_dir", type=Path)
    p_diff.add_argument("new_dir", type=Path)

    p_upd = sub.add_parser(
        "update", help="Incrementally merge benchmark_results.json into perf tables."
    )
    p_upd.add_argument("--results", type=Path, required=True)
    p_upd.add_argument("--perf-tables-dir", type=Path, default=None)
    p_upd.add_argument("--repo-root", type=Path, default=None)
    p_upd.add_argument("--only-backends", type=str, default=None)
    p_upd.add_argument("--remove-backends", type=str, default=None)
    p_upd.add_argument("--min-rel-delta", type=float, default=0.03)
    p_upd.add_argument("--min-sigma", type=float, default=2.0)
    p_upd.add_argument("--dry-run", action="store_true")
    p_upd.add_argument("--summary-output", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "validate":
        repo_root = find_repo_root(args.repo_root)
        known: set[str] | None = None
        if args.check_catalog:
            cat = extract_fmha_catalog(repo_root)
            known = set(cat["libraries"]) | set(cat["fmha_lib_groups"])
        targets = list(args.paths) if args.paths else [repo_root / PERF_TABLES_REL_DIR]
        files = sorted(
            {
                f
                for t in targets
                for f in discover_perf_table_files(t if t.is_absolute() else repo_root / t)
            }
        )
        if not files:
            sys.stderr.write("No Schema v2 FMHA perf-table files found.\n")
            return 0
        had_errors = False
        for fpath in files:
            errs, warns, summary = validate_perf_table_file(fpath, known_backends=known)
            had_errors = had_errors or bool(errs)
            sys.stdout.write(
                f"[{'FAIL' if errs else 'OK'}] {fpath} (backend={summary['backend']}, "
                f"profiles={summary['profiles']}, samples={summary['samples']})\n"
            )
            for e in errs:
                sys.stdout.write(f"  ERROR: {e}\n")
            for w in warns:
                sys.stdout.write(f"  WARN: {w}\n")
        return 1 if had_errors else 0

    if args.cmd == "diff":
        sys.stdout.write(format_diff_markdown(diff_perf_table_dirs(args.base_dir, args.new_dir)))
        return 0

    repo_root = find_repo_root(args.repo_root)
    tables_dir = args.perf_tables_dir or (repo_root / PERF_TABLES_REL_DIR)
    only_set = (
        {t.strip() for t in args.only_backends.split(",") if t.strip()}
        if args.only_backends
        else None
    )
    rem_set = (
        {t.strip() for t in args.remove_backends.split(",") if t.strip()}
        if args.remove_backends
        else None
    )
    report = update_perf_tables_from_results(
        json.loads(args.results.read_text(encoding="utf-8")),
        tables_dir,
        only_backends=only_set,
        remove_backends=rem_set,
        min_rel_delta=args.min_rel_delta,
        min_sigma=args.min_sigma,
        dry_run=args.dry_run,
    )
    md = format_update_summary_markdown(report)
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
