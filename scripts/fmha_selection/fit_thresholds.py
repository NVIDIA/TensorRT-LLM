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

"""Fit low-complexity FMHA selection thresholds from GPU benchmark results.

Uses scale-invariant relative-latency regret minimization with hysteresis
(minimum speedup and statistical uncertainty gates) to propose clean single-split
or constant-winner batch-size thresholds without overfitting measurement noise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))


def _aggregate_sweep_by_batch(
    points: list[dict[str, Any]],
) -> dict[int, dict[str, dict[str, float]]]:
    """Aggregate latency measurements across ``kv_seq_len`` per ``(batch_size, lib)``."""
    grouped: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for pt in points:
        b = int(pt["batch_size"])
        for lib, rec in (pt.get("libraries") or {}).items():
            if rec.get("status") != "ok":
                continue
            grouped.setdefault(b, {}).setdefault(lib, []).append(rec)

    aggregated: dict[int, dict[str, dict[str, float]]] = {}
    for b, lib_map in sorted(grouped.items()):
        out_libs: dict[str, dict[str, float]] = {}
        for lib, recs in lib_map.items():
            medians = [float(r["median_us"]) for r in recs]
            # Pool relative standard error across kv_seq_len samples.
            rel_vars: list[float] = []
            for r in recs:
                med = max(float(r["median_us"]), 1e-9)
                std = float(r.get("std_us", 0.0))
                n = max(int(r.get("samples", 1)), 1)
                rel_vars.append((std / (med * math.sqrt(n))) ** 2)
            pooled_rel_se = math.sqrt(sum(rel_vars)) / len(rel_vars)
            out_libs[lib] = {
                "geomean_us": round(_geomean(medians), 4),
                "rel_se": round(pooled_rel_se, 6),
                "kv_points": float(len(recs)),
            }
        if out_libs:
            aggregated[b] = out_libs
    return aggregated


def _speedup_pct(slow_us: float, fast_us: float) -> float:
    return ((slow_us / max(fast_us, 1e-9)) - 1.0) * 100.0


def _is_statistically_significant(
    batch_stats: dict[int, dict[str, dict[str, float]]],
    batches: list[int],
    baseline_lib: str,
    challenger_lib: str,
    *,
    min_speedup_pct: float,
    sigma_multiplier: float,
) -> tuple[bool, float]:
    """Check whether ``challenger_lib`` beats ``baseline_lib`` over ``batches`` beyond noise."""
    ratios: list[float] = []
    rel_var_sum = 0.0
    used = 0
    for b in batches:
        libs = batch_stats.get(b, {})
        if baseline_lib not in libs or challenger_lib not in libs:
            continue
        base_rec = libs[baseline_lib]
        chal_rec = libs[challenger_lib]
        ratios.append(base_rec["geomean_us"] / max(chal_rec["geomean_us"], 1e-9))
        rel_var_sum += base_rec["rel_se"] ** 2 + chal_rec["rel_se"] ** 2
        used += 1

    if used == 0:
        return False, 0.0

    g_ratio = _geomean(ratios)
    speedup = (g_ratio - 1.0) * 100.0
    # Relative standard error of the geometric mean ratio (first-order log approximation).
    combined_rel_se = math.sqrt(rel_var_sum) / used
    noise_floor_pct = sigma_multiplier * combined_rel_se * 100.0
    significant = speedup >= max(min_speedup_pct, noise_floor_pct)
    return significant, round(speedup, 2)


def fit_sweep_threshold(
    sweep: dict[str, Any],
    *,
    gpu_name: str | None = None,
    sm_version: int | None = None,
    git_commit: str = "unknown",
    min_speedup_pct: float = 3.0,
    sigma_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Fit either a constant winner or a single batch-size split ``B < T`` vs ``B >= T``."""
    batch_stats = _aggregate_sweep_by_batch(sweep.get("points", []))
    sorted_bs = sorted(batch_stats.keys())
    all_libs = sorted({lib for libs in batch_stats.values() for lib in libs})

    base_info = {
        "phase": sweep["phase"],
        "is_mla": sweep.get("is_mla", False),
        "num_heads": sweep["num_heads"],
        "has_fp8_kv_cache": sweep.get("has_fp8_kv_cache", False),
        "seq_len_q": sweep["seq_len_q"],
        "rule_ids": sweep.get("rule_ids", []),
        "existing_thresholds": sweep.get("existing_thresholds", []),
    }

    if not sorted_bs or len(all_libs) < 2:
        return {
            **base_info,
            "action": "insufficient_data",
            "significant": False,
            "low_batch_lib": all_libs[0] if all_libs else None,
            "high_batch_lib": all_libs[0] if all_libs else None,
            "proposed_min_batch_size": None,
            "proposed_max_batch_size_for_low": None,
            "region_speedup_pct": 0.0,
            "evidence_summary": "Fewer than 2 supported libraries with valid measurements.",
            "per_batch_table": [],
        }

    # Best achievable geomean latency at each batch size (oracle lower bound).
    best_us_by_b = {b: min(rec["geomean_us"] for rec in batch_stats[b].values()) for b in sorted_bs}

    # 1. Evaluate 0-split (constant library across all batch sizes).
    best_const_lib: str | None = None
    best_const_regret = float("inf")
    for lib in all_libs:
        if any(lib not in batch_stats[b] for b in sorted_bs):
            continue
        regret = sum(
            math.log(batch_stats[b][lib]["geomean_us"] / max(best_us_by_b[b], 1e-9))
            for b in sorted_bs
        )
        if regret < best_const_regret:
            best_const_regret = regret
            best_const_lib = lib

    # 2. Evaluate 1-split models: B < T -> lib_lo, B >= T -> lib_hi.
    best_split: dict[str, Any] | None = None
    best_split_regret = float("inf")
    for idx in range(1, len(sorted_bs)):
        threshold = sorted_bs[idx]
        lo_bs = sorted_bs[:idx]
        hi_bs = sorted_bs[idx:]
        for lib_lo in all_libs:
            if any(lib_lo not in batch_stats[b] for b in lo_bs):
                continue
            lo_regret = sum(
                math.log(batch_stats[b][lib_lo]["geomean_us"] / max(best_us_by_b[b], 1e-9))
                for b in lo_bs
            )
            for lib_hi in all_libs:
                if lib_hi == lib_lo:
                    continue
                if any(lib_hi not in batch_stats[b] for b in hi_bs):
                    continue
                hi_regret = sum(
                    math.log(batch_stats[b][lib_hi]["geomean_us"] / max(best_us_by_b[b], 1e-9))
                    for b in hi_bs
                )
                total_regret = lo_regret + hi_regret
                if total_regret < best_split_regret - 1e-12:
                    best_split_regret = total_regret
                    best_split = {
                        "threshold": threshold,
                        "lib_lo": lib_lo,
                        "lib_hi": lib_hi,
                        "lo_bs": lo_bs,
                        "hi_bs": hi_bs,
                        "regret": total_regret,
                    }

    # Accept the 1-split model only if BOTH halves show a statistically significant win
    # over the opposite library (prevents spurious splits on flat/noisy regions).
    use_split = False
    lo_gain = 0.0
    hi_gain = 0.0
    if best_split is not None:
        lo_sig, lo_gain = _is_statistically_significant(
            batch_stats,
            best_split["lo_bs"],
            baseline_lib=best_split["lib_hi"],
            challenger_lib=best_split["lib_lo"],
            min_speedup_pct=min_speedup_pct,
            sigma_multiplier=sigma_multiplier,
        )
        hi_sig, hi_gain = _is_statistically_significant(
            batch_stats,
            best_split["hi_bs"],
            baseline_lib=best_split["lib_lo"],
            challenger_lib=best_split["lib_hi"],
            min_speedup_pct=min_speedup_pct,
            sigma_multiplier=sigma_multiplier,
        )
        if lo_sig and hi_sig:
            use_split = True

    per_batch_table = [
        {
            "batch_size": b,
            "winner": min(batch_stats[b], key=lambda k: batch_stats[b][k]["geomean_us"]),
            "latencies_us": {k: v["geomean_us"] for k, v in sorted(batch_stats[b].items())},
        }
        for b in sorted_bs
    ]

    hw_tag = (
        f"{gpu_name or 'GPU'} (SM{sm_version})" if sm_version is not None else (gpu_name or "GPU")
    )
    existing_thresholds = sorted(int(t) for t in (sweep.get("existing_thresholds") or []))

    if use_split and best_split is not None:
        threshold = int(best_split["threshold"])
        lib_lo = best_split["lib_lo"]
        lib_hi = best_split["lib_hi"]
        # Compare against existing threshold (if present) on the delta region.
        existing_t = existing_thresholds[0] if existing_thresholds else None
        if existing_t is not None and existing_t == threshold:
            action = "keep_existing"
            region_gain = min(lo_gain, hi_gain)
            significant = False
        elif existing_t is not None:
            if threshold < existing_t:
                delta_bs = [b for b in sorted_bs if threshold <= b < existing_t]
                delta_sig, region_gain = _is_statistically_significant(
                    batch_stats,
                    delta_bs,
                    baseline_lib=lib_lo,
                    challenger_lib=lib_hi,
                    min_speedup_pct=min_speedup_pct,
                    sigma_multiplier=sigma_multiplier,
                )
            else:
                delta_bs = [b for b in sorted_bs if existing_t <= b < threshold]
                delta_sig, region_gain = _is_statistically_significant(
                    batch_stats,
                    delta_bs,
                    baseline_lib=lib_hi,
                    challenger_lib=lib_lo,
                    min_speedup_pct=min_speedup_pct,
                    sigma_multiplier=sigma_multiplier,
                )
            significant = delta_sig
            action = "update_threshold" if delta_sig else "keep_existing"
        else:
            significant = True
            region_gain = round(min(lo_gain, hi_gain), 2)
            action = "update_threshold"

        evidence = (
            f"Slurm GPU benchmark on {hw_tag} @ {git_commit}: "
            f"{lib_lo} wins for B<={threshold - 1} (+{lo_gain}%), "
            f"{lib_hi} wins for B>={threshold} (+{hi_gain}%)"
            + (f"; delta-region gain +{region_gain}% vs old T={existing_t}" if existing_t else "")
        )
        return {
            **base_info,
            "action": action,
            "significant": significant,
            "low_batch_lib": lib_lo,
            "high_batch_lib": lib_hi,
            "proposed_min_batch_size": threshold,
            "proposed_max_batch_size_for_low": threshold - 1,
            "region_speedup_pct": region_gain,
            "low_region_speedup_pct": lo_gain,
            "high_region_speedup_pct": hi_gain,
            "evidence_summary": evidence,
            "per_batch_table": per_batch_table,
        }

    # Constant winner across all tested batch sizes.
    winner = best_const_lib or all_libs[0]
    runners_up = [lib for lib in all_libs if lib != winner]
    best_margin = 0.0
    significant = False
    for other in runners_up:
        sig, gain = _is_statistically_significant(
            batch_stats,
            sorted_bs,
            baseline_lib=other,
            challenger_lib=winner,
            min_speedup_pct=min_speedup_pct,
            sigma_multiplier=sigma_multiplier,
        )
        if sig and gain > best_margin:
            significant = True
            best_margin = gain

    action = "dominates_all_batches" if significant else "keep_existing"
    evidence = (
        f"Slurm GPU benchmark on {hw_tag} @ {git_commit}: "
        f"{winner} dominates all tested batch sizes {sorted_bs[0]}..{sorted_bs[-1]} "
        f"(+{best_margin}% vs runner-up)"
    )
    return {
        **base_info,
        "action": action,
        "significant": significant,
        "low_batch_lib": winner,
        "high_batch_lib": winner,
        "proposed_min_batch_size": sorted_bs[0],
        "proposed_max_batch_size_for_low": None,
        "region_speedup_pct": best_margin,
        "evidence_summary": evidence,
        "per_batch_table": per_batch_table,
    }


def fit_benchmark_results(
    benchmark_results: dict[str, Any],
    *,
    min_speedup_pct: float = 3.0,
    sigma_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Fit threshold proposals for every policy in a ``benchmark_results.json`` payload."""
    gpu_env = benchmark_results.get("gpu_environment") or {}
    gpu_name = gpu_env.get("gpu_name")
    sm_version = gpu_env.get("sm_version")
    git_commit = benchmark_results.get("git_commit", "unknown")

    policy_proposals: list[dict[str, Any]] = []
    any_actionable = False
    for res in benchmark_results.get("results", []):
        if res.get("status") != "ok":
            policy_proposals.append(
                {
                    "rule_file": res["rule_file"],
                    "policy_name": res.get("policy_name", ""),
                    "model_target": res.get("model_target"),
                    "status": res.get("status", "skipped"),
                    "proposals": [],
                }
            )
            continue

        proposals = [
            fit_sweep_threshold(
                sweep,
                gpu_name=gpu_name,
                sm_version=sm_version,
                git_commit=git_commit,
                min_speedup_pct=min_speedup_pct,
                sigma_multiplier=sigma_multiplier,
            )
            for sweep in res.get("sweeps", [])
        ]
        if any(p["action"] in ("update_threshold", "dominates_all_batches") for p in proposals):
            any_actionable = True
        policy_proposals.append(
            {
                "rule_file": res["rule_file"],
                "policy_name": res.get("policy_name", ""),
                "model_target": res.get("model_target"),
                "status": "ok",
                "actual_sm_version": res.get("actual_sm_version", sm_version),
                "proposals": proposals,
            }
        )

    return {
        "schema_version": 1,
        "git_commit": git_commit,
        "gpu_environment": gpu_env,
        "min_speedup_pct": min_speedup_pct,
        "sigma_multiplier": sigma_multiplier,
        "has_actionable_updates": any_actionable,
        "policies": policy_proposals,
    }


def format_proposals_markdown(fitted: dict[str, Any]) -> str:
    """Render fitted threshold proposals as a concise Markdown summary."""
    gpu = fitted.get("gpu_environment") or {}
    lines = [
        "# FMHA GPU Benchmark Threshold Proposals",
        "",
        f"- GPU: `{gpu.get('gpu_name')}` (SM{gpu.get('sm_version')})",
        f"- Commit: `{fitted.get('git_commit')}`",
        f"- Hysteresis gate: `>={fitted.get('min_speedup_pct')}%` speedup, `{fitted.get('sigma_multiplier')}σ`",
        "",
    ]
    for pol in fitted.get("policies", []):
        lines.append(f"## `{pol['rule_file']}` (status={pol['status']})")
        for prop in pol.get("proposals", []):
            lines.append(
                f"- **{prop['phase']}** H={prop['num_heads']} fp8_kv={prop['has_fp8_kv_cache']} "
                f"q={prop['seq_len_q']}: action=`{prop['action']}`, "
                f"low=`{prop['low_batch_lib']}`, high=`{prop['high_batch_lib']}`, "
                f"proposed_T=`{prop['proposed_min_batch_size']}`, "
                f"old_T=`{prop['existing_thresholds']}`, "
                f"gain=`+{prop['region_speedup_pct']}%`"
            )
            lines.append(f"  - Evidence: {prop['evidence_summary']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit FMHA selection thresholds from GPU benchmark results."
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--min-speedup-pct", type=float, default=3.0)
    parser.add_argument("--sigma-multiplier", type=float, default=2.0)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)

    results = json.loads(args.results.read_text(encoding="utf-8"))
    fitted = fit_benchmark_results(
        results,
        min_speedup_pct=args.min_speedup_pct,
        sigma_multiplier=args.sigma_multiplier,
    )
    text = (
        format_proposals_markdown(fitted)
        if args.format == "markdown"
        else json.dumps(fitted, indent=2) + "\n"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
