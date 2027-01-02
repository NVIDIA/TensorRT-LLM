#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""Simulate a coverage-selection candidate list/policy decision for one commit or recorded input.

Renders the coverage tier's candidate YAML simulation read-only (not test execution):
for every candidate YAML block it lists the entries `apply_coverage_tier` would omit,
with the tier's per-entry reason, and (with `--show-kept`) the entries it keeps. It runs
the same Tier-1 rules, preflight, coverage-DB metadata and drift checks as
`cbts.command main`, so the simulation cannot drift from the selector; a decline is
printed with its reason and `No removal claim.`.

Both `--input-json` (with `--coverage-db-meta`) and `--sha` simulate candidate list/policy
narrowing only (never actual CI execution). `--sha` needs an unmodified checkout of its
tip. Files in collection scope without attributed rows contribute no local runtime cases.
An omission is a candidate-YAML difference, not a guaranteed skipped nodeid:
shadow mode or stage fallback can still run the baseline.

Example::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command coverage selection explain \\
        --db /tmp/cbts_inspect/cbts_touchmap.sqlite --sha 890e1089 --show-kept
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import click

from cbts.blocks import YAMLIndex, block_matches_stage, parse_stages_from_groovy
from cbts.command.dryrun import _collect_pair_files_and_diffs, _resolve_commit_pair
from cbts.command.main import (
    _load_coverage_db_meta,
    evaluate_tier1_and_preflight,
    resolve_checkout_paths,
    verify_db_meta_and_drift,
)
from cbts.coverage.selection.native_file_selector import CMD_NATIVE_MODE, NATIVE_MODES
from cbts.coverage.selection.touch_db import TouchDB
from cbts.coverage.tier import DEFAULT_NO_DATA_POLICY, NO_DATA_POLICIES, apply_coverage_tier

# jenkins/scripts/cbts/cbts/command/coverage/selection/explain.py -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[7]


def _is_unmodified_tip_checkout(repo: Path, tip_sha: str) -> bool:
    if not (repo / ".git").exists():
        return False
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode != 0 or head.stdout.strip().lower() != tip_sha.strip().lower():
        return False
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=normal"],
        capture_output=True,
        text=True,
        check=False,
    )
    return status.returncode == 0 and not status.stdout.strip()


@click.command("explain", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--db", required=True, help="Path to cbts_touchmap.sqlite.")
@click.option("--sha", default=None, help="Local Git commit or range to simulate.")
@click.option(
    "--input-json",
    "input_json",
    default=None,
    help="Run-specific cbts_input.json for candidate list/policy simulation.",
)
@click.option(
    "--coverage-db-meta",
    "coverage_db_meta",
    default=None,
    help="Run-specific cbts_coverage_db.json sidecar.",
)
@click.option(
    "--native-mode", "native_mode", type=click.Choice(NATIVE_MODES), default=CMD_NATIVE_MODE
)
@click.option(
    "--no-data-policy",
    "no_data_policy",
    type=click.Choice(NO_DATA_POLICIES),
    default=DEFAULT_NO_DATA_POLICY,
)
@click.option("--test-db", "test_db", default=None, help="Override test-db YAML directory.")
@click.option(
    "--stage-config-file",
    "stage_config_file",
    default=None,
    help="Override stage config JSON path.",
)
@click.option("--groovy-file", "groovy_file", default=None, help="Override L0_Test.groovy path.")
@click.option("--repo-root", default=str(_REPO_ROOT), help="Path to the TRT-LLM checkout.")
@click.option("--stage", default=None, help="Filter rendered output to one stage after evaluation.")
@click.option("--show-kept", is_flag=True, help="Also list entries that are not omitted.")
def main(**kwargs) -> None:
    """Simulate a coverage-selection candidate list/policy decision read-only (not execution)."""
    if not kwargs.get("sha") and not kwargs.get("input_json"):
        raise click.UsageError("pass --input-json (with --coverage-db-meta) or --sha")
    sys.exit(_run(_Args(**kwargs)))


@dataclass
class _Args:
    db: str
    sha: Optional[str] = None
    repo_root: str = str(_REPO_ROOT)
    stage: Optional[str] = None
    show_kept: bool = False
    native_mode: str = CMD_NATIVE_MODE
    no_data_policy: str = DEFAULT_NO_DATA_POLICY
    input_json: Optional[str] = None
    coverage_db_meta: Optional[str] = None
    test_db: Optional[str] = None
    stage_config_file: Optional[str] = None
    groovy_file: Optional[str] = None


def _refuse(header: str, reason: str) -> int:
    print(f"{header}\n  {reason}\n\nNo removal claim.")
    return 0


def _run(args: _Args) -> int:
    repo, test_db_dir, groovy_path = resolve_checkout_paths(
        args.repo_root, args.test_db, args.stage_config_file, args.groovy_file
    )
    if not test_db_dir.is_dir() or not groovy_path.is_file():
        return _refuse(
            "coverage explain — unevaluated checkout:",
            f"missing test-db ({test_db_dir}) or stage config ({groovy_path})",
        )

    is_simulation = args.input_json is None
    base_sha: Optional[str] = None
    tip_sha: Optional[str] = None

    if args.input_json is not None:
        try:
            raw_data = json.loads(Path(args.input_json).read_text())
        except (OSError, json.JSONDecodeError) as e:
            return _refuse("coverage explain — unreadable input JSON:", str(e))
        if not isinstance(raw_data, dict):
            return _refuse("coverage explain — malformed input JSON:", "expected a JSON object")
        raw_b, raw_t = raw_data.get("base_commit"), raw_data.get("head_commit")
        base_sha = str(raw_b).strip().lower() if raw_b else None
        tip_sha = str(raw_t).strip().lower() if raw_t else None
        if args.sha:
            try:
                res_base, res_tip = _resolve_commit_pair(repo, args.sha)
            except subprocess.CalledProcessError as e:
                return _refuse(
                    f"commit {args.sha[:12]} — cannot resolve commit pair:",
                    e.stderr.strip() or "missing parent or invalid revision",
                )
            if (base_sha and base_sha != res_base.lower()) or (
                tip_sha and tip_sha != res_tip.lower()
            ):
                return _refuse(
                    f"commit {args.sha[:12]} — input JSON commit mismatch:",
                    "input JSON base/head commits do not match --sha",
                )
            base_sha, tip_sha = base_sha or res_base, tip_sha or res_tip
        if tip_sha and not _is_unmodified_tip_checkout(repo, tip_sha):
            return _refuse(
                f"commit {str(tip_sha)[:12]} — unmodified tip checkout required:",
                f"repo-root {repo} is not a clean checkout of {str(tip_sha)[:12]}",
            )
        label_header = (
            "SIMULATION (candidate list/policy simulation, recorded input, "
            f"mode={args.native_mode}; not execution)"
        )
    else:
        assert args.sha is not None
        try:
            base_sha, tip_sha = _resolve_commit_pair(repo, args.sha)
            files, diffs = _collect_pair_files_and_diffs(repo, base_sha, tip_sha)
        except (subprocess.CalledProcessError, UnicodeDecodeError) as e:
            detail = (
                (
                    e.stderr.decode("utf-8", "replace")
                    if isinstance(e.stderr, bytes)
                    else (e.stderr or "")
                ).strip()
                if isinstance(e, subprocess.CalledProcessError)
                else str(e)
            )
            return _refuse(
                f"SIMULATION {args.sha[:12]} — cannot resolve local Git diff:",
                detail or "missing parent, invalid revision, or non-UTF-8 patch",
            )
        if not _is_unmodified_tip_checkout(repo, tip_sha):
            return _refuse(
                f"SIMULATION {tip_sha[:12]} — unmodified tip checkout required:",
                f"repo-root {repo} must be an unmodified checkout of {tip_sha[:12]} to evaluate rules and ASTs",
            )
        raw_data = {
            "changed_files": files,
            "diffs": diffs,
            "base_commit": base_sha,
            "head_commit": tip_sha,
        }
        label_header = (
            f"SIMULATION (candidate list/policy simulation, local Git patches {base_sha[:12]}..{tip_sha[:12]}, "
            f"mode={args.native_mode}; not execution)"
        )

    if not raw_data.get("changed_files"):
        return _refuse(f"{label_header} — unevaluated change:", "no changed files")

    yaml_index = YAMLIndex.load(test_db_dir)
    raw_dyn = raw_data.get("dynamic_split_counts")
    dyn_counts = {str(k): int(v) for k, v in raw_dyn.items()} if isinstance(raw_dyn, dict) else {}
    stages = parse_stages_from_groovy(groovy_path, include_post_merge=True, split_counts=dyn_counts)
    if args.stage and args.stage not in stages:
        return _refuse(
            f"{label_header} — unknown stage {args.stage!r}:",
            f"{args.stage!r} is not defined in {groovy_path}",
        )

    pr, selector, rule_result = evaluate_tier1_and_preflight(
        raw_data, repo, yaml_index, stages, native_mode=args.native_mode
    )
    if rule_result.scope is not None:
        return _refuse(
            f"{label_header} — Tier-1 rules handled all changed files (scope={rule_result.scope!r}):",
            "Tier-2 coverage narrowing was not consulted.",
        )
    if rule_result.coverage_decline_reason:
        return _refuse(
            f"{label_header} — coverage selection REFUSES this change:",
            rule_result.coverage_decline_reason,
        )

    residual = rule_result.coverage_residual_files
    vendor_meta = {p for _, r in selector.pairs for p in r.vendor_metadata}
    meta: dict = {}
    with TouchDB.open(args.db) as db:
        has_native_res = args.native_mode != "off" and any(
            not p.endswith(".py") and p not in vendor_meta for p in residual
        )
        if args.coverage_db_meta:
            meta, meta_err_load = _load_coverage_db_meta(args.coverage_db_meta)
            meta_head = meta.get("pr_head") if isinstance(meta, dict) else None
            if not tip_sha and not (isinstance(meta_head, str) and meta_head.strip()):
                return _refuse(
                    f"{label_header} — unverified checkout:",
                    "input JSON lacks head_commit and --coverage-db-meta lacks pr_head; pass --sha to bind checkout",
                )
            if (
                not tip_sha
                and isinstance(meta_head, str)
                and meta_head
                and not _is_unmodified_tip_checkout(repo, meta_head)
            ):
                return _refuse(
                    f"{label_header} — unmodified tip checkout required:",
                    f"repo-root {repo} is not a clean checkout of {meta_head[:12]}",
                )
            drift_files, gate_err, _ = verify_db_meta_and_drift(
                repo,
                args.db,
                db,
                meta,
                meta_err_load,
                has_meta_arg=True,
                residual_files=residual,
                has_native_res=has_native_res,
                input_base_commit=base_sha,
                input_head_commit=tip_sha,
                require_clean_patch_status=True,
            )
            if gate_err is not None:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES this change:", gate_err
                )
        else:
            if not is_simulation:
                return _refuse(
                    f"{label_header} — missing compatibility metadata:",
                    "--coverage-db-meta is required for non-simulation runs",
                )
            embedded_rev = db.collection_commit()
            if (
                embedded_rev
                and base_sha
                and embedded_rev.strip().lower() == base_sha.strip().lower()
            ):
                drift_files = set()
            elif not embedded_rev and not base_sha:
                drift_files = None
            elif has_native_res:
                return _refuse(
                    f"{label_header} — coverage selection REFUSES this change:",
                    "native_db_drift_conflict: database producing commit does not match base commit",
                )
            else:
                db_lbl = (embedded_rev or "<missing>")[:12]
                bs_lbl = (base_sha or "<missing>")[:12]
                return _refuse(
                    f"{label_header} — coverage selection REFUSES without compatibility evidence:",
                    f"database commit {db_lbl} != base {bs_lbl}; pass verified --coverage-db-meta",
                )

        tier_res, tier_note = apply_coverage_tier(
            pr,
            selector.pairs,
            selector.handled,
            stages,
            yaml_index,
            repo,
            db,
            no_data_policy=args.no_data_policy,
            collection_paths=meta.get("collection_paths"),
            require_collection_paths=bool(args.coverage_db_meta) and not bool(meta.get("replay")),
            native_mode=args.native_mode,
            drift_changed_files=drift_files,
        )
        if tier_res is None:
            return _refuse(f"{label_header} — coverage selection REFUSES this change:", tier_note)

    print(
        f"{label_header}\n  {tier_res.reason}\n"
        "  NOTE: Candidate YAML preview only — an omission below is not a guaranteed skipped "
        "nodeid (shadow mode or stage fallback can run the baseline; compare original vs narrowed stage splits)."
    )
    target_stages = [stages[args.stage]] if args.stage else [stages[k] for k in sorted(stages)]
    rendered_blocks: set[tuple[str, int]] = set()
    for st in target_stages:
        if args.stage:
            tag = " [stage emptied in candidate]" if st.name in tier_res.dropped else ""
            print(f"\n=== Stage {st.name} (yaml_stem={st.yaml_stem}){tag} ===")
        for block in yaml_index.blocks:
            if block.yaml_stem != st.yaml_stem or not block_matches_stage(block, st):
                continue
            bkey = (block.yaml_stem, block.block_index)
            if not args.stage and bkey in rendered_blocks:
                continue
            rendered_blocks.add(bkey)
            rm_set = tier_res.removed.get(bkey, set())
            omitted = [e for e in block.tests if e in rm_set]
            kept = [e for e in block.tests if e not in rm_set]
            print(
                f"\n--- ({block.yaml_stem}, {block.block_index})  total={len(block.tests)}  "
                f"not_omitted={len(kept)}  candidate_omitted={len(omitted)} ---"
            )
            if args.show_kept:
                for raw_entry in kept:
                    verdict = tier_res.entry_reasons.get(
                        (block.yaml_stem, block.block_index, raw_entry), "not omitted"
                    )
                    print(f"  {(block.yaml_stem, block.block_index, raw_entry)!r} -> {verdict}")
            for raw_entry in omitted:
                verdict = tier_res.entry_reasons.get(
                    (block.yaml_stem, block.block_index, raw_entry), "safe"
                )
                print(
                    f"  {(block.yaml_stem, block.block_index, raw_entry)!r} -> "
                    f"candidate YAML omission (tier reason: {verdict})"
                )
            if not omitted and not args.show_kept:
                print("  (0 entries omitted; all entries in this block are not omitted)")
    return 0


if __name__ == "__main__":
    main()
