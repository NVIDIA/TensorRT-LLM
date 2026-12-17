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

"""Detect FMHA source changes and trigger an agent to incrementally update selection rules.

Supports four execution runners:
    - ``dry-run``: emit the incremental impact manifest and agent prompt without editing files.
    - ``devin``: invoke the Devin CLI with the ``fmha-rule-updater`` skill prompt.
    - ``agent-flow``: invoke TensorRT-LLM's ``agent_flow.AgentLayer`` (Claude Code or Codex).
    - ``command``: invoke an arbitrary shell command template (for CI bots or custom runners).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__:
    from .benchmark_fmha_candidates import detect_gpu_environment, run_benchmark_plan
    from .detect_fmha_changes import detect_changes, format_manifest_markdown
    from .extract_fmha_catalog import extract_fmha_catalog, find_repo_root
    from .fit_thresholds import fit_benchmark_results, format_proposals_markdown
    from .slurm_benchmark import (
        SlurmBenchmarkConfig,
        parse_env_vars,
        parse_sm_partition_map,
        submit_and_wait_slurm_benchmark,
    )
    from .validate_rules import format_simulation_table, validate_policy_dict
else:
    from benchmark_fmha_candidates import detect_gpu_environment, run_benchmark_plan
    from detect_fmha_changes import detect_changes, format_manifest_markdown
    from extract_fmha_catalog import extract_fmha_catalog, find_repo_root
    from fit_thresholds import fit_benchmark_results, format_proposals_markdown
    from slurm_benchmark import (
        SlurmBenchmarkConfig,
        parse_env_vars,
        parse_sm_partition_map,
        submit_and_wait_slurm_benchmark,
    )
    from validate_rules import format_simulation_table, validate_policy_dict


def build_incremental_update_prompt(
    manifest: dict[str, Any],
    manifest_path: Path,
    *,
    benchmark_results_path: Path | None = None,
    threshold_proposals: dict[str, Any] | None = None,
    threshold_proposals_path: Path | None = None,
) -> str:
    """Build a focused prompt instructing an agent to perform an incremental rule update."""
    stale_impacts = [item for item in manifest["impacts"] if item["stale"]]
    proposals_by_file: dict[str, dict[str, Any]] = {}
    if threshold_proposals is not None:
        for pol in threshold_proposals.get("policies", []):
            proposals_by_file[pol["rule_file"]] = pol

    lines = [
        "Invoke the `fmha-rule-updater` skill (`.devin/skills/fmha-rule-updater/SKILL.md`) and "
        "incrementally update ONLY the affected FMHA selection rules listed below.",
        "",
        f"Full machine-readable manifest: `{manifest_path}`",
    ]
    if benchmark_results_path is not None:
        lines.append(f"GPU benchmark results: `{benchmark_results_path}`")
    if threshold_proposals_path is not None:
        lines.append(f"Fitted threshold proposals: `{threshold_proposals_path}`")

    lines.extend(
        [
            "",
            "## Strict Incremental Update Constraints",
            "1. Preserve every rule in `preserved_rule_ids` verbatim "
            "(do not reformat, reorder, or rewrite untouched rules).",
            "2. Inspect only the changed FMHA source files/symbols and diffs listed in the manifest.",
            "3. Update, add, or remove ONLY the affected rules in each stale `fmha_rules.json`.",
            "4. When GPU benchmark threshold proposals are provided, apply threshold updates ONLY "
            "where `action` is `update_threshold` or `dominates_all_batches` (ignore `keep_existing` "
            "to respect hysteresis), and record the hardware/commit `evidence_summary` in `rule.evidence`.",
            "5. Refresh `tracked_sources` in each updated `fmha_rules.json` using "
            "`extract_fmha_catalog.py --tracked-sources-only`.",
            "6. Validate every modified file with "
            "`python3 scripts/fmha_selection/validate_rules.py <file> --simulate`.",
            "",
            "## Affected Rule Files",
        ]
    )
    for impact in stale_impacts:
        lines.append(f"### `{impact['rule_file']}`")
        lines.append(f"- Model target: `{impact['model_target']}`")
        lines.append(f"- Candidate fmha_libs: `{impact['fmha_libs']}`")
        lines.append(f"- Affected libraries: `{impact['affected_libraries']}`")
        lines.append(f"- Affected rule IDs (review/update): `{impact['affected_rule_ids']}`")
        lines.append(f"- Preserved rule IDs (KEEP UNCHANGED): `{impact['preserved_rule_ids']}`")
        triage = impact.get("perf_triage") or {}
        if triage.get("needs_benchmark"):
            lines.append(
                f"- Diff perf triage: benchmark recommended for libs={triage.get('perf_candidate_libs')}, "
                f"phases={triage.get('affected_phases')}"
            )
        for src in impact["changed_sources"]:
            lines.append(
                f"- Changed source `{src['file']}` ({src['reason']}), "
                f"symbols={src['changed_symbols']}"
            )
            if src.get("git_diff"):
                lines.append("```diff")
                lines.append(src["git_diff"])
                lines.append("```")
        for ext in impact.get("external_dep_changes", []):
            lines.append(
                f"- External dependency upgrade `{ext['file']}` "
                f"(deps={ext.get('external_deps', [])}, libs={ext.get('affected_libraries', [])})"
            )
            if ext.get("git_diff"):
                lines.append("```diff")
                lines.append(ext["git_diff"])
                lines.append("```")
        pol_prop = proposals_by_file.get(impact["rule_file"])
        if pol_prop and pol_prop.get("proposals"):
            lines.append("- Fitted GPU benchmark threshold proposals:")
            for prop in pol_prop["proposals"]:
                lines.append(
                    f"  - phase=`{prop['phase']}` H={prop['num_heads']} "
                    f"fp8_kv={prop['has_fp8_kv_cache']} q={prop['seq_len_q']}: "
                    f"action=`{prop['action']}`, low=`{prop['low_batch_lib']}`, "
                    f"high=`{prop['high_batch_lib']}`, proposed_T=`{prop['proposed_min_batch_size']}`, "
                    f"old_T=`{prop['existing_thresholds']}`, gain=`+{prop['region_speedup_pct']}%`"
                )
                lines.append(f"    evidence: {prop['evidence_summary']}")
        lines.append("")
    return "\n".join(lines)


def _run_devin(repo_root: Path, prompt: str) -> int:
    proc = subprocess.run(
        ["devin", "--prompt", prompt],
        cwd=repo_root,
        check=False,
    )
    return proc.returncode


def _run_agent_flow(repo_root: Path, prompt: str, backend_kind: str, model: str | None) -> int:
    agent_flow_dir = repo_root / "agent-flow"
    if str(agent_flow_dir) not in sys.path:
        sys.path.insert(0, str(agent_flow_dir))
    from agent_flow import (
        CLAUDE_CODE_DEFAULT_MODEL,
        CODEX_DEFAULT_MODEL,
        AgentLayer,
        AgentLayerConfig,
        BackendConfig,
        SessionConfig,
    )

    resolved_model = model or (
        CODEX_DEFAULT_MODEL if backend_kind == "codex" else CLAUDE_CODE_DEFAULT_MODEL
    )
    layer = AgentLayer(
        AgentLayerConfig(
            name="FmhaRuleIncrementalUpdater",
            backend=BackendConfig(kind=backend_kind, model=resolved_model),
            session=SessionConfig(mode="stateless"),
        )
    )
    reply = layer(prompt)
    sys.stdout.write(str(reply) + "\n")
    return 0


def _run_custom_command(
    repo_root: Path,
    cmd_template: str,
    manifest_path: Path,
    prompt_path: Path,
    *,
    benchmark_results_path: Path | None = None,
    threshold_proposals_path: Path | None = None,
) -> int:
    rendered = cmd_template.format(
        manifest=shlex.quote(str(manifest_path)),
        prompt=shlex.quote(str(prompt_path)),
        repo_root=shlex.quote(str(repo_root)),
        benchmark_results=shlex.quote(str(benchmark_results_path or "")),
        threshold_proposals=shlex.quote(str(threshold_proposals_path or "")),
    )
    env = os.environ.copy()
    env["FMHA_UPDATE_MANIFEST"] = str(manifest_path)
    env["FMHA_UPDATE_PROMPT"] = str(prompt_path)
    env["FMHA_REPO_ROOT"] = str(repo_root)
    if benchmark_results_path is not None:
        env["FMHA_BENCHMARK_RESULTS"] = str(benchmark_results_path)
    if threshold_proposals_path is not None:
        env["FMHA_THRESHOLD_PROPOSALS"] = str(threshold_proposals_path)
    proc = subprocess.run(rendered, cwd=repo_root, env=env, shell=True, check=False)
    return proc.returncode


def verify_updated_rules(
    repo_root: Path,
    stale_rule_files: list[Path],
    *,
    allow_custom_libs: list[str] = (),
) -> list[str]:
    """Post-agent verification gate: validate schema and confirm zero fingerprint drift."""
    errors: list[str] = []
    catalog = extract_fmha_catalog(repo_root)
    for rule_file in stale_rule_files:
        try:
            data = json.loads(rule_file.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rule_file}: invalid JSON after update: {exc}")
            continue
        file_errors, _ = validate_policy_dict(
            data,
            repo_root=repo_root,
            catalog=catalog,
            allow_custom_libs=allow_custom_libs,
        )
        for err in file_errors:
            errors.append(f"{rule_file}: {err}")

    post_manifest = detect_changes(repo_root, rule_paths=stale_rule_files)
    if post_manifest["needs_update"]:
        for item in post_manifest["impacts"]:
            if item["stale"]:
                errors.append(
                    f"{item['rule_file']}: tracked_sources still stale after agent update "
                    f"({[s['file'] for s in item['changed_sources']]})."
                )
    return errors


def render_sync_pr_body(
    repo_root: Path,
    manifest: dict[str, Any],
    *,
    threshold_proposals: dict[str, Any] | None = None,
    updated_rule_files: list[Path] | None = None,
) -> str:
    """Render a review-ready Markdown PR body summarizing rule updates, benchmarks, and decisions."""
    stale_impacts = [item for item in manifest.get("impacts", []) if item.get("stale")]
    lines = [
        "## Summary",
        "",
        "Automated incremental synchronization of declarative FMHA kernel selection rules "
        "(`fmha_rules.json`) triggered by FMHA source or external dependency changes.",
        "",
        f"- Detection mode: `{manifest.get('git_mode', 'unknown')}`",
        f"- Affected rule files: `{len(stale_impacts)}`",
        f"- GPU benchmark required: `{'yes' if manifest.get('needs_benchmark') else 'no'}`",
    ]
    if manifest.get("watched_git_changed_files"):
        changed_list = ", ".join(f"`{f}`" for f in manifest["watched_git_changed_files"])
        lines.append(f"- Triggering files: {changed_list}")
    lines.append("")

    if stale_impacts:
        lines.append("## Affected Rules & Preserved Rules")
        lines.append("")
        for impact in stale_impacts:
            target = impact.get("model_target") or impact.get("policy_name")
            lines.append(f"### `{impact['rule_file']}` (`{target}`)")
            lines.append(
                "- Affected libraries: "
                + (
                    ", ".join(f"`{lib}`" for lib in impact.get("affected_libraries", []))
                    or "(none)"
                )
            )
            lines.append(
                "- Updated/reviewed rules: "
                + (", ".join(f"`{rid}`" for rid in impact.get("affected_rule_ids", [])) or "(none)")
            )
            lines.append(
                "- Preserved rules (untouched): "
                + (
                    ", ".join(f"`{rid}`" for rid in impact.get("preserved_rule_ids", []))
                    or "(none)"
                )
            )
            for ext in impact.get("external_dep_changes", []):
                lines.append(
                    f"- External dependency trigger: `{ext['file']}` "
                    f"({', '.join(ext.get('external_deps', []))})"
                )
            lines.append("")

    if threshold_proposals is not None:
        lines.append("## GPU Benchmark & Threshold Fitting Evidence")
        lines.append("")
        lines.append(format_proposals_markdown(threshold_proposals).rstrip())
        lines.append("")

    rule_paths = updated_rule_files or [repo_root / item["rule_file"] for item in stale_impacts]
    existing_paths = [p for p in rule_paths if p.is_file()]
    if existing_paths:
        catalog = extract_fmha_catalog(repo_root)
        groups = catalog["fmha_lib_groups"]
        lines.append("## Simulated Decision Tables")
        lines.append("")
        for path in existing_paths:
            try:
                rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel = str(path)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                table = format_simulation_table(data, groups)
            except Exception as exc:
                table = f"(failed to simulate `{rel}`: {exc})"
            lines.append(f"<details><summary><code>{rel}</code></summary>")
            lines.append("")
            lines.append("```text")
            lines.append(table.rstrip())
            lines.append("```")
            lines.append("")
            lines.append("</details>")
            lines.append("")

    lines.extend(
        [
            "## Review Checklist",
            "- [ ] Confirm unaffected rules (`preserved_rule_ids`) remain unchanged in the diff.",
            "- [ ] Verify threshold updates match the target SM hardware evidence above.",
            "- [ ] Confirm `validate_rules.py --simulate` and `detect_fmha_changes.py` pass.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Trigger an agent to incrementally update stale FMHA selection rules."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--rules", action="append", type=Path, default=None)
    parser.add_argument("--include-examples", action="store_true")
    parser.add_argument("--base", type=str, default=None)
    parser.add_argument("--head", type=str, default=None)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument(
        "--runner",
        choices=("dry-run", "devin", "agent-flow", "command"),
        default="dry-run",
        help="Agent runner backend (default: dry-run).",
    )
    parser.add_argument(
        "--agent-flow-backend",
        choices=("claude-code", "codex"),
        default="claude-code",
        help="Backend used when --runner=agent-flow.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override when --runner=agent-flow.",
    )
    parser.add_argument(
        "--agent-cmd",
        type=str,
        default=None,
        help="Shell command template when --runner=command (supports {manifest}, {prompt}, {repo_root}).",
    )
    parser.add_argument(
        "--allow-custom-lib",
        action="append",
        default=[],
        help="Unregistered target-local FMHA class names permitted during post-update validation.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip post-agent schema and fingerprint verification.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Directory to write manifest.json, benchmark artifacts, and prompt.md.",
    )
    parser.add_argument(
        "--benchmark-mode",
        choices=("off", "slurm", "local", "from-results"),
        default="off",
        help="How to run GPU microbenchmarks when diff triage flags kernel perf changes.",
    )
    parser.add_argument(
        "--benchmark-results",
        type=Path,
        default=None,
        help="Existing benchmark_results.json path when --benchmark-mode=from-results.",
    )
    parser.add_argument("--min-speedup-pct", type=float, default=3.0)
    parser.add_argument("--sigma-multiplier", type=float, default=2.0)
    parser.add_argument("--slurm-partition", type=str, default=None)
    parser.add_argument("--slurm-account", type=str, default=None)
    parser.add_argument("--slurm-ssh-host", type=str, default=None)
    parser.add_argument("--slurm-container-image", type=str, default=None)
    parser.add_argument("--slurm-container-name", type=str, default=None)
    parser.add_argument("--slurm-container-mount", action="append", default=[])
    parser.add_argument("--slurm-exclude", type=str, default=None)
    parser.add_argument("--slurm-cpus-per-task", type=int, default=None)
    parser.add_argument("--slurm-python", type=str, default="python3")
    parser.add_argument("--slurm-mpi", type=str, default="none")
    parser.add_argument("--slurm-keep-mpi-env", action="store_true")
    parser.add_argument("--slurm-no-preload-cuda-nvrtc", action="store_true")
    parser.add_argument("--slurm-env", action="append", default=[])
    parser.add_argument("--slurm-sm-partition", action="append", default=[])
    parser.add_argument("--slurm-time-limit", type=str, default="01:00:00")
    parser.add_argument("--slurm-dry-run", action="store_true")
    parser.add_argument("--allow-sm-mismatch", action="store_true")
    parser.add_argument(
        "--pr-body-output",
        type=Path,
        default=None,
        help="Optional path to write a Markdown sync PR body with benchmark & simulation tables.",
    )
    args = parser.parse_args(argv)

    if args.runner == "command" and not args.agent_cmd:
        parser.error("--agent-cmd is required when --runner=command.")
    if args.benchmark_mode == "from-results" and args.benchmark_results is None:
        parser.error("--benchmark-results is required when --benchmark-mode=from-results.")

    repo_root = find_repo_root(args.repo_root)
    manifest = detect_changes(
        repo_root,
        rule_paths=args.rules,
        include_examples=args.include_examples,
        base=args.base,
        head=args.head,
        staged=args.staged,
    )

    if not manifest["needs_update"]:
        print("[OK] No FMHA selection rules are affected; skipping agent trigger.")
        return 0

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="fmha_rule_update_")
        if args.artifacts_dir is None
        else None
    )
    try:
        out_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.artifacts_dir
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        prompt_path = out_dir / "prompt.md"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        benchmark_results_path: Path | None = None
        threshold_proposals: dict[str, Any] | None = None
        threshold_proposals_path: Path | None = None

        if args.benchmark_mode == "from-results":
            assert args.benchmark_results is not None
            benchmark_results_path = args.benchmark_results.resolve()
        elif args.benchmark_mode in ("slurm", "local") and manifest.get("needs_benchmark"):
            plan_path = out_dir / "benchmark_plan.json"
            plan_bundle = {
                "repo_root": manifest["repo_root"],
                "git_mode": manifest["git_mode"],
                "needs_benchmark": manifest["needs_benchmark"],
                "plans": manifest["benchmark_plans"],
            }
            plan_path.write_text(json.dumps(plan_bundle, indent=2) + "\n", encoding="utf-8")
            results_out = out_dir / "benchmark_results.json"

            if args.benchmark_mode == "slurm":
                slurm_cfg = SlurmBenchmarkConfig(
                    partition=args.slurm_partition,
                    account=args.slurm_account,
                    ssh_host=args.slurm_ssh_host,
                    container_image=args.slurm_container_image,
                    container_name=args.slurm_container_name,
                    container_mounts=args.slurm_container_mount,
                    cpus_per_task=args.slurm_cpus_per_task,
                    exclude_nodes=args.slurm_exclude,
                    python_executable=args.slurm_python,
                    mpi_mode=args.slurm_mpi or None,
                    strip_mpi_env=not args.slurm_keep_mpi_env,
                    preload_cuda_nvrtc=not args.slurm_no_preload_cuda_nvrtc,
                    extra_env=parse_env_vars(args.slurm_env),
                    sm_partition_map=parse_sm_partition_map(args.slurm_sm_partition),
                    time_limit=args.slurm_time_limit,
                    allow_sm_mismatch=args.allow_sm_mismatch,
                    dry_run=args.slurm_dry_run,
                )
                slurm_info = submit_and_wait_slurm_benchmark(
                    repo_root, plan_path, results_out, out_dir / "slurm", slurm_cfg
                )
                (out_dir / "slurm_job.json").write_text(
                    json.dumps(slurm_info, indent=2) + "\n", encoding="utf-8"
                )
                if slurm_info["status"] == "completed":
                    benchmark_results_path = results_out
            else:
                gpu_env = detect_gpu_environment()
                if not gpu_env["cuda_available"]:
                    print(
                        "[ERROR] --benchmark-mode=local requires a local CUDA GPU.",
                        file=sys.stderr,
                    )
                    return 1
                bench_out = run_benchmark_plan(
                    plan_bundle,
                    repo_root=repo_root,
                    gpu_env=gpu_env,
                    allow_sm_mismatch=args.allow_sm_mismatch,
                )
                results_out.write_text(json.dumps(bench_out, indent=2) + "\n", encoding="utf-8")
                benchmark_results_path = results_out

        if benchmark_results_path is not None and benchmark_results_path.is_file():
            bench_data = json.loads(benchmark_results_path.read_text(encoding="utf-8"))
            threshold_proposals = fit_benchmark_results(
                bench_data,
                min_speedup_pct=args.min_speedup_pct,
                sigma_multiplier=args.sigma_multiplier,
            )
            threshold_proposals_path = out_dir / "threshold_proposals.json"
            threshold_proposals_path.write_text(
                json.dumps(threshold_proposals, indent=2) + "\n", encoding="utf-8"
            )

        prompt = build_incremental_update_prompt(
            manifest,
            manifest_path,
            benchmark_results_path=benchmark_results_path,
            threshold_proposals=threshold_proposals,
            threshold_proposals_path=threshold_proposals_path,
        )
        prompt_path.write_text(prompt, encoding="utf-8")

        if args.runner == "dry-run":
            if args.pr_body_output is not None:
                args.pr_body_output.parent.mkdir(parents=True, exist_ok=True)
                args.pr_body_output.write_text(
                    render_sync_pr_body(
                        repo_root,
                        manifest,
                        threshold_proposals=threshold_proposals,
                    ),
                    encoding="utf-8",
                )
            sys.stdout.write(format_manifest_markdown(manifest))
            if threshold_proposals is not None:
                sys.stdout.write("\n---\n" + format_proposals_markdown(threshold_proposals))
            sys.stdout.write("\n---\n### Generated Incremental Agent Prompt\n\n")
            sys.stdout.write(prompt + "\n")
            return 2

        if args.runner == "devin":
            rc = _run_devin(repo_root, prompt)
        elif args.runner == "agent-flow":
            rc = _run_agent_flow(repo_root, prompt, args.agent_flow_backend, args.model)
        else:
            assert args.agent_cmd is not None
            rc = _run_custom_command(
                repo_root,
                args.agent_cmd,
                manifest_path,
                prompt_path,
                benchmark_results_path=benchmark_results_path,
                threshold_proposals_path=threshold_proposals_path,
            )

        if rc != 0:
            print(f"[ERROR] Agent runner {args.runner!r} exited with status {rc}.", file=sys.stderr)
            return rc

        stale_files = [
            repo_root / item["rule_file"] for item in manifest["impacts"] if item["stale"]
        ]
        if not args.skip_verify:
            verify_errors = verify_updated_rules(
                repo_root, stale_files, allow_custom_libs=args.allow_custom_lib
            )
            if verify_errors:
                for err in verify_errors:
                    print(f"[VERIFY ERROR] {err}", file=sys.stderr)
                return 1
            print(f"[OK] Verified {len(stale_files)} incrementally updated FMHA rule file(s).")

        if args.pr_body_output is not None:
            args.pr_body_output.parent.mkdir(parents=True, exist_ok=True)
            args.pr_body_output.write_text(
                render_sync_pr_body(
                    repo_root,
                    manifest,
                    threshold_proposals=threshold_proposals,
                    updated_rule_files=stale_files,
                ),
                encoding="utf-8",
            )
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
