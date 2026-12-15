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

from detect_fmha_changes import detect_changes, format_manifest_markdown
from extract_fmha_catalog import extract_fmha_catalog, find_repo_root
from validate_rules import validate_policy_dict


def build_incremental_update_prompt(
    manifest: dict[str, Any],
    manifest_path: Path,
) -> str:
    """Build a focused prompt instructing an agent to perform an incremental rule update."""
    stale_impacts = [item for item in manifest["impacts"] if item["stale"]]
    lines = [
        "Invoke the `fmha-rule-updater` skill (`.devin/skills/fmha-rule-updater/SKILL.md`) and "
        "incrementally update ONLY the affected FMHA selection rules listed below.",
        "",
        f"Full machine-readable manifest: `{manifest_path}`",
        "",
        "## Strict Incremental Update Constraints",
        "1. Preserve every rule in `preserved_rule_ids` verbatim "
        "(do not reformat, reorder, or rewrite untouched rules).",
        "2. Inspect only the changed FMHA source files/symbols and diffs listed in the manifest.",
        "3. Update, add, or remove ONLY the affected rules in each stale `fmha_rules.json`.",
        "4. Refresh `tracked_sources` in each updated `fmha_rules.json` using "
        "`extract_fmha_catalog.py --tracked-sources-only`.",
        "5. Validate every modified file with `python3 scripts/fmha_selection/validate_rules.py <file> --simulate`.",
        "",
        "## Affected Rule Files",
    ]
    for impact in stale_impacts:
        lines.append(f"### `{impact['rule_file']}`")
        lines.append(f"- Model target: `{impact['model_target']}`")
        lines.append(f"- Candidate fmha_libs: `{impact['fmha_libs']}`")
        lines.append(f"- Affected libraries: `{impact['affected_libraries']}`")
        lines.append(f"- Affected rule IDs (review/update): `{impact['affected_rule_ids']}`")
        lines.append(f"- Preserved rule IDs (KEEP UNCHANGED): `{impact['preserved_rule_ids']}`")
        for src in impact["changed_sources"]:
            lines.append(
                f"- Changed source `{src['file']}` ({src['reason']}), "
                f"symbols={src['changed_symbols']}"
            )
            if src.get("git_diff"):
                lines.append("```diff")
                lines.append(src["git_diff"])
                lines.append("```")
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
) -> int:
    rendered = cmd_template.format(
        manifest=shlex.quote(str(manifest_path)),
        prompt=shlex.quote(str(prompt_path)),
        repo_root=shlex.quote(str(repo_root)),
    )
    env = os.environ.copy()
    env["FMHA_UPDATE_MANIFEST"] = str(manifest_path)
    env["FMHA_UPDATE_PROMPT"] = str(prompt_path)
    env["FMHA_REPO_ROOT"] = str(repo_root)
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
        help="Directory to write manifest.json and prompt.md (temporary directory if omitted).",
    )
    args = parser.parse_args(argv)

    if args.runner == "command" and not args.agent_cmd:
        parser.error("--agent-cmd is required when --runner=command.")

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
        prompt = build_incremental_update_prompt(manifest, manifest_path)
        prompt_path.write_text(prompt, encoding="utf-8")

        if args.runner == "dry-run":
            sys.stdout.write(format_manifest_markdown(manifest))
            sys.stdout.write("\n---\n### Generated Incremental Agent Prompt\n\n")
            sys.stdout.write(prompt + "\n")
            return 2

        if args.runner == "devin":
            rc = _run_devin(repo_root, prompt)
        elif args.runner == "agent-flow":
            rc = _run_agent_flow(repo_root, prompt, args.agent_flow_backend, args.model)
        else:
            assert args.agent_cmd is not None
            rc = _run_custom_command(repo_root, args.agent_cmd, manifest_path, prompt_path)

        if rc != 0:
            print(f"[ERROR] Agent runner {args.runner!r} exited with status {rc}.", file=sys.stderr)
            return rc

        if not args.skip_verify:
            stale_files = [
                repo_root / item["rule_file"] for item in manifest["impacts"] if item["stale"]
            ]
            verify_errors = verify_updated_rules(
                repo_root, stale_files, allow_custom_libs=args.allow_custom_lib
            )
            if verify_errors:
                for err in verify_errors:
                    print(f"[VERIFY ERROR] {err}", file=sys.stderr)
                return 1
            print(f"[OK] Verified {len(stale_files)} incrementally updated FMHA rule file(s).")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
