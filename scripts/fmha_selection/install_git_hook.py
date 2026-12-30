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

"""Install an opt-in local git hook that detects FMHA updates and triggers perf-table sync."""

from __future__ import annotations

import argparse
import stat
import subprocess
from pathlib import Path

if __package__:
    from .extract_fmha_catalog import find_repo_root
    from .trigger_perf_table_update import VALID_RUNNERS
else:
    from extract_fmha_catalog import find_repo_root
    from trigger_perf_table_update import VALID_RUNNERS

HOOK_MARKER = "# managed-by: fmha-selection-perf-table-sync"


def _resolve_hooks_dir(repo_root: Path) -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    hooks_path = Path(proc.stdout.strip())
    return hooks_path if hooks_path.is_absolute() else (repo_root / hooks_path)


def render_hook_script(runner: str, agent_cmd: str | None) -> str:
    extra = f' --agent-cmd "{agent_cmd}"' if runner == "command" and agent_cmd else ""
    return (
        "#!/usr/bin/env bash\n"
        f"{HOOK_MARKER}\n"
        "set -euo pipefail\n"
        'REPO_ROOT="$(git rev-parse --show-toplevel)"\n'
        'python3 "$REPO_ROOT/scripts/fmha_selection/trigger_perf_table_update.py" '
        f'--repo-root "$REPO_ROOT" --base HEAD~1 --head HEAD --runner {runner}{extra} || {{\n'
        "  rc=$?\n"
        '  if [ "$rc" -eq 2 ]; then\n'
        '    echo "[fmha-selection] FMHA backend update detected; perf tables may need sync."\n'
        '    echo "  Run: python3 scripts/fmha_selection/trigger_perf_table_update.py '
        '--base HEAD~1 --runner devin-cli"\n'
        "    exit 0\n"
        "  fi\n"
        '  exit "$rc"\n'
        "}\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install local git hook for automatic FMHA perf-table sync detection."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--hook", choices=("post-commit", "post-merge", "pre-push"), default="post-commit"
    )
    parser.add_argument("--runner", choices=VALID_RUNNERS, default="dry-run")
    parser.add_argument("--agent-cmd", type=str, default=None)
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing non-managed hook."
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    hooks_dir = _resolve_hooks_dir(repo_root)
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / args.hook

    if hook_path.exists() and not args.force:
        existing = hook_path.read_text(encoding="utf-8", errors="ignore")
        if HOOK_MARKER not in existing:
            raise SystemExit(
                f"Refusing to overwrite existing hook {hook_path} (pass --force to replace)."
            )

    hook_path.write_text(render_hook_script(args.runner, args.agent_cmd), encoding="utf-8")
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed FMHA perf-table sync hook at {hook_path} (runner={args.runner}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
