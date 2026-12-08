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
"""`cbts.command coverage selection native-prebuilt-imports` CLI command."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from cbts.command.native_common import write_json
from cbts.coverage.selection.native_prebuilt_writer import add_third_party, build_manifest


@click.command("native-prebuilt-imports")
@click.option("--repo-root", default=".", help="Path to TRT-LLM checkout.")
@click.option("--out", default=None, help="Output manifest JSON path.")
@click.option(
    "--previous",
    default=None,
    help="Previous manifest JSON path for incremental reuse.",
)
@click.option(
    "--third-party",
    default=None,
    help="Update third-party root namespaces in manifest.",
)
@click.option("--deps-dir", default="cpp/build/_deps", help="Path to CMake `_deps` directory.")
@click.option("--fetch", multiple=True, help="Optional dependency names to inspect.")
def main(
    repo_root: str,
    out: str | None,
    previous: str | None,
    third_party: str | None,
    deps_dir: str,
    fetch: tuple[str, ...],
) -> None:
    """Write or update `native_prebuilt_imports.json`."""
    prev_path = Path(previous) if previous else None
    repo_path = Path(repo_root).resolve()
    if third_party:
        add_third_party(
            Path(third_party),
            Path(deps_dir),
            repo_root=repo_path,
            fetch=fetch,
            previous_path=prev_path,
        )
        return
    if not out:
        print("error: --out or --third-party is required", file=sys.stderr)
        sys.exit(2)
    data = build_manifest(repo_path, previous_path=prev_path)
    write_json(Path(out), data)
