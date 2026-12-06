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
"""`cbts.command coverage selection native-build-record` CLI command."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from cbts.command.native_common import write_json
from cbts.coverage.selection.native_build import ARCHS, BuildRecords
from cbts.coverage.selection.native_build_writer import BuildTreeError, build_record


@click.command("native-build-record")
@click.option("--repo-root", default=".", help="Path to TRT-LLM checkout.")
@click.option("--build-dir", default="cpp/build", help="Path to CMake build directory.")
@click.option("--arch", type=click.Choice(ARCHS), default="x86_64", help="Target architecture.")
@click.option("--out", default=None, help="Output JSON file path.")
@click.option("--check", default=None, help="Verify an existing build record JSON file.")
def main(
    repo_root: str,
    build_dir: str,
    arch: str,
    out: str | None,
    check: str | None,
) -> None:
    """Write or verify a post-merge `native_build_record_<arch>.json` file."""
    if check:
        rec = BuildRecords.load([Path(check)])
        if not rec.loaded:
            print(f"error: {check} is not a valid build record", file=sys.stderr)
            sys.exit(1)
        return
    if not out:
        print("error: --out is required unless --check is set", file=sys.stderr)
        sys.exit(2)
    try:
        data = build_record(Path(repo_root).resolve(), Path(build_dir), arch)
    except (BuildTreeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    write_json(Path(out), data)
