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
"""CLI command to prepare CMake File API queries and extract `native_build_graph.json.gz`."""

from __future__ import annotations

from pathlib import Path

import click

from cbts.coverage.collection.native_build_graph import build_native_graph, prepare_cmake_file_api


@click.command("native-build-graph", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--build-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="CMake/Ninja build directory.",
)
@click.option(
    "--repo-root",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Repository root directory.",
)
@click.option(
    "--prepare-query",
    is_flag=True,
    help="Write `.cmake/api/v1/query/codemodel-v2` before CMake configure and exit.",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output `.json.gz` path for the extracted native build graph.",
)
@click.option(
    "--host-arch",
    type=click.Choice(["x86_64", "aarch64"]),
    default=None,
    help="Optional host CPU architecture override (auto-detected from ELF objects by default).",
)
def main(
    build_dir: Path,
    repo_root: Path,
    prepare_query: bool,
    out_path: Path | None,
    host_arch: str | None,
) -> None:
    """Prepare CMake `codemodel-v2` query or extract Post-Merge native build graph."""
    if prepare_query:
        qfile = prepare_cmake_file_api(build_dir)
        click.echo(f"CBTS native-build-graph: prepared CMake query {qfile}")
        return

    if out_path is None:
        raise click.UsageError("--out is required unless --prepare-query is set")

    graph = build_native_graph(build_dir, repo_root, host_arch=host_arch)
    graph.save_json_gz(out_path)
    click.echo(
        f"CBTS native-build-graph: wrote {out_path} "
        f"(archs={sorted(graph.host_archs)}, {len(graph.known_files)} native files, "
        f"{len(graph.object_files)} objects, {len(graph.portal_to_objects)} portals)"
    )
