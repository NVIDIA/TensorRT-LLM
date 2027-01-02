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
from cbts.coverage.collection.toolchain_probe import ToolchainFacts


@click.command("native-build-graph", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--build-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--repo-root", default=".", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--prepare-query", is_flag=True, help="Write CMake codemodel-v2 query and exit.")
@click.option("--out", "out_path", default=None, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--host-arch", type=click.Choice(["x86_64", "aarch64"]), default=None)
@click.option("--commit", "build_commit", default="", help="Git commit SHA of the built tree.")
@click.option(
    "--toolchain-facts",
    "toolchain_facts_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def main(
    build_dir: Path,
    repo_root: Path,
    prepare_query: bool,
    out_path: Path | None,
    host_arch: str | None,
    build_commit: str,
    toolchain_facts_path: Path | None,
) -> None:
    """Prepare CMake `codemodel-v2` query or extract Post-Merge native build graph."""
    if prepare_query:
        click.echo(
            f"CBTS native-build-graph: prepared CMake query {prepare_cmake_file_api(build_dir)}"
        )
        return
    if not build_dir.is_dir():
        raise click.UsageError(f"--build-dir does not exist: {build_dir}")
    if out_path is None:
        raise click.UsageError("--out is required unless --prepare-query is set")
    try:
        tf = ToolchainFacts.load_json(toolchain_facts_path) if toolchain_facts_path else None
        graph = build_native_graph(
            build_dir,
            repo_root,
            host_arch=host_arch,
            toolchain_facts=tf,
            build_commit=build_commit,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    graph.save_json_gz(out_path)
    click.echo(
        f"CBTS native-build-graph: wrote {out_path} (archs={sorted(graph.host_archs)}, "
        f"{len(graph.known_files)} native files, {len(graph.object_files)} objects, "
        f"{len(graph.portal_to_objects)} portals)"
    )
