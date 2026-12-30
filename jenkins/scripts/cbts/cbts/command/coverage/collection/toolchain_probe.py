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
"""CLI command to dynamically probe active toolchain/repo facts and write a JSON config."""

from __future__ import annotations

from pathlib import Path

import click

from cbts.coverage.collection.toolchain_probe import probe_toolchain_facts


@click.command("toolchain-probe", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--repo-root",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Repository root directory.",
)
@click.option(
    "--build-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Optional CMake/Ninja build directory to inspect `compile_commands.json`.",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output JSON path for the generated toolchain/repository fact configuration.",
)
def main(repo_root: Path, build_dir: Path | None, out_path: Path) -> None:
    """Pre-detect compiler/CUDA ABI rules and repository couplings into a JSON profile."""
    facts = probe_toolchain_facts(repo_root=repo_root, build_dir=build_dir)
    facts.save_json(out_path)
    click.echo(
        f"CBTS toolchain-probe: wrote {out_path} "
        f"(cxx={facts.cxx_compiler or 'none'}, cuda={facts.cuda_compiler or 'none'}, "
        f"{len(facts.driver_wrapper_prefixes)} driver-wrapper prefixes, "
        f"{len(facts.source_scan_prefix_map)} source-scan rules)"
    )
