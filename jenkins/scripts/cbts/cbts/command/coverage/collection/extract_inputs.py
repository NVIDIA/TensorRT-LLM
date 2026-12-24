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
"""CLI command to extract and deduplicate stage coverage archives into a flat reducer directory."""

from __future__ import annotations

import json
from pathlib import Path

import click

from cbts.coverage.collection.extract_inputs import extract_coverage_inputs


@click.command("extract-inputs", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--search-dir",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Directory containing `results-*.tar.gz` stage archives.",
)
@click.option(
    "--out-dir",
    default="cov",
    type=click.Path(file_okay=False, path_type=Path),
    help="Empty or non-existent output directory for `.cbtscov.*.sqlite`, `.cbtsnative.*.spool`, and `.pending`.",
)
def main(search_dir: Path, out_dir: Path) -> None:
    """Extract, deduplicate, and attempt-verify CBTS stage coverage inputs."""
    counts = extract_coverage_inputs(search_dir, out_dir)
    click.echo(json.dumps(counts, sort_keys=True))
