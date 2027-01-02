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
"""Unified CBTS CLI.

Run via ``python -m cbts.command <subcommand...> --flags``, with
``PYTHONPATH`` set to the outer ``cbts`` vendor dir (the directory containing this
package).
"""

from __future__ import annotations

import click

from cbts.command import dryrun as _dryrun
from cbts.command import main as _main
from cbts.command import prepare_input as _prepare_input
from cbts.command import report_decision as _report_decision
from cbts.command.coverage import group as _coverage_group


@click.group()
def cli() -> None:
    """CBTS — Change-Based Testing Selection for TRT-LLM CI."""


cli.add_command(_main.main)
cli.add_command(_prepare_input.main)
cli.add_command(_report_decision.main)
cli.add_command(_dryrun.main)
cli.add_command(_coverage_group)
