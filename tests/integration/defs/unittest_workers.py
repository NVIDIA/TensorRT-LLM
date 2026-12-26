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
"""Find the pytest-xdist workers of a unit-test entry in agg_unit_mem_df.csv.

``test_unittests_v2`` runs each ``unittest/...`` test-list entry in one inner
pytest session. Each row of the CSV file gives the number of workers for one GPU
name, as NVML reports it ("CPU" on stages without a GPU):

* An entry row names the entry text. ``--ignore=`` arguments are not part of the
  text, because they only remove tests from an entry. All other arguments, such
  as quoted ``-k`` expressions, are part of it.
* A subtree row names a directory followed by ``/**``. It applies to the entry
  for that directory on all stages. On single-GPU CI stages, it also applies to
  the entries below that directory that have no entry row. The deepest subtree
  row that covers an entry applies.

An entry without a row runs without workers. Give an entry below a subtree row
an entry row with 1 worker to keep it serial, or mark the tests that need the
GPU to themselves ``no_xdist``. ``scripts/check_test_list.py`` rejects rows that
no test-list entry selects.

This module uses only the standard library: the pre-commit hook that runs
``scripts/check_test_list.py`` uses the system Python.
"""

import csv
import re
import shlex
from dataclasses import dataclass
from typing import Optional, Sequence

CSV_FILE_NAME = "agg_unit_mem_df.csv"
SUBTREE_SUFFIX = "/**"

_IGNORE_ARGUMENT = re.compile(r"\s+--ignore=\S+")
# Multi-GPU and multi-node stage names contain "-<N>_GPUs", for example
# "DGX_B200-4_GPUs-PyTorch-1". jenkins/scripts/cbts uses the same pattern.
_MULTI_GPU_STAGE = re.compile(r"-\d+_GPUs")


@dataclass(frozen=True)
class WorkerRow:
    """One row of agg_unit_mem_df.csv."""

    case: str
    gpu: str
    workers: int
    line: int

    @property
    def subtree(self) -> Optional[str]:
        """The directory of a subtree row, or None for an entry row.

        A subtree row is a path without arguments. An entry that ends with
        ``/**``, for example in an ``--ignore-glob`` argument, is an entry row.
        """
        if not self.case.endswith(SUBTREE_SUFFIX) or len(self.case.split()) != 1:
            return None
        return self.case[: -len(SUBTREE_SUFFIX)].rstrip("/")


def config_key(case: str) -> str:
    """The entry text that an entry row matches: the entry without ``--ignore=`` arguments."""
    return _IGNORE_ARGUMENT.sub("", case).strip()


def entry_paths(case: str) -> list[str]:
    """The ``unittest/...`` paths of an entry, without node-ID suffixes and trailing slashes."""
    try:
        arguments = shlex.split(case)
    except ValueError:
        arguments = case.split()
    return [
        argument.split("::", 1)[0].rstrip("/")
        for argument in arguments
        if argument.startswith("unittest/")
    ]


def covers(directory: str, paths: Sequence[str]) -> bool:
    """Whether every path is the directory or is below it."""
    return bool(paths) and all(
        path == directory or path.startswith(directory + "/") for path in paths
    )


def is_single_gpu_stage(stage_name: Optional[str]) -> bool:
    """Whether a CI stage name is the name of a single-GPU or CPU stage.

    A run without a stage name, for example a local pytest run, can see several
    GPUs, so it is not a single-GPU stage.
    """
    return bool(stage_name) and _MULTI_GPU_STAGE.search(stage_name) is None


def read_rows(path: str) -> list[WorkerRow]:
    """Read the rows of a worker file.

    Raises ValueError for a row without a case or a GPU name, or with a worker
    count that is not an integer.
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for record in reader:
            case = (record.get("unittest_case_name") or "").strip()
            gpu = (record.get("gpu") or "").strip()
            workers = (record.get("parallel_factor") or "").strip()
            if not case or not gpu:
                raise ValueError(f"{path}:{reader.line_num}: the row has no case or no GPU name")
            try:
                rows.append(
                    WorkerRow(case=case, gpu=gpu, workers=int(workers), line=reader.line_num)
                )
            except ValueError:
                raise ValueError(
                    f"{path}:{reader.line_num}: parallel_factor {workers!r} is not an integer"
                ) from None
    return rows


def find_row(
    rows: Sequence[WorkerRow], gpu_name: str, case: str, single_gpu_stage: bool
) -> Optional[WorkerRow]:
    """The row that gives the workers of an entry on a stage, or None.

    The entry row of the entry applies first. Otherwise the deepest subtree row
    that covers the entry applies: on all stages for the entry of the subtree
    directory itself, and only on single-GPU stages for the entries below it.
    """
    key = config_key(case)
    for row in rows:
        if row.gpu == gpu_name and row.subtree is None and config_key(row.case) == key:
            return row

    paths = entry_paths(case)
    best, best_depth = None, -1
    for row in rows:
        directory = row.subtree
        if row.gpu != gpu_name or directory is None or not covers(directory, paths):
            continue
        if not single_gpu_stage and key.rstrip("/") != directory:
            continue
        if len(directory) > best_depth:
            best, best_depth = row, len(directory)
    return best
