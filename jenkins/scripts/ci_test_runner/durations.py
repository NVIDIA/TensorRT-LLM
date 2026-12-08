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
"""The test durations a stage's shards are balanced by.

``.test_durations`` gives each test one duration, averaged over every stage that runs it, and
those stages run on different GPUs and with different neighbors in their shards.
``.test_durations_by_stage`` records, per stage family (the stage name without its shard
number), the durations its own recent runs measured. A stage balances its shards by its
family's durations where the family recorded the test, and by the shared file otherwise.
"""

import json
import re
from pathlib import Path

STAGE_DURATIONS_FILE = ".test_durations_by_stage"
SHARED_DURATIONS_FILE = ".test_durations"

# The shard suffix L0_Test.groovy strips from a stage name to match all shards of a stage.
_SHARD_SUFFIX = re.compile(r"-\d+(?:_of_\d+)?(?:-cbts)?$")


def stage_family(stage_name: str) -> str:
    """The stage family of a stage: its name without the shard number and CBTS suffix.

    ``DGX_B200-PyTorch-3`` and ``DGX_B200-PyTorch-3-cbts`` both belong to ``DGX_B200-PyTorch``;
    every shard of a stage maps to the same family.
    """
    return _SHARD_SUFFIX.sub("", stage_name)


def pytest_split_key(spec: str) -> str:
    """The node id pytest-split looks a test-list spec up by.

    A bare ``unittest/...`` spec runs as ``test_unittests.py::test_unittests_v2[<spec>]``; other
    specs already are node ids.
    """
    if spec.startswith("unittest/"):
        return f"test_unittests.py::test_unittests_v2[{spec}]"
    return spec


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    return data if isinstance(data, dict) else {}


def family_durations(working_dir: str, stage_name: str) -> dict[str, float]:
    """The durations ``.test_durations_by_stage`` in ``working_dir`` records for the stage's family."""
    recorded = _read_json(Path(working_dir) / STAGE_DURATIONS_FILE).get(stage_family(stage_name))
    return recorded if isinstance(recorded, dict) else {}


def write_stage_durations(
    working_dir: str, stage_name: str, base_path: str | None, output_dir: str
) -> tuple[str | None, int]:
    """Write the durations the stage's shards are balanced by, if its family recorded any.

    Args:
        working_dir: The pytest working directory, which holds the duration files.
        stage_name: The CI stage name, shard number included.
        base_path: An explicit durations file (a per-cluster ``.test_durations_<cluster>``), used
            instead of the shared ``.test_durations`` for the tests the family did not record.
        output_dir: The stage result directory the merged file is written to.

    Returns:
        The path of the merged durations file and the number of family durations it holds, or
        ``(None, 0)`` when the family recorded none, so the stage keeps ``base_path``.
    """
    family = family_durations(working_dir, stage_name)
    if not family:
        return None, 0
    base = Path(base_path) if base_path else Path(working_dir) / SHARED_DURATIONS_FILE
    merged = _read_json(base)
    for spec, seconds in family.items():
        merged[spec] = seconds
        merged[pytest_split_key(spec)] = seconds
    path = Path(output_dir) / "stage_test_durations.json"
    path.write_text(json.dumps(merged, sort_keys=True))
    return str(path), len(family)
