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

import hashlib
import json
import re
import sys
from pathlib import Path

STAGE_DURATIONS_FILE = ".test_durations_by_stage"
SHARED_DURATIONS_FILE = ".test_durations"
TEST_DURATIONS_DIR = "tests/integration/defs/test_durations"
_CLUSTER_KEY_RE = re.compile(r"[^a-zA-Z0-9]")
_CLUSTER_HASH_LEN = 16

# Test-list YAML entries may carry trailing turtle directives that are NOT part
# of the test identity and never appear in an OpenSearch s_turtle_name:
#   - "TIMEOUT (90)"  (also the rare no-space form "TIMEOUT(60)")
#   - "ISOLATION"
# They can be chained, e.g. "... TIMEOUT (90) ISOLATION".  pytest-native flags
# such as -k / -m DO change what runs and MUST be preserved.  No node-id
# parameter list contains a space, so anchoring to the end is safe.
_TURTLE_DIRECTIVE_RE = re.compile(r"(?:\s+(?:TIMEOUT\s*\(\d+\)|ISOLATION))+\s*$")
# The shard suffix L0_Test.groovy strips from a stage name to match all shards of a stage.
_SHARD_SUFFIX = re.compile(r"-\d+(?:_of_\d+)?(?:-cbts)?$")


def stage_family(stage_name: str) -> str:
    """The stage family of a stage: its name without the shard number and CBTS suffix.

    ``DGX_B200-PyTorch-3`` and ``DGX_B200-PyTorch-3-cbts`` both belong to ``DGX_B200-PyTorch``;
    every shard of a stage maps to the same family.
    """
    return _SHARD_SUFFIX.sub("", stage_name)


def normalize_test_spec(name: str) -> str:
    """Strip trailing turtle directives (TIMEOUT/ISOLATION), keep -k/-m flags."""
    if not name:
        return name
    return _TURTLE_DIRECTIVE_RE.sub("", name).strip()


def cluster_duration_key(cluster_name: str) -> str:
    """Normalize a Slurm cluster name to its alphanumeric/underscore key."""
    return _CLUSTER_KEY_RE.sub("_", cluster_name)


def cluster_duration_filename(cluster_name: str) -> str:
    """Return the neutral filename under ``TEST_DURATIONS_DIR`` for a cluster.

    Hashes the normalized cluster key with SHA-256 so checked-in duration files
    are deterministic across producers and readers without embedding cluster
    identifiers in filenames.
    """
    key = cluster_duration_key(cluster_name)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:_CLUSTER_HASH_LEN]
    return f".{digest}"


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
    working_dir: str, stage_name: str, base_path: str | None, output_dir: str, test_db_list: str
) -> tuple[str | None, int, int]:
    """Write the durations the stage's shards are balanced by, if its family recorded any.

    Args:
        working_dir: The pytest working directory, which holds the duration files.
        stage_name: The CI stage name, shard number included.
        base_path: An explicit durations file (a per-cluster ``.test_durations_<cluster>``), used
            instead of the shared ``.test_durations`` for the tests the family did not record.
        output_dir: The stage result directory the merged file is written to.
        test_db_list: The stage's rendered test list; the file holds the durations of its tests.

    Returns:
        The path of the durations file, how many of the list's tests have a family duration, and
        how many tests the list holds; a path of None when the family recorded none of them, so
        the stage keeps ``base_path``.
    """
    family = family_durations(working_dir, stage_name)
    if not family:
        return None, 0, 0
    specs = [normalize_test_spec(line) for line in Path(test_db_list).read_text().splitlines()]
    specs = list(dict.fromkeys(spec for spec in specs if spec))
    recorded = [spec for spec in specs if spec in family]
    if not recorded:
        return None, 0, len(specs)
    base = _read_json(Path(base_path) if base_path else Path(working_dir) / SHARED_DURATIONS_FILE)
    durations = {}
    for spec in specs:
        key = pytest_split_key(spec)
        seconds = family.get(spec, base.get(key, base.get(spec)))
        if seconds is not None:
            durations[spec] = durations[key] = seconds
    path = Path(output_dir) / "stage_test_durations.json"
    path.write_text(json.dumps(durations, indent=1, sort_keys=True))
    return str(path), len(recorded), len(specs)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: durations.py <cluster_name>")
    print(cluster_duration_filename(sys.argv[1]))
