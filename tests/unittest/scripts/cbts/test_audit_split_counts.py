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
"""The coverage audit expands stages with the shard counts of the audited run."""

import json

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import parse_stages
from cbts.command.coverage.selection.audit import recorded_split_counts

pytestmark = pytest.mark.cpu_only


def _config(tmp_path):
    path = tmp_path / "stages.json"
    path.write_text(
        json.dumps(
            {
                "configs": [
                    {
                        "name": "A100X-PyTorch",
                        "arch": "x86",
                        "platform": "a100x",
                        "testDB": "l0_a100",
                        "splits": 1,
                    },
                    {
                        "name": "B200-PerfSanity-Post-Merge-{split}_of_4",
                        "arch": "x86",
                        "platform": "b200",
                        "testDB": "l0_b200",
                        "splits": 1,
                    },
                ]
            }
        )
    )
    return path


def test_family_grown_by_duration_sizing_keeps_its_second_shard(tmp_path):
    config = _config(tmp_path)
    recorded = {"A100X-PyTorch-1", "A100X-PyTorch-2"}

    static = parse_stages(config, include_post_merge=True)
    assert "A100X-PyTorch-2" not in static

    counts = recorded_split_counts(config, recorded)
    assert counts == {"A100X-PyTorch": 2}
    sized = parse_stages(config, include_post_merge=True, split_counts=counts)
    assert set(sized) & recorded == recorded


def test_family_without_recorded_shard_keeps_static_count(tmp_path):
    assert recorded_split_counts(_config(tmp_path), {"Other-1"}) == {}
