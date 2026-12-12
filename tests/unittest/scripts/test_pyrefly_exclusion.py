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

import json
from pathlib import Path

import pytest

__extra_import_path__ = ["~/scripts"]
from pyrefly_exclusion import filter_report, load_exclusions  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ('modules = ["grpc", "grpc"]', "duplicate entry in modules"),
        ('module = ["grpc"]', "unknown keys.*: module$"),
    ],
)
def test_invalid_module_exclusions(tmp_path: Path, setting: str, message: str) -> None:
    config = tmp_path / "pyproject.toml"
    config.write_text(f"[tool.pyrefly-exclusions]\nsymbols = []\n{setting}\n")
    with pytest.raises(ValueError, match=message):
        load_exclusions(config)


def test_module_exclusion_filters_only_matching_receivers(tmp_path: Path) -> None:
    config = tmp_path / "pyproject.toml"
    config.write_text('[tool.pyrefly-exclusions]\nsymbols = []\nmodules = ["grpc"]\n')
    call = "grpc.aio.StreamStreamCall[object, object]"
    excluded = [
        "grpc.aio.StreamStreamCall",
        call,
        "grpc.aio.StreamStreamCall[list[int | str], object] | None",
    ]
    retained = [
        f"list[{call}]",
        f"{call} | app.Client[int]",
        f"app.Client[{call}]",
        "grpc_tools.Client[int]",
    ]
    errors = [
        {
            "name": "missing-attribute",
            "path": "service.py",
            "concise_description": f"Object of class `{receiver}` has no attribute `missing`",
        }
        for receiver in [*excluded, *retained]
    ]
    raw = tmp_path / "raw.json"
    report = tmp_path / "report.json"
    raw.write_text(json.dumps({"errors": errors}))
    filter_report(raw, report, config, tmp_path, 1, None)
    result = json.loads(report.read_text())
    assert result["excluded_diagnostic_count"] == len(excluded)
    assert result["result"]["errors"] == errors[len(excluded) :]
