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
"""Exercise guard reporting through real pytest lifecycle and worker events."""

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "phase,action,workers,status,exitcode",
    [
        ("setup", "os._exit(3)", True, "execution_error", 1),
        ("call", "os._exit(3)", True, "execution_error", 1),
        ("teardown", "raise KeyboardInterrupt()", False, "execution_error", 2),
        ("teardown", "raise RuntimeError('finalizer')", False, "execution_error", 1),
        ("call", "pass", True, "passed", 0),
        ("call", "pass", False, "passed", 0),
        ("setup", "pytest.skip('unavailable')", True, "skipped", 0),
        ("setup", "pytest.skip('unavailable')", False, "skipped", 0),
    ],
)
def test_guard_lifecycle_report(
    tmp_path: Path, phase: str, action: str, workers: bool, status: str, exitcode: int
) -> None:
    if workers:
        pytest.importorskip("xdist")
    source = Path(__file__).resolve().parents[3] / "tests/integration/defs/perf/function_guards"
    guards = tmp_path / "tests/integration/defs/perf/function_guards"
    guards.mkdir(parents=True)
    (guards / "__init__.py").touch()
    for name in ("reporter.py", "conftest.py"):
        shutil.copyfile(source / name, guards / name)
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (guards / "test_guard.py").write_text(
        "import os\nimport pytest\n"
        "@pytest.fixture\ndef resource():\n"
        f"    {action if phase == 'setup' else 'pass'}\n"
        "    yield\n"
        f"    {action if phase == 'teardown' else 'pass'}\n"
        "@pytest.mark.function_guard(card='regression', revision=7)\n"
        "def test_guard(resource):\n"
        f"    {action if phase == 'call' else 'pass'}\n"
        "def test_unmarked():\n    pass\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    env = {
        **os.environ,
        "PERF_GUARD_REPORT_JSON": str(output),
        "PERF_GUARD_GIT_COMMIT": "reporter-regression",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
    }
    command = [sys.executable, "-m", "pytest", "-q", "--junitxml=results.xml", str(guards)]
    if workers:
        command += ["-p", "xdist.plugin", "-n", "1", "--max-worker-restart=0"]
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == exitcode, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["exitstatus"] == exitcode
    assert len(report["cards"]) == 1
    card = report["cards"][0]
    assert (card["card"], card["revision"], card["status"]) == ("regression", 7, status)
    assert card["passed"] == (1 if status == "passed" else 0)
    assert card["errors"] == (1 if status == "execution_error" else 0)
    if status == "execution_error":
        assert card["failures"]
    if status in ("passed", "skipped"):
        expected = "2 passed" if status == "passed" else "1 passed, 1 skipped"
        assert expected in result.stdout, result.stdout
        cases = ET.parse(tmp_path / "results.xml").findall(".//testcase")
        assert sorted(case.attrib["name"] for case in cases) == ["test_guard", "test_unmarked"]
