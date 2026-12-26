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
"""CPU-only regression test for preserving failed subtests in pytest's lastfailed cache."""

import json
import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.cpu_only

_TESTS_ROOT = Path(__file__).resolve().parents[2]

_CONFTEST = """
import pytest
from test_common import subtest_lastfailed

def pytest_addoption(parser):
    parser.addoption("--test-prefix", default=None)

def pytest_configure(config):
    subtest_lastfailed.register(config)

@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_collection_modifyitems(session, config, items):
    test_prefix = config.getoption("--test-prefix")
    yield
    if test_prefix:
        for item in items:
            item._nodeid = f"{test_prefix}/{item._nodeid}"
"""

_TESTS = """
import os
import unittest

class TestSub(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(1, 1)

    def test_sub_flaky(self):
        with self.subTest(case="first"):
            if os.environ.get("FAIL_SUB") == "1":
                self.assertEqual(1, 2)
        with self.subTest(case="second"):
            self.assertEqual(1, 1)

    def test_normal_flaky(self):
        if os.environ.get("FAIL_NORMAL") == "1":
            self.assertEqual(1, 2)
"""


def _read_lastfailed(cache_dir: Path) -> dict[str, bool]:
    path = cache_dir / "v" / "cache" / "lastfailed"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_subtest_failure_preserved_across_xdist_and_lf_retry(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("xdist")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(_TESTS_ROOT), pythonpath])))
    pytester.makeini("[pytest]\n")
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_bundle=_TESTS)

    cache_dir = pytester.path / "case-cache"
    common = [
        f"--override-ini=cache_dir={cache_dir}",
        "--test-prefix=STAGE/unittest",
        "test_bundle.py",
    ]
    sub_id = "STAGE/unittest/test_bundle.py::TestSub::test_sub_flaky"
    normal_id = "STAGE/unittest/test_bundle.py::TestSub::test_normal_flaky"

    # Parallel run: both a subTest failure (followed by a passing subTest) and a normal failure.
    monkeypatch.setenv("FAIL_SUB", "1")
    monkeypatch.setenv("FAIL_NORMAL", "1")
    first = pytester.runpytest_subprocess("-p", "xdist", "-n", "2", *common)
    assert first.ret == 1
    assert _read_lastfailed(cache_dir) == {normal_id: True, sub_id: True}

    # First --lf retry: normal test recovers while subTest still fails; only subTest stays cached.
    monkeypatch.setenv("FAIL_NORMAL", "0")
    retry1 = pytester.runpytest_subprocess("-p", "no:xdist", "--lf", "--lfnf=none", *common)
    assert retry1.ret == 1
    retry1.stdout.fnmatch_lines(["*collected 3 items / 1 deselected / 2 selected*"])
    assert _read_lastfailed(cache_dir) == {sub_id: True}

    # Second --lf retry: subTest recovers and lastfailed is cleared.
    monkeypatch.setenv("FAIL_SUB", "0")
    retry2 = pytester.runpytest_subprocess("-p", "no:xdist", "--lf", "--lfnf=none", *common)
    retry2.assert_outcomes(passed=1, deselected=2)
    assert _read_lastfailed(cache_dir) == {}
