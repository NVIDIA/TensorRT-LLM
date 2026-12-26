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
"""Shared pytest configuration and opt-in daily reporter for function guard tests."""

import os
from pathlib import Path

import pytest

from .reporter import register_reporter

_REPORT_ENV = "PERF_GUARD_REPORT_JSON"
_REPO_ROOT = Path(__file__).resolve().parents[5]


def _rel_test_path(item: pytest.Item) -> str:
    path = Path(str(item.path)).resolve()
    try:
        return path.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _card_identity(item: pytest.Item, marker: pytest.Mark) -> tuple[str, int, str]:
    rel_path = _rel_test_path(item)
    card = marker.kwargs.get("card") or (marker.args[0] if marker.args else None)
    revision = marker.kwargs.get("revision") or (marker.args[1] if len(marker.args) > 1 else 1)
    if isinstance(card, str) and card.strip():
        return card.strip(), int(revision), rel_path
    return Path(rel_path).stem, 1, rel_path


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    if os.environ.get(_REPORT_ENV) and (marker := item.get_closest_marker("function_guard")):
        # Send identity before fixture setup, including across the xdist report channel.
        report = pytest.TestReport(
            nodeid=item.nodeid,
            location=item.location,
            keywords={},
            outcome="passed",
            longrepr=None,
            when="perf_guard_start",
            perf_guard_identity=_card_identity(item, marker),
        )
        item.config.hook.pytest_runtest_logreport(report=report)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    if os.environ.get(_REPORT_ENV) and (marker := item.get_closest_marker("function_guard")):
        outcome.get_result().perf_guard_identity = _card_identity(item, marker)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "function_guard(card, revision=1): associate a test module with a performance function guard card.",
    )
    config.addinivalue_line(
        "markers",
        "cpu_only: test does not require a GPU.",
    )
    register_reporter(config)
