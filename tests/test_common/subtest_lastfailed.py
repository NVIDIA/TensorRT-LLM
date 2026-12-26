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
"""Keep failed subtest node IDs in pytest's lastfailed cache.

pytest drops a failed subtest's node ID from ``lastfailed`` when a later
report for the same ID passes (pytest-dev/pytest#14575). This plugin records
failed reports on the controller and restores them before cache save.
Remove this plugin when the pinned pytest includes the fix.
"""

import pytest

__all__ = ["register"]

_PLUGIN_NAME = "trtllm_subtest_lastfailed"


class _SubtestLastfailedPlugin:
    """Record failed reports on the controller and restore them before cache save."""

    def __init__(self) -> None:
        self._failed_keys: set[str] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self._failed_keys.add(getattr(report, "id", report.nodeid))

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        if not self._failed_keys:
            return
        lfplugin = session.config.pluginmanager.get_plugin("lfplugin")
        lastfailed = getattr(lfplugin, "lastfailed", None)
        if isinstance(lastfailed, dict):
            for key in self._failed_keys:
                lastfailed[key] = True


def register(config: pytest.Config) -> None:
    """Register the lastfailed preservation plugin on the controller process."""
    if hasattr(config, "workerinput") or config.pluginmanager.has_plugin(_PLUGIN_NAME):
        return
    config.pluginmanager.register(_SubtestLastfailedPlugin(), _PLUGIN_NAME)
