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
"""An autouse fixture for the kv_pool tests that start processes (a mover or the directory by path): every process a
test starts is gone when the test ends -- passed, failed or timed out. Before, a loaded run's timed-out
`proc.wait(timeout=60)` after SIGINT left four movers running for 1 h 40 min, one at 99 % CPU. A child still alive
at the end is killed (and waited for) and named on stderr. Import it into a test module:
`from child_reaper import no_child_outlives_its_test  # noqa: F401`."""

import subprocess
import sys

import pytest


@pytest.fixture(autouse=True)
def no_child_outlives_its_test(monkeypatch):
    started = []
    real = subprocess.Popen

    class Tracked(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(subprocess, "Popen", Tracked)
    yield started
    for proc in started:
        if proc.poll() is not None:
            continue
        print(
            f"[child_reaper] pid {proc.pid} still running at the test's end: killed ({proc.args!r:.200})",
            file=sys.stderr,
            flush=True,
        )
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print(
                f"[child_reaper] pid {proc.pid} did not exit 10 s after SIGKILL",
                file=sys.stderr,
                flush=True,
            )
