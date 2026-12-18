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
"""child_reaper's fixture, on CPU: a process a test leaves running is killed when the test ends (the next test sees
it gone), and one that ended by itself is left alone."""

__extra_import_path__ = ["."]

import os
import subprocess
import sys

import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402

pytestmark = pytest.mark.cpu_only

LEFT: list = []


def test_a_child_left_running_is_reaped_at_the_test_s_end():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait(timeout=30)
    LEFT.extend([proc.pid, done.pid])
    assert proc.poll() is None  # (still running as the test ends)


def test_the_child_the_last_test_left_is_gone():
    assert LEFT, "the first test did not run"
    pid = LEFT[0]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    with open(
        f"/proc/{pid}/stat"
    ) as f:  # reaped by its parent (this process): a zombie at most, never running
        state = f.read().split(") ")[-1].split()[0]
    assert state == "Z", f"pid {pid} is still {state}"
