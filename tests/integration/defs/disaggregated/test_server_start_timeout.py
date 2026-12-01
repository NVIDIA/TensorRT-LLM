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
"""GPU-free unit tests for disaggregated startup helpers.

pytest -sv disaggregated/test_server_start_timeout.py
"""

import os
import subprocess
import sys
import time
from unittest.mock import MagicMock

import disagg_test_utils
from disagg_test_utils import ProcessWrapper, _start_etcd, resolve_server_start_timeout, terminate


def _config(ctx_pp: int, gen_pp: int) -> dict:
    return {
        "context_servers": {"pipeline_parallel_size": ctx_pp},
        "generation_servers": {"pipeline_parallel_size": gen_pp},
    }


def test_resolve_server_start_timeout():
    """900s for SM100 PP, 600s for SM100 non-PP, 300s otherwise; explicit wins.

    Budgets are written out as numbers so that a change to any constant fails here.
    """
    top_level_pp2 = {"pipeline_parallel_size": 2, "context_servers": {}, "generation_servers": {}}
    server_pp1_overrides = {
        "pipeline_parallel_size": 2,
        "context_servers": {"pipeline_parallel_size": 1},
        "generation_servers": {"pipeline_parallel_size": 1},
    }
    # (case, config, explicit budget, SM version, expected budget)
    cases = [
        ("ctx PP2 on SM100", _config(2, 1), None, 100, 900),
        ("gen PP2 on SM103", _config(1, 2), None, 103, 900),
        ("PP4 on SM107", _config(4, 4), None, 107, 900),
        ("PP4 on SM90", _config(4, 4), None, 90, 300),
        ("PP4 on SM120", _config(4, 4), None, 120, 300),
        ("no PP on SM100", _config(1, 1), None, 100, 600),
        ("no PP on SM103", _config(1, 1), None, 103, 600),
        ("no server sections on SM100", {}, None, 100, 600),
        ("no PP on SM90", _config(1, 1), None, 90, 300),
        ("top-level PP inherited", top_level_pp2, None, 100, 900),
        ("server PP1 overrides top-level", server_pp1_overrides, None, 100, 600),
        ("explicit below PP budget", _config(4, 4), 600, 100, 600),
        ("explicit above default", _config(1, 1), 1200, 100, 1200),
    ]
    failures = [
        f"{case}: got {actual}s, expected {expected}s"
        for case, config, explicit, sm_version, expected in cases
        if (actual := resolve_server_start_timeout(config, explicit, sm_version)) != expected
    ]
    assert not failures, "\n".join(failures)


def _healthy_session(peer_url: str) -> MagicMock:
    session = MagicMock()
    session.__enter__.return_value = session
    session.get.return_value.status_code = 200
    session.post.return_value.status_code = 200
    session.post.return_value.json.return_value = {"members": [{"peerURLs": [peer_url]}]}
    return session


def test_start_etcd_rejects_foreign_health_endpoint(monkeypatch) -> None:
    """A healthy foreign member must not complete this attempt's readiness check."""
    foreign_session = _healthy_session("http://127.0.0.1:2380")
    owned_session = _healthy_session("http://127.0.0.1:103")
    sessions = iter([foreign_session, owned_session])
    first_process = MagicMock()
    # Without peer validation, the second poll accepts the foreign member.
    first_process.poll.side_effect = [None, None, 1]
    first_process.returncode = 1
    owned_process = MagicMock()
    owned_process.poll.return_value = None
    owned_process.returncode = None
    stop = MagicMock()

    monkeypatch.setattr(disagg_test_utils.requests, "Session", lambda: next(sessions))
    monkeypatch.setattr(
        disagg_test_utils.subprocess, "Popen", MagicMock(side_effect=[first_process, owned_process])
    )
    monkeypatch.setattr(
        disagg_test_utils, "get_free_port", MagicMock(side_effect=[100, 101, 102, 103])
    )
    monkeypatch.setattr(disagg_test_utils, "_stop_etcd", stop)

    process, uri, _ = _start_etcd("/unused")

    assert process is owned_process
    assert uri == "etcd://127.0.0.1:102"
    stop.assert_called_once()
    assert stop.call_args.args[0] is first_process
    assert foreign_session.post.call_count == 2
    owned_session.post.assert_called_once()


def test_terminate_kills_process_group(tmp_path) -> None:
    """terminate() must reap child processes spawned inside a worker session."""
    child_pid_file = tmp_path / "child.pid"
    launcher = (
        "import pathlib, subprocess, sys, time; "
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid)); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", launcher], start_new_session=True)
    wrapper = ProcessWrapper(proc)
    try:
        deadline = time.monotonic() + 5.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.exists(), "launcher did not spawn child process in time"
        child_pid = int(child_pid_file.read_text().strip())

        terminate(wrapper)
        assert wrapper.process is None

        # Wait briefly for kernel process reaping after SIGKILL to process group.
        reap_deadline = time.monotonic() + 5.0
        child_alive = True
        while time.monotonic() < reap_deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                child_alive = False
                break
            time.sleep(0.05)
        assert not child_alive, f"grandchild pid {child_pid} survived terminate()"
    finally:
        if wrapper.process is not None:
            terminate(wrapper)
