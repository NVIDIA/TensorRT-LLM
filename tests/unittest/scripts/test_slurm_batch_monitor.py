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

import importlib.util
import io
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
SCRIPT = Path(__file__).resolve().parents[3] / "jenkins/scripts/slurm_batch_monitor.py"
spec = importlib.util.spec_from_file_location("slurm_batch_monitor", SCRIPT)
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


def test_reattach_discards_partial_ssh_response_and_resumes_at_byte_offset(tmp_path, monkeypatch):
    original = b"first\n\xf0\x9f"
    rest = b"\x8e\xaf\x00end\n"
    offsets = []
    replies = iter(
        [
            (0, "ACTIVE RUNNING", 0, len(original), original),
            (75, "ACTIVE RUNNING", len(original), len(original + rest), rest[:3]),
            (0, "FINAL COMPLETED", len(original), len(original + rest), rest),
        ]
    )

    def poll(command, env, cursor, spool, idle, ssh_log):
        offsets.append(cursor["offset"])
        rc, state, start, size, payload = next(replies)
        spool.write(f"SLURM_POLL {state} 123 {start} {size} 0\n".encode() + payload)
        spool.seek(0)
        return rc

    monkeypatch.setattr(monitor, "poll", poll)
    path = tmp_path / "cursor"
    out = io.BytesIO()
    for expected in (75, 0):
        assert monitor.monitor(path, [], {}, sleep=lambda _: None, output=out) == expected
    assert offsets == [0, len(original), len(original)]
    assert out.getvalue() == original + rest
    assert json.loads(path.read_text())["offset"] == len(original + rest)


def test_watchdog_counts_continuous_running_observations(tmp_path, monkeypatch):
    now = [0]
    idle_checks = []
    times = [0, 60, 7200, 7260, *range(7320, 14461, 60), 14520]

    def poll(command, env, cursor, spool, idle, ssh_log):
        idle_checks.append((now[0], idle))
        mode = "FINAL COMPLETED" if now[0] == times[-1] else "ACTIVE RUNNING"
        spool.write(f"SLURM_POLL {mode} 123 0 0 0\n".encode())
        spool.seek(0)
        return 0

    it = iter(times[1:])
    monkeypatch.setattr(monitor, "poll", poll)
    assert (
        monitor.monitor(
            tmp_path / "cursor",
            [],
            {},
            sleep=lambda _: now.__setitem__(0, next(it)),
            now=lambda: now[0],
            output=io.BytesIO(),
        )
        == 0
    )
    # A monitoring gap gives the reattached allocation a fresh observation window.
    assert [at for at, idle in idle_checks if idle] == [14400, 14460, 14520]


@pytest.mark.parametrize(
    ("diagnostic", "rc"),
    [
        ("Connection reset by peer", 75),
        ("Permission denied (publickey). Connection closed", 1),
        ("Host key verification failed.", 1),
        ("", 1),
    ],
)
def test_only_client_transport_errors_rotate_frontend(tmp_path, monkeypatch, diagnostic, rc):
    log = tmp_path / "ssh-log"

    def run(cmd, *, input, stdout, stderr, env):
        log.write_text(diagnostic)
        stderr.write(b"Connection closed by remote host\n")
        return monitor.subprocess.CompletedProcess(cmd, 255)

    monkeypatch.setattr(monitor.subprocess, "run", run)
    assert monitor.monitor(tmp_path / "cursor", [], {}, ssh_log=log) == rc


@pytest.mark.parametrize("key", ["", "/private/key"])
def test_watch_uses_frontend_credentials_and_openssh_config(tmp_path, monkeypatch, key):
    for k, v in {
        "POLL_HOST": "frontend",
        "POLL_PORT": "2200",
        "POLL_USER": "ci",
        "POLL_KEY": key,
        "POLL_SSH_OPTIONS": "-o BatchMode=no",
        "PASSWORD": "fixture-password",
    }.items():
        monkeypatch.setenv(k, v)
    cursor = tmp_path / "poll-123.json"
    monkeypatch.setattr(monitor.sys, "argv", ["monitor", "/workspace/poll.sh", str(cursor)])
    client_logs = []

    def watch(path, cmd, env, *, ssh_log):
        assert path == cursor and ssh_log.exists()
        assert cmd[-2:] == ["frontend", "/workspace/poll.sh"]
        assert cmd[cmd.index("-p") + 1] == "2200"
        assert cmd[cmd.index("-l") + 1] == "ci"
        assert "fixture-password" not in cmd and "-F" not in cmd
        if key:
            assert cmd[0] == "ssh" and cmd[cmd.index("-i") + 1] == key
        else:
            assert cmd[:3] == ["sshpass", "-e", "ssh"] and env["SSHPASS"] == "fixture-password"
        client_logs.append(ssh_log)
        return 0

    monkeypatch.setattr(monitor, "monitor", watch)
    assert monitor.main() == 0
    assert not client_logs[0].exists()


def test_missing_terminal_log_fails_without_replaying_acknowledged_bytes(tmp_path, monkeypatch):
    now = [1000]
    out = io.BytesIO()

    def poll(command, env, cursor, spool, idle, ssh_log):
        if cursor["offset"] == 0:
            spool.write(b"SLURM_POLL ACTIVE RUNNING 44 0 3 0\nabc")
        else:
            spool.write(b"SLURM_POLL FINAL_LAG COMPLETED 44 3 0 0\n")
        spool.seek(0)
        return 0

    def advance(seconds):
        now[0] += seconds

    monkeypatch.setattr(monitor, "poll", poll)
    with pytest.raises(ValueError, match="Terminal Slurm log"):
        monitor.monitor(tmp_path / "cursor", [], {}, sleep=advance, now=lambda: now[0], output=out)
    assert out.getvalue() == b"abc"
