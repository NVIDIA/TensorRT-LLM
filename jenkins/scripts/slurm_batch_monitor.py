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

"""Poll one Slurm frontend from the dispatcher. Jenkins owns frontend rotation and the stage timeout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POLL_SECONDS = 60
NO_LOG_SECONDS = 7200
# The Groovy caller distinguishes a lost transport from remote command, auth and data failures.
DISCONNECTED = 75
HEADER = re.compile(
    rb"SLURM_POLL (ACTIVE|SETTLING|UNKNOWN|UNAVAILABLE|FINAL|FINAL_LAG|LAG) ([A-Z_]+) (\d+) (\d+) (\d+) (\d+)\n"
)


def read_header(stream):
    # Some login shells emit a banner before starting the command.
    for _ in range(32):
        line = stream.readline(4096)
        if not line:
            break
        match = HEADER.fullmatch(line)
        if match:
            mode, state, *numbers = match.groups()
            return mode.decode(), state.decode(), *(int(value) for value in numbers)
    raise ValueError("Missing or malformed Slurm poll header")


def poll(command, env, cursor, spool, idle, ssh_log):
    request = " ".join(str(cursor[k]) for k in ("inode", "offset", "size"))
    request += (
        f" {int(idle)} {cursor['unknown']} {cursor['settling']} {cursor['generation']}"
        f" {cursor['anchor']} {int(cursor['ever_active'])}\n"
    )
    # Spool unacknowledged bytes on disk. A connection can drop after the SSH server
    # has sent a perfectly valid header and part of the log payload.
    if ssh_log is not None:
        ssh_log.write_text("")
    with tempfile.TemporaryFile() as diagnostics:
        child = subprocess.run(
            command, input=request.encode(), stdout=spool, stderr=diagnostics, env=env
        )
        if child.returncode:
            diagnostics.seek(0)
            shutil.copyfileobj(diagnostics, sys.stderr.buffer)
            if child.returncode == 255 and ssh_log is not None:
                # -E contains only OpenSSH diagnostics, unlike remote stderr or test output.
                diagnostic = ssh_log.read_text(errors="replace")[-8192:]
                denied = any(
                    term in diagnostic.lower()
                    for term in (
                        "permission denied",
                        "authentication failed",
                        "host key verification failed",
                        "remote host identification has changed",
                        "no matching host key",
                        "bad configuration",
                    )
                )
                transport = any(
                    term in diagnostic.lower()
                    for term in (
                        "connection closed",
                        "closed by remote host",
                        "connection reset",
                        "broken pipe",
                        "connection timed out",
                        "connection refused",
                        "timeout, server",
                        "no route to host",
                        "network is unreachable",
                        "could not resolve",
                        "name resolution",
                        "kex_exchange_identification",
                        "mux_client_read_packet",
                        "exit status -1",
                    )
                )
                if transport and not denied:
                    print(
                        "[SLURM-POLL] SSH disconnected; retaining the previous cursor",
                        file=sys.stderr,
                    )
                    return DISCONNECTED
            print(f"[SLURM-POLL] Poll failed (exit {child.returncode})", file=sys.stderr)
            return 1
    spool.seek(0)
    return 0


def monitor(
    cursor_path, command, env, *, ssh_log=None, sleep=time.sleep, now=time.time, output=None
):
    if output is None:
        output = sys.stdout.buffer
    cursor = dict(
        inode=0,
        generation=0,
        offset=0,
        size=0,
        anchor="-",
        running=False,
        ever_active=False,
        growth=0,
        sampled=0,
        unknown=0,
        settling=0,
    )
    if cursor_path.exists():
        cursor.update(json.loads(cursor_path.read_text()))
    final_lag_since = None
    while True:
        started = now()
        recent = 0 <= started - cursor["sampled"] <= 2 * POLL_SECONDS
        idle = cursor["running"] and recent and started - cursor["growth"] >= NO_LOG_SECONDS
        with tempfile.TemporaryFile(dir=cursor_path.parent) as spool:
            rc = poll(command, env, cursor, spool, idle, ssh_log)
            if rc:
                return rc
            mode, state, inode, start, size, generation = read_header(spool)
            payload = spool.tell()
            count = os.fstat(spool.fileno()).st_size - payload
            if mode in ("LAG", "FINAL_LAG") or count != size - start:
                # No cursor advance on a stale frontend view or a concurrent log truncation.
                if mode in ("FINAL", "FINAL_LAG"):
                    if final_lag_since is None:
                        final_lag_since = started
                    if started - final_lag_since >= 120:
                        raise ValueError(
                            "Terminal Slurm log still disagrees with the acknowledged cursor"
                        )
                    sleep(10)
                else:
                    final_lag_since = None
                    sleep(POLL_SECONDS)
                continue
            final_lag_since = None
            if start not in (0, cursor["offset"]):
                raise ValueError("Slurm log range does not match the requested cursor")
            if count:
                overlap = bytes.fromhex(cursor.get("tail", "")) if start else b""
                spool.seek(payload + max(0, count - 64))
                tail = (overlap + spool.read())[-64:]
                spool.seek(payload)
                shutil.copyfileobj(spool, output)
                output.flush()
                cursor.update(anchor=hashlib.sha256(tail).hexdigest(), tail=tail.hex())
            elif not size:
                cursor.update(anchor="-", tail="")
        if (
            not recent
            or not cursor["running"]
            or state != "RUNNING"
            or (inode, size, generation) != (cursor["inode"], cursor["size"], cursor["generation"])
        ):
            cursor["growth"] = started
        cursor.update(
            inode=inode,
            offset=size,
            size=size,
            generation=generation,
            sampled=started,
            ever_active=cursor["ever_active"] or mode == "ACTIVE",
            running=(mode == "ACTIVE" and state == "RUNNING"),
            unknown=cursor["unknown"] + 1 if mode == "UNKNOWN" else 0,
            settling=cursor["settling"] + 1 if mode == "SETTLING" else 0,
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=cursor_path.parent, delete=False) as tmp:
            json.dump(cursor, tmp)
        os.replace(tmp.name, cursor_path)
        print(f"[SLURM-POLL] {state} {mode}, log offset {size}", file=sys.stderr, flush=True)
        if mode == "FINAL":
            return 0
        interval = 10 if mode == "SETTLING" else POLL_SECONDS
        sleep(max(0, started + interval - now()))


def main():
    script, cursor = sys.argv[1:]
    env = os.environ.copy()
    # Honor the frontend's OpenSSH config, including the shared ControlMaster.
    cmd = [
        "ssh",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
    ]
    cmd += shlex.split(env["POLL_SSH_OPTIONS"])
    if env["POLL_KEY"]:
        cmd += ["-i", env["POLL_KEY"]]
    else:
        cmd = ["sshpass", "-e", *cmd]
        env["SSHPASS"] = env["PASSWORD"]
    with tempfile.NamedTemporaryFile(dir=Path(cursor).parent) as ssh_log:
        # Debug1 distinguishes a lost channel (Exit status -1) from a remote program
        # that actually exited 255. The private client log is never added to the CI log.
        cmd += [
            "-v",
            "-E",
            ssh_log.name,
            "-p",
            env["POLL_PORT"],
            "-l",
            env["POLL_USER"],
            env["POLL_HOST"],
            shlex.quote(script),
        ]
        return monitor(Path(cursor), cmd, env, ssh_log=Path(ssh_log.name))


if __name__ == "__main__":
    sys.exit(main())
