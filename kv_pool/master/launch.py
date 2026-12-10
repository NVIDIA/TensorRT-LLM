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
"""One master per deployment, started by whichever server comes first.

Every rank calls `ensure_master(address_file)`. The file is on storage all nodes see.

- The caller that creates the claim file next to it (an exclusive create, which only one process can win) starts the
  master as a child process. The master writes its `host:port` into a temporary file and renames it into place.
- Everyone else waits for the address file, reads it and connects.
- A leftover address that nobody answers is removed and the claim starts again.

The master reads its settings (`TRTLLM_KV_POOL_GPU_ROOM`, `TRTLLM_KV_POOL_HOST_FREE`, see `kv_pool.master.server`)
from its environment, which is the environment of the rank that starts it plus `settings`.
"""

import json
import os
import socket
import stat
import subprocess
import sys
import time

_children = []


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd) as fh:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError(
                    "The KV pool rendezvous must be a private file owned by this user"
                )
            host, port, key = json.load(fh)
            return host, int(port), bytes.fromhex(key)
    except FileNotFoundError:
        return None


def _alive(addr, timeout=2.0):
    try:
        with socket.create_connection(addr[:2], timeout=timeout):
            return True
    except OSError:
        return False


def ensure_master(address_file, timeout=120.0, log=None, settings=None):
    """Return (host, port, authentication key) of the deployment's master, starting it if this caller is the first.

    `settings` are environment variables for a master this caller starts, on top of the caller's own environment.
    """
    env = None
    if settings:
        env = dict(os.environ)
        env.update({k: str(v) for k, v in settings.items() if v is not None and str(v) != ""})
    claim = address_file + ".claim"
    end = time.time() + timeout
    while time.time() < end:
        addr = _read(address_file)
        if addr is not None:
            if _alive(addr):
                return addr
            # an address nobody answers: left over from an earlier run, or the master is still coming up
            time.sleep(1.0)
            if _alive(addr):
                return addr
            for p in (address_file, claim):
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass
            continue
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            # somebody else is starting the master; a claim that never produces an address is stale
            try:
                if time.time() - os.stat(claim).st_mtime > 60.0:
                    os.unlink(claim)
            except FileNotFoundError:
                pass
            time.sleep(0.2)
            continue
        os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.close(fd)
        out = open(log, "ab") if log else subprocess.DEVNULL
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "kv_pool.master.server",
                "--host",
                "0.0.0.0",
                "--port",
                "0",
                "--address-file",
                address_file,
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        _children.append(child)
    raise TimeoutError(f"no KV pool master at {address_file} after {timeout} s")
