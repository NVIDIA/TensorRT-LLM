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
"""Supervise every local descendant of a foreground worker, including detached MPI ranks."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    receipt = int(sys.argv[1])
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux reparents orphaned descendants to this per-worker process.
    if libc.prctl(36, 1, 0, 0, 0) == -1:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        os.write(receipt, b"exited")
        raise OSError(error, "Cannot establish local worker process ownership")
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    # Popen closes the receipt fd in the worker. Only the reaper can issue the acknowledgement.
    try:
        child = subprocess.Popen(sys.argv[2:])
    except OSError:
        os.write(receipt, b"exited")
        raise
    result = 1
    deadline = None
    children = Path("/proc/thread-self/children")
    signalled = set()
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == child.pid:
            result = child.returncode = os.waitstatus_to_exitcode(status)
            stopping = True
        if pid:
            continue
        if stopping:
            if deadline is None:
                deadline = time.monotonic() + 5
            sig = signal.SIGTERM if time.monotonic() < deadline else signal.SIGKILL
            for child_id in children.read_text().split():
                if sig == signal.SIGTERM and child_id in signalled:
                    continue
                signalled.add(child_id)
                try:
                    os.kill(int(child_id), sig)
                except ProcessLookupError:
                    pass
        time.sleep(0.1)
    os.write(receipt, b"exited")
    return result if result >= 0 else 128 - result


if __name__ == "__main__":
    sys.exit(main())
