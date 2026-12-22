# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclusive ownership shared by graph runs and one-shot acceptance."""

import fcntl
import os
import stat
from pathlib import Path
from typing import TextIO

LOCK = ".orchestrator.lock"
NATIVE = ".native-accept"


def claim(workspace: Path) -> TextIO:
    """Hold the workspace flock until the returned handle closes. Never unlink it."""
    workspace.mkdir(exist_ok=True, parents=True)
    fd = os.open(workspace / LOCK, os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR | os.O_NONBLOCK, 0o600)
    handle = os.fdopen(fd, "r+")
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("workspace lock is not a private regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.truncate(0)
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        return handle
    except BaseException:
        handle.close()
        raise
