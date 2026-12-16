# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private build directory for generated kernel sources and extensions.

Every level of `<temp dir>/<name>-<uid>/...` must be a real directory owned by this user and not writable by group
or others, so no other user can plant a module or library that this process loads.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

__all__ = ["UnsafeBuildDirectoryError", "private_directory", "write_private_file"]


class UnsafeBuildDirectoryError(RuntimeError):
    """A build directory that another user could write to."""


def _checked(path: Path) -> Path:
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafeBuildDirectoryError(f"{path} is not a directory (a link or another file)")
    if info.st_uid != os.getuid():
        raise UnsafeBuildDirectoryError(
            f"{path} is owned by uid {info.st_uid}, not by this user ({os.getuid()})"
        )
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise UnsafeBuildDirectoryError(
            f"{path} is writable by its group or others (mode {stat.S_IMODE(info.st_mode):o})"
        )
    return path


def private_directory(name: str, *parts: str) -> Path:
    """`<temp dir>/<name>-<uid>/<parts...>`, each level created with mode 0700 and checked."""
    path = _checked(Path(tempfile.gettempdir()) / f"{name}-{os.getuid()}")
    for part in parts:
        path = _checked(path / part)
    return path


def write_private_file(path: Path, text: str) -> None:
    """Write `text` to `path` atomically, skipping the write if the file already holds it."""
    if path.is_file() and not path.is_symlink() and path.read_text(encoding="utf-8") == text:
        return
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
