# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private build directory for generated kernel sources and extensions, and the loader of the generated modules.

The build directories are `<root>/<name>-<uid>/...`. The root is `FLASHINFER_WORKSPACE_BASE` when no other user can
change that directory or a directory above it. The builds then stay with the FlashInfer JIT builds, and a cache of
that workspace keeps them. Else the root is the temporary directory.

Every level below the root must be a real directory that this user owns and that its group and others cannot write
to. Then no other user can plant a module or library that this process loads.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType

__all__ = [
    "UnsafeBuildDirectoryError",
    "load_private_module",
    "private_directory",
    "write_private_file",
]

_LOAD_LOCK = threading.RLock()
_WORKSPACE_ENV = "FLASHINFER_WORKSPACE_BASE"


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


def _trusted_root(path: Path) -> Path | None:
    """`path` resolved when no other user can change it or a directory above it, else None.

    A directory is safe when root or this user owns it and its group and others cannot write to it. A sticky
    directory that root or this user owns, such as `/tmp`, is also safe.
    """
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    for directory in (resolved, *resolved.parents):
        try:
            info = os.lstat(directory)
        except OSError:
            return None
        if not stat.S_ISDIR(info.st_mode) or info.st_uid not in (0, os.getuid()):
            return None
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH) and not info.st_mode & stat.S_ISVTX:
            return None
    return resolved


def _root() -> Path:
    """The directory of the private build directories (see the module docstring)."""
    workspace = os.environ.get(_WORKSPACE_ENV)
    if workspace:
        path = Path(workspace)
        try:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            pass
        trusted = _trusted_root(path)
        if trusted is not None:
            return trusted
    return Path(tempfile.gettempdir())


def private_directory(name: str, *parts: str) -> Path:
    """`<root>/<name>-<uid>/<parts...>`, each level created with mode 0700 and checked."""
    path = _checked(_root() / f"{name}-{os.getuid()}")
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


def load_private_module(name: str, path: Path) -> ModuleType:
    """Import the file at `path` as module `name`, once per process.

    Concurrent first calls wait for one import, so no caller sees a module whose body has not finished. A failed
    import leaves no entry in `sys.modules`, so the next call imports again.
    """
    with _LOAD_LOCK:
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
    return module
