# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private build-directory helper for Kimi K3.1 TVM-FFI inline CUDA builds."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import Iterable

from tensorrt_llm._jit_share import _private_dir


def _trusted_resolved_dir(path: Path) -> Path | None:
    """Return canonical ``resolved`` path when ``path`` is a trusted host for a private per-UID dir.

    Follows the same parent rule as ``tensorrt_llm._jit_share._wrapper_dirs`` (sticky directory such
    as ``/tmp`` owned by root or this user, or a directory owned by this user / root with no
    group/other write bits) and checks that every resolved ancestor is a real directory that no
    other non-root user can swap. Returning the validated canonical Path avoids re-resolving an
    untrusted symlink path between validation and directory creation.
    """
    uid = os.getuid()
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    try:
        info = os.lstat(resolved)
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode):
        return None
    root_sticky_safe = bool(info.st_mode & stat.S_ISVTX) and info.st_uid in (0, uid)
    root_private_safe = info.st_uid in (0, uid) and not (info.st_mode & 0o022)
    if not (root_sticky_safe or root_private_safe):
        return None
    for ancestor in resolved.parents:
        try:
            st = os.lstat(ancestor)
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode):
            return None
        if st.st_uid not in (0, uid):
            return None
        if (st.st_mode & 0o022) and not (st.st_mode & stat.S_ISVTX):
            return None
    return resolved


def _deepest_existing_parent(path: Path) -> Path | None:
    cur = path
    while True:
        try:
            os.lstat(cur)
            return cur
        except FileNotFoundError:
            parent = cur.parent
            if parent == cur:
                return None
            cur = parent
        except OSError:
            return None


def _prepare_under(root: Path, name: str) -> Path | None:
    existing = _deepest_existing_parent(root)
    if existing is None:
        return None
    resolved_existing = _trusted_resolved_dir(existing)
    if resolved_existing is None:
        return None
    if existing != root:
        rel = root.relative_to(existing)
        target_root = resolved_existing / rel
        try:
            os.makedirs(target_root, mode=0o700, exist_ok=True)
        except OSError:
            return None
        resolved_root = _trusted_resolved_dir(target_root)
        if resolved_root is None:
            return None
    else:
        resolved_root = resolved_existing
    user_dir = resolved_root / f"tllm-tvm-ffi-{os.getuid()}"
    try:
        os.makedirs(user_dir, mode=0o700, exist_ok=True)
    except OSError:
        return None
    if not _private_dir(str(user_dir)):
        return None
    build_dir = user_dir / name
    try:
        os.makedirs(build_dir, mode=0o700, exist_ok=True)
    except OSError:
        return None
    if not _private_dir(str(build_dir)):
        return None
    return build_dir


def resolve_tvm_ffi_build_dir(name: str, candidate_roots: Iterable[str | None]) -> str:
    """Return a private ``<resolved_root>/tllm-tvm-ffi-<uid>/<name>`` directory or raise PermissionError.

    Never returns ``None`` so callers never fall back to TVM-FFI's default ``~/.cache/tvm-ffi``.
    """
    seen: set[str] = set()
    roots: list[str] = []
    for root in (
        *candidate_roots,
        tempfile.gettempdir(),
        "/tmp",  # nosec B108 - validated sticky root, private 0o700 per-UID subdir
    ):
        if not root:
            continue
        if root not in seen:
            seen.add(root)
            roots.append(root)
    for root in roots:
        prepared = _prepare_under(Path(root), name)
        if prepared is not None:
            return str(prepared)
    raise PermissionError(
        f"No private TVM-FFI build directory available for {name!r} under {roots!r}"
    )
