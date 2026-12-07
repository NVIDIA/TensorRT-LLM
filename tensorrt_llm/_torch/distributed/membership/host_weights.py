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
"""Names of the EPLB host weights that a Wide-EP deployment keeps in /dev/shm, and their locks.

A node supervisor holds a shared lock on its node's lock file while it runs. A supervisor killed
with SIGKILL cannot unlink its node's host weights and pause words, so the next supervisor of the
same user that starts on the host unlinks those of every lock file that no process holds.
"""

import contextlib
import fcntl
import os
from collections.abc import Iterable

from .pause_word import PAUSE_WORD_PREFIX
from .signed_store import shared_secret_digest

_SHM_DIR = "/dev/shm"  # nosec B108 - the POSIX shared-memory directory, not a temporary file
HOST_WEIGHTS_LOCK_SUFFIX = ".lock"


def host_weights_prefix() -> str:
    """Return the /dev/shm name prefix that every deployment's EPLB host weights share."""
    return f"{os.environ.get('TRTLLM_EPLB_SHM_NAME', 'moe_shared')}_"


def host_weights_name(node: int) -> str:
    """Return the /dev/shm base name of this deployment's EPLB host weights on ``node``.

    The node index keeps the segments of a node supervisor started on another node's host apart
    from that node's own.
    """
    digest = shared_secret_digest(b"eplb host weights")[:16]
    return f"{host_weights_prefix()}{digest}_node{node}"


def _lock_path(node: int) -> str:
    return os.path.join(_SHM_DIR, f"{host_weights_name(node)}{HOST_WEIGHTS_LOCK_SUFFIX}")


def hold_host_weights(node: int, pause_word_paths: Iterable[str]) -> int:
    """Take a shared lock on the lock file of ``node``'s host weights, and return its descriptor.

    The lock file lists the node's pause words, whose names do not hold the node. Every supervisor
    of the node holds the lock, also one that the authority refuses while the node's supervisor
    runs, and a rejoining one whose predecessor may still run. The lock waits while
    :func:`reclaim_unheld_host_weights` unlinks the file, and is then taken on a new one.
    """
    path = _lock_path(node)
    listed = "".join(f"{os.path.basename(word)}\n" for word in pause_word_paths).encode()
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            try:
                held = os.stat(path, follow_symlinks=False).st_ino == os.fstat(fd).st_ino
            except FileNotFoundError:
                held = False
            if held:
                os.ftruncate(fd, len(listed))
                os.pwrite(fd, listed, 0)
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)


def release_host_weights(fd: int, node: int, pause_word_paths: Iterable[str]) -> None:
    """Release the lock from :func:`hold_host_weights`, and unlink its file if nothing is left.

    The file stays while another supervisor of the node holds it, and while any of the node's host
    weights or pause words exist, so that a later supervisor unlinks those.
    """
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return
    try:
        prefix = f"{host_weights_name(node)}_"
        left = any(name.startswith(prefix) for name in os.listdir(_SHM_DIR)) or any(
            os.path.lexists(word) for word in pause_word_paths
        )
        if not left:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(_lock_path(node))
    finally:
        os.close(fd)


def reclaim_unheld_host_weights() -> int:
    """Unlink the host weights and pause words of the lock files that no process holds.

    Only this user's lock files count. Returns the number of entries unlinked, the lock files
    aside.
    """
    prefix = host_weights_prefix()
    unlinked = 0
    for name in os.listdir(_SHM_DIR):
        if not (name.startswith(prefix) and name.endswith(HOST_WEIGHTS_LOCK_SUFFIX)):
            continue
        path = os.path.join(_SHM_DIR, name)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:  # Unlinked after the listing, a link, or another user's file.
            continue
        try:
            held = os.fstat(fd)
            if held.st_uid != os.getuid():
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if os.stat(path, follow_symlinks=False).st_ino != held.st_ino:
                    continue
            except (BlockingIOError, FileNotFoundError):  # Held, or unlinked by another sweep.
                continue
            pause_words = [
                word
                for word in os.pread(fd, held.st_size, 0).decode(errors="replace").split()
                if word.startswith(PAUSE_WORD_PREFIX) and "/" not in word
            ]
            stem = f"{name.removesuffix(HOST_WEIGHTS_LOCK_SUFFIX)}_"
            segments = [entry for entry in os.listdir(_SHM_DIR) if entry.startswith(stem)]
            for entry in [*segments, *pause_words]:
                # Another user's entry of the same name, or a name with a NUL byte, stays.
                with contextlib.suppress(OSError, ValueError):
                    os.unlink(os.path.join(_SHM_DIR, entry))
                    unlinked += 1
            with contextlib.suppress(OSError):
                os.unlink(path)
        finally:
            os.close(fd)
    return unlinked
