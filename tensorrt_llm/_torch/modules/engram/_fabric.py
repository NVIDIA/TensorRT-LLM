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
"""Exchange CUDA fabric handles in a private, per-launch directory."""

import contextlib
import fcntl
import hashlib
import os
import secrets
import socket
import stat
import struct
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tensorrt_llm.logger import logger

from ._host_memory import HostNumaMem, round_up

# Shard identity, allocation size, alignment and CUmemFabricHandle.
_RECORD = struct.Struct("!32sQQ64s")


@contextlib.contextmanager
def _open_directory(directory: str) -> Iterator[int]:
    """Pin the final directory and reject symbolic links in every component."""
    path = Path(directory)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Engram requires an absolute directory without '..'")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    with contextlib.ExitStack() as stack:
        fd = os.open("/", flags)
        stack.callback(os.close, fd)
        for part in path.parts[1:]:
            fd = os.open(part, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Engram requires a private directory owned by this user")
        yield fd


def _check_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_nlink != 1
    ):
        raise PermissionError("Unsafe Engram handle file")


def _lock_directory(fd: int) -> None:
    """Serialize replacement and conditional removal until the caller closes fd."""
    deadline = time.monotonic() + 5
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Engram handle directory is busy") from None
            time.sleep(0.01)


def _remove(directory: str, name: str, published: os.stat_result) -> None:
    # A restarted worker can replace the file before this mapping goes away.
    with contextlib.suppress(OSError), _open_directory(directory) as fd:
        _lock_directory(fd)
        if os.path.samestat(published, os.stat(name, dir_fd=fd, follow_symlinks=False)):
            os.unlink(name, dir_fd=fd)


@dataclass(frozen=True)
class FabricShard:
    """Contiguous heads in the generation table that one context rank reads."""

    directory: str
    identity: str
    rank: int
    start: int
    end: int
    layer: int

    def node_share_name(self, checkpoint: str, replica: int) -> str:
        """Keep the full local checkpoint identity for same-node POSIX sharing."""
        prefix = f"{os.getuid()} {checkpoint} {self.directory}".encode()
        return "trtllm-engram-" + hashlib.sha256(prefix + self._key(replica)).hexdigest()

    def _key(self, replica: int) -> bytes:
        spec = f"v1 {self.identity} {self.rank} {self.start} {self.end} {self.layer} {replica}"
        return hashlib.sha256(spec.encode()).digest()

    def publish(self, host: HostNumaMem, replica: int) -> None:
        """Publish only a complete table. The allocation owns the descriptor file."""
        key = self._key(replica)
        name = key.hex() + ".fabric"
        record = _RECORD.pack(key, host.size, host.granularity, host.export_fabric())
        with _open_directory(self.directory) as fd:
            tmp = f".{name}.{secrets.token_hex(16)}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            out = os.open(tmp, flags, 0o600, dir_fd=fd)
            try:
                try:
                    if os.write(out, record) != len(record):
                        raise OSError("Incomplete Engram handle write")
                    os.fsync(out)
                    info = os.fstat(out)
                    _check_file(info)
                finally:
                    os.close(out)
                _lock_directory(fd)
                with contextlib.suppress(FileNotFoundError):
                    _check_file(os.stat(name, dir_fd=fd, follow_symlinks=False))
                os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp, dir_fd=fd)
        weakref.finalize(host, _remove, self.directory, name, info)

    @staticmethod
    def _read(fd: int, key: bytes, nbytes: int) -> tuple[bytes, int, int]:
        source = os.open(
            key.hex() + ".fabric", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
        )
        try:
            _check_file(os.fstat(source))
            data = os.read(source, _RECORD.size + 1)
        finally:
            os.close(source)
        if len(data) != _RECORD.size:
            raise ValueError("Invalid Engram handle length")
        identity, size, alignment, handle = _RECORD.unpack(data)
        if (
            identity != key
            or not 0 < alignment <= 1 << 30
            or alignment & (alignment - 1)
            or size != round_up(nbytes, alignment)
        ):
            raise ValueError("Invalid Engram shard or allocation geometry")
        return handle, size, alignment

    def candidates(
        self, nbytes: int, replicas: int, timeout_s: float
    ) -> Iterator[tuple[bytes, int, int]]:
        """Try each published replica once. Only missing replicas need more polling."""
        first = int.from_bytes(hashlib.sha256(socket.gethostname().encode()).digest()[:4], "big")
        pending = [self._key((first + i) % replicas) for i in range(replicas)]
        deadline = time.monotonic() + timeout_s
        with _open_directory(self.directory) as fd:
            while pending:
                missing = []
                for key in pending:
                    try:
                        descriptor = self._read(fd, key, nbytes)
                    except FileNotFoundError:
                        missing.append(key)
                    except (OSError, ValueError) as error:
                        if replicas == 1:
                            raise
                        logger.warning(f"Engram: skipping invalid fabric replica ({error})")
                    else:
                        yield descriptor
                pending = missing
                if pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("No usable Engram fabric handle before the deadline")
                    time.sleep(min(0.25, remaining))
