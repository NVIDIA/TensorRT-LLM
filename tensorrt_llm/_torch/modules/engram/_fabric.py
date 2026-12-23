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
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    ancestor_mode = getattr(os, "O_PATH", os.O_RDONLY)
    with contextlib.ExitStack() as stack:
        fd = os.open("/", flags | ancestor_mode)
        stack.callback(os.close, fd)
        for i, part in enumerate(path.parts[1:], 1):
            mode = os.O_RDONLY if i == len(path.parts) - 1 else ancestor_mode
            fd = os.open(part, flags | mode, dir_fd=fd)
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


def _remove(directory: str, name: str, publisher_pid: int) -> None:
    # A forked child inherits the finalizer, but the parent still serves this table.
    if os.getpid() != publisher_pid:
        return
    # Publishers never reuse names, even on the same node after a restart.
    with contextlib.suppress(OSError), _open_directory(directory) as fd:
        os.unlink(name, dir_fd=fd)


def table_share_key(path: Path, layer: int) -> str:
    """Include local file identity in POSIX names, even for paths containing colons."""
    info = path.stat()
    return f"{path}:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:layer{layer}"


def _portable_identity(share_key: str) -> tuple[int, int] | None:
    # Staging can change even the basename (a Hugging Face blob vs a named shard).
    parts = share_key.rsplit(":", 5)
    if len(parts) != 6 or not parts[-1].startswith("layer"):
        return None
    try:
        return int(parts[3]), int(parts[-1].removeprefix("layer"))
    except ValueError:
        return None


@dataclass(frozen=True)
class FabricShard:
    """Contiguous heads in the generation table that one context rank reads."""

    directory: str
    identity: str
    rank: int
    start: int
    end: int
    layer: int

    @classmethod
    def from_share_key(
        cls, directory: str, share_key: str, layout: str, rank: int, start: int, end: int
    ) -> "FabricShard | None":
        """Find candidates by geometry. Only a full byte comparison authorizes use."""
        identity = _portable_identity(share_key)
        if identity is None:
            return None
        size, layer = identity
        return cls(directory, f"{size} {layout}", rank, start, end, layer)

    def node_share_name(self, share_key: str, replica: int) -> str:
        """Keep the full local checkpoint identity for same-node POSIX sharing."""
        prefix = f"{os.getuid()} {share_key} {self.directory}".encode()
        return "trtllm-engram-" + hashlib.sha256(prefix + self._key(replica)).hexdigest()

    def _key(self, replica: int) -> bytes:
        spec = f"v1 {self.identity} {self.rank} {self.start} {self.end} {self.layer} {replica}"
        return hashlib.sha256(spec.encode()).digest()

    def publish(self, host: HostNumaMem, replica: int) -> None:
        """Publish only a complete table. The allocation owns the descriptor file."""
        key = self._key(replica)
        name = f"{key.hex()}.{secrets.token_hex(16)}.fabric"
        record = _RECORD.pack(key, host.size, host.granularity, host.export_fabric())
        with _open_directory(self.directory) as fd:
            tmp = f".{name}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            out = os.open(tmp, flags, 0o600, dir_fd=fd)
            try:
                try:
                    if os.write(out, record) != len(record):
                        raise OSError("Incomplete Engram handle write")
                    os.fsync(out)
                    _check_file(os.fstat(out))
                finally:
                    os.close(out)
                os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp, dir_fd=fd)
        weakref.finalize(host, _remove, self.directory, name, os.getpid())

    @staticmethod
    def _read(fd: int, name: str, key: bytes, nbytes: int) -> tuple[bytes, int, int]:
        source = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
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
        """Try each published record once, including replacements up to the deadline."""
        reader = socket.gethostname().encode()
        keys = {self._key(i).hex(): i for i in range(replicas)}
        tried: set[str] = set()
        deadline = time.monotonic() + timeout_s
        while True:
            # Take a final snapshot even if a previous import used the remaining time.
            last_poll = time.monotonic() >= deadline
            # Reopen for NFS close-to-open revalidation. A held descriptor can give a stale listing.
            with _open_directory(self.directory) as fd:
                names = [
                    name
                    for name in os.listdir(fd)
                    if name.endswith(".fabric")
                    and name not in tried
                    and name.partition(".")[0] in keys
                ]
                names.sort(key=lambda name: hashlib.sha256(reader + os.fsencode(name)).digest())
                for name in names:
                    key = name.partition(".")[0]
                    try:
                        descriptor = self._read(fd, name, bytes.fromhex(key), nbytes)
                    except FileNotFoundError:
                        continue
                    except (OSError, ValueError) as error:
                        logger.warning(
                            f"Engram layer {self.layer} shard {self.rank}: invalid replica "
                            f"{keys[key]} in {self.directory} ({error})"
                        )
                    else:
                        yield descriptor
                    # A restarted owner can publish a new name for the same replica.
                    tried.add(name)
            if last_poll:
                found = {name.partition(".")[0] for name in tried}
                missing = sorted(i for key, i in keys.items() if key not in found)
                if missing:
                    raise TimeoutError(
                        f"Missing Engram replicas {missing} in {self.directory} after {timeout_s}s"
                    )
                return
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(0.25, remaining))
