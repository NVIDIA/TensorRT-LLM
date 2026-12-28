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

"""Registration lifetimes and progress requirements for remapped KV pools."""

from __future__ import annotations

import hmac
import os
import resource
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, wait

from tensorrt_llm.logger import logger

KV_TRANSPORT_REBUILD_TIMEOUT_S = 60.0
_FATAL_LOG_JOIN_TIMEOUT_S = 0.5

# Leave room for control and cleanup. Each concurrent registration needs
# a separate ZMQ context, its DEALER socket and transient transport FDs.
_FD_RESERVE = 64
_FDS_PER_PEER_RANK = 16


_KV_REFRESH = b"tensorrt_llm.native.refresh_kv.v2"


class PeerBindingRefresh:
    """Versioned KV registration on top of the two-frame v6 handshake.

    The sender holds its descriptor lock across validation, fencing and import.
    The version is a high-water mark, independent of native import success.
    The v2 proof and ACK require both peers to fence REQUEST_DATA by that version.
    """

    ACK = b"REGISTER_RANK_INFO_ACK"
    SHARED_PROGRESS = b"_SHARED_UCX"
    REFRESH_ACK = b"REGISTER_RANK_INFO_REFRESH_ACK_V2"

    def __init__(self) -> None:
        self._latest: dict[str, tuple[int, bytes]] = {}

    def accepts(self, peer: str, version: int, descriptor: bytes) -> bool:
        previous = self._latest.get(peer)
        return previous is None or version > previous[0] or previous == (version, descriptor)

    def matches_publication(self, peer: str, version: int) -> bool:
        """A destination belongs to the exact binding its receiver published."""
        previous = self._latest.get(peer)
        return type(version) is int and version == (previous[0] if previous else 0)

    def record(self, peer: str, version: int, descriptor: bytes) -> None:
        # A failed import must still fence stale requests and allow an exact retry.
        self._latest[peer] = (version, descriptor)

    @classmethod
    def ack(cls, version: int) -> bytes:
        return cls.REFRESH_ACK if version else cls.ACK

    @staticmethod
    def proof(key: bytes | None, endpoint: str, registration: bytes, version: int) -> bytes:
        """Bind the KV version to the destination and exact registration."""
        sequence = version.to_bytes(8, "big")
        if key is None:
            return sequence + _KV_REFRESH
        return sequence + hmac.digest(
            key, _KV_REFRESH + sequence + endpoint.encode() + b"\0" + registration, "sha256"
        )

    @classmethod
    def verify(cls, message: list[bytes], key: bytes | None, endpoint: str) -> int | None:
        if len(message) != 3:
            return None
        version = int.from_bytes(message[2][:8], "big")
        if not version or not hmac.compare_digest(
            message[2], cls.proof(key, endpoint, message[1], version)
        ):
            return None
        return version


def kv_probe_capacity(requested: int) -> int:
    """Leave the control reserve intact across all groups in a probe batch."""
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit == resource.RLIM_INFINITY:
        return requested
    try:
        free = limit - len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0
    return max(0, min(requested, (free - _FD_RESERVE) // _FDS_PER_PEER_RANK))


def kv_refresh_fd_error(peer_ranks: int = 0) -> str | None:
    """Check process-wide headroom before a KV remap or connection refresh."""
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit == resource.RLIM_INFINITY:
        return None
    try:
        # Includes the directory FD itself, so the estimate is conservative.
        used = len(os.listdir("/proc/self/fd"))
    except OSError as error:
        return f"Cannot check file descriptors for KV remap: {error}"
    required = _FD_RESERVE + peer_ranks * _FDS_PER_PEER_RANK
    if limit - used < required:
        return (
            f"Insufficient file descriptors for KV remap ({used} open, soft limit "
            f"{limit}, need {required} free). Drain and restart the worker or raise RLIMIT_NOFILE."
        )
    return None


def register_with_deadline(
    register_pools: Callable[[], None], device_id: int, *, deadline: float | None
) -> None:
    """Bound native re-registration without letting a timed-out owner unmap live pools."""
    import torch

    started = time.monotonic()
    source = "wake deadline (defaults to kv_transfer_timeout_ms)"
    if deadline is None:
        deadline = started + KV_TRANSPORT_REBUILD_TIMEOUT_S
        source = "KV_TRANSPORT_REBUILD_TIMEOUT_S"
    elif started >= deadline:
        raise TimeoutError("Standby wake deadline expired before transport registration")
    result: Future[None] = Future()
    finished_at = None

    def register() -> None:
        nonlocal finished_at
        try:
            # CUDA device selection is thread-local.
            torch.cuda.set_device(device_id)
            register_pools()
        except BaseException as error:
            finished_at = time.monotonic()
            result.set_exception(error)
        else:
            finished_at = time.monotonic()
            result.set_result(None)

    threading.Thread(target=register, daemon=True, name="kv-transport-register").start()
    wait((result,), timeout=max(0.0, deadline - time.monotonic()))
    if finished_at is None or finished_at >= deadline:
        # Native registration cannot be cancelled while it owns KV memory.
        from tensorrt_llm._torch.pyexecutor.hang_detector import propagate_hard_kill

        message = (
            f"KV transport re-registration timed out on device {device_id} after "
            f"{time.monotonic() - started:.3f}s (budget={deadline - started:.3f}s, "
            f"source={source}). Terminating the worker group."
        )
        try:
            # A blocked log handler must not prevent termination.
            diagnostic = threading.Thread(
                target=logger.critical,
                args=(message,),
                name="kv-registration-fatal-log",
                daemon=True,
            )
            diagnostic.start()
            diagnostic.join(timeout=_FATAL_LOG_JOIN_TIMEOUT_S)
        finally:
            propagate_hard_kill(diagnostics=False)
        raise TimeoutError("Timed out re-registering KV transport memory")
    result.result()
