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

"""Linux process-liveness monitoring for locally spawned executor workers."""

from __future__ import annotations

import logging
import os
import select
import signal
import socket
import threading
from typing import Dict, List, NamedTuple, Optional

logger = logging.getLogger(__name__)


class WorkerProcessIdentity(NamedTuple):
    """Stable identity for one executor worker process."""

    rank: int
    pid: int
    start_time: Optional[int]
    hostname: str
    pid_namespace: Optional[int]


def _read_process_state(pid: int) -> Optional[tuple[str, int, int]]:
    """Read the Linux process state, start time, and thread count from ``/proc``.

    Returns:
        A ``(state, start_time, num_threads)`` tuple, or ``None`` when the
        process does not exist or procfs is unavailable.
    """
    try:
        with open(f"/proc/{pid}/stat", "rb") as stat_file:
            stat = stat_file.read()
    except (FileNotFoundError, ProcessLookupError):
        return None

    # The second field is parenthesized and may contain spaces or parentheses.
    command_end = stat.rfind(b")")
    if command_end < 0:
        return None
    fields = stat[command_end + 2 :].split()
    if len(fields) <= 19:
        return None
    return (
        fields[0].decode("ascii", errors="replace"),
        int(fields[19]),
        int(fields[17]),
    )


def _is_process_exited(
    process_state: Optional[tuple[object, ...]], expected_start_time: int
) -> bool:
    """Return True only when the whole process incarnation has exited.

    A Linux thread-group leader can enter zombie state (``Z``) while another
    thread in the process is still running (``num_threads > 1``); treat
    ``Z``/``X``/``x`` as whole-process exit only when no other threads remain.
    """
    if process_state is None or process_state[1] != expected_start_time:
        return True
    if process_state[0] in ("Z", "X", "x"):
        num_threads = process_state[2] if len(process_state) > 2 else 1
        return int(num_threads) <= 1
    return False


def _read_pid_namespace(pid: int) -> Optional[int]:
    """Return the inode identifying a Linux PID namespace."""
    try:
        return os.stat(f"/proc/{pid}/ns/pid").st_ino
    except OSError:
        return None


def capture_worker_process_identity(rank: int, pid: Optional[int] = None) -> WorkerProcessIdentity:
    """Capture the calling worker's rank, PID, and Linux start time."""
    pid = pid if pid is not None else os.getpid()
    try:
        process_state = _read_process_state(pid)
    except (OSError, ValueError):
        process_state = None
    start_time = process_state[1] if process_state is not None else None
    return WorkerProcessIdentity(
        rank=rank,
        pid=pid,
        start_time=start_time,
        hostname=socket.gethostname(),
        pid_namespace=_read_pid_namespace(pid),
    )


def is_worker_process_monitorable(identity: WorkerProcessIdentity) -> bool:
    """Return whether ``identity`` can be verified against local ``/proc``."""
    local_pid_namespace = _read_pid_namespace(os.getpid())
    return (
        identity.hostname == socket.gethostname()
        and identity.pid_namespace is not None
        and local_pid_namespace is not None
        and identity.pid_namespace == local_pid_namespace
        and identity.start_time is not None
    )


def is_worker_process_deferrable(identity: WorkerProcessIdentity) -> bool:
    """Return whether ``identity`` is eligible for local deferred SHM tracking.

    Unlike ``is_worker_process_monitorable``, a transient failure to read local
    ``/proc/self/ns/pid`` does not reject an otherwise same-host identity so
    deferred cleanup records are retained and retried once procfs recovers.
    """
    if (
        identity.hostname != socket.gethostname()
        or identity.pid_namespace is None
        or identity.start_time is None
    ):
        return False
    local_pid_namespace = _read_pid_namespace(os.getpid())
    if local_pid_namespace is not None and identity.pid_namespace != local_pid_namespace:
        return False
    return True


def is_worker_process_dead(identity: WorkerProcessIdentity) -> bool:
    """Return True only when ``identity`` is confirmed exited on this host."""
    if not is_worker_process_monitorable(identity):
        return False
    try:
        process_state = _read_process_state(identity.pid)
    except (OSError, ValueError):
        return False
    return (
        process_state is None or process_state[0] == "Z" or process_state[1] != identity.start_time
    )


class WorkerProcessMonitor:
    """Monitor locally spawned workers without relying on MPI futures.

    Linux pidfds are used when Python exposes ``os.pidfd_open``.  A procfs
    identity check is retained as a fallback for older Python versions.  If
    neither mechanism is available, the worker is left to the existing MPI
    future/error-queue checks.
    """

    def __init__(self) -> None:
        self._pidfd_to_identity: Dict[int, WorkerProcessIdentity] = {}
        self._signalable_pidfds: set[int] = set()
        self._procfs_identities: List[WorkerProcessIdentity] = []
        self._dead_identity: Optional[WorkerProcessIdentity] = None
        self._dead_identities: Dict[int, WorkerProcessIdentity] = {}
        self._poller = select.poll() if hasattr(select, "poll") else None
        self._lock = threading.Lock()
        self._local_hostname = socket.gethostname()
        self._local_pid_namespace = _read_pid_namespace(os.getpid())

    def _record_dead_unlocked(self, identity: WorkerProcessIdentity) -> None:
        if self._dead_identity is None:
            self._dead_identity = identity
        self._dead_identities[identity.rank] = identity

    def register(self, identities: List[WorkerProcessIdentity]) -> None:
        """Register locally spawned worker identities for liveness checks."""
        with self._lock:
            self._close_unlocked()
            pidfd_open = getattr(os, "pidfd_open", None)
            for identity in identities:
                if identity.hostname != self._local_hostname:
                    continue
                if identity.pid_namespace != self._local_pid_namespace:
                    continue
                if pidfd_open is not None and self._poller is not None:
                    try:
                        pidfd = pidfd_open(identity.pid)
                    except ProcessLookupError:
                        self._record_dead_unlocked(identity)
                        continue
                    except OSError as error:
                        logger.debug("pidfd_open(%d) failed: %s", identity.pid, error)
                    else:
                        verified_for_signal = False
                        if identity.start_time is not None:
                            try:
                                process_state = _read_process_state(identity.pid)
                            except (OSError, ValueError) as error:
                                logger.debug(
                                    "Failed to validate process identity for pid %d: %s",
                                    identity.pid,
                                    error,
                                )
                            else:
                                if _is_process_exited(process_state, identity.start_time):
                                    os.close(pidfd)
                                    self._record_dead_unlocked(identity)
                                    continue
                                verified_for_signal = (
                                    self._local_pid_namespace is not None
                                    and identity.pid_namespace is not None
                                )
                        self._pidfd_to_identity[pidfd] = identity
                        if verified_for_signal:
                            self._signalable_pidfds.add(pidfd)
                        self._poller.register(
                            pidfd, select.POLLIN | select.POLLERR | select.POLLHUP
                        )
                        continue

                if identity.start_time is not None:
                    self._procfs_identities.append(identity)

    def find_dead_worker(self, rank: Optional[int] = None) -> Optional[WorkerProcessIdentity]:
        """Return the first worker known to have exited, or a specific dead rank."""
        with self._lock:
            if rank is None and self._dead_identity is not None:
                return self._dead_identity
            if rank is not None and rank in self._dead_identities:
                return self._dead_identities[rank]

            if self._poller is not None:
                for pidfd, _ in self._poller.poll(0):
                    identity = self._pidfd_to_identity.get(pidfd)
                    if identity is not None:
                        self._record_dead_unlocked(identity)
                if rank is None and self._dead_identity is not None:
                    return self._dead_identity
                if rank is not None and rank in self._dead_identities:
                    return self._dead_identities[rank]

            for identity in self._procfs_identities:
                if identity.rank in self._dead_identities:
                    continue
                if rank is not None and identity.rank != rank:
                    continue
                try:
                    process_state = _read_process_state(identity.pid)
                except (OSError, ValueError) as error:
                    logger.debug(
                        "Failed to check process state for pid %d: %s", identity.pid, error
                    )
                    continue
                if _is_process_exited(process_state, identity.start_time):
                    self._record_dead_unlocked(identity)
                    if rank is None or identity.rank == rank:
                        return identity
            return None

    def signalable_process_keys(self) -> set[tuple[str, Optional[int], int]]:
        """Return process keys with positively verified signalable pidfds."""
        with self._lock:
            keys: set[tuple[str, Optional[int], int]] = set()
            for pidfd in self._signalable_pidfds:
                identity = self._pidfd_to_identity.get(pidfd)
                if identity is not None:
                    keys.add((identity.hostname, identity.pid_namespace, identity.pid))
            return keys

    def terminate_workers(self) -> int:
        """Send SIGKILL through retained pidfd handles for verified local workers."""
        send_via_pidfd = getattr(signal, "pidfd_send_signal", None)
        if send_via_pidfd is None:
            return 0
        self_pid = os.getpid()
        killed = 0
        with self._lock:
            for pidfd in list(self._signalable_pidfds):
                identity = self._pidfd_to_identity.get(pidfd)
                if identity is None or identity.pid == self_pid:
                    continue
                try:
                    send_via_pidfd(pidfd, signal.SIGKILL)
                    killed += 1
                except OSError:
                    pass
        return killed

    def is_monitoring_rank(self, rank: int) -> bool:
        """Return True if ``rank`` is tracked as a dead or external process."""
        self_pid = os.getpid()
        with self._lock:
            return (
                rank in self._dead_identities
                or any(
                    identity.rank == rank and identity.pid != self_pid
                    for identity in self._pidfd_to_identity.values()
                )
                or any(
                    identity.rank == rank and identity.pid != self_pid
                    for identity in self._procfs_identities
                )
            )

    def close(self) -> None:
        """Close all process handles and reset the monitor."""
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        for pidfd in self._pidfd_to_identity:
            if self._poller is not None:
                try:
                    self._poller.unregister(pidfd)
                except (KeyError, OSError):
                    pass
            try:
                os.close(pidfd)
            except OSError:
                pass
        self._pidfd_to_identity.clear()
        self._signalable_pidfds.clear()
        self._procfs_identities.clear()
        self._dead_identity = None
        self._dead_identities.clear()
