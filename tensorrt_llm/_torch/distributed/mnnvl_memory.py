# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import array
import ctypes
import errno
import functools
import math
import os
import platform
import socket
import struct
import sys
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, List, Optional, Protocol, Sequence

import pynvml
import torch

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._torch.distributed.peer_buffers import (
    device_supports_fabric,
    peer_host_ids,
    peer_host_info,
)
from tensorrt_llm._utils import is_sm_120f, mpi_comm, mpi_disabled
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping


class ProcessGroupComm:
    """mpi4py-Comm-shaped adapter over a torch ProcessGroup.

    Under a non-MPI orchestrator (Ray) the workers are not launched by mpirun, so
    ``mpi_comm()`` is each process's own singleton world and ``Get_size()``
    returns 1. MnnvlMemory used that size as the number of segments in the
    strided workspace tensor while the MoE workspace is sized and indexed with
    ``moe_ep_size``; the resulting geometry mismatch made
    FusedMoeWorkspace::initializeLocalWorkspace memset past the end of the
    allocation (CUDA_ERROR_ILLEGAL_ADDRESS, then a poisoned context and an
    apparently unrelated IMA at the next CUDA call).

    Only the four members MnnvlMemory actually uses are implemented.
    tensorrt_llm/_torch/distributed/ops.py::_get_mnnvl_workspace_comm already
    takes this ProcessGroup route; this brings _mnnvl_utils in line with it.
    """

    def __init__(self, pg: torch.distributed.ProcessGroup) -> None:
        self._pg = pg

    def Get_size(self) -> int:
        return torch.distributed.get_world_size(group=self._pg)

    def Get_rank(self) -> int:
        return torch.distributed.get_rank(group=self._pg)

    def allgather(self, obj: Any) -> list[Any]:
        gathered: list[Any] = [None] * self.Get_size()
        # MNNVL workspaces are set up while the model may be under MetaInitMode.
        # all_gather_object materializes real CPU tensors and calls
        # aten.set_.source_Storage on them, which that TorchDispatchMode rejects
        # ("Meta tensor used in unsupported function"). This exchange is host-side
        # setup, not model construction, so pop the active modes for its duration.
        with _disable_current_modes():
            torch.distributed.all_gather_object(gathered, obj, group=self._pg)
        return gathered

    def barrier(self) -> None:
        # Same MetaInitMode problem: the public ProcessGroup barrier is a c10d
        # operator and gets intercepted before it reaches Gloo. Call the CPU
        # backend directly, as ops.py::_mnnvl_workspace_all_succeeded does.
        self._pg._get_backend(torch.device("cpu")).barrier().wait()


_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S = 20.0
_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S = 0.01
_MNNVL_CHECKPOINT_REQUEST_CLEANUP_TIMEOUT_S = 0.1
_MNNVL_CHECKPOINT_ALLGATHER_TAG = 31415
_MNNVL_CHECKPOINT_ORPHANED_REQUESTS: list[Any] = []
_PEERCRED_STRUCT = struct.Struct("iII")
_CMSG_FD_SIZE = struct.calcsize("i")


def _same_host_posix_peers(hosts: Sequence[tuple[str, str]]) -> bool:
    """Return whether all peer host reports indicate one host.

    Rejects conflicting nonempty boot IDs before falling back to hostnames.
    """
    known_boot_ids = {boot_id for _, boot_id in hosts if boot_id}
    if len(known_boot_ids) > 1:
        return False
    return len(set(peer_host_ids(hosts))) <= 1


def _pid_namespace_id() -> Optional[int]:
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _validate_posix_pid_namespaces(
    pid_ns_by_rank: Sequence[Optional[int]],
    label: str,
) -> None:
    """Require all peers to share one readable PID namespace before using remote PIDs."""
    if len(pid_ns_by_rank) <= 1:
        return
    if any(ns is None for ns in pid_ns_by_rank) or len(set(pid_ns_by_rank)) > 1:
        raise RuntimeError(
            f"{label} POSIX file descriptor sharing requires all ranks in the same PID "
            "namespace (e.g. --pid=host), but peer PID namespaces do not match or could not "
            "be verified."
        )


def agree_on_peer_handle_type(
    comm: Any,
    probe_fn: Callable[[], bool],
    *,
    label: str = "MNNVL",
    extra: Any = None,
) -> tuple[bool, list[Any]]:
    """Collectively agree on FABRIC vs POSIX_FD transport across ``comm``.

    Uses the communicator's blocking ``allgather`` so startup callers can wait
    for peers still loading weights.

    Args:
        comm: Communicator providing blocking ``allgather``.
        probe_fn: Rank-local probe returning ``True`` when FABRIC is usable.
        label: Prefix used in collective error messages.
        extra: Optional per-rank payload gathered alongside the probe result.

    Returns:
        A ``(use_fabric, extras)`` pair agreed across all ranks in ``comm``.

    Raises:
        RuntimeError: On malformed peer reports, probe errors, or cross-host POSIX.
    """
    local_error = None
    local_is_fabric = False
    try:
        local_is_fabric = bool(probe_fn())
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"

    reports = comm.allgather(
        {
            "tag": "transport",
            "error": local_error,
            "is_fabric": local_is_fabric,
            "host_info": peer_host_info(),
            "pid_ns": _pid_namespace_id(),
            "extra": extra,
        },
    )
    malformed = [
        rank
        for rank, payload in enumerate(reports)
        if not (isinstance(payload, dict) and payload.get("tag") == "transport")
    ]
    if malformed:
        raise RuntimeError(
            f"{label} ranks {malformed} sent no transport capability report: "
            "every rank of the group must run the same TensorRT-LLM tree."
        )
    probe_errors = [
        f"rank {rank}: {payload['error']}"
        for rank, payload in enumerate(reports)
        if payload["error"] is not None
    ]
    if probe_errors:
        raise RuntimeError(
            f"{label} transport capability probe failed on one or more ranks:\n"
            + "\n".join(probe_errors)
        )

    use_fabric = all(payload["is_fabric"] for payload in reports)
    if not use_fabric:
        if not _same_host_posix_peers([payload["host_info"] for payload in reports]):
            hosts = [payload["host_info"][0] for payload in reports]
            non_fabric_ranks = [
                f"rank {rank} ({hosts[rank]})"
                for rank, payload in enumerate(reports)
                if not payload["is_fabric"]
            ]
            raise RuntimeError(
                f"{label} across multiple hosts requires CUDA fabric handles on every rank; "
                "POSIX file descriptor sharing is host-local. Ranks without fabric handles: "
                + ", ".join(non_fabric_ranks)
            )
        _validate_posix_pid_namespaces([payload["pid_ns"] for payload in reports], label)
    return use_fabric, [payload["extra"] for payload in reports]


def _net_namespace_id() -> Optional[int]:
    try:
        return os.stat("/proc/self/ns/net").st_ino
    except OSError:
        return None


def exchange_posix_fd_via_scm_rights(
    comm: Any,
    local_fd: int,
    peer_pids: Sequence[int],
    *,
    bounded_collectives: bool = True,
) -> list[int]:
    """Collectively exchange one POSIX file descriptor per rank over Unix sockets.

    Each rank authenticates peers via kernel ``SO_PEERCRED`` before sending or
    receiving descriptors. Received descriptors get ``FD_CLOEXEC`` via
    ``MSG_CMSG_CLOEXEC``. All sockets and unreturned descriptors are closed on
    every exit, including cancellation.

    Args:
        comm: Communicator shared by all participating ranks.
        local_fd: Local POSIX file descriptor to export to peers.
        peer_pids: Process IDs ordered by rank in ``comm``.
        bounded_collectives: When ``True``, use ``_checkpoint_allgather`` for both
            socket rendezvous and socket completion (bounded polling on communicators
            with ``isend``/``irecv``, or ``comm.allgather`` otherwise). When ``False``,
            use ``comm.allgather`` for both collectives.

    Returns:
        A list of received FDs with ``-1`` at this rank. The caller owns and
        must close every non-negative FD.

    Raises:
        RuntimeError: On socket setup, namespace mismatch, peer auth, or transfer failure.
        TimeoutError: If a bounded rendezvous or completion collective times out.
    """
    my_rank = comm.Get_rank()
    world = comm.Get_size()
    received: list[int] = [-1] * world
    if world <= 1:
        return received

    listener: Optional[socket.socket] = None
    extra_fds: list[int] = []
    pending_ancdata: Sequence[tuple[int, int, bytes]] = ()
    try:
        my_addr: Optional[bytes] = None
        setup_error: Optional[str] = None
        try:
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            my_addr = f"\0trtllm-mnnvl-fd-{os.getpid()}-{uuid.uuid4().hex}".encode("ascii")
            listener.bind(my_addr)
            listener.listen(max(world, 16))
        except Exception as error:
            setup_error = f"{type(error).__name__}: {error}"
            my_addr = None

        rendezvous_payload = (my_addr, setup_error, _net_namespace_id())
        if bounded_collectives:
            reports = _checkpoint_allgather(
                comm,
                rendezvous_payload,
                operation="POSIX FD socket rendezvous",
            )
        else:
            reports = comm.allgather(rendezvous_payload)
        setup_errors = [
            f"rank {peer_rank}: {err}"
            for peer_rank, (_addr, err, _net_ns) in enumerate(reports)
            if err is not None
        ]
        if setup_errors:
            raise RuntimeError("POSIX FD socket setup failed:\n" + "\n".join(setup_errors))

        known_net_ns = {net_ns for _addr, _err, net_ns in reports if net_ns is not None}
        if len(known_net_ns) > 1:
            raise RuntimeError(
                "POSIX FD Unix socket fallback requires all ranks in the same network namespace "
                "(e.g. --network=host), but communicator ranks span multiple network namespaces."
            )

        assert listener is not None
        addrs = [addr for addr, _err, _net_ns in reports]
        expected_pids = [int(pid) for pid in peer_pids]
        expected_peer_pids = {expected_pids[r] for r in range(world) if r != my_rank}
        my_uid = os.geteuid()
        fd_arr = array.array("i", [int(local_fd)])
        cmsg_space = socket.CMSG_SPACE(fd_arr.itemsize)
        deadline = time.monotonic() + _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S
        local_error: Optional[str] = None
        try:
            for step in range(1, world):
                dest_rank = (my_rank + step) % world
                client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out connecting for POSIX FD Unix socket exchange")
                    client.settimeout(remaining)
                    client.connect(addrs[dest_rank])
                    dest_pid, dest_uid, _dest_gid = _PEERCRED_STRUCT.unpack(
                        client.getsockopt(
                            socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED_STRUCT.size
                        ),
                    )
                    if dest_uid != my_uid or dest_pid != expected_pids[dest_rank]:
                        raise PermissionError(
                            f"Rejected unexpected Unix socket peer rank={dest_rank} "
                            f"pid={dest_pid} uid={dest_uid}"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out sending POSIX FD over Unix socket")
                    client.settimeout(remaining)
                    client.sendmsg(
                        [struct.pack("<I", my_rank)],
                        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fd_arr)],
                    )
                finally:
                    try:
                        client.close()
                    except OSError:
                        pass
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out accepting POSIX FD Unix socket peer")
                    listener.settimeout(remaining)
                    conn, _ = listener.accept()
                    try:
                        peer_pid, peer_uid, _peer_gid = _PEERCRED_STRUCT.unpack(
                            conn.getsockopt(
                                socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED_STRUCT.size
                            ),
                        )
                        if peer_uid != my_uid or peer_pid not in expected_peer_pids:
                            logger.warning(
                                f"Ignoring unexpected Unix socket peer pid={peer_pid} uid={peer_uid}"
                            )
                            continue
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Timed out receiving POSIX FD over Unix socket")
                        conn.settimeout(remaining)
                        msg, pending_ancdata, flags, _addr = conn.recvmsg(
                            16, cmsg_space, socket.MSG_CMSG_CLOEXEC
                        )
                        msg_fds = array.array("i")
                        for cmsg_level, cmsg_type, cmsg_data in pending_ancdata:
                            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                                msg_fds.frombytes(
                                    cmsg_data[
                                        : len(cmsg_data) - (len(cmsg_data) % msg_fds.itemsize)
                                    ]
                                )
                        extra_fds.extend(msg_fds)
                        pending_ancdata = ()
                        break
                    finally:
                        try:
                            conn.close()
                        except OSError:
                            pass
                if (flags & socket.MSG_CTRUNC) or len(msg) != 4 or len(msg_fds) != 1:
                    raise RuntimeError("Malformed SCM_RIGHTS message from Unix socket peer")
                (sender_rank,) = struct.unpack("<I", msg)
                if (
                    sender_rank >= world
                    or sender_rank == my_rank
                    or peer_pid != expected_pids[sender_rank]
                ):
                    raise PermissionError(
                        f"Rejected unexpected Unix socket peer rank={sender_rank} "
                        f"pid={peer_pid} uid={peer_uid}"
                    )
                if received[sender_rank] >= 0:
                    raise RuntimeError(f"Duplicate POSIX FD received from rank {sender_rank}")
                received[sender_rank] = msg_fds[0]
                extra_fds.pop()
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"

        try:
            listener.close()
        except OSError:
            pass
        listener = None

        if bounded_collectives:
            completion_timeout = (
                max(0.0, deadline - time.monotonic()) + _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S
            )
            errors = _checkpoint_allgather(
                comm,
                local_error,
                operation="POSIX FD socket completion",
                timeout_s=completion_timeout,
            )
        else:
            errors = comm.allgather(local_error)
        failed = [
            f"rank {peer_rank}: {err}" for peer_rank, err in enumerate(errors) if err is not None
        ]
        if failed:
            raise RuntimeError("POSIX FD socket exchange failed:\n" + "\n".join(failed))
        return received
    except BaseException:
        fds_to_close = {fd for fd in (*received, *extra_fds) if fd >= 0}
        for cmsg_level, cmsg_type, cmsg_data in pending_ancdata:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                usable = len(cmsg_data) - (len(cmsg_data) % _CMSG_FD_SIZE)
                fds_to_close.update(
                    fd for (fd,) in struct.iter_unpack("i", cmsg_data[:usable]) if fd >= 0
                )
        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    finally:
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass


class MnnvlCheckpointCommunicator(Protocol):
    """Structural contract required by bounded MNNVL checkpoint collectives."""

    def Get_rank(self) -> int:
        """Return this process's rank in the communicator."""
        ...

    def Get_size(self) -> int:
        """Return the communicator size."""
        ...

    def barrier(self) -> None:
        """Synchronize all communicator members."""
        ...

    def allgather(self, value: Any) -> list[Any]:
        """Gather a Python object from every communicator member."""
        ...

    def isend(self, value: Any, *, dest: int, tag: int) -> Any:
        """Start a nonblocking Python-object send."""
        ...

    def irecv(self, *, source: int, tag: int) -> Any:
        """Start a nonblocking Python-object receive."""
        ...


def _cancel_checkpoint_requests(requests: list[Any]) -> None:
    """Bound cancellation cleanup so timeout handling cannot hang in MPI."""
    for request in requests:
        try:
            request.Cancel()
        except Exception as error:
            logger.warning(f"Failed to cancel MNNVL checkpoint request: {error}")

    pending_requests = list(requests)
    cleanup_timeout_s = min(
        _MNNVL_CHECKPOINT_REQUEST_CLEANUP_TIMEOUT_S,
        _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S,
    )
    deadline = time.monotonic() + cleanup_timeout_s
    while pending_requests:
        incomplete_requests = []
        for request in pending_requests:
            try:
                ready, _ = request.test()
            except Exception as error:
                logger.warning(f"Failed to poll MNNVL checkpoint request cleanup: {error}")
                incomplete_requests.append(request)
                continue
            if not ready:
                incomplete_requests.append(request)
        pending_requests = incomplete_requests
        if not pending_requests or time.monotonic() >= deadline:
            break
        time.sleep(_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S)

    if pending_requests:
        # An active receive must not be freed: mpi4py owns its receive buffer,
        # and MPI may still write into it. Keep the wrappers alive until the
        # enclosing fail-closed path terminates the worker.
        _MNNVL_CHECKPOINT_ORPHANED_REQUESTS.extend(pending_requests)
        logger.error(
            f"Retaining {len(pending_requests)} active MNNVL checkpoint requests "
            "until worker termination"
        )


def _checkpoint_allgather(
    comm: MnnvlCheckpointCommunicator,
    value: Any,
    *,
    operation: str,
    timeout_s: Optional[float] = None,
) -> list[Any]:
    """Run a bounded object allgather over nonblocking point-to-point requests.

    Production mpi4py communicators provide ``isend`` and ``irecv`` but no
    nonblocking object allgather. The blocking fallback is retained only for
    lightweight test communicators that do not implement point-to-point APIs.
    """
    isend = getattr(comm, "isend", None)
    irecv = getattr(comm, "irecv", None)
    if isend is None or irecv is None:
        return comm.allgather(value)

    rank = comm.Get_rank()
    size = comm.Get_size()
    results: list[Any] = [None] * size
    results[rank] = value
    receive_requests: dict[int, Any] = {}
    send_requests: list[Any] = []
    try:
        for peer in range(size):
            if peer != rank:
                receive_requests[peer] = irecv(
                    source=peer,
                    tag=_MNNVL_CHECKPOINT_ALLGATHER_TAG,
                )
        for peer in range(size):
            if peer != rank:
                send_requests.append(
                    isend(
                        value,
                        dest=peer,
                        tag=_MNNVL_CHECKPOINT_ALLGATHER_TAG,
                    )
                )
        if not receive_requests:
            return results
        timeout = _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout
        while receive_requests or send_requests:
            for peer, request in list(receive_requests.items()):
                ready, result = request.test()
                if ready:
                    results[peer] = result
                    del receive_requests[peer]
            send_requests = [request for request in send_requests if not request.test()[0]]
            if not receive_requests and not send_requests:
                return results
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for MNNVL checkpoint {operation} allgather")
            time.sleep(_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S)
        return results
    except BaseException:
        _cancel_checkpoint_requests([*receive_requests.values(), *send_requests])
        raise


def _check_cu_result(cu_func_ret):
    if isinstance(cu_func_ret, tuple):
        cu_result, *others = cu_func_ret
        if cu_result != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(cu_result)
        if len(others) == 1:
            return others[0]
        elif len(others) > 1:
            return tuple(others)
        else:
            return None
    else:
        if cu_func_ret != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(cu_func_ret)
        return None


class _MnnvlAllocationState(Enum):
    MAPPED = "mapped"
    PREPARING = "preparing"
    UNMAPPED = "unmapped"
    RESTORING = "restoring"
    BROKEN = "broken"


#: The states an allocation in ``MnnvlMemory.allocated_map`` can be in, for
#: readers outside this module such as the memory monitor.
MnnvlAllocationState = _MnnvlAllocationState


@dataclass
class _MnnvlAllocationRecord:
    comm: Any
    comm_size: int
    comm_rank: int
    comm_membership: tuple[int, ...]
    aligned_size: int
    mem_handles: List[Any]
    start_address: int
    rank_stride: int
    address_offset: int
    use_fabric: bool
    # Parallel layout comm was split for, so _checkpoint_restore_complete() can publish a
    # replacement communicator together with the layout it serves. Defaults to empty for
    # records built without one, which only costs a redundant Split() later.
    comm_signature: tuple[int, ...] = ()
    state: _MnnvlAllocationState = _MnnvlAllocationState.MAPPED
    pending_comm: Any = None


class MnnvlMemory:
    """MNNVL memory management for tensor parallel (TP) operations."""

    # Shared across all subclasses (global/device state).
    initialized: bool = False
    fabric_page_size: int = 1 << 29  # 512 MB.
    dev_id: int = None

    # Per-class state attributes. These will be auto-initialized for each subclass
    # to avoid polluting the parent class's state. Use callable (e.g., dict) for mutable defaults.
    _per_class_attrs = {
        "current_mem_offset": 0,
        "current_rank_stride": 0,  # stride for ranks and also address space size.
        "current_start_address": 0,
        # Rank count the current address range was reserved for; see
        # new_mnnvl_memory_address() and _address_window_fits().
        "current_address_comm_size": 0,
        "comm": None,  # MPI communicator.
        # Parallel layout "comm" was split for; see comm_layout_signature().
        "comm_signature": None,
        "allocated_map": dict,  # callable for fresh dict.
        "address_refcnt": dict,  # callable for fresh dict.
        # Derived from get_allocation_prop(), whose handle type differs per class.
        "allocation_granularity": 0,
    }

    # Initialize per-class state for the base class.
    current_mem_offset: int = 0
    current_rank_stride: int = 0
    current_start_address: int = 0
    current_address_comm_size: int = 0
    comm = None
    comm_signature = None
    allocated_map = {}
    address_refcnt = {}
    allocation_granularity: int = 0

    def __init_subclass__(cls, **kwargs):
        """Auto-initialize per-class attributes for each subclass to avoid sharing state with parent."""
        super().__init_subclass__(**kwargs)
        for attr, default in cls._per_class_attrs.items():
            if callable(default):
                setattr(cls, attr, default())  # e.g., dict() creates a fresh dict.
            else:
                setattr(cls, attr, default)

    def __init__(self, mapping: Mapping, size: int):
        self.mapping = mapping
        self.segment_size = size
        self.ptr, self.rank_stride = type(self).open_mnnvl_memory(self.mapping, size)

    def __del__(self):
        if not sys.is_finalizing():
            if hasattr(self, "ptr"):
                type(self).close_mnnvl_memory(self.ptr)

    @property
    def mapped(self) -> bool:
        """Whether the allocation is mapped and ready for data-path access."""
        return type(self).allocated_map[self.ptr].state is _MnnvlAllocationState.MAPPED

    def as_torch_strided_tensor(self, dtype):
        # Describe the allocation with the layout it was created under, recorded at
        # allocation time, rather than with the current class-level communicator: the
        # latter is rebuilt when the parallel layout changes (see get_comm), while this
        # memory keeps the segment count it was actually mapped with.
        num_segments = type(self).allocated_map[self.ptr].comm_size
        return pack_strided_memory(
            self.ptr, self.segment_size, self.rank_stride, num_segments, dtype, MnnvlMemory.dev_id
        )

    @property
    def local_mem_handle(self) -> int:
        """Return the local rank's CUmemGenericAllocationHandle."""
        record = type(self).allocated_map[self.ptr]
        # mem_handles is indexed by rank within the communicator that exported it, so
        # the index has to come from the same record and not from the current
        # class-level communicator, whose rank may refer to a different layout.
        return int(record.mem_handles[record.comm_rank])

    @staticmethod
    def initialize():
        if not MnnvlMemory.initialized:
            # use a dummy torch CUDA tensor to trigger CUDA context initialization
            _ = torch.empty(1, device="cuda")
            MnnvlMemory._ensure_nvml_initialized()
            MnnvlMemory.initialized = True

    @staticmethod
    def _ensure_nvml_initialized() -> None:
        """Initialize NVML when it has not already been initialized."""
        try:
            pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError_Uninitialized:
            pynvml.nvmlInit()

    @staticmethod
    def comm_layout_signature(mapping: Mapping) -> tuple[int, ...]:
        """Summarize the parallel layout that get_comm() splits `mapping` along.

        Only rank-invariant sizes are included, never per-rank ids. MPI_Comm_split is
        collective, so every rank must reach the same "is the cached communicator still
        valid" verdict; a signature that could differ between ranks would let some ranks
        return the cache while the others entered Split(), which deadlocks.

        Every size a comm_split_color_key() implementation reads has to appear here,
        including the ones it reads only through Mapping: moe_tp_rank is
        tp_rank // (moe_ep_size * moe_cluster_size). moe_cluster_size does not follow from
        the other entries either, because Mapping derives moe_world_size as tp_size alone
        under Ulysses CP and as tp_size * cp_size otherwise, so two mappings can agree on
        everything else listed here and still split into different groups.
        """
        return (
            mapping.world_size,
            mapping.pp_size,
            mapping.cp_size,
            mapping.tp_size,
            mapping.moe_tp_size,
            mapping.moe_ep_size,
            mapping.moe_cluster_size,
        )

    @classmethod
    def comm_process_group(cls, mapping: Mapping) -> Optional[Any]:
        """ProcessGroup equivalent of comm_split_color_key for the non-MPI path."""
        return mapping.tp_group_pg

    @classmethod
    def comm_split_color_key(cls, mapping: Mapping) -> tuple[int, int]:
        """Group ranks by PP+CP+MOE_TP, ordering each group by TP rank."""
        return (
            (mapping.pp_rank * mapping.cp_size + mapping.cp_rank) * mapping.moe_tp_size
            + mapping.moe_tp_rank,
            mapping.tp_rank,
        )

    @classmethod
    def get_comm(cls, mapping: Mapping) -> MnnvlCheckpointCommunicator:
        """Get the communicator for `mapping`, creating it on first use.

        The communicator is cached per class, and one process can serve several
        mappings in sequence (CI reuses an MPI worker pool across tests). Reusing a
        communicator built for a different parallel layout is not merely suboptimal:
        its size is recorded at allocation time and becomes the leading dimension of the
        resulting workspace (see as_torch_strided_tensor), so the mismatch surfaces later
        as a shape check failing inside a kernel instead of being caught at its source.
        Rebuild the communicator whenever the layout changes.
        """
        signature = cls.comm_layout_signature(mapping)
        if cls.comm is not None:
            if cls.comm_signature == signature:
                return cls.comm
            logger.warning(
                f"[{cls.__name__}] cached communicator was created for parallel layout "
                f"{cls.comm_signature}, but {signature} is requested; recreating it."
            )
            cls.drop_cached_comm()
        if mpi_disabled():
            # Under a non-MPI orchestrator (Ray) mpi_comm() is each process's
            # own singleton, so Split() would yield a size-1 communicator while
            # the workspace is sized with the caller's parallel size; route
            # through the Torch ProcessGroup for the same rank group instead.
            pg = cls.comm_process_group(mapping)
            if pg is None:
                raise ValueError(
                    f"{cls.__name__}: ProcessGroup not initialised; it is "
                    "required for MNNVL memory when MPI is disabled"
                )
            cls.comm = ProcessGroupComm(pg)
        else:
            color, key = cls.comm_split_color_key(mapping)
            cls.comm = mpi_comm().Split(color, key)
        cls.comm_signature = signature
        return cls.comm

    @classmethod
    def drop_cached_comm(cls) -> None:
        """Forget the cached communicator without freeing it.

        MPI_Comm_free is collective, and no local test can decide whether to call it.
        Allocations enter allocated_map collectively, through the allgathers in
        open_mnnvl_memory(), but leave it through MnnvlMemory.__del__, that is by per-rank
        object lifetime. "Is anyone still using this communicator" is therefore a question
        each rank can answer differently, and one rank would return while another entered
        the free. A restored communicator is not this class's to free either: it is
        supplied by its caller and only has to satisfy MnnvlCheckpointCommunicator, which
        does not include Free() (see _checkpoint_restore_complete).

        Dropping the reference leaks the underlying MPI_Comm, because mpi4py does not free
        a communicator when its Python object is collected, so the handle lives until
        MPI_Finalize. That is also what this class did before it could rebuild at all. The
        leak grows with the number of layout transitions, not with the number of distinct
        layouts: only one communicator is cached, so returning to an earlier layout splits a
        fresh one instead of reusing it. That is no transitions outside a reused test worker,
        and one per layout change inside one. Keying the cache by signature would bound it by
        distinct layouts instead, and is safe to add later because the signature is rank
        invariant (see test_comm_layout_signature_is_rank_invariant); reclaiming a
        communicator would still have to happen on a path that is already collective on every
        rank, not on this lookup.
        """
        cls.comm = None
        cls.comm_signature = None

    @staticmethod
    def _fabric_unsupported_cu_errors() -> tuple[Any, ...]:
        return (
            cuda.CUresult.CUDA_ERROR_NOT_SUPPORTED,
            cuda.CUresult.CUDA_ERROR_NOT_PERMITTED,
            cuda.CUresult.CUDA_ERROR_INVALID_VALUE,
        )

    @staticmethod
    @functools.cache
    def _supports_fabric_handle(dev_id: int) -> bool:
        """Return whether CUDA fabric handles can be created, exported, and imported on ``dev_id``.

        Checks ``peer_buffers.device_supports_fabric`` and probes minimal-granularity
        ``CU_MEM_HANDLE_TYPE_FABRIC`` creation, export, and import. Unlike C++
        ``getMemHandleType()``, this probe does not query NVML fabric state.
        Unexpected driver errors (such as out-of-memory) propagate without
        caching ``False``.
        """
        if not device_supports_fabric(dev_id):
            logger.info(
                f"[MnnvlMemory] dev {dev_id} does not support CUDA fabric handles; "
                "using POSIX file descriptors."
            )
            return False

        unsupported = MnnvlMemory._fabric_unsupported_cu_errors()
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev_id
        prop.requestedHandleTypes = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC

        err, granularity = cuda.cuMemGetAllocationGranularity(
            prop=prop,
            option=cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
        if err in unsupported:
            logger.info(
                f"[MnnvlMemory] dev {dev_id} fabric granularity probe unsupported ({err}); "
                "using POSIX file descriptors."
            )
            return False
        _check_cu_result(err)
        if granularity <= 0:
            raise RuntimeError(f"Invalid fabric allocation granularity: {granularity}")

        err, handle = cuda.cuMemCreate(granularity, prop, flags=0)
        if err in unsupported:
            logger.info(
                f"[MnnvlMemory] dev {dev_id} fabric cuMemCreate unsupported ({err}); "
                "using POSIX file descriptors."
            )
            return False
        _check_cu_result(err)
        imported = None
        probe_failed = False
        try:
            err, exported = cuda.cuMemExportToShareableHandle(
                handle,
                cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
                0,
            )
            if err in unsupported:
                logger.info(
                    f"[MnnvlMemory] dev {dev_id} fabric export unsupported ({err}); "
                    "using POSIX file descriptors."
                )
                return False
            _check_cu_result(err)
            err, imported = cuda.cuMemImportFromShareableHandle(
                exported.data,
                cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
            )
            if err in unsupported:
                logger.info(
                    f"[MnnvlMemory] dev {dev_id} fabric import unsupported ({err}); "
                    "using POSIX file descriptors."
                )
                return False
            _check_cu_result(err)
            return True
        except BaseException:
            probe_failed = True
            raise
        finally:
            release_errors = []
            for release_handle in (imported, handle):
                if release_handle is None:
                    continue
                try:
                    _check_cu_result(cuda.cuMemRelease(release_handle))
                except RuntimeError as release_error:
                    release_errors.append(release_error)
            if release_errors:
                if probe_failed:
                    for release_error in release_errors:
                        logger.warning(
                            f"[MnnvlMemory] Failed to release fabric probe handle: {release_error}"
                        )
                else:
                    raise release_errors[0]

    @staticmethod
    def _build_allocation_prop(dev_id: int, *, use_fabric: bool) -> cuda.CUmemAllocationProp:
        location = cuda.CUmemLocation()
        location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        location.id = dev_id
        allocation_prop = cuda.CUmemAllocationProp()
        allocation_prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        allocation_prop.requestedHandleTypes = (
            cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            if use_fabric
            else cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        allocation_prop.location = location
        return allocation_prop

    @classmethod
    def _agree_on_allocation_prop(cls, comm: Any, dev_id: int) -> cuda.CUmemAllocationProp:
        """Collectively agree on FABRIC vs POSIX_FD handle type and validate locality."""
        use_fabric, _ = agree_on_peer_handle_type(
            comm,
            lambda: (
                cls.get_allocation_prop(dev_id).requestedHandleTypes
                == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            ),
            label="MNNVL",
        )
        return cls._build_allocation_prop(dev_id, use_fabric=use_fabric)

    @classmethod
    def get_allocation_prop(cls, dev_id: int) -> cuda.CUmemAllocationProp:
        """Return rank-local allocation properties for ``dev_id``.

        This probe is rank-local. Callers choosing a group-wide transport should
        use :meth:`_agree_on_allocation_prop` or :func:`agree_on_peer_handle_type`.
        """
        arch = platform.machine().lower()
        is_on_aarch64 = "aarch64" in arch
        use_fabric = is_on_aarch64 and cls._supports_fabric_handle(dev_id)
        return cls._build_allocation_prop(dev_id, use_fabric=use_fabric)

    @classmethod
    def get_allocation_granularity(
        cls, dev_id: int, allocation_prop: Optional[cuda.CUmemAllocationProp] = None
    ) -> int:
        if allocation_prop is None and cls.allocation_granularity != 0:
            return cls.allocation_granularity
        if allocation_prop is None:
            allocation_prop = cls.get_allocation_prop(dev_id)
        option = cuda.CUmemAllocationGranularity_flags(
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        )
        granularity = _check_cu_result(
            cuda.cuMemGetAllocationGranularity(prop=allocation_prop, option=option)
        )
        cls.allocation_granularity = granularity
        return granularity

    @classmethod
    def new_mnnvl_memory_address(cls, mapping: Mapping, size: int):
        page_count = (size + MnnvlMemory.fabric_page_size - 1) // MnnvlMemory.fabric_page_size
        current_rank_stride = page_count * MnnvlMemory.fabric_page_size
        logger.info(f"[{cls.__name__}] creating address with stride={current_rank_stride}")
        comm = cls.get_comm(mapping)
        comm_size = comm.Get_size()
        address_size = current_rank_stride * comm_size
        ptr = _check_cu_result(
            cuda.cuMemAddressReserve(address_size, MnnvlMemory.fabric_page_size, 0, 0)
        )
        cls.current_start_address = int(ptr)
        cls.current_rank_stride = current_rank_stride
        cls.current_mem_offset = 0
        cls.current_address_comm_size = comm_size

    @classmethod
    def _address_window_fits(cls, aligned_size: int, comm_size: int) -> bool:
        """Whether the reserved address range can host one more allocation.

        A reservation is one slot of current_rank_stride bytes per rank of the communicator
        that asked for it (see new_mnnvl_memory_address), so fitting is not only about the
        bytes left in a slot: an allocation made for a communicator of a different size
        must not share it. A larger one would map its extra ranks past the end of the range
        (_create_and_map_handles walks rank_stride * rank for every rank of the current
        communicator), and either size mixed into one range would leave
        close_mnnvl_memory() computing the range's length from whichever allocation happens
        to close last, while cuMemAddressFree requires the exact length that was reserved.
        """
        return (
            cls.current_mem_offset + aligned_size <= cls.current_rank_stride
            and comm_size == cls.current_address_comm_size
        )

    @classmethod
    def _create_and_map_handles(
        cls,
        comm,
        aligned_size: int,
        start_address: int,
        rank_stride: int,
        address_offset: int,
        *,
        use_fabric: bool,
    ) -> List[Any]:
        local_handle = None
        exported_handle = None
        pidfds = []
        remote_fds = []
        mem_handles = [None] * comm.Get_size()
        mapped_rank_ptrs = []
        is_fabric = False
        try:
            local_error = None
            local_handle_data = None
            resolved_prop: Optional[cuda.CUmemAllocationProp] = None
            local_pid = None
            try:
                dev_id = int(_check_cu_result(cuda.cuCtxGetDevice()))
                assert dev_id == MnnvlMemory.dev_id, (
                    f"Different dev_id found dev_id={dev_id} but "
                    f"MnnvlMemory.dev_id={MnnvlMemory.dev_id}"
                )
                resolved_prop = cls._build_allocation_prop(dev_id, use_fabric=use_fabric)
                is_fabric = (
                    resolved_prop.requestedHandleTypes
                    == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                )
                local_handle = _check_cu_result(
                    cuda.cuMemCreate(aligned_size, resolved_prop, flags=0)
                )
                exported_handle = _check_cu_result(
                    cuda.cuMemExportToShareableHandle(
                        local_handle, resolved_prop.requestedHandleTypes, 0
                    )
                )
                local_handle_data = exported_handle.data if is_fabric else int(exported_handle)
                local_pid = os.getpid()
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"

            exported_by_rank = _checkpoint_allgather(
                comm,
                {
                    "error": local_error,
                    "handle": local_handle_data,
                    "is_fabric": is_fabric,
                    "pid": local_pid,
                    "host_info": peer_host_info(),
                    "pid_ns": _pid_namespace_id(),
                },
                operation="handle export",
            )
            export_errors = [
                f"rank {rank}: {payload['error']}"
                for rank, payload in enumerate(exported_by_rank)
                if payload["error"] is not None
            ]
            if export_errors:
                raise RuntimeError(
                    "MNNVL handle export failed before mapping:\n" + "\n".join(export_errors)
                )
            fabric_modes = {payload["is_fabric"] for payload in exported_by_rank}
            if len(fabric_modes) != 1:
                raise RuntimeError("MNNVL ranks selected inconsistent shareable handle types")
            is_fabric = fabric_modes.pop()
            if is_fabric:
                all_handles_data = [payload["handle"] for payload in exported_by_rank]
            else:
                if not _same_host_posix_peers(
                    [payload["host_info"] for payload in exported_by_rank]
                ):
                    raise RuntimeError(
                        "MNNVL POSIX file descriptor sharing requires all ranks on the same "
                        "host, but communicator ranks span multiple hosts."
                    )
                _validate_posix_pid_namespaces(
                    [payload["pid_ns"] for payload in exported_by_rank], "MNNVL"
                )
                all_exported_fds = [payload["handle"] for payload in exported_by_rank]
                all_pids = [payload["pid"] for payload in exported_by_rank]
                syscall = ctypes.CDLL(None, use_errno=True).syscall
                fd_import_error = None
                fd_import_errno = None
                try:
                    for pid in all_pids:
                        pidfd = syscall(434, pid, 0)
                        if pidfd < 0:
                            err = ctypes.get_errno()
                            fd_import_errno = err
                            raise RuntimeError(
                                f"pidfd_open({pid}) failed with errno {err}: {os.strerror(err)}"
                            )
                        pidfds.append(pidfd)
                    for pidfd, fd in zip(pidfds, all_exported_fds):
                        remote_fd = syscall(438, pidfd, fd, 0)
                        if remote_fd < 0:
                            err = ctypes.get_errno()
                            fd_import_errno = err
                            error_msg = (
                                f"pidfd_getfd(pidfd={pidfd}, fd={fd}) failed with errno "
                                f"{err}: {os.strerror(err)}."
                            )
                            if err == errno.EPERM:
                                error_msg += (
                                    " Permission denied. If running in a container, try adding "
                                    "--cap-add=SYS_PTRACE to your docker run command."
                                )
                            elif err == errno.ENOSYS:
                                error_msg += (
                                    " This may be due to kernel version (requires Linux 5.6+)."
                                )
                            raise RuntimeError(error_msg)
                        remote_fds.append(remote_fd)
                except Exception as error:
                    fd_import_error = f"{type(error).__name__}: {error}"

                fd_import_errors = _checkpoint_allgather(
                    comm,
                    (fd_import_error, fd_import_errno),
                    operation="POSIX file descriptor import readiness",
                )
                failed_ranks = [
                    f"rank {rank}: {entry[0]}"
                    for rank, entry in enumerate(fd_import_errors)
                    if entry[0] is not None
                ]
                if failed_ranks:
                    can_fallback_to_scm = exported_handle is not None and all(
                        entry[1] in (errno.EPERM, errno.ENOSYS)
                        for entry in fd_import_errors
                        if entry[0] is not None
                    )
                    if can_fallback_to_scm:
                        for pidfd in pidfds:
                            try:
                                os.close(pidfd)
                            except OSError:
                                pass
                        pidfds.clear()
                        for fd in remote_fds:
                            try:
                                os.close(fd)
                            except OSError:
                                pass
                        remote_fds.clear()
                        try:
                            remote_fds = exchange_posix_fd_via_scm_rights(
                                comm, int(exported_handle), all_pids
                            )
                        except TimeoutError:
                            raise
                        except Exception as scm_error:
                            raise RuntimeError(
                                "MNNVL POSIX file descriptor import failed on one or more ranks:\n"
                                + "\n".join(failed_ranks)
                                + f"\nUnix socket SCM_RIGHTS fallback also failed: {scm_error}"
                            ) from scm_error
                    else:
                        raise RuntimeError(
                            "MNNVL POSIX file descriptor import failed on one or more ranks:\n"
                            + "\n".join(failed_ranks)
                        )
                all_handles_data = remote_fds

            assert resolved_prop is not None
            access_desc = cuda.CUmemAccessDesc()
            access_desc.location = resolved_prop.location
            access_desc.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            for rank, handle_data in enumerate(all_handles_data):
                rank_ptr = start_address + rank_stride * rank + address_offset
                handle = (
                    local_handle
                    if rank == comm.Get_rank()
                    else _check_cu_result(
                        cuda.cuMemImportFromShareableHandle(
                            handle_data, resolved_prop.requestedHandleTypes
                        )
                    )
                )
                mem_handles[rank] = handle
                _check_cu_result(cuda.cuMemMap(rank_ptr, aligned_size, 0, handle, 0))
                mapped_rank_ptrs.append(rank_ptr)
                _check_cu_result(cuda.cuMemSetAccess(rank_ptr, aligned_size, [access_desc], 1))
            return mem_handles
        except BaseException:
            for rank_ptr in reversed(mapped_rank_ptrs):
                try:
                    _check_cu_result(cuda.cuMemUnmap(rank_ptr, aligned_size))
                except RuntimeError as error:
                    logger.warning(f"Failed to unmap incomplete MNNVL allocation: {error}")

            handles_to_release = [handle for handle in mem_handles if handle is not None]
            if local_handle is not None and mem_handles[comm.Get_rank()] is None:
                handles_to_release.append(local_handle)
            for handle in handles_to_release:
                try:
                    _check_cu_result(cuda.cuMemRelease(handle))
                except RuntimeError as error:
                    logger.warning(f"Failed to release incomplete MNNVL allocation: {error}")
            raise
        finally:
            for pidfd in pidfds:
                try:
                    os.close(pidfd)
                except OSError as error:
                    logger.warning(f"Failed to close MNNVL pidfd: {error}")
            for remote_fd in remote_fds:
                if remote_fd < 0:
                    continue
                try:
                    os.close(remote_fd)
                except OSError as error:
                    logger.warning(f"Failed to close imported MNNVL file descriptor: {error}")
            if not is_fabric and exported_handle is not None:
                try:
                    os.close(int(exported_handle))
                except OSError as error:
                    logger.warning(f"Failed to close exported MNNVL file descriptor: {error}")

    @classmethod
    def open_mnnvl_memory(cls, mapping: Mapping, size: int):
        # Ensure MnnvlMemory is initialized (for dev_id and allocation_granularity)
        MnnvlMemory.initialize()

        dev = _check_cu_result(cuda.cuCtxGetDevice())
        dev_id = int(dev)
        if MnnvlMemory.dev_id is None:
            MnnvlMemory.dev_id = dev_id
        assert dev_id == MnnvlMemory.dev_id, (
            f"Different dev_id found dev_id={dev_id} but MnnvlMemory.dev_id={MnnvlMemory.dev_id}"
        )
        comm = cls.get_comm(mapping)
        comm_rank = comm.Get_rank()
        comm_size = comm.Get_size()
        comm_membership = tuple(int(rank) for rank in comm.allgather(mapping.rank))
        if len(comm_membership) != comm_size:
            raise RuntimeError(
                "MNNVL communicator membership size does not match its rank count: "
                f"{len(comm_membership)} != {comm_size}"
            )
        allocation_prop = cls._agree_on_allocation_prop(comm, dev_id)
        gran_error = None
        granularity = 0
        try:
            granularity = cls.get_allocation_granularity(dev_id, allocation_prop=allocation_prop)
        except Exception as error:
            gran_error = f"{type(error).__name__}: {error}"
        geometry_reports = _checkpoint_allgather(
            comm,
            (size, granularity, gran_error),
            operation="allocation geometry",
        )
        assert len(geometry_reports) == comm_size
        gran_errors = [
            f"rank {rank}: {err}"
            for rank, (_req_size, _gran, err) in enumerate(geometry_reports)
            if err is not None
        ]
        if gran_errors:
            raise RuntimeError(
                "MNNVL allocation granularity query failed on one or more ranks:\n"
                + "\n".join(gran_errors)
            )
        all_rank_allocate_sizes = [req_size for req_size, _gran, _err in geometry_reports]
        assert all(x == size for x in all_rank_allocate_sizes), "Not all rank allocating same size."
        all_granularities = [int(gran) for _req_size, gran, _err in geometry_reports]
        if any(gran <= 0 for gran in all_granularities):
            raise RuntimeError(f"Invalid MNNVL allocation granularities: {all_granularities}")
        common_granularity = math.lcm(*all_granularities)
        aligned_size = (size + common_granularity - 1) // common_granularity * common_granularity

        previous_address_state = (
            cls.current_start_address,
            cls.current_rank_stride,
            cls.current_mem_offset,
            cls.current_address_comm_size,
        )
        reserved_new_address = not cls._address_window_fits(aligned_size, comm_size)
        if reserved_new_address:
            cls.new_mnnvl_memory_address(mapping, aligned_size)

        assert cls._address_window_fits(aligned_size, comm_size)

        agreed_use_fabric = (
            allocation_prop.requestedHandleTypes
            == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        )
        try:
            mem_handles = cls._create_and_map_handles(
                comm,
                aligned_size,
                cls.current_start_address,
                cls.current_rank_stride,
                cls.current_mem_offset,
                use_fabric=agreed_use_fabric,
            )
        except BaseException:
            if reserved_new_address:
                try:
                    device_ptr = cuda.CUdeviceptr(cls.current_start_address)
                    _check_cu_result(
                        cuda.cuMemAddressFree(device_ptr, comm_size * cls.current_rank_stride)
                    )
                except RuntimeError as error:
                    logger.warning(f"cuMemAddressFree failed during error cleanup: {error}")
                else:
                    (
                        cls.current_start_address,
                        cls.current_rank_stride,
                        cls.current_mem_offset,
                        cls.current_address_comm_size,
                    ) = previous_address_state
            raise
        ptr = cls.current_start_address + cls.current_mem_offset
        stride = cls.current_rank_stride
        cls.allocated_map[ptr] = _MnnvlAllocationRecord(
            comm=comm,
            comm_size=comm_size,
            comm_rank=comm_rank,
            comm_membership=comm_membership,
            comm_signature=cls.comm_layout_signature(mapping),
            aligned_size=aligned_size,
            mem_handles=mem_handles,
            start_address=cls.current_start_address,
            rank_stride=cls.current_rank_stride,
            address_offset=cls.current_mem_offset,
            use_fabric=agreed_use_fabric,
        )
        cls.address_refcnt[cls.current_start_address] = (
            cls.address_refcnt.get(cls.current_start_address, 0) + 1
        )

        cls.current_mem_offset += aligned_size
        return ptr, stride

    @classmethod
    def close_mnnvl_memory(cls, ptr: int):
        record = cls.allocated_map[ptr]
        if record.state not in (
            _MnnvlAllocationState.MAPPED,
            _MnnvlAllocationState.UNMAPPED,
        ):
            logger.warning(
                f"Skipping cleanup of MNNVL allocation in terminal state {record.state.value}"
            )
            return
        cls.allocated_map.pop(ptr)
        if record.state is _MnnvlAllocationState.MAPPED:
            cls._unmap_and_release_handles(record)
        cls.address_refcnt[record.start_address] -= 1

        if cls.address_refcnt[record.start_address] == 0:
            cls.address_refcnt.pop(record.start_address)
            device_ptr = cuda.CUdeviceptr(record.start_address)
            # cuMemAddressFree wants the exact length that was reserved. Taking it from this
            # record is sound because _address_window_fits() only lets allocations share a
            # range when their communicators agree on size.
            _check_cu_result(
                cuda.cuMemAddressFree(device_ptr, record.comm_size * record.rank_stride)
            )
            if record.start_address == cls.current_start_address:
                cls.current_start_address = 0
                cls.current_rank_stride = 0
                cls.current_mem_offset = 0
                cls.current_address_comm_size = 0

    @classmethod
    def _unmap_and_release_handles(cls, record: _MnnvlAllocationRecord) -> None:
        first_error = None
        for rank in range(record.comm_size):
            rank_ptr = record.start_address + rank * record.rank_stride + record.address_offset
            try:
                _check_cu_result(cuda.cuMemUnmap(rank_ptr, record.aligned_size))
            except RuntimeError as error:
                if first_error is None:
                    first_error = error
                continue
            try:
                _check_cu_result(cuda.cuMemRelease(record.mem_handles[rank]))
            except RuntimeError as error:
                if first_error is None:
                    first_error = error
            else:
                record.mem_handles[rank] = None
        if first_error is not None:
            raise first_error

    def checkpoint_prepare(self) -> None:
        """Detach local backing handles while retaining graph-visible VA.

        The engine checkpoint coordinator is responsible for quiescing and
        invoking this operation on every rank. No collective follows the CUDA
        mutation, so a local failure cannot strand peers in a trailing barrier.
        """
        cls = type(self)
        record = cls.allocated_map[self.ptr]
        if record.state is _MnnvlAllocationState.UNMAPPED:
            return
        if record.state is not _MnnvlAllocationState.MAPPED:
            raise RuntimeError(f"Cannot prepare MNNVL allocation in {record.state.value} state")
        record.state = _MnnvlAllocationState.PREPARING
        try:
            torch.cuda.synchronize()
            cls._unmap_and_release_handles(record)
            record.mem_handles = [None] * record.comm_size
        except BaseException:
            record.state = _MnnvlAllocationState.BROKEN
            raise
        record.state = _MnnvlAllocationState.UNMAPPED

    def checkpoint_fail_closed(self) -> None:
        """Make a timed-out checkpoint allocation terminal.

        A timeout means ranks may have reached different checkpoint phases.
        The allocation must not be reused by a later checkpoint attempt.
        """
        record = type(self).allocated_map[self.ptr]
        record.state = _MnnvlAllocationState.BROKEN
        record.pending_comm = None

    def checkpoint_restore(self, comm: MnnvlCheckpointCommunicator) -> bool:
        """Remap fresh handles while keeping data-path access disabled."""
        cls = type(self)
        record = cls.allocated_map[self.ptr]
        if record.state is _MnnvlAllocationState.MAPPED:
            return False
        if record.state is not _MnnvlAllocationState.UNMAPPED:
            raise RuntimeError(f"Cannot restore MNNVL allocation in {record.state.value} state")
        comm_size = comm.Get_size()
        comm_rank = comm.Get_rank()
        if comm_size != record.comm_size or comm_rank != record.comm_rank:
            raise RuntimeError(
                "Cannot restore MNNVL memory with a communicator that differs from "
                "the graph-visible allocation layout: "
                f"rank/size {comm_rank}/{comm_size} != "
                f"{record.comm_rank}/{record.comm_size}"
            )
        try:
            comm_membership = tuple(
                int(rank)
                for rank in _checkpoint_allgather(
                    comm,
                    self.mapping.rank,
                    operation="communicator membership",
                )
            )
        except BaseException:
            self.checkpoint_fail_closed()
            raise
        if comm_membership != record.comm_membership:
            raise RuntimeError(
                "Cannot restore MNNVL memory with a communicator whose ordered "
                "membership differs from the graph-visible allocation layout: "
                f"{comm_membership} != {record.comm_membership}"
            )
        record.state = _MnnvlAllocationState.RESTORING
        local_error = None
        try:
            torch.cuda.synchronize()
            record.mem_handles = cls._create_and_map_handles(
                comm,
                record.aligned_size,
                record.start_address,
                record.rank_stride,
                record.address_offset,
                use_fabric=record.use_fabric,
            )
        except TimeoutError:
            record.state = _MnnvlAllocationState.BROKEN
            raise
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        except BaseException:
            self._checkpoint_restore_failed()
            raise

        try:
            restore_errors = _checkpoint_allgather(
                comm,
                local_error,
                operation="mapping readiness",
            )
        except BaseException:
            self._checkpoint_restore_failed()
            raise
        failed_ranks = [
            f"rank {rank}: {error}"
            for rank, error in enumerate(restore_errors)
            if error is not None
        ]
        if failed_ranks:
            self._checkpoint_restore_failed()
            raise RuntimeError(
                "MNNVL checkpoint restore failed on one or more ranks:\n" + "\n".join(failed_ranks)
            )
        record.pending_comm = comm
        return True

    def _checkpoint_restore_complete(self) -> None:
        """Publish a restored allocation after frontend protocol readiness."""
        record = type(self).allocated_map[self.ptr]
        if record.state is not _MnnvlAllocationState.RESTORING:
            raise RuntimeError(f"Cannot complete MNNVL restore in {record.state.value} state")
        if record.pending_comm is None:
            raise RuntimeError("Cannot complete MNNVL restore without a replacement communicator")
        record.comm = record.pending_comm
        # Publish the replacement communicator together with the layout it serves.
        # checkpoint_restore() validates the incoming communicator against this record
        # alone (same size, rank and ordered membership), never against the class cache,
        # which may since have been rebuilt for a different layout; setting comm while
        # comm_signature still described that other layout would make get_comm() report a
        # hit for it and hand this communicator out instead. An empty record signature
        # clears the cache signature so the next get_comm() splits again rather than
        # matching anything. The displaced communicator is dropped without Free(),
        # because MPI_Comm_free is collective and this path is per-allocation.
        type(self).comm = record.comm
        type(self).comm_signature = record.comm_signature or None
        record.pending_comm = None
        record.state = _MnnvlAllocationState.MAPPED

    def _checkpoint_restore_failed(self) -> None:
        """Make a failed frontend restore terminal and fail closed."""
        record = type(self).allocated_map[self.ptr]
        if record.state is _MnnvlAllocationState.RESTORING:
            for rank, handle in enumerate(record.mem_handles):
                if handle is None:
                    continue
                rank_ptr = record.start_address + rank * record.rank_stride + record.address_offset
                try:
                    _check_cu_result(cuda.cuMemUnmap(rank_ptr, record.aligned_size))
                except RuntimeError as error:
                    logger.warning(
                        f"Failed to unmap unpublished MNNVL restore for rank {rank}: {error}"
                    )
                try:
                    _check_cu_result(cuda.cuMemRelease(handle))
                except RuntimeError as error:
                    logger.warning(
                        "Failed to release unpublished MNNVL restore handle "
                        f"for rank {rank}: {error}"
                    )
                else:
                    record.mem_handles[rank] = None
            record.state = _MnnvlAllocationState.BROKEN
            record.pending_comm = None

    @staticmethod
    def _nvml_device_handle(dev_id: int):
        from tensorrt_llm._torch.utils import get_device_uuid

        return pynvml.nvmlDeviceGetHandleByUUID(get_device_uuid(dev_id))

    @staticmethod
    @functools.cache
    def support_nvlink(dev_id: int, need_all_up: bool = True):
        # Do not rely on other modules having initialized NVML as an import side effect.
        MnnvlMemory._ensure_nvml_initialized()
        handle = MnnvlMemory._nvml_device_handle(dev_id)
        link_count = pynvml.NVML_NVLINK_MAX_LINKS
        active_links = 0
        available_links = 0
        rejected_links = 0
        for link_idx in range(link_count):
            try:
                if not pynvml.nvmlDeviceGetNvLinkCapability(
                    handle, link_idx, pynvml.NVML_NVLINK_CAP_P2P_SUPPORTED
                ):
                    continue
                # NVML_NVLINK_MAX_LINKS is an upper bound over all architectures
                # and the capability query answers for every index within it.
                # Only the state query rejects the indices past this GPU's own
                # link count, so a link counts as available once its state reads.
                is_active = pynvml.nvmlDeviceGetNvLinkState(handle, link_idx)
            except (pynvml.NVMLError_NotSupported, pynvml.NVMLError_InvalidArgument):
                rejected_links += 1
                continue
            available_links += 1
            if is_active:
                active_links += 1
        supported = (
            active_links == available_links and available_links > 0
            if need_all_up
            else available_links > 0
        )
        logger.info(
            f"[MnnvlMemory] dev {dev_id} NVLink: {active_links}/{available_links} links up "
            f"({link_count - rejected_links} of {link_count} link indices accepted "
            "by the driver), "
            f"need_all_up={need_all_up}, supported={supported}"
        )
        return supported

    @staticmethod
    @functools.cache
    def _is_pcie_nvl_sku(dev_id: int) -> bool:
        """Return whether visible H100/H200 GPUs form PCIe-connected NVLink islands."""
        # H100/H200 NVL PCIe SKUs bond GPUs into local NVLink islands joined
        # only through PCIe/SYS. Per-device NVLink state therefore cannot
        # distinguish them from an NVSwitch fabric.
        device_name = torch.cuda.get_device_name(dev_id).upper()
        # NVML may report SYSTEM between peers on later NVSwitch platforms, so
        # use this fallback only for the affected Hopper SKUs.
        if not any(sku in device_name for sku in ("H100", "H200")):
            return False

        if " NVL" in device_name:
            return True

        try:
            MnnvlMemory._ensure_nvml_initialized()
            self_handle = MnnvlMemory._nvml_device_handle(dev_id)
            self_index = pynvml.nvmlDeviceGetIndex(self_handle)
            for peer_id in range(pynvml.nvmlDeviceGetCount()):
                if peer_id == self_index:
                    continue
                peer_handle = pynvml.nvmlDeviceGetHandleByIndex(peer_id)
                if (
                    pynvml.nvmlDeviceGetTopologyCommonAncestor(self_handle, peer_handle)
                    == pynvml.NVML_TOPOLOGY_SYSTEM
                ):
                    # SYSTEM is only a distance classification. A dual-socket
                    # HGX can still provide NVLink P2P to such a peer through
                    # NVSwitch. Split islands instead have local NVLink but no
                    # NVLink P2P path to the SYSTEM peer.
                    p2p_status = pynvml.nvmlDeviceGetP2PStatus(
                        self_handle,
                        peer_handle,
                        pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                    )
                    if p2p_status != pynvml.NVML_P2P_STATUS_OK:
                        return MnnvlMemory.support_nvlink(dev_id, need_all_up=False)
        except pynvml.NVMLError:
            return False
        return False

    @staticmethod
    def supports_mnnvl() -> bool:
        # TODO:
        # We check if it has all NVLink up now.
        # But it is not equivalent to MNNVL support.
        # May need better support check.
        # SM120/121 (RTX PRO 6000 Blackwell) lack NVSwitch fabric; MNNVL-class
        # all-to-all kernels deadlock there even when local NVLink bridges
        # report up.
        if is_sm_120f():
            return False
        dev_id = torch.cuda.current_device()
        if MnnvlMemory._is_pcie_nvl_sku(dev_id):
            return False
        support_nvlink_and_all_up = MnnvlMemory.support_nvlink(dev_id, True)
        return support_nvlink_and_all_up


class HelixCpMnnvlMemory(MnnvlMemory):
    """MNNVL memory management for Helix context parallel (CP) operations.

    Per-class state (current_mem_offset, comm, allocated_map, etc.) is automatically
    initialized via __init_subclass__ in the parent class, ensuring this class has
    its own isolated state separate from MnnvlMemory.
    """

    @classmethod
    def comm_process_group(cls, mapping: Mapping) -> Optional[Any]:
        """ProcessGroup equivalent of comm_split_color_key for the non-MPI path."""
        return mapping.cp_group_pg

    @classmethod
    def comm_split_color_key(cls, mapping: Mapping) -> tuple[int, int]:
        """Group ranks by PP+TP, ordering each group by CP rank."""
        return (
            mapping.pp_rank * mapping.tp_size + mapping.tp_rank,
            mapping.cp_rank,
        )


class TpMnnvlMemory(MnnvlMemory):
    """MNNVL memory shared by the ranks of a tensor-parallel group (ordered by TP rank).

    Per-class state is separate from MnnvlMemory's, as for HelixCpMnnvlMemory.
    """

    @classmethod
    def comm_process_group(cls, mapping: Mapping) -> Optional[Any]:
        """ProcessGroup equivalent of comm_split_color_key for the non-MPI path."""
        return mapping.tp_group_pg

    @classmethod
    def comm_split_color_key(cls, mapping: Mapping) -> tuple[int, int]:
        """Group ranks by PP+CP, ordering each group by TP rank."""
        return (
            mapping.pp_rank * mapping.cp_size + mapping.cp_rank,
            mapping.tp_rank,
        )


class EpMnnvlMemory(MnnvlMemory):
    """MNNVL memory shared by the ranks of a MoE expert-parallel group, ordered by EP rank.

    Per-class state is separate from MnnvlMemory's, as for HelixCpMnnvlMemory.
    """

    @classmethod
    def comm_process_group(cls, mapping: Mapping) -> Optional[Any]:
        """ProcessGroup equivalent of comm_split_color_key for the non-MPI path."""
        return mapping.moe_ep_group_pg

    @classmethod
    def comm_split_color_key(cls, mapping: Mapping) -> tuple[int, int]:
        """Group ranks by PP, CP, MoE TP and MoE cluster, ordering each group by EP rank."""
        color = (mapping.pp_rank * mapping.cp_size + mapping.cp_rank) * mapping.moe_tp_size
        color = (color + mapping.moe_tp_rank) * mapping.moe_cluster_size + mapping.moe_cluster_rank
        return color, mapping.moe_ep_rank


def init_helix_cp_comm(mapping: Mapping) -> None:
    """Pre-initialize the Helix CP communicator.

    This function MUST be called during model initialization when all ranks
    are synchronized (before any PP pipeline divergence). The MPI Split operation
    is collective and requires all ranks in the communicator to participate.

    In PP (pipeline parallel) mode, different PP stages execute different parts
    of the model at different times. If the communicator is initialized lazily
    during the first forward pass, ranks in different PP stages may not reach
    the Split operation at the same time, causing a deadlock.

    Args:
        mapping: The mapping object containing parallelism configuration.
    """
    if mapping.has_cp_helix() and not mapping.cp_config.get("use_nccl_for_alltoall", True):
        HelixCpMnnvlMemory.get_comm(mapping)
