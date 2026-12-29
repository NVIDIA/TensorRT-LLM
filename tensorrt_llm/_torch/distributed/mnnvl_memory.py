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
import ctypes
import errno
import functools
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, List, NoReturn, Optional, Protocol

import msgpack
import numpy as np
import pynvml
import torch

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

from torch.utils._mode_utils import no_dispatch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._utils import is_sm_120f, mpi_comm, mpi_disabled
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from .peer_buffers import _PeerVote

    class _CpuBackend(Protocol):
        def barrier(self) -> torch.distributed.Work: ...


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
        backend: "_CpuBackend" = self._pg._get_backend(torch.device("cpu"))
        backend.barrier().wait()


_MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S = 20.0
_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S = 0.01
_MNNVL_CHECKPOINT_REQUEST_CLEANUP_TIMEOUT_S = 0.1
_MNNVL_CHECKPOINT_ALLGATHER_TAG = 31415
_MNNVL_DECISION_TAG = 31416
_MNNVL_CHECKPOINT_ORPHANED_REQUESTS: dict[int, list[Any]] = {}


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
    """Keep all incomplete MPI buffers alive even if cancellation fails."""
    key = id(requests)
    _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key] = requests
    for request in requests:
        if request is not None:
            try:
                request.Cancel()
            except Exception:
                pass  # Poll even when MPI refuses cancellation.

    deadline = time.monotonic() + min(
        _MNNVL_CHECKPOINT_REQUEST_CLEANUP_TIMEOUT_S, _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S
    )
    while True:
        pending = False
        for index, request in enumerate(requests):
            if request is None:
                continue
            try:
                if request.test()[0]:
                    requests[index] = None
                    continue
            except Exception:
                pass
            pending = True
        if not pending:
            del _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key]
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(_MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S)


def _checkpoint_allgather(
    comm: MnnvlCheckpointCommunicator,
    value: Any,
    *,
    operation: str,
) -> list[Any]:
    """Register fixed request slots before MPI can reference their buffers."""
    isend = getattr(comm, "isend", None)
    irecv = getattr(comm, "irecv", None)
    if isend is None or irecv is None:
        return comm.allgather(value)

    rank = comm.Get_rank()
    size = comm.Get_size()
    results: list[Any] = [None] * size
    results[rank] = value
    peers = tuple(peer for peer in range(size) if peer != rank)
    requests = [None] * (2 * len(peers))
    key = id(requests)
    _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key] = requests
    try:
        for index, peer in enumerate(peers):
            requests[index] = irecv(source=peer, tag=_MNNVL_CHECKPOINT_ALLGATHER_TAG)
        for index, peer in enumerate(peers, len(peers)):
            requests[index] = isend(value, dest=peer, tag=_MNNVL_CHECKPOINT_ALLGATHER_TAG)
        deadline = time.monotonic() + _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S
        while True:
            pending = False
            for index, request in enumerate(requests):
                if request is None:
                    continue
                ready, result = request.test()
                if ready:
                    requests[index] = None
                    if index < len(peers):
                        results[peers[index]] = result
                else:
                    pending = True
            if not pending:
                del _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key]
                return results
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for MNNVL checkpoint {operation} allgather")
            time.sleep(min(0.0001, _MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S))
    except BaseException:
        try:
            _cancel_checkpoint_requests(requests)
        except BaseException:
            pass  # The original registration still owns incomplete requests.
        raise


class MnnvlCollectiveError(RuntimeInitError):
    """Do not issue another operation on the failed communicator."""


class _MnnvlTimeout(MnnvlCollectiveError, TimeoutError):
    """A timeout requires the same worker teardown as other transport errors."""


class _MnnvlRefused(RuntimeError):
    """Direct allocation was declined and every rank confirmed cleanup."""


class _MnnvlCancelled(RuntimeInitError):
    """A live peer cancelled the current setup phase."""


class MnnvlRollbackError(RuntimeInitError):
    """The allocator could not release all resources after a setup failure."""


def _transport_failed(error: BaseException) -> bool:
    return isinstance(error, MnnvlCollectiveError) or isinstance(
        error.__cause__, MnnvlCollectiveError
    )


def _rollback_failed(
    failure: BaseException, error: BaseException, reserved: MnnvlRollbackError | None = None
) -> None:
    if not isinstance(failure, Exception):
        return
    if not isinstance(error, Exception):
        if _transport_failed(failure) and not isinstance(failure, MnnvlCollectiveError):
            raise error from failure.__cause__
        raise error from failure
    if _transport_failed(failure) or isinstance(failure, MnnvlRollbackError):
        return
    try:
        terminal = MnnvlRollbackError(f"{_describe(failure)}. Cleanup failed: {_describe(error)}")
    except Exception:
        if reserved is None:
            raise
        terminal = reserved
    except BaseException as interrupt:
        raise interrupt from failure
    try:
        raise terminal from failure
    finally:
        del terminal


class _UnconfirmedDecision(MnnvlCollectiveError):
    """A peer may have committed. Do not release its buffers."""


def _reduce_reports(rows, decide, context):
    if decide is None:
        return rows
    return decide(rows) if context is None else decide(rows, context)


class _GlooPacket:
    """Reserve both CPU views before a worker can export a native handle."""

    def __init__(self, vote: "_PeerVote") -> None:
        self.vote = vote
        self.packet = np.zeros(512, dtype=np.int64)
        self.rows = np.empty((vote.size, len(self.packet)), dtype=np.int64)
        with _disable_current_modes(), torch.inference_mode(False):
            self.send = torch.from_numpy(self.packet)
            self.recv = torch.from_numpy(self.rows.reshape(-1))

    def pack(self, value: Any) -> None:
        # Length zero identifies a scalar. Clear old handles before reuse.
        self.packet.fill(0)
        if isinstance(value, int):
            self.packet[1] = value
            return
        data = msgpack.packb(value, use_bin_type=True)
        payload = self.packet[1:].view(np.uint8)
        if len(data) > payload.size:
            raise ValueError("MNNVL setup payload is too large")
        self.packet[0] = len(data)
        payload[: len(data)] = np.frombuffer(data, dtype=np.uint8)

    def gather(self) -> None:
        with no_dispatch():
            torch.distributed.all_gather_into_tensor(self.recv, self.send, group=self.vote.pg)

    def unpack(self) -> list[Any]:
        decoded = []
        for row in self.rows:
            length = int(row[0])
            if length == 0:
                decoded.append(int(row[1]))
                continue
            payload = row[1:].view(np.uint8)
            if not 0 < length <= payload.size:
                raise ValueError("Invalid MNNVL setup payload length")
            decoded.append(msgpack.unpackb(payload[:length], raw=False, use_list=False))
        return decoded


def _process_group_exchange(comm: ProcessGroupComm, value: Any, decide, context=None, record=None):
    """Confirm local decoding before a checkpoint or frontend can use the result."""
    from .peer_buffers import _PeerVote

    packet = record.packet if record is not None else None
    vote = _PeerVote(comm) if packet is None else packet.vote
    error = result = None
    try:
        try:
            if packet is None or len(packet.rows) != vote.size:
                packet = _GlooPacket(vote)
            packet.pack(value)
            if record is not None:
                record.packet = packet
        except BaseException as exc:
            error = exc
        if vote.decide(1 if error is None else -1, error) < 0:
            if error is not None:
                raise error
            raise RuntimeError("A peer could not prepare the MNNVL packet")
        assert packet is not None
        packet.gather()
        try:
            result = _reduce_reports(packet.unpack(), decide, context)
        except BaseException as exc:
            error = exc
        if record is not None:
            record.accepting = error is None
        if vote.decide(1 if error is None else -1, error) > 0:
            return result
        if record is not None:
            record.accepting = False
        if error is not None:
            raise error
        raise RuntimeError("A peer could not decode MNNVL setup results")
    finally:
        del error


# Use only as a cause. Raising this shared instance would retain worker frames.
_TRANSPORT_FAILURE = MnnvlCollectiveError("MNNVL transport failed")


def _raise_transport(
    error: BaseException,
    operation: str,
    *,
    accepting: bool = False,
    record: "_MnnvlAllocationRecord | None" = None,
    saved: BaseException | None = None,
) -> NoReturn:
    """Preserve cancellation and transport identity if diagnostics fail."""
    try:
        if accepting:
            marker = record.marker if record else _UnconfirmedDecision("Unconfirmed MNNVL decision")
        elif isinstance(error, MnnvlCollectiveError):
            marker = error
        elif isinstance(error, TimeoutError):
            marker = _MnnvlTimeout(_describe(error))
        else:
            marker = MnnvlCollectiveError(f"MNNVL {operation} failed: {_describe(error)}")
    except BaseException as diagnostic:
        if saved is not None and not isinstance(saved, Exception):
            raise saved from _TRANSPORT_FAILURE
        if not isinstance(error, Exception):
            raise error from _TRANSPORT_FAILURE
        if not isinstance(diagnostic, Exception):
            raise diagnostic from _TRANSPORT_FAILURE
        if record is not None:
            raise record.transport_error from error
        raise error from _TRANSPORT_FAILURE
    if saved is not None and not isinstance(saved, Exception):
        raise saved from marker
    if not isinstance(error, Exception):
        raise error from marker
    if marker is error:
        raise error
    raise marker from error


def _allocation_allgather(
    comm: MnnvlCheckpointCommunicator,
    value: Any,
    *,
    operation: str,
    decide=None,
    context=None,
    bounded: bool = True,
    record: "_MnnvlAllocationRecord | None" = None,
) -> Any:
    """Confirm local processing before any worker can use the result.

    An explicit veto permits rollback. A timeout after acceptance requires the
    worker owner to terminate the group without releasing the mappings.
    """
    committing = False
    if record is not None:
        record.accepting = False
    try:
        if isinstance(comm, ProcessGroupComm):
            # Keep acceptance armed across the outer return as well.
            committing = record is None
            return _process_group_exchange(comm, value, decide, context, record)
        send = getattr(comm, "isend", None)
        receive = getattr(comm, "irecv", None)
        if send is None or receive is None:
            return _reduce_reports(comm.allgather(value), decide, context)

        rank = comm.Get_rank()
        size = comm.Get_size()
        peers = tuple(i for i in range(size) if i != rank)
        sends = tuple(enumerate(peers, len(peers)))
        pending = [None] * (2 * len(peers))
        key = id(pending)
        _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key] = pending
        for index, peer in enumerate(peers):
            pending[index] = receive(source=peer, tag=_MNNVL_DECISION_TAG)
        try:
            rows = _checkpoint_allgather(comm, value, operation=operation)
            result = _reduce_reports(rows, decide, context)
            deadline = time.monotonic() + _MNNVL_CHECKPOINT_COLLECTIVE_TIMEOUT_S
            for index, peer in sends:
                committing = True
                pending[index] = send(True, dest=peer, tag=_MNNVL_DECISION_TAG)
        except BaseException:
            if not committing:
                for index, peer in sends:
                    try:
                        pending[index] = send(False, dest=peer, tag=_MNNVL_DECISION_TAG)
                    except BaseException:
                        pass  # Attempt every peer. Never cancel a late veto.
            raise

        for index, request in enumerate(pending):
            if bounded:
                while True:
                    ready, accepted = request.test()
                    if ready:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for MNNVL confirmation")
                    time.sleep(min(0.0001, _MNNVL_CHECKPOINT_COLLECTIVE_POLL_INTERVAL_S))
            else:
                accepted = request.wait()
            pending[index] = None
            if index < len(peers) and not accepted:
                committing = False
                raise TimeoutError("A peer timed out during MNNVL setup")
        del _MNNVL_CHECKPOINT_ORPHANED_REQUESTS[key]
        return result
    except BaseException as error:
        _raise_transport(
            error,
            operation,
            accepting=committing or (record is not None and record.accepting),
            record=record,
        )


def _unconfirmed(error: BaseException) -> bool:
    return isinstance(error, _UnconfirmedDecision) or isinstance(
        error.__cause__, _UnconfirmedDecision
    )


def _readiness(error: BaseException | None) -> int:
    if error is None:
        return 1
    return 0 if isinstance(error, Exception) and not isinstance(error, RuntimeInitError) else -1


def _import_status(reports, record):
    status = min(reports)
    record.export_rejected = status < 1
    return status


def _mapping_status(reports: list[int], record: "_MnnvlAllocationRecord") -> int:
    status = min(reports)
    record.vetoed = status < 1
    if status < 0:
        record.unsafe = True
    return status


def _first_error(reports):
    return next((error for error in reports if error is not None), None)


def _describe(error: BaseException) -> str:
    try:
        return f"{type(error).__name__}: {error}"
    except Exception:
        return "MNNVL setup failed"


def _check_cu_result(cu_func_ret):
    if isinstance(cu_func_ret, tuple):
        cu_result = cu_func_ret[0]
        if cu_result != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(cu_result)
        if len(cu_func_ret) == 2:
            return cu_func_ret[1]
        elif len(cu_func_ret) > 2:
            return cu_func_ret[1:]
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
    # Parallel layout comm was split for, so _checkpoint_restore_complete() can publish a
    # replacement communicator together with the layout it serves. Defaults to empty for
    # records built without one, which only costs a redundant Split() later.
    comm_signature: tuple[int, ...] = ()
    state: _MnnvlAllocationState = _MnnvlAllocationState.MAPPED
    pending_comm: Any = None
    # Failed startup can retain only an imported mapping. That pins the VA
    # without necessarily retaining this rank's physical allocation.
    local_backing_uncertain: bool = True
    export_rejected: bool = False
    provisional_mapping: bool = False
    exported: Any = None
    export_pending: bool = False
    export_close_uncertain: bool = False
    # Reserve terminal signals in the layout phase. An error after export
    # must not require another allocation to report ownership or acceptance.
    marker: _UnconfirmedDecision = field(
        default_factory=lambda: _UnconfirmedDecision("Unconfirmed MNNVL mapping readiness")
    )
    rollback_error: MnnvlRollbackError = field(
        default_factory=lambda: MnnvlRollbackError("Uncertain MNNVL import or rollback")
    )
    transport_error: MnnvlCollectiveError = field(
        default_factory=lambda: MnnvlCollectiveError("MNNVL transport failed")
    )
    packet: _GlooPacket | None = None
    importing_rank: int | None = None
    pending_fds: tuple[list, list] | None = None
    accepting: bool = False
    unsafe: bool = False
    vetoed: bool = False
    key: int = field(init=False)

    def __post_init__(self) -> None:
        # Cleanup must not allocate another Python integer to find this entry.
        self.key = id(self)

    def drain_fds(self, pidfds, remote_fds) -> None:
        error = None
        # Retain ambiguous descriptors for accounting. Never retry close on
        # a descriptor number that the kernel could already have recycled.
        for slots in (pidfds, remote_fds):
            if slots is None:
                continue
            for index, fd in enumerate(slots):
                if fd is None:
                    continue
                try:
                    os.close(fd)
                except BaseException as exc:
                    if error is None or (
                        isinstance(error, Exception) and not isinstance(exc, Exception)
                    ):
                        error = exc
                else:
                    slots[index] = None
        if error is None:
            self.pending_fds = None
        else:
            self.unsafe = True
        if (
            not self.export_pending
            and self.exported is not None
            and not self.export_close_uncertain
        ):
            self.export_close_uncertain = True
            result = self.exported
            # CUDA returns (status, fd). Never retry an ambiguous close.
            try:
                if result[0] == cuda.CUresult.CUDA_SUCCESS:
                    os.close(result[1])
            except BaseException as exc:
                if error is None or (
                    isinstance(error, Exception) and not isinstance(exc, Exception)
                ):
                    error = exc
            else:
                self.exported = None
                MnnvlMemory._pending_exports.pop(self.key, None)
                self.export_close_uncertain = False
        if error is not None:
            try:
                raise error
            finally:
                del error


def _free_address_window(memory: type["MnnvlMemory"], record: _MnnvlAllocationRecord) -> None:
    base = record.start_address
    length = record.comm_size * record.rank_stride
    # Remove the window before the driver call. A failed release leaves its state unknown.
    if base == memory.current_start_address:
        memory.current_start_address = 0
        memory.current_rank_stride = 0
        memory.current_mem_offset = 0
        memory.current_address_comm_size = 0
    try:
        memory._pending_windows[record.key] = record
        _check_cu_result(cuda.cuMemAddressFree(cuda.CUdeviceptr(base), length))
        memory._pending_windows.pop(record.key)
    except BaseException:
        try:
            logger.warning(f"MNNVL failed to free address window base={base} size={length}")
        except Exception:
            pass
        raise


class MnnvlMemory:
    """MNNVL memory management for tensor parallel (TP) operations."""

    # Shared across all subclasses (global/device state).
    # Keep uncertain native resources until worker teardown. An exported
    # POSIX descriptor can still pin backing after VA rollback.
    _pending_exports: dict[int, _MnnvlAllocationRecord] = {}
    _pending_windows: dict[int, _MnnvlAllocationRecord] = {}
    _pending_imports: dict[int, _MnnvlAllocationRecord] = {}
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

    mapping: Mapping
    segment_size: int
    ptr: int
    rank_stride: int
    _release_disabled: bool = False
    _pending_publication: bool = False

    def __init__(
        self,
        mapping: Mapping,
        size: int,
        *,
        defer_release: bool = False,
        vote: "_PeerVote | None" = None,
    ) -> None:
        type(self).open_mnnvl_memory(
            mapping, size, owner=self, defer_release=defer_release, vote=vote
        )

    def publish(self) -> None:
        """Enable automatic release after the caller installs its workspace."""
        self._pending_publication = False

    def quarantine(self) -> None:
        """Disable automatic release when a peer may still access this mapping."""
        self._release_disabled = True

    def close(self) -> None:
        """Release this mapping once. A failed unmap must never be retried."""
        if self._release_disabled:
            return
        self._release_disabled = True
        if not type(self).close_mnnvl_memory(self.ptr):
            raise RuntimeError("MNNVL allocation remains in a terminal state")

    def __del__(self):
        if (
            sys is None
            or sys.is_finalizing()
            or self._release_disabled
            or self._pending_publication
        ):
            return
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
        # pynvml generates its exception classes from NVML status codes.
        except pynvml.NVMLError_Uninitialized:  # pyrefly: ignore[missing-attribute]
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
            try:
                cls.comm = mpi_comm().Split(color, key)
            except Exception as exc:
                raise MnnvlCollectiveError("Cannot split MNNVL communicator") from exc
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

    @classmethod
    def get_allocation_prop(cls, dev_id: int):
        location = cuda.CUmemLocation()
        location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        location.id = dev_id
        allocation_prop = cuda.CUmemAllocationProp()
        allocation_prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED

        # TODO: We differentiate FABRIC for GB200 (aarch64) and POSIX_FILE_DESCRIPTOR for BB200 (x86_64).
        # May need to find a better way to handle this.
        arch = platform.machine().lower()
        is_on_aarch64 = "aarch64" in arch
        if is_on_aarch64:
            allocation_prop.requestedHandleTypes = (
                cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            )
        else:
            allocation_prop.requestedHandleTypes = (
                cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
        allocation_prop.location = location
        return allocation_prop

    @classmethod
    def get_allocation_granularity(cls, dev_id: int):
        if cls.allocation_granularity != 0:
            return cls.allocation_granularity
        allocation_prop = cls.get_allocation_prop(dev_id)
        option = cuda.CUmemAllocationGranularity_flags(
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        )
        granularity = _check_cu_result(
            cuda.cuMemGetAllocationGranularity(prop=allocation_prop, option=option)
        )
        cls.allocation_granularity = granularity
        return cls.allocation_granularity

    @classmethod
    def new_mnnvl_memory_address(cls, mapping: Mapping, size: int):
        cls._reserve_window(size, cls.get_comm(mapping).Get_size())

    @classmethod
    def _reserve_window(
        cls, size: int, comm_size: int, record: _MnnvlAllocationRecord | None = None
    ) -> None:
        page_count = (size + MnnvlMemory.fabric_page_size - 1) // MnnvlMemory.fabric_page_size
        stride = page_count * MnnvlMemory.fabric_page_size
        logger.info(f"[{cls.__name__}] creating address with stride={stride}")
        address_size = stride * comm_size
        if record is not None:
            record.rank_stride = stride
            cls._pending_windows[record.key] = record
            record.unsafe = True
        result = cuda.cuMemAddressReserve(address_size, MnnvlMemory.fabric_page_size, 0, 0)
        try:
            ptr = _check_cu_result(result)
        except RuntimeError:
            if record is not None:
                record.unsafe = False
                cls._pending_windows.pop(record.key)
            raise
        cls.current_start_address = int(ptr)
        cls.current_rank_stride = stride
        cls.current_mem_offset = 0
        cls.current_address_comm_size = comm_size
        if record is not None:
            cls._pending_windows.pop(record.key)
            record.unsafe = False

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
        record: _MnnvlAllocationRecord,
        *,
        checkpoint: bool = False,
    ) -> List[Any]:
        rank_count, comm_rank = record.comm_size, record.comm_rank
        start_address, rank_stride = record.start_address, record.rank_stride
        address_offset, aligned_size = record.address_offset, record.aligned_size
        pidfds = remote_fds = mem_handles = prop = handles = None
        is_fabric = False
        mapped = 0
        mapping_rank = None
        creating = draining = False
        rollback_error = record.rollback_error
        error = cleanup = None
        try:
            # Guard pre-export synchronization, native work and packet encoding
            # with one readiness decision.
            payload = None
            try:
                if checkpoint:
                    torch.cuda.synchronize()
                mem_handles = [None] * rank_count
                record.mem_handles = mem_handles
                dev_id = int(_check_cu_result(cuda.cuCtxGetDevice()))
                if dev_id != MnnvlMemory.dev_id:
                    raise RuntimeError("MNNVL device changed")
                prop = MnnvlMemory.get_allocation_prop(dev_id)
                is_fabric = (
                    prop.requestedHandleTypes
                    == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                )
                creating = True
                result = cuda.cuMemCreate(aligned_size, prop, flags=0)
                try:
                    local_handle = _check_cu_result(result)
                except RuntimeError:
                    creating = False
                    raise
                mem_handles[comm_rank] = local_handle
                creating = False
                if is_fabric:
                    handle_data = _check_cu_result(
                        cuda.cuMemExportToShareableHandle(
                            local_handle, prop.requestedHandleTypes, 0
                        )
                    ).data
                else:
                    MnnvlMemory._pending_exports[record.key] = record
                    record.export_close_uncertain = True
                    record.exported = cuda.cuMemExportToShareableHandle(
                        local_handle, prop.requestedHandleTypes, 0
                    )
                    record.export_close_uncertain = False
                    handle_data = int(_check_cu_result(record.exported))
                payload = dict(handle=handle_data, is_fabric=is_fabric, pid=os.getpid())
                if record.packet is not None:
                    record.packet.pack(payload)
            except BaseException as exc:
                payload = None
                error = exc

            # A peer can be duplicating the published FD until everyone
            # acknowledges import. A failed transport cannot prove completion.
            packet = record.packet
            ready = 1
            exports = None
            try:
                if packet is not None:
                    status = -1 if creating or record.export_close_uncertain else _readiness(error)
                    ready = packet.vote.decide(status, error)
                    if ready > 0:
                        record.export_pending = record.exported is not None
                        packet.gather()
                    else:
                        record.export_rejected = True
                else:
                    record.export_pending = record.exported is not None and payload is not None
                    exports = _allocation_allgather(
                        comm, payload, operation="handle export", record=record
                    )
            except BaseException as exc:
                _raise_transport(exc, "handle export", record=record, saved=error)
            if record.export_rejected:
                if error is not None and not isinstance(error, Exception):
                    raise error
                if ready < 0:
                    record.unsafe = True
                    raise _MnnvlCancelled("MNNVL handle export cancelled on a peer") from error
                if error is not None:
                    raise error
                raise RuntimeError("MNNVL handle export failed on another rank")
            try:
                if error is not None:
                    raise error
                if packet is not None:
                    exports = packet.unpack()
                if (
                    exports is None
                    or len(exports) != rank_count
                    or any(item is None for item in exports)
                ):
                    raise RuntimeError("MNNVL handle export failed on another rank")
                if any(item["is_fabric"] != is_fabric for item in exports):
                    raise RuntimeError("MNNVL ranks selected inconsistent shareable handle types")
                # A lost import result leaves no handle to release. Keep
                # its rank even after the known mappings and VA are gone.
                cls._pending_imports[record.key] = record
                if is_fabric:
                    handles = [item["handle"] for item in exports]
                else:
                    pidfds = [None] * rank_count
                    remote_fds = [None] * rank_count
                    record.pending_fds = pidfds, remote_fds
                    syscall = ctypes.CDLL(None, use_errno=True).syscall
                    for rank, item in enumerate(exports):
                        if rank == comm_rank:
                            continue
                        record.importing_rank = rank
                        pidfd = syscall(434, item["pid"], 0)
                        if pidfd < 0:
                            record.importing_rank = None
                            raise OSError(ctypes.get_errno(), "pidfd_open failed")
                        pidfds[rank] = pidfd
                        record.importing_rank = None
                    for rank, item in enumerate(exports):
                        if rank == comm_rank:
                            continue
                        record.importing_rank = rank
                        fd = syscall(438, pidfds[rank], item["handle"], 0)
                        if fd < 0:
                            record.importing_rank = None
                            err = ctypes.get_errno()
                            hint = ""
                            if err == errno.EPERM:
                                hint = " Check permissions or --cap-add=SYS_PTRACE in containers."
                            elif err == errno.ENOSYS:
                                hint = " pidfd_getfd requires Linux 5.6+."
                            raise OSError(err, f"pidfd_getfd failed: {os.strerror(err)}.{hint}")
                        remote_fds[rank] = fd
                        record.importing_rank = None
                    handles = remote_fds
            except BaseException as exc:
                error = exc
            # Even a rank which cannot decode a peer's transport kind must
            # participate in this phase. Do not branch on a locally decoded mode.
            status = -1 if creating or record.export_close_uncertain else _readiness(error)
            try:
                if packet is not None:
                    imported = packet.vote.decide(status, error)
                    record.export_rejected = imported < 1
                else:
                    imported = _allocation_allgather(
                        comm,
                        status,
                        operation="handle import readiness",
                        decide=_import_status,
                        context=record,
                        record=record,
                    )
            except BaseException as exc:
                _raise_transport(exc, "import readiness", record=record, saved=error)
            record.export_pending = False
            if imported < 1:
                if error is not None and not isinstance(error, Exception):
                    raise error
                if imported < 0:
                    record.unsafe = True
                    raise _MnnvlCancelled("MNNVL handle exchange cancelled on a peer") from error
                if error is not None:
                    raise RuntimeError(_describe(error)) from error
                raise RuntimeError("MNNVL handle import failed on another rank")

            assert mem_handles is not None and handles is not None and prop is not None
            access = cuda.CUmemAccessDesc()
            access.location = prop.location
            access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            for rank, data in enumerate(handles):
                ptr = start_address + rank_stride * rank + address_offset
                if rank != comm_rank:
                    record.importing_rank = rank
                    result = cuda.cuMemImportFromShareableHandle(data, prop.requestedHandleTypes)
                    try:
                        mem_handles[rank] = _check_cu_result(result)
                    except RuntimeError:
                        record.importing_rank = None  # CUDA reported a refusal.
                        raise
                    record.importing_rank = None
                # Before entering CUDA, claim the slot and its rollback entry.
                # A binding exception can leave an unknown mapping. A returned
                # CUDA error, in contrast, proves this slot was never mapped.
                mapping_rank = rank
                result = cuda.cuMemMap(ptr, aligned_size, 0, mem_handles[rank], 0)
                try:
                    _check_cu_result(result)
                except RuntimeError:
                    mapping_rank = None
                    raise
                mapped = rank + 1
                mapping_rank = None
                _check_cu_result(cuda.cuMemSetAccess(ptr, aligned_size, [access], 1))
            draining = True
            record.drain_fds(pidfds, remote_fds)
            record.provisional_mapping = True
            return mem_handles
        except BaseException as failure:
            # Keep the VA pinned until every mapping has a known outcome.
            prior_state = record.state
            record.state = _MnnvlAllocationState.BROKEN
            record.provisional_mapping = False
            cleanup = None
            uncertain = creating or (mapping_rank is not None and mapping_rank >= mapped)
            record.unsafe |= (
                draining
                or uncertain
                or record.importing_rank is not None
                or record.export_close_uncertain
            )
            try:
                if not draining:
                    record.drain_fds(pidfds, remote_fds)
            except BaseException as exc:
                cleanup = exc
            if mem_handles is not None:
                try:
                    for rank, handle in enumerate(mem_handles):
                        if handle is None or (rank == mapping_rank and rank >= mapped):
                            continue
                        try:
                            if rank < mapped:
                                ptr = start_address + rank_stride * rank + address_offset
                                _check_cu_result(cuda.cuMemUnmap(ptr, aligned_size))
                            _check_cu_result(cuda.cuMemRelease(handle))
                            mem_handles[rank] = None
                        except BaseException as exc:
                            uncertain = True
                            if cleanup is None or (
                                isinstance(cleanup, Exception) and not isinstance(exc, Exception)
                            ):
                                cleanup = exc
                except BaseException as exc:
                    uncertain = True
                    if cleanup is None or (
                        isinstance(cleanup, Exception) and not isinstance(exc, Exception)
                    ):
                        cleanup = exc
                record.local_backing_uncertain = creating or mem_handles[comm_rank] is not None
            if not uncertain:
                record.state = prior_state
            record.unsafe |= uncertain or cleanup is not None or record.export_close_uncertain
            if record.unsafe:
                _rollback_failed(
                    failure, cleanup if cleanup is not None else rollback_error, rollback_error
                )
            raise
        finally:
            del error, cleanup
            if record.importing_rank is None and record.pending_fds is None:
                cls._pending_imports.pop(record.key, None)

    @classmethod
    def open_mnnvl_memory(
        cls,
        mapping: Mapping,
        size: int,
        *,
        owner: "MnnvlMemory | None" = None,
        defer_release: bool = False,
        vote: "_PeerVote | None" = None,
    ) -> tuple[int, int]:
        from .peer_buffers import _PeerVote

        # TP can have a distinct MPI split. A Gloo caller already selected
        # the ordered group and prepared its fallback scalar.
        try:
            if vote is not None and (vote.pg is not None or cls is not TpMnnvlMemory):
                comm = vote.comm
                comm_rank, comm_size = vote.rank, vote.size
            else:
                comm = cls.get_comm(mapping)
                comm_rank, comm_size = comm.Get_rank(), comm.Get_size()
            layout_vote = None
            if isinstance(comm, ProcessGroupComm):
                layout_vote = vote if vote is not None else _PeerVote(comm)
            elif getattr(comm, "isend", None) and getattr(comm, "irecv", None):
                # The launcher owns startup skew. Start MPI deadlines after arrival.
                comm.barrier()
        except BaseException as exc:
            _raise_transport(exc, "startup rendezvous")

        previous_address_state = (0, 0, 0, 0)
        reserved_new_address = False
        caller_reserved = False
        pinned = False
        base = stride = 0
        record = None
        ptr = 0
        setup_payload = local_error = result = None
        publishing = False
        rollback_error = pending_error = None
        terminal = False
        tracked = owner_ready = False
        aligned_size = 0
        try:
            if owner is not None:
                owner._release_disabled = False
                owner_ready = True
                owner._pending_publication = defer_release
                owner.mapping = mapping
                owner.segment_size = size
            previous_address_state = (
                cls.current_start_address,
                cls.current_rank_stride,
                cls.current_mem_offset,
                cls.current_address_comm_size,
            )
            record = _MnnvlAllocationRecord(
                comm=comm,
                comm_size=comm_size,
                comm_rank=comm_rank,
                comm_membership=(),
                comm_signature=cls.comm_layout_signature(mapping),
                aligned_size=0,
                mem_handles=[],
                start_address=0,
                rank_stride=0,
                address_offset=0,
                state=_MnnvlAllocationState.UNMAPPED,
            )
            rollback_error = record.rollback_error
            if layout_vote is not None:
                record.packet = _GlooPacket(layout_vote)
            MnnvlMemory.initialize()
            dev_id = int(_check_cu_result(cuda.cuCtxGetDevice()))
            if MnnvlMemory.dev_id is None:
                MnnvlMemory.dev_id = dev_id
            if dev_id != MnnvlMemory.dev_id:
                raise RuntimeError(f"Expected device {MnnvlMemory.dev_id}, got {dev_id}")
            granularity = cls.get_allocation_granularity(dev_id)
            aligned_size = (size + granularity - 1) // granularity * granularity
            record.aligned_size = aligned_size
            if not cls._address_window_fits(aligned_size, comm_size):
                # A custom reservation can use a compact stride. Keep the
                # two-argument override for those subclasses.
                if (
                    cls.new_mnnvl_memory_address.__func__
                    is MnnvlMemory.new_mnnvl_memory_address.__func__
                ):
                    cls._reserve_window(aligned_size, comm_size, record)
                else:
                    cls.new_mnnvl_memory_address(mapping, aligned_size)
                reserved_new_address = True
            # The last previous owner can be finalized during setup. Pin the
            # reservation before publishing the record or entering a collective.
            base = cls.current_start_address
            stride = cls.current_rank_stride
            # A caller that reserved an empty window still owns its rollback.
            caller_reserved = not reserved_new_address and base not in cls.address_refcnt
            record.start_address = base
            record.rank_stride = stride
            cls.address_refcnt[base] = cls.address_refcnt.get(base, 0) + 1
            pinned = True
            ptr = base + cls.current_mem_offset
            record.address_offset = cls.current_mem_offset
            cls.allocated_map[ptr] = record
            tracked = True
            cls.current_mem_offset = record.address_offset + aligned_size
            result = ptr, stride
            if owner is not None:
                owner.ptr = ptr
                owner.rank_stride = stride
            setup_payload = (
                mapping.rank,
                size,
                aligned_size,
                0 if layout_vote is not None else None,
            )
        except BaseException as error:
            local_error = error

        # Include local setup failures in the membership and size check. No rank
        # can enter the handle exchange until every rank has an address range.
        try:
            try:
                if layout_vote is None:
                    setup = _allocation_allgather(comm, setup_payload, operation="allocation setup")
                else:
                    setup = layout_vote._gather(
                        setup_payload if setup_payload is not None else (0, 0, 0, 1),
                        allow_refusal=True,
                    )
                try:
                    if local_error is None:
                        if (
                            setup is None
                            or len(setup) != comm_size
                            or any(
                                row is None
                                or row[1] != size
                                or row[2] != aligned_size
                                or row[3] != (0 if layout_vote is not None else None)
                                for row in setup
                            )
                        ):
                            raise RuntimeError(
                                "Inconsistent MNNVL allocation sizes or failed setup"
                            )
                        assert record is not None
                        record.comm_membership = tuple(int(row[0]) for row in setup)
                except BaseException as error:
                    local_error = error
                status = -1 if record is not None and record.unsafe else _readiness(local_error)
                if layout_vote is not None:
                    valid = layout_vote.decide(status, local_error)
                else:
                    valid = _allocation_allgather(
                        comm, status, operation="allocation layout readiness", decide=min
                    )
            except BaseException as exc:
                _raise_transport(exc, "layout exchange", record=record, saved=local_error)
            terminal = valid < 0
            if local_error is not None and (
                not isinstance(local_error, Exception) or isinstance(local_error, RuntimeInitError)
            ):
                raise local_error
            if valid < 0:
                raise _MnnvlCancelled("MNNVL allocation cancelled on a peer") from local_error
            if valid == 0:
                raise RuntimeError(
                    _describe(local_error)
                    if local_error is not None
                    else "MNNVL allocation setup rejected by a peer"
                ) from local_error
            assert record is not None and result is not None
            try:
                record.mem_handles = cls._create_and_map_handles(comm, record)
            except BaseException as error:
                if _transport_failed(error):
                    raise
                local_error = error
            # Direct users have no caller-side mapping vote.
            terminal = record.unsafe or _readiness(local_error) < 0
            if cls is not TpMnnvlMemory:
                status = -1 if terminal else _readiness(local_error)
                publishing = local_error is None
                try:
                    if layout_vote is not None:
                        mapped = layout_vote.decide(status, local_error)
                        record.vetoed = mapped < 1
                    else:
                        mapped = _allocation_allgather(
                            comm,
                            status,
                            operation="mapping readiness",
                            decide=_mapping_status,
                            context=record,
                            record=record,
                        )
                except BaseException as exc:
                    if _transport_failed(exc) and not _unconfirmed(exc):
                        publishing = False
                    _raise_transport(
                        exc,
                        "mapping readiness",
                        accepting=publishing,
                        record=record,
                        saved=local_error,
                    )
                terminal = mapped < 0
                if terminal and status >= 0:
                    raise _MnnvlCancelled("MNNVL mapping failed on a peer") from local_error
                if mapped == 0 and local_error is None:
                    raise RuntimeError("MNNVL mapping refused on a peer")
            if local_error is not None:
                raise local_error
            record.state = _MnnvlAllocationState.MAPPED
            return result
        except BaseException as failure:
            if owner_ready and owner is not None:
                owner._release_disabled = True
            if publishing and record is not None and not record.vetoed:
                # A peer may already use this VA. Only an explicit refusal permits rollback.
                record.state = _MnnvlAllocationState.BROKEN
                if _unconfirmed(failure):
                    raise
                if not isinstance(failure, Exception):
                    raise failure from record.marker
                raise record.marker from failure
            pending_error = None
            try:
                if record is not None and record.provisional_mapping:
                    try:
                        cls._unmap_and_release_handles(record)
                    except BaseException as cleanup:
                        record.state = _MnnvlAllocationState.BROKEN
                        record.local_backing_uncertain = record.mem_handles[comm_rank] is not None
                        pending_error = cleanup
                broken = record is not None and record.state is _MnnvlAllocationState.BROKEN
                if not broken:
                    if tracked and record is not None:
                        cls.allocated_map.pop(ptr, None)
                        if (
                            cls.current_start_address == base
                            and cls.current_mem_offset == record.address_offset + aligned_size
                        ):
                            cls.current_mem_offset = record.address_offset
                    if pinned:
                        cls.address_refcnt[base] -= 1
                elif cls.current_start_address == base:
                    # Transfer the provisional pin to the terminal record.
                    cls.current_mem_offset = stride
                last = (pinned or reserved_new_address) and not cls.address_refcnt.get(base)
                if last:
                    cls.address_refcnt.pop(base, None)
                if reserved_new_address and cls.current_start_address == base:
                    previous_base = previous_address_state[0]
                    if previous_base == base or previous_base not in cls.address_refcnt:
                        previous_address_state = (0, 0, 0, 0)
                    if last or (broken and cls.address_refcnt.get(base) == 1):
                        (
                            cls.current_start_address,
                            cls.current_rank_stride,
                            cls.current_mem_offset,
                            cls.current_address_comm_size,
                        ) = previous_address_state
                if last and not caller_reserved:
                    assert record is not None
                    _free_address_window(cls, record)
            except BaseException as cleanup:
                if pending_error is None or isinstance(pending_error, Exception):
                    pending_error = cleanup
            # A refusal is recoverable only if every rank confirms cleanup.
            # TP callers make their own decision after fencing local writes.
            terminal |= (record is not None and record.unsafe) or _readiness(failure) < 0
            if cls is not TpMnnvlMemory and not _transport_failed(failure):
                try:
                    clean = not terminal and pending_error is None
                    if layout_vote is not None:
                        failed = layout_vote.decide(1 if clean else 0, pending_error) != 1
                    else:
                        failed = _allocation_allgather(
                            comm, not clean, operation="allocation rollback", decide=any
                        )
                except BaseException as exchange:
                    _raise_transport(
                        exchange,
                        "rollback agreement",
                        record=record,
                        saved=failure if not isinstance(failure, Exception) else pending_error,
                    )
                if not failed:
                    raise _MnnvlRefused(_describe(failure)) from failure
                terminal = True
            if pending_error is not None:
                _rollback_failed(failure, pending_error, rollback_error)
            if terminal and _readiness(failure) == 0 and not _transport_failed(failure):
                if rollback_error is not None:
                    raise rollback_error from failure
                raise MnnvlRollbackError("MNNVL rollback failed on a peer") from failure
            raise
        finally:
            del local_error, pending_error

    @classmethod
    def close_mnnvl_memory(cls, ptr: int) -> bool:
        record = cls.allocated_map[ptr]
        if record.state not in (
            _MnnvlAllocationState.MAPPED,
            _MnnvlAllocationState.UNMAPPED,
        ):
            logger.warning(
                f"Skipping cleanup of MNNVL allocation in terminal state {record.state.value}"
            )
            return False
        try:
            if record.state is _MnnvlAllocationState.MAPPED:
                cls._unmap_and_release_handles(record)
            # A driver free may allow another thread to reuse this exact key.
            cls.allocated_map.pop(ptr)
            base = record.start_address
            if cls.address_refcnt[base] == 1:
                cls.address_refcnt.pop(base)
                _free_address_window(cls, record)
            else:
                cls.address_refcnt[base] -= 1
        except BaseException:
            record.state = _MnnvlAllocationState.BROKEN
            raise
        return True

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
        layout_error = None
        try:
            if isinstance(comm, ProcessGroupComm) and record.packet is not None:
                from .peer_buffers import _PeerVote

                # Every worker joins the replacement group, even when the
                # original communicator happens to be the same local object.
                record.packet.vote = _PeerVote(comm)
            membership = _allocation_allgather(
                comm, self.mapping.rank, operation="communicator membership", record=record
            )
            try:
                if comm_size != record.comm_size or comm_rank != record.comm_rank:
                    raise RuntimeError(
                        f"MNNVL rank/size {comm_rank}/{comm_size} != {record.comm_rank}/{record.comm_size}"
                    )
                if tuple(int(rank) for rank in membership) != record.comm_membership:
                    raise RuntimeError(
                        "MNNVL ordered membership differs from the graph-visible allocation layout"
                    )
            except BaseException as exc:
                layout_error = exc
            layouts = _allocation_allgather(
                comm,
                layout_error is None,
                operation="membership readiness",
                decide=all,
                record=record,
            )
        except BaseException as exc:
            self.checkpoint_fail_closed()
            _raise_transport(exc, "restore layout", record=record, saved=layout_error)
        if layout_error is not None:
            try:
                raise layout_error
            finally:
                del layout_error
        if not layouts:
            raise RuntimeError("MNNVL restore layout rejected on a peer")

        record.state = _MnnvlAllocationState.RESTORING
        if not isinstance(comm, ProcessGroupComm):
            record.packet = None
        record.export_rejected = False
        record.provisional_mapping = False
        local_error = None
        publishing = False
        try:
            try:
                record.mem_handles = cls._create_and_map_handles(comm, record, checkpoint=True)
            except BaseException as error:
                if _transport_failed(error) or record.export_rejected:
                    raise
                local_error = error
            diagnostic = None
            if local_error is not None:
                diagnostic = "MNNVL remap failed"
                try:
                    diagnostic = f"{type(local_error).__name__}: {local_error}"[:512]
                except BaseException as exc:
                    if not isinstance(exc, Exception) and isinstance(local_error, Exception):
                        local_error = exc
            if local_error is None:
                record.pending_comm = comm
            publishing = local_error is None
            try:
                reason = _allocation_allgather(
                    comm,
                    diagnostic,
                    operation="mapping readiness",
                    decide=_first_error,
                    record=record,
                )
            except BaseException as exc:
                if _transport_failed(exc) and not _unconfirmed(exc):
                    publishing = False
                if local_error is not None and not isinstance(local_error, Exception):
                    _raise_transport(exc, "restore mapping", record=record, saved=local_error)
                raise
            if reason is not None:
                publishing = False
            if local_error is not None:
                raise local_error
            if reason is not None:
                raise RuntimeError(f"MNNVL checkpoint restore failed on another rank: {reason}")
            return True
        except BaseException as failure:
            if publishing or _unconfirmed(failure):
                self.checkpoint_fail_closed()
            else:
                try:
                    self._checkpoint_restore_failed()
                except BaseException as cleanup:
                    self.checkpoint_fail_closed()
                    _rollback_failed(failure, cleanup, record.rollback_error)
            raise
        finally:
            del local_error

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
            record.state = _MnnvlAllocationState.BROKEN
            record.pending_comm = None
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
                    continue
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
            except (
                pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_NOT_SUPPORTED),
                pynvml.nvmlExceptionClass(pynvml.NVML_ERROR_INVALID_ARGUMENT),
            ):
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
