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
"""One buffer per rank of a tensor-parallel group, writable by every rank of the group.

``peer_ptrs[r]`` is rank ``r``'s buffer in this rank's address space, so a low-latency exchange
written against peer pointers runs the same within a node (CUDA IPC) and across the nodes of one
NVLink domain (unicast fabric memory: these exchanges use only the peer mappings, so they take no
NVLS multicast object, a rack-wide NVSwitch resource).
"""

from __future__ import annotations

import enum
import socket
import struct
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, NoReturn, Optional, Sequence, TypeVar

import numpy as np
import torch
from torch.utils._mode_utils import no_dispatch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._ipc_utils import IpcMemory
from tensorrt_llm.mapping import Mapping

from .mnnvl_memory import MnnvlRollbackError, _transport_failed

if TYPE_CHECKING:
    from .mnnvl_memory import MnnvlMemory, TpMnnvlMemory

# If a GPU write or peer import may still be live, do not run the owner's
# destructor. Only process teardown is safe in this case.
_retained_allocations: list[object] = []


def _retain(owner: IpcMemory | TpMnnvlMemory) -> None:
    # Safety must not depend on allocating an entry in the diagnostic list.
    owner.quarantine()
    try:
        _retained_allocations.append(owner)
    except MemoryError:
        pass


# MIN selects the unsafe outcome first, then the lowest refusing rank.
_UNSAFE = -1
_READY = 2**31 - 1
_READY_BYTES = struct.pack("=i", _READY)
_UNSAFE_BYTES = struct.pack("=i", _UNSAFE)
_ONE_BYTES = struct.pack("=i", 1)
_FAILED_SLOT = np.full(1, _UNSAFE, dtype=np.int32)
_FAILED_BYTES = memoryview(_FAILED_SLOT).cast("B")


@cache
def _failed_vote_tensor() -> torch.Tensor:
    """Reserve the Gloo view before the worker joins its process group."""
    with _disable_current_modes(), torch.inference_mode(False):
        return torch.frombuffer(_FAILED_SLOT, dtype=torch.int32)


def _setup_cause(first: BaseException | None, later: BaseException | None) -> BaseException | None:
    """Keep the initiating cancellation when cleanup also fails."""
    if later is None:
        return first
    if first is not None and not isinstance(first, Exception):
        if first is not later:
            if first.__cause__ is not None and later.__context__ is None:
                later.__context__ = first.__cause__
            first.__cause__ = later
        return first
    return later


class _PeerVote:
    """A single reusable host status and a fixed-width gather for TP setup."""

    def __init__(self, comm: Any, mapping: Mapping | None = None, *, dist: Any = None):
        from .mnnvl_memory import ProcessGroupComm

        self.comm = comm
        self.pg = comm._pg if isinstance(comm, ProcessGroupComm) else None
        try:
            self.rank = comm.Get_rank()
            self.size = comm.Get_size()
        except Exception as exc:
            _raise_setup_error("Cannot query TP communicator", exc)
        backup = _failed_vote_tensor() if self.pg is not None else None
        error = None
        try:
            if mapping is not None and (
                self.size != mapping.tp_size or self.rank != mapping.tp_rank
            ):
                raise ValueError("TP communicator does not match the ordered mapping")
            # MPIDist records the ordered ranks used to create tp_comm.
            members = getattr(dist, "_profile_group", None)
            if mapping is not None and members is not None and members("tp") != mapping.tp_group:
                raise ValueError("TP communicator membership differs from the mapping")
            self.rollback_error = MnnvlRollbackError("MNNVL rollback failed on a TP rank")
            self.slot = np.empty(1, dtype=np.int32)
            self._bytes = memoryview(self.slot).cast("B")
            if self.pg is not None:
                with _disable_current_modes():
                    self.tensor = torch.from_numpy(self.slot)
        except BaseException as exc:
            error = exc
            self.slot = _FAILED_SLOT
            self._bytes = _FAILED_BYTES
            self.tensor = backup
        if self.decide(_UNSAFE if error is not None else _READY, error) < 0:
            _raise_setup_error("Cannot prepare TP setup vote", error)

    @classmethod
    def for_tp(cls, mapping: Mapping) -> "_PeerVote":
        from .communicator import Distributed
        from .mnnvl_memory import ProcessGroupComm

        try:
            dist = Distributed.get(mapping)
            comm = getattr(dist, "tp_comm", None)
            if comm is None:
                comm = ProcessGroupComm(mapping.tp_group_pg)
            return cls(comm, mapping, dist=dist)
        except RuntimeInitError:
            raise
        except Exception as exc:
            _raise_setup_error("Cannot initialize TP communicator", exc)

    @classmethod
    def for_mnnvl(cls, mapping: Mapping, comm: Any, *, probe: bool = False) -> "_PeerVote":
        from .mnnvl_memory import ProcessGroupComm

        # Checkpoint replacements need only implement object collectives.
        if isinstance(comm, ProcessGroupComm) or (
            hasattr(comm, "Allreduce") and (not probe or hasattr(comm, "Allgather"))
        ):
            # A PP/CP split can include multiple instances of the same topology.
            return cls(comm, None if probe else mapping)
        return cls.for_tp(mapping)

    def decide(self, status: int, cause: BaseException | None = None) -> int:
        try:
            self.slot[0] = status
            if self.pg is None:
                from mpi4py import MPI

                self.comm.Allreduce(MPI.IN_PLACE, self.slot, op=MPI.MIN)
            else:
                # The native guard restores dispatch without rebuilding the Python mode stack.
                with no_dispatch():
                    torch.distributed.all_reduce(
                        self.tensor, op=torch.distributed.ReduceOp.MIN, group=self.pg
                    )
        except BaseException as error:
            _raise_setup_error("TP setup reduction failed", _setup_cause(cause, error))

        # Do not box a NumPy scalar after MIN commits the group decision.
        if self._bytes == _READY_BYTES:
            return _READY
        if self._bytes == _UNSAFE_BYTES:
            return _UNSAFE
        if self.size <= 256:
            return self._bytes[0 if sys.byteorder == "little" else -1]
        # Some callers use 1 for success, even when refusal ranks span multiple bytes.
        if self._bytes == _ONE_BYTES:
            return 1
        try:
            return int.from_bytes(self._bytes, sys.byteorder)
        except MemoryError:
            # The rank is diagnostic. All nonnegative refusals require the same rollback.
            return 0

    def gather(self, fields: Sequence[int]) -> np.ndarray:
        rows = self._gather(fields)
        assert rows is not None
        return rows

    def _gather(self, fields: Sequence[int], *, allow_refusal: bool = False) -> np.ndarray | None:
        """Allocate all storage before any participant enters the gather."""
        error = src = dst = send = recv = None
        try:
            src = np.asarray(fields, dtype=np.int64)
            dst = np.empty((self.size, len(fields)), dtype=np.int64)
            if self.pg is not None:
                with _disable_current_modes():
                    send = torch.from_numpy(src)
                    recv = torch.from_numpy(dst.reshape(-1))
        except BaseException as exc:
            error = exc
        refused = 0 if allow_refusal and isinstance(error, Exception) else _UNSAFE
        try:
            status = self.decide(refused if error is not None else _READY, error)
            if status < 0:
                _raise_setup_error("Cannot prepare TP host buffers", error)
        finally:
            del error
        if status != _READY:
            return None
        assert src is not None and dst is not None
        try:
            if self.pg is None:
                self.comm.Allgather(src, dst)
            else:
                with no_dispatch():
                    assert recv is not None and send is not None
                    torch.distributed.all_gather_into_tensor(recv, send, group=self.pg)
        except Exception as exc:
            _raise_setup_error("TP setup gather failed", exc)
        return dst

    def agree(self, fields: Sequence[int], error: BaseException | None) -> bool:
        try:
            rows = self.gather(fields)
        except BaseException as exc:
            if error is not None and not isinstance(error, Exception):
                raise error from exc
            raise
        try:
            same = bool((rows == rows[0]).all())
        except BaseException as exc:
            same, error = False, _setup_cause(error, exc)
        result = self.decide(_UNSAFE if error is not None else _READY if same else self.rank, error)
        if result < 0:
            _raise_setup_error("Peer transport probe failed on a TP rank", error)
        return result == _READY


def _synchronize() -> BaseException | None:
    try:
        torch.cuda.synchronize()
    except BaseException as error:
        return error
    return None


def _raise_setup_error(message: str, error: BaseException | None) -> NoReturn:
    if error is not None and not isinstance(error, Exception):
        raise error
    raise RuntimeInitError(message) from error


def peer_host_info() -> tuple[str, str]:
    """Return the hostname and the kernel boot ID shared by containers on the host."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot_id = ""
    return socket.gethostname(), boot_id


def peer_host_ids(hosts: Sequence[tuple[str, str]]) -> list[str]:
    """Use one identifier across the group even when only some containers expose boot IDs."""
    if all(boot_id for _, boot_id in hosts):
        return [boot_id for _, boot_id in hosts]
    return [name for name, _ in hosts]


def device_supports_fabric(ordinal: int) -> bool:
    """Whether the CUDA device supports fabric handles, independent of IMEX permissions."""
    from cuda.bindings import driver as cuda

    from tensorrt_llm._ipc_utils import _raise_if_error

    _raise_if_error(cuda.cuInit(0)[0])
    error, device = cuda.cuDeviceGet(ordinal)
    _raise_if_error(error)
    error, fabric = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device
    )
    _raise_if_error(error)
    return bool(fabric)


def probe_worker_placement() -> tuple[tuple[str, str], str, bool]:
    """Return this MPI worker's host information, device name and CUDA fabric capability."""
    from mpi4py import MPI

    # Match the executor's binding even when each host exposes more GPUs than it runs ranks.
    count = torch.cuda.device_count()
    if count <= 0:
        raise RuntimeError(f"no CUDA devices visible on {socket.gethostname()}")
    ordinal = MPI.COMM_WORLD.Get_rank() % count
    return (
        peer_host_info(),
        torch.cuda.get_device_name(ordinal),
        device_supports_fabric(ordinal),
    )


class PeerTransport(enum.Enum):
    """How the ranks of a group map each other's buffers."""

    IPC = "ipc"
    MNNVL = "mnnvl"


_Buffer = TypeVar("_Buffer")
_BufferFactory = Callable[[int, Sequence[int], int, PeerTransport, Any, _PeerVote], _Buffer]


class PeerBuffers:
    """``nbytes`` per rank, zero-filled on every rank before :meth:`create` returns on any rank.

    Recoverable setup failures return None on every rank. Unsafe cleanup raises.
    """

    def __init__(
        self,
        local_ptr: int,
        peer_ptrs: Sequence[int],
        nbytes: int,
        transport: PeerTransport,
        keepalive: IpcMemory | TpMnnvlMemory,
        vote: _PeerVote,
    ):
        self.local_ptr = local_ptr
        self.peer_ptrs = list(peer_ptrs)
        self.nbytes = nbytes
        self.transport = transport
        # The allocation and its peer mappings live as long as these buffers.
        self._keepalive = keepalive
        self._vote = vote

    @staticmethod
    def _group_transport(mapping: Mapping) -> Optional[PeerTransport]:
        """IPC within a node, MNNVL across the nodes of one NVLink domain, else None."""
        from tensorrt_llm._ipc_utils import can_access_peer

        from .ops import MNNVLAllReduce

        if can_access_peer(mapping):
            return PeerTransport.IPC
        if mapping.is_multi_node() and MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16):
            return PeerTransport.MNNVL
        return None

    @classmethod
    def create(
        cls, mapping: Mapping, nbytes: int, transport: Optional[PeerTransport] = None
    ) -> Optional["PeerBuffers"]:
        """The buffers of ``mapping``'s TP group, or None where the group has no peer transport or
        their setup failed on any rank.

        Collective over the TP group: every rank calls it at the same point. ``transport``
        overrides the group's own (IPC within a node, MNNVL across nodes).
        An exception during automatic probing raises on every rank.
        """
        vote = None
        if transport is None:
            vote = _PeerVote.for_tp(mapping)
            choices = (None, PeerTransport.IPC, PeerTransport.MNNVL)
            error = None
            try:
                status = choices.index(cls._group_transport(mapping))
            except BaseException as exc:
                status, error = 0, exc
            if not vote.agree((status,), error) or not status:
                return None
            transport = choices[status]
        if transport is PeerTransport.IPC:
            return cls._create_ipc(mapping, nbytes, cls, vote=vote)
        if transport is PeerTransport.MNNVL:
            if vote is not None and vote.pg is None:
                from .mnnvl_memory import TpMnnvlMemory

                # The MPI split orders by TP rank but can include another instance.
                if TpMnnvlMemory.get_comm(mapping).Get_size() != vote.size:
                    return None
            return cls._create_mnnvl(mapping, nbytes, cls, vote=vote)
        return None

    @staticmethod
    def _create_ipc(
        mapping: Mapping,
        nbytes: int,
        build: _BufferFactory[_Buffer],
        *,
        fill: int = 0,
        label: str = "TP peer buffers",
        vote: _PeerVote | None = None,
    ) -> Optional[_Buffer]:
        from tensorrt_llm._ipc_utils import (
            _ipc_aligned_size,
            _ipc_mem_handle_from_bytes,
            _ipc_mem_handle_to_bytes,
            _raise_if_error,
            cudart,
        )

        if mapping.tp_size > mapping.gpus_per_node:
            return None
        vote = vote or _PeerVote.for_tp(mapping)
        failure = ipc = None
        memset_started = False
        fields = (-1,) + (0,) * 8
        try:
            ipc = IpcMemory(mapping, nbytes, False, label=label)
            size = _ipc_aligned_size(nbytes)
            error, ptr = cudart.cudaMalloc(size)
            _raise_if_error(error)
            ipc.adopt_local_buffer(ptr, size)
            # From handle publication until commit only ordered rollback may free the export.
            ipc.open_ipc = False
            memset_started = True
            _raise_if_error(cudart.cudaMemset(ptr, fill, size)[0])
            error, handle = cudart.cudaIpcGetMemHandle(ptr)
            _raise_if_error(error)
            fields = (nbytes, *struct.unpack("=8q", _ipc_mem_handle_to_bytes(handle)))
        except BaseException as exc:
            failure = exc

        sync = _synchronize() if memset_started else None
        cause = _setup_cause(failure, sync)
        deciding = False
        try:
            rows = vote.gather(fields)
            try:
                compatible = failure is None and bool((rows[:, 0] == nbytes).all())
            except BaseException as exc:
                compatible, cause = False, _setup_cause(cause, exc)
            unsafe = sync is not None or (cause is not None and not isinstance(cause, Exception))
            deciding = True
            status = vote.decide(_UNSAFE if unsafe else _READY if compatible else vote.rank, cause)
        except BaseException as exc:
            # A failed decision may still have completed on a peer.
            if ipc is not None:
                if sync is not None or deciding:
                    _retain(ipc)
                else:
                    try:
                        ipc.release_local_buffer()
                    except BaseException:
                        _retain(ipc)
            if cause is not None and not isinstance(cause, Exception) and cause is not exc:
                raise cause from exc
            raise
        if status != _READY:
            if sync is not None and ipc is not None:
                _retain(ipc)
            else:
                PeerBuffers._release_export(vote, ipc, confirm=status >= 0, cause=cause)
            if status < 0:
                _raise_setup_error("IPC synchronization failed on a TP rank", cause)
            return None

        assert ipc is not None
        buffers = None
        unknown = False
        try:
            try:
                for rank, row in enumerate(rows):
                    if rank == mapping.tp_rank:
                        continue
                    handle = _ipc_mem_handle_from_bytes(row[1:].tobytes())
                    # A returned CUDA error proves no import. A binding exception
                    # may instead occur after the native open succeeded.
                    unknown = True
                    error, ptr = cudart.cudaIpcOpenMemHandle(
                        handle, cudart.cudaIpcMemLazyEnablePeerAccess
                    )
                    if error != 0:
                        # Only an explicit runtime refusal proves no import.
                        unknown = not isinstance(error, int)
                        _raise_if_error(error)
                    ipc.peer_ptrs[rank] = ptr
                    unknown = False
                buffers = build(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc, vote)
            except BaseException as exc:
                failure = exc
            interrupted = failure is not None and not isinstance(failure, Exception)
            ready = failure is None and buffers is not None
            status = vote.decide(
                _UNSAFE if unknown or interrupted else _READY if ready else vote.rank, failure
            )
            if status == _READY:
                ipc.open_ipc = True
                return buffers
        except BaseException:
            _retain(ipc)
            raise
        PeerBuffers._rollback_ipc(vote, ipc, status < 0, failure)
        return None

    @staticmethod
    def _release_export(
        vote: _PeerVote,
        ipc: IpcMemory | None,
        *,
        confirm: bool = True,
        cause: BaseException | None = None,
    ) -> None:
        error = None
        if ipc is not None:
            try:
                ipc.release_local_buffer()
            except BaseException as exc:
                error = exc
                _retain(ipc)
        failed = error is not None
        if confirm:
            failed = vote.decide(_UNSAFE if failed else _READY, error) < 0
        if failed:
            _raise_setup_error("IPC release failed on a TP rank", _setup_cause(cause, error))

    @staticmethod
    def _rollback_ipc(
        vote: _PeerVote, ipc: IpcMemory, unsafe: bool = False, error: BaseException | None = None
    ) -> None:
        ipc.open_ipc = False
        try:
            try:
                ipc.close_imports()
            except BaseException as exc:
                unsafe, error = True, _setup_cause(error, exc)
            if vote.decide(_UNSAFE if unsafe else _READY, error) < 0:
                _raise_setup_error("IPC rollback failed or an import is unaccounted for", error)
        except BaseException:
            _retain(ipc)
            raise
        PeerBuffers._release_export(vote, ipc)

    @staticmethod
    def _create_mnnvl(
        mapping: Mapping,
        nbytes: int,
        build: _BufferFactory[_Buffer],
        *,
        fill: int = 0,
        vote: _PeerVote | None = None,
    ) -> Optional[_Buffer]:
        from .mnnvl_memory import TpMnnvlMemory

        vote = vote or _PeerVote.for_mnnvl(mapping, TpMnnvlMemory.get_comm(mapping))
        mem = buffers = failure = None
        try:
            if vote.pg is not None:
                mem = TpMnnvlMemory(mapping, nbytes, vote=vote)
            else:
                mem = TpMnnvlMemory(mapping, nbytes)
            mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].fill_(fill)
            peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
            buffers = build(peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem, vote)
        except BaseException as exc:
            if _transport_failed(exc):
                if mem is not None:
                    _retain(mem)
                raise
            failure = exc
        sync = _synchronize() if mem is not None else None
        unsafe = (
            sync is not None
            or (
                isinstance(failure, RuntimeInitError)
                and not isinstance(failure, MnnvlRollbackError)
            )
            or (failure is not None and not isinstance(failure, Exception))
        )
        cause = _setup_cause(failure, sync)
        try:
            try:
                ready = failure is None and buffers is not None
                status = vote.decide(_UNSAFE if unsafe else _READY if ready else vote.rank, cause)
                if status < 0:
                    if isinstance(failure, MnnvlRollbackError):
                        raise failure
                    _raise_setup_error("MNNVL synchronization failed on a TP rank", cause)
                if status == _READY:
                    return buffers
            except BaseException:
                if mem is not None:
                    _retain(mem)
                raise
            # A rollback error is terminal. Fenced siblings can still close
            # their own mappings before reporting the failed cleanup.
            PeerBuffers._rollback_mnnvl(
                vote, mem, failure if isinstance(failure, MnnvlRollbackError) else None
            )
            return None
        finally:
            del cause, sync, failure

    @staticmethod
    def _rollback_mnnvl(
        vote: _PeerVote, mem: MnnvlMemory | None, error: BaseException | None = None
    ) -> None:
        if mem is not None:
            try:
                mem.close()
            except BaseException as exc:
                _retain(mem)
                if _transport_failed(exc):
                    raise
                error = exc
        try:
            if vote.decide(_UNSAFE if error is not None else _READY, error) < 0:
                if error is not None and not isinstance(error, Exception):
                    raise error
                # This terminal vote cannot be reused. Drop its exception
                # reference so the traceback does not own the caller's buffers.
                try:
                    raise vote.rollback_error from error
                finally:
                    del vote.rollback_error
        finally:
            del error

    def quarantine(self) -> None:
        _retain(self._keepalive)

    def abort(self) -> None:
        """Roll back an unpublished workspace on every rank after the last write completes."""
        if isinstance(self._keepalive, IpcMemory):
            self._rollback_ipc(self._vote, self._keepalive)
        else:
            self._rollback_mnnvl(self._vote, self._keepalive)

    def confirm(self, error: BaseException | None) -> int | None:
        """Return the first refusing rank only after all ranks finish rollback."""
        sync = _synchronize()
        unsafe = sync is not None or (error is not None and not isinstance(error, Exception))
        cause = _setup_cause(error, sync)
        try:
            status = self._vote.decide(
                _UNSAFE if unsafe else self._vote.rank if error is not None else _READY, cause
            )
            if status < 0:
                _raise_setup_error("Peer workspace synchronization failed", cause)
        except BaseException:
            _retain(self._keepalive)
            raise
        if status != _READY:
            self.abort()
            return status
        return None


__all__ = [
    "PeerBuffers",
    "PeerTransport",
    "device_supports_fabric",
    "peer_host_ids",
    "peer_host_info",
    "probe_worker_placement",
]
