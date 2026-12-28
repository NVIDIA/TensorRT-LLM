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
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn, Optional, Sequence, TypeVar

import torch

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from .mnnvl_memory import (
    PeerBufferError,
    ProcessGroupComm,
    _allocation_allgather,
    _check_comm,
    _confirmed,
    _peer_buffer_readiness,
    _retire_comm,
)

_Workspace = TypeVar("_Workspace")
_PROBE = 31430
_IPC_READY = 31432
_IPC_HANDLE = 31434
_IPC_IMPORT = 31436
_IPC_CLOSE = 31438
_RELEASE = 31440
_WORKSPACE = 31442
_QUIESCE = 31444

# If a rank cannot confirm that DMA or peer access stopped, only process exit can
# safely reclaim the allocation. Both memory owners skip cleanup during finalization.
_retained_allocations: list[object] = []


def peer_comm(mapping: Mapping):
    """Check the group before any lookup that could start a collective."""
    from .mnnvl_memory import TpMnnvlMemory

    if mpi_disabled():
        pg = mapping.tp_group_pg
        if pg is None:
            raise PeerBufferError("Missing TP CPU process group")
        _check_comm(pg)
        return ProcessGroupComm(pg)

    from .communicator import Distributed

    # IPC groups can be smaller than the world. Only their own members participate.
    if (
        TpMnnvlMemory.comm is not None
        and TpMnnvlMemory.comm_signature == TpMnnvlMemory.comm_layout_signature(mapping)
    ):
        _check_comm(TpMnnvlMemory.comm)
    comm = getattr(Distributed.get(mapping), "tp_comm", None)
    if comm is None:
        raise PeerBufferError("Missing TP MPI communicator")
    _check_comm(comm)
    return comm


def _gather(comm, values, tag):
    if isinstance(comm, ProcessGroupComm):
        return comm.allgather_int64(values)
    return _allocation_allgather(comm, values, operation="peer buffer setup", tag=tag)


def _vote(comm, values, tag):
    def exchange():
        votes = _gather(comm, values, tag)
        return tuple(all(column) for column in zip(*votes, strict=True))

    return _confirmed(comm, exchange, operation="peer buffer vote", decision_tag=tag + 1)


def peer_values(comm, values: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Exchange fixed-width workspace geometry and flags on the host."""
    return _confirmed(
        comm,
        lambda: [tuple(row) for row in _gather(comm, values, _WORKSPACE)],
        operation="peer workspace setup",
        decision_tag=_WORKSPACE + 1,
    )


def peer_compile_ready(comm, ready: bool, fatal: BaseException | None = None) -> bool:
    """Wait for cold JIT peers without applying the allocation deadline to compilation."""

    def exchange():
        flags = (ready, fatal is None)
        if isinstance(comm, ProcessGroupComm):
            votes = comm.allgather_int64(flags)
        else:
            votes = comm.allgather(flags)
        return all(ok for ok, _ in votes), all(safe for _, safe in votes)

    agreed, safe = _confirmed(
        comm, exchange, operation="peer kernel compilation", decision_tag=_WORKSPACE + 1
    )
    if not safe:
        _unsafe("Peer kernel preparation failed on a TP rank", fatal)
    return agreed


def _synchronize() -> BaseException | None:
    try:
        torch.cuda.synchronize()
    except BaseException as error:
        logger.warning(f"Peer buffer synchronization failed: {error}")
        return error
    return None


def _unsafe(message: str, cause: BaseException | None) -> NoReturn:
    if cause is not None and not isinstance(cause, Exception):
        raise cause
    raise PeerBufferError(message) from cause


def _release(comm, owner, *, imports: bool = False) -> None:
    """Every rank confirms import closure before any rank frees its export."""
    if imports:
        error = None
        try:
            owner.close_imports()
        except BaseException as exc:
            error = exc
        if not _vote(comm, [error is None], _IPC_CLOSE)[0]:
            _unsafe("IPC peer buffer rollback failed on a TP rank", error)

    error = None
    try:
        if owner is not None:
            owner.close()
    except BaseException as exc:
        error = exc
    if not _vote(comm, [error is None], _RELEASE)[0]:
        _unsafe("Peer buffer release failed on a TP rank", error)


def _retain(comm, owner) -> None:
    _retire_comm(comm)
    if owner is not None:
        _retained_allocations.append(owner)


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


class PeerBuffers:
    """Each rank fills ``nbytes`` with the requested byte before any rank returns.

    Only an agreed refusal with successful cleanup permits fallback.
    """

    def __init__(
        self,
        local_ptr: int,
        peer_ptrs: Sequence[int],
        nbytes: int,
        transport: PeerTransport,
        keepalive: Any,
        comm: Any,
    ):
        self.local_ptr = local_ptr
        self.peer_ptrs = list(peer_ptrs)
        self.nbytes = nbytes
        self.transport = transport
        # The allocation and its peer mappings live as long as these buffers.
        self._keepalive = keepalive
        self._comm = comm

    @classmethod
    def _group_transport(cls, mapping: Mapping) -> Optional[PeerTransport]:
        """Vote against peer memory if the local capability probe fails before allocation."""
        try:
            return cls._probe_transport(mapping)
        except PeerBufferError:
            raise
        except RuntimeError as error:
            logger.warning(f"Peer transport probe failed: {error}")
            return None

    @staticmethod
    def _probe_transport(mapping: Mapping) -> Optional[PeerTransport]:
        """IPC within a node, MNNVL across the nodes of one NVLink domain, else None."""
        from tensorrt_llm._ipc_utils import can_access_peer

        if can_access_peer(mapping):
            return PeerTransport.IPC
        from .ops import MNNVLAllReduce

        if mapping.is_multi_node() and MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16):
            return PeerTransport.MNNVL
        return None

    @classmethod
    def create(
        cls,
        mapping: Mapping,
        nbytes: int,
        transport: Optional[PeerTransport] = None,
        *,
        fill: int = 0,
    ) -> Optional["PeerBuffers"]:
        """Fill the buffer on each rank. Return None only after a safe collective refusal."""
        if transport is None:
            comm = peer_comm(mapping)
            choices = (None, PeerTransport.IPC, PeerTransport.MNNVL)
            error = None
            try:
                status = choices.index(cls._group_transport(mapping))
            except BaseException as exc:
                error = exc
                status = -1

            def choose():
                votes = _gather(comm, [status, nbytes, fill], _PROBE)
                if any(row[0] < 0 for row in votes):
                    return -1
                if any(tuple(row) != (status, nbytes, fill) for row in votes):
                    return 0
                return status

            selected = _confirmed(comm, choose, operation="peer transport", decision_tag=_PROBE + 1)
            if selected < 0:
                _unsafe("Peer transport probe failed on a TP rank", error)
            transport = choices[selected]
        if transport is PeerTransport.IPC:
            return cls._create_ipc(mapping, nbytes, fill)
        if transport is PeerTransport.MNNVL:
            return cls._create_mnnvl(mapping, nbytes, fill)
        return None

    @classmethod
    def _create_ipc(cls, mapping: Mapping, nbytes: int, fill: int | None = 0, ipc=None):
        from tensorrt_llm._ipc_utils import (
            IpcMemory,
            _ipc_aligned_size,
            _ipc_mem_handle_from_bytes,
            _ipc_mem_handle_to_bytes,
            _raise_if_error,
            cudart,
        )

        if mapping.tp_size > mapping.gpus_per_node:
            return None
        comm = peer_comm(mapping)
        try:
            error = None
            try:
                if ipc is None:
                    ipc = IpcMemory(mapping, nbytes, False, label="TP peer buffers")
                size = _ipc_aligned_size(nbytes)
                status, ptr = cudart.cudaMalloc(size)
                _raise_if_error(status)
                ipc.adopt_local_buffer(ptr, size)
                if fill is not None:
                    _raise_if_error(cudart.cudaMemset(ptr, fill, size)[0])
                status, handle = cudart.cudaIpcGetMemHandle(ptr)
                _raise_if_error(status)
                words = struct.unpack("<8q", _ipc_mem_handle_to_bytes(handle))
            except BaseException as exc:
                logger.warning(f"IPC peer buffer export failed: {exc}")
                error = exc

            sync = _synchronize() if ipc is not None and ipc.local_ptr else None
            safe = sync is None and (error is None or isinstance(error, Exception))

            def readiness():
                votes = _gather(
                    comm,
                    [error is None, safe, nbytes, fill if fill is not None else -1],
                    _IPC_READY,
                )
                return (
                    all(
                        ok and size == nbytes and byte == (fill if fill is not None else -1)
                        for ok, _, size, byte in votes
                    ),
                    all(done for _, done, _, _ in votes),
                )

            ready, safe = _confirmed(
                comm, readiness, operation="IPC export", decision_tag=_IPC_READY + 1
            )
            if not safe:
                _unsafe("IPC peer buffer synchronization failed on a TP rank", sync or error)
            if not ready:
                _release(comm, ipc)
                return None

            handles = _confirmed(
                comm,
                lambda: _gather(comm, words, _IPC_HANDLE),
                operation="IPC handle exchange",
                decision_tag=_IPC_HANDLE + 1,
            )
            result = None
            try:
                for rank, row in enumerate(handles):
                    if rank != mapping.tp_rank:
                        handle = _ipc_mem_handle_from_bytes(struct.pack("<8q", *row))
                        status, ptr = cudart.cudaIpcOpenMemHandle(
                            handle, cudart.cudaIpcMemLazyEnablePeerAccess
                        )
                        _raise_if_error(status)
                        ipc.peer_ptrs[rank] = ptr
                result = cls(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc, comm)
            except BaseException as exc:
                logger.warning(f"IPC peer buffer import failed: {exc}")
                error = exc
            ready, safe = _vote(
                comm,
                [result is not None, error is None or isinstance(error, Exception)],
                _IPC_IMPORT,
            )
            if not safe:
                _unsafe("IPC peer buffer import interrupted", error)
            if not ready:
                _release(comm, ipc, imports=True)
                return None
            return result
        except BaseException:
            _retain(comm, ipc)
            raise

    @classmethod
    def _create_mnnvl(cls, mapping: Mapping, nbytes: int, fill: int = 0):
        from .mnnvl_memory import TpMnnvlMemory

        comm = TpMnnvlMemory.get_comm(mapping)
        _check_comm(comm)
        mem = result = error = None
        try:
            try:
                mem = TpMnnvlMemory(mapping, nbytes)
            except (PeerBufferError, TimeoutError):
                raise
            except Exception as exc:
                logger.warning(f"MNNVL peer allocation failed: {exc}")
            else:
                try:
                    tensor = mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank]
                    if fill:
                        tensor.fill_(fill)
                    else:
                        tensor.zero_()
                    peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
                    result = cls(
                        peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem, comm
                    )
                except BaseException as exc:
                    logger.warning(f"MNNVL peer buffer initialization failed: {exc}")
                    error = exc
            sync = _synchronize() if mem is not None else None
            ready, safe = _peer_buffer_readiness(
                comm,
                result is not None,
                sync is None and (error is None or isinstance(error, Exception)),
            )
            if not safe:
                _unsafe("MNNVL peer buffer synchronization failed on a TP rank", sync or error)
            if not ready:
                _release(comm, mem)
                return None
            return result
        except BaseException:
            _retain(comm, mem)
            raise

    def finish(
        self, build: Callable[[], _Workspace], *, after_compile: bool = False
    ) -> _Workspace | None:
        """Build the local workspace before the group agrees to use it."""
        result = error = None
        try:
            try:
                result = build()
            except BaseException as exc:
                logger.warning(f"Peer workspace setup failed: {exc}")
                error = exc
            sync = _synchronize()
            fatal = sync if error is None or isinstance(error, Exception) else error
            if after_compile:
                ready = peer_compile_ready(self._comm, result is not None, fatal)
            else:
                ready, safe = _vote(self._comm, [result is not None, fatal is None], _WORKSPACE)
                if not safe:
                    _unsafe("Peer workspace synchronization failed on a TP rank", fatal or error)
        except BaseException:
            self.retain()
            raise
        if not ready:
            self.release()
            return None
        return result

    def retain(self) -> None:
        """Keep a possibly active peer mapping until process exit."""
        if self._keepalive is not None:
            _retain(self._comm, self._keepalive)
            self._keepalive = None

    def release(self) -> None:
        """Wait for all ranks to stop using these buffers before closing any mapping."""
        if self._keepalive is None:
            return
        try:
            _check_comm(self._comm)
            sync = _synchronize()
            if not _vote(self._comm, [sync is None], _QUIESCE)[0]:
                _unsafe("Peer buffer release synchronization failed", sync)
            _release(self._comm, self._keepalive, imports=self.transport is PeerTransport.IPC)
            self._keepalive = None
        except BaseException:
            self.retain()
            raise


__all__ = [
    "PeerBuffers",
    "PeerTransport",
    "device_supports_fabric",
    "peer_host_ids",
    "peer_host_info",
    "probe_worker_placement",
]
