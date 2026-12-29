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
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence, TypeVar

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory

    from .communicator import Distributed
    from .mnnvl_memory import MnnvlCheckpointCommunicator, TpMnnvlMemory

# If a GPU write or peer import may still be live, do not run the owner's
# destructor. Only process teardown is safe in this case.
_retained_allocations: list[object] = []


def _retain(owner: object) -> None:
    _retained_allocations.append(owner)
    if hasattr(owner, "quarantine"):
        owner.quarantine()


def _synchronize() -> BaseException | None:
    try:
        torch.cuda.synchronize()
    except BaseException as error:
        return error
    return None


def _raise_setup_error(message: str, error: BaseException | None) -> None:
    if error is not None and not isinstance(error, Exception):
        raise error
    raise RuntimeError(message) from error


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
_BufferFactory = Callable[[int, Sequence[int], int, PeerTransport, object], _Buffer]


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
        keepalive: object,
    ):
        self.local_ptr = local_ptr
        self.peer_ptrs = list(peer_ptrs)
        self.nbytes = nbytes
        self.transport = transport
        # The allocation and its peer mappings live as long as these buffers.
        self._keepalive = keepalive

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
        if transport is None:
            from .communicator import Distributed

            comm = Distributed.get(mapping)
            choices = (None, PeerTransport.IPC, PeerTransport.MNNVL)
            # A failed CUDA probe must still reach the same host collective as its peers.
            try:
                status = choices.index(cls._group_transport(mapping))
            except Exception as exc:
                logger.warning(f"Peer transport probe failed on rank {mapping.rank}: {exc}")
                status = -1
            votes = comm.tp_allgather_int64([status], prefer_cpu=True).reshape(-1)
            if (votes < 0).any():
                raise RuntimeError("Peer transport probe failed on at least one TP rank")
            if status == 0 or (votes != status).any():
                return None
            transport = choices[status]
        if transport is PeerTransport.IPC:
            return cls._create_ipc(mapping, nbytes, cls)
        if transport is PeerTransport.MNNVL:
            return cls._create_mnnvl(mapping, nbytes, cls)
        return None

    @staticmethod
    def _create_ipc(
        mapping: Mapping,
        nbytes: int,
        build: _BufferFactory[_Buffer],
        *,
        fill: int = 0,
        label: str = "TP peer buffers",
    ) -> Optional[_Buffer]:
        """Build the caller's buffer object before any rank votes to publish its pointers."""
        from tensorrt_llm._ipc_utils import (
            IpcMemory,
            _ipc_aligned_size,
            _ipc_mem_handle_from_bytes,
            _ipc_mem_handle_to_bytes,
            _raise_if_error,
            cudart,
        )

        from .communicator import Distributed

        if mapping.tp_size > mapping.gpus_per_node:
            return None
        dist = Distributed.get(mapping)
        ipc = IpcMemory(mapping, nbytes, False, label=label)
        failure = None
        words = (0,) * 8
        memset_started = False
        try:
            size = _ipc_aligned_size(nbytes)
            error, ptr = cudart.cudaMalloc(size)
            _raise_if_error(error)
            ipc.adopt_local_buffer(ptr, size)
            memset_started = True
            _raise_if_error(cudart.cudaMemset(ptr, fill, size)[0])
            error, handle = cudart.cudaIpcGetMemHandle(ptr)
            _raise_if_error(error)
            words = struct.unpack("=8q", _ipc_mem_handle_to_bytes(handle))
        except BaseException as exc:
            failure = exc
            logger.warning(f"IPC peer buffer setup failed: {exc}")

        # A negative size reports a failed export. Agree on the requested size
        # before any rank can use its local layout to write into a peer buffer.
        sync_error = _synchronize() if memset_started else None
        safe = sync_error is None and (failure is None or isinstance(failure, Exception))
        try:
            votes = dist.tp_allgather_int64(
                [safe, nbytes if failure is None else -1, *words], prefer_cpu=True
            )
            # A peer may already be using our handle while we decode the vote.
            all_safe = bool(votes[:, 0].all())
            compatible = all_safe and bool(votes[0, 1] >= 0 and (votes[:, 1] == votes[0, 1]).all())
        except BaseException:
            if sync_error is not None or failure is None:
                _retain(ipc)
            else:
                PeerBuffers._release_export(dist, ipc, confirm=False)
            raise
        if not all_safe:
            # No rank opened an import. Only a pending local write prevents release.
            if sync_error is not None:
                _retain(ipc)
            else:
                PeerBuffers._release_export(dist, ipc, confirm=False)
            _raise_setup_error("IPC synchronization failed on a TP rank", sync_error or failure)
        if not compatible:
            PeerBuffers._release_export(dist, ipc)
            return None

        try:
            buffers = None
            try:
                for rank, row in enumerate(votes):
                    if rank == mapping.tp_rank:
                        continue
                    handle = _ipc_mem_handle_from_bytes(row[2:].tobytes())
                    error, ptr = cudart.cudaIpcOpenMemHandle(
                        handle, cudart.cudaIpcMemLazyEnablePeerAccess
                    )
                    _raise_if_error(error)
                    ipc.peer_ptrs[rank] = ptr
                buffers = build(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc)
            except BaseException as exc:
                failure = exc
                logger.warning(f"IPC peer buffer import failed: {exc}")
            interrupted = failure is not None and not isinstance(failure, Exception)
            ready = buffers is not None and not interrupted
            votes = dist.tp_allgather_int64([ready, interrupted], prefer_cpu=True)
            if votes[:, 0].all():
                # A peer can fail to assemble its host tensor after the gather.
                dist.tp_barrier()
                return buffers
            peer_interrupted = bool(votes[:, 1].any())
        except BaseException:
            _retain(ipc)
            raise
        PeerBuffers._rollback_ipc(dist, ipc, peer_interrupted, failure if interrupted else None)
        return None

    @staticmethod
    def _release_export(dist: Distributed, ipc: IpcMemory, *, confirm: bool = True) -> None:
        error = None
        try:
            ipc.release_local_buffer()
        except BaseException as exc:
            error = exc
            _retain(ipc)
        if confirm and not dist.tp_allgather_int64([error is None], prefer_cpu=True).all():
            _raise_setup_error("IPC release failed on a TP rank", error)

    @staticmethod
    def _rollback_ipc(
        dist: Distributed,
        ipc: IpcMemory,
        peer_interrupted: bool = False,
        interrupt: BaseException | None = None,
    ) -> None:
        try:
            # An export cannot be freed until the last peer closes its import.
            close_error = None
            try:
                ipc.close_imports()
            except BaseException as exc:
                close_error = exc
            # An interrupt can leave a successful import outside peer_ptrs.
            # No rank can release its export until all imports are accounted for.
            closed = close_error is None and interrupt is None
            if not dist.tp_allgather_int64([closed], prefer_cpu=True).all():
                if peer_interrupted:
                    _raise_setup_error(
                        "IPC setup interrupted on a TP rank",
                        interrupt or close_error,
                    )
                _raise_setup_error("IPC rollback failed on a TP rank", close_error)
        except BaseException:
            _retain(ipc)
            raise
        PeerBuffers._release_export(dist, ipc)

    @staticmethod
    def _create_mnnvl(
        mapping: Mapping,
        nbytes: int,
        build: _BufferFactory[_Buffer],
        *,
        fill: int = 0,
        comm: MnnvlCheckpointCommunicator | None = None,
    ) -> Optional[_Buffer]:
        from .mnnvl_memory import MnnvlCollectiveError, MnnvlRollbackError, TpMnnvlMemory

        if comm is None:
            comm = TpMnnvlMemory.get_comm(mapping)
        mem = None
        buffers = None
        failure = None
        try:
            mem = TpMnnvlMemory(mapping, nbytes)
            mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].fill_(fill)
            peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
            buffers = build(peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem)
        except BaseException as exc:
            # A failed or interrupted collective cannot carry the readiness vote.
            if mem is None and (
                isinstance(exc, (MnnvlCollectiveError, TimeoutError))
                or isinstance(exc.__cause__, MnnvlCollectiveError)
            ):
                raise
            failure = exc
            logger.warning(f"MNNVL peer buffers failed: {exc}")

        # Keep the mapping alive until the fill completes, even on fallback.
        sync_error = _synchronize() if mem is not None else None
        safe = sync_error is None and (failure is None or isinstance(failure, Exception))
        try:
            # A typed MPI reduction commits both flags without rank-local
            # pickle decoding after the collective.
            reduce_flags = getattr(comm, "Allreduce", None)
            if reduce_flags is not None:
                from array import array

                from mpi4py import MPI

                flags = array("i", [safe, buffers is not None])
                reduce_flags(MPI.IN_PLACE, flags, op=MPI.MIN)
                done, ready = flags
            else:
                votes = comm.allgather((safe, buffers is not None))
                done = all(done for done, _ in votes)
                ready = all(ready for _, ready in votes)
                if done and ready:
                    # Process groups decode their result locally before this barrier.
                    comm.barrier()
            if not done:
                _raise_setup_error(
                    "MNNVL synchronization failed on a TP rank", sync_error or failure
                )
            if ready:
                return buffers
        except BaseException:
            if mem is not None:
                _retain(mem)
            raise

        PeerBuffers._rollback_mnnvl(
            comm, mem, failure if isinstance(failure, MnnvlRollbackError) else None
        )
        return None

    @staticmethod
    def _rollback_mnnvl(
        comm: MnnvlCheckpointCommunicator,
        mem: TpMnnvlMemory | None,
        close_error: BaseException | None = None,
    ) -> None:
        if mem is not None:
            try:
                mem.close()
            except BaseException as exc:
                close_error = exc
                _retain(mem)
        if not all(comm.allgather(close_error is None)):
            _raise_setup_error("MNNVL rollback failed on a TP rank", close_error)


__all__ = [
    "PeerBuffers",
    "PeerTransport",
    "device_supports_fabric",
    "peer_host_ids",
    "peer_host_info",
    "probe_worker_placement",
]
