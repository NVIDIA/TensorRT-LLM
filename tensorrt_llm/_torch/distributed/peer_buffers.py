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
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping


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


@contextmanager
def _replica_peer_stage(mapping, gather, stage):
    """Propagate CUDA errors within TP before the outer session agreement."""
    if getattr(mapping, "moe_replica_size", 1) != 3:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    for rank, failure in enumerate(gather(None if error is None else repr(error))):
        if failure is not None:
            raise RuntimeError(f"{stage} failed on TP rank {rank}: {failure}") from error


class PeerBuffers:
    """``nbytes`` per rank, zero-filled on every rank before :meth:`create` returns on any rank.

    The ranks agree on setup failures: then :meth:`create` returns None on every rank.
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

        Replica groups can use different transports. All groups must complete
        allocation and clearing before the first IPC import.
        """
        from .communicator import replica_setup

        with replica_setup(mapping, "peer preflight"):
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
            if transport is PeerTransport.MNNVL:
                return cls._create_mnnvl(mapping, nbytes)
            if transport is not PeerTransport.IPC:
                return None
            prepared = cls._prepare_ipc(mapping, nbytes)
        if prepared is None:
            return None
        return cls._open_ipc(mapping, nbytes, *prepared)

    @classmethod
    def _prepare_ipc(cls, mapping: Mapping, nbytes: int):
        from tensorrt_llm._ipc_utils import (
            IpcMemory,
            _ipc_mem_handle_to_bytes,
            _raise_if_error,
            cudart,
        )

        from .communicator import Distributed

        if mapping.tp_size > mapping.gpus_per_node:
            return None
        dist = Distributed.get(mapping)
        # A holder only: when collected it frees peer_ptrs[tp_rank] and closes the other peer_ptrs.
        replica = getattr(mapping, "moe_replica_size", 1) == 3
        handle = None
        ipc = None
        size = (nbytes + (1 << 21) - 1) // (1 << 21) * (1 << 21)
        try:
            ipc = IpcMemory(mapping, nbytes, False, label="TP peer buffers")
            # 2 MiB-aligned like IpcMemory: smaller allocations can share an IPC handle.
            error, ptr = cudart.cudaMalloc(size)
            _raise_if_error(error)
            ipc.adopt_local_buffer(ptr, size)
            _raise_if_error(cudart.cudaMemset(ptr, 0, size)[0])
            if replica:
                # A failed clear must prevent every peer from importing this handle.
                torch.cuda.synchronize()
            error, local_handle = cudart.cudaIpcGetMemHandle(ptr)
            _raise_if_error(error)
            handle = _ipc_mem_handle_to_bytes(local_handle)
        except Exception as e:
            if not replica and not isinstance(e, RuntimeError):
                raise
            logger.warning(f"IPC peer buffers failed: {e}")
        # A rank whose allocation failed sends None in place of its handle: then no rank opens any.
        handles = dist.tp_allgather(handle)
        if None in handles:
            if replica:
                raise RuntimeError("IPC peer allocation failed on at least one TP rank")
            return None
        assert ipc is not None
        return ipc, handles

    @classmethod
    def _open_ipc(cls, mapping: Mapping, nbytes: int, ipc, handles) -> Optional["PeerBuffers"]:
        from tensorrt_llm._ipc_utils import _ipc_mem_handle_from_bytes, _raise_if_error, cudart

        from .communicator import Distributed

        replica = getattr(mapping, "moe_replica_size", 1) == 3
        dist = Distributed.get(mapping)
        ok = True
        try:
            for r, peer_handle in enumerate(handles):
                if r != mapping.tp_rank:
                    error, ptr = cudart.cudaIpcOpenMemHandle(
                        _ipc_mem_handle_from_bytes(peer_handle),
                        cudart.cudaIpcMemLazyEnablePeerAccess,
                    )
                    _raise_if_error(error)
                    ipc.peer_ptrs[r] = ptr
        except Exception as e:
            if not replica and not isinstance(e, RuntimeError):
                raise
            logger.warning(f"IPC peer buffers failed: {e}")
            ok = False
        # Opening a peer handle can fail on one rank only: every rank falls back together.
        if not all(dist.tp_allgather(ok)):
            if replica:
                raise RuntimeError("IPC peer opening failed on at least one TP rank")
            return None
        # No rank writes before every rank's allocation is zeroed.
        if not replica:
            torch.cuda.synchronize()
            dist.tp_barrier()
        return cls(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc)

    @classmethod
    def _create_mnnvl(cls, mapping: Mapping, nbytes: int) -> Optional["PeerBuffers"]:
        from .mnnvl_memory import TpMnnvlMemory

        # An mpi4py communicator or, without MPI, a ProcessGroupComm: only the calls both have.
        comm = TpMnnvlMemory.get_comm(mapping)
        if getattr(mapping, "moe_replica_size", 1) == 3:
            with _replica_peer_stage(mapping, comm.allgather, "MNNVL allocation"):
                mem = TpMnnvlMemory(mapping, nbytes)
            with _replica_peer_stage(mapping, comm.allgather, "MNNVL clear"):
                mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].zero_()
                torch.cuda.synchronize()
        else:
            try:
                mem = TpMnnvlMemory(mapping, nbytes)
                mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].zero_()
            except RuntimeError as e:
                logger.warning(f"MNNVL peer buffers failed: {e}")
                mem = None
            # Importing or mapping a peer handle can fail on one rank only: every rank falls back together.
            if not all(comm.allgather(mem is not None)):
                return None
            torch.cuda.synchronize()
            # Every rank zeroed its buffer before any rank writes into it.
            comm.barrier()
        peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
        return cls(peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem)


__all__ = [
    "PeerBuffers",
    "PeerTransport",
    "device_supports_fabric",
    "peer_host_ids",
    "peer_host_info",
    "probe_worker_placement",
]
