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
from pathlib import Path
from typing import Optional, Sequence

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

_RETAINED_OWNERS: list[object] = []
_RETAINED_FAILED_IPC = _RETAINED_OWNERS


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
            return cls._create_ipc(mapping, nbytes)
        if transport is PeerTransport.MNNVL:
            return cls._create_mnnvl(mapping, nbytes)
        return None

    @classmethod
    def _create_ipc(cls, mapping: Mapping, nbytes: int) -> Optional["PeerBuffers"]:
        from tensorrt_llm._ipc_utils import (
            IpcMemory,
            _ipc_mem_handle_from_bytes,
            _ipc_mem_handle_to_bytes,
            _raise_if_error,
            cudart,
        )

        from .communicator import Distributed

        if mapping.tp_size > mapping.gpus_per_node:
            return None
        dist = Distributed.get(mapping)
        # A holder only: when collected it frees peer_ptrs[tp_rank] and closes the other peer_ptrs.
        ipc = IpcMemory(mapping, nbytes, False, label="TP peer buffers")
        handle = None
        try:
            # 2 MiB-aligned like IpcMemory: smaller allocations can share an IPC handle.
            size = (nbytes + (1 << 21) - 1) // (1 << 21) * (1 << 21)
            error, ptr = cudart.cudaMalloc(size)
            _raise_if_error(error)
            ipc.adopt_local_buffer(ptr, size)
            _raise_if_error(cudart.cudaMemset(ptr, 0, size)[0])
            error, local_handle = cudart.cudaIpcGetMemHandle(ptr)
            _raise_if_error(error)
            handle = _ipc_mem_handle_to_bytes(local_handle)
        except RuntimeError as e:
            logger.warning(f"IPC peer buffers failed: {e}")
        # A rank whose allocation failed sends None in place of its handle: then no rank opens any.
        try:
            handles = dist.tp_allgather(handle)
        except BaseException:
            if handle is not None:
                cls._quarantine_ipc_memory(ipc)
            raise
        if None in handles:
            return None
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
        except RuntimeError as e:
            logger.warning(f"IPC peer buffers failed: {e}")
            ok = False
        # Opening a peer handle can fail on one rank only: every rank falls back together.
        try:
            all_ok = all(dist.tp_allgather(ok))
        except BaseException:
            cls._quarantine_ipc_memory(ipc)
            raise
        if not all_ok:
            close_ok = True
            for r, ptr in enumerate(ipc.peer_ptrs):
                if r != mapping.tp_rank and ptr != 0:
                    err = cudart.cudaIpcCloseMemHandle(ptr)[0]
                    if err == cudart.cudaError_t.cudaSuccess:
                        ipc.peer_ptrs[r] = 0
                    else:
                        close_ok = False
            try:
                all_closed = all(dist.tp_allgather(close_ok))
            except BaseException:
                cls._quarantine_ipc_memory(ipc)
                raise
            if not all_closed:
                cls._quarantine_ipc_memory(ipc)
                return None
            local_ptr = ipc.peer_ptrs[mapping.tp_rank]
            if local_ptr != 0:
                err = cudart.cudaFree(local_ptr)[0]
                if err != cudart.cudaError_t.cudaSuccess:
                    cls._quarantine_ipc_memory(ipc)
                    return None
                ipc.peer_ptrs[mapping.tp_rank] = 0
            ipc.local_ptr = 0
            ipc.open_ipc = False
            with IpcMemory._live_lock:
                IpcMemory._live.pop(id(ipc), None)
            return None
        # No rank writes before every rank's allocation is zeroed.
        try:
            torch.cuda.synchronize()
            dist.tp_barrier()
        except BaseException:
            cls._quarantine_ipc_memory(ipc)
            raise
        return cls(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc)

    @classmethod
    def _create_mnnvl(cls, mapping: Mapping, nbytes: int) -> Optional["PeerBuffers"]:
        from .mnnvl_memory import TpMnnvlMemory

        # An mpi4py communicator or, without MPI, a ProcessGroupComm: only the calls both have.
        comm = TpMnnvlMemory.get_comm(mapping)
        mem = None
        ok = False
        try:
            mem = TpMnnvlMemory(mapping, nbytes)
            mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].zero_()
            ok = True
        except RuntimeError as e:
            logger.warning(f"MNNVL peer buffers failed: {e}")
        # Importing or mapping a peer handle can fail on one rank only: every rank falls back together.
        try:
            all_ok = all(comm.allgather(ok))
        except BaseException:
            if mem is not None:
                cls._quarantine_mnnvl_memory(mem)
            raise
        if not all_ok:
            if mem is not None:
                try:
                    mem.close()
                except BaseException as e:
                    logger.warning(f"MNNVL peer buffers rollback close failed: {e}")
                    cls._quarantine_mnnvl_memory(mem)
            return None
        assert mem is not None
        try:
            torch.cuda.synchronize()
            # Every rank zeroed its buffer before any rank writes into it.
            comm.barrier()
        except BaseException:
            cls._quarantine_mnnvl_memory(mem)
            raise
        peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
        return cls(peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem)

    @staticmethod
    def _quarantine_ipc_memory(ipc: object) -> None:
        ipc.open_ipc = False  # type: ignore[attr-defined]
        _RETAINED_OWNERS.append(ipc)

    @staticmethod
    def _quarantine_mnnvl_memory(owner: object) -> None:
        quarantine = getattr(owner, "quarantine", None)
        if callable(quarantine):
            quarantine()
        _RETAINED_OWNERS.append(owner)

    @classmethod
    def quarantine_many(cls, bufs_list: Sequence["PeerBuffers"]) -> None:
        """Retain exported PeerBuffers safely until process exit so destructors never free them."""
        from tensorrt_llm._ipc_utils import IpcMemory

        retained_bytes = 0
        for bufs in bufs_list:
            ka = getattr(bufs, "_keepalive", None)
            retained_bytes += int(getattr(bufs, "nbytes", 0))
            if bufs.transport == PeerTransport.IPC and isinstance(ka, IpcMemory):
                cls._quarantine_ipc_memory(ka)
                bufs._keepalive = None
            else:
                quarantine = getattr(ka, "quarantine", None)
                if callable(quarantine):
                    quarantine()
                # Keep bufs._keepalive (e.g. TpMnnvlMemory) attached so the backing export stays mapped.
                _RETAINED_OWNERS.append(bufs)
        if bufs_list:
            logger.warning(
                f"Retaining {len(bufs_list)} peer buffer(s) ({retained_bytes / 1048576:.1f} MiB) "
                "until process exit; restart the worker process to reclaim GPU memory."
            )

    @classmethod
    def close_many_two_phase(
        cls,
        bufs_list: Sequence["PeerBuffers"],
        mapping: Mapping,
        *,
        collective_safe: bool,
        local_ok: bool = True,
        local_error: Optional[BaseException] = None,
    ) -> None:
        """Release PeerBuffers honoring the CUDA IPC and MNNVL collective lifetime contract."""
        if not bufs_list:
            if local_error is not None:
                raise local_error
            return
        if not collective_safe:
            cls.quarantine_many(bufs_list)
            if local_error is not None:
                raise local_error
            return
        from cuda.bindings import runtime as cudart

        from tensorrt_llm._ipc_utils import IpcMemory

        from .communicator import Distributed

        dist = Distributed.get(mapping)
        rank = int(mapping.tp_rank)
        ipc_bufs: list[tuple[PeerBuffers, IpcMemory]] = []
        mnnvl_bufs: list[PeerBuffers] = []
        close_ok = bool(local_ok)
        close_errors: list[str] = []
        # Phase 1: close peer IPC imports on every rank before any rank frees its exported buffer.
        # Keep bufs._keepalive attached until the collective vote completes or owners are quarantined.
        try:
            for bufs in bufs_list:
                ka = getattr(bufs, "_keepalive", None)
                if bufs.transport == PeerTransport.IPC and isinstance(ka, IpcMemory):
                    if local_ok:
                        for r, ptr in enumerate(ka.peer_ptrs):
                            if r != rank and ptr != 0:
                                err = cudart.cudaIpcCloseMemHandle(ptr)[0]
                                if err == cudart.cudaError_t.cudaSuccess:
                                    ka.peer_ptrs[r] = 0
                                else:
                                    close_ok = False
                                    close_errors.append(
                                        f"cudaIpcCloseMemHandle(rank={r}) failed: {err}"
                                    )
                    ipc_bufs.append((bufs, ka))
                else:
                    mnnvl_bufs.append(bufs)
            all_closed = all(dist.tp_allgather(close_ok))
        except BaseException:
            cls.quarantine_many(bufs_list)
            raise
        if not all_closed:
            cls.quarantine_many(bufs_list)
            if local_error is not None:
                raise local_error
            detail = "; ".join(close_errors) or "peer rank failed to drain or close IPC import"
            raise RuntimeError(
                f"PeerOffload V2 IPC import teardown failed; exports retained: {detail}"
            )
        # Phase 2: all peer imports are confirmed closed; release IPC and MNNVL owners explicitly
        # and include all release failures in the final collective vote.
        free_errors: list[str] = []
        for bufs, ka in ipc_bufs:
            bufs._keepalive = None
            local_ptr = ka.peer_ptrs[rank]
            if local_ptr != 0:
                err = cudart.cudaFree(local_ptr)[0]
                if err != cudart.cudaError_t.cudaSuccess:
                    cls._quarantine_ipc_memory(ka)
                    free_errors.append(f"cudaFree(rank={rank}) failed: {err}")
                    continue
                ka.peer_ptrs[rank] = 0
            ka.local_ptr = 0
            ka.open_ipc = False
            with IpcMemory._live_lock:
                IpcMemory._live.pop(id(ka), None)
        for bufs in mnnvl_bufs:
            ka = getattr(bufs, "_keepalive", None)
            if ka is None:
                continue
            close_fn = getattr(ka, "close", None)
            try:
                if callable(close_fn):
                    close_fn()
                elif hasattr(ka, "ptr") and hasattr(type(ka), "close_mnnvl_memory"):
                    type(ka).close_mnnvl_memory(ka.ptr)
            except BaseException as err:
                quarantine = getattr(ka, "quarantine", None)
                if callable(quarantine):
                    quarantine()
                _RETAINED_OWNERS.append(bufs)
                free_errors.append(f"MNNVL close(rank={rank}) failed: {err}")
                continue
            bufs._keepalive = None
        all_freed = all(dist.tp_allgather(not free_errors))
        if free_errors:
            raise RuntimeError(f"PeerOffload V2 export free failed: {'; '.join(free_errors)}")
        if not all_freed:
            raise RuntimeError("PeerOffload V2 export free failed on peer rank")


__all__ = [
    "PeerBuffers",
    "PeerTransport",
    "device_supports_fabric",
    "peer_host_ids",
    "peer_host_info",
    "probe_worker_placement",
]
