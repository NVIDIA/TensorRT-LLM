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

import base64
import enum
import json
import socket
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

_RETAINED_OWNERS: list[object] = []
_RETAINED_FAILED_IPC = _RETAINED_OWNERS


def _encode_host_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, bytes):
        return {"__type__": "bytes", "v": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "v": [_encode_host_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_host_obj(x) for x in obj]
    if isinstance(obj, dict):
        if "__type__" in obj:
            return {"__type__": "dict", "v": [[k, _encode_host_obj(v)] for k, v in obj.items()]}
        return {k: _encode_host_obj(v) for k, v in obj.items()}
    raise TypeError(f"tp_allgather_host does not support type {type(obj).__name__}")


def _decode_host_obj(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_decode_host_obj(x) for x in obj]
    if isinstance(obj, dict):
        tag = obj.get("__type__")
        if tag == "bytes":
            return base64.b64decode(obj["v"].encode("ascii"))
        if tag == "tuple":
            return tuple(_decode_host_obj(x) for x in obj["v"])
        if tag == "dict":
            return {k: _decode_host_obj(v) for k, v in obj["v"]}
        return {k: _decode_host_obj(v) for k, v in obj.items()}
    return obj


def tp_allgather_host(dist: Any, obj: Any) -> list[Any]:
    """Host-only TP allgather that never invokes CUDA/NCCL even under TorchDist.

    When ``TLLM_CUDA_OBJECT_COLLECTIVES=1``, ``TorchDist.tp_allgather`` routes Python objects
    through a CUDA/NCCL subgroup and fails on a poisoned CUDA context. This helper uses pure-CPU
    ``torch.distributed.all_gather`` on ``tp_group_pg`` (which dispatches to the CPU/Gloo backend
    of hybrid ``cuda:nccl,cpu:gloo`` groups) with zero CUDA calls.
    """
    from .communicator import TorchDist

    if isinstance(dist, TorchDist):
        pg = getattr(getattr(dist, "mapping", None), "tp_group_pg", None)
        if pg is not None:
            import torch.distributed as tdist

            world_size = int(pg.size())
            payload = json.dumps(_encode_host_obj(obj), separators=(",", ":")).encode("utf-8")
            len_tensor = torch.tensor([len(payload)], dtype=torch.int64, device="cpu")
            len_rows = [torch.empty_like(len_tensor) for _ in range(world_size)]
            tdist.all_gather(len_rows, len_tensor, group=pg)
            lengths = [int(row.item()) for row in len_rows]
            max_len = max(lengths, default=0)
            if max_len == 0:
                return [None] * world_size
            send_buf = torch.zeros(max_len, dtype=torch.uint8, device="cpu")
            if payload:
                send_buf[: len(payload)] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            recv_bufs = [torch.empty_like(send_buf) for _ in range(world_size)]
            tdist.all_gather(recv_bufs, send_buf, group=pg)
            return [
                _decode_host_obj(json.loads(bytes(buf[:length].tolist()).decode("utf-8")))
                for buf, length in zip(recv_bufs, lengths)
            ]
    return list(dist.tp_allgather(obj))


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

    All ranks agree on ordinary ``Exception`` setup failures and return ``None`` together.
    Non-``Exception`` interrupts (``KeyboardInterrupt``, ``SystemExit``) skip subsequent setup,
    rollback, and phase-2 release collectives, quarantine exported buffers locally, and re-raise
    immediately; peers wait in their collective until group teardown. Two sites still vote on
    captured interrupts before re-raising: ``allocation_scope.__enter__`` in
    ``py_executor_creator._init_peer_offload_session()`` and local channel drains feeding
    :meth:`close_many_two_phase`.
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
        their setup failed with an ``Exception`` on any rank.

        Collective over the TP group: every rank calls it at the same point. ``transport``
        overrides the group's own (IPC within a node, MNNVL across nodes).
        An ``Exception`` during automatic probing raises on every rank; non-``Exception``
        interrupts skip remaining votes and re-raise locally.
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
        raw_ptr = 0
        adopted = False
        try:
            # 2 MiB-aligned like IpcMemory: smaller allocations can share an IPC handle.
            size = (nbytes + (1 << 21) - 1) // (1 << 21) * (1 << 21)
            error, ptr = cudart.cudaMalloc(size)
            _raise_if_error(error)
            raw_ptr = int(ptr)
            ipc.adopt_local_buffer(raw_ptr, size)
            adopted = True
            _raise_if_error(cudart.cudaMemset(raw_ptr, 0, size)[0])
            error, local_handle = cudart.cudaIpcGetMemHandle(raw_ptr)
            _raise_if_error(error)
            handle = _ipc_mem_handle_to_bytes(local_handle)
        except Exception as e:
            logger.warning(f"IPC peer buffers failed: {e}")
            if raw_ptr != 0 and not adopted:
                try:
                    err = cudart.cudaFree(raw_ptr)[0]
                    if err != cudart.cudaError_t.cudaSuccess:
                        logger.warning(f"IPC peer buffers cleanup cudaFree failed: {err}")
                except Exception as free_err:
                    logger.warning(f"IPC peer buffers cleanup cudaFree raised: {free_err}")
        except BaseException:
            if raw_ptr != 0 and not adopted:
                try:
                    cudart.cudaFree(raw_ptr)
                except Exception:
                    pass
            raise
        # A rank whose allocation failed sends None in place of its handle: then no rank opens any.
        try:
            handles = tp_allgather_host(dist, handle)
        except BaseException:
            if handle is not None:
                cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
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
        except Exception as e:
            logger.warning(f"IPC peer buffers failed: {e}")
            ok = False
        except BaseException:
            cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
            raise
        # Opening a peer handle can fail on one rank only: every rank falls back together.
        try:
            all_ok = all(tp_allgather_host(dist, ok))
        except BaseException:
            cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
            raise
        if not all_ok:
            close_ok = True
            try:
                for r, ptr in enumerate(ipc.peer_ptrs):
                    if r != mapping.tp_rank and ptr != 0:
                        try:
                            err = cudart.cudaIpcCloseMemHandle(ptr)[0]
                        except Exception as close_err:
                            logger.warning(
                                f"IPC peer buffers rollback close(rank={r}) raised: {close_err}"
                            )
                            close_ok = False
                            continue
                        if err == cudart.cudaError_t.cudaSuccess:
                            ipc.peer_ptrs[r] = 0
                        else:
                            close_ok = False
            except BaseException:
                cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                raise
            try:
                all_closed = all(tp_allgather_host(dist, close_ok))
            except BaseException:
                cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                raise
            if not all_closed:
                cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                raise RuntimeError(
                    "IPC peer buffers rollback close failed; export retained until process exit"
                )
            free_ok = True
            local_ptr = ipc.peer_ptrs[mapping.tp_rank]
            if local_ptr != 0:
                try:
                    err = cudart.cudaFree(local_ptr)[0]
                except Exception as free_err:
                    logger.warning(f"IPC peer buffers rollback cudaFree raised: {free_err}")
                    cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                    free_ok = False
                except BaseException:
                    cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                    raise
                else:
                    if err != cudart.cudaError_t.cudaSuccess:
                        cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
                        free_ok = False
                    else:
                        ipc.peer_ptrs[mapping.tp_rank] = 0
            if free_ok:
                ipc.local_ptr = 0
                ipc.open_ipc = False
                with IpcMemory._live_lock:
                    IpcMemory._live.pop(id(ipc), None)
            all_freed = all(tp_allgather_host(dist, free_ok))
            if not all_freed:
                raise RuntimeError(
                    "IPC peer buffers rollback free failed; export retained until process exit"
                )
            return None
        # No rank writes before every rank's allocation is zeroed.
        # Vote on local synchronize status through a host-only collective so a single-rank async
        # CUDA error never strands healthy peers inside a trailing barrier or NCCL collective.
        sync_error: Optional[Exception] = None
        try:
            torch.cuda.synchronize()
        except Exception as exc:
            sync_error = exc
        except BaseException:
            cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
            raise
        try:
            sync_ok_by_rank = tp_allgather_host(dist, sync_error is None)
        except BaseException:
            cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
            if sync_error is not None:
                raise sync_error
            raise
        if not all(sync_ok_by_rank):
            cls._quarantine_ipc_memory(ipc, nbytes=nbytes)
            if sync_error is not None:
                raise sync_error
            raise RuntimeError("IPC peer buffers CUDA synchronize failed on peer rank")
        return cls(ipc.local_ptr, ipc.peer_ptrs, nbytes, PeerTransport.IPC, ipc)

    @classmethod
    def _create_mnnvl(cls, mapping: Mapping, nbytes: int) -> Optional["PeerBuffers"]:
        from .mnnvl_memory import MnnvlCollectiveError, TpMnnvlMemory

        # An mpi4py communicator or, without MPI, a ProcessGroupComm: only the calls both have.
        comm = TpMnnvlMemory.get_comm(mapping)
        mem = None
        ok = False
        sync_error: Optional[Exception] = None
        try:
            mem = TpMnnvlMemory(mapping, nbytes)
            mem.as_torch_strided_tensor(torch.uint8)[mapping.tp_rank].zero_()
            ok = True
        except (MnnvlCollectiveError, TimeoutError):
            raise
        except Exception as e:
            logger.warning(f"MNNVL peer buffers failed: {e}")
        except BaseException:
            if mem is not None:
                cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
            raise
        # Synchronize before voting or rolling back so mem.close() (cuMemUnmap) never races an
        # in-flight zero_() kernel, and vote via allgather so a single-rank sync failure never
        # strands peers in a trailing barrier.
        if mem is not None:
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                sync_error = exc
                ok = False
            except BaseException:
                cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
                raise
        try:
            votes = comm.allgather((ok, sync_error is None))
        except BaseException:
            if mem is not None:
                cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
            if sync_error is not None:
                raise sync_error
            raise
        if not all(sync_ok for _, sync_ok in votes):
            if mem is not None:
                cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
            if sync_error is not None:
                raise sync_error
            raise RuntimeError("MNNVL peer buffers CUDA synchronize failed on peer rank")
        if not all(setup_ok for setup_ok, _ in votes):
            close_ok = True
            close_error: Optional[Exception] = None
            if mem is not None:
                try:
                    mem.close()
                except Exception as e:
                    logger.warning(f"MNNVL peer buffers rollback close failed: {e}")
                    cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
                    close_ok = False
                    close_error = e
                except BaseException:
                    cls._quarantine_mnnvl_memory(mem, nbytes=nbytes)
                    raise
            all_closed = all(comm.allgather(close_ok))
            if not all_closed:
                if close_error is not None:
                    raise RuntimeError(
                        f"MNNVL peer buffers rollback close failed: {close_error}"
                    ) from close_error
                raise RuntimeError(
                    "MNNVL peer buffers rollback close failed on peer rank; "
                    "allocation retained until process exit"
                )
            return None
        assert mem is not None
        peers = [mem.ptr + r * mem.rank_stride for r in range(mapping.tp_size)]
        return cls(peers[mapping.tp_rank], peers, nbytes, PeerTransport.MNNVL, mem)

    @staticmethod
    def _log_retained_owners(count: int, retained_bytes: int) -> None:
        if count <= 0:
            return
        logger.warning(
            f"Retaining {count} peer buffer(s) ({retained_bytes / 1048576:.1f} MiB) "
            "until process exit; restart the worker process to reclaim GPU memory."
        )

    @classmethod
    def _quarantine_ipc_memory(cls, ipc: object, *, nbytes: Optional[int] = None) -> None:
        ipc.open_ipc = False  # type: ignore[attr-defined]
        _RETAINED_OWNERS.append(ipc)
        if nbytes is not None:
            cls._log_retained_owners(1, int(nbytes))

    @classmethod
    def _quarantine_mnnvl_memory(cls, owner: object, *, nbytes: Optional[int] = None) -> None:
        quarantine = getattr(owner, "quarantine", None)
        if callable(quarantine):
            quarantine()
        _RETAINED_OWNERS.append(owner)
        if nbytes is not None:
            cls._log_retained_owners(1, int(nbytes))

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
        cls._log_retained_owners(len(bufs_list), retained_bytes)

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
                                try:
                                    err = cudart.cudaIpcCloseMemHandle(ptr)[0]
                                except Exception as close_exc:
                                    close_ok = False
                                    close_errors.append(
                                        f"cudaIpcCloseMemHandle(rank={r}) raised: {close_exc}"
                                    )
                                    continue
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
            all_closed = all(tp_allgather_host(dist, close_ok))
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
        retained_count = 0
        retained_bytes = 0
        for idx, (bufs, ka) in enumerate(ipc_bufs):
            bufs._keepalive = None
            local_ptr = ka.peer_ptrs[rank]
            if local_ptr != 0:
                try:
                    err = cudart.cudaFree(local_ptr)[0]
                except Exception as free_exc:
                    cls._quarantine_ipc_memory(ka)
                    retained_count += 1
                    retained_bytes += int(getattr(bufs, "nbytes", 0))
                    free_errors.append(f"cudaFree(rank={rank}) raised: {free_exc}")
                    continue
                except BaseException:
                    cls._quarantine_ipc_memory(ka, nbytes=int(getattr(bufs, "nbytes", 0)))
                    cls._log_retained_owners(retained_count, retained_bytes)
                    remaining_bufs = [b for b, _ in ipc_bufs[idx + 1 :]] + mnnvl_bufs
                    if remaining_bufs:
                        cls.quarantine_many(remaining_bufs)
                    raise
                if err != cudart.cudaError_t.cudaSuccess:
                    cls._quarantine_ipc_memory(ka)
                    retained_count += 1
                    retained_bytes += int(getattr(bufs, "nbytes", 0))
                    free_errors.append(f"cudaFree(rank={rank}) failed: {err}")
                    continue
                ka.peer_ptrs[rank] = 0
            ka.local_ptr = 0
            ka.open_ipc = False
            with IpcMemory._live_lock:
                IpcMemory._live.pop(id(ka), None)
        for idx, bufs in enumerate(mnnvl_bufs):
            ka = getattr(bufs, "_keepalive", None)
            if ka is None:
                continue
            close_fn = getattr(ka, "close", None)
            try:
                if callable(close_fn):
                    close_fn()
                elif hasattr(ka, "ptr") and hasattr(type(ka), "close_mnnvl_memory"):
                    type(ka).close_mnnvl_memory(ka.ptr)
            except Exception as err:
                quarantine = getattr(ka, "quarantine", None)
                if callable(quarantine):
                    quarantine()
                _RETAINED_OWNERS.append(bufs)
                retained_count += 1
                retained_bytes += int(getattr(bufs, "nbytes", 0))
                free_errors.append(f"MNNVL close(rank={rank}) failed: {err}")
                continue
            except BaseException:
                cls._log_retained_owners(retained_count, retained_bytes)
                cls.quarantine_many(mnnvl_bufs[idx:])
                raise
            bufs._keepalive = None
        cls._log_retained_owners(retained_count, retained_bytes)
        all_freed = all(tp_allgather_host(dist, not free_errors))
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
