# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable host migration sources for Kimi EPLB on one tray or an NVLink domain."""

from __future__ import annotations

import array
import ctypes
import mmap
import os
import socket
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch
from cuda.bindings import driver as cuda

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._torch.modules.dwdp import vmm
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import HostMoeTensorSharer
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.mnnvl_memory import ProcessGroupComm

_FABRIC = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC


def _allocate_host_shard(size: int, prop: cuda.CUmemAllocationProp) -> int:
    def create(node: int) -> int | None:
        prop.location.id = node
        result = cuda.cuMemCreate(size, prop, 0)
        if result[0] == cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
            return None
        return vmm.check_cu_result(result)

    preferred = prop.location.id
    handle = create(preferred)
    if handle is not None:
        return handle

    from tensorrt_llm._torch.pyexecutor.kv_cache.host_memory import (
        host_numa_nodes,
        node_compaction_lock,
        place_chunks,
    )

    nodes = [preferred, *(node for node in host_numa_nodes() if node != preferred)]
    for node in nodes[1:]:
        handle = create(node)
        if handle is not None:
            return handle
    # CUDA host fabric allocations require 2 MiB pages. Recover at most one shard's
    # worth of contiguous memory at a time, serialized with the other ranks on that socket.
    handles, _ = place_chunks(
        1,
        nodes,
        create,
        chunk_gib=size / (1 << 30),
        reserve_gib=0,
        node_lock=lambda node: node_compaction_lock(
            "/dev/shm",
            f"eplb-{os.getuid()}",
            node,  # nosec B108
        ),
    )
    if not handles:
        raise RuntimeError(
            f"Cannot allocate {size} bytes of fabric host memory on NUMA nodes {nodes}"
        )
    return handles[0]


def _map_shard(handle: int, size: int, alignment: int, device: int, cleanup: ExitStack) -> int:
    address = vmm.reserve_va(size, alignment)
    cleanup.callback(vmm.free_va, address, size)
    vmm.map_handle(address, size, handle)
    cleanup.callback(vmm.unmap_va, address, size)
    vmm.set_access(address, size, device)
    return address


class MappedHostWeights(HostMoeTensorSharer):
    """Register native weight pointers and retain their backing until the updater stops."""

    def __init__(self, sharer: HostMoeTensorSharer) -> None:
        super().__init__(sharer.layer_id, sharer.expert_count, sharer.shared_mpi_comm)
        self.set_shared_memory_base_name(sharer.shared_memory_base_name)
        self._mappings: ExitStack | None = None
        self._shards: list[tuple[range, dict[str, torch.Tensor]]] = []

    @staticmethod
    def _planes(
        arena: torch.Tensor, params: dict[str, torch.Tensor], count: int
    ) -> Iterator[tuple[str, torch.Tensor]]:
        offset = 0
        for name, param in params.items():
            size = count * param[0].nbytes
            plane = arena[offset : offset + size].view(param.dtype)
            yield name, plane.view(count, *param.shape[1:])
            offset += vmm.align_up(size, 256)

    def finalize_host_tensor_sharing(self, add_host_weight_fn: Callable) -> None:
        for experts, planes in self._shards:
            for name, rows in planes.items():
                for expert, row in zip(experts, rows.unbind(), strict=True):
                    add_host_weight_fn(expert, name, row)
        self._shards.clear()

    def pre_shutdown_cleanup(self) -> None:
        self._shards.clear()
        if self._mappings is not None:
            self._mappings.close()
            self._mappings = None


class FabricHostWeights(MappedHostWeights):
    """Give the native H2D updater a local CUDA mapping of every rank's Grace DRAM shard."""

    def _export_primary(
        self, params: dict[str, torch.Tensor], count: int, device: int, cleanup: ExitStack
    ) -> tuple[int, tuple[bytes, int, int]]:
        prop = vmm.get_allocation_prop(device)
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        prop.location.id = vmm.check_cu_result(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device
            )
        )
        granularity = vmm.check_cu_result(
            cuda.cuMemGetAllocationGranularity(
                prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
            )
        )
        nbytes = sum(vmm.align_up(count * p[0].nbytes, 256) for p in params.values())
        size = vmm.align_up(nbytes, granularity)
        handle = _allocate_host_shard(size, prop)
        cleanup.callback(vmm.release_handle, handle)
        address = _map_shard(handle, size, granularity, device, cleanup)
        host_access = cuda.CUmemAccessDesc()
        host_access.location = prop.location
        host_access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        vmm.check_cu_result(cuda.cuMemSetAccess(address, size, [host_access], 1))
        host = torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(address), dtype=torch.uint8)
        for name, dest in self._planes(host, params, count):
            dest.copy_(params[name][:count])
        exported = vmm.check_cu_result(cuda.cuMemExportToShareableHandle(handle, _FABRIC, 0))
        return address, (bytes(exported.data), size, granularity)

    def publish(
        self, comm: MPI.Comm | ProcessGroupComm, primary: range, params: dict[str, torch.Tensor]
    ) -> None:
        """Copy the primary slots once and exchange their handles and expert ranges."""
        if self._mappings is not None:
            raise RuntimeError("EPLB host weights have already been published")
        device = torch.cuda.current_device()
        with ExitStack() as cleanup:
            export = None
            local_address = 0
            error = None
            try:
                if primary:
                    local_address, export = self._export_primary(
                        params, len(primary), device, cleanup
                    )
            except (RuntimeError, MemoryError, OSError) as exc:
                error = str(exc)

            shares = comm.allgather((primary, export, error))
            for peers, _, failure in shares:
                if failure is not None:
                    raise RuntimeError(f"Cannot publish Grace DRAM for experts {peers}: {failure}")
            shards = []
            try:
                for peers, info, _ in shares:
                    if not peers:
                        continue
                    payload, size, granularity = info
                    address = local_address
                    if peers != primary:
                        imported = vmm.check_cu_result(
                            cuda.cuMemImportFromShareableHandle(payload, _FABRIC)
                        )
                        cleanup.callback(vmm.release_handle, imported)
                        address = _map_shard(imported, size, granularity, device, cleanup)
                    # CPU access is local to the owner. The updater uses the CUDA VA for H2D,
                    # including for a source in another tray's physical host memory.
                    arena = pack_strided_memory(address, size, size, 1, torch.uint8, device).view(
                        -1
                    )
                    shards.append((peers, dict(self._planes(arena, params, len(peers)))))
            except (RuntimeError, MemoryError, OSError) as exc:
                error = str(exc)
            for failure in comm.allgather(error):
                if failure is not None:
                    raise RuntimeError(
                        f"Cannot map EPLB host weights in the NVLink domain: {failure}"
                    )
            self._shards = shards
            self._mappings = cleanup.pop_all()


_MEMORY_FS_TYPES = frozenset({"tmpfs", "ramfs"})
_FD_EXCHANGE_TIMEOUT_S = 60.0


def _fs_type_for_path(path: str) -> str | None:
    """Return the Linux filesystem type hosting ``path`` from ``/proc/self/mounts``, or None."""
    try:
        real = os.path.realpath(path)
        best_mount = ""
        best_type = None
        with open("/proc/self/mounts", encoding="utf-8") as mounts:
            for line in mounts:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount = parts[1].replace("\\040", " ")
                if real == mount or real.startswith(mount.rstrip("/") + "/"):
                    if len(mount) > len(best_mount):
                        best_mount = mount
                        best_type = parts[2]
        return best_type
    except OSError:
        return None


def _is_disk_scratch_dir(path: str | None) -> bool:
    if not path or not os.path.isdir(path) or not os.access(path, os.W_OK | os.X_OK):
        return False
    fs_type = _fs_type_for_path(path)
    return fs_type not in _MEMORY_FS_TYPES


def select_local_scratch_dir() -> str:
    """Choose a writable disk-backed node-local scratch directory, avoiding tmpfs/ramfs."""
    candidates: list[str] = []
    if tempfile.tempdir:
        candidates.append(tempfile.tempdir)
    for env_name in ("TMPDIR", "TEMP", "TMP"):
        val = os.environ.get(env_name)
        if val:
            candidates.append(val)
    candidates.extend(
        ("/raid/scratch", "/raid", "/var/tmp", "/tmp")  # nosec B108
    )
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if _is_disk_scratch_dir(cand):
            return cand
    fallback = tempfile.gettempdir()
    logger.warning(
        f"LocalHostWeights found no non-tmpfs scratch directory; falling back to {fallback!r}"
    )
    return fallback


def _send_fd(conn: socket.socket, fd: int) -> None:
    fds = array.array("i", [fd])
    conn.sendmsg([b"f"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)])


def _recv_fd(conn: socket.socket) -> int:
    fds = array.array("i")
    _, ancdata, _, _ = conn.recvmsg(1, socket.CMSG_SPACE(fds.itemsize))
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
    if len(fds) != 1:
        raise OSError(f"Expected 1 file descriptor over SCM_RIGHTS, got {len(fds)}")
    return int(fds[0])


def _mmap_private_tensor(fd: int, nbytes: int, cleanup: ExitStack) -> torch.Tensor:
    mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    try:
        arena = torch.frombuffer(mm, dtype=torch.uint8)
    except Exception:
        mm.close()
        raise

    def _close_mmap(m: mmap.mmap = mm) -> None:
        try:
            m.close()
        except BufferError:
            # A caller may still hold a view tensor; let GC reclaim and unmap once views drop.
            pass

    cleanup.callback(_close_mmap)
    return arena


class LocalHostWeights(MappedHostWeights):
    """Map immutable, reclaimable expert weights across the EP ranks on a shared tray.

    Each rank writes its primary slots into an anonymous unlinked ``TemporaryFile`` on disk-backed
    node-local scratch and passes the open file descriptor to co-located peers over an abstract
    Unix domain socket (``SCM_RIGHTS``). Because neither the weight file nor the socket has a
    filesystem path, killing a worker at any point leaves zero leaked files on disk.
    """

    def publish(self, primary: range, params: dict[str, torch.Tensor]) -> None:
        if self._mappings is not None:
            raise RuntimeError("EPLB host weights have already been published")
        comm = self.shared_mpi_comm
        my_rank = comm.Get_rank()
        local_size = comm.Get_size()
        error = None
        count = len(primary)
        size = sum(vmm.align_up(count * param[0].nbytes, 256) for param in params.values())
        with ExitStack() as files:
            backing = None
            srv = None
            sock_addr = None
            try:
                if count:
                    scratch_dir = select_local_scratch_dir()
                    backing = files.enter_context(
                        tempfile.TemporaryFile(dir=scratch_dir, prefix="kimi-eplb-")
                    )
                    backing.truncate(size)
                    # Bound the device-to-host scratch independently of the number of experts.
                    buf = torch.empty(min(32 << 20, size), dtype=torch.uint8, device="cpu")
                    offset = 0
                    for param in params.values():
                        data = param[:count].view(torch.uint8).reshape(-1)
                        backing.seek(offset)
                        for chunk in data.split(buf.numel()):
                            part = buf[: chunk.numel()]
                            part.copy_(chunk)
                            backing.write(memoryview(part.numpy()))
                        offset += vmm.align_up(data.numel(), 256)
                    backing.flush()
                    os.fsync(backing.fileno())
                    os.posix_fadvise(backing.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
                    if local_size > 1:
                        srv = files.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                        sock_addr = (
                            f"\0kimi-eplb-{os.getpid()}-{self.layer_id}-{uuid.uuid4().hex}".encode()
                        )
                        srv.bind(sock_addr)
                        srv.listen(local_size)
                        srv.settimeout(_FD_EXCHANGE_TIMEOUT_S)
            except (RuntimeError, OSError, MemoryError) as exc:
                error = str(exc)
            shares = comm.allgather((my_rank, primary, sock_addr, size, error))
            for _, _, _, _, failure in shares:
                if failure is not None:
                    raise RuntimeError(f"Cannot write local EPLB migration weights: {failure}")

            with ExitStack() as cleanup:
                arenas: list[torch.Tensor] = []
                shards: list[tuple[range, dict[str, torch.Tensor]]] = []
                for sender_rank, experts, peer_addr, nbytes, _ in shares:
                    if not experts:
                        continue
                    try:
                        if sender_rank == my_rank:
                            assert backing is not None
                            arena = _mmap_private_tensor(backing.fileno(), nbytes, cleanup)
                            arenas.append(arena)
                            shards.append(
                                (experts, dict(self._planes(arena, params, len(experts))))
                            )
                            if srv is not None:
                                for _ in range(local_size - 1):
                                    conn, _ = srv.accept()
                                    try:
                                        conn.settimeout(_FD_EXCHANGE_TIMEOUT_S)
                                        _send_fd(conn, backing.fileno())
                                    finally:
                                        conn.close()
                        else:
                            assert peer_addr is not None
                            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                                cli.settimeout(_FD_EXCHANGE_TIMEOUT_S)
                                cli.connect(peer_addr)
                                peer_fd = _recv_fd(cli)
                            try:
                                arena = _mmap_private_tensor(peer_fd, nbytes, cleanup)
                            finally:
                                os.close(peer_fd)
                            arenas.append(arena)
                            shards.append(
                                (experts, dict(self._planes(arena, params, len(experts))))
                            )
                    except (RuntimeError, OSError, MemoryError) as exc:
                        if error is None:
                            error = str(exc)
                # LIFO: release tensor views holding buffer exports before closing mmap objects.
                cleanup.callback(arenas.clear)
                cleanup.callback(shards.clear)
                # All ranks establish their mappings before the producer closes its descriptor.
                for failure in comm.allgather(error):
                    if failure is not None:
                        raise RuntimeError(f"Cannot map local EPLB migration weights: {failure}")
                self._shards = shards
                self._mappings = cleanup.pop_all()
