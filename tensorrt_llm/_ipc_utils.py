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
import struct
import sys
import threading
from typing import List, Tuple

try:
    from cuda.bindings import driver as cuda
    from cuda.bindings import runtime as cudart
except ImportError:
    from cuda import cuda, cudart

from .logger import logger
from .mapping import Mapping
from .math_utils import pad_up

# Must match CUDA_IPC_HANDLE_SIZE / CU_IPC_HANDLE_SIZE.
_IPC_MEM_HANDLE_SIZE = 64


def _raise_if_error(error: cudart.cudaError_t | cuda.CUresult):
    if isinstance(error, cudart.cudaError_t):
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Runtime API error: {repr(error)}")
    if isinstance(error, cuda.CUresult):
        if error != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver API error: {repr(error)}")


def _ipc_mem_handle_to_bytes(handle) -> bytes:
    """Serialize a cudaIpcMemHandle across cuda-python / cuda-bindings versions."""
    reserved = getattr(handle, "reserved", None)
    if reserved is not None:
        return bytes(reserved)
    # Some cuda-bindings builds omit the .reserved attribute on cudaIpcMemHandle_t.
    return ctypes.string_at(handle.getPtr(), _IPC_MEM_HANDLE_SIZE)


def _ipc_mem_handle_from_bytes(data: bytes):
    """Rebuild a cudaIpcMemHandle from the opaque 64-byte payload."""
    handle = cudart.cudaIpcMemHandle_t()
    if hasattr(handle, "reserved"):
        try:
            handle.reserved = data
        except TypeError:
            # Older bindings expect list[int] rather than bytes.
            handle.reserved = list(data)
    else:
        if len(data) != _IPC_MEM_HANDLE_SIZE:
            raise ValueError(
                f"Invalid CUDA IPC mem handle size: {len(data)} (expected {_IPC_MEM_HANDLE_SIZE})"
            )
        ctypes.memmove(handle.getPtr(), data, _IPC_MEM_HANDLE_SIZE)
    return handle


def can_access_peer(mapping: Mapping) -> bool:
    src_node = mapping.local_rank

    for rank in mapping.tp_group:
        dest_node = mapping.get_local_rank(rank)

        # Early exit if devices are on different nodes
        if mapping.get_node_rank(rank) != mapping.node_rank:
            logger.info(
                f"Detect inter-node TP between rank {mapping.rank} and rank {rank}, fail to access peer GPU memory"
            )
            return False

        # Skip if same device
        if dest_node == src_node:
            continue

        error, result = cudart.cudaDeviceCanAccessPeer(src_node, dest_node)
        _raise_if_error(error)

        if result == 0:
            logger.info(
                f"cudaDeviceCanAccessPeer failed for device: {src_node} peerDevice: {dest_node}"
            )
            return False

    return True


def _ipc_aligned_size(size: int) -> int:
    """The size ``open_ipc_memory`` allocates for a request of ``size`` bytes."""
    # See allocateIpcMemory in cpp/tensorrt_llm/runtime/ipcUtils.cpp for the 2 MiB alignment.
    return pad_up(size, 1 << 21)


class IpcMemory:
    """A buffer on this GPU that the other ranks of the TP group map through CUDA IPC."""

    # WARNING: Must in sync with FLAGS_SIZE in cpp/include/tensorrt_llm/runtime/ipcUtils.h
    # (Max all reduce blocks + 1) * sizeof(int)
    IPC_BARRIERS_SIZE_PER_GPU = (24 + 1) * 4

    #: ``id(instance) -> (device, label, nbytes)`` for each instance whose local buffer is allocated, for
    #: ``live_allocations``. Reports read it from other threads while buffers are created and freed, so every access
    #: holds ``_live_lock``. The lock is reentrant because a garbage collection on the thread that holds it can run
    #: ``__del__``.
    _live: dict[int, tuple[int, str, int]] = {}
    _live_lock = threading.RLock()
    _uncertain: list["IpcMemory"] = []

    def __init__(
        self, mapping: Mapping, size: int, open_ipc: bool = True, label: str = "IPC peer buffers"
    ) -> None:
        """``label`` names what the buffer is for in memory reports."""
        self.mapping = mapping
        self.open_ipc = False
        self._close_failed = False
        self.peer_ptrs = [0] * mapping.tp_size
        self.local_ptr = 0
        self.label = label
        self.nbytes = 0
        self.device = -1

        if open_ipc and mapping.tp_size <= mapping.gpus_per_node:
            self._open(size, True)

    def _open(self, size: int, set_to_zero: bool) -> None:
        from ._torch.distributed.peer_buffers import PeerBuffers

        if PeerBuffers._create_ipc(self.mapping, size, 0 if set_to_zero else None, self) is None:
            raise RuntimeError("CUDA IPC allocation failed on a TP rank")

    @staticmethod
    def live_allocations(device: int) -> dict[str, tuple[int, int]]:
        """``label -> (count, bytes)`` of the local buffers allocated on ``device`` and not yet freed.

        Peer mappings are not counted: they map memory another rank allocated.
        """
        with IpcMemory._live_lock:
            records = list(IpcMemory._live.values())
        usage: dict[str, tuple[int, int]] = {}
        for record_device, label, record_bytes in records:
            if record_device == device:
                count, nbytes = usage.get(label, (0, 0))
                usage[label] = (count + 1, nbytes + record_bytes)
        return usage

    def adopt_local_buffer(self, ptr: int, nbytes: int) -> None:
        """Take ownership of a local buffer of ``nbytes`` that the caller allocated with ``cudaMalloc``.

        The buffer is listed in ``live_allocations`` and freed with this instance, like one from
        ``open_ipc_memory``. The caller opens the peer mappings into ``peer_ptrs`` itself.
        """
        # Take ownership before the first fallible CUDA call.
        self.open_ipc = True
        self.local_ptr = self.peer_ptrs[self.mapping.tp_rank] = ptr
        error, device = cudart.cudaGetDevice()
        _raise_if_error(error)
        self.nbytes = nbytes
        self.device = device
        self._track()

    def relabel(self, label: str) -> None:
        """Name what the buffer is for in memory reports, for a buffer created without a label."""
        with IpcMemory._live_lock:
            self.label = label
            if id(self) in IpcMemory._live:
                IpcMemory._live[id(self)] = (self.device, label, self.nbytes)

    def _track(self) -> None:
        """List this instance's local buffer in ``live_allocations`` until the instance is deleted."""
        with IpcMemory._live_lock:
            IpcMemory._live[id(self)] = (self.device, self.label, self.nbytes)

    def close_imports(self) -> None:
        """Close each imported mapping once. Preserve any ambiguous pointers."""
        if self._close_failed:
            raise RuntimeError("Previous CUDA IPC close failed")
        first_error = None
        for rank, ptr in enumerate(self.peer_ptrs):
            if rank == self.mapping.tp_rank or not ptr:
                continue
            try:
                _raise_if_error(cudart.cudaIpcCloseMemHandle(ptr)[0])
                self.peer_ptrs[rank] = 0
            except BaseException as error:
                first_error = first_error or error
        if first_error is not None:
            self._close_failed = True
            self._uncertain.append(self)
            raise first_error

    def close(self) -> None:
        """Release a quiescent holder. Never retry an ambiguous free."""
        if self.open_ipc:
            self.close_imports()
            self.open_ipc = False
            try:
                _raise_if_error(cudart.cudaFree(self.local_ptr)[0])
            except BaseException:
                self._close_failed = True
                self._uncertain.append(self)
                raise
            self.local_ptr = self.peer_ptrs[self.mapping.tp_rank] = 0
        if getattr(self, "_close_failed", False):
            raise RuntimeError("Previous CUDA IPC close failed")
        with IpcMemory._live_lock:
            IpcMemory._live.pop(id(self), None)

    def __del__(self) -> None:
        if not sys.is_finalizing() and not getattr(self, "_close_failed", False):
            self.close()

    def serialize(self) -> List[int]:
        buffer = bytes(0)
        for ptr in self.peer_ptrs:
            buffer += struct.pack("P", ptr)

        return array.array("Q", buffer).tolist()

    @staticmethod
    def open_ipc_memory(
        mapping: Mapping, size: int, set_to_zero: bool = False
    ) -> Tuple[List[int], int]:
        """Allocates a buffer with the given *size* on each GPU. Then, enables IPC communication between TP groups.
        Returns a list of buffer pointers, buffers[i] is a handle to the corresponding buffer residing on GPU #i.
        Call close_ipc_handle with the *buffer*.
        """

        owner = IpcMemory(mapping, size, False)
        owner._open(size, set_to_zero)
        owner.open_ipc = False  # The raw-pointer caller now owns every slot.
        return owner.peer_ptrs, owner.local_ptr

    @staticmethod
    def close_ipc_memory(mapping: Mapping, peer_ptrs: List[int]):
        owner = IpcMemory(mapping, 0, False)
        owner.peer_ptrs = peer_ptrs
        owner.local_ptr = peer_ptrs[mapping.tp_rank]
        owner.open_ipc = bool(owner.local_ptr)
        owner.close_imports()
        owner.close()
