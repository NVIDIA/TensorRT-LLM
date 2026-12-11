# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Node-shared CUDA VMM host-NUMA pinned FP8+scale Engram table for Hy4-Flash.

Stores each Engram layer's ~165M x 96 embedding table in pinned host memory with UVA
device-visible pointers (`0 GB` GPU HBM, `~66.1 GB/node` across all 4 Engram layers):

- **FP8 E4M3 codes** (`[rows, 96]`, `float8_e4m3fn`, 96 B/row) + **per-row FP32 scales**
  (`[rows]`, `float32`, 4 B/row), quantized on load via ``quantize_engram_rows_fp8``
  (bit-exact to HuggingFace ``_fp8_round_trip``).
- **``node`` mode (default)**: each table's rows are split into ``CHUNKS = 8`` aligned
  chunks; each local rank on a node creates and fills its assigned chunks via CUDA VMM
  ``CU_MEM_LOCATION_TYPE_HOST_NUMA`` and shares them across co-located ranks over an
  abstract Unix domain socket POSIX FD broker (``SO_PEERCRED`` same-UID check +
  ``SCM_RIGHTS``), while verifying imported chunks against sampled checkpoint rows.
  Node-local sharing uses ``(local_rank, local_world)`` so multi-node ``tep8`` shares
  one 66.1 GB table per node independently.
- **``rank`` mode (or fallback)**: private THP ``mmap`` + ``cudaHostRegister(PORTABLE | MAPPED)``
  pinned host memory exposed via ``cudaHostGetDevicePointer`` / ``pack_strided_memory``.

Self-contained target-local implementation with zero sibling ModelCore imports.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import mmap
import os
import socket
import struct
import threading
import time
import weakref
from typing import Callable, Optional

import torch
from cuda.bindings import driver as cuda_driver
from cuda.bindings import runtime as cudart

from tensorrt_llm._dlpack_utils import pack_strided_memory
from tensorrt_llm._utils import CUASSERT
from tensorrt_llm.logger import logger

from .ops.engram.engram_uva_gather_norm import quantize_engram_rows_fp8

# Load-time switch selecting how co-located ranks hold the 63.5B Engram host tables:
# defaults to ``node`` (one shared CUDA VMM host-NUMA allocation per node via abstract Unix
# socket SCM_RIGHTS FD broker, ~66.1 GB host RAM/node). Set ``TRTLLM_HY4F_ENGRAM_HOST_TABLE=rank``
# (independent anonymous THP mmap + cudaHostRegister per rank) when container sandbox or seccomp
# policy blocks POSIX FD passing or host VMM handle export.
ENGRAM_HOST_TABLE_ENV = "TRTLLM_HY4F_ENGRAM_HOST_TABLE"
NODE = "node"
RANK = "rank"
_MODES = (NODE, RANK)

#: Number of VMM chunks per table (divisible by 1, 2, 4, 8).
CHUNKS = 8
#: Default host VMM allocation alignment (2 MiB).
DEFAULT_ALIGN = 2 << 20
#: Rows streamed per quantization batch (~50 MB BF16 at head_dim=96).
_STREAM_ROWS = 262_144
#: Timeout waiting for a co-located peer to publish its VMM chunk.
_ATTACH_TIMEOUT_S = 1800.0
#: Sample blocks for table identity and imported-chunk verification.
_SAMPLE_BLOCKS = 64
_SAMPLE_ROWS = 8
_CUDA_MEMORY_TYPE_HOST = 1

_MADV_HUGEPAGE = 14
_CRED = struct.Struct("iII")
_POLL_SECONDS = 1.0
_OWNER = "owner"
_ATTACHED = "attached"
_WARNED: set[tuple[str, str]] = set()

ReadBf16 = Callable[[int, int], torch.Tensor]


def host_table_mode() -> str:
    """Return requested Engram host table mode (``node`` or ``rank``)."""
    val = os.environ.get(ENGRAM_HOST_TABLE_ENV, NODE).strip().lower() or NODE
    if val not in _MODES:
        raise ValueError(f"{ENGRAM_HOST_TABLE_ENV}={val!r}: expected one of {', '.join(_MODES)}")
    return val


def _warn_fallback(requested: str, running: str, why: str) -> None:
    if (requested, running) in _WARNED:
        return
    _WARNED.add((requested, running))
    logger.warning(
        f"hy4_flash engram host table: {ENGRAM_HOST_TABLE_ENV}={requested} requested, "
        f"running {running}: {why}"
    )


# ---------------------------------------------------------------------------
# Self-contained POSIX FD broker over abstract Unix domain sockets
# ---------------------------------------------------------------------------


def _socket_name(key: str) -> str:
    return f"\0trtllm-hy4f-engram-{os.getuid()}-{key}"


def _peer_uid(conn: socket.socket) -> int:
    _, uid, _ = _CRED.unpack(conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _CRED.size))
    return uid


class _OwnedSegment:
    """Serves published ``(fds, meta)`` over an abstract Unix socket to same-UID peers."""

    def __init__(self, server: socket.socket, key: str) -> None:
        self.key = key
        self._server = server
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._fds: list[int] = []
        self._meta: dict = {}
        self._answers: list[threading.Thread] = []
        self._thread = threading.Thread(
            target=self._serve, name=f"hy4f-engram-broker-{key[:12]}", daemon=True
        )
        self._thread.start()

    def publish(self, fds: list[int], meta: dict) -> None:
        self._fds = list(fds)
        self._meta = dict(meta)
        self._ready.set()

    def close(self) -> None:
        self._closed.set()
        try:
            self._server.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._server.close()
        self._thread.join(_POLL_SECONDS * 5)
        for thread in self._answers:
            thread.join(_POLL_SECONDS * 5)

    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                self._server.close()
                return
            answer = threading.Thread(target=self._answer, args=(conn,), daemon=True)
            self._answers = [t for t in self._answers if t.is_alive()] + [answer]
            answer.start()

    def _answer(self, conn: socket.socket) -> None:
        with conn:
            try:
                if _peer_uid(conn) != os.getuid():
                    return
                while not self._ready.wait(_POLL_SECONDS):
                    if self._closed.is_set():
                        return
                if self._closed.is_set():
                    return
                socket.send_fds(conn, [json.dumps(self._meta).encode()], self._fds)
            except OSError:
                return


def _try_own(key: str) -> Optional[_OwnedSegment]:
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
    try:
        server.bind(_socket_name(key))
        server.listen(64)
    except OSError as error:
        server.close()
        if error.errno == errno.EADDRINUSE:
            return None
        raise
    return _OwnedSegment(server, key)


def _acquire(
    key: str, num_fds: int, timeout_s: float, log: Callable[[str], None] = logger.info
) -> tuple:
    name = _socket_name(key)
    deadline = time.monotonic() + timeout_s
    next_report = time.monotonic() + 60.0
    while True:
        owned = _try_own(key)
        if owned is not None:
            return _OWNER, owned
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
        try:
            conn.connect(name)
        except (ConnectionRefusedError, FileNotFoundError):
            conn.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no owner of {key!r} listens within {timeout_s:.0f} s")
            time.sleep(0.05)
            continue
        got: Optional[tuple] = None
        try:
            owner_uid = _peer_uid(conn)
            if owner_uid != os.getuid():
                raise PermissionError(f"owner of {key!r} runs as uid {owner_uid}")
            while got is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"no allocation for {key!r} within {timeout_s:.0f} s")
                conn.settimeout(min(remaining, 60.0))
                try:
                    got = socket.recv_fds(conn, 4096, num_fds)
                except socket.timeout:
                    if time.monotonic() >= next_report:
                        log(f"hy4_flash engram host table: waiting for owner of {key!r}")
                        next_report = time.monotonic() + 60.0
                except ConnectionResetError:
                    got = (b"", [], 0, None)
        finally:
            conn.close()
        msg, fds, _, _ = got
        if len(fds) == num_fds:
            return _ATTACHED, fds, json.loads(msg.decode())
        for fd in fds:
            os.close(fd)


# ---------------------------------------------------------------------------
# NUMA discovery, chunk math, and CUDA VMM host-NUMA chunks
# ---------------------------------------------------------------------------


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in filter(None, text.strip().split(",")):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def device_numa_node(device: torch.device) -> Optional[int]:
    """Return the NUMA node local to ``device``, or None if undetectable."""
    try:
        props = torch.cuda.get_device_properties(device)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{pci}/local_cpulist") as fh:
            first = min(_parse_cpulist(fh.read()))
        for name in sorted(os.listdir("/sys/devices/system/node")):
            if name.startswith("node") and name[4:].isdigit():
                with open(f"/sys/devices/system/node/{name}/cpulist") as fh:
                    if first in _parse_cpulist(fh.read()):
                        return int(name[4:])
    except (OSError, AttributeError, RuntimeError, ValueError):
        return None
    return None


def _cu(result):
    err, *values = result
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    return values[0] if len(values) == 1 else tuple(values)


def _vmm_granularity(node: int) -> int:
    D = cuda_driver
    prop = D.CUmemAllocationProp()
    prop.type = D.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = D.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = node
    prop.requestedHandleTypes = D.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    return int(
        _cu(
            D.cuMemGetAllocationGranularity(
                prop,
                D.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        )
    )


def aligned_chunk_rows(rows: int, cols: int, align: int) -> int:
    """Rows per chunk such that both ``rows * cols * 1`` (FP8) and ``rows * 4`` (FP32)
    are exact multiples of ``align``."""
    unit_fp8 = align // math.gcd(align, cols)
    unit_f32 = align // math.gcd(align, 4)
    unit = math.lcm(unit_fp8, unit_f32)
    per = -(-rows // CHUNKS)
    return max(unit, -(-per // unit) * unit)


def chunk_range(k: int, rows: int, per_chunk: int) -> tuple[int, int]:
    return min(k * per_chunk, rows), min((k + 1) * per_chunk, rows)


def owned_chunks(local_rank: int, local_world: int) -> range:
    assert local_world > 0 and CHUNKS % local_world == 0, (local_rank, local_world)
    per = CHUNKS // local_world
    return range(local_rank * per, (local_rank + 1) * per)


def _sample_blocks(lo: int, hi: int, phase: int = 0) -> list[tuple[int, int]]:
    if hi <= lo:
        return []
    if hi - lo <= 2 * _SAMPLE_BLOCKS * _SAMPLE_ROWS:
        return [(lo, hi)]
    stride = (hi - lo) // _SAMPLE_BLOCKS
    first = lo + phase * (stride // 2)
    return [
        (start, min(start + _SAMPLE_ROWS, hi))
        for start in range(first, hi, stride)[:_SAMPLE_BLOCKS]
    ]


def _read_sample_bytes(read_bf16: ReadBf16, blocks: list[tuple[int, int]]) -> bytes:
    if not blocks:
        return b""
    chunks = [read_bf16(lo, hi).contiguous().view(torch.uint8).cpu() for lo, hi in blocks]
    return torch.cat(chunks, dim=0).numpy().tobytes()


def table_identity(
    read_bf16: ReadBf16, rows: int, cols: int, layer_idx: int, per_chunk: int
) -> str:
    """Content digest identifying a checkpoint Engram table independently of path."""
    digest = hashlib.sha256(f"hy4f-engram-fp8-v1:{layer_idx}:{rows}x{cols}".encode())
    for k in range(CHUNKS):
        lo, hi = chunk_range(k, rows, per_chunk)
        blocks = _sample_blocks(lo, hi, phase=0)
        if blocks:
            digest.update(_read_sample_bytes(read_bf16, blocks))
    return digest.hexdigest()[:32]


class _VmmChunks:
    """``count`` host-NUMA VMM chunks of ``chunk_bytes`` mapped back to back into one VA range."""

    def __init__(
        self, device_index: int, chunk_bytes: int, count: int, node: int, granularity: int
    ) -> None:
        self.device_index = device_index
        self.chunk_bytes = chunk_bytes
        self.count = count
        self.node = node
        if chunk_bytes % granularity:
            raise RuntimeError(
                f"chunk_bytes={chunk_bytes} is not a multiple of granularity={granularity}"
            )
        self.va = int(_cu(cuda_driver.cuMemAddressReserve(count * chunk_bytes, granularity, 0, 0)))
        self._handles: dict[int, object] = {}

    @staticmethod
    def _prop(node: int):
        D = cuda_driver
        prop = D.CUmemAllocationProp()
        prop.type = D.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = D.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        prop.location.id = node
        prop.requestedHandleTypes = (
            D.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        return prop

    def _set_access(self, address: int, read_only: bool) -> None:
        D = cuda_driver
        desc = D.CUmemAccessDesc()
        desc.location.type = D.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = self.device_index
        desc.flags = (
            D.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            if read_only
            else D.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        )
        try:
            _cu(D.cuMemSetAccess(address, self.chunk_bytes, [desc], 1))
        except RuntimeError:
            if not read_only:
                raise
            desc.flags = D.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _cu(D.cuMemSetAccess(address, self.chunk_bytes, [desc], 1))
        if not read_only:
            host = D.CUmemAccessDesc()
            host.location.type = D.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            host.location.id = self.node
            host.flags = D.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _cu(D.cuMemSetAccess(address, self.chunk_bytes, [host], 1))

    def _map(self, k: int, handle, read_only: bool) -> None:
        address = self.va + k * self.chunk_bytes
        _cu(cuda_driver.cuMemMap(address, self.chunk_bytes, 0, handle, 0))
        try:
            self._set_access(address, read_only)
        except BaseException:
            cuda_driver.cuMemUnmap(address, self.chunk_bytes)
            raise
        self._handles[k] = handle

    def create(self, k: int) -> None:
        handle = _cu(cuda_driver.cuMemCreate(self.chunk_bytes, self._prop(self.node), 0))
        try:
            self._map(k, handle, read_only=False)
        except BaseException:
            cuda_driver.cuMemRelease(handle)
            raise

    def export(self, k: int) -> int:
        D = cuda_driver
        return int(
            _cu(
                D.cuMemExportToShareableHandle(
                    self._handles[k],
                    D.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    0,
                )
            )
        )

    def attach(self, k: int, fd: int) -> None:
        D = cuda_driver
        handle = _cu(
            D.cuMemImportFromShareableHandle(
                fd, D.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
        )
        try:
            self._map(k, handle, read_only=True)
        except BaseException:
            D.cuMemRelease(handle)
            raise

    def complete(self) -> bool:
        return len(self._handles) == self.count

    def view(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        index = device.index if device.index is not None else torch.cuda.current_device()
        nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        flat = pack_strided_memory(self.va, nbytes, nbytes, 1, torch.uint8, index)
        return flat.view(dtype).view(*shape)

    def host_view(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        pages = (ctypes.c_uint8 * nbytes).from_address(self.va)
        return torch.frombuffer(pages, dtype=torch.uint8).view(dtype).view(*shape)

    def resident_on_host(self) -> bool:
        host = cuda_driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        return bool(self._handles) and all(
            _cu(cuda_driver.cuMemGetAllocationPropertiesFromHandle(h)).location.type == host
            for h in self._handles.values()
        )

    def close(self) -> None:
        D = cuda_driver
        for k, handle in list(self._handles.items()):
            D.cuMemUnmap(self.va + k * self.chunk_bytes, self.chunk_bytes)
            D.cuMemRelease(handle)
        self._handles.clear()
        if self.va:
            D.cuMemAddressFree(self.va, self.count * self.chunk_bytes)
            self.va = 0


# ---------------------------------------------------------------------------
# Private THP mmap + cudaHostRegister fallback
# ---------------------------------------------------------------------------


class _PrivatePinnedMmap:
    """Private THP ``mmap`` registered with ``cudaHostRegister(PORTABLE | MAPPED)``."""

    def __init__(self, nbytes: int, device: torch.device) -> None:
        self._nbytes = max(nbytes, 4096)
        self._device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self._mm: Optional[mmap.mmap] = None
        self._host_buf = None
        self._registered = False
        self.host_ptr = 0
        self.dev_ptr = 0
        try:
            self._mm = mmap.mmap(-1, self._nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                self._mm.madvise(getattr(mmap, "MADV_HUGEPAGE", _MADV_HUGEPAGE))
            except (AttributeError, OSError) as err:
                logger.warning(
                    f"hy4_flash engram host table: MADV_HUGEPAGE refused ({err}); "
                    "falling back to base pages"
                )
            self._host_buf = (ctypes.c_uint8 * self._nbytes).from_buffer(self._mm)
            self.host_ptr = ctypes.addressof(self._host_buf)
            flags = cudart.cudaHostRegisterPortable | cudart.cudaHostRegisterMapped
            with torch.cuda.device(self._device_index):
                CUASSERT(cudart.cudaHostRegister(self.host_ptr, self._nbytes, flags))
                self._registered = True
                (dev_ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(self.host_ptr, 0))
            self.dev_ptr = int(dev_ptr)
        except BaseException:
            self.close()
            raise

    def device_view(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        flat = pack_strided_memory(self.dev_ptr, nbytes, nbytes, 1, torch.uint8, self._device_index)
        return flat.view(dtype).view(*shape)

    def host_view(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        pages = (ctypes.c_uint8 * nbytes).from_address(self.host_ptr)
        return torch.frombuffer(pages, dtype=torch.uint8).view(dtype).view(*shape)

    def close(self) -> None:
        if self._registered:
            try:
                cudart.cudaHostUnregister(self.host_ptr)
            except Exception:
                pass
            self._registered = False
        if self._host_buf is not None:
            self._host_buf = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None


def _all_agree(ok: bool) -> bool:
    from tensorrt_llm._utils import mpi_allgather, mpi_disabled

    if not mpi_disabled():
        result = mpi_allgather(bool(ok))
        return all(result) if isinstance(result, list) else bool(result)
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


# ---------------------------------------------------------------------------
# Public EngramHostTable
# ---------------------------------------------------------------------------


class _NodeShareState:
    def __init__(self) -> None:
        self.segments: dict[int, _OwnedSegment] = {}
        self.fds: list[int] = []
        self.table_vmm: Optional[_VmmChunks] = None
        self.scale_vmm: Optional[_VmmChunks] = None
        self.owned_by_storage = False

    def close(self) -> None:
        for seg in self.segments.values():
            seg.close()
        self.segments.clear()
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()
        if not self.owned_by_storage:
            if self.table_vmm is not None:
                self.table_vmm.close()
            if self.scale_vmm is not None:
                self.scale_vmm.close()
        self.table_vmm = None
        self.scale_vmm = None
        self.owned_by_storage = False


class EngramHostTable:
    """Paired pinned-host UVA FP8 E4M3 table ``[rows, head_dim]`` + FP32 ``row_scales [rows]``.

    Occupies `0 GB` GPU HBM and `~16.5 GB` pinned host RAM per 165M-row Engram layer
    (`~66.1 GB/node` total across all 4 layers when shared in ``node`` mode).
    """

    def __init__(
        self,
        rows: int,
        head_dim: int,
        device: torch.device,
        *,
        layer_idx: int,
        local_rank: int = 0,
        local_world: int = 1,
        mode: Optional[str] = None,
    ) -> None:
        self.rows = int(rows)
        self.head_dim = int(head_dim)
        self.device = device
        self.layer_idx = int(layer_idx)
        self.local_rank = int(local_rank)
        self.local_world = max(1, int(local_world))
        self.requested = host_table_mode() if mode is None else mode
        self.mode = RANK

        self.table: Optional[torch.Tensor] = None
        self.row_scales: Optional[torch.Tensor] = None
        self._table_priv: Optional[_PrivatePinnedMmap] = None
        self._scale_priv: Optional[_PrivatePinnedMmap] = None
        self._node = _NodeShareState()
        self._attached = 0
        # Finalize on `_node.close` (no reference to `self`) so `EngramHostTable` is collectible.
        weakref.finalize(self, self._node.close).atexit = False

    def _quantize_range_into(
        self,
        read_bf16: ReadBf16,
        host_table: torch.Tensor,
        host_scales: torch.Tensor,
        lo: int,
        hi: int,
    ) -> None:
        """Stream BF16 rows ``[lo, hi)``, quantize bit-exact to HF ``_fp8_round_trip``,
        and write directly into pinned host storage."""
        use_gpu = self.device.type == "cuda"
        for start in range(lo, hi, _STREAM_ROWS):
            end = min(start + _STREAM_ROWS, hi)
            bf16_chunk = read_bf16(start, end)
            if bf16_chunk.dtype != torch.bfloat16:
                bf16_chunk = bf16_chunk.to(torch.bfloat16)
            if use_gpu and not bf16_chunk.is_cuda:
                bf16_chunk = bf16_chunk.to(self.device, non_blocking=False)
            q_fp8, scales_f32 = quantize_engram_rows_fp8(bf16_chunk)
            host_table[start:end].view(torch.uint8).copy_(
                q_fp8.view(torch.uint8).cpu(), non_blocking=False
            )
            host_scales[start:end].copy_(scales_f32.cpu(), non_blocking=False)

    def _alloc_private(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._close_private()
        table_bytes = self.rows * self.head_dim
        scale_bytes = self.rows * 4
        if self.device.type != "cuda":
            self.table = torch.empty((self.rows, self.head_dim), dtype=torch.float8_e4m3fn)
            self.row_scales = torch.empty((self.rows,), dtype=torch.float32)
            return self.table, self.row_scales
        table_priv = _PrivatePinnedMmap(table_bytes, self.device)
        try:
            scale_priv = _PrivatePinnedMmap(scale_bytes, self.device)
        except BaseException:
            table_priv.close()
            raise
        table_view = table_priv.device_view((self.rows, self.head_dim), torch.float8_e4m3fn)
        scale_view = scale_priv.device_view((self.rows,), torch.float32)
        weakref.finalize(table_view.untyped_storage(), table_priv.close).atexit = False
        weakref.finalize(scale_view.untyped_storage(), scale_priv.close).atexit = False
        self._table_priv = table_priv
        self._scale_priv = scale_priv
        self.table = table_view
        self.row_scales = scale_view
        return (
            table_priv.host_view((self.rows, self.head_dim), torch.float8_e4m3fn),
            scale_priv.host_view((self.rows,), torch.float32),
        )

    def fill_zeros(self) -> None:
        """Allocate private pinned host memory zero-initialized (for dummy weights / tests)."""
        self.mode = RANK
        host_table, host_scales = self._alloc_private()
        host_table.view(torch.uint8).zero_()
        host_scales.zero_()

    def fill_from_bf16(self, read_bf16: ReadBf16) -> None:
        """Populate FP8 codes + FP32 scales from BF16 checkpoint rows ``read_bf16(lo, hi)``."""
        if self.device.type != "cuda" or self.requested != NODE:
            self.mode = RANK
            host_table, host_scales = self._alloc_private()
            self._quantize_range_into(read_bf16, host_table, host_scales, 0, self.rows)
            return

        ok, err = self._try_fill_node(read_bf16)
        if _all_agree(ok):
            self.mode = NODE
            return

        reason = err or "another rank could not join node-shared VMM host table"
        _warn_fallback(NODE, RANK, reason)
        self._abort_node()
        self.mode = RANK
        host_table, host_scales = self._alloc_private()
        self._quantize_range_into(read_bf16, host_table, host_scales, 0, self.rows)

    def _try_fill_node(self, read_bf16: ReadBf16) -> tuple[bool, Optional[str]]:
        try:
            dev_idx = (
                self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
            with torch.cuda.device(dev_idx):
                torch.empty(0, device=self.device)
                node = device_numa_node(self.device)
                numa_id = 0 if node is None else node
                gran = max(DEFAULT_ALIGN, _vmm_granularity(numa_id))
                per_chunk = aligned_chunk_rows(self.rows, self.head_dim, gran)
                table_chunk_bytes = per_chunk * self.head_dim
                scale_chunk_bytes = per_chunk * 4
                ident = table_identity(
                    read_bf16, self.rows, self.head_dim, self.layer_idx, per_chunk
                )

                t_vmm = _VmmChunks(dev_idx, table_chunk_bytes, CHUNKS, numa_id, gran)
                s_vmm = _VmmChunks(dev_idx, scale_chunk_bytes, CHUNKS, numa_id, gran)
                self._node.table_vmm = t_vmm
                self._node.scale_vmm = s_vmm

                # Claim this local rank's chunks first so all co-located ranks load in parallel.
                if CHUNKS % self.local_world == 0:
                    for k in owned_chunks(self.local_rank, self.local_world):
                        seg = _try_own(f"{ident}-c{k}")
                        if seg is not None:
                            self._node.segments[k] = seg
                            t_vmm.create(k)
                            s_vmm.create(k)

                table_view = t_vmm.view(
                    (self.rows, self.head_dim), torch.float8_e4m3fn, self.device
                )
                scale_view = s_vmm.view((self.rows,), torch.float32, self.device)
                weakref.finalize(table_view.untyped_storage(), t_vmm.close).atexit = False
                weakref.finalize(scale_view.untyped_storage(), s_vmm.close).atexit = False
                self._node.owned_by_storage = True
                self.table = table_view
                self.row_scales = scale_view

                host_t = t_vmm.host_view((self.rows, self.head_dim), torch.float8_e4m3fn)
                host_s = s_vmm.host_view((self.rows,), torch.float32)

                for k in list(self._node.segments):
                    self._fill_and_publish(k, per_chunk, read_bf16, host_t, host_s)

                for k in range(CHUNKS):
                    if k in self._node.segments:
                        continue
                    got = _acquire(f"{ident}-c{k}", 2, _ATTACH_TIMEOUT_S)
                    if got[0] == _OWNER:
                        self._node.segments[k] = got[1]
                        t_vmm.create(k)
                        s_vmm.create(k)
                        self._fill_and_publish(k, per_chunk, read_bf16, host_t, host_s)
                        continue
                    _, fds, meta = got
                    try:
                        if (
                            meta.get("table_chunk_bytes") != table_chunk_bytes
                            or meta.get("scale_chunk_bytes") != scale_chunk_bytes
                        ):
                            raise RuntimeError(f"chunk {k} size metadata mismatch: {meta}")
                        t_vmm.attach(k, fds[0])
                        s_vmm.attach(k, fds[1])
                    finally:
                        for fd in fds:
                            os.close(fd)
                    self._attached += 1
                    self._verify_chunk(k, per_chunk, read_bf16)

                if not (t_vmm.complete() and s_vmm.complete()):
                    return False, "incomplete VMM chunk mapping"
                return True, None
        except (RuntimeError, OSError, TimeoutError, PermissionError) as error:
            self._abort_node()
            return False, str(error)

    def _fill_and_publish(
        self,
        k: int,
        per_chunk: int,
        read_bf16: ReadBf16,
        host_t: torch.Tensor,
        host_s: torch.Tensor,
    ) -> None:
        lo, hi = chunk_range(k, self.rows, per_chunk)
        if hi > lo:
            self._quantize_range_into(read_bf16, host_t, host_s, lo, hi)
        t_fd = self._node.table_vmm.export(k)
        self._node.fds.append(t_fd)
        s_fd = self._node.scale_vmm.export(k)
        self._node.fds.append(s_fd)
        self._node.segments[k].publish(
            [t_fd, s_fd],
            {
                "chunk": k,
                "table_chunk_bytes": self._node.table_vmm.chunk_bytes,
                "scale_chunk_bytes": self._node.scale_vmm.chunk_bytes,
            },
        )

    def _verify_chunk(self, k: int, per_chunk: int, read_bf16: ReadBf16) -> None:
        lo, hi = chunk_range(k, self.rows, per_chunk)
        blocks = _sample_blocks(lo, hi, phase=1)
        if not blocks:
            return
        rows_cpu = torch.cat([torch.arange(a, b, dtype=torch.int64) for a, b in blocks])
        rows_dev = rows_cpu.to(self.device)
        got_q = self.table.view(torch.uint8).index_select(0, rows_dev).cpu()
        got_s = self.row_scales.index_select(0, rows_dev).cpu()
        bf16_ref = torch.cat([read_bf16(a, b).to(torch.bfloat16) for a, b in blocks], dim=0)
        if self.device.type == "cuda" and not bf16_ref.is_cuda:
            bf16_ref = bf16_ref.to(self.device, non_blocking=False)
        want_q, want_s = quantize_engram_rows_fp8(bf16_ref)
        if not (
            torch.equal(got_q, want_q.view(torch.uint8).cpu()) and torch.equal(got_s, want_s.cpu())
        ):
            raise RuntimeError(
                f"hy4_flash engram layer {self.layer_idx} chunk {k} failed phase-1 verification"
            )

    def _abort_node(self) -> None:
        self._node.close()
        self.table = None
        self.row_scales = None

    def _close_private(self) -> None:
        if self._table_priv is not None:
            self._table_priv.close()
            self._table_priv = None
        if self._scale_priv is not None:
            self._scale_priv.close()
            self._scale_priv = None

    def resident_on_host(self) -> bool:
        """Return True iff both ``table`` and ``row_scales`` live in host memory (0 GB HBM)."""
        if self._node.table_vmm is not None and self._node.scale_vmm is not None:
            return (
                self._node.table_vmm.resident_on_host() and self._node.scale_vmm.resident_on_host()
            )
        if self.table is None or self.row_scales is None:
            return True
        if not self.table.is_cuda:
            return True
        for tensor in (self.table, self.row_scales):
            (attrs,) = CUASSERT(cudart.cudaPointerGetAttributes(tensor.data_ptr()))
            if int(attrs.type) != _CUDA_MEMORY_TYPE_HOST:
                return False
        return True

    def close(self) -> None:
        self._abort_node()
        self._close_private()
