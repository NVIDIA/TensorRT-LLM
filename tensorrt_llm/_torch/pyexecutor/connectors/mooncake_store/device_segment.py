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
"""Lend a caller-owned range of GPU memory to the Mooncake store pool.

`mount_device_segment` adds a device memory range to an already set-up
`MooncakeDistributedStore` as one more segment. The master then places objects
there exactly as it does in host segments, and every other client reads and
writes them over RDMA, with the NIC reaching the HBM through GPUDirect RDMA
(a dma_buf the transfer engine exports and imports into each NIC, or
`ibv_reg_mr` when `WITH_NVIDIA_PEERMEM` is set). Data never moves over NVLink
on this path: the gain is pool capacity, not bandwidth.

The Mooncake wheel's Python API cannot mount a raw pointer, but its C++ client
can (`mooncake::Client::MountSegmentAndGetId`). A small extension, compiled on
first use from `csrc/device_segment.cpp` with the system C++ compiler against
Python.h and cuda.h, reaches the store's client through the store's
`_get_pyclient_capsule()` and calls that function. Its ABI assumptions are
listed at the top of the C++ file; they were checked against the 0.3.13 wheel's
binary, so other Mooncake versions are refused unless `ALLOW_UNTESTED_ENV` is
set (the run-time type checks still apply then).

Lifecycle rules the caller owns:

* The range must stay allocated until `unmount_device_segment` returns, or
  until the store is closed (closing destroys the C++ client, which unmounts
  and deregisters everything it mounted, this range included). Call
  `unmount_device_segment` in both cases (after a close it only records
  RELEASED_BY_STORE); `DeviceBuffer.free` refuses until then.
* Do not close the store on one thread while another mounts or unmounts.
* Objects in the range are lost when it is unmounted, like objects in any
  unmounted segment; readers see a miss.
* Memory from PyTorch's caching allocator does not qualify: the transfer
  engine exports the whole allocation that contains the pointer, and an
  expandable segment is many small allocations. Use `DeviceBuffer`
  (`cuMemAlloc`, or `cuMemCreate` with `gpuDirectRDMACapable`).
"""

from __future__ import annotations

import atexit
import fcntl
import glob
import hashlib
import importlib.machinery
import importlib.util
import logging
import os
import platform
import shutil
import subprocess  # nosec B404
import sys
import sysconfig
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Mooncake wheel versions whose store.so this module was checked against.
SUPPORTED_MOONCAKE_VERSIONS = ("0.3.13",)
#: Set to 1 to mount with a Mooncake version outside SUPPORTED_MOONCAKE_VERSIONS.
ALLOW_UNTESTED_ENV = "TRTLLM_MOONCAKE_DEVSEG_ALLOW_UNTESTED"
#: Directory the extension is built into (default: ~/.cache/tensorrt_llm/mooncake_device_segment).
BUILD_DIR_ENV = "TRTLLM_MOONCAKE_DEVSEG_BUILD_DIR"
#: Path of an already built extension, which skips the build.
PREBUILT_ENV = "TRTLLM_MOONCAKE_DEVSEG_SO"
#: Mooncake's own switch: register device memory with ibv_reg_mr (nvidia-peermem) instead of dma_buf.
PEERMEM_ENV = "WITH_NVIDIA_PEERMEM"

#: Default alignment of a mounted range's start and size (one large GPU page).
DEFAULT_ALIGNMENT = 2 << 20

_MODULE_NAME = "_trtllm_mooncake_devseg"
_EXTENSION_ABI_VERSION = 1
_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "device_segment.cpp")

#: mooncake::ErrorCode values (mooncake-store/include/types.h at v0.3.13) for error messages.
MOONCAKE_ERROR_CODES = {
    0: "OK",
    -1: "INTERNAL_ERROR",
    -10: "BUFFER_OVERFLOW",
    -100: "SHARD_INDEX_OUT_OF_RANGE",
    -101: "SEGMENT_NOT_FOUND",
    -102: "SEGMENT_ALREADY_EXISTS",
    -103: "CLIENT_NOT_FOUND",
    -200: "NO_AVAILABLE_HANDLE",
    -600: "INVALID_PARAMS",
    -601: "ILLEGAL_CLIENT",
    -800: "TRANSFER_FAIL",
    -900: "RPC_FAIL",
    -901: "RPC_TIMEOUT",
    -1012: "NOT_SUPPORTED",
}

MOUNTED = "mounted"
UNMOUNTED = "unmounted"
#: The store was closed (or set up again) before the unmount: its client unmounted the range itself.
RELEASED_BY_STORE = "released_by_store"

_ALLOC_KINDS = {"cumemalloc": 0, "vmm": 1, "vmm_fabric": 2}


class DeviceSegmentError(RuntimeError):
    """A device range cannot be mounted or unmounted; the message says why."""


def _error_name(code: int) -> str:
    return f"{MOONCAKE_ERROR_CODES.get(code, 'ErrorCode')}({code})"


# --------------------------------------------------------------------------------------------------
# Extension build and load
# --------------------------------------------------------------------------------------------------

_ext_lock = threading.Lock()
_ext: Any = None
_ext_bind_info: Dict[str, Any] = {}


def _cuda_include_dir() -> str:
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
    tried = []
    for root in roots:
        if not root:
            continue
        candidates = [os.path.join(root, "include")]
        candidates += sorted(glob.glob(os.path.join(root, "targets", "*", "include")))
        for include in candidates:
            tried.append(include)
            if os.path.isfile(os.path.join(include, "cuda.h")):
                return include
    raise DeviceSegmentError(
        "cuda.h is needed to build the device-segment extension and was not found in "
        f"{tried}; set CUDA_HOME to the CUDA toolkit root"
    )


def _compiler() -> str:
    for candidate in (os.environ.get("CXX"), "g++", "c++"):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    raise DeviceSegmentError(
        "no C++ compiler (CXX, g++ or c++) on PATH to build the device-segment extension; "
        f"or build it elsewhere and name it with {PREBUILT_ENV}"
    )


def _default_build_dir() -> str:
    configured = os.environ.get(BUILD_DIR_ENV)
    if configured:
        return configured
    home = os.path.join(
        os.path.expanduser("~"), ".cache", "tensorrt_llm", "mooncake_device_segment"
    )
    try:
        os.makedirs(home, exist_ok=True)
        if os.access(home, os.W_OK):
            return home
    except OSError:
        pass
    return os.path.join(
        tempfile.gettempdir(), f"tensorrt_llm_mooncake_device_segment_{os.getuid()}"
    )


def build_extension(build_dir: Optional[str] = None) -> str:
    """Compile the extension (once per source, Python and toolchain) and return its path.

    Concurrent callers (one per rank) serialize on a lock file; the first builds,
    the rest load its result.
    """
    with open(_SOURCE, "rb") as f:
        source = f.read()
    cxx = _compiler()
    cuda_include = _cuda_include_dir()
    python_include = sysconfig.get_paths()["include"]
    key_material = b"\0".join(
        [
            source,
            sys.version.encode(),
            platform.machine().encode(),
            cxx.encode(),
            cuda_include.encode(),
            python_include.encode(),
        ]
    )
    key = hashlib.sha256(key_material).hexdigest()[:16]
    directory = os.path.join(build_dir or _default_build_dir(), key)
    os.makedirs(directory, exist_ok=True)
    target = os.path.join(directory, f"{_MODULE_NAME}.so")
    with open(os.path.join(directory, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isfile(target):
            return target
        temporary = f"{target}.{os.getpid()}.tmp"
        command = [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            "-Wall",
            f"-I{python_include}",
            f"-I{cuda_include}",
            _SOURCE,
            "-o",
            temporary,
            "-ldl",
        ]
        started = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True)  # nosec B603
        if result.returncode != 0:
            raise DeviceSegmentError(
                f"building the device-segment extension failed ({' '.join(command)}):\n"
                f"{result.stdout}{result.stderr}"
            )
        os.replace(temporary, target)
        logger.info("device_segment: built %s in %.1fs", target, time.monotonic() - started)
        return target


def mooncake_version() -> Optional[str]:
    """Version of the installed distribution that provides the `mooncake` package."""
    from importlib import metadata

    try:
        distributions = metadata.packages_distributions().get("mooncake", [])
    except Exception:  # noqa: BLE001 - metadata scanning must not break a mount
        distributions = []
    for name in distributions:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _check_mooncake_version() -> str:
    version = mooncake_version()
    if version in SUPPORTED_MOONCAKE_VERSIONS:
        return version
    message = (
        f"device_segment was checked against Mooncake {', '.join(SUPPORTED_MOONCAKE_VERSIONS)}, "
        f"but the installed Mooncake is {version!r}"
    )
    if os.environ.get(ALLOW_UNTESTED_ENV, "0") == "1":
        logger.warning("%s; proceeding because %s=1", message, ALLOW_UNTESTED_ENV)
        return str(version)
    raise DeviceSegmentError(
        f"{message}. Its store.so must keep the ABI listed in csrc/device_segment.cpp; "
        f"set {ALLOW_UNTESTED_ENV}=1 to try anyway (the run-time type checks still apply)."
    )


def load_extension() -> Any:
    """The compiled extension, built if needed and bound to the loaded Mooncake store.so."""
    global _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        try:
            import mooncake.store as mooncake_store
        except ImportError as exc:
            raise DeviceSegmentError(
                "device_segment needs the Mooncake Python bindings (mooncake.store)"
            ) from exc
        path = os.environ.get(PREBUILT_ENV) or build_extension()
        loader = importlib.machinery.ExtensionFileLoader(_MODULE_NAME, path)
        spec = importlib.util.spec_from_loader(_MODULE_NAME, loader, origin=path)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        if getattr(module, "ABI_VERSION", None) != _EXTENSION_ABI_VERSION:
            raise DeviceSegmentError(
                f"{path} has ABI_VERSION {getattr(module, 'ABI_VERSION', None)}, expected "
                f"{_EXTENSION_ABI_VERSION}; delete it or point {PREBUILT_ENV} at a current build"
            )
        store_so = os.path.realpath(mooncake_store.__file__)
        try:
            _ext_bind_info.update(module.bind_store(store_so))
        except RuntimeError as exc:
            raise DeviceSegmentError(str(exc)) from exc
        _ext_bind_info["extension"] = path
        _ext = module
        return _ext


def extension_info() -> Dict[str, Any]:
    """Where the extension came from and what it bound to (for logs)."""
    load_extension()
    return dict(_ext_bind_info)


# --------------------------------------------------------------------------------------------------
# CUDA helpers
# --------------------------------------------------------------------------------------------------


def device_count() -> int:
    return load_extension().cuda_device_count()


def device_info(device_index: int) -> Dict[str, Any]:
    """Driver attributes that decide whether GPUDirect RDMA can reach this device's memory."""
    return load_extension().cuda_device_info(device_index)


def pointer_info(ptr: int, device_index: int) -> Dict[str, Any]:
    """Driver attributes of `ptr`, plus the allocation range the transfer engine would export."""
    return load_extension().cuda_pointer_info(ptr, device_index)


def dmabuf_probe(ptr: int, device_index: int) -> Dict[str, Any]:
    """Export (and close) the dma_buf of the allocation containing `ptr`, as Mooncake will."""
    return load_extension().cuda_dmabuf_probe(ptr, device_index)


def memset(ptr: int, value: int, count: int, device_index: int) -> None:
    load_extension().cuda_memset(ptr, value, count, device_index)


def copy_from_host(ptr: int, data: Any, device_index: int) -> None:
    """Copy a bytes-like object to device memory at `ptr` (synchronous)."""
    load_extension().cuda_htod(ptr, data, device_index)


def copy_to_host(ptr: int, out: Any, device_index: int) -> Any:
    """Fill the writable bytes-like `out` (or a new bytearray of that length) from `ptr`."""
    if isinstance(out, int):
        out = bytearray(out)
    load_extension().cuda_dtoh(out, ptr, device_index)
    return out


_live_lock = threading.Lock()
_live_handles: Dict[int, "DeviceSegmentHandle"] = {}


def _overlaps_live_mount(ptr: int, size: int) -> Optional["DeviceSegmentHandle"]:
    with _live_lock:
        for handle in _live_handles.values():
            if handle.ptr < ptr + size and ptr < handle.ptr + handle.size:
                return handle
    return None


class DeviceBuffer:
    """Device memory a segment can be made of.

    kind:
      "cumemalloc": cuMemAlloc (what cudaMalloc returns).
      "vmm":        cuMemCreate with gpuDirectRDMACapable, mapped once.
      "vmm_fabric": the same with a FABRIC handle, so a later NVLink path can import it.
    """

    def __init__(
        self,
        size: int,
        device_index: int,
        kind: str = "cumemalloc",
        alignment: int = DEFAULT_ALIGNMENT,
    ):
        if kind not in _ALLOC_KINDS:
            raise ValueError(f"kind must be one of {sorted(_ALLOC_KINDS)}, got {kind!r}")
        if size <= 0:
            raise ValueError("size must be > 0")
        self.device_index = device_index
        self.kind = kind
        self.ptr, self.size = load_extension().cuda_alloc(
            size, device_index, _ALLOC_KINDS[kind], alignment
        )

    def free(self) -> None:
        if self.ptr == 0:
            return
        handle = _overlaps_live_mount(self.ptr, self.size)
        if handle is not None:
            raise DeviceSegmentError(
                f"refusing to free {self.ptr:#x}+{self.size}: it is still mounted as segment "
                f"{handle.segment_id_str}; call unmount_device_segment first (it also settles a "
                "segment whose store was closed)"
            )
        load_extension().cuda_free(self.ptr)
        self.ptr = 0

    def __enter__(self) -> "DeviceBuffer":
        return self

    def __exit__(self, *exc) -> None:
        self.free()

    def __repr__(self) -> str:
        return f"DeviceBuffer(ptr={self.ptr:#x}, size={self.size}, device={self.device_index}, kind={self.kind})"


# --------------------------------------------------------------------------------------------------
# Mount / unmount
# --------------------------------------------------------------------------------------------------


@dataclass
class DeviceSegmentHandle:
    """A mounted device range. Pass it to `unmount_device_segment`."""

    ptr: int
    size: int
    device_index: int
    protocol: str
    location: str
    segment_id: Tuple[int, int]
    mount_seconds: float
    client: int
    state: str = MOUNTED
    _capsule: Any = field(default=None, repr=False)

    @property
    def segment_id_str(self) -> str:
        return f"{self.segment_id[0]:016x}-{self.segment_id[1]:016x}"


def _store_capsule(store: Any) -> Any:
    getter = getattr(store, "_get_pyclient_capsule", None)
    if getter is None:
        # Already a capsule (or something else, which the extension rejects with a clear message).
        return store
    capsule = getter()
    if capsule is None:
        raise DeviceSegmentError(
            "the store has no client: call setup() before mounting device memory, and do not "
            "mount into a closed store"
        )
    return capsule


def check_device_range(
    ptr: int,
    size: int,
    device_index: int,
    *,
    min_alignment: int = DEFAULT_ALIGNMENT,
    check_dmabuf: Optional[bool] = None,
) -> Dict[str, Any]:
    """Raise DeviceSegmentError unless [ptr, ptr+size) can be registered as one segment.

    Returns the pointer attributes it checked.
    """
    if ptr <= 0 or size <= 0:
        raise DeviceSegmentError(f"ptr and size must be positive (ptr={ptr:#x}, size={size})")
    if min_alignment and (ptr % min_alignment or size % min_alignment):
        raise DeviceSegmentError(
            f"the range {ptr:#x}+{size} is not {min_alignment}-byte aligned in start and size; "
            "DeviceBuffer allocates aligned ranges"
        )
    info = pointer_info(ptr, device_index)
    device_type = info["cu_memorytype_device"]
    if info.get("memory_type") != device_type:
        raise DeviceSegmentError(
            f"{ptr:#x} is not device memory (CU_POINTER_ATTRIBUTE_MEMORY_TYPE={info.get('memory_type')!r}); "
            "host memory is mounted by the store itself (global_segment_size)"
        )
    if info.get("device_ordinal") != device_index:
        raise DeviceSegmentError(
            f"{ptr:#x} belongs to device {info.get('device_ordinal')!r}, not device {device_index} "
            "(ordinals as this process sees them, after CUDA_VISIBLE_DEVICES)"
        )
    if info.get("is_managed") == 1:
        raise DeviceSegmentError(f"{ptr:#x} is managed memory, which GPUDirect RDMA cannot pin")
    if "range_base" not in info:
        raise DeviceSegmentError(
            f"cuMemGetAddressRange failed for {ptr:#x}: {info.get('range_error')}"
        )
    base, length = info["range_base"], info["range_size"]
    if ptr < base or ptr + size > base + length:
        raise DeviceSegmentError(
            f"{ptr:#x}+{size} spans more than the single allocation {base:#x}+{length}; the transfer "
            "engine registers one allocation per segment (a PyTorch expandable segment is many). "
            "Use DeviceBuffer."
        )
    if info.get("is_gpu_direct_rdma_capable") == 0:
        raise DeviceSegmentError(
            f"the driver reports {ptr:#x} as not GPUDirect RDMA capable; allocate it with cuMemAlloc "
            "or cuMemCreate(gpuDirectRDMACapable=1)"
        )
    if check_dmabuf is None:
        check_dmabuf = not os.environ.get(PEERMEM_ENV)
    if check_dmabuf:
        probe = dmabuf_probe(ptr, device_index)
        info["dmabuf_probe"] = probe
        if not probe["ok"]:
            raise DeviceSegmentError(
                f"exporting a dma_buf for {ptr:#x} failed ({probe['error']}); Mooncake's RDMA transport "
                f"needs it to register device memory unless {PEERMEM_ENV} is set and nvidia-peermem is loaded"
            )
    return info


def mount_device_segment(
    store: Any,
    ptr: int,
    size: int,
    device_index: int,
    *,
    protocol: str = "rdma",
    location: Optional[str] = None,
    min_alignment: int = DEFAULT_ALIGNMENT,
    check_dmabuf: Optional[bool] = None,
) -> DeviceSegmentHandle:
    """Mount device memory [ptr, ptr+size) into the pool `store` belongs to.

    Args:
        store: A `MooncakeDistributedStore` on which `setup()` succeeded (or its
            `_get_pyclient_capsule()`). The range joins the pool under this
            store's segment name and lives as long as this store's client.
        ptr, size: The range. It must lie in one allocation (see `DeviceBuffer`)
            and stay allocated until unmounted.
        device_index: The CUDA ordinal of the memory, as this process sees it.
        protocol: The protocol the store was set up with ("rdma").
        location: The transfer engine's location name for the range; defaults to
            "cuda:<device_index>", which picks the NICs nearest that GPU.
        min_alignment: Required alignment of ptr and size (0 to skip).
        check_dmabuf: Probe the dma_buf export first (default: unless WITH_NVIDIA_PEERMEM is set).
    """
    ext = load_extension()
    _check_mooncake_version()
    capsule = _store_capsule(store)
    check_device_range(
        ptr, size, device_index, min_alignment=min_alignment, check_dmabuf=check_dmabuf
    )
    location = location or f"cuda:{device_index}"
    started = time.monotonic()
    try:
        status, client, first, second = ext.mount(capsule, ptr, size, protocol, location)
    except (RuntimeError, TypeError) as exc:
        raise DeviceSegmentError(str(exc)) from exc
    elapsed = time.monotonic() - started
    if status != 0:
        raise DeviceSegmentError(
            f"Client::MountSegmentAndGetId({ptr:#x}, {size}, {protocol!r}, {location!r}) failed with "
            f"{_error_name(status)} after {elapsed:.1f}s. INVALID_PARAMS usually means the transfer engine "
            "could not register the range (see the Mooncake log for the ibv/dma_buf error) or it overlaps "
            "a registered range."
        )
    handle = DeviceSegmentHandle(
        ptr=ptr,
        size=size,
        device_index=device_index,
        protocol=protocol,
        location=location,
        segment_id=(first, second),
        mount_seconds=elapsed,
        client=client,
        _capsule=capsule,
    )
    with _live_lock:
        _live_handles[id(handle)] = handle
    logger.info(
        "device_segment: mounted %#x+%d (device %d, %s) as segment %s in %.2fs",
        ptr,
        size,
        device_index,
        location,
        handle.segment_id_str,
        elapsed,
    )
    return handle


def unmount_device_segment(handle: DeviceSegmentHandle) -> str:
    """Unmount the range (master first, then the NIC registrations); return the handle's state.

    Idempotent. RELEASED_BY_STORE means the store was closed or set up again
    first, which already unmounted the range. After either, the memory may be
    freed. On error the range stays mounted and must not be freed.
    """
    if handle.state != MOUNTED:
        return handle.state
    ext = load_extension()
    try:
        status = ext.unmount(handle._capsule, handle.client, handle.ptr, handle.size)
    except (RuntimeError, TypeError) as exc:
        raise DeviceSegmentError(str(exc)) from exc
    if status == 0:
        handle.state = UNMOUNTED
    elif status in (ext.STATUS_STORE_CLOSED, ext.STATUS_CLIENT_REPLACED):
        handle.state = RELEASED_BY_STORE
    else:
        raise DeviceSegmentError(
            f"Client::UnmountSegment({handle.ptr:#x}, {handle.size}) for segment {handle.segment_id_str} "
            f"failed with {_error_name(status)}; the range is still mounted and must not be freed"
        )
    with _live_lock:
        _live_handles.pop(id(handle), None)
    handle._capsule = None
    return handle.state


def live_mounts() -> List[DeviceSegmentHandle]:
    with _live_lock:
        return list(_live_handles.values())


@atexit.register
def _unmount_at_exit() -> None:
    # Python's atexit runs before the C atexit handler through which the Mooncake store tears its
    # clients down, so the ranges leave the master while their memory is still allocated.
    for handle in live_mounts():
        try:
            unmount_device_segment(handle)
        except Exception as exc:  # noqa: BLE001 - best effort at interpreter exit
            logger.warning(
                "device_segment: unmounting %s at exit failed: %s", handle.segment_id_str, exc
            )
