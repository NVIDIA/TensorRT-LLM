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
"""Lend GPU memory (HBM) to a Mooncake store pool.

``store_host_donor.hbm_lend_size_per_gpu`` makes every rank lend that many
bytes of its GPU's memory to the pool, next to the host memory the donor
lends. The rank allocates the buffer after the final executor captured its
CUDA graphs and before PyTorch's memory cap is set. It opens its own Mooncake
client and mounts the buffer with the ``mount_segment`` overload that takes
caller memory (``buffer_ptr``). The buffer stays allocated until the segment
is unmounted at shutdown. If unmounting fails, the process keeps the buffer
until it exits, so the store never points at freed memory.

At shutdown the bridge (below) retires the segment with a grace period: the
master keeps it readable for ``RETIRE_GRACE_S`` seconds and then removes it,
and the client deregisters the memory only once it sees the removal, so a
peer read that started before the removal and ends before the
deregistration finishes first. The buffer is not freed after that, since
Mooncake reports a release even when the memory stayed registered; it stays
allocated until the process exits. The binding refuses a grace period for caller
memory, so without the bridge the segment goes at once and a peer read in
flight can fail; the KV connector treats such a failure as fatal. Use the
bridge where other servers keep reading the pool while this one restarts.

The KV cache does not plan for the lend: it takes its share of GPU memory
first. Lower ``kv_cache_config.free_gpu_memory_fraction`` so that the lend
and a reserve stay free.

The segment uses the transport of the store it joins: RDMA, where a CUDA
buffer is registered for GPUDirect RDMA, or NVLink (``protocol: nvlink``),
where the buffer is a FABRIC allocation from Mooncake's NVLink allocator so
that peers can map it.

The pinned Mooncake release has no such overload. With
``hbm_lend_bridge_path`` the buffer is mounted instead through a small native
bridge over the client's ``PyClient`` capsule, built against the exact
Mooncake release this process imports with
``examples/disaggregated/mooncake_gpu_lend/build_bridge.sh``. The bridge is
refused unless the record its build wrote next to it names the Mooncake store
library this process loaded. Without a bridge, a binding that lacks the
overload is refused at startup, before the model loads.
"""

import contextlib
import ctypes
import hashlib
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from tensorrt_llm.logger import logger

LOG_TAG = "STORE_HBM_LEND"
#: GPU memory that must stay free after the lend.
RESERVE_BYTES = 8 << 30
#: Seconds a segment retired through the bridge stays readable before the
#: master removes it; Mooncake's default read lease is about as long.
RETIRE_GRACE_S = 10
#: Seconds past the grace period to wait for the client to deregister the
#: memory; Mooncake checks about 10 s after the grace period, with retries.
RELEASE_TIMEOUT_S = 50.0
_RELEASE_POLL_S = 0.5
#: Mooncake's FABRIC allocator, shipped in the ``mooncake`` package.
NVLINK_ALLOCATOR = "nvlink_allocator.so"
#: Written next to the bridge by its build: the sha256 and path of the
#: Mooncake store library it links.
STORE_RECORD_SUFFIX = ".mooncake_store.sha256"
_ERROR_BYTES = 4096


class CudaBuffer:
    """One cudaMalloc allocation, for RDMA.

    Not from the PyTorch allocator: with expandable segments a large tensor
    can span several cuMemCreate allocations, and RDMA registration refuses a
    range that crosses them.
    """

    def __init__(self, size: int, device: int) -> None:
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart

        self._cudart, self._device = cudart, device
        (error,) = cudart.cudaSetDevice(device)
        pointer = 0
        if error == cudart.cudaError_t.cudaSuccess:
            error, pointer = cudart.cudaMalloc(size)
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{LOG_TAG}: cudaMalloc of {size} bytes on device {device}: {error}")
        self.pointer = int(pointer)

    def free(self) -> bool:
        """Free the allocation; False, keeping it, when CUDA refuses."""
        if self.pointer:
            self._cudart.cudaSetDevice(self._device)
            (error,) = self._cudart.cudaFree(self.pointer)
            if error != self._cudart.cudaError_t.cudaSuccess:
                logger.error(f"{LOG_TAG}: cudaFree on device {self._device} failed: {error}")
                return False
            self.pointer = 0
        return True


class FabricBuffer:
    """A FABRIC allocation from Mooncake's NVLink allocator, for NVLink."""

    def __init__(self, size: int, device: int, path: Optional[str] = None) -> None:
        if path is None:
            import mooncake

            path = os.path.join(
                os.path.dirname(os.path.abspath(mooncake.__file__)), NVLINK_ALLOCATOR
            )
        lib = ctypes.CDLL(path)
        lib.mc_nvlink_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
        lib.mc_nvlink_malloc.restype = ctypes.c_void_p
        lib.mc_nvlink_free.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mc_nvlink_free.restype = None
        self._lib, self._size, self._device = lib, size, device
        self.pointer = lib.mc_nvlink_malloc(size, device, None) or 0
        if not self.pointer:
            raise RuntimeError(
                f"{LOG_TAG}: FABRIC allocation of {size} bytes failed on device {device}"
            )

    def free(self) -> bool:
        if self.pointer:
            self._lib.mc_nvlink_free(self.pointer, self._size, self._device, None)
            self.pointer = 0
        return True


def hbm_lend_binding_check(
    store_type: Any = None,
    protocol: str = "rdma",
    bridge: bool = False,
    bridge_path: Optional[str] = None,
) -> None:
    """Raise unless the Mooncake binding can mount GPU memory the caller owns.

    Args:
        store_type: The store class to check; None checks the installed binding.
        protocol: The lend's transport. ``nvlink`` also needs Mooncake's
            FABRIC allocator, checked only for the installed binding.
        bridge: The lend mounts and retires through ``hbm_lend_bridge_path``,
            so the binding's ``mount_segment`` need not take caller memory, nor
            its ``unmount_segment`` segment ids.
        bridge_path: That bridge, when known: its build record must name the
            store library ``store_type`` comes from, and the binding must
            offer the client capsule the bridge reaches it through. The lend
            checks both again when it loads the bridge.

    Raises:
        ValueError: The binding cannot lend, naming the setting that asked for it.
    """
    installed = store_type is None
    if installed:
        try:
            from mooncake.store import MooncakeDistributedStore as store_type
        except ImportError as error:
            raise ValueError(
                "store_host_donor.hbm_lend_size_per_gpu needs the Mooncake Python bindings"
            ) from error
    doc = getattr(getattr(store_type, "mount_segment", None), "__doc__", None) or ""
    if not bridge and "buffer_ptr" not in doc:
        raise ValueError(
            "store_host_donor.hbm_lend_size_per_gpu needs a Mooncake binding whose "
            "MooncakeDistributedStore.mount_segment takes caller memory (buffer_ptr); "
            "the installed one does not. Set hbm_lend_bridge_path, set it to 0 or "
            "upgrade Mooncake."
        )
    doc = getattr(getattr(store_type, "unmount_segment", None), "__doc__", None) or ""
    if not bridge and ("segment_ids" not in doc or "grace_period_seconds" not in doc):
        raise ValueError(
            "store_host_donor.hbm_lend_size_per_gpu needs a Mooncake binding whose "
            "MooncakeDistributedStore.unmount_segment takes segment_ids and "
            "grace_period_seconds; the installed one does not. Set hbm_lend_bridge_path, "
            "set it to 0 or upgrade Mooncake."
        )
    if bridge_path is not None:
        try:
            check_bridge_record(bridge_path, store_type)
        except RuntimeError as error:
            raise ValueError(f"store_host_donor.hbm_lend_bridge_path: {error}") from None
        if not callable(getattr(store_type, "_get_pyclient_capsule", None)):
            raise ValueError(
                "store_host_donor.hbm_lend_bridge_path needs a Mooncake binding whose "
                "MooncakeDistributedStore offers _get_pyclient_capsule; the installed one "
                "does not"
            )
    if installed and protocol == "nvlink":
        import mooncake

        path = os.path.join(os.path.dirname(os.path.abspath(mooncake.__file__)), NVLINK_ALLOCATOR)
        if not os.path.exists(path):
            raise ValueError(
                "store_host_donor.hbm_lend_size_per_gpu over NVLink needs Mooncake's "
                f"{NVLINK_ALLOCATOR}, which is missing from {os.path.dirname(path)}"
            )


def _store_library(store_type: type) -> str:
    """The extension library that defines ``store_type``."""
    module = sys.modules.get(store_type.__module__)
    path = getattr(module, "__file__", None)
    if not path:
        raise RuntimeError(f"{LOG_TAG}: cannot locate the Mooncake store library of {store_type!r}")
    return os.path.realpath(path)


def check_bridge_record(path: str, store_type: type) -> str:
    """Check that the bridge at ``path`` was built for ``store_type``'s library.

    The bridge calls into the store client of the library it links, so it is
    only safe in a process that loaded exactly that library. Returns the
    bridge's absolute path.

    Raises:
        RuntimeError: The build record is missing, or names another library.
    """
    # One file for the record and for dlopen, which would search its library
    # path for a bare name.
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise RuntimeError(
            f"{LOG_TAG}: the bridge {path} is missing; build it with "
            "examples/disaggregated/mooncake_gpu_lend/build_bridge.sh"
        )
    loaded = _store_library(store_type)
    with open(loaded, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    record = path + STORE_RECORD_SUFFIX
    try:
        with open(record) as handle:
            built_for = {
                (line.split()[0], os.path.realpath(line.split(None, 1)[1].strip()))
                for line in handle
                if len(line.split()) >= 2
            }
    except FileNotFoundError:
        raise RuntimeError(
            f"{LOG_TAG}: {record} is missing; build the bridge with "
            "examples/disaggregated/mooncake_gpu_lend/build_bridge.sh"
        ) from None
    if (digest, loaded) not in built_for:
        raise RuntimeError(
            f"{LOG_TAG}: this process loaded the Mooncake store library {loaded} "
            f"(sha256 {digest}); the bridge {path} was built for {sorted(built_for)}"
        )
    return path


def load_bridge(path: str, store: Any) -> Any:
    """Load the native bridge after checking it was built for ``store``'s library."""
    path = check_bridge_record(path, type(store))
    lib = ctypes.PyDLL(path)
    u64 = ctypes.c_uint64
    lib.gpu_lend_mount.argtypes = [
        ctypes.py_object,
        u64,
        u64,
        ctypes.c_char_p,
        ctypes.POINTER(u64),
        ctypes.POINTER(u64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gpu_lend_mount.restype = ctypes.c_int
    lib.gpu_lend_retire.argtypes = [
        ctypes.py_object,
        u64,
        u64,
        u64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gpu_lend_retire.restype = ctypes.c_int
    lib.gpu_lend_released.argtypes = [u64, u64]
    lib.gpu_lend_released.restype = ctypes.c_int
    # For the bridge's own check (check_bridge.py next to build_bridge.sh).
    lib.gpu_lend_endpoint.argtypes = [
        ctypes.py_object,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gpu_lend_endpoint.restype = ctypes.c_int
    return lib


class BridgeMount:
    """Mounts caller memory through the native bridge, for a binding that cannot.

    Stands in for the store's ``mount_segment`` (with ``buffer_ptr``) and
    ``unmount_segment``. A segment id is the bridge's 128-bit id as
    ``"<high>-<low>"``.
    """

    def __init__(self, bridge: Any, store: Any) -> None:
        self._bridge = bridge
        # The native client of a set-up store, which every bridge call names.
        self._capsule = store._get_pyclient_capsule()

    def mount_segment(self, buffer_ptr: int, size: int, protocol: str) -> Dict[str, Any]:
        high, low = ctypes.c_uint64(), ctypes.c_uint64()
        error = ctypes.create_string_buffer(_ERROR_BYTES)
        status = self._bridge.gpu_lend_mount(
            self._capsule,
            buffer_ptr,
            size,
            protocol.encode(),
            ctypes.byref(high),
            ctypes.byref(low),
            error,
            len(error),
        )
        if status != 0:
            # No id to retire by: the lend keeps the buffer, as after a failed
            # mount of the binding's own.
            logger.error(
                f"{LOG_TAG}: the bridge refused the mount with status {status}: "
                f"{error.value.decode(errors='replace')}"
            )
            return {"ret": status, "segment_ids": []}
        return {"ret": 0, "segment_ids": [f"{high.value}-{low.value}"]}

    def unmount_segment(self, segment_ids: List[str], grace_period_seconds: int = 0) -> Any:
        """Retire ``segment_ids``: 0, or the first failure with the bridge's message.

        With a grace period the segments are only retiring when this returns;
        `released` reports when Mooncake considers them gone.
        """
        for segment_id in segment_ids:
            high, low = _segment_halves(segment_id)
            error = ctypes.create_string_buffer(_ERROR_BYTES)
            status = self._bridge.gpu_lend_retire(
                self._capsule, high, low, int(grace_period_seconds * 1000), error, len(error)
            )
            if status != 0:
                return f"{status}: {error.value.decode(errors='replace')}"
        return 0

    def released(self, segment_id: str) -> bool:
        """Whether Mooncake reported the release of a segment retired with a grace period."""
        return self._bridge.gpu_lend_released(*_segment_halves(segment_id)) == 1


def _segment_halves(segment_id: str) -> Tuple[int, int]:
    high, low = (int(part) for part in segment_id.split("-"))
    return high, low


def _default_allocate(size: int, device: int, protocol: str) -> Any:
    if protocol == "nvlink":
        return FabricBuffer(size, device)
    return CudaBuffer(size, device)


def _default_free_memory(device: int) -> int:
    import torch

    torch.cuda.synchronize(device)
    return torch.cuda.mem_get_info(device)[0]


def _default_device() -> int:
    import torch

    return torch.cuda.current_device()


def _unmounted(status: Any) -> bool:
    """Whether an ``unmount_segment`` status confirms the release: integer 0 only."""
    return isinstance(status, int) and not isinstance(status, bool) and status == 0


class StoreHbmLend:
    """One rank's GPU memory lent to the store: a client and a mounted buffer.

    Args:
        size: Bytes of GPU memory to lend.
        master: The Mooncake master address.
        protocol: The transport of the store the lend joins (``rdma`` or ``nvlink``).
        device_name: RDMA devices for the client; empty over NVLink.
        metadata_server: The pool's metadata server.
        rank: This rank, for the log lines.
        store_factory: Builds a Mooncake client.
        bridge_path: The native bridge to mount through, for a binding whose
            ``mount_segment`` cannot take caller memory; None mounts with the
            binding.
        bridge_loader: Loads the bridge at ``bridge_path`` for a client.
        allocate: Allocates the buffer from (size, device, protocol).
        free_memory: Free bytes on a device.
        device: This rank's CUDA device.
        reserve: GPU memory that must stay free after the lend.
    """

    def __init__(
        self,
        *,
        size: int,
        master: str,
        protocol: str,
        device_name: str,
        metadata_server: str,
        rank: int,
        store_factory: Callable[[], Any],
        bridge_path: Optional[str] = None,
        bridge_loader: Callable[[str, Any], Any] = load_bridge,
        allocate: Callable[[int, int, str], Any] = _default_allocate,
        free_memory: Callable[[int], int] = _default_free_memory,
        device: Callable[[], int] = _default_device,
        reserve: int = RESERVE_BYTES,
    ) -> None:
        self.size = size
        self.master = master
        self.protocol = protocol
        self.device_name = device_name
        self.metadata_server = metadata_server
        self.rank = rank
        self.bridge_path = bridge_path
        self._store_factory = store_factory
        self._bridge_loader = bridge_loader
        self._allocate = allocate
        self._free_memory = free_memory
        self._device = device
        self._reserve = reserve
        self.store: Any = None
        #: What mounts and unmounts the buffer: the store, or a `BridgeMount`.
        self._mounter: Any = None
        self.buffer: Any = None
        self.segment_ids: List[str] = []
        self.record: Optional[Dict[str, Any]] = None
        #: A mount call raised, so whether the store points at the buffer is unknown.
        self._mount_unknown = False
        #: Segments retired with a grace period whose memory is not yet released.
        self._retiring: List[str] = []
        #: The mount succeeded, so peers may read the segments from now on.
        self._published = False
        #: A buffer retired with a grace period, held until the process exits.
        self._kept_buffer: Any = None

    def mount(self, hostname: str) -> None:
        """Lend the buffer under ``hostname``."""
        if self.store is not None:
            raise RuntimeError(f"{LOG_TAG}: already lent")
        device = self._device()
        free_before = self._free_memory(device)
        if free_before < self.size + self._reserve:
            raise RuntimeError(
                f"{LOG_TAG}: device {device} has {free_before} bytes free; lending "
                f"{self.size} bytes needs {self.size + self._reserve} including a "
                f"{self._reserve}-byte reserve. Lower kv_cache_config."
                "free_gpu_memory_fraction or hbm_lend_size_per_gpu."
            )
        store = self._store_factory()
        # Checked before setup: a bridge built for another Mooncake leaves
        # nothing to release.
        bridge = None if self.bridge_path is None else self._bridge_loader(self.bridge_path, store)
        try:
            status = store.setup(
                hostname, self.metadata_server, 0, 0, self.protocol, self.device_name, self.master
            )
            if status != 0:
                raise RuntimeError(
                    f"{LOG_TAG}: MooncakeDistributedStore.setup failed with "
                    f"status {status} (master={self.master})"
                )
        except BaseException:
            with contextlib.suppress(Exception):
                store.close()
            raise
        self.store = store
        try:
            self._mounter = store if bridge is None else BridgeMount(bridge, store)
            self.buffer = self._allocate(self.size, device, self.protocol)
        except BaseException:
            self._release()
            raise
        try:
            result = self._mounter.mount_segment(
                buffer_ptr=self.buffer.pointer, size=self.size, protocol=self.protocol
            )
        except BaseException:
            # The outcome is unknown, so the store may point at the buffer:
            # keep it and the client until the process exits.
            self._mount_unknown = True
            logger.error(
                f"{LOG_TAG}_RETIRE_FAILED "
                + json.dumps({"rank": self.rank, "reason": "mount raised"}, sort_keys=True)
                + "; GPU memory retained until process exit"
            )
            raise
        ret = result.get("ret") if isinstance(result, dict) else None
        ids = result.get("segment_ids") if isinstance(result, dict) else None
        if (
            not isinstance(ret, int)
            or isinstance(ret, bool)
            or not isinstance(ids, (list, tuple))
            or not all(isinstance(i, str) and i for i in ids)
            or len(set(ids)) != len(ids)
        ):
            # Unreadable: the store may point at the buffer, so it is kept.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment returned {result!r}, which is not a status "
                "and a list of segment ids; GPU memory retained until process exit"
            )
        # Recorded first: a failed mount may still have mounted some of them.
        self.segment_ids = list(ids)
        if ret == 0 and not self.segment_ids:
            # Mounted, but under ids this lend cannot name to unmount.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment succeeded without segment ids; GPU memory "
                "retained until process exit"
            )
        if ret != 0 and not self.segment_ids:
            # Mooncake drops the ids of a failed mount even when it could not
            # unmount the chunks it had mounted, so the store may still point
            # at the buffer: keep it.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment failed with status {ret} without naming its "
                "segments; GPU memory retained until process exit"
            )
        if ret == 0:
            self._published = True
        if ret != 0:
            if self.close():
                raise RuntimeError(f"{LOG_TAG}: mount_segment failed with status {ret}")
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment failed with status {ret}, and its segments "
                "could not be unmounted; GPU memory retained until process exit"
            )
        free_after = self._free_memory(device)
        get_hostname = getattr(store, "get_hostname", None)
        self.record = {
            "rank": self.rank,
            "device": device,
            "bytes": self.size,
            "protocol": self.protocol,
            "segment": str(get_hostname()) if callable(get_hostname) else hostname,
            "segment_ids": self.segment_ids,
            "free_before": free_before,
            "free_after": free_after,
        }
        logger.info(f"{LOG_TAG}_MOUNTED {json.dumps(self.record, sort_keys=True)}")
        if free_after < self._reserve:
            # Something else took the memory meanwhile: give the lend back
            # rather than leave the device below its reserve.
            released = self.close()
            raise RuntimeError(
                f"{LOG_TAG}: device {device} has {free_after} bytes free after the lend, "
                f"below the {self._reserve}-byte reserve; the lend was "
                + (
                    (
                        "retired, its buffer kept until process exit"
                        if self._kept_buffer is not None
                        else "released"
                    )
                    if released
                    else "not fully released (cleanup incomplete)"
                )
            )

    def _release(self) -> Tuple[bool, str]:
        """Free the buffer, then close the client; only call with nothing mounted."""
        if self.buffer is not None:
            if self.buffer.free() is False:
                # Kept, with the client, until the process exits.
                return False, "freeing the GPU buffer failed"
            self.buffer = None
        status: Any = 0
        if self.store is not None:
            try:
                status = self.store.close()
            except Exception as error:  # noqa: BLE001 - reported by the caller
                status = f"{type(error).__name__}: {error}"
            self.store = self._mounter = None
        return status in (0, None), str(status)

    def _grace_seconds(self) -> int:
        """The grace period this lend retires its segments with.

        Only the bridge can wait for a graceful retirement to release the
        memory; the binding refuses a grace period for caller memory. A lend
        whose mount failed has served no reads.
        """
        if not self._published or not callable(getattr(self._mounter, "released", None)):
            return 0
        return RETIRE_GRACE_S

    def _wait_released(self) -> bool:
        """Wait until every retiring segment's memory is deregistered."""
        deadline = time.monotonic() + RETIRE_GRACE_S + RELEASE_TIMEOUT_S
        while True:
            self._retiring = [s for s in self._retiring if not self._mounter.released(s)]
            if not self._retiring or time.monotonic() > deadline:
                return not self._retiring
            time.sleep(_RELEASE_POLL_S)

    def close(self) -> bool:
        """Unmount the segment, then free the buffer. Idempotent.

        Through the bridge the segments retire with a grace period: the
        master stops placing objects in them and keeps them readable for
        `RETIRE_GRACE_S`, then removes them; the client deregisters the memory
        once it sees them removed, at least `RETIRE_GRACE_S` + 10 s after the
        retirement. A peer read that started before the removal and ends
        before the deregistration finishes first; a read still running at the
        deregistration can fail. The buffer is
        then kept, unused, until the process exits. Through the binding,
        which refuses a grace period for caller memory, the segments go at
        once, the buffer is freed, and a peer read in flight can fail.

        Returns False when the segment could not be unmounted, or its memory
        was not released in time; the buffer and the client are then kept
        until the process exits.
        """
        if self.store is None:
            return True
        if self._mount_unknown:
            return False
        grace = self._grace_seconds()
        status: Any = 0
        # One call per segment: a batch can free some and still fail, and a
        # retry must not name the ones already gone.
        for segment_id in list(self.segment_ids):
            try:
                status = self._mounter.unmount_segment([segment_id], grace_period_seconds=grace)
            except Exception as error:  # noqa: BLE001 - reported, memory retained
                status = f"{type(error).__name__}: {error}"
            if not _unmounted(status):
                break
            self.segment_ids.remove(segment_id)
            if grace:
                self._retiring.append(segment_id)
        record = {"rank": self.rank, "segment_ids": self.segment_ids, "status": str(status)}
        if not _unmounted(status):
            logger.error(
                f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}; "
                "GPU memory retained until process exit"
            )
            return False
        self.segment_ids = []
        if self._retiring:
            if not self._wait_released():
                record["retiring"] = self._retiring
                logger.error(
                    f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}; the memory "
                    "was not released in time, so it is retained until process exit"
                )
                return False
            # Mooncake reports a release even when the transfer engine kept
            # the memory registered, so the buffer is never freed: it stays
            # allocated, unused, until the process exits.
            self._kept_buffer, self.buffer = self.buffer, None
            record["buffer"] = "kept until process exit"
        closed, close_status = self._release()
        if self.buffer is not None:
            # The buffer could not be freed; it and the client are kept.
            logger.error(f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}")
            return False
        if not closed:
            # The segment is gone and the buffer freed; only the client is left.
            logger.error(f"{LOG_TAG}: closing the lend client failed: {close_status}")
        logger.info(f"{LOG_TAG}_RETIRED {json.dumps(record, sort_keys=True)}")
        return True
