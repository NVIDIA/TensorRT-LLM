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
"""Host-memory `mmap`/`madvise`/`fadvise` helpers for file-backed page cache.

These utilities advise the OS to drop the physical pages backing read-only
file-backed mmap regions (e.g. safetensors shards) so the resident file cache
cannot grow unbounded during weight load on host-memory-constrained nodes,
fault a file's pages into the page cache ahead of use (`populate_file_pages`),
or drop a file's page cache once its data is no longer needed
(`release_file_page_cache`) and wait for the page migration that the freed
memory triggers (`wait_for_page_migration_to_settle`). Only use ``MADV_DONTNEED``
on tensors with known, reloadable file backing.
"""

import ctypes
import errno as errno_codes
import functools
import glob
import json
import math
import mmap
import os
import struct
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

__all__ = [
    "madvise_range",
    "populate_file_pages",
    "pageout_file_backed_regions",
    "advise_tensor_pageout",
    "pageout_copied_weights",
    "release_file_page_cache",
    "page_cache_bytes",
    "wait_for_page_migration_to_settle",
    "RELEASE_CHECKPOINT_PAGE_CACHE_ENV",
    "AUTO_RELEASE_MAX_LUSTRE_LOCK_AGE_MS",
    "has_lustre_client",
    "lustre_lock_max_age_ms",
    "is_nfs_file",
    "populate_tensor_pages",
    "READ_AHEAD_DIRS",
    "register_read_ahead_dir",
    "unregister_read_ahead_dir",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "read_safetensors_header_bytes",
    "safetensors_layout_is_valid",
    "SafetensorsPreader",
]

_MADV_DONTNEED = 4
_MADV_PAGEOUT = 21
_MADV_POPULATE_READ = 22  # Requires Linux >= 5.14.
_MADV_POPULATE_WRITE = 23  # Requires Linux >= 5.14.
_MADV_ADVICE_BY_MODE = {
    "dontneed": _MADV_DONTNEED,
    "pageout": _MADV_PAGEOUT,
    "populate_read": _MADV_POPULATE_READ,
    "populate_write": _MADV_POPULATE_WRITE,
}
_MMAP_FAILED = ctypes.c_void_p(-1).value


@functools.cache
def _libc() -> ctypes.CDLL:
    return ctypes.CDLL("libc.so.6", use_errno=True)


def madvise_range(addr: int, size: int, mode: str = "dontneed") -> None:
    """Issue ``madvise(addr, size, advice)`` over a page-aligned address range.

    Low-level shared wrapper around the ``libc.madvise`` syscall. ``addr`` and
    ``size`` must already be page-aligned -- both mmap regions (from
    ``/proc/self/maps``) and the clipped tensor ranges computed by
    ``advise_tensor_pageout`` satisfy this.

    Parameters
    ----------
    addr : int
        Start address of the range.
    size : int
        Length of the range in bytes. A non-positive size is a no-op.
    mode : str, optional
        "dontneed" -> MADV_DONTNEED (immediate discard, default)
        "pageout"  -> MADV_PAGEOUT  (asynchronous pageout, Linux 4.5+)
        "populate_read" -> MADV_POPULATE_READ (fault every page in readable, Linux 5.14+)
        "populate_write" -> MADV_POPULATE_WRITE (fault every page in writable, Linux 5.14+)

    Raises
    ------
    ValueError
        If an invalid mode is given.
    OSError
        If the madvise() syscall fails (errno will be included).
    """
    if size <= 0:
        return
    try:
        advice = _MADV_ADVICE_BY_MODE[mode]
    except KeyError:
        raise ValueError(f"mode must be one of {sorted(_MADV_ADVICE_BY_MODE)}.")
    ret = _libc().madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_int(advice))
    if ret != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"madvise() failed with errno={err}")


def _log_populate_stop(message: str) -> None:
    # Lazy import keeps this module importable standalone (no torch); the
    # debug line carries the errno so a stopped populate is diagnosable.
    try:
        from tensorrt_llm.logger import logger
    except ImportError:
        return
    logger.debug(message)


def _errno_name(err: int) -> str:
    return errno_codes.errorcode.get(err, "unknown")


def populate_file_pages(
    file_name: str, window_bytes: int, on_window: Callable[[int], None] | None = None
) -> int:
    """Fault a file's pages into the OS page cache without copying to user space.

    Maps the file read-only and issues `madvise(MADV_POPULATE_READ)` over it in
    `window_bytes` windows. Windowing keeps per-call `mmap_lock` hold times
    short, so concurrent `mmap`/`munmap` callers in the process are not stalled
    behind one long populate, and gives callers progress granularity via
    `on_window(num_bytes)`. `window_bytes` must be a positive multiple of the
    page size (raises `ValueError` otherwise): a zero window would never advance,
    and an unaligned one would fail from the second window on with an error that is
    indistinguishable from an unsupported kernel.

    Both the mapping and the advice are issued through `ctypes` rather than the
    built-in `mmap` module deliberately. Population blocks for the duration of
    the underlying file read, and `mmap.mmap.madvise` holds the GIL for the whole
    call while `ctypes` releases it, so the built-in method would serialize
    concurrent populating threads (measured on a cold file: a background thread ran
    ~500x slower during an `mmap.madvise` populate than during the `ctypes`
    equivalent). The GIL-free `madvise` in turn needs the mapping's base address,
    which is why the mapping also comes from `libc`: a read-only `mmap.mmap`
    never exposes its address (`ctypes.*.from_buffer` requires a writable
    buffer), and mapping writable/private just to extract one would reintroduce
    the class of copy-on-write anonymous pages this populate exists to avoid.

    Returns the number of bytes populated. `MADV_POPULATE_READ` requires
    Linux >= 5.14 and an mmap-capable filesystem; when unsupported (or on any other
    failure) population stops early -- typically returning 0 -- and the caller is
    expected to warm the remaining bytes by other means.
    """
    if window_bytes <= 0 or window_bytes % mmap.PAGESIZE != 0:
        raise ValueError("window_bytes must be a positive multiple of the page size.")
    try:
        fd = os.open(file_name, os.O_RDONLY)
    except OSError as e:
        _log_populate_stop(f"populate_file_pages: open('{file_name}') failed: {e}")
        return 0
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 0
        # ctypes rather than mmap.mmap: see the GIL / base-address note in the
        # docstring.
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p  # Default int restype truncates on 64-bit.
        libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, _MMAP_FAILED):
            err = ctypes.get_errno()
            _log_populate_stop(
                f"populate_file_pages: mmap('{file_name}') failed with errno {err} "
                f"({_errno_name(err)})"
            )
            return 0
    except OSError as e:
        # Same contract as an unsupported kernel/filesystem: stop early and
        # let the caller warm the file by other means.
        _log_populate_stop(f"populate_file_pages: setup failed for '{file_name}': {e}")
        return 0
    finally:
        os.close(fd)  # The mapping keeps its own reference to the file.
    populated = 0
    try:
        while populated < size:
            length = min(window_bytes, size - populated)
            ret = libc.madvise(
                ctypes.c_void_p(addr + populated),
                ctypes.c_size_t(length),
                ctypes.c_int(_MADV_POPULATE_READ),
            )
            if ret != 0:
                err = ctypes.get_errno()
                _log_populate_stop(
                    f"populate_file_pages: madvise(MADV_POPULATE_READ) failed at offset "
                    f"{populated} of '{file_name}' with errno {err} ({_errno_name(err)})"
                )
                break
            populated += length
            if on_window is not None:
                on_window(length)
    finally:
        libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    return populated


def pageout_file_backed_regions(path_substring: str, mode: str = "dontneed") -> None:
    """``madvise`` every mmap region whose backing file path matches a substring.

    Scans ``/proc/self/maps`` and advises ``MADV_DONTNEED`` / ``MADV_PAGEOUT``
    on each mapped region whose path contains ``path_substring``. Used to bound
    the resident file-cache of large read-only mmaps (e.g. the safetensors
    shards) during weight load on host-memory-constrained nodes. mmap regions
    are always page-aligned, so the raw ``[start, end)`` bounds parsed from the
    maps file are passed straight to ``madvise_range``. Best-effort: per-region
    failures are swallowed so a transient unmap cannot abort the caller.
    """
    try:
        maps = open("/proc/self/maps")
    except OSError:
        return
    with maps:
        for line in maps:
            if path_substring not in line:
                continue
            start_hex, end_hex = line.split()[0].split("-")
            start = int(start_hex, 16)
            try:
                madvise_range(start, int(end_hex, 16) - start, mode)
            except OSError:
                pass


def advise_tensor_pageout(tensor, mode: str = "dontneed"):
    """
    Advise the OS to page out or discard the physical memory pages backing a CPU tensor.

    Parameters
    ----------
    tensor : torch.Tensor
        A CPU tensor (usually created via torch.from_file() or numpy.memmap()).
    mode : str, optional
        "pageout"  -> use MADV_PAGEOUT (asynchronous pageout, Linux 4.5+)
        "dontneed" -> use MADV_DONTNEED (immediate discard)

    Raises
    ------
    ValueError
        If the tensor is not on CPU or an invalid mode is given.
    OSError
        If the madvise() syscall fails (errno will be included).

    Notes
    -----
    - Works only on Linux systems.
    - This call only gives a *hint* to the kernel: the OS may decide to ignore it.
    - Shared file mappings reload their data on the next access.
    - Use only ``MADV_PAGEOUT`` for anonymous or private writable mappings.
      ``MADV_DONTNEED`` can discard their contents.
    """

    if not tensor.device.type == "cpu":
        raise ValueError("Only CPU tensors are supported.")

    # Get raw pointer and size in bytes
    ptr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()

    # Only operate on complete pages within the tensor's memory range
    # to avoid affecting memory outside the tensor boundaries
    page_size = mmap.PAGESIZE

    # Round up to the first complete page boundary inside the tensor
    start_aligned = (ptr + page_size - 1) & ~(page_size - 1)

    # Round down to the last complete page boundary inside the tensor
    end_aligned = (ptr + nbytes) & ~(page_size - 1)

    # madvise only the complete pages fully inside the tensor's bounds.
    madvise_range(start_aligned, end_aligned - start_aligned, mode)


def populate_tensor_pages(tensor) -> None:
    """Map a contiguous CPU tensor's pages (``MADV_POPULATE_READ``) on the CPU.

    Best effort: a kernel without ``MADV_POPULATE_READ`` leaves the pages to
    be faulted in by whatever reads them next.
    """
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return
    start = tensor.data_ptr() & ~(mmap.PAGESIZE - 1)
    end = -(-(tensor.data_ptr() + nbytes) // mmap.PAGESIZE) * mmap.PAGESIZE
    try:
        madvise_range(start, end - start, "populate_read")
    except OSError:
        pass


def pageout_copied_weights(device: "torch.device", weights: Iterable["torch.Tensor"]) -> None:
    """Ask the OS to reclaim host pages after the last copy of each projection.

    Queue all copies on the current stream before calling this function.
    Discrete GPUs reuse cached pages by default. Set ``TLLM_PAGEOUT_HOST_WEIGHTS=1``
    to reduce host memory pressure. Integrated GPUs use ``MADV_DONTNEED`` for shared
    file mappings and ``MADV_PAGEOUT`` for other weights.
    """
    if device.type != "cuda":
        return

    import torch

    from tensorrt_llm._utils import is_device_integrated

    integrated = is_device_integrated()
    opt_in = os.environ.get("TLLM_PAGEOUT_HOST_WEIGHTS") in ("True", "true", "1", "yes", "y")
    if not integrated and not opt_in:
        return

    projections = {}
    for weight in weights:
        if not isinstance(weight, torch.Tensor) or weight.device.type != "cpu":
            continue
        if not weight.is_contiguous():
            continue
        projections[weight.data_ptr(), weight.nbytes] = weight

    if not projections:
        return

    # A projection can alias another projection or a scale in the same layer.
    torch.cuda.current_stream(device).synchronize()
    for weight in projections.values():
        # PyTorch exposes a filename only for shared file mappings. DONTNEED
        # can destroy anonymous data and private changes to a mapped file.
        mode = "dontneed" if integrated and weight.untyped_storage().filename else "pageout"
        try:
            advise_tensor_pageout(weight, mode=mode)
        except OSError:
            # The kernel can reject the hint for locked pages.
            continue


_MEMINFO_PATH = "/proc/meminfo"
_VMSTAT_PATH = "/proc/vmstat"
RELEASE_CHECKPOINT_PAGE_CACHE_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"
# Lustre 2.16+ defaults LDLM lru_max_age to 600 s (600000 ms).
AUTO_RELEASE_MAX_LUSTRE_LOCK_AGE_MS = 10 * 60 * 1000
_LUSTRE_LDLM_NAMESPACES_DIR = "/sys/fs/lustre/ldlm/namespaces"
# Linux kernel Lustre superblock magic (LL_SUPER_MAGIC).
_LUSTRE_SUPER_MAGIC = 0x0BD00BD0
# Linux kernel NFS superblock magic (NFS_SUPER_MAGIC), for all NFS versions.
_NFS_SUPER_MAGIC = 0x6969


class _Statfs(ctypes.Structure):
    """Linux 64-bit ``struct statfs`` layout (``<bits/statfs.h>``)."""

    _fields_ = [
        ("f_type", ctypes.c_long),
        ("f_bsize", ctypes.c_long),
        ("f_blocks", ctypes.c_ulong),
        ("f_bfree", ctypes.c_ulong),
        ("f_bavail", ctypes.c_ulong),
        ("f_files", ctypes.c_ulong),
        ("f_ffree", ctypes.c_ulong),
        ("f_fsid", ctypes.c_int * 2),
        ("f_namelen", ctypes.c_long),
        ("f_frsize", ctypes.c_long),
        ("f_flags", ctypes.c_long),
        ("f_spare", ctypes.c_long * 4),
    ]


def _fd_fs_type(fd: int) -> int | None:
    """Return the Linux ``statfs.f_type`` filesystem magic of an open fd, or None."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fstatfs = libc.fstatfs
        fstatfs.argtypes = [ctypes.c_int, ctypes.POINTER(_Statfs)]
        fstatfs.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    buf = _Statfs()
    if fstatfs(fd, ctypes.byref(buf)) != 0:
        return None
    return int(buf.f_type)


def is_nfs_file(path: str) -> bool:
    """Return whether the file at ``path``, after symlinks, is on an NFS file system.

    Returns False when the file cannot be opened or its file system is unknown.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        return _fd_fs_type(fd) == _NFS_SUPER_MAGIC
    finally:
        os.close(fd)


# Checkpoint directories that this process reads ahead or prefetched, each with
# the number of its registrations: open read-ahead sessions and weight copies
# after a prefetch. Their pages are the node's admitted share, which the node's
# other ranks may still be reading.
READ_AHEAD_DIRS: dict[str, int] = {}
_READ_AHEAD_DIRS_LOCK = threading.Lock()


def register_read_ahead_dir(directory: str) -> None:
    """Keep the page cache of the files in `directory` for one registration.

    A registration is a read-ahead session, or a weight copy after a prefetch.
    `release_file_page_cache` skips these files until each registration of the
    directory has called `unregister_read_ahead_dir`.
    """
    with _READ_AHEAD_DIRS_LOCK:
        READ_AHEAD_DIRS[directory] = READ_AHEAD_DIRS.get(directory, 0) + 1


def unregister_read_ahead_dir(directory: str) -> None:
    """Remove one registration of `directory` by `register_read_ahead_dir`."""
    with _READ_AHEAD_DIRS_LOCK:
        sessions = READ_AHEAD_DIRS.get(directory, 0) - 1
        if sessions > 0:
            READ_AHEAD_DIRS[directory] = sessions
        else:
            READ_AHEAD_DIRS.pop(directory, None)


def release_file_page_cache(paths: Iterable[str], *, lustre_only: bool = False) -> int:
    """Advise the kernel to drop the page cache of ``paths`` (``POSIX_FADV_DONTNEED``).

    When ``lustre_only`` is True, checks each opened file descriptor's actual
    filesystem via ``fstatfs`` before advising eviction and skips files not
    backed by Lustre. Duplicate references to the same inode are advised once.

    Returns the total size in bytes of the files advised, not the bytes
    dropped: the kernel keeps pages that are dirty or mapped by a process.
    Files that cannot be opened or advised, or that are being read ahead or
    were prefetched (``READ_AHEAD_DIRS``), are skipped.
    """
    advised_bytes = 0
    seen_inodes: set[tuple[int, int]] = set()
    for path in paths:
        if os.path.dirname(os.path.abspath(path)) in READ_AHEAD_DIRS:
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            file_stat = os.fstat(fd)
            inode_key = (file_stat.st_dev, file_stat.st_ino)
            if inode_key in seen_inodes:
                continue
            seen_inodes.add(inode_key)
            if lustre_only and _fd_fs_type(fd) != _LUSTRE_SUPER_MAGIC:
                continue
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            advised_bytes += file_stat.st_size
        except OSError:
            pass
        finally:
            os.close(fd)
    return advised_bytes


def page_cache_bytes() -> int | None:
    """Bytes of file data in the host's page cache (``Cached`` in ``/proc/meminfo``).

    Returns None if it cannot be read.
    """
    try:
        with open(_MEMINFO_PATH) as meminfo:
            for line in meminfo:
                if line.startswith("Cached:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _migrated_pages() -> int | None:
    try:
        with open(_VMSTAT_PATH) as vmstat:
            for line in vmstat:
                if line.startswith("pgmigrate_success "):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def wait_for_page_migration_to_settle(
    max_wait_s: float = 120.0,
    quiet_s: float = 5.0,
    poll_s: float = 0.5,
    max_bytes_per_s: float = 128 * 2**20,
) -> float:
    """Wait until the kernel has stopped migrating pages, or ``max_wait_s`` passes.

    Freeing a large page cache at once leaves free memory fragmented, and the
    kernel compacts it by migrating in-use pages. A thread that touches a page
    under migration blocks until the copy finishes. Polls ``pgmigrate_success``
    in ``/proc/vmstat`` until the migration rate, in bytes per second over the
    measured interval between reads, stays at or below ``max_bytes_per_s`` for
    ``quiet_s`` seconds.

    Returns the seconds waited: 0 if ``pgmigrate_success`` cannot be read at
    the start, and the time waited so far if a later read fails.
    """
    start = time.monotonic()
    previous = _migrated_pages()
    if previous is None:
        return 0.0
    previous_time = quiet_since = start
    while True:
        time.sleep(poll_s)
        now = time.monotonic()
        current = _migrated_pages()
        if current is None:
            return now - start
        interval = now - previous_time
        if interval > 0 and ((current - previous) * mmap.PAGESIZE / interval > max_bytes_per_s):
            quiet_since = now
        previous, previous_time = current, now
        if now - quiet_since >= quiet_s or now - start >= max_wait_s:
            return now - start


def has_lustre_client() -> bool:
    """Return whether the host exposes Lustre LDLM namespaces in sysfs."""
    return os.path.isdir(_LUSTRE_LDLM_NAMESPACES_DIR)


def lustre_lock_max_age_ms() -> int | None:
    """Shortest idle-lock lifetime (``lru_max_age``, ms) of this node's Lustre client.

    Returns None when no Lustre LDLM namespace exposes a readable integer age.
    """
    ages: list[int] = []
    pattern = os.path.join(_LUSTRE_LDLM_NAMESPACES_DIR, "*", "lru_max_age")
    for path in glob.glob(pattern):
        try:
            with open(path) as age_file:
                ages.append(int(age_file.read().strip()))
        except (OSError, ValueError):
            continue
    return min(ages) if ages else None


_PREAD_CHUNK_BYTES = 16 << 20
# The SafeTensors reference reader rejects larger headers.
SAFETENSORS_MAX_HEADER_BYTES = 100_000_000


@functools.cache
def _pread_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(8, thread_name_prefix="trtllm-pread")


def _pread_into(fd: int, buf: memoryview, offset: int) -> None:
    while buf:
        got = os.preadv(fd, [buf], offset)
        if got <= 0:
            raise EOFError(f"pread at offset {offset} returned {got}")
        buf, offset = buf[got:], offset + got


def read_safetensors_header_bytes(fd: int, path: str) -> bytearray:
    """The raw JSON header of the SafeTensors file open as ``fd``.

    Raises ``ValueError`` for a header length over ``SAFETENSORS_MAX_HEADER_BYTES``,
    before anything is allocated for it.
    """
    prefix = bytearray(8)
    _pread_into(fd, memoryview(prefix), 0)
    (header_bytes,) = struct.unpack("<Q", prefix)
    if header_bytes > SAFETENSORS_MAX_HEADER_BYTES:
        raise ValueError(
            f"SafeTensors header of {path} exceeds {SAFETENSORS_MAX_HEADER_BYTES} bytes: "
            f"{header_bytes}"
        )
    header = bytearray(header_bytes)
    _pread_into(fd, memoryview(header), 8)
    return header


def safetensors_layout_is_valid(header: dict, payload_bytes: int) -> bool:
    """Whether the tensor entries of `header` describe a payload of `payload_bytes` bytes.

    Each dimension of each `shape` must be a nonnegative integer. The `data_offsets` must tile
    `[0, payload_bytes)` with no overlap and no gap. SafeTensors requires the two conditions.
    """
    tensors = [info for name, info in header.items() if name != "__metadata__"]
    for info in tensors:
        # torch infers a dimension of -1. A dimension of 0 hides a negative dimension in a product.
        if any(type(dim) is not int or dim < 0 for dim in info["shape"]):
            return False
    end = 0
    for begin, stop in sorted(info["data_offsets"] for info in tensors):
        if begin != end or stop < begin:
            return False
        end = stop
    return end == payload_bytes


class SafetensorsPreader:
    """A ``safetensors.safe_open(path, framework="pt")`` handle that reads with ``pread``.

    Copying a ``safe_open`` view to the GPU faults its pages in one at a time;
    ``pread`` fills ordinary host tensors at page-cache speed, or in large reads
    when uncached.
    """

    def __init__(self, path: str):
        import safetensors.torch
        import torch

        self.path, self._mapped, self._mapped_lock = path, None, threading.Lock()
        # One open per shard: a round trip on NFS.
        self._fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            header = read_safetensors_header_bytes(self._fd, path)
            self._header = json.loads(header)
            self._header.pop("__metadata__", None)
            self._data_start = 8 + len(header)
            self._dtypes = dict(
                getattr(safetensors.torch, "_TYPES", {}), F8_E8M0=torch.float8_e8m0fnu
            )
            # A read never allocates more than the file holds: the tensors tile the payload.
            payload_bytes = os.fstat(self._fd).st_size - self._data_start
            if not safetensors_layout_is_valid(self._header, payload_bytes):
                raise ValueError(f"invalid SafeTensors tensor layout in {path}")
            unmapped = None
            for name, info in self._header.items():
                begin, end = info["data_offsets"]
                dtype = self._dtypes.get(info["dtype"])
                if dtype is None:
                    unmapped = name
                    continue
                if end - begin != math.prod(info["shape"]) * dtype.itemsize:
                    raise ValueError(
                        f"{name!r} in {path}: data_offsets span {end - begin} bytes, but "
                        f"its {info['dtype']} shape {info['shape']} needs "
                        f"{math.prod(info['shape']) * dtype.itemsize}"
                    )
            if unmapped is not None:
                # torch has no type for this dtype, for example packed `F4`. `safe_open` reads
                # such a tensor, and rejects a dtype that SafeTensors does not define.
                try:
                    self._mapping()
                except safetensors.SafetensorError as error:
                    raise ValueError(
                        f"{unmapped!r} in {path}: unsupported dtype "
                        f"{self._header[unmapped]['dtype']}"
                    ) from error
        except BaseException:
            self.close()
            raise

    def _mapping(self):
        """The `safe_open` handle of this file. The first call opens the handle."""
        with self._mapped_lock:
            if self._mapped is None:
                import safetensors

                self._mapped = safetensors.safe_open(self.path, framework="pt", device="cpu")
            return self._mapped

    def _is_mapped_only(self, name: str) -> bool:
        """Whether only the `safe_open` handle can read the tensor `name`."""
        return self._header[name]["dtype"] not in self._dtypes

    def keys(self) -> list[str]:
        return sorted(self._header)

    def get_slice(self, name: str):
        if self._is_mapped_only(name):
            return self._mapping().get_slice(name)
        return _PreadSlice(self, name)

    def get_tensor(self, name: str):
        if self._is_mapped_only(name):
            return self._mapping().get_tensor(name)
        return self.get_slice(name)[...]

    def _read(self, offset: int, nbytes: int):
        import torch

        out = torch.empty(nbytes, dtype=torch.uint8)
        buf, offset = memoryview(out.numpy()), offset + self._data_start
        starts = range(0, nbytes, _PREAD_CHUNK_BYTES)
        if len(starts) < 2:
            _pread_into(self._fd, buf, offset)
        else:  # one loader thread would read a large tensor at one thread's speed
            chunk = _PREAD_CHUNK_BYTES
            reads = [
                _pread_pool().submit(_pread_into, self._fd, buf[s : s + chunk], offset + s)
                for s in starts
            ]
            wait(reads)  # none still reads the fd when an error reaches the caller
            for read in reads:
                read.result()
        return out

    def close(self) -> None:
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1
        self._mapped = None

    __del__ = close

    def __enter__(self) -> "SafetensorsPreader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _PreadSlice:
    """The ``PySafeSlice`` interface (``get_shape``, ``get_dtype``, indexing) over ``pread``."""

    __slots__ = ("_reader", "_name", "_info")

    def __init__(self, reader: SafetensorsPreader, name: str):
        self._reader, self._name, self._info = reader, name, reader._header[name]

    def get_shape(self) -> list[int]:
        return list(self._info["shape"])

    def get_dtype(self) -> str:
        return self._info["dtype"]

    def _rows(self, index) -> tuple[int, int] | None:
        """``index`` as a range ``[start, stop)`` of whole rows, or None."""
        shape = self.get_shape()
        index = index if isinstance(index, tuple) else (index,)
        index = index[:-1] if index and index[-1] is Ellipsis else index
        if not index:
            return 0, shape[0] if shape else 1
        if len(index) > len(shape) or not all(isinstance(i, slice) for i in index):
            return None
        bounds = [i.indices(n) for i, n in zip(index, shape)]
        if bounds[0][2] != 1 or any(b != (0, n, 1) for b, n in zip(bounds[1:], shape[1:])):
            return None
        return bounds[0][0], max(bounds[0][:2])

    def __getitem__(self, index):
        rows = self._rows(index)
        if rows is None:
            # A column shard: the mapping copies just the shard's bytes, so the
            # rank never holds the whole tensor in host memory.
            return self._reader._mapping().get_slice(self._name)[index]
        shape = self.get_shape()
        dtype = self._reader._dtypes[self._info["dtype"]]
        row_bytes = math.prod(shape[1:]) * dtype.itemsize
        begin = self._info["data_offsets"][0] + rows[0] * row_bytes
        nbytes = (rows[1] - rows[0]) * row_bytes
        out = self._reader._read(begin, nbytes).view(dtype)
        # nbytes 0 would advise to the end of the file.
        if shape and nbytes and 0 < rows[1] - rows[0] < shape[0]:
            # Only this rank reads these rows (expert or row parallel): drop
            # them, or under a page-cache cap they evict unread read-ahead pages.
            # Only a hint: the rows are already read, so a failure is ignored.
            try:
                os.posix_fadvise(
                    self._reader._fd,
                    self._reader._data_start + begin,
                    nbytes,
                    os.POSIX_FADV_DONTNEED,
                )
            except OSError:
                pass
        return out.reshape(([rows[1] - rows[0]] + shape[1:]) if shape else shape)
