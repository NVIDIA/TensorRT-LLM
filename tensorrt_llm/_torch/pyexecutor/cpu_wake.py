# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wake-ups between CPU processes, chosen by where the waiting process runs.

:class:`WakeTier` names where a waiting process runs relative to the process
that wakes it. Callers choose the tier; each tier has one mechanism:

``NODE``
    Another process on the same node, whether it runs on an SMT sibling, on
    the same socket or on the other socket. :class:`NodeWakeGroup` keeps a
    32-bit value in a futex word of a shared-memory segment. One
    ``FUTEX_WAKE`` system call wakes every parked waiter on the node, and a
    waiter that finds a new value already published returns without a system
    call.
``REMOTE``
    A process on another node. The caller's authenticated channel carries the
    wake-up: a NIQL endpoint, RDMA or TCP, that the waiting thread reads itself
    (``remote_wake.Channel``), or ``ZeroMqQueue``.

:class:`NodeWakeGroup` publishes and waits through ``native`` when its helper
library loads, otherwise through ``python``, chosen once per process
(:func:`node_wake_impl`):

``python``
    Pure Python over ``syscall(SYS_futex)``. Every publish makes one
    ``FUTEX_WAKE`` call, whether or not a process is parked.
``native``
    The functions of ``cpp/tensorrt_llm/thop/nodeWake.cpp``. Waiters count
    themselves in the segment before they park, so a publish with nobody
    parked makes no system call. ``TLLM_NODE_WAKE_LIBRARY`` names the shared
    library that exports them; the default is TensorRT-LLM's
    ``libs/libth_common.so``.

Every process of a group must use the same implementation: the segment
records the creator's, and :meth:`NodeWakeGroup.attach` rejects a mismatch.
"""

import ctypes
import enum
import errno
import functools
import mmap
import os
import platform
import re
import secrets
import stat
import struct
import sys
import time
import types
from pathlib import Path


class WakeTier(enum.Enum):
    """Where a waiting process runs relative to the process that wakes it."""

    NODE = "node"
    REMOTE = "remote"


_FUTEX_WAIT = 0
_FUTEX_WAKE = 1
_SYS_FUTEX = {"x86_64": 202, "aarch64": 98}
# The POSIX shared-memory directory, not a temporary file: a segment name carries a random
# 128-bit suffix, creation uses O_CREAT | O_EXCL | O_NOFOLLOW with mode 0600, and attach
# checks that it is a regular file with this owner, mode 0600, the expected size and nonce.
_SHM_DIR = "/dev/shm"  # nosec B108
_NAME_PATTERN = re.compile(r"trtllm-wake-[0-9a-f]{32}")
_MAGIC = 0x4B575254
# The header's version names the implementation that every process of the group uses.
_VERSIONS = {"python": 1, "native": 2}
_HEADER = struct.Struct("=IIQ")
_VALUE_OFFSET = 16
# The native waiter count has its own 64-byte line, so followers that count
# themselves never write the line of the word the publisher stores.
_WAITERS_OFFSET = 64
_SIZE = 128
# A closed group's word keeps the last published value under this bit, which
# no published value has.
_CLOSED_BIT = 0x80000000
MAX_WAKE_VALUE = 0x7FFFFFFF
_LIBRARY_ENV = "TLLM_NODE_WAKE_LIBRARY"
_DEFAULT_LIBRARY = str(Path(__file__).absolute().parents[2] / "libs" / "libth_common.so")
_NATIVE_SIGNATURES = {
    # name: (restype, argtypes, releases the GIL). A publish never blocks, so
    # it holds the GIL (see _syscall); a park blocks, so it releases it.
    "trtllm_node_wake_publish": (
        ctypes.c_int,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int],
        False,
    ),
    "trtllm_node_wake_park": (
        ctypes.c_int,
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64],
        True,
    ),
    "trtllm_node_wake_counters": (
        ctypes.c_int,
        [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int],
        False,
    ),
}
_NATIVE_COUNTERS = ("publishes", "wake_calls", "wakes_skipped", "parks", "recheck_ready")


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


@functools.cache
def node_wake_impl() -> str:
    """Return this process's implementation: ``native`` when its helper loads, else ``python``."""
    try:
        _native_library()
    except OSError:
        return "python"
    return "native"


def node_wake_supported(impl: str | None = None) -> bool:
    """Return whether this host supports :class:`NodeWakeGroup`.

    Args:
        impl: ``"python"`` or ``"native"``; ``None`` checks this process's
            (:func:`node_wake_impl`). An unknown implementation, or a native
            helper that cannot be loaded, is not supported.
    """
    if not (
        sys.platform == "linux" and platform.machine() in _SYS_FUTEX and os.path.isdir(_SHM_DIR)
    ):
        return False
    try:
        _uses_native(impl)
    except (OSError, ValueError):
        return False
    return True


def _uses_native(impl: str | None) -> bool:
    """Resolve ``impl``; return whether it is the native implementation.

    Raises:
        ValueError: ``impl`` is unknown.
        OSError: The native helper cannot be loaded.
    """
    impl = node_wake_impl() if impl is None else impl
    if impl not in _VERSIONS:
        raise ValueError(f"Unknown node wake implementation: {impl!r}")
    if impl == "native":
        _native_library()
        return True
    return False


@functools.cache
def _syscall(hold_gil: bool = False):
    """Return the C library's ``syscall`` function.

    Args:
        hold_gil: Call it with the GIL held (``ctypes.PyDLL``), for a system
            call that never blocks. A ``ctypes.CDLL`` call releases the GIL and
            takes it back on return, which can wait a whole switch interval
            (``sys.getswitchinterval()``) while another thread of this process
            runs Python. A system call that can block must release the GIL.
    """
    library = ctypes.PyDLL if hold_gil else ctypes.CDLL
    function = library(None, use_errno=True).syscall
    function.restype = ctypes.c_long
    return function


def bind_native(path: str, signatures: dict, prefix: str) -> types.SimpleNamespace:
    """Load ``path``'s functions with their ctypes signatures.

    Args:
        path: The shared library.
        signatures: Each exported name's ``(restype, argtypes, releases_gil)``.
            A function that can sleep goes through ``ctypes.CDLL``, which
            releases the GIL for the call; the others go through
            ``ctypes.PyDLL``, which keeps it (see :func:`_syscall`).
        prefix: Removed from each name to give the attribute that holds it.

    Raises:
        OSError: The library cannot be loaded or does not export a name.
    """
    releasing, holding = ctypes.CDLL(path), ctypes.PyDLL(path)
    functions = {}
    for name, (restype, argtypes, releases) in signatures.items():
        try:
            function = getattr(releasing if releases else holding, name)
        except AttributeError as error:
            raise OSError(errno.ENOENT, f"{path} does not export {name}") from error
        function.restype = restype
        function.argtypes = argtypes
        functions[name.removeprefix(prefix)] = function
    return types.SimpleNamespace(**functions)


def _native_library() -> types.SimpleNamespace:
    """Load the native helper from ``TLLM_NODE_WAKE_LIBRARY`` or TensorRT-LLM's libraries.

    Raises:
        OSError: The library cannot be loaded or does not export the helper.
    """
    return _load_native(os.environ.get(_LIBRARY_ENV) or _DEFAULT_LIBRARY)


@functools.cache
def _load_native(path: str) -> types.SimpleNamespace:
    return bind_native(path, _NATIVE_SIGNATURES, "trtllm_node_wake_")


def _native_counters() -> dict[str, int]:
    """Return this process's counters from the native helper."""
    values = (ctypes.c_uint64 * len(_NATIVE_COUNTERS))()
    count = _native_library().counters(values, len(values))
    return dict(zip(_NATIVE_COUNTERS[:count], values[:count]))


def _futex(address: int, op: int, value: int, timeout: _Timespec | None) -> int:
    """Issue one futex system call; return its result, or ``-errno``.

    A wake never blocks, so it holds the GIL; a wait releases it.
    """
    result = _syscall(hold_gil=op != _FUTEX_WAIT)(
        ctypes.c_long(_SYS_FUTEX[platform.machine()]),
        ctypes.c_void_p(address),
        ctypes.c_int(op),
        ctypes.c_uint(value),
        None if timeout is None else ctypes.byref(timeout),
        None,
        ctypes.c_uint(0),
    )
    return result if result >= 0 else -ctypes.get_errno()


def _back_pages(fd: int, size: int) -> None:
    """Allocate a new segment's pages before it is mapped.

    tmpfs allocates a page at its first write, and a ``/dev/shm`` at its size
    limit answers that write's fault with SIGBUS. Allocated here, a full
    ``/dev/shm`` raises ``OSError`` (``ENOSPC``) instead. Where the file system
    has no ``fallocate``, writing the zeros allocates them.

    Raises:
        OSError: The pages cannot be allocated.
    """
    fallocate = getattr(os, "posix_fallocate", None)
    if fallocate is not None:
        try:
            fallocate(fd, 0, size)
            return
        except OSError as error:
            if error.errno not in (errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)):
                raise
    zeros = bytes(size)
    written = 0
    while written < size:
        count = os.pwrite(fd, zeros[written:], written)
        if count == 0:
            raise OSError(errno.ENOSPC, "the segment's pages could not be written")
        written += count


class NodeWakeGroup:
    """A value that one process publishes and other same-node processes wait on.

    The creator publishes values from 1 to ``MAX_WAKE_VALUE``; attached
    processes wait for the value to change. The group holds the latest value,
    not a queue, so a publisher must not publish again before every waiter has
    seen the previous value. Closing the group keeps that value: a waiter that
    has not seen it yet still gets it, and only then sees the close.

    The value is a 4-byte aligned futex word.
    - **Python implementation:** ``publish`` stores the value whole, then makes
      one ``FUTEX_WAKE`` call, whether or not a process is waiting. The kernel
      orders that store before it looks for waiters, and ``FUTEX_WAIT``
      re-reads the word before it sleeps, so a value published between a
      waiter's read and its sleep makes ``FUTEX_WAIT`` return at once instead
      of being missed.
    - **Native implementation:** a waiter adds itself to a count in the
      segment before it re-reads the word and parks; ``publish`` stores the
      value, then reads the count and makes the wake call only if it is not
      zero. Both sides use sequentially consistent atomics, so either the
      waiter sees the new value or the publisher sees the waiter.

    Create the segment with :meth:`create`, pass :attr:`name` and
    :attr:`nonce` to the other processes over an existing trusted channel,
    :meth:`attach` there, then :meth:`unlink` once every process has attached.
    The segment is a regular file with mode ``0600``; attaching checks its
    owner, mode, size, nonce and implementation.
    """

    def __init__(
        self, name: str, nonce: int, memory: mmap.mmap, creator: bool, native: bool
    ) -> None:
        self._name = name
        self._nonce = nonce
        self._memory = memory
        self._creator = creator
        self._native = native
        self._library = _native_library() if native else None
        self._word = ctypes.c_uint32.from_buffer(memory, _VALUE_OFFSET)
        self._waiters = ctypes.c_uint32.from_buffer(memory, _WAITERS_OFFSET)
        self._address = ctypes.addressof(self._word)
        self._waiters_address = ctypes.addressof(self._waiters)
        self._linked = creator

    @property
    def name(self) -> str:
        """The segment's name, for :meth:`attach`."""
        return self._name

    @property
    def nonce(self) -> int:
        """The random 64-bit value that :meth:`attach` must present."""
        return self._nonce

    @property
    def impl(self) -> str:
        """The implementation every process of this group uses."""
        return "native" if self._native else "python"

    @classmethod
    def create(cls, impl: str | None = None) -> "NodeWakeGroup":
        """Create a new segment with a random name and nonce.

        Args:
            impl: ``"python"`` or ``"native"``; ``None`` uses this
                process's (:func:`node_wake_impl`).

        Raises:
            ValueError: The implementation is unknown.
            OSError: The segment cannot be created, or the native helper cannot
                be loaded.
        """
        native = _uses_native(impl)
        name = f"trtllm-wake-{secrets.token_hex(16)}"
        nonce = secrets.randbits(64)
        path = os.path.join(_SHM_DIR, name)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            os.ftruncate(fd, _SIZE)
            _back_pages(fd, _SIZE)
            memory = mmap.mmap(fd, _SIZE)
        except OSError:
            os.unlink(path)
            raise
        finally:
            os.close(fd)
        _HEADER.pack_into(memory, 0, _MAGIC, _VERSIONS["native" if native else "python"], nonce)
        return cls(name, nonce, memory, creator=True, native=native)

    @classmethod
    def attach(cls, name: str, nonce: int, impl: str | None = None) -> "NodeWakeGroup":
        """Attach to a segment that :meth:`create` made in another process.

        Args:
            name: The creator's :attr:`name`.
            nonce: The creator's :attr:`nonce`.
            impl: ``"python"`` or ``"native"``; ``None`` uses this
                process's (:func:`node_wake_impl`). It must match the creator's.

        Raises:
            ValueError: The name is not a wake-group name, the header or nonce
                does not match, or the creator uses another implementation.
            PermissionError: The segment is not a regular file of this user
                with mode ``0600`` and the expected size.
            OSError: The segment cannot be opened or mapped, or the native
                helper cannot be loaded.
        """
        native = _uses_native(impl)
        if not _NAME_PATTERN.fullmatch(name):
            raise ValueError("Not a node wake group name")
        fd = os.open(os.path.join(_SHM_DIR, name), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size != _SIZE
            ):
                raise PermissionError("Node wake group segment has an unexpected owner or mode")
            memory = mmap.mmap(fd, _SIZE)
        finally:
            os.close(fd)
        magic, version, found_nonce = _HEADER.unpack_from(memory, 0)
        if magic != _MAGIC or found_nonce != nonce or version not in _VERSIONS.values():
            memory.close()
            raise ValueError("Node wake group header or nonce mismatch")
        if version != _VERSIONS["native" if native else "python"]:
            memory.close()
            raise ValueError("Node wake group implementation mismatch")
        return cls(name, nonce, memory, creator=False, native=native)

    def publish(self, value: int) -> None:
        """Publish ``value`` and wake every waiting process.

        Args:
            value: A new value from 1 to ``MAX_WAKE_VALUE``. It must differ
                from the value that waiters last saw.
        """
        if not self._creator:
            raise RuntimeError("Only the creating process publishes")
        if not 0 < value <= MAX_WAKE_VALUE:
            raise ValueError(f"Node wake value must be in [1, {MAX_WAKE_VALUE}]")
        self._publish(value, force=False)

    def wake_word(self) -> tuple[int, int | None]:
        """The words a native call publishes this group's values through, by :meth:`publish`'s rules.

        NIQL's wake group (``niql_wake_group_send``) stores a value in the
        word, then wakes every waiter: with a waiter count, only when that
        count is not zero, as the native implementation does; without one,
        always, as the Python implementation does. The caller checks each
        value as :meth:`check_value` does.

        Returns:
            The value word's address, and the waiter count's address for a
            native group or ``None`` for a Python one.

        Raises:
            RuntimeError: This process did not create the group.
        """
        if not self._creator:
            raise RuntimeError("Only the creating process publishes")
        return self._address, self._waiters_address if self._native else None

    @staticmethod
    def check_value(value: int) -> int:
        """Return ``value`` if :meth:`publish` accepts it.

        Raises:
            ValueError: ``value`` is out of range.
        """
        if not 0 < value <= MAX_WAKE_VALUE:
            raise ValueError(f"Node wake value must be in [1, {MAX_WAKE_VALUE}]")
        return value

    def wait(self, last: int, timeout: float | None = None) -> int:
        """Return the published value once it differs from ``last``.

        Returns at once, without a system call, when the value already
        differs. Otherwise sleeps until a publish or ``timeout`` seconds.

        Args:
            last: The value this process saw last; 0 before the first publish.
            timeout: Seconds to wait, or ``None`` to wait without a limit.

        Raises:
            TimeoutError: Nothing new was published within ``timeout``.
            ConnectionAbortedError: The creator closed the group, and the
                value it published last is ``last``.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            value = self._word.value
            if value != last:
                if value & _CLOSED_BIT:
                    value &= MAX_WAKE_VALUE
                    if value == last:
                        raise ConnectionAbortedError("Node wake group closed")
                return value
            seconds = None
            if deadline is not None:
                seconds = deadline - time.monotonic()
                if seconds <= 0:
                    raise TimeoutError("No node wake within the timeout")
            if self._native:
                result = self._library.park(
                    self._address,
                    self._waiters_address,
                    last,
                    -1 if seconds is None else int(seconds * 1e9),
                )
            else:
                remaining = None
                if seconds is not None:
                    remaining = _Timespec(int(seconds), int((seconds % 1) * 1e9))
                result = _futex(self._address, _FUTEX_WAIT, last, remaining)
            if result < 0 and -result not in (errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT):
                raise OSError(-result, os.strerror(-result))

    def unlink(self) -> None:
        """Remove the segment's name; attached processes keep their mapping.

        A name that something else already removed (a ``/dev/shm`` cleanup) counts
        as removed; any other failure leaves it to remove again.
        """
        if self._linked:
            try:
                os.unlink(os.path.join(_SHM_DIR, self._name))
            except FileNotFoundError:
                pass
            self._linked = False

    def close(self) -> None:
        """Release this process's mapping.

        On the creator this also unlinks the name and closes the group: it
        wakes every waiter, and a wait then returns the last published value
        if it is new to the waiter, or else raises
        :class:`ConnectionAbortedError`. Closing twice is allowed.

        If the name cannot be removed, or the closing wake fails, the group
        still closes and the mapping is still released before the error is
        raised: the removal's, with a failed wake noted on it, else the
        wake's. :meth:`unlink` can try the removal again.
        """
        if self._memory.closed:
            return
        unlink_error: OSError | None = None
        try:
            if self._creator:
                self.unlink()
        except OSError as error:
            unlink_error = error
            raise
        finally:
            try:
                if self._creator:
                    # Only the creator stores the word, so it holds the last published value.
                    self._publish(_CLOSED_BIT | self._word.value, force=True)
            except OSError as wake_error:
                if unlink_error is None:
                    raise
                unlink_error.add_note(f"The closing wake also failed: {wake_error}")
            finally:
                del self._word
                del self._waiters
                self._memory.close()

    def _publish(self, value: int, force: bool) -> None:
        """Store ``value``, then wake the waiters; ``force`` wakes even when none is counted."""
        if self._native:
            result = self._library.publish(self._address, self._waiters_address, value, int(force))
        else:
            self._word.value = value
            result = _futex(self._address, _FUTEX_WAKE, MAX_WAKE_VALUE, None)
        if result < 0:
            raise OSError(-result, os.strerror(-result))
