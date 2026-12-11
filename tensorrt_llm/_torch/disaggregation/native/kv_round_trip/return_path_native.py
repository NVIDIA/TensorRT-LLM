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
"""Load and wrap the return path native engines.

The engine is the C++ library ``tensorrt_llm/libs/libtensorrt_llm_kv_round_trip_return.so`` (CMake target
``tensorrt_llm_kv_round_trip_return``, source
``cpp/tensorrt_llm/executor/cache_transmission/kv_round_trip_return/returnPathEngine.cpp``) that the wheel ships;
nothing is compiled at run time. A library that is missing, does not load, lacks a symbol or is not the ABI version of
this tree is a start-up refusal (``ReturnPathLoadError``). The host build of the same source (no CUDA, the copies are
memcpy, plus the fault hooks) exists for the CPU tests only, which compile it themselves and register it with
``use_host_library``. Every call goes through ``ctypes.CDLL``, which releases the interpreter lock for the duration of
the call; the engines run their own threads, so a call only enqueues or dequeues work.

No engine call throws across the C boundary: a failed call returns an error code, and the wrappers below raise
``ReturnPathEngineError`` with the engine's last error. An engine whose copy completion cannot be proven, or whose
thread threw, stops (``alive()`` is False from then on).
"""

import contextlib
import ctypes
import ctypes.util
import glob
import os
import threading
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

LIBRARY_NAME = "libtensorrt_llm_kv_round_trip_return.so"
# ``return_path_version()`` of the engine source this Python tree drives.
ABI_VERSION = 5
_PACKAGE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 4)
)
_LOCK = threading.Lock()
_LIBS: Dict[str, ctypes.CDLL] = {}
_host_library: Optional[str] = None

_u64p = ctypes.POINTER(ctypes.c_uint64)
_i32p = ctypes.POINTER(ctypes.c_int32)
_dblp = ctypes.POINTER(ctypes.c_double)

GEN_STATS = (
    "flows",
    "flows_done",
    "bytes",
    "copy_calls",
    "descriptors",
    "submit_s",
    "chunks",
    "answer_only",
    "src_rejects",
    "copy_failures",
    "peers",
    "pending_tokens",
    "copy_busy_s",
    "in_doubt",
    "failed",
    "stream_syncs",
    "peers_dead",
    "peers_released",
    "stale_epoch",
    "dead_peer_drops",
    "late_credits",
    "window_stops",
    "ack_while_pending",
    "exit_pending_left",
    "exit_drained",
)
CTX_STATS = (
    "flows",
    "groups_done",
    "groups_failed",
    "credits",
    "orphans",
    "events_pending",
    "plans",
    "plan_invalid",
    "in_doubt",
    "failed",
    "held_after_failure",
    "gen_sessions",
    "sessions_dropped",
    "stale_epoch",
    "gen_inflight_max",
    "late_plans",
    "gen_gone",
    "exit_live_flows",
    "aborted_plans",
)
# CTX group detail codes (``kDetail*`` of the engine); index 4 is unused.
CTX_DETAILS = ("", "copy_failed", "aborted", "unfenced", "", "plan", "engine")
# Why a peer is dead (``kPeer*``; index 0 and 4 are unused): GEN peer events, and CTX dropped GEN sessions.
PEER_REASONS = ("", "silent", "restart", "session", "", "replaced", "gone")
# GEN peer event kinds (``kPeerEvent*``).
PEER_DEAD = 1
PEER_RELEASED = 2

# Fault hooks of the host test build (``return_path_test_set_fault`` kinds and ``kFault*`` places).
FAULT_RESET = 0
FAULT_FAIL_BATCH_AT = 1
FAULT_FAIL_RECORD = 2
FAULT_FAIL_SYNC = 3
FAULT_QUERY_ERROR = 4
FAULT_HOLD_EVENTS = 5
FAULT_THROW_AT = 6
FAULT_FENCE_IN_DOUBT = 7
FAULT_DROP_MESSAGES = 8
FAULT_HOLD_PLANS = 9
DROP_PING = 1
DROP_PONG = 2
DROP_GEN_GONE = 4
DROP_CTX_GONE = 8
THROW_ABI = 1
THROW_GEN_RUN = 2
THROW_CTX_RUN = 3
COUNTER_BATCH_CALLS = 1
COUNTER_RECORD_CALLS = 2
COUNTER_SYNC_CALLS = 3
COUNTER_FENCES_SENT = 4


class ReturnPathLoadError(RuntimeError):
    """The engine library is missing, does not load, or is not the build this tree drives (start-up refusal)."""


class ReturnPathEngineError(RuntimeError):
    """An engine call failed; the message is the engine's last error."""


def library_path() -> str:
    """The engine library of this package: ``tensorrt_llm/libs/libtensorrt_llm_kv_round_trip_return.so``."""
    return os.path.join(_PACKAGE_DIR, "libs", LIBRARY_NAME)


def use_host_library(path: Optional[str]) -> None:
    """CPU tests only: the host build of the engine that ``load(cuda=False)`` opens (None: none)."""
    global _host_library
    with _LOCK:
        _host_library = None if path is None else os.path.abspath(path)


def zmq_library() -> str:
    """The libzmq the engines dlopen: the system library, else pyzmq's copy."""
    found = ctypes.util.find_library("zmq")
    if found:
        return found
    try:
        import zmq

        libs = sorted(
            glob.glob(
                os.path.join(os.path.dirname(zmq.__file__), os.pardir, "pyzmq.libs", "libzmq*.so*")
            )
        )
        if libs:
            return os.path.abspath(libs[0])
    except ImportError:
        pass
    return "libzmq.so.5"


def _open(path: str, cuda: bool) -> ctypes.CDLL:
    """Open and check one engine library.

    Raises:
        ReturnPathLoadError: the library or libzmq is missing or does not load, a symbol is missing, or the library is
            not the ABI version or build kind (device or host) asked for.
    """
    what = "engine library" if cuda else "host test engine library"
    if not os.path.isfile(path):
        raise ReturnPathLoadError(
            f"TRTLLM_KV_ROUND_TRIP=1 needs the return path {what} {path}, which is missing: install a wheel built with "
            "the tensorrt_llm_kv_round_trip_return target"
        )
    try:
        lib = ctypes.CDLL(path)
        pylib = ctypes.PyDLL(path)
        version_fn, cuda_fn = lib.return_path_version, lib.return_path_with_cuda
    except (OSError, AttributeError) as e:
        raise ReturnPathLoadError(
            f"return path {what} {path} does not load or is not the return path engine: {e}"
        ) from e
    version_fn.restype = cuda_fn.restype = ctypes.c_int
    version_fn.argtypes = cuda_fn.argtypes = []
    version = int(version_fn())
    if version != ABI_VERSION:
        raise ReturnPathLoadError(
            f"return path {what} {path} has ABI version {version}, this tree drives {ABI_VERSION}: install the "
            "library built from the same tree"
        )
    if int(cuda_fn()) != int(bool(cuda)):
        kind = "a device" if cuda else "a host"
        raise ReturnPathLoadError(f"return path {what} {path} is not {kind} build")
    try:
        _declare(lib)
        _declare(pylib)
    except AttributeError as e:
        raise ReturnPathLoadError(f"return path {what} {path} lacks a symbol: {e}") from e
    zmq_path = zmq_library()
    try:
        ctypes.CDLL(zmq_path)
    except OSError as e:
        raise ReturnPathLoadError(f"the return path engines need libzmq ({zmq_path}): {e}") from e
    lib.py = pylib
    return lib


def _declare(lib: ctypes.CDLL) -> None:
    c = ctypes
    sig = {
        "return_path_version": (c.c_int, []),
        "return_path_with_cuda": (c.c_int, []),
        "return_path_last_error": (c.c_int, [c.c_char_p, c.c_size_t]),
        "return_path_gen_create": (
            c.c_void_p,
            [
                c.c_char_p,
                c.c_int,
                c.c_int,
                c.c_int,
                c.c_int,
                c.c_char_p,
                c.c_int,
                c.c_double,
                c.c_double,
                c.c_double,
                c.c_double,
                c.c_double,
            ],
        ),
        "return_path_gen_stop": (c.c_int, [c.c_void_p]),
        "return_path_gen_destroy": (None, [c.c_void_p]),
        "return_path_gen_add_peer": (
            c.c_int,
            [
                c.c_void_p,
                c.c_char_p,
                c.c_char_p,
                c.c_size_t,
                c.c_size_t,
                _u64p,
                _u64p,
                _u64p,
                c.c_uint64,
            ],
        ),
        "return_path_gen_retire_peer": (c.c_int, [c.c_void_p, c.c_int]),
        "return_path_gen_peer_events": (c.c_int, [c.c_void_p, _i32p, _i32p, _i32p, c.c_int]),
        "return_path_gen_set_source_bounds": (c.c_int, [c.c_void_p, c.c_size_t, _u64p, _u64p]),
        "return_path_gen_submit": (
            c.c_int,
            [c.c_void_p, c.c_uint64, c.c_int, c.c_uint64, c.c_char_p, c.c_size_t],
        ),
        "return_path_gen_abort": (c.c_int, [c.c_void_p, c.c_uint64]),
        "return_path_gen_inflight": (c.c_int, [c.c_void_p, c.c_uint64]),
        "return_path_gen_alive": (c.c_int, [c.c_void_p]),
        "return_path_gen_poll": (c.c_int, [c.c_void_p, _u64p, _i32p, _i32p, c.c_int]),
        "return_path_gen_wait": (c.c_int, [c.c_void_p, c.c_int]),
        "return_path_gen_wake": (c.c_int, [c.c_void_p]),
        "return_path_gen_stats": (c.c_int, [c.c_void_p, _dblp, c.c_int]),
        "return_path_gen_samples": (c.c_int, [c.c_void_p, c.c_int, _dblp, c.c_int]),
        "return_path_gen_stream": (c.c_size_t, [c.c_void_p]),
        "return_path_ctx_create": (
            c.c_void_p,
            [c.c_char_p, c.c_char_p, c.c_double, c.c_int, c.c_uint64, c.c_double, c.c_double],
        ),
        "return_path_ctx_stop": (c.c_int, [c.c_void_p]),
        "return_path_ctx_announce_gone": (c.c_int, [c.c_void_p]),
        "return_path_ctx_next_peer_event": (
            c.c_int,
            [c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(c.c_size_t), _i32p, _i32p],
        ),
        "return_path_ctx_destroy": (None, [c.c_void_p]),
        "return_path_ctx_endpoint": (c.c_int, [c.c_void_p, c.c_char_p, c.c_size_t]),
        "return_path_ctx_next_event": (
            c.c_int,
            [
                c.c_void_p,
                c.c_int,
                c.c_char_p,
                c.c_size_t,
                c.POINTER(c.c_size_t),
                c.c_char_p,
                c.c_size_t,
                c.POINTER(c.c_size_t),
            ],
        ),
        "return_path_ctx_plan_async": (
            c.c_int,
            [
                c.c_void_p,
                c.c_char_p,
                c.c_size_t,
                c.c_uint64,
                c.c_uint64,
                c.c_int,
                c.c_int,
                c.c_int,
                c.c_size_t,
                _u64p,
                _u64p,
                _u64p,
            ],
        ),
        "return_path_ctx_answer": (
            c.c_int,
            [c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint64, c.c_uint64, c.c_int, c.c_int],
        ),
        "return_path_ctx_plan_fail": (
            c.c_int,
            [c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint64, c.c_uint64, c.c_int, c.c_int],
        ),
        "return_path_ctx_abort": (c.c_int, [c.c_void_p, c.c_uint64]),
        "return_path_ctx_inflight": (c.c_int, [c.c_void_p, c.c_uint64]),
        "return_path_ctx_alive": (c.c_int, [c.c_void_p]),
        "return_path_ctx_poll": (c.c_int, [c.c_void_p, _u64p, _i32p, _i32p, c.c_int]),
        "return_path_ctx_wake": (c.c_int, [c.c_void_p]),
        "return_path_ctx_stats": (c.c_int, [c.c_void_p, _dblp, c.c_int]),
        "return_path_ctx_samples": (c.c_int, [c.c_void_p, c.c_int, _dblp, c.c_int]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    if hasattr(lib, "return_path_test_set_fault"):  # the host test build only
        lib.return_path_test_set_fault.restype = c.c_int
        lib.return_path_test_set_fault.argtypes = [c.c_int, c.c_int64]
        lib.return_path_test_counter.restype = c.c_int64
        lib.return_path_test_counter.argtypes = [c.c_int]


def set_fault(lib: ctypes.CDLL, kind: int, value: int = 0) -> None:
    """Host test build: set one fault hook (``FAULT_*``); ``FAULT_RESET`` clears every hook and counter."""
    if lib.return_path_test_set_fault(int(kind), int(value)) != 0:
        raise ValueError(f"unknown fault kind {kind}")


def fault_counter(lib: ctypes.CDLL, kind: int) -> int:
    """Host test build: events (calls, fences) counted since the last reset (``COUNTER_*``)."""
    return int(lib.return_path_test_counter(int(kind)))


def load(cuda: bool = True) -> ctypes.CDLL:
    """The engine library twice: ``lib`` (``CDLL``: each call releases the interpreter lock, for the calls that
    wait) and ``lib.py`` (``PyDLL``: the lock stays held, for the short enqueue / dequeue calls, so the calling
    thread, e.g. an executor, never hands the lock to another thread and waits to get it back).

    ``cuda``: the shipped device library (``library_path()``); False: the host test build registered with
    ``use_host_library``.

    Raises:
        ReturnPathLoadError: see ``_open``; for the host build also when none is registered.
    """
    with _LOCK:
        path = library_path() if cuda else _host_library
        if path is None:
            raise ReturnPathLoadError("no host test engine library registered (use_host_library)")
        lib = _LIBS.get(path)
        if lib is None:
            lib = _open(path, cuda)
            _LIBS[path] = lib
        return lib


def _arr(values, dtype=np.uint64) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=dtype))


def _ptr(a: Optional[np.ndarray], typ=_u64p):
    return None if a is None else a.ctypes.data_as(typ)


def _last_error(lib: ctypes.CDLL) -> str:
    buf = ctypes.create_string_buffer(1024)
    lib.return_path_last_error(buf, len(buf))
    return buf.value.decode(errors="replace")


def last_error(lib: ctypes.CDLL) -> str:
    """The engine library's last error message (empty when none)."""
    return _last_error(lib)


def _check(lib: ctypes.CDLL, rc: int, what: str) -> int:
    if rc < 0:
        raise ReturnPathEngineError(f"return path {what}: {_last_error(lib)}")
    return rc


def _ranges(ranges: Sequence[Tuple[int, int, int]]):
    a = _arr([r[0] for r in ranges])
    b = _arr([r[1] for r in ranges])
    c = _arr([r[2] for r in ranges])
    return a, b, c


def _reason(code: int) -> str:
    return PEER_REASONS[code] if 0 <= code < len(PEER_REASONS) and PEER_REASONS[code] else "other"


# How long ``close`` waits for the calls still running on another thread before it frees an engine; an engine
# still in use then stays allocated (freeing it under a running call would crash the process).
_CLOSE_USES_WAIT_S = 5.0


class _EngineHandle:
    """An engine pointer that every call borrows. The C ABI does not check the pointer, so a call on a freed
    engine crashes the process: ``shut`` refuses new calls, and the engine is freed only once ``idle`` saw no
    call still using it."""

    def __init__(self, h: int):
        self._h = h
        self._open = True
        self._uses = 0
        self._cv = threading.Condition()

    @property
    def open(self) -> bool:
        return self._open

    @contextlib.contextmanager
    def use(self, what: Optional[str]) -> Iterator[Optional[int]]:
        """The pointer for one call. Once shut: raises ``ReturnPathEngineError`` naming ``what``, or yields None when
        ``what`` is None (the caller answers from its closed state)."""
        with self._cv:
            if not self._open:
                if what is not None:
                    raise ReturnPathEngineError(f"return path {what}: the engine is closed")
                h = None
            else:
                h = self._h
                self._uses += 1
        try:
            yield h
        finally:
            if h is not None:
                with self._cv:
                    self._uses -= 1
                    if self._uses == 0:
                        self._cv.notify_all()

    def shut(self) -> None:
        with self._cv:
            self._open = False

    def idle(self, timeout_s: float) -> bool:
        """Whether no call uses the pointer any more (waits at most ``timeout_s``)."""
        with self._cv:
            return self._cv.wait_for(lambda: self._uses == 0, timeout_s)


class NativeGen:
    """GEN engine: one native thread, one DEALER per CTX rank, one copy stream.

    ``instance`` / ``rank``: this GEN rank as its heartbeats name it; ``heartbeat_s`` / ``peer_dead_s``: the
    ping period and the silence after which a CTX peer is dead. ``window_s``: no copy of a flow is issued later
    than this after its READY left (W); ``copy_bound_s``: a copy still outstanding this long after its issue
    kills the process (C)."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        device: int,
        ce_batch: int,
        stream_priority: int = 1,
        poll_us: int = 100,
        *,
        instance: str = "",
        rank: int = 0,
        heartbeat_s: float = 1.0,
        peer_dead_s: float = 10.0,
        window_s: float = 4.0,
        copy_bound_s: float = 30.0,
        stop_wait_s: float = 10.0,
    ):
        self._lib = lib
        self._final_stats: Dict[str, float] = {}
        self.drained: Optional[bool] = None  # set by ``close``
        self._h = lib.return_path_gen_create(
            zmq_library().encode(),
            int(device),
            int(ce_batch),
            int(stream_priority),
            int(poll_us),
            instance.encode(),
            int(rank),
            float(heartbeat_s),
            float(peer_dead_s),
            float(window_s),
            float(copy_bound_s),
            float(stop_wait_s),
        )
        if not self._h:
            raise RuntimeError(f"return path GEN engine: {_last_error(lib)}")
        self._handle = _EngineHandle(self._h)
        self._out_r = np.zeros(256, np.uint64)
        self._out_p = np.zeros(256, np.int32)
        self._out_a = np.zeros(256, np.int32)
        self._out_k = np.zeros(256, np.int32)
        self._poll_lock = threading.Lock()

    def add_peer(
        self,
        endpoint: str,
        identity: bytes,
        ranges: Sequence[Tuple[int, int, int]],
        ctx_epoch: int = 0,
    ) -> int:
        """Connect one CTX rank; ``ranges`` import the pools of the CTX process of epoch ``ctx_epoch``."""
        a, b, c = _ranges(ranges)
        with self._handle.use("GEN add_peer") as h:
            rc = self._lib.py.return_path_gen_add_peer(
                h,
                endpoint.encode(),
                identity,
                len(identity),
                len(a),
                _ptr(a),
                _ptr(b),
                _ptr(c),
                int(ctx_epoch) & ((1 << 64) - 1),
            )
        return _check(self._lib, int(rc), "GEN add_peer")

    def retire_peer(self, peer: int) -> None:
        """The peer is dead from now on; a released event follows once nothing of it is in flight."""
        with self._handle.use("GEN retire_peer") as h:
            _check(
                self._lib, self._lib.py.return_path_gen_retire_peer(h, int(peer)), "GEN retire_peer"
            )

    def peer_events(self) -> List[Tuple[int, int, str]]:
        """``(peer, kind, reason)`` since the last call: kind ``PEER_DEAD`` or ``PEER_RELEASED``."""
        out: List[Tuple[int, int, str]] = []
        with self._poll_lock, self._handle.use("GEN peer_events") as h:
            while True:
                n = self._lib.py.return_path_gen_peer_events(
                    h,
                    _ptr(self._out_p, _i32p),
                    _ptr(self._out_a, _i32p),
                    _ptr(self._out_k, _i32p),
                    len(self._out_p),
                )
                _check(self._lib, n, "GEN peer_events")
                out.extend(
                    (int(self._out_p[i]), int(self._out_a[i]), _reason(int(self._out_k[i])))
                    for i in range(n)
                )
                if n < len(self._out_p):
                    return out

    def set_source_bounds(self, ranges: Sequence[Tuple[int, int]]) -> None:
        a = _arr([r[0] for r in ranges])
        b = _arr([r[1] for r in ranges])
        with self._handle.use("GEN set_source_bounds") as h:
            rc = self._lib.py.return_path_gen_set_source_bounds(h, len(a), _ptr(a), _ptr(b))
        _check(self._lib, rc, "GEN set_source_bounds")

    def submit(self, rid: int, peer: int, flow: int, payload: bytes) -> None:
        with self._handle.use("GEN submit") as h:
            rc = self._lib.py.return_path_gen_submit(
                h, int(rid), int(peer), int(flow), payload, len(payload)
            )
        _check(self._lib, rc, "GEN submit")

    def abort(self, rid: int) -> None:
        with self._handle.use("GEN abort") as h:
            _check(self._lib, self._lib.py.return_path_gen_abort(h, int(rid)), "GEN abort")

    def inflight(self, rid: int) -> bool:
        """A failed query answers True (the pages are kept)."""
        with self._handle.use(None) as h:
            return (
                bool(self._lib.py.return_path_gen_inflight(h, int(rid))) if h else not self.drained
            )

    def alive(self) -> bool:
        """False once the engine stopped after a failure (``last_error`` says why)."""
        with self._handle.use(None) as h:
            return bool(self._lib.py.return_path_gen_alive(h)) if h else False

    def wait(self, timeout_ms: int) -> int:
        with self._handle.use("GEN wait") as h:
            n = int(self._lib.return_path_gen_wait(h, int(timeout_ms)))
        return _check(self._lib, n, "GEN wait")

    def wake(self) -> None:
        with self._handle.use(None) as h:
            if h:  # a no-op once closed
                _check(self._lib, self._lib.py.return_path_gen_wake(h), "GEN wake")

    def poll(self) -> List[Tuple[int, int, int]]:
        with self._poll_lock, self._handle.use("GEN poll") as h:
            out: List[Tuple[int, int, int]] = []
            while True:
                n = self._lib.py.return_path_gen_poll(
                    h,
                    _ptr(self._out_r),
                    _ptr(self._out_p, _i32p),
                    _ptr(self._out_a, _i32p),
                    len(self._out_r),
                )
                _check(self._lib, n, "GEN poll")
                out.extend(
                    (int(self._out_r[i]), int(self._out_p[i]), int(self._out_a[i]))
                    for i in range(n)
                )
                if n < len(self._out_r):
                    return out

    def stats(self) -> Dict[str, float]:
        with self._handle.use(None) as h:
            if not h:
                return dict(self._final_stats)
            return self._read_stats(h)

    def _read_stats(self, h: int) -> Dict[str, float]:
        buf = np.zeros(len(GEN_STATS), np.float64)
        n = _check(
            self._lib,
            self._lib.py.return_path_gen_stats(h, _ptr(buf, _dblp), len(buf)),
            "GEN stats",
        )
        return dict(zip(GEN_STATS[:n], buf[:n].tolist()))

    def samples(self, kind: int, max_n: int = 8192) -> np.ndarray:
        buf = np.zeros(max_n, np.float64)
        with self._handle.use("GEN samples") as h:
            n = self._lib.py.return_path_gen_samples(h, int(kind), _ptr(buf, _dblp), max_n)
        return buf[: _check(self._lib, n, "GEN samples")].copy()

    @property
    def stream(self) -> int:
        with self._handle.use("GEN stream") as h:
            return int(self._lib.py.return_path_gen_stream(h))

    def close(self) -> bool:
        """Stop the engine (its exit drain: the pending copies and the copy stream, bounded by ``stop_wait_s``)
        and free it. Returns whether it drained: only then may the imported pools be unmapped. An engine that
        did not drain stays allocated (its watchdog still bounds the process); its stats stay readable.

        A call still running on another thread meanwhile is safe: the engine is freed only once no call uses it
        (it stays allocated when one is still running after ``_CLOSE_USES_WAIT_S``), and a later call raises
        ``ReturnPathEngineError`` (``inflight``, ``alive``, ``stats`` and ``wake`` answer from the closed state)."""
        h = self._h
        if not h:
            return bool(self.drained)
        self._h = None
        drained = int(self._lib.return_path_gen_stop(h)) == 1
        self._final_stats = self._read_stats(h)
        self.drained = drained
        self._handle.shut()
        self._lib.py.return_path_gen_wake(h)  # a call waiting in the engine returns now
        if self._handle.idle(_CLOSE_USES_WAIT_S):
            self._lib.return_path_gen_destroy(h)
        return drained


class NativeCtx:
    """CTX engine: one native thread and one ROUTER, plus a planner thread. It copies nothing (no GPU work):
    the GEN copy engines write the destination pages directly. ``epoch``: this process's epoch (every message
    carries it); ``peer_dead_s``: the silence after which a GEN session is dropped."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        bind_endpoint: str,
        reuse_after_s: float = 120.0,
        poll_us: int = 100,
        *,
        epoch: int = 0,
        peer_dead_s: float = 10.0,
        drain_s: float = 5.0,
    ):
        self._lib = lib
        self._final_stats: Dict[str, float] = {}
        self._h = lib.return_path_ctx_create(
            zmq_library().encode(),
            bind_endpoint.encode(),
            float(reuse_after_s),
            int(poll_us),
            int(epoch) & ((1 << 64) - 1),
            float(peer_dead_s),
            float(drain_s),
        )
        if not self._h:
            raise RuntimeError(f"return path CTX engine: {_last_error(lib)}")
        self._handle = _EngineHandle(self._h)
        buf = ctypes.create_string_buffer(512)
        _check(lib, lib.return_path_ctx_endpoint(self._h, buf, len(buf)), "CTX endpoint")
        self.endpoint = buf.value.decode()
        self._ident = ctypes.create_string_buffer(256)
        self._payload = ctypes.create_string_buffer(4096)
        self._out_r = np.zeros(256, np.uint64)
        self._out_s = np.zeros(256, np.int32)
        self._out_d = np.zeros(256, np.int32)
        self._ev_lock = threading.Lock()
        self._poll_lock = threading.Lock()

    def next_event(self, timeout_ms: int) -> Optional[Tuple[bytes, bytes]]:
        """Waits without the interpreter lock when ``timeout_ms`` > 0; a zero timeout only dequeues."""
        fn = (
            self._lib.return_path_ctx_next_event
            if timeout_ms > 0
            else self._lib.py.return_path_ctx_next_event
        )
        with self._ev_lock, self._handle.use("CTX next_event") as h:
            il = ctypes.c_size_t(0)
            pl = ctypes.c_size_t(0)
            while True:
                rc = fn(
                    h,
                    int(timeout_ms),
                    self._ident,
                    len(self._ident),
                    ctypes.byref(il),
                    self._payload,
                    len(self._payload),
                    ctypes.byref(pl),
                )
                if rc == 1:
                    return self._ident.raw[: il.value], self._payload.raw[: pl.value]
                if rc == 0:
                    return None
                need = -rc
                self._ident = ctypes.create_string_buffer(max(len(self._ident), need))
                self._payload = ctypes.create_string_buffer(max(len(self._payload), need))

    def wake(self) -> None:
        with self._handle.use(None) as h:
            if h:  # a no-op once closed
                _check(self._lib, self._lib.py.return_path_ctx_wake(h), "CTX wake")

    def peer_events(self) -> List[Tuple[str, int, str]]:
        """``(GEN instance, GEN rank, reason)`` of every GEN session dropped since the last call."""
        out: List[Tuple[str, int, str]] = []
        buf = ctypes.create_string_buffer(256)
        n = ctypes.c_size_t(0)
        rank = ctypes.c_int32(0)
        reason = ctypes.c_int32(0)
        with self._handle.use("CTX peer_events") as h:
            while True:
                rc = self._lib.py.return_path_ctx_next_peer_event(
                    h, buf, len(buf), ctypes.byref(n), ctypes.byref(rank), ctypes.byref(reason)
                )
                if rc == 0:
                    return out
                if rc < 0:
                    buf = ctypes.create_string_buffer(-rc)
                    continue
                out.append(
                    (
                        buf.raw[: n.value].decode(errors="replace"),
                        int(rank.value),
                        _reason(reason.value),
                    )
                )

    def plan_async(
        self,
        ident: bytes,
        rid: int,
        flow: int,
        ctx_rank: int,
        expected: int,
        src,
        dst,
        sizes,
        check_dst: bool = False,
    ) -> bool:
        """Hands the fragment pairs to the engine's planner thread (a copy, no plan work here); False when the
        arrays differ in length. The planner merges them into runs contiguous on both sides and refuses a map
        with an empty fragment or overlapping sources (and, with ``check_dst``, overlapping destinations)."""
        s, d, z = _arr(src), _arr(dst), _arr(sizes)
        if not (len(s) == len(d) == len(z)):
            return False
        with self._handle.use("CTX plan_async") as h:
            rc = self._lib.py.return_path_ctx_plan_async(
                h,
                ident,
                len(ident),
                int(rid),
                int(flow),
                int(ctx_rank),
                int(expected),
                int(bool(check_dst)),
                len(s),
                _ptr(s),
                _ptr(d),
                _ptr(z),
            )
        _check(self._lib, rc, "CTX plan_async")
        return True

    def answer(self, ident: bytes, rid: int, flow: int, ctx_rank: int, answer: int) -> None:
        with self._handle.use("CTX answer") as h:
            rc = self._lib.py.return_path_ctx_answer(
                h, ident, len(ident), int(rid), int(flow), int(ctx_rank), int(answer)
            )
        _check(self._lib, rc, "CTX answer")

    def plan_fail(self, ident: bytes, rid: int, flow: int, ctx_rank: int, expected: int) -> None:
        """No plan for this flow: its writer gets DROPPED and the request is reported FAILED (detail ``plan``)
        once its other flows are final, so the destination goes back to the core."""
        with self._handle.use("CTX plan_fail") as h:
            rc = self._lib.py.return_path_ctx_plan_fail(
                h, ident, len(ident), int(rid), int(flow), int(ctx_rank), int(expected)
            )
        _check(self._lib, rc, "CTX plan_fail")

    def abort(self, rid: int) -> None:
        with self._handle.use("CTX abort") as h:
            _check(self._lib, self._lib.py.return_path_ctx_abort(h, int(rid)), "CTX abort")

    def inflight(self, rid: int) -> bool:
        """A failed query answers True (the destination is kept)."""
        with self._handle.use(None) as h:
            return bool(self._lib.py.return_path_ctx_inflight(h, int(rid))) if h else True

    def alive(self) -> bool:
        """False once the engine thread stopped after a thrown error (``last_error`` says why)."""
        with self._handle.use(None) as h:
            return bool(self._lib.py.return_path_ctx_alive(h)) if h else False

    def poll(self) -> List[Tuple[int, int, str]]:
        with self._poll_lock, self._handle.use("CTX poll") as h:
            out: List[Tuple[int, int, str]] = []
            while True:
                n = self._lib.py.return_path_ctx_poll(
                    h,
                    _ptr(self._out_r),
                    _ptr(self._out_s, _i32p),
                    _ptr(self._out_d, _i32p),
                    len(self._out_r),
                )
                _check(self._lib, n, "CTX poll")
                for i in range(n):
                    d = int(self._out_d[i])
                    out.append(
                        (
                            int(self._out_r[i]),
                            int(self._out_s[i]),
                            CTX_DETAILS[d] if d < len(CTX_DETAILS) else "other",
                        )
                    )
                if n < len(self._out_r):
                    return out

    def stats(self) -> Dict[str, float]:
        with self._handle.use(None) as h:
            if not h:
                return dict(self._final_stats)
            return self._read_stats(h)

    def _read_stats(self, h: int) -> Dict[str, float]:
        buf = np.zeros(len(CTX_STATS), np.float64)
        n = _check(
            self._lib,
            self._lib.py.return_path_ctx_stats(h, _ptr(buf, _dblp), len(buf)),
            "CTX stats",
        )
        return dict(zip(CTX_STATS[:n], buf[:n].tolist()))

    def samples(self, kind: int, max_n: int = 8192) -> np.ndarray:
        buf = np.zeros(max_n, np.float64)
        with self._handle.use("CTX samples") as h:
            n = self._lib.py.return_path_ctx_samples(h, int(kind), _ptr(buf, _dblp), max_n)
        return buf[: _check(self._lib, n, "CTX samples")].copy()

    def announce_gone(self) -> None:
        """Tell every GEN session that this process is leaving (``KV_ROUND_TRIP_RETURN_PATH_CTX_GONE``, once)."""
        with self._handle.use(None) as h:
            if h:
                _check(
                    self._lib, self._lib.py.return_path_ctx_announce_gone(h), "CTX announce_gone"
                )

    def close(self) -> None:
        """Stop the engine (its exit drain: GONE, cancel every live flow and wait at most ``drain_s`` for the
        flows with a credit out) and free it; its stats stay readable. The engine is freed only once no call on
        another thread uses it (it stays allocated when one is still running after ``_CLOSE_USES_WAIT_S``); a
        later call raises ``ReturnPathEngineError`` (``inflight``, ``alive``, ``stats``, ``wake`` and ``announce_gone``
        answer from the closed state)."""
        h = self._h
        if not h:
            return
        self._h = None
        self._lib.return_path_ctx_stop(h)
        self._final_stats = self._read_stats(h)
        self._handle.shut()
        self._lib.py.return_path_ctx_wake(h)  # a call waiting in the engine returns now
        if self._handle.idle(_CLOSE_USES_WAIT_S):
            self._lib.return_path_ctx_destroy(h)
