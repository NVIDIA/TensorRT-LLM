# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``BuildPool``: worker processes that build this rank's kernels in parallel.

KernelBuilder's build mode and the autotuner's tune mode run an op's builds on these processes
(:meth:`BuildPool.build`) and go on once they have ended. CuTe DSL compiles in parallel only in
separate processes, so every op's builds run there.

* A build (:class:`Build`) is a module-level function and picklable arguments. Its kernel reaches
  the rank through its compiler's disk cache or, for a CuTe DSL kernel, through the pool's store
  (:func:`process_built` functions and the runners' shared ``kernel_cache`` dicts load it).
* The workers live only inside a pass (:meth:`BuildPool.pass_scope`: the memory-profiling warmup,
  or a rehearsal) and exit when it ends, before the KV cache is sized.
* KernelBuilder sends an op's builds to the pool when the op sets
  ``BuildConfig.use_build_pool_in_warmup`` (in a rehearsal, ``use_build_pool_in_rehearsal``), or
  its compile function sets them in ``process_built``; the autotuner, when the op sets
  ``TuningConfig.use_build_pool_in_warmup`` (in a rehearsal, ``use_build_pool_in_rehearsal``). A
  build starts only while the GPU has room for it; the others build in this process.
* :meth:`BuildPool.submit` queues builds and returns at once; its :class:`BuildBatch` waits for
  them.
* While a pass overlaps other work of the rank (:meth:`BuildPool.overlap_scope`, or
  ``pass_scope(overlapped=True)``: a rehearsal beside the checkpoint load), a build waits for GPU
  memory rather than being left to the caller. The pass's in-process threads
  (:attr:`BuildPool.threads`) take the builds of ops whose compilers run outside the GIL, each on
  a CUDA stream of its own.
* With shared JIT builds (``tensorrt_llm._jit_share``) the ranks split the builds that have a
  :class:`Claim`, and share the store.

``TLLM_KERNEL_BUILDER=0`` starts no worker. ``TLLM_KERNEL_BUILDER_WORKERS`` caps the workers of a
rank (default: its share of the CPUs, up to 8). A worker that does not reply to a build within
``TLLM_KERNEL_BUILDER_BUILD_TIMEOUT_S`` seconds (default 900; 0 waits without a limit) is stopped,
and the build fails.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import dataclasses
import enum
import faulthandler
import functools
import hashlib
import importlib
import inspect
import math
import os
import pickle  # nosec B403 - messages between this process and its own workers
import queue
import shutil
import signal
import struct
import subprocess  # nosec B404 - starts its workers: sys.executable, a fixed argv, no shell
import sys
import tempfile
import threading
import time
import traceback
from typing import IO, Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

__all__ = [
    "Build",
    "BuildBatch",
    "BuildPool",
    "BuildResult",
    "BuildStrategy",
    "Claim",
    "ThreadBuild",
    "process_built",
]

ENABLE_ENV = "TLLM_KERNEL_BUILDER"
_WORKERS_ENV = "TLLM_KERNEL_BUILDER_WORKERS"
# Each worker holds a CUDA context (about a GiB) on the rank's GPU while the pass lasts.
_MAX_DEFAULT_WORKERS = 8
# Set in a worker: the store its CuTe DSL kernels go to, and whether the ranks share it.
STORE_ENV = "TLLM_BUILD_POOL_STORE"
_SHARED_ENV = "TLLM_BUILD_POOL_SHARED"
# A worker's environment drops these: importing TensorRT-LLM initializes MPI, which must not
# join the launcher's job.
_LAUNCHER_ENV_PREFIXES = ("OMPI_", "PMIX_", "PMI_", "SLURM_", "MPI_", "I_MPI_", "HYDRA_")
# How much of a worker's stderr a failure report quotes.
_STDERR_TAIL = 2000
# Seconds a stop waits for idle workers to exit before it kills them.
_STOP_TIMEOUT_S = 60.0
# Seconds between a worker's checks that the rank that started it still runs.
_RANK_POLL_S = 1.0
# Seconds a worker may take to reply to a build (its first includes its imports) before it is
# stopped; 0 waits without a limit.
_REPLY_TIMEOUT_ENV = "TLLM_KERNEL_BUILDER_BUILD_TIMEOUT_S"
_DEFAULT_REPLY_TIMEOUT_S = 900.0
# A build whose pickled request is larger (a runner that holds weights) is built here.
_MAX_MESSAGE_BYTES = 64 << 20
# Ends a failed build's report when the build cost the worker its CUDA context: the worker ends.
_WORKER_ENDS = " (the worker's CUDA context is lost: the worker ends)"
# A worker starts only while the rank's GPU has this much memory free: its CUDA context and
# builds take about a GiB of it, and the rank's own warmup needs the rest.
_MIN_FREE_GPU_BYTES = 8 << 30
# In an overlapped pass, a build that does not fit with no other build running looks at the
# GPU's free memory again after this many seconds, until the pass ends.
_PATIENT_POLL_S = 1.0
# What a worker's CUDA context takes: a worker's first build makes it, and reserves this much
# beside its own need, so that workers starting together do not overcommit the GPU.
_WORKER_CONTEXT_BYTES = 1 << 30
# How often a build waiting for GPU room looks again whether another process claimed it.
_CLAIM_POLL_S = 0.5

# How a build ended (BuildResult.status): a worker built it; it was built before; another rank's
# worker claimed it, and makes it; it failed; no worker took it.
BUILT, PRESENT, CLAIMED, FAILED, REFUSED = "built", "present", "claimed", "failed", "refused"

_CacheInfo = collections.namedtuple("CacheInfo", ["hits", "misses", "maxsize", "currsize"])


class BuildStrategy(enum.Enum):
    """How the processes of a launch split an op's kernel builds (KernelBuilder's
    ``BuildConfig.strategy``; the autotuner's ``DistributedTuningStrategy.INDEPENDENT_SHARED``
    and ``PARALLEL_SHARED`` share builds as ``SHARED`` does).

    * ``PER_RANK``: each process builds every kernel it needs.
    * ``SHARED``: the processes that share their JIT builds (``TLLM_JIT_SHARE_DIR``, or by
      default the launch's directory on each node; see ``tensorrt_llm._jit_share``) split the
      builds: the process that claims a kernel builds it, and the others load it. Without a
      shared directory, as ``PER_RANK``. Only for kernels that the other processes can load
      from where the builder leaves them.
    """

    PER_RANK = "per_rank"
    SHARED = "shared"


class Claim(NamedTuple):
    """The files through which the ranks that split a build learn which of them makes it, and
    when it has ended: ``claim``, which the worker that starts it creates; ``done``, which the
    build leaves (its kernel's object file, or a mark once it returns); ``failed``."""

    claim: str
    done: str
    failed: str

    def take(self) -> bool:
        """Claim the build for this process; False when another process holds the claim. Where
        the directory takes no claims (permissions, quota, I/O errors), this process makes it."""
        from tensorrt_llm import _jit_share

        try:
            return _jit_share._claim(self.claim)
        except OSError:
            return True

    def end(self, error: Optional[str] = None) -> None:
        """Record that the build this process claimed ended: made, or failed with ``error``."""
        if error is not None:
            from tensorrt_llm import _jit_share

            _jit_share._mark_failed(self.failed, error)
        elif not os.path.exists(self.done):
            _touch(self.done)


class Build(NamedTuple):
    """One build for a worker process: ``function`` (``"module:qualname"`` of a module-level
    function), called with ``args``, which must pickle; a function that returns ``False`` found
    what it builds made already, and the build ends ``"present"``. ``family`` names the kind of
    build: the pool admits it by the most GPU memory a build of its kind allocated so far. With
    a ``claim``, the ranks split the build: the worker that starts it first makes it, and a
    build another process has claimed or made takes no worker here."""

    function: str
    args: tuple = ()
    family: Optional[str] = None
    claim: Optional[Claim] = None


class BuildResult(NamedTuple):
    """How a build ended: ``status`` ``"built"``, ``"present"`` (built before), ``"claimed"``
    (another rank's worker makes it), ``"failed"``, or ``"refused"`` (no worker took it: its
    caller builds it); the seconds the worker took; the error of a failed build; the most GPU
    memory the build allocated at once, in bytes."""

    status: str
    seconds: float = 0.0
    error: str = ""
    peak_bytes: int = 0


class _Compiler(NamedTuple):
    """A ``process_built`` function's name for its kernels, its ``"module:qualname"``, whether
    KernelBuilder's build mode and its rehearsal build its kernels on the workers, its kernels
    compiled so far, by arguments, what makes a call's ``(args, kwargs)`` those arguments, and the
    name of its kernels in the store."""

    name: str
    where: str
    use_build_pool_in_warmup: bool
    use_build_pool_in_rehearsal: bool
    memo: Dict[tuple, Any]
    bind: Callable[[tuple, Dict[str, Any]], tuple]
    store_name: str


def process_built(
    name: str, use_build_pool_in_warmup: bool = False, use_build_pool_in_rehearsal: bool = False
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Memoize a CuTe DSL kernel compile function whose kernels worker processes can build.

    Use it in place of ``functools.cache`` on a function that compiles one kernel from hashable,
    picklable arguments and returns the compiled kernel (what ``cute.compile`` returns). Its
    parameters must be positional ones; a call may pass them by keyword or leave defaults out,
    and gets the kernel of the same arguments either way. The function keeps ``cache_info()`` and
    ``cache_clear()``;
    ``KernelBuilder.build_kernels`` compiles several of its kernels at a time. A call loads the
    kernel from the store when a worker built it, and compiles it here otherwise. In a worker, a
    call compiles the kernel and exports it to the store, so that its rank loads it. ``raw`` is
    the undecorated function.

    Args:
        name: Names the function's kernels in the store, with a digest of the file that
            defines the function; unique per compile function.
        use_build_pool_in_warmup: In build mode, ``KernelBuilder.build_kernels`` builds the
            function's kernels on the workers. For compiles long enough to repay a worker.
        use_build_pool_in_rehearsal: In a rehearsal, ``KernelBuilder.build_kernels`` queues the
            function's kernels for the workers, which build them beside the checkpoint load.
    """

    def decorate(raw: Callable[..., Any]) -> Callable[..., Any]:
        memo: Dict[tuple, Any] = {}
        lock = threading.Lock()
        counts = {"hits": 0, "misses": 0}
        signature = inspect.signature(raw)
        positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if any(p.kind not in positional for p in signature.parameters.values()):
            raise TypeError(f"process_built: {raw.__qualname__} must take positional parameters")
        num_params = len(signature.parameters)
        from tensorrt_llm import _jit_share

        # A kernel compiled from another version of the function's file has another name.
        store_name = f"{name}|{_jit_share.source_digest(raw)}"
        # The arguments of the calls that leave defaults out, by the arguments they pass.
        completed: Dict[tuple, tuple] = {}

        def bind(args: tuple, kwargs: Dict[str, Any]) -> tuple:
            """A call's arguments as positional ones with the defaults filled in: one key per
            kernel, however the call passes them."""
            if not kwargs:
                if len(args) == num_params:
                    return args
                full = completed.get(args)
                if full is not None:
                    return full
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if not kwargs:
                completed[args] = bound.args
            return bound.args

        @functools.wraps(raw)
        def compiled(*args, **kwargs):
            args = bind(args, kwargs)
            kernel = memo.get(args)
            if kernel is None:
                with lock:
                    kernel = memo.get(args)
                    if kernel is None:
                        counts["misses"] += 1
                        pool = BuildPool.get()
                        kernel = pool.load(store_name, args)
                        if kernel is None:
                            kernel = raw(*args)
                            pool.store(store_name, args, kernel)
                        memo[args] = kernel
                        return kernel
            counts["hits"] += 1
            return kernel

        def cache_info() -> _CacheInfo:
            return _CacheInfo(counts["hits"], counts["misses"], None, len(memo))

        def cache_clear() -> None:
            with lock:
                memo.clear()
                counts["hits"] = counts["misses"] = 0

        compiled.raw = raw
        compiled.cache_info = cache_info
        compiled.cache_clear = cache_clear
        compiled._compiler = _Compiler(
            name,
            f"{raw.__module__}:{raw.__qualname__}",
            use_build_pool_in_warmup,
            use_build_pool_in_rehearsal,
            memo,
            bind,
            store_name,
        )
        return compiled

    return decorate


class _Paths(NamedTuple):
    symbol: str
    obj: str
    meta: str
    claim: str
    failed: str


class BuildBatch:
    """The builds of one :meth:`BuildPool.submit` call: :meth:`wait` returns their results, in
    order, once every one has ended."""

    def __init__(self, size: int, on_done: Optional[Callable[[int, BuildResult], None]] = None):
        self.results: List[Optional[BuildResult]] = [None] * size
        self._left = size
        self._on_done = on_done
        self._ended = threading.Condition()

    def settle(self, index: int, result: BuildResult) -> None:
        if self._on_done is not None:
            try:
                self._on_done(index, result)
            except Exception as e:  # noqa: BLE001 - the other builds of the batch still end
                logger.warning(f"[BuildPool] a build's callback raised {type(e).__name__}: {e}")
        with self._ended:
            self.results[index] = result
            self._left -= 1
            if not self._left:
                self._ended.notify_all()

    def done(self) -> bool:
        """Whether every build of the batch has ended."""
        with self._ended:
            return not self._left

    def wait(self, timeout: Optional[float] = None) -> Optional[List[BuildResult]]:
        """The results once every build has ended; None when they have not within ``timeout``
        seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._ended:
            while self._left:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._ended.wait(remaining)
        return list(self.results)


@dataclasses.dataclass(eq=False)
class _Task:
    # The pickled (function, args, claim).
    message: bytes
    family: Optional[str]
    batch: BuildBatch
    index: int
    settled: bool = False
    # The build's claim among the ranks, which its worker takes before it builds.
    claim: Optional[Claim] = None


def _gpu_has_room(reserved: int = 0) -> bool:
    """Whether the rank's GPU has room for one more worker: ``_MIN_FREE_GPU_BYTES`` free beside
    ``reserved`` bytes that are not taken yet."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return True
    free, _ = torch.cuda.mem_get_info()
    return free - reserved >= _MIN_FREE_GPU_BYTES


def _current_device() -> Optional[int]:
    """This thread's GPU, or None when this process does not use CUDA."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return torch.cuda.current_device()


def _free_gpu_bytes(device: Optional[int]) -> Optional[int]:
    """The free memory of GPU ``device``, or None for no GPU."""
    if device is None:
        return None
    import torch

    free, _ = torch.cuda.mem_get_info(device)
    return free


def _cached_gpu_bytes(device: Optional[int]) -> int:
    """The memory this process's allocator holds on GPU ``device`` without using it, which a build
    in this process allocates from before it asks the GPU for more."""
    import torch

    if device is None or not torch.cuda.is_initialized():
        return 0
    return max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


class _Admission:
    """The GPU memory a pass's builds may take, in the workers and on the pass's threads alike: a
    build starts only while the GPU's free memory covers it beside the builds running, plus
    ``_MIN_FREE_GPU_BYTES``. A build's need is the bytes it says it takes, or else the most a build
    of its kind took so far in a worker; a kind not measured yet builds one at a time. A build that
    does not fit with no other build running is refused, or, in an overlapped pass, waits for the
    GPU's memory until the pass ends. A build that another process claims or makes while it waits
    ends so, without starting."""

    def __init__(self, owner: "BuildPool", device: Optional[int]):
        self._owner = owner
        self.device = device
        self._memory = threading.Condition()
        self._stopping = False
        # The builds running: their families and the memory they may take.
        self._running: Dict[int, Tuple[Optional[str], int]] = {}

    def admit(
        self,
        key: int,
        family: Optional[str],
        need: Optional[int] = None,
        in_process: bool = False,
        cold: bool = False,
        claim: Optional[Claim] = None,
    ) -> Optional[str]:
        """Wait until the GPU has room for the build ``key`` (``need`` bytes, or its family's
        measured peak), and count it running (None). Instead, ``"refused"`` when it cannot
        start, and ``"claimed"`` or ``"present"`` once another process claims or makes the build
        of ``claim``. ``in_process``: the build allocates from this process's allocator, whose
        cached memory it reuses. ``cold``: the first build of a worker, which also makes the
        worker's CUDA context and reserves room for it."""
        with self._memory:
            while not self._stopping:
                elsewhere = _built_or_claimed(claim)
                if elsewhere is not None:
                    return elsewhere
                free = _free_gpu_bytes(self.device)
                if free is None:
                    return None  # No GPU memory to keep.
                if in_process:
                    free += _cached_gpu_bytes(self.device)
                if need is None:
                    need = self._owner.peak_bytes(family)
                    measured = need is not None
                else:
                    measured = True
                reserve = (need or 0) + (_WORKER_CONTEXT_BYTES if cold else 0)
                if (
                    not measured
                    and family is not None
                    and any(f == family for f, _ in self._running.values())
                ):
                    fits = False  # A kind of build not measured yet builds one at a time.
                else:
                    taken = sum(nbytes for _, nbytes in self._running.values())
                    fits = free - taken - reserve >= _MIN_FREE_GPU_BYTES
                if fits:
                    self._running[key] = (family, reserve)
                    return None
                patient = self._owner.overlapping()
                if not self._running and not patient:
                    return REFUSED
                # Woken when a build ends; a patient build looks at the GPU again, and one with a
                # claim looks whether another process claimed it meanwhile.
                polls = [s for s, on in ((_PATIENT_POLL_S, patient), (_CLAIM_POLL_S, claim)) if on]
                self._memory.wait(min(polls) if polls else None)
                if not measured:
                    need = None  # Measured meanwhile, perhaps.
            return REFUSED

    def release(self, key: int) -> None:
        with self._memory:
            self._running.pop(key, None)
            self._memory.notify_all()

    def reserved_bytes(self) -> int:
        """The memory the builds running reserved, which the GPU's free memory may not show yet."""
        with self._memory:
            return sum(nbytes for _, nbytes in self._running.values())

    def wake(self) -> None:
        """Wake builds waiting for memory (e.g. when an overlapped pass ends its patience)."""
        with self._memory:
            self._memory.notify_all()

    def stop(self) -> None:
        """Refuse the builds waiting for memory, and every build asked for later."""
        with self._memory:
            self._stopping = True
            self._memory.notify_all()


def _default_workers() -> int:
    from .autotuner import _default_parallel_jit_warmup_threads

    return min(_MAX_DEFAULT_WORKERS, _default_parallel_jit_warmup_threads())


def _by_family(counts: Dict[Optional[str], int]) -> str:
    """``" (family n, ...)"`` for a log line, the largest count first; empty for no family."""
    if not counts:
        return ""
    ordered = sorted(counts.items(), key=lambda item: -item[1])
    return " (" + ", ".join(f"{family or 'unnamed'} {n}" for family, n in ordered) + ")"


class BuildPool:
    """This rank's worker processes, and the store they build CuTe DSL kernels into.

    Inside a pass (:meth:`pass_scope`), :meth:`build` runs builds on the workers and returns once
    they have ended; :meth:`load` loads a CuTe DSL kernel a worker built. The workers start with
    the builds, up to ``TLLM_KERNEL_BUILDER_WORKERS`` and while the GPU has room, and stop when
    the outermost pass ends.
    """

    _instance: Optional["BuildPool"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        workers: Optional[int] = None,
        enabled: Optional[bool] = None,
        store: Optional[str] = None,
    ):
        """``store``: the directory to keep CuTe DSL kernels in, of this rank alone; by default
        ``<TLLM_JIT_SHARE_DIR>/cute`` or a temporary one."""
        self.enabled = os.environ.get(ENABLE_ENV, "1") != "0" if enabled is None else enabled
        if workers is None:
            workers = (
                int(os.environ[_WORKERS_ENV]) if _WORKERS_ENV in os.environ else _default_workers()
            )
        self.max_workers = max(1, workers)
        # In a worker: the store of the rank that started it.
        self.in_worker = STORE_ENV in os.environ
        self._store: Optional[str] = os.environ.get(STORE_ENV) if self.in_worker else store
        self._shared = self.in_worker and os.environ.get(_SHARED_ENV) == "1"
        self._store_ready = False
        self._store_lock = threading.Lock()
        self._lock = threading.Lock()
        self._depth = 0
        self._overlapped = 0
        self._pool: Optional[_Pool] = None
        self._admission: Optional[_Admission] = None
        self._lane: Optional[_ThreadLane] = None
        self._counts: collections.Counter = collections.Counter()
        # family -> the builds submitted that have not ended
        self._unsettled: collections.Counter = collections.Counter()
        self._build_s = 0.0
        self._workers_started = 0
        # family -> the most GPU memory a build of it allocated at once in a worker
        self._peak_bytes: Dict[str, int] = {}

    @classmethod
    def get(cls) -> "BuildPool":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # Passes.

    @contextlib.contextmanager
    def overlap_scope(self) -> Iterator[None]:
        """While open, builds that do not fit wait for GPU memory rather than being refused
        (e.g. beside a checkpoint load); leaving the outermost scope wakes waiting builds so
        those that still do not fit are refused."""
        with self._lock:
            self._overlapped += 1
        try:
            yield
        finally:
            with self._lock:
                self._overlapped -= 1
                admission = self._admission if self._overlapped == 0 else None
            if admission is not None:
                admission.wake()

    @contextlib.contextmanager
    def pass_scope(self, overlapped: bool = False) -> Iterator[None]:
        """A build pass: workers take the builds asked for inside it, and stop when the
        outermost pass ends. Once a worker takes a build, the rank's shared kernel caches
        (``tensorrt_llm._jit_share``) keep CuTe DSL kernels in the store the workers build into,
        until the pass ends. ``overlapped``: the pass runs beside other work of the rank, so
        nothing is measured in this process and builds wait for memory (see the module)."""
        from tensorrt_llm import _jit_share

        with self._lock:
            self._depth += 1
        try:
            with self.overlap_scope() if overlapped else contextlib.nullcontext():
                yield
        finally:
            with self._lock:
                self._depth -= 1
                last = self._depth == 0
            if last:
                self.stop()
                if not self.in_worker:
                    _jit_share.set_pool_store(None)

    def accepting(self) -> bool:
        """Whether a worker takes a build asked for now."""
        return self.enabled and not self.in_worker and self._depth > 0

    def shares_store(self) -> bool:
        """Whether the workers build into the store the ranks of the launch share, from which
        every rank loads the CuTe DSL kernels any rank's workers built."""
        return self._existing_store() is not None and self._shared

    def overlapping(self) -> bool:
        """Whether an overlapped pass is open (see :meth:`pass_scope`)."""
        return self._overlapped > 0

    @property
    def threads(self) -> Optional["_ThreadLane"]:
        """The pass's in-process build threads; None outside a pass and with workers off, when
        the caller builds where it is."""
        if not self.accepting():
            return None
        with self._lock:
            if self._lane is None:
                from .autotuner import _default_parallel_jit_warmup_threads

                self._lane = _ThreadLane(
                    self, self._ensure_admission(), _default_parallel_jit_warmup_threads()
                )
            return self._lane

    def takes(self, args: tuple) -> bool:
        """Whether a worker takes a build asked for now with ``args`` (see :meth:`build`)."""
        if not self.accepting():
            return False
        try:
            message = pickle.dumps(args, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError):
            return False
        return len(message) <= _MAX_MESSAGE_BYTES

    def peak_bytes(self, family: Optional[str]) -> Optional[int]:
        """The most GPU memory a build of ``family`` allocated at once in a worker so far, or
        None before one is measured."""
        if family is None:
            return None
        with self._lock:
            return self._peak_bytes.get(family)

    def record_peak(self, family: str, nbytes: int) -> None:
        """Measure a build of ``family`` that allocated ``nbytes`` of GPU memory at once."""
        with self._lock:
            self._record_peak(family, nbytes)

    def _record_peak(self, family: str, nbytes: int) -> None:
        self._peak_bytes[family] = max(nbytes, self._peak_bytes.get(family, 0))

    # Builds.

    def build(
        self,
        builds: Sequence[Build],
        on_done: Optional[Callable[[int, BuildResult], None]] = None,
    ) -> List[BuildResult]:
        """Run ``builds`` on the workers, in parallel, and return their results, in order, once
        every one has ended (:meth:`submit`, then :meth:`BuildBatch.wait`)."""
        return self.submit(builds, on_done).wait()

    def submit(
        self,
        builds: Sequence[Build],
        on_done: Optional[Callable[[int, BuildResult], None]] = None,
    ) -> BuildBatch:
        """Queue ``builds`` on the workers and return at once; the batch waits for them.
        ``on_done(index, result)`` is called as each ends, on a thread of the pool. A build no
        worker takes is ``"refused"``, and its caller builds it: outside a pass, with workers off,
        with arguments that do not pickle or are too large to send, when the store cannot be
        made, and when no worker can start. A build whose claim another process holds is
        ``"claimed"`` and one it made is ``"present"``, without a worker: now, or when the claim
        appears while the build waits for a worker or for GPU room."""
        batch = BuildBatch(len(builds), on_done)
        self._submit_into(batch, list(enumerate(builds)))
        return batch

    def _submit_into(self, batch: BuildBatch, builds: Sequence[Tuple[int, Build]]) -> None:
        """Queue ``builds``, each settling the batch's result at its index."""
        pool = None
        if self.accepting() and builds:
            with self._lock:
                pool = self._ensure_pool()
        for index, build in builds:
            elsewhere = _built_or_claimed(build.claim) if pool is not None else None
            message = self._message(build) if pool is not None and elsewhere is None else None
            task = _Task(message, build.family, batch, index, claim=build.claim)
            with self._lock:
                self._unsettled[build.family] += 1
            if elsewhere is not None:
                self._settle(task, BuildResult(elsewhere))
            elif message is None:
                self._settle(task, BuildResult(REFUSED))
            else:
                pool.put(task)

    def _message(self, build: Build) -> Optional[bytes]:
        try:
            message = pickle.dumps(
                (build.function, build.args, build.claim), protocol=pickle.HIGHEST_PROTOCOL
            )
        except (pickle.PicklingError, TypeError, AttributeError) as e:
            logger.debug(f"[BuildPool] {build.function} is built here: {type(e).__name__}: {e}")
            return None
        if len(message) > _MAX_MESSAGE_BYTES:
            logger.debug(f"[BuildPool] {build.function} is built here: {len(message)} bytes")
            return None
        return message

    def build_kernels(
        self, kernels: Sequence[Tuple[Callable[..., Any], tuple]]
    ) -> List[BuildResult]:
        """Build the kernels of ``(function, args)`` pairs of ``process_built`` functions into the
        store on the workers, and return each one's result once all have ended (see
        :meth:`submit_kernels`)."""
        return self.submit_kernels(kernels).wait()

    def submit_kernels(self, kernels: Sequence[Tuple[Callable[..., Any], tuple]]) -> BuildBatch:
        """Queue the kernels of ``(function, args)`` pairs of ``process_built`` functions for the
        workers to build into the store, and return at once; the batch's results are each
        kernel's, in order: ``"present"`` for a kernel in the store already. With a shared store,
        the ranks split them. The calls ``function(*args)`` then load them."""
        names = [fn._compiler.name for fn, _ in kernels]
        # The pairs whose arguments name the kernel of an earlier pair, by that pair's index: they
        # end with it.
        twins: Dict[int, List[int]] = {}

        def done(index: int, result: BuildResult) -> None:
            if result.status == FAILED:
                error = result.error.splitlines()[0] if result.error else ""
                logger.warning_once(
                    f"[BuildPool] {names[index]}: a kernel a worker did not build is compiled "
                    f"here ({error})",
                    key=("build_pool", names[index], error),
                )
            for twin in twins.pop(index, ()):
                batch.settle(twin, BuildResult(PRESENT) if result.status == BUILT else result)

        batch = BuildBatch(len(kernels), done)
        if not kernels:
            return batch
        if not self.accepting() or self._usable_store() is None:
            for index in range(len(kernels)):
                batch.settle(index, BuildResult(REFUSED))
            return batch
        builds = []
        # The pair that builds each kernel, by the kernel's path in the store.
        first_build: Dict[str, int] = {}
        for index, (fn, args) in enumerate(kernels):
            compiler = fn._compiler
            args = compiler.bind(tuple(args), {})
            _, paths = self._paths(compiler.store_name, args)
            if os.path.exists(paths.obj):
                batch.settle(index, BuildResult(PRESENT))
                continue
            if paths.obj in first_build:
                twins.setdefault(first_build[paths.obj], []).append(index)
                continue
            first_build[paths.obj] = index
            claim = Claim(paths.claim, paths.obj, paths.failed) if self._shared else None
            builds.append(
                (
                    index,
                    Build(
                        f"{__name__}:_build_kernel",
                        (compiler.where, args, paths),
                        compiler.name,
                        claim,
                    ),
                )
            )
        self._submit_into(batch, builds)
        return batch

    def load(self, name: str, args: tuple) -> Any:
        """The kernel of ``name(*args)`` in the store, or None. With a store the ranks share,
        waits for a kernel another rank claimed (at most ``TLLM_JIT_SHARE_WAIT_S`` seconds)."""
        if self._existing_store() is None:
            return None
        from tensorrt_llm import _jit_share

        _, paths = self._paths(name, args)
        if not os.path.exists(paths.obj) and not (
            self._shared
            and os.path.exists(paths.claim)
            and _jit_share._wait(paths.obj, paths.failed)
        ):
            return None
        try:
            return _jit_share._load_kernel(paths.obj, paths.symbol, paths.meta)
        except Exception as e:  # noqa: BLE001 - a kernel that does not load is compiled here
            logger.debug(f"[BuildPool] {name}{args}: loading it failed: {type(e).__name__}: {e}")
            return None

    def store(self, name: str, args: tuple, kernel: Any) -> None:
        """Export a kernel compiled here to the store when another process loads it from there:
        in a worker, for its rank; with a shared store, for the other ranks."""
        if not (self.in_worker or (self._shared and self._store is not None)):
            return
        from tensorrt_llm import _jit_share

        _, paths = self._paths(name, args)
        if os.path.exists(paths.obj):
            return
        try:
            _jit_share._export_kernel(kernel, paths.obj, paths.symbol, paths.meta)
        except Exception as e:  # noqa: BLE001 - the kernel works here; the others compile it
            logger.debug(f"[BuildPool] {name}{args}: exporting it failed: {e}")

    def stop(self) -> None:
        """Stop the workers and the threads, which frees the workers' GPU memory: the builds
        running end, and those still waiting are refused."""
        with self._lock:
            pool, self._pool = self._pool, None
            lane, self._lane = self._lane, None
            admission, self._admission = self._admission, None
        if admission is not None:
            admission.stop()
        if lane is not None:
            lane.stop()
        if pool is not None:
            pool.stop(_STOP_TIMEOUT_S)
        if pool is not None or lane is not None:
            threads = f"; {lane.report()}" if lane is not None else ""
            logger.info(f"[BuildPool] {self.report()}{threads}")

    def join_threads(self) -> Dict[str, int]:
        """Wait for the builds queued on the pass's threads; how many ended each way."""
        with self._lock:
            lane = self._lane
        return lane.join() if lane is not None else {}

    def counts(self) -> Dict[str, int]:
        """How many builds ended each way (:class:`BuildResult`'s statuses)."""
        with self._lock:
            return dict(self._counts)

    def report(self) -> str:
        counts = self.counts()
        with self._lock:
            seconds, started = self._build_s, self._workers_started
        return (
            f"{started} worker processes: {counts.get(BUILT, 0)} builds in {seconds:.1f}s, "
            f"{counts.get(PRESENT, 0)} built before, {counts.get(CLAIMED, 0)} claimed by other "
            f"ranks, {counts.get(FAILED, 0)} failed, {counts.get(REFUSED, 0)} left to the caller"
        )

    def pending(self) -> Dict[Optional[str], int]:
        """The builds submitted that have not ended (queued, or on a worker), by family."""
        with self._lock:
            return {family: n for family, n in self._unsettled.items() if n > 0}

    def progress(self) -> str:
        """For a log line while a caller waits for the pass's builds: how many ended, and those
        that have not, by family, on the workers and on the threads."""
        pending = self.pending()
        with self._lock:
            ended, lane = sum(self._counts.values()), self._lane
        unended = sum(pending.values())
        text = f"worker processes: {ended} builds ended, {unended} pending{_by_family(pending)}"
        if lane is not None:
            lane_text, lane_unended = lane.progress()
            text += f"; {lane_text}"
            unended += lane_unended
        if not unended:
            text += "; no build of this rank is pending: it waits for those other ranks claimed"
        return text

    def _settle(self, task: _Task, result: BuildResult) -> None:
        with self._lock:
            if task.settled:
                return
            task.settled = True
            self._unsettled[task.family] -= 1
            self._counts[result.status] += 1
            if result.status == BUILT:
                self._build_s += result.seconds
                if task.family is not None:
                    self._record_peak(task.family, result.peak_bytes)
        task.batch.settle(task.index, result)

    def _ensure_pool(self) -> Optional["_Pool"]:
        """The pool of this pass, or None when the store cannot be made; called holding
        ``self._lock``."""
        if self._pool is None:
            store = self._usable_store()
            if store is None:
                return None
            from tensorrt_llm import _jit_share

            _jit_share.set_pool_store(store)
            env = {STORE_ENV: store, _SHARED_ENV: "1" if self._shared else "0"}
            self._pool = _Pool(self, self.max_workers, store, env, self._ensure_admission())
        return self._pool

    def _ensure_admission(self) -> "_Admission":
        """The GPU memory admission of this pass; called holding ``self._lock``."""
        if self._admission is None:
            self._admission = _Admission(self, _current_device())
        return self._admission

    def _worker_started(self) -> None:
        with self._lock:
            self._workers_started += 1

    # The store.

    def _existing_store(self) -> Optional[str]:
        """The store, when this process has one: a lookup creates none, except of the store
        the ranks of a launch share."""
        from tensorrt_llm import _jit_share

        if self._store_ready or self.in_worker:
            return self._store
        if _jit_share.enabled():
            return self._usable_store()
        return None

    def _usable_store(self) -> Optional[str]:
        """The store, made if needed; None when it cannot be made, which turns the workers off:
        every kernel then builds in this process."""
        try:
            return self._store_dir()
        except OSError as e:
            self.enabled = False
            logger.warning_once(
                f"[BuildPool] no worker process builds kernels: the store cannot be made: "
                f"{type(e).__name__}: {e}",
                key=("build_pool", "store"),
            )
            return None

    def _store_dir(self) -> str:
        with self._store_lock:
            if not self._store_ready:
                from tensorrt_llm import _jit_share

                store, shared = self._store, self._shared
                if store is None and _jit_share.enabled():
                    shared_store = os.path.join(os.environ[_jit_share.SHARE_DIR_ENV], "cute")
                    try:
                        os.makedirs(shared_store, exist_ok=True)
                        store, shared = shared_store, True
                    except OSError as e:
                        # The workers still build into a store of this rank's own.
                        logger.warning_once(
                            f"[BuildPool] the shared store {shared_store} cannot be made "
                            f"({type(e).__name__}: {e}): this rank's kernels are not shared",
                            key=("build_pool", "shared_store"),
                        )
                if store is None:
                    store = tempfile.mkdtemp(prefix="tllm-build-pool-")
                    atexit.register(shutil.rmtree, store, True)
                os.makedirs(store, exist_ok=True)
                self._store, self._shared, self._store_ready = store, shared, True
            return self._store

    def _paths(self, name: str, args: tuple) -> Tuple[str, _Paths]:
        from tensorrt_llm import _jit_share

        store = self._store_dir()
        text = f"{_jit_share._cute_identity()}|{name}|{args!r}"
        symbol = "p" + hashlib.sha256(text.encode()).hexdigest()[:32]
        base = os.path.join(store, symbol)
        return symbol, _Paths(
            symbol, base + ".o", base + ".json", base + ".claim", base + ".failed"
        )


class _Pool:
    """The workers of one pass, which serve one queue of builds and start as builds come in."""

    def __init__(
        self,
        owner: BuildPool,
        max_workers: int,
        cwd: str,
        extra_env: Dict[str, str],
        admission: _Admission,
    ):
        self.queue: "queue.Queue[Optional[_Task]]" = queue.Queue()
        self._owner = owner
        self._max = max_workers
        self._cwd = cwd
        self._env = {**_worker_env(), **extra_env}
        self._lock = threading.Lock()
        # The workers free for a build, less the builds queued for them: below one, a new build
        # waits for a worker unless one starts.
        self._free = 0
        self._live = 0
        # A worker that does not reply to a build within this many seconds is stopped.
        self._reply_timeout = _reply_timeout()
        self._stopping = False
        self._processes: List[subprocess.Popen] = []
        self._threads: List[threading.Thread] = []
        # Which builds start, by the GPU memory they take beside those running.
        self._admission = admission

    def put(self, task: _Task) -> None:
        """Queue ``task``, starting a worker when none is free and the cap and the GPU's free
        memory allow; with no worker able to take it, refuse it at once."""
        with self._lock:
            if not self._stopping:
                if (
                    self._free <= 0
                    and len(self._processes) < self._max
                    and _gpu_has_room(self._reserved_bytes())
                ):
                    try:
                        self._start_worker()
                    except (OSError, RuntimeError) as e:
                        # The next builds would fail the same way: they wait for the workers
                        # that run.
                        self._max = len(self._processes)
                        logger.warning(
                            f"[BuildPool] a worker process did not start, and no other starts "
                            f"in this pass: {e}"
                        )
                if self._live:
                    self._free -= 1
                    self.queue.put(task)
                    return
        self._owner._settle(task, BuildResult(REFUSED, 0.0, "no worker process is running"))

    def stop(self, timeout: float) -> None:
        with self._lock:
            self._stopping = True
            for _ in self._threads:
                self.queue.put(None)
        self._admission.stop()
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        for process in self._processes:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                _kill_group(process)
                process.wait()

    def _start_worker(self) -> None:
        """Start one worker and the thread that serves it; called holding ``self._lock``."""
        index = len(self._processes)
        fds: List[int] = []
        stderr = None
        try:
            task_read, task_write = os.pipe()
            fds += (task_read, task_write)
            result_read, result_write = os.pipe()
            fds += (result_read, result_write)
            stderr = tempfile.TemporaryFile()
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from tensorrt_llm._torch.build_pool import _worker_main; "
                    f"_worker_main({task_read}, {result_write}, {os.getpid()})",
                ],
                cwd=self._cwd,
                env=self._env,
                pass_fds=(task_read, result_write),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                # The processes a build starts (Ninja, nvcc) join the worker's group, which is
                # stopped as a whole (_kill_group), and which the worker ends itself once this
                # process is gone (_watch_rank).
                start_new_session=True,
            )
        except OSError:
            for fd in fds:
                os.close(fd)
            if stderr is not None:
                stderr.close()
            raise
        os.close(task_read)
        os.close(result_write)
        thread = threading.Thread(
            target=self._serve,
            args=(process, task_write, result_read, stderr),
            name=f"tllm-build-pool-{index}",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            # No thread serves the worker: it is not counted, and it ends here.
            for fd in (task_write, result_read):
                os.close(fd)
            stderr.close()
            _kill_group(process)
            process.wait()
            raise
        self._processes.append(process)
        self._threads.append(thread)
        self._live += 1
        self._free += 1
        self._owner._worker_started()

    def _serve(
        self, process: subprocess.Popen, task_write: int, result_read: int, stderr: IO[bytes]
    ) -> None:
        to_worker = os.fdopen(task_write, "wb")
        from_worker = os.fdopen(result_read, "rb")
        try:
            self._serve_tasks(process, to_worker, from_worker, stderr)
        finally:
            for stream in (to_worker, from_worker, stderr):
                try:
                    stream.close()
                except OSError:
                    pass  # A request the worker never read stays buffered; its pipe is broken.

    def _serve_tasks(
        self,
        process: subprocess.Popen,
        to_worker: IO[bytes],
        from_worker: IO[bytes],
        stderr: IO[bytes],
    ) -> None:
        # The worker makes its CUDA context in its first build, which reserves room for it
        # (see _Admission.admit); once that build ends, the context is in the GPU's free memory.
        cold = True
        ended = False
        while True:
            task = self.queue.get()
            if task is None:
                try:
                    _write(to_worker, pickle.dumps(None))
                except OSError:
                    pass
                break
            try:
                outcome = self._admission.admit(id(task), task.family, cold=cold, claim=task.claim)
                if outcome is not None:
                    error = "the GPU has no room for the build" if outcome == REFUSED else ""
                    self._owner._settle(task, BuildResult(outcome, 0.0, error))
                    with self._lock:
                        self._free += 1
                    continue
                # A worker that stalls (in its imports or a build) keeps its pipes open, so
                # no error or end of file would tell this thread: the watchdog stops it, and
                # the exchange then fails.
                timed_out = threading.Event()
                watchdog = None
                if self._reply_timeout is not None:
                    watchdog = threading.Timer(
                        self._reply_timeout, _stop_worker, (process, timed_out)
                    )
                    watchdog.daemon = True
                    watchdog.start()
                try:
                    _write(to_worker, task.message)
                    reply = _recv(from_worker)
                except (OSError, EOFError, pickle.UnpicklingError) as e:
                    error = (
                        f"the worker process did not reply within {self._reply_timeout:g}s "
                        f"({_REPLY_TIMEOUT_ENV}) and was stopped"
                        if timed_out.is_set()
                        else f"the worker process ended ({e!r}): {_tail(stderr)}"
                    )
                    _kill_group(process)
                    self._owner._settle(task, BuildResult(FAILED, 0.0, error))
                    _abandon_claim(task.claim, process, error)
                    self._admission.release(id(task))
                    ended = True
                    self._ended()
                    break
                finally:
                    if watchdog is not None:
                        watchdog.cancel()
                cold = False
                result = BuildResult(*reply)
                # The result records the memory the build took, before the builds waiting
                # for room look again.
                self._owner._settle(task, result)
                self._admission.release(id(task))
                # A worker the watchdog stopped as it replied takes no other build.
                if timed_out.is_set() or (
                    result.status == FAILED and result.error.endswith(_WORKER_ENDS)
                ):
                    ended = True
                    self._ended()
                    break
                with self._lock:
                    self._free += 1
            except Exception as e:  # noqa: BLE001 - a build left unsettled holds up its pass
                # The worker ends with this thread: leaving closes its pipes.
                error = f"serving the build raised {type(e).__name__}: {e}"
                _kill_group(process)
                self._owner._settle(task, BuildResult(FAILED, 0.0, error))
                _abandon_claim(task.claim, process, error)
                self._admission.release(id(task))
                if not ended:
                    ended = True
                    self._ended()
                break

    def _reserved_bytes(self) -> int:
        """The memory the builds running reserved, which the GPU's free memory may not show yet."""
        return self._admission.reserved_bytes()

    def _ended(self) -> None:
        """A worker ended: with none left, refuse the builds still queued."""
        stranded = []
        with self._lock:
            self._live -= 1
            if self._live:
                return
            while True:
                try:
                    task = self.queue.get_nowait()
                except queue.Empty:
                    break
                if task is not None:
                    stranded.append(task)
            self._free += len(stranded)
        for task in stranded:
            self._owner._settle(task, BuildResult(REFUSED, 0.0, "no worker process is left"))


@dataclasses.dataclass(eq=False)
class ThreadBuild:
    """A build queued on the pass's threads (``BuildPool.threads.submit``). ``status`` says how
    it ended, as a :class:`BuildResult`'s does: ``"refused"`` until a thread takes it."""

    function: Callable[[], Any]
    family: Optional[str]
    need_bytes: int
    claim: Optional[Claim] = None
    status: str = REFUSED


class _ThreadLane:
    """A pass's in-process build threads (:attr:`BuildPool.threads`), for builds whose compilers
    run outside the GIL (nvcc, ninja, Triton) and that do not repay a worker process. A thread
    starts with the builds, up to ``max_threads``; each runs its builds on a CUDA stream of its own
    and synchronizes that stream alone, so that they go on beside the rank's other work. A build
    with positive ``need_bytes`` starts only while the GPU has room for it (the pass's
    :class:`_Admission`); zero-byte builds skip GPU admission. The threads never empty the
    allocator's cache, which synchronizes the device: the pass's end does. A build that raises
    fails alone, and its caller builds it. A build with a :class:`Claim` is made only when no
    other rank claimed it first, as on a worker."""

    def __init__(self, owner: BuildPool, admission: _Admission, max_threads: int):
        self._owner = owner
        self._admission = admission
        self._max = max(1, max_threads)
        self._queue: "queue.Queue[Optional[ThreadBuild]]" = queue.Queue()
        self._cond = threading.Condition()
        self._threads: List[threading.Thread] = []
        self._pending = 0
        # family -> the builds queued that no thread has taken
        self._queued: collections.Counter = collections.Counter()
        # The builds the threads have taken, and when each was taken.
        self._running: Dict[ThreadBuild, float] = {}
        self._stopping = False
        self._counts: collections.Counter = collections.Counter()
        self._seconds = 0.0

    def submit(
        self,
        function: Callable[[], Any],
        family: Optional[str] = None,
        need_bytes: int = 0,
        claim: Optional[Claim] = None,
    ) -> Optional[ThreadBuild]:
        """Queue ``function()``, which allocates at most ``need_bytes`` of GPU memory at once, and
        return the queued build; None when the threads have stopped, and the caller builds it.
        With a ``claim``, it is made only when no other rank claimed it first."""
        with self._cond:
            if self._stopping:
                self._counts[REFUSED] += 1
                return None
            if len(self._threads) < min(self._max, self._pending + 1):
                thread = threading.Thread(
                    target=self._serve,
                    name=f"tllm-build-thread-{len(self._threads)}",
                    daemon=True,
                )
                try:
                    thread.start()
                except RuntimeError as e:
                    # No thread starts (the process is out of threads): the threads running
                    # serve the build, or with none the caller builds it.
                    logger.debug(f"[BuildPool] a build thread did not start: {e}")
                    if not self._threads:
                        self._counts[REFUSED] += 1
                        return None
                else:
                    self._threads.append(thread)
            # Queued under the lock, so that a stop() refuses it or a thread serves it.
            build = ThreadBuild(function, family, need_bytes, claim)
            self._pending += 1
            self._queued[family] += 1
            self._queue.put(build)
        return build

    def join(self) -> Dict[str, int]:
        """Wait until every build queued has ended; how many ended each way."""
        with self._cond:
            while self._pending:
                self._cond.wait()
            return dict(self._counts)

    def counts(self) -> Dict[str, int]:
        with self._cond:
            return dict(self._counts)

    def progress(self) -> Tuple[str, int]:
        """For :meth:`BuildPool.progress`: the builds that ended, those queued and those running
        by family (with how long the longest of each has run), and how many have not ended."""
        now = time.monotonic()
        with self._cond:
            ended, pending = sum(self._counts.values()), self._pending
            queued = {family: n for family, n in self._queued.items() if n > 0}
            running: Dict[Optional[str], List[float]] = collections.defaultdict(list)
            for item, taken in self._running.items():
                running[item.family].append(now - taken)
        text = (
            f"build threads: {ended} builds ended, {sum(queued.values())} queued"
            f"{_by_family(queued)}, {sum(map(len, running.values()))} running"
        )
        if running:
            ordered = sorted(running.items(), key=lambda item: -max(item[1]))
            families = ", ".join(
                f"{family or 'unnamed'} {len(ages)} for up to {max(ages):.0f}s"
                for family, ages in ordered
            )
            text += f" ({families})"
        return text, pending

    def report(self) -> str:
        with self._cond:
            counts, seconds, threads = dict(self._counts), self._seconds, len(self._threads)
        elsewhere = counts.get(PRESENT, 0) + counts.get(CLAIMED, 0)
        return (
            f"{threads} build threads: {counts.get(BUILT, 0)} builds in {seconds:.1f}s, "
            f"{counts.get(FAILED, 0)} failed, "
            + (f"{elsewhere} built by other ranks, " if elsewhere else "")
            + f"{counts.get(REFUSED, 0)} left to the caller"
        )

    def stop(self) -> None:
        """Refuse the builds still queued, and wait for those running to end."""
        stranded = 0
        with self._cond:
            self._stopping = True
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    stranded += 1
                    self._queued[item.family] -= 1
            self._counts[REFUSED] += stranded
            self._pending -= stranded
            for _ in self._threads:
                self._queue.put(None)
            self._cond.notify_all()
        for thread in self._threads:
            thread.join()

    def _serve(self) -> None:
        stream = None
        ready = True
        try:
            if self._admission.device is not None:
                import torch

                torch.cuda.set_device(self._admission.device)
                stream = torch.cuda.Stream()
        except Exception as e:  # noqa: BLE001 - the caller makes this thread's builds
            logger.debug(f"[BuildPool] a build thread has no CUDA stream: {type(e).__name__}: {e}")
            ready = False
        while True:
            item = self._queue.get()
            if item is None:
                return
            with self._cond:
                self._queued[item.family] -= 1
                self._running[item] = time.monotonic()
            status, seconds = REFUSED, 0.0
            try:
                if ready:
                    status, seconds = self._serve_one(item, stream)
            except Exception as e:  # noqa: BLE001 - a build that fails to be served fails alone
                logger.debug(
                    f"[BuildPool] {item.family}: serving a build on a thread raised "
                    f"{type(e).__name__}: {e}"
                )
                status = FAILED
            finally:
                # Every build a thread takes ends here, so that join() returns.
                item.status = status
                with self._cond:
                    self._running.pop(item, None)
                    self._counts[status] += 1
                    self._seconds += seconds
                    self._pending -= 1
                    self._cond.notify_all()

    def _serve_one(self, item: ThreadBuild, stream: Any) -> Tuple[str, float]:
        """Admit and make ``item``; how it ended, and the seconds making it took."""
        key = id(item)
        # Zero-byte builds allocate no GPU memory and skip GPU admission so they neither
        # wait on the free-memory margin nor queue behind worker reservations.
        admitted = item.need_bytes > 0
        if admitted:
            # A build another rank claimed or made takes no thread: it ends so here.
            status = self._admission.admit(
                key, item.family, item.need_bytes, in_process=True, claim=item.claim
            )
        else:
            with self._cond:
                stopping = self._stopping
            status = REFUSED if stopping else _built_or_claimed(item.claim)
        if status is not None:
            return status, 0.0
        t0 = time.perf_counter()
        try:
            status = self._make(item, stream)
        finally:
            if admitted:
                self._admission.release(key)
        return status, time.perf_counter() - t0

    @staticmethod
    def _make(item: ThreadBuild, stream: Any) -> str:
        """Make ``item`` on this thread, unless another rank made it or is making it; how it
        ended, which a claim records for the other ranks."""
        elsewhere = _claim_build(item.claim)
        if elsewhere is not None:
            return elsewhere
        try:
            if stream is None:
                item.function()
            else:
                import torch

                with torch.cuda.stream(stream):
                    item.function()
                stream.synchronize()
        except BaseException as e:  # noqa: BLE001 - a build that fails here fails alone
            _end_claim(item.claim, e)
            logger.debug(
                f"[BuildPool] {item.family}: a build on a thread failed: {type(e).__name__}: {e}"
            )
            return FAILED
        _end_claim(item.claim)
        return BUILT


def _reply_timeout() -> Optional[float]:
    """``TLLM_KERNEL_BUILDER_BUILD_TIMEOUT_S`` in seconds, or None for exactly 0, which waits
    without a limit. Any other value that is not a positive, finite number of seconds keeps the
    default, with a warning: a stalled worker would otherwise hold up the warmup for good."""
    value = os.environ.get(_REPLY_TIMEOUT_ENV)
    if value is None:
        return _DEFAULT_REPLY_TIMEOUT_S
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if seconds == 0:
        return None
    if not (math.isfinite(seconds) and seconds > 0):
        logger.warning_once(
            f"[BuildPool] {_REPLY_TIMEOUT_ENV}={value!r} is neither 0 (no limit) nor a positive "
            f"number of seconds: a worker that does not reply to a build is stopped after "
            f"{_DEFAULT_REPLY_TIMEOUT_S:g}s",
            key=("build_pool", "reply_timeout", value),
        )
        return _DEFAULT_REPLY_TIMEOUT_S
    # A timer thread cannot wait longer.
    return min(seconds, threading.TIMEOUT_MAX)


def _abandon_claim(claim: Optional[Claim], process: subprocess.Popen, reason: str) -> None:
    """Mark failed the claim of a build whose worker ended without settling it, so that the
    ranks waiting for its kernel build it at once rather than at the end of their wait. Only a
    claim this worker made counts: one another rank's worker made stands. The worker runs on
    this node, so reading the claim it wrote cannot block on another client of the directory."""
    if claim is None or os.path.exists(claim.done) or os.path.exists(claim.failed):
        return
    try:
        with open(claim.claim) as f:
            owner = f.read().split()
    except OSError:
        return  # Not claimed: the worker ended before it claimed the build.
    if owner == [os.uname().nodename, str(process.pid)]:
        from tensorrt_llm import _jit_share

        _jit_share._mark_failed(claim.failed, reason)


def _stop_worker(process: subprocess.Popen, timed_out: threading.Event) -> None:
    """Kill a worker that did not reply in time; its pipes then fail the exchange."""
    timed_out.set()
    _kill_group(process)


def _kill_group(process: subprocess.Popen) -> None:
    """Kill a worker and the processes its builds started, which share its process group, so
    that none still writes into a cache a retry of the build uses. Called before the worker is
    reaped: until then its group cannot be another one's."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # The group has no process left.


def _tail(stream: IO[bytes]) -> str:
    try:
        stream.seek(0)
        return stream.read().decode(errors="replace")[-_STDERR_TAIL:].strip()
    except (OSError, ValueError):
        return ""


def _worker_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_LAUNCHER_ENV_PREFIXES)}
    # The worker runs in the store, which holds no modules; its directory stays off sys.path.
    env["PYTHONSAFEPATH"] = "1"
    import torch

    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        visible = [d for d in visible if d]
        env["CUDA_VISIBLE_DEVICES"] = visible[device] if device < len(visible) else str(device)
    return env


def _write(stream: IO[bytes], data: bytes) -> None:
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def _read(stream: IO[bytes]) -> bytes:
    header = stream.read(8)
    if len(header) < 8:
        raise EOFError("the pipe closed")
    (size,) = struct.unpack("<Q", header)
    data = stream.read(size)
    if len(data) < size:
        raise EOFError("the pipe closed")
    return data


def _recv(stream: IO[bytes]) -> Any:
    return pickle.loads(_read(stream))  # nosec B301 - from this process's own worker


def _worker_main(task_read: int, result_write: int, rank: int) -> None:
    """A worker of the process ``rank``: make each build asked for, until asked to stop or the
    rank ends."""
    # A crash leaves its stack in the stderr the rank quotes.
    faulthandler.enable()
    threading.Thread(
        target=_watch_rank, args=(rank,), name="tllm-build-pool-watch", daemon=True
    ).start()
    with os.fdopen(task_read, "rb") as tasks, os.fdopen(result_write, "wb") as results:
        while True:
            try:
                data = _read(tasks)
            except EOFError:
                return
            try:
                message = pickle.loads(data)  # nosec B301 - from this worker's parent
            except Exception as e:  # noqa: BLE001 - a build this process cannot load fails alone
                result = (FAILED, 0.0, f"the worker could not load it: {type(e).__name__}: {e}")
            else:
                if message is None:
                    return
                result = _run(*message)
            ends = result[0] == FAILED and _cuda_context_broken()
            if ends:
                result = (result[0], result[1], result[2] + _WORKER_ENDS, *result[3:])
            try:
                _write(results, pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
            except BrokenPipeError:
                return
            if ends:
                return


def _watch_rank(rank: int) -> None:
    """In a worker process: once the process ``rank`` that started this worker is gone, end the
    worker and the processes its build started. The worker leads a process group of its own,
    which the end of the rank's group does not reach, and it reads its task pipe only between
    builds."""
    while os.getppid() == rank:
        time.sleep(_RANK_POLL_S)
    os.killpg(os.getpid(), signal.SIGKILL)


def _cuda_context_broken() -> bool:
    """Whether a build left this worker's CUDA context with a sticky error (a kernel fault),
    after which every CUDA call fails: the worker then ends, so that the builds queued behind
    it go to the other workers."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return False
    try:
        torch.cuda.synchronize()
    except Exception:  # noqa: BLE001 - any error a synchronize raises is the context's
        return True
    return False


def _resolve(function: str) -> Any:
    module, qualname = function.split(":", 1)
    target: Any = importlib.import_module(module)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


def _touch(path: str) -> None:
    try:
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o644))
    except OSError:
        pass  # The other ranks then wait for the build until their wait runs out.


def _built_or_claimed(claim: Optional[Claim]) -> Optional[str]:
    """For a build queued in the rank: ``"present"`` when another process has made it,
    ``"claimed"`` when another process holds its claim, None otherwise. The process that starts
    the build still takes the claim itself (:func:`_claim_build`)."""
    if claim is None:
        return None
    if os.path.exists(claim.done):
        return PRESENT
    if os.path.exists(claim.claim):
        return CLAIMED
    return None


def _claim_build(claim: Optional[Claim]) -> Optional[str]:
    """None when this process makes the build of ``claim``: it claimed it, or there is no claim;
    else ``"present"`` or ``"claimed"``, for a build another rank made or is making."""
    if claim is None:
        return None
    if os.path.exists(claim.done):
        return PRESENT
    if claim.take():
        return None
    return PRESENT if os.path.exists(claim.done) else CLAIMED


def _end_claim(claim: Optional[Claim], error: Optional[BaseException] = None) -> None:
    """Mark for the other ranks that the build this process claimed ended, or failed with
    ``error``."""
    if claim is not None:
        claim.end(None if error is None else f"{type(error).__name__}: {error}")


def _run(function: str, args: tuple, claim: Optional[Claim]) -> tuple:
    """In a worker process: make one build; with a ``claim``, only when no other rank claimed it
    first."""
    elsewhere = _claim_build(claim)
    if elsewhere is not None:
        return (elsewhere, 0.0, "")
    t0 = time.perf_counter()
    try:
        made = _resolve(function)(*args)
    except Exception as e:  # noqa: BLE001 - reported to the rank, which builds it itself
        _end_claim(claim, e)
        detail = traceback.format_exc()[-_STDERR_TAIL:]
        seconds = time.perf_counter() - t0
        return (FAILED, seconds, f"{type(e).__name__}: {e}\n{detail}", _release_gpu_memory())
    seconds = time.perf_counter() - t0
    peak = _release_gpu_memory()
    _end_claim(claim)
    # False: the function found its kernel built already.
    return (PRESENT if made is False else BUILT, seconds, "", peak)


def _release_gpu_memory() -> int:
    """In a worker process: free the GPU memory the build that just ended allocated, and return
    the most it allocated at once (PyTorch's allocator; 0 for a build that did not use CUDA)."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return 0
    try:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 - a lost CUDA context ends the worker after its report
        return 0
    return int(peak)


def _build_kernel(function: str, args: tuple, paths: _Paths) -> None:
    """In a worker process: compile the kernel of the ``process_built`` function ``function``
    for ``args`` into the store."""
    from tensorrt_llm import _jit_share

    kernel = _resolve(function).raw(*args)
    _jit_share._export_kernel(kernel, paths.obj, paths.symbol, paths.meta)
