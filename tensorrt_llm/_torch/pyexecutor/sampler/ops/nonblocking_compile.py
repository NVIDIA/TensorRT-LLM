# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""torch.compile for the sampler fusions, with the compile moved off the executor thread.

Each fusion in :mod:`.vanilla` is compiled on its first call for a given input specialization, and
that call happens inside the executor loop. With ``TRTLLM_SAMPLER_NONBLOCKING_COMPILE=1`` such a call
runs the plain Python function instead, and the same specialization is compiled on a worker thread
from clones of the arguments. Later calls use the compiled graph once it is ready.

Calls during CUDA graph capture always use the compiled function directly, as do all calls when the
variable is not set when the module is imported. The decorated functions must be called from eager
code and must give the same results eager and compiled.

The clones held by queued compiles are limited to ``TRTLLM_SAMPLER_NONBLOCKING_COMPILE_MAX_CLONE_MIB``
(512 by default). A call whose clones do not fit next to those already queued runs the plain function
and tries again later. A specialization whose clones alone exceed the limit is compiled on the calling
thread, as plain ``torch.compile`` would do. If cloning runs out of memory, the call runs the plain
function and the next call with that specialization compiles on the calling thread.

Dynamo saves the default CPU and CUDA generator states when it starts tracing and restores them when
it is done. On the worker this rewinds whatever other threads drew from those generators during the
compile. ``TorchSampler`` draws from per-row Philox ``(seed, offset)`` pairs instead, so its tokens do
not depend on them; other code that draws from the default generators while this flag is set can see
the same values twice.
"""

import enum
import functools
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional, TypeVar

import torch

from tensorrt_llm.logger import logger

_F = TypeVar("_F", bound=Callable[..., Any])

ENABLE_ENV = "TRTLLM_SAMPLER_NONBLOCKING_COMPILE"
# sys.setswitchinterval value used while the worker compiles. Tracing holds the GIL for long
# stretches, and at the default 5 ms the executor thread loses up to 5 ms each time it waits for it.
SWITCH_INTERVAL_ENV = "TRTLLM_SAMPLER_NONBLOCKING_COMPILE_SWITCH_INTERVAL_US"
_DEFAULT_SWITCH_INTERVAL_US = 50
CLONE_BUDGET_ENV = "TRTLLM_SAMPLER_NONBLOCKING_COMPILE_MAX_CLONE_MIB"
_DEFAULT_CLONE_BUDGET_MIB = 512

# Set by torch._dynamo.mark_dynamic and friends; copied to the clones so the worker compiles the
# graph the real call would get.
_DYNAMO_MARK_ATTRS = (
    "_dynamo_dynamic_indices",
    "_dynamo_weak_dynamic_indices",
    "_dynamo_static_indices",
    "_dynamo_unbacked_indices",
    "_dynamo_shape_ids",
)

_cuda_available: Optional[bool] = None


def nonblocking_compile_enabled() -> bool:
    """Return True if ``TRTLLM_SAMPLER_NONBLOCKING_COMPILE=1``."""
    return os.environ.get(ENABLE_ENV, "0") == "1"


def _switch_interval_s() -> Optional[float]:
    """Switch interval for the worker in seconds, or None to leave it unchanged."""
    value = os.environ.get(SWITCH_INTERVAL_ENV)
    us = _DEFAULT_SWITCH_INTERVAL_US
    if value is not None:
        try:
            us = int(value)
        except ValueError:
            logger.warning_once(
                f"{SWITCH_INTERVAL_ENV}={value!r} is not an integer, "
                f"using {_DEFAULT_SWITCH_INTERVAL_US}",
                key=SWITCH_INTERVAL_ENV,
            )
    return us * 1e-6 if us > 0 else None


def _clone_budget_bytes() -> int:
    """Most bytes the clones of all queued compiles may hold together."""
    value = os.environ.get(CLONE_BUDGET_ENV)
    mib = _DEFAULT_CLONE_BUDGET_MIB
    if value is not None:
        try:
            mib = max(int(value), 0)
        except ValueError:
            logger.warning_once(
                f"{CLONE_BUDGET_ENV}={value!r} is not an integer, "
                f"using {_DEFAULT_CLONE_BUDGET_MIB}",
                key=CLONE_BUDGET_ENV,
            )
    return mib << 20


_clone_bytes_lock = threading.Lock()
_queued_clone_bytes = 0


def _reserve_clone_bytes(nbytes: int, budget: int) -> bool:
    global _queued_clone_bytes
    with _clone_bytes_lock:
        if _queued_clone_bytes + nbytes > budget:
            return False
        _queued_clone_bytes += nbytes
        return True


def _release_clone_bytes(nbytes: int) -> None:
    global _queued_clone_bytes
    with _clone_bytes_lock:
        _queued_clone_bytes -= nbytes


def _capturing() -> bool:
    global _cuda_available
    if _cuda_available is None:
        _cuda_available = torch.cuda.is_available()
    return _cuda_available and torch.cuda.is_current_stream_capturing()


def _spec(x: Any) -> Hashable:
    """Part of the cache key for one argument, close to what Dynamo guards on."""
    if isinstance(x, torch.Tensor):
        dynamic = getattr(x, "_dynamo_dynamic_indices", None)
        if dynamic:
            shape = list(x.shape)
            for i in dynamic:
                # Dynamo still specializes sizes 0 and 1 of a dynamic dim.
                shape[i] = -1 - min(shape[i], 2)
            shape = tuple(shape)
        else:
            shape = tuple(x.shape)
        # Dynamo guards on the strides of a non-contiguous tensor.
        layout = x.is_contiguous() or tuple(x.stride())
        return (x.dtype, x.device, shape, layout, x.requires_grad, x.is_inference())
    if x is None or isinstance(x, (bool, int, float, str)):
        return (type(x), x)
    return type(x)


def _alias_pattern(values: tuple) -> Optional[tuple]:
    """Which tensor arguments are the same object, or None if none are.

    Each tensor argument maps to the index of the first tensor argument it is identical to.
    Dynamo guards on such repeats.
    """
    ids = [id(v) for v in values if isinstance(v, torch.Tensor)]
    if len(set(ids)) == len(ids):
        return None
    first: dict[int, int] = {}
    return tuple(first.setdefault(i, n) for n, i in enumerate(ids))


def _clone_strided(x: torch.Tensor) -> torch.Tensor:
    """Clone ``x`` with its strides, including those of views with gaps such as ``a[:, 0]``."""
    if x.is_contiguous():
        return x.clone()
    # Expanded dims (stride 0) are cloned at size 1 and expanded again.
    base = x
    for dim in range(x.dim()):
        if x.stride(dim) == 0 and x.size(dim) > 1:
            base = base.narrow(dim, 0, 1)
    clone = torch.empty_strided(base.shape, base.stride(), dtype=x.dtype, device=x.device)
    # With equal strides, elements that share memory in ``clone`` also share it in ``base``.
    clone.copy_(base)
    return clone if base is x else clone.expand(x.shape)


def _clone_nbytes(x: torch.Tensor) -> int:
    """Bytes that ``_clone_strided(x)`` allocates."""
    if x.numel() == 0:
        return 0
    if x.is_contiguous():
        return x.numel() * x.element_size()
    # Expanded dims are cloned at size 1, and a strided clone spans from its first element to its
    # last.
    extent = 1 + sum((size - 1) * stride for size, stride in zip(x.shape, x.stride()) if stride)
    return extent * x.element_size()


def _clone_arg(x: Any) -> Any:
    if not isinstance(x, torch.Tensor):
        return x
    # Cloning a normal tensor under inference mode gives an inference tensor, and the graph
    # compiled for that would not match the real call.
    with torch.inference_mode(x.is_inference()):
        clone = _clone_strided(x)
    for attr in _DYNAMO_MARK_ATTRS:
        value = getattr(x, attr, None)
        if value is not None:
            setattr(clone, attr, value.copy() if isinstance(value, (set, dict, list)) else value)
    return clone


@dataclass
class _CompileJob:
    owner: "_NonBlockingCompiledFunction"
    key: Hashable
    args: tuple
    kwargs: dict
    grad_enabled: bool
    inference_mode: bool
    device: Optional[torch.device]
    inputs_ready: Optional[torch.cuda.Event]
    clone_bytes: int


class _Submission(enum.Enum):
    QUEUED = enum.auto()
    # The clones would not fit next to those of the compiles already queued.
    BUDGET_FULL = enum.auto()
    # The clones alone are larger than the budget.
    OVER_BUDGET = enum.auto()


class _CompileWorker:
    def __init__(self):
        self._queue: "queue.Queue[_CompileJob]" = queue.Queue()
        self._streams: dict[torch.device, torch.cuda.Stream] = {}
        self.thread = threading.Thread(target=self._run, name="trtllm_sampler_compile", daemon=True)
        self.thread.start()

    def submit(self, job: _CompileJob) -> None:
        self._queue.put(job)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            previous_interval = sys.getswitchinterval()
            error: Optional[str] = None
            start = time.perf_counter()
            try:
                interval = _switch_interval_s()
                if interval is not None:
                    sys.setswitchinterval(interval)
                self._compile(job)
            except Exception as e:
                # Reported to the owner; its next call compiles on the caller thread and raises.
                # Only the message is kept: the traceback holds the frames that reference the
                # clones.
                error = f"{type(e).__name__}: {e}"
            finally:
                sys.setswitchinterval(previous_interval)
            owner, key, clone_bytes = job.owner, job.key, job.clone_bytes
            # Free the clones before their bytes go back to the budget.
            del job
            _release_clone_bytes(clone_bytes)
            owner._on_compiled(key, error, time.perf_counter() - start)
            del owner

    def _compile(self, job: _CompileJob) -> None:
        with torch.inference_mode(job.inference_mode), torch.set_grad_enabled(job.grad_enabled):
            if job.device is None:
                job.owner._compiled(*job.args, **job.kwargs)
                return
            stream = self._streams.get(job.device)
            if stream is None:
                stream = torch.cuda.Stream(device=job.device)
                self._streams[job.device] = stream
            try:
                with torch.cuda.stream(stream):
                    stream.wait_event(job.inputs_ready)
                    job.owner._compiled(*job.args, **job.kwargs)
            finally:
                # The clones were allocated on the caller's stream. Their memory must not go back
                # to the allocator while kernels on this stream may still read it, also when the
                # compile raised after launching some.
                stream.synchronize()


_worker: Optional[_CompileWorker] = None
_worker_lock = threading.Lock()


def _get_worker() -> _CompileWorker:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = _CompileWorker()
        return _worker


def _in_worker_thread() -> bool:
    return _worker is not None and threading.current_thread() is _worker.thread


class _NonBlockingCompiledFunction:
    def __init__(self, fn: Callable[..., Any], compiled: Callable[..., Any]):
        functools.update_wrapper(self, fn)
        self._eager = fn
        self._compiled = compiled
        self._enabled = nonblocking_compile_enabled()
        self._lock = threading.Condition()
        self._ready: set[Hashable] = set()
        self._pending: set[Hashable] = set()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._enabled or _capturing() or _in_worker_thread():
            return self._compiled(*args, **kwargs)
        # Keyword arguments in name order, for both the specs and the alias pattern, so that
        # the same call with its keywords in another order gets the same key.
        sorted_kwargs = sorted(kwargs.items())
        key = (
            tuple(map(_spec, args)),
            tuple((k, _spec(v)) for k, v in sorted_kwargs),
            _alias_pattern((*args, *(v for _, v in sorted_kwargs))),
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
        )
        if key in self._ready:
            return self._compiled(*args, **kwargs)
        with self._lock:
            submit = key not in self._pending and key not in self._ready
            if submit:
                self._pending.add(key)
        if not submit:
            return self._eager(*args, **kwargs)
        submission: Optional[_Submission]
        try:
            submission = self._submit(key, args, kwargs)
        except torch.OutOfMemoryError as error:
            logger.warning(
                f"{self.__qualname__}: out of memory while cloning the arguments for a background "
                f"compile ({error}), the next call will compile on the caller thread"
            )
            # Run the plain function below, once the traceback and the partial clones it holds
            # are gone.
            submission = None
        except BaseException:
            # Nothing was queued; let a later call submit this specialization again.
            self._settle(key, ready=False)
            raise
        if submission is None:
            self._settle(key, ready=True)
            return self._eager(*args, **kwargs)
        if submission is _Submission.QUEUED:
            return self._eager(*args, **kwargs)
        if submission is _Submission.BUDGET_FULL:
            self._settle(key, ready=False)
            return self._eager(*args, **kwargs)
        logger.debug(
            f"{self.__qualname__}: the arguments are larger than {CLONE_BUDGET_ENV}, "
            "compiling on the caller thread"
        )
        self._settle(key, ready=True)
        return self._compiled(*args, **kwargs)

    def wait_for_compiles(self, timeout: Optional[float] = None) -> bool:
        """Wait until no compile of this function is queued or running. False on timeout."""
        with self._lock:
            return self._lock.wait_for(lambda: not self._pending, timeout)

    def _settle(self, key: Hashable, ready: bool) -> None:
        """Take ``key`` out of the pending set; ``ready`` sends its later calls to ``_compiled``."""
        with self._lock:
            self._pending.discard(key)
            if ready:
                self._ready.add(key)
            self._lock.notify_all()

    def _submit(self, key: Hashable, args: tuple, kwargs: dict) -> _Submission:
        tensors = {id(t): t for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)}
        clone_bytes = sum(map(_clone_nbytes, tensors.values()))
        budget = _clone_budget_bytes()
        if clone_bytes > budget:
            return _Submission.OVER_BUDGET
        if not _reserve_clone_bytes(clone_bytes, budget):
            return _Submission.BUDGET_FULL
        # A tensor passed more than once gets one clone, so the repeat is kept.
        memo: dict[int, Any] = {}
        clones: tuple = ()
        kwarg_clones: dict[str, Any] = {}
        try:

            def clone(x: Any) -> Any:
                if not isinstance(x, torch.Tensor):
                    return x
                if id(x) not in memo:
                    memo[id(x)] = _clone_arg(x)
                return memo[id(x)]

            clones = tuple(map(clone, args))
            kwarg_clones = {k: clone(v) for k, v in kwargs.items()}
            device = next((t.device for t in tensors.values() if t.is_cuda), None)
            inputs_ready = None
            if device is not None:
                inputs_ready = torch.cuda.Event()
                inputs_ready.record(torch.cuda.current_stream(device))
            logger.debug(
                f"{self.__qualname__}: compiling a new input specialization in the background"
            )
            _get_worker().submit(
                _CompileJob(
                    owner=self,
                    key=key,
                    args=clones,
                    kwargs=kwarg_clones,
                    grad_enabled=torch.is_grad_enabled(),
                    inference_mode=torch.is_inference_mode_enabled(),
                    device=device,
                    inputs_ready=inputs_ready,
                    clone_bytes=clone_bytes,
                )
            )
        except BaseException:
            # Free the clones made so far before their bytes go back to the budget.
            memo.clear()
            del clones, kwarg_clones
            _release_clone_bytes(clone_bytes)
            raise
        return _Submission.QUEUED

    def _on_compiled(self, key: Hashable, error: Optional[str], seconds: float) -> None:
        # Also on failure, so that the next call goes through torch.compile and raises.
        self._settle(key, ready=True)
        if error is None:
            logger.debug(f"{self.__qualname__}: background compile done in {seconds:.2f} s")
        else:
            logger.warning(
                f"{self.__qualname__}: background compile failed after {seconds:.2f} s "
                f"({error}), the next call will compile on the caller thread"
            )


def nonblocking_compile(**compile_kwargs: Any) -> Callable[[_F], _F]:
    """Like ``torch.compile(**compile_kwargs)``, but never compiles on the calling thread.

    Args:
        **compile_kwargs: Passed to ``torch.compile``.

    Returns:
        The decorator. Decorated functions also get ``wait_for_compiles(timeout)``.
    """

    def decorate(fn: _F) -> _F:
        return _NonBlockingCompiledFunction(fn, torch.compile(fn, **compile_kwargs))  # type: ignore[return-value]

    return decorate
