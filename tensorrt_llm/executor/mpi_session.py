# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc
import builtins
import inspect
import itertools
import math
import os
import socket
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import CancelledError, Future
from concurrent.futures import wait as futures_wait
from contextlib import contextmanager
from functools import partial
from queue import Empty, SimpleQueue
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, TypeVar

import zmq
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor
from typing_extensions import Self

from tensorrt_llm._bootstrap import (_UNIFIED_CACHE_ENV_VARS,
                                     _clear_inherited_flashinfer_ccache)
from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE
from tensorrt_llm.logger import logger

from .. import _utils
from .._utils import global_mpi_rank, mpi_rank
from ..llmapi.utils import logger_debug, print_colored

# Spawn info as MPIPoolExecutor takes it: an MPI.Info, or a mapping of info
# keys to values.
_MpiSpawnInfo = MPI.Info | Mapping[str, str]

if ENABLE_MULTI_DEVICE:
    import mpi4py
    from mpi4py.futures import MPICommExecutor

    from tensorrt_llm._utils import global_mpi_size, mpi_world_size

T = TypeVar("T")

# Environment that MpiPoolSession forwards from the parent to its workers.
_NVCC_ENV_NAMES = (
    "FLASHINFER_NVCC_LAUNCHER",
    "FLASHINFER_EXTRA_CUDAFLAGS",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "NVCC_CCBIN",
)
_FORWARDED_ENV_PREFIXES = ("TRTLLM", "TLLM", "CCACHE_")
_FORWARDED_ENV_NAMES = (
    *_UNIFIED_CACHE_ENV_VARS,
    "FLASHINFER_CUBIN_DIR",
    *_NVCC_ENV_NAMES,
    "MASTER_ADDR",
    "MASTER_PORT",
    # MPI may use an environment snapshot from MPI_Init.
    "CUDA_SCALE_LAUNCH_QUEUES",
    "OVERRIDE_QUANT_ALGO")


def _is_forwarded_env(name: str) -> bool:
    return (name.startswith(_FORWARDED_ENV_PREFIXES)
            or name in _FORWARDED_ENV_NAMES)


# A spawned worker starts from the environment of the MPI runtime that launches
# it, which can be older than the parent's current one: a singleton's DVM is
# forked once, at the process's first spawn, and keeps that environment for
# every later spawn. ``MPIPoolExecutor(env=...)`` can only add variables, so
# drop every inherited forwarded variable before the server applies the
# parent's overlay; the overlay then fully defines them, including variables
# the parent no longer has.
_WORKER_ENV_BOOTSTRAP = f"""
import os

for _name in list(os.environ):
    if (_name.startswith({_FORWARDED_ENV_PREFIXES!r})
            or _name in {_FORWARDED_ENV_NAMES!r}):
        del os.environ[_name]
"""
_WORKER_SERVER_MAIN = """
from mpi4py.futures.server import main

main()
"""

_FLASHINFER_WORKSPACE_ROOT = "~/.cache/tensorrt_llm/flashinfer"
_FLASHINFER_WORKSPACE_ENV = "FLASHINFER_WORKSPACE_BASE"
_FLASHINFER_WORKSPACE_MANAGED_ENV = "TRTLLM_FLASHINFER_WORKSPACE_MANAGED"
_FLASHINFER_WORKER_BOOTSTRAP = """
import fcntl
import os
import sys
import tempfile
from pathlib import Path

from mpi4py import MPI

workspace_lock = None
temporary_workspace = None
rank = "unknown"
# ``MPIPoolExecutor(env=...)`` overlays the inherited environment; omitting a
# variable does not unset it. This bootstrap is selected only when automatic
# isolation is required, so replace any launcher-managed parent workspace.
os.environ.pop("FLASHINFER_WORKSPACE_BASE", None)
try:
    rank = MPI.COMM_WORLD.Get_rank()
    workspace_root = Path(sys.argv[1]).expanduser()
    slot = rank
    slot_stride = MPI.COMM_WORLD.Get_size()
    # Reuse the rank's cache when possible. Concurrent pools with the same
    # rank skip locked slots in world-size strides, keeping every worker apart.
    # Slots intentionally persist for JIT cache reuse, so the workspace root
    # can grow to the high-water mark of concurrent pools.
    while True:
        workspace = workspace_root / f"rank-{slot}"
        workspace.mkdir(parents=True, exist_ok=True)
        workspace_lock = (workspace / ".lock").open("a")
        try:
            fcntl.flock(workspace_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            workspace_lock.close()
            workspace_lock = None
            slot += slot_stride

    os.environ["FLASHINFER_WORKSPACE_BASE"] = str(workspace)
except Exception as error:  # noqa: BLE001
    if workspace_lock is not None:
        try:
            workspace_lock.close()
        except Exception as close_error:  # noqa: BLE001
            print(
                f"[trtllm] rank {rank} could not close a failed FlashInfer "
                f"workspace lock ({close_error})",
                file=sys.stderr,
            )
    workspace_lock = None

    try:
        temporary_workspace = tempfile.TemporaryDirectory(
            prefix=f"trtllm-flashinfer-rank-{rank}-"
        )
    except Exception as temporary_error:  # noqa: BLE001
        raise RuntimeError(
            f"rank {rank} could not create an isolated FlashInfer workspace; "
            f"persistent setup failed with {error} and temporary setup "
            f"failed with {temporary_error}. Configure "
            f"FLASHINFER_WORKSPACE_BASE to a writable process-unique path, "
            f"or set TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0 to disable "
            f"automatic isolation if the shared-workspace risk is acceptable"
        ) from temporary_error
    os.environ["FLASHINFER_WORKSPACE_BASE"] = temporary_workspace.name
    print(
        f"[trtllm] rank {rank} could not use a persistent FlashInfer "
        f"workspace ({error}); using temporary workspace "
        f"{temporary_workspace.name}",
        file=sys.stderr,
    )

os.environ["TRTLLM_FLASHINFER_WORKSPACE_MANAGED"] = "1"

# FLASHINFER_CUBIN_DIR is left unset so FlashInfer keeps downloaded artifacts,
# which include compiler inputs, inside the per-rank workspace. A caller-set
# value is preserved. See docs/source/llm-api/index.md.

from mpi4py.futures.server import main

# Hold the lock for the server's lifetime. The kernel also releases it when a
# worker exits abnormally, so a later launch can safely reuse the cache slot.
try:
    main()
finally:
    if workspace_lock is not None:
        try:
            fcntl.flock(workspace_lock, fcntl.LOCK_UN)
        except OSError as error:
            print(
                f"[trtllm] rank {rank} could not unlock the FlashInfer "
                f"workspace ({error})",
                file=sys.stderr,
            )
        try:
            workspace_lock.close()
        except OSError as error:
            print(
                f"[trtllm] rank {rank} could not close the FlashInfer "
                f"workspace lock ({error})",
                file=sys.stderr,
            )
    if temporary_workspace is not None:
        try:
            temporary_workspace.cleanup()
        except OSError as error:
            print(
                f"[trtllm] rank {rank} could not remove the temporary "
                f"FlashInfer workspace ({error})",
                file=sys.stderr,
            )
"""


def _mpi_pool_worker_options(
    env_overrides: Optional[Mapping[str, str]] = None,
    mpi_info: Optional[_MpiSpawnInfo] = None,
) -> Tuple[Dict[str, str], List[str]]:
    overrides = env_overrides or {}
    env = {
        key: value
        for key, value in os.environ.items() if _is_forwarded_env(key)
    }
    # Drop parent-managed per-worker local cache paths so each spawned MPI
    # worker claims its own slot under TRTLLM_LOCAL_CACHE_DIR while keeping
    # explicit TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR overrides intact.
    from tensorrt_llm._local_cache import strip_managed_env
    strip_managed_env(env)
    workspace_managed = env.get(_FLASHINFER_WORKSPACE_MANAGED_ENV) == "1"
    # Apply explicit worker overrides after removing the parent's generated settings.
    _clear_inherited_flashinfer_ccache(env)
    # Worker bootstrap clears these variables even when Open MPI supplied
    # them explicitly. Restore only hints for the current spawn.
    if mpi_info:
        for key in ("env", "PMIX_ENVAR"):
            for entry in (mpi_info.get(key) or "").split("\n"):
                name, sep, value = entry.partition("=")
                if sep and (name.startswith("CCACHE_")
                            or name in _NVCC_ENV_NAMES):
                    env[name] = value
    env.update(overrides)
    explicit_workspace_override = (_FLASHINFER_WORKSPACE_ENV in overrides)
    workspace_root = _FLASHINFER_WORKSPACE_ROOT
    if cache_root := env.get("TRTLLM_CACHE_DIR"):
        workspace_root = os.path.join(os.path.expanduser(cache_root),
                                      "flashinfer")
        workspace_managed |= env.get(
            _FLASHINFER_WORKSPACE_ENV) == workspace_root
    # Every pool is isolated, a single-worker one included, so concurrent
    # instances on one node never share a FlashInfer workspace.
    isolate_workspace = (
        env.get("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", "1") != "0"
        and (_FLASHINFER_WORKSPACE_ENV not in env or
             (workspace_managed and not explicit_workspace_override)))
    python_args = ["-c", _WORKER_ENV_BOOTSTRAP + _WORKER_SERVER_MAIN]
    if isolate_workspace:
        env.pop(_FLASHINFER_WORKSPACE_ENV, None)
        if cache_root:
            logger.warning_once(
                "TRTLLM_CACHE_DIR keeps FlashInfer isolation enabled; "
                "set TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0 for better "
                "cache reuse at the risk of concurrent writes.",
                key="flashinfer_unified_cache_isolation")
        python_args = [
            "-c", _WORKER_ENV_BOOTSTRAP + _FLASHINFER_WORKER_BOOTSTRAP,
            workspace_root
        ]
    elif explicit_workspace_override:
        # The override is user-owned, including in any further nested pool.
        env.pop(_FLASHINFER_WORKSPACE_MANAGED_ENV, None)
    return env, python_args


def create_mpi_pool_executor(
        max_workers: Optional[int] = None,
        initializer: Optional[Callable[..., object]] = None,
        initargs: Iterable[object] = (),
        *,
        env: Optional[Mapping[str, str]] = None,
        mpi_info: Optional[_MpiSpawnInfo] = None,
        path: Iterable[str] = (),
) -> MPIPoolExecutor:
    """Create an MPIPoolExecutor with MpiPoolSession worker options.

    Args:
        max_workers: Maximum number of MPI workers to spawn. ``None`` uses
            mpi4py's default.
        initializer: Optional callable that runs at worker startup.
        initargs: Positional arguments passed to ``initializer``.
        env: Extra environment variables applied over forwarded ``TRTLLM*``,
            ``TLLM*``, ``CCACHE_*``, and unified-cache parent variables and
            over ``mpi_info`` hints. Passing ``FLASHINFER_WORKSPACE_BASE``
            keeps a caller-owned workspace and disables per-rank isolation.
            Setting ``TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0`` also disables
            isolation.
        mpi_info: MPI spawn info as an ``MPI.Info`` or string mapping.
            ``None`` uses mpi4py's default.
        path: Extra ``sys.path`` entries prepended in each worker.

    Returns:
        An ``MPIPoolExecutor`` configured with the resolved worker environment
        and managed bootstrap ``python_args``.
    """
    worker_env, python_args = _mpi_pool_worker_options(env, mpi_info)
    executor = MPIPoolExecutor
    if _spawn_backend() is not None:
        executor = _OwnedPoolExecutor
    return executor(max_workers=max_workers,
                    initializer=initializer,
                    initargs=initargs,
                    env=worker_env,
                    python_args=python_args,
                    mpi_info=mpi_info,
                    path=path)


class MPINodeState:
    """MPINodeState acts as a central global state shares between tasks on MPI node.

    An example:
        def task():
            if MPINodeState.state is None:
                MPINodeState.state = 0
            MPINodeState.state += 1
            return MPINodeState.state

        n_workers = 4
        with MPIPoolExecutor(max_workers=n_workers) as executor:
            for i in range(2):
                futures = [executor.submit(task) for i in range(n_workers)]

        This should produce the following output:
        - [1, 1, 1, 1]
        - [2, 2, 2, 2]
    """

    state = None
    # Global MPICommExecutor instance to be reused across multiple MpiCommSession instances
    # This is necessary because MPICommExecutor can only be created once per MPI process
    _global_comm_executor = None
    _global_mpi_pool = None
    _global_rank0_dispatcher = None

    @staticmethod
    def is_initialized() -> bool:
        return MPINodeState.state is not None


def external_mpi_comm_available(model_world_size: int) -> bool:
    """Check if the current process is launched by mpirun and does not use MPIPoolExecutor to spawn processes.
    e.g. mpirun -np 4 python script.py
    """
    if ENABLE_MULTI_DEVICE:
        return (get_mpi_world_size() == model_world_size
                and model_world_size > 1) or (global_mpi_size()
                                              > get_mpi_world_size())
    else:
        return False


def need_spawn_mpi_workers(model_world_size: int) -> bool:
    """Check if the current process needs to spawn MPI workers."""
    if ENABLE_MULTI_DEVICE:
        return get_mpi_world_size() == 1 and model_world_size > 1
    else:
        return False


def set_mpi_session_cpp(comm):
    if ENABLE_MULTI_DEVICE:
        comm_fortran = comm.py2f()
        from tensorrt_llm.bindings import MpiComm
        MpiComm.set_raw_mpi_session_by_fortran_handle(comm_fortran)


def validate_session_world_size(mpi_session, model_world_size: int) -> None:
    """Fail loudly when an external session cannot serve ``model_world_size``.

    ``submit()`` launches one worker task per pool worker, so an externally
    provided session must match the model's world size exactly; otherwise the
    wrong number of executors would start.
    """
    external_workers = getattr(mpi_session, "n_workers", None)
    if external_workers is not None and external_workers != model_world_size:
        raise ValueError(
            f"External MPI session has {external_workers} workers but "
            f"the model needs world_size={model_world_size}.")


_PRE_DISPATCH = object()


def _builtin_submit(session: "MpiSession") -> bool:
    submit = getattr(session, "submit", None)
    return (getattr(submit, "__self__", None) is session
            and getattr(submit, "__func__", None) in _BUILTIN_SUBMITS)


def supports_rank_futures(session: "MpiSession") -> bool:
    """Custom sessions must guarantee a distinct completion future per rank."""
    if _builtin_submit(session):
        return not isinstance(session, RemoteMpiCommSessionClient)
    return getattr(session, "supports_rank_futures", False) is True


def is_pre_dispatch_failure(error: BaseException,
                            session: "MpiSession | None" = None) -> bool:
    """Only the outer built-in submit can certify that no rank started."""
    marker = vars(error).get("_mpi_pre_dispatch")
    return (isinstance(marker, tuple) and len(marker) == 2
            and marker[0] is _PRE_DISPATCH
            and (session is None
                 or marker[1] == id(session) and _builtin_submit(session)))


@contextmanager
def _pre_dispatch(session: "MpiSession") -> Iterator[None]:
    """Preserve the original exception, including serialization errors."""
    try:
        yield
    except BaseException as error:
        vars(error)["_mpi_pre_dispatch"] = (_PRE_DISPATCH, id(session))
        raise


class _Admission:
    """Serialize enqueue and teardown without holding a mutex across MPI."""

    def __init__(self) -> None:
        self._mutex = threading.RLock()
        self.condition = threading.Condition(self._mutex)
        self.owner: object | None = None

    def wake(self) -> None:
        with self._mutex:
            self.condition.notify_all()

    def _release(self, token: object) -> None:
        with self._mutex:
            if self.owner is token:
                self.owner = None
            if self.owner is None:
                self.condition.notify_all()

    @contextmanager
    def claim(self, stop: Callable[[], bool] | None = None) -> Iterator[bool]:
        token = object()
        try:
            with self._mutex:
                while self.owner is not None:
                    if stop is not None and stop():
                        break
                    self.condition.wait()
                if self.owner is None:
                    self.owner = token
            yield self.owner is token
        finally:
            try:
                self._release(token)
            except BaseException:
                # An interrupt can precede either release or notification.
                self._release(token)
                raise


@contextmanager
def _submit_guard(session: "MpiSession", gate: _Admission) -> Iterator[None]:
    admitted = False
    try:
        with gate.claim(session._is_abandoned) as claimed:
            if not claimed:
                raise RuntimeError(
                    f"{type(session).__name__} is already shut down")
            admitted = True
            yield
    except BaseException as error:
        if not admitted:
            vars(error)["_mpi_pre_dispatch"] = (_PRE_DISPATCH, id(session))
        raise


def _manager(session: "MpiSession") -> threading.Thread | None:
    pool = getattr(session, "mpi_pool", None)
    return (getattr(getattr(pool, "_pool", None), "thread", None)
            or getattr(session, "_shutdown_pool_thread", None))


def check_completion_thread(session: "MpiSession") -> None:
    """Reject waits that would block the thread responsible for completion."""
    current = threading.current_thread()
    if current is _manager(session):
        raise RuntimeError(
            "Cannot wait for MPI shutdown on the pool manager thread")
    dispatcher = (getattr(session, "_rank0_dispatcher", None)
                  or getattr(session, "_shutdown_dispatcher", None))
    executor = getattr(dispatcher, "executor", None)
    if (current is getattr(executor, "_thread", None)
            or current is getattr(dispatcher, "drainer", None)):
        raise RuntimeError(
            "Cannot wait for MPI shutdown on the rank-zero dispatcher thread")


def check_batch_error(session: "MpiSession | None",
                      futures: Iterable[Future]) -> BaseException | None:
    """Check only this caller's batch. A local rank zero can outlive its peers."""
    if isinstance(session, RemoteMpiCommSessionClient):
        return session.peek_worker_error()
    check = getattr(session, "check_worker_error", None)
    if check is None:
        return None
    if getattr(check, "__func__", None) in (MpiCommSession.check_worker_error,
                                            MpiPoolSession.check_worker_error):
        return check(futures)
    batch = tuple(futures) if iter(futures) is futures else futures
    try:
        param = inspect.signature(check).parameters.get("futures")
    except (TypeError, ValueError):
        param = None
    if param is None:
        error = check()
    elif param.kind in (inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.VAR_POSITIONAL):
        error = check(batch)
    else:
        error = check(futures=batch)
    if error is None:
        # A legacy provider may only report its own transport errors.
        if isinstance(session, MpiCommSession):
            return MpiCommSession.check_worker_error(session, batch)
        if isinstance(session, MpiPoolSession):
            return MpiPoolSession.check_worker_error(session, batch)
    return error


def _batch_results(session: "MpiSession", futures: list[Future]) -> list:
    pending = set(futures)
    while pending:
        for future in tuple(pending):
            if future.done():
                pending.remove(future)
                future.result()
        if pending:
            error = check_batch_error(session, pending)
            if error is not None:
                session.release_exit_joins()
                raise error
            futures_wait(pending, timeout=0.05)
    return [future.result() for future in futures]


class MpiSession(abc.ABC):

    @abc.abstractmethod
    def submit(self, task: Callable[..., T], *args,
               **kwargs) -> List[Future[T]]:
        """Run ``task(*args, **kwargs)`` exactly once on every rank.

        All ranks start their copy only after every rank has picked one up,
        so the copies may use collectives on the session communicator.
        Submissions run in submission order on every rank, one at a time: a
        rank picks up the next submission only after its copy of the
        previous one has returned, so a task that never returns blocks every
        later submission.

        Returns:
            Futures of the copies, or an empty list if that's unsupported.
            Their order, if returned, is arbitrary and must not be assumed.
            The returned futures shall not be canceled or the behavior is
            unspecified.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def submit_sync(self, task: Callable[..., T], *args, **kwargs) -> List[T]:
        """Like ``submit``, but waits for every rank and returns the results.

        Returns:
            One result per rank, in arbitrary order that must not be assumed.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def shutdown(self, wait=True):
        raise NotImplementedError()

    @abc.abstractmethod
    def abort(self):
        raise NotImplementedError()

    def is_comm_session(self) -> bool:
        return isinstance(self, (MpiCommSession, RemoteMpiCommSessionClient))

    def _is_abandoned(self) -> bool:
        return bool(
            getattr(self, '_pool_dead', False)
            or getattr(self, '_abandoned', False))

    def _get_abandon_cond(self) -> threading.Condition:
        cond = getattr(self, '_abandon_cond', None)
        if cond is None:
            with _SESSION_SYNC_INIT_LOCK:
                cond = getattr(self, '_abandon_cond', None)
                if cond is None:
                    cond = threading.Condition()
                    self._abandon_cond = cond
        return cond

    def _notify_abandoned(self) -> None:
        cond = getattr(self, '_abandon_cond', None)
        if cond is not None:
            with cond:
                cond.notify_all()

    def _get_abort_lock(self) -> threading.RLock:
        lock = getattr(self, '_abort_lock', None)
        if lock is None:
            with _SESSION_SYNC_INIT_LOCK:
                lock = getattr(self, '_abort_lock', None)
                if lock is None:
                    # The watchdog can retire the session from inside abort().
                    lock = threading.RLock()
                    self._abort_lock = lock
        return lock

    _deferred_shutdown_thread: Optional[threading.Thread] = None

    @contextmanager
    def _shutdown_guard(self,
                        lock: _Admission,
                        wait: bool = True) -> Iterator[bool]:
        """Only the deferred closer can wait for a stalled submit after retirement."""
        stop = None
        if threading.current_thread() is not self._deferred_shutdown_thread:
            stop = self._is_abandoned if wait else lambda: True
        with lock.claim(stop) as claimed:
            if not claimed and (not wait
                                or getattr(self, "owns_mpi_pool", True)):
                self._defer_shutdown()
            yield claimed

    def _defer_shutdown(self) -> None:

        def finish():
            try:
                self.shutdown(wait=False)
            finally:
                with _SESSION_SYNC_INIT_LOCK:
                    self._deferred_shutdown_thread = None

        thread = threading.Thread(target=finish,
                                  name="mpi_deferred_shutdown",
                                  daemon=True)
        with _SESSION_SYNC_INIT_LOCK:
            if self._deferred_shutdown_thread is not None or sys.is_finalizing(
            ):
                return
            self._deferred_shutdown_thread = thread
        try:
            # Thread.start can run a session finalizer on this thread.
            thread.start()
        except BaseException:
            with _SESSION_SYNC_INIT_LOCK:
                if self._deferred_shutdown_thread is thread:
                    self._deferred_shutdown_thread = None
            raise

    def _shutdown_owned_executor(self, resource, wait: bool) -> None:
        if wait and not self._is_abandoned():
            claim_lock = threading.Lock()
            claimed = False

            def _claim() -> bool:
                nonlocal claimed
                with claim_lock:
                    if claimed:
                        return False
                    claimed = True
                    return True

            def _join() -> None:
                if _claim():
                    resource.shutdown(wait=True)

            try:
                if self._run_interruptible_join(_join):
                    return
            except BaseException:
                if _claim():
                    resource.shutdown(wait=False)
                raise
            if _claim():
                resource.shutdown(wait=False)
            return
        resource.shutdown(wait=False)

    def _run_interruptible_join(self, fn: Callable[[], None]) -> bool:
        if self._is_abandoned():
            return False
        cond = self._get_abandon_cond()
        finished = False
        err_box: List[BaseException] = []

        def _runner() -> None:
            nonlocal finished
            try:
                fn()
            except BaseException as exc:
                err_box.append(exc)
            finally:
                with cond:
                    finished = True
                    cond.notify_all()

        t = threading.Thread(target=_runner, name="MpiSessionJoin", daemon=True)
        t.start()
        with cond:
            while not finished and not self._is_abandoned():
                cond.wait()
        if finished:
            t.join()
            if err_box and not self._is_abandoned():
                raise err_box[0]
        return finished

    def _finalize(self) -> None:
        if (getattr(self, "_shutdown_wait_error", None) is not None
                or getattr(self, "_shutdown_error", None) is not None
                or self._closed()):
            return
        try:
            check_completion_thread(self)
        except RuntimeError:
            if not sys.is_finalizing():
                threading.Thread(target=self.shutdown_abort,
                                 name="MpiSessionFinalizer",
                                 daemon=True).start()
            return
        self.shutdown_abort()

    def _closed(self) -> bool:
        done = getattr(self, "_shutdown_wait_done", None)
        return bool(done is not None and done.is_set()
                    and getattr(self, "_shutting_down", False))

    def _on_shutdown_timeout(self) -> None:
        self.abort()

    def _abort_on_timeout(self, fut: Future, timeout: float, reason=None):
        try:
            fut.result(timeout=timeout)
        except TimeoutError:
            if fut.done() or self._is_abandoned():
                return
            logger.critical(f"MpiSession shutdown timeout after {timeout}s")
            if reason is not None:
                logger.info(f"Reason to shutdown: {reason!r}")
            with self._get_abort_lock():
                if fut.done() or self._is_abandoned():
                    return
                fut.set_result(True)
                self._on_shutdown_timeout()

    def shutdown_abort(self,
                       grace: float = 60,
                       reason=None,
                       *,
                       raise_on_timeout: bool = False) -> None:
        if not self._closed():
            check_completion_thread(self)
        if sys.is_finalizing():
            # cannot start thread at interpreter shutdown
            # simply don't wait to avoid hang
            return self.shutdown(wait=False)

        logger.info(
            f"MpiSession.shutdown_abort: waiting up to {grace}s for workers to exit"
        )
        fut = Future()
        killer = None
        try:
            try:
                killer = threading.Thread(target=self._abort_on_timeout,
                                          name="MpiSessionTimeoutKiller",
                                          args=(fut, grace, reason))
                killer.start()
            except BaseException:
                # A failed start can still leave a live watchdog.
                with self._get_abort_lock():
                    if not fut.done():
                        fut.set_result(False)
                try:
                    self.abandon()
                except Exception as error:
                    logger.warning(f"MPI cleanup failed: {error!r}")
                raise
            self.shutdown()
            if not self._is_abandoned():
                logger.info("MpiSession.shutdown_abort: shutdown completed")
        finally:
            with self._get_abort_lock():
                if not fut.done():
                    fut.set_result(None)
            if killer is not None and killer.ident is not None:
                killer.join()
        if raise_on_timeout and fut.result():
            raise TimeoutError(f"MPI shutdown timed out after {grace}s")

    def release_exit_joins(self):
        """Mark the worker world dead and release anything that would join it.

        Non-destructive, so it may be called by a component that does not
        own the session. Must not tear the session down -- only ensure that
        nothing (interpreter exit, a later blocking ``shutdown()`` by the
        owner) waits forever on the dead world. Default: no-op.
        """

    def abandon(self):
        """Tear the session down without waiting on a dead worker world."""
        self.release_exit_joins()
        self.shutdown(wait=False)


def _abandon_mpi_thread(thread) -> None:
    """Deregister a wedged MPI pool manager thread from exit hooks."""
    if thread is None:
        return
    # mpi4py's own exit hook (joins all registered manager threads).
    for mod_name in ('mpi4py.futures._lib', 'mpi4py.futures._core'):
        mod = sys.modules.get(mod_name)
        shared = getattr(mod, "SharedPool", None)
        if shared is not None and thread in getattr(shared, "threads", ()):
            return
        registry = getattr(mod, 'THREADS_QUEUES', None) if mod else None
        if registry is not None:
            try:
                registry.pop(thread, None)
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                logger.debug(f"THREADS_QUEUES cleanup failed (ignored): {e!r}")
    # CPython's non-daemon thread join at interpreter shutdown.
    tstate_lock = getattr(thread, '_tstate_lock', None)
    shutdown_locks = getattr(threading, '_shutdown_locks', None)
    if tstate_lock is not None and shutdown_locks is not None:
        try:
            shutdown_locks.discard(tstate_lock)
        except Exception as e:  # noqa: BLE001 - best-effort cleanup
            logger.debug(f"_shutdown_locks cleanup failed (ignored): {e!r}")


def _abandon_mpi_pool_threads(mpi_pool) -> None:
    """Let interpreter exit proceed despite a wedged pool manager thread.

    When the worker world dies abruptly, the ``MPIPoolExecutor`` manager
    thread stays blocked in an MPI call forever, and process exit hangs on
    it twice: mpi4py's exit hook joins every registered manager thread, and
    CPython joins every non-daemon thread. Deregister the thread from both;
    it is reaped with the process.

    Best-effort: the touched names are private to mpi4py (``THREADS_QUEUES``
    in ``_lib``/3.x and ``_core``/4.x) and CPython
    (``threading._shutdown_locks``, 3.9-3.12). Where a name is absent, that
    mechanism is left alone and exit may still block on it.
    """
    _abandon_mpi_thread(
        getattr(getattr(mpi_pool, '_pool', None), 'thread', None))


def _abandon_thread_pool_threads(executor) -> None:
    """Deregister ThreadPoolExecutor worker threads from CPython's exit hooks.

    When rank 0's dispatcher worker is blocked inside a collective on a dead
    communicator, ``shutdown(wait=False)`` cannot interrupt it and
    ``concurrent.futures.thread._python_exit`` would otherwise join it forever
    at interpreter shutdown. Deregistering the thread from ``_threads_queues``
    (and ``threading._shutdown_locks``) lets process exit proceed without
    closing a shared executor.
    """
    if executor is None:
        return
    raw_threads = getattr(executor, '_threads', None)
    if not isinstance(raw_threads, (set, list, tuple)):
        return
    threads = []
    for _ in range(3):
        try:
            threads = list(raw_threads)
            break
        except RuntimeError:
            continue
    if not threads:
        return
    cft = sys.modules.get('concurrent.futures.thread')
    threads_queues = getattr(cft, '_threads_queues', None) if cft else None
    for thread in threads:
        if threads_queues is not None:
            try:
                threads_queues.pop(thread, None)
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                logger.debug(
                    f"concurrent.futures _threads_queues cleanup failed (ignored): {e!r}"
                )
        _abandon_mpi_thread(thread)


def _process_record(pid: int) -> tuple[bytes, bytes] | None:
    """Return the process state and start time in kernel ticks."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            stat = f.read()
        # Field 2 (comm) may contain spaces/parens. Parse after the last ')'.
        fields = stat.rsplit(b")", 1)[1].split()
        return fields[0], fields[19]
    except (OSError, IndexError):
        return None


def _process_start_time(pid: int) -> Optional[bytes]:
    """Exclude zombie processes that the launcher has not reaped."""
    record = _process_record(pid)
    return record[1] if record and record[0] != b"Z" else None


def _worker_exited(identity: tuple[int, bytes | None]) -> bool:
    """Require positive evidence of exit in the local PID namespace."""
    pid, start = identity
    if start is None:
        return False
    record = _process_record(pid)
    if record:
        return record[0] == b"Z" or record[1] != start
    if hasattr(os, "pidfd_open"):
        try:
            os.close(os.pidfd_open(pid))
        except ProcessLookupError:
            return True
        except OSError:
            pass
    return False


_DEFAULT_IDENTITY_TIMEOUT = 300.0


def _mgmn_shutdown_grace_seconds() -> float:
    """Bound draining a failed batch and shutting down the server-owned world.

    When using trtllm-llmapi-launch, allow this grace plus cold stop-helper
    startup/import, communication and cleanup overhead in
    TLLM_LLMAPI_LAUNCH_STOP_TIMEOUT.
    """
    raw = os.environ.get("TLLM_MGMN_SHUTDOWN_GRACE_SECONDS", "60")
    try:
        value = float(raw)
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    logger.warning(
        f"Ignoring invalid TLLM_MGMN_SHUTDOWN_GRACE_SECONDS={raw!r}; using 60s")
    return 60.0


def _identity_barrier_timeout() -> float:
    """Deadline for the ``wait_shutdown`` worker-identity barrier, in seconds.

    The barrier itself completes in milliseconds, but it is the first work ever
    submitted to a freshly built ``MPIPoolExecutor``, and mpi4py spawns lazily
    from its manager thread — so this deadline really bounds the whole worker
    bootstrap: process spawn plus ``import tensorrt_llm``, measured at ~50-65s
    on an idle node and up to ~117s on a contended one. Hence a ceiling sized
    against bootstrap cost rather than barrier latency. The test-session
    prefetcher derives its own wait budget from this value so it cannot abandon
    a bootstrap that this layer still considers healthy.
    ``TRTLLM_MPI_IDENTITY_TIMEOUT`` overrides it.
    """
    raw = os.environ.get("TRTLLM_MPI_IDENTITY_TIMEOUT")
    if not raw:
        return _DEFAULT_IDENTITY_TIMEOUT
    try:
        value = float(raw)
        if math.isfinite(value) and value > 0:
            return value
    except ValueError:
        pass
    logger.warning(f"Ignoring invalid TRTLLM_MPI_IDENTITY_TIMEOUT={raw!r}; "
                   f"using {_DEFAULT_IDENTITY_TIMEOUT}s")
    return _DEFAULT_IDENTITY_TIMEOUT


def _spawn_backend() -> Any:
    """Select only mpi4py's private spawn implementation."""
    factory = getattr(MPIPoolExecutor, "_make_pool", None)
    for name in ("mpi4py.futures._lib", "mpi4py.futures._core"):
        core = sys.modules.get(name)
        if (core is not None and factory is not None
                and factory is getattr(core, "WorkerPool", None)
                and hasattr(core, "_manager_spawn")
                and getattr(core, "SharedPool", None) is None):
            return core
    return None


class _SpawnThread(threading.Thread):
    """Let retirement interrupt even a join in mpi4py's exit snapshot."""

    retired = False

    def join(self, timeout: float | None = None) -> None:
        if timeout is not None:
            return super().join(timeout)
        while not self.retired and self.is_alive():
            super().join(0.05)


class _OwnedPoolExecutor(MPIPoolExecutor):
    """Keep the candidate reachable throughout private mpi4py bootstrap."""

    _candidate: Any = None
    _retired = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Pool.broken can run a callback that submits to this executor.
        self._lock = threading.RLock()

    def _retire(self) -> None:
        # Do not acquire the executor lock. Bootstrap can still be publishing
        # its candidate. The publisher checks retirement after registration.
        self._retired = True
        self._broken = "MPI pool retired"
        manager = self._candidate
        if manager is not None:
            manager.thread.retired = True
            _abandon_mpi_thread(manager.thread)
            manager.event.set()

    def _start_manager(self, core: Any) -> None:
        executor: Any = self
        setup = getattr(core, "setup_mpi_threads", None)
        if setup is not None:
            setup()
        manager = core.Pool.__new__(core.Pool)
        manager.size = None
        manager.event = threading.Event()
        queue_type = getattr(core, "TaskQueue", None) or core.Queue
        manager.queue = queue = queue_type()
        manager.exref = weakref.ref(self, lambda _: queue.put(None))
        options = executor._options
        activated = threading.Event()

        def run() -> None:
            activated.wait()
            if manager.thread.retired:
                return
            try:
                core._manager_spawn(manager, options)
            except BaseException:
                manager.failed = True
                # Wake startup waiters and fail queued submissions on a spawn error.
                manager.broken("MPI pool manager failed")
                raise
            else:
                manager.disconnected = True

        manager.thread = _SpawnThread(target=run,
                                      name="MpiPoolManager",
                                      daemon=True)
        self._candidate = manager
        try:
            manager.thread.start()
            core.THREADS_QUEUES[manager.thread] = queue
            executor._pool = manager
            if self._retired:
                raise RuntimeError("MPI pool retired during bootstrap")
            activated.set()
        except BaseException:
            self._retire()
            executor._shutdown = True
            executor._pool = None
            manager.done()
            activated.set()
            raise

    def bootup(self, wait: bool = True) -> Self:  # codespell:ignore
        executor: Any = self
        try:
            with self._lock:
                if self._retired or executor._shutdown:
                    raise RuntimeError("cannot start after shutdown")
                if executor._pool is None:
                    core = _spawn_backend()
                    if core is None or "service" in executor._options:
                        return super().bootup(wait=wait)  # codespell:ignore
                    self._start_manager(core)
                manager = executor._pool
                assert manager is not None
            # Readiness and retirement must not wait for the same lock.
            if wait:
                manager.wait()
            if self._broken or self._retired:
                raise RuntimeError(self._broken or "MPI pool retired")
            return self
        except BaseException:
            if self._candidate is not None and not executor._shutdown:
                self._retire()
                self.shutdown(wait=False)
            raise

    @property
    def num_workers(self) -> int:
        executor: Any = self
        if self._broken or executor._shutdown:
            return 0
        self.bootup()  # codespell:ignore
        return self._candidate.size if self._candidate is not None else executor._pool.size

    @property
    def _max_workers(self) -> int:
        return self.num_workers

    def submit(self, fn: Callable[..., T], /, *args, **kwargs) -> Future[T]:
        executor: Any = self
        if executor._pool is None:
            self.bootup(wait=False)  # codespell:ignore
        return super().submit(fn, *args, **kwargs)


def _start_pool_manager(session: MpiSession, pool: MPIPoolExecutor) -> None:
    """Start the manager before enqueueing the first copy."""
    start = getattr(pool, "bootup", None)  # codespell:ignore
    if not callable(start):
        return
    manager = getattr(pool, "_pool", None)
    try:
        start(wait=False)
    except BaseException as error:
        # An interrupt can leave a live manager before mpi4py publishes it.
        broken = getattr(pool, "_broken", False)
        if (not isinstance(error, Exception)
                or getattr(pool, "_pool", None) is not manager
                or getattr(pool, "_shutdown", False) is True or broken is True
                or isinstance(broken, str) and broken):
            if isinstance(session, MpiCommSession):
                dispatcher = session._rank0_dispatcher or session._shutdown_dispatcher
                if dispatcher is not None:
                    _retire_dispatcher(dispatcher)
            session.release_exit_joins()
        raise
    if session._is_abandoned():
        raise RuntimeError(f"{type(session).__name__} is already shut down")


class _QueuedBatch:
    """Keep partial submissions out of the worker barrier.

    mpi4py serializes each copy on its manager thread. Hold that thread
    and the local rank-zero executor until the last enqueue succeeds.
    If an enqueue fails after publishing its work item, the manager
    discards the cancelled batch during serialization.
    """

    def __init__(self, run: Callable) -> None:
        self.lock = threading.RLock()
        self.run = run
        self.cancelled = False

    def _resolve(self) -> Callable:
        with self.lock:
            if self.cancelled:
                raise CancelledError("Incomplete MPI submission")
            return self.run

    def __reduce__(self) -> tuple:
        # Only the worker function crosses the process boundary.
        return partial, (self._resolve(), )

    def __call__(self, *args) -> object:
        return self._resolve()(*args)


@contextmanager
def _queue_batch(session: MpiSession, run: Callable) -> Iterator[_QueuedBatch]:
    batch = _QueuedBatch(run)
    with batch.lock:
        try:
            yield batch
        except BaseException as error:
            batch.cancelled = True
            vars(error).pop("_mpi_pre_dispatch", None)
            session.release_exit_joins()
            raise


def _run_pool_task(task: Callable[..., T], args: tuple, kwargs: dict) -> T:
    """Keep task keywords separate from mpi4py's submit parameters."""
    return _run_on_each_worker(task, *args, **kwargs)


def _run_on_each_worker(task: Callable[..., T], *args, **kwargs) -> T:
    """Runs inside a pool worker; module-level so it is picklable.

    ``MPIPoolExecutor`` hands each queued task to whichever worker is idle, so
    a worker that finishes early could run several of the ``n_workers`` copies
    of a task while another runs none. The leading barrier pins the copies
    one-per-worker: a worker holding one copy blocks until every other worker
    holds its own, so no worker can take a second one. The workers'
    ``MPI_COMM_WORLD`` is the spawned worker world (the parent process is not
    a member).
    """
    from mpi4py import MPI
    MPI.COMM_WORLD.barrier()
    return task(*args, **kwargs)


class _RankFailure(NamedTuple):
    error: Exception


def _contains_mpi_error(error: BaseException) -> bool:
    if isinstance(error, MPI.Exception):
        return True
    if isinstance(error, getattr(builtins, "BaseExceptionGroup", ())):
        return any(map(_contains_mpi_error, getattr(error, "exceptions", ())))
    return False


def _run_on_each_rank(task: Callable[..., T], args: Tuple[Any, ...],
                      kwargs: Dict[str, Any]) -> T | _RankFailure:
    """``MpiCommSession`` counterpart of ``_run_on_each_worker``.

    Runs on every rank of the session communicator, rank 0 included, so the
    barrier goes through the process-wide communicator (``_utils.comm``),
    which ``MpiCommSession`` checks is the session communicator. Thread-local
    communicators are ignored: the copies run on executor threads, not on the
    thread that submitted them.
    """
    _utils.comm.Barrier()
    try:
        return task(*args, **kwargs)
    except Exception as error:
        if _contains_mpi_error(error):
            raise
        # Only a delivered reply certifies return. An exception can lose
        # attributes during pickling or originate in the transport itself.
        return _RankFailure(BaseException.with_traceback(error, None))


class _RankFuture(Future):
    """Expose a task result and keep the native delivery evidence separate."""

    native: Future | None = None
    returned = False

    def __init__(self, leader_thread: threading.Thread | None) -> None:
        super().__init__()
        self._leader_thread = leader_thread
        self.set_running_or_notify_cancel()

    def _invoke_callbacks(self) -> None:
        # The manager and drainer must publish siblings even when a user
        # callback waits on one of them. Preserve callback order per rank.
        base: Any = super()
        if not getattr(self, "_done_callbacks", True):
            return
        invoke = base._invoke_callbacks
        if threading.current_thread() is self._leader_thread:
            invoke()
            return
        try:
            threading.Thread(target=invoke, name="MpiRankCallback",
                             daemon=True).start()
        except RuntimeError:
            invoke()

    def publish(self, source: Future) -> None:
        self.returned = _rank_completed(source)
        self.native = None
        if source.cancelled():
            self.set_exception(CancelledError())
        elif (error := source.exception()) is not None:
            self.set_exception(error)
        elif isinstance(reply := source.result(), _RankFailure):
            self.set_exception(reply.error)
        else:
            self.set_result(reply)


class _Rank0Executor:
    """Single-worker daemon executor for rank 0 tasks.

    Using a daemon thread means CPython never blocks interpreter exit on a
    rank-0 worker wedged inside an MPI collective on a dead communicator (on
    any Python version, including 3.14+ where non-daemon shutdown handles live
    in C). Healthy callers still synchronize via ``shutdown(wait=True)`` (owned
    pools) or ``_wait_rank_futures()`` (shared pools).
    """

    def __init__(self, thread_name_prefix: str = "MpiCommSessionRank0") -> None:
        self._thread_name_prefix = thread_name_prefix
        self._lock = threading.Lock()
        self._queue: SimpleQueue = SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._sentinel_sent = False

    def _ensure_started_locked(self) -> None:
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        if self._thread is None:
            thread = threading.Thread(
                target=self._run,
                name=f"{self._thread_name_prefix}_0",
                daemon=True,
            )
            thread.start()
            self._thread = thread

    def ensure_started(self) -> None:
        with self._lock:
            self._ensure_started_locked()

    def submit(self, fn: Callable[..., T], /, *args, **kwargs) -> Future[T]:
        with self._lock:
            self._ensure_started_locked()
            fut: Future[T] = Future()
            self._queue.put((fut, fn, args, kwargs))
            return fut

    def _run(self) -> None:
        # Thread.start() can raise after native startup. Only the thread
        # published under the startup lock may consume tasks.
        with self._lock:
            if self._thread is not threading.current_thread():
                return
        while True:
            item = self._queue.get()
            if item is None:
                return
            fut, fn, args, kwargs = item
            item = None
            if not fut.set_running_or_notify_cancel():
                del fut, fn, args, kwargs
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(result)
                del result
            finally:
                del fut, fn, args, kwargs

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._shutdown = True
            thread = self._thread
            if thread is not None and not self._sentinel_sent:
                self._sentinel_sent = True
                self._queue.put(None)
        if wait and thread is not None and thread is not threading.current_thread(
        ):
            thread.join()


class _Rank0Dispatcher:
    """Runs rank 0's copies of ``MpiCommSession`` tasks in the workers' order.

    Each worker rank of an ``MPICommExecutor`` runs one task at a time in queue
    order: the barrier of submission k, then its task, then the barrier of
    submission k + 1. Rank 0 runs its copies on a single thread so that its
    barriers and its tasks' own collectives reach the communicator in that
    same order. ``lock`` makes queueing the worker copies and rank 0's copy one
    step, so concurrent submissions reach both queues in the same order.
    """

    def __init__(self) -> None:
        self.lock = _Admission()
        self.executor = _Rank0Executor(thread_name_prefix="MpiCommSessionRank0")
        self.abandoned = False
        self.active: set[Future] = set()
        self.queued: deque[tuple["MpiCommSession", Callable[[], None],
                                 list[_RankFuture]]] = deque()
        self.drainer: threading.Thread | None = None
        self.drained = threading.Event()
        self.drained.set()
        self.closing = False
        self.shutdown_owner: Optional[
            weakref.ReferenceType["MpiCommSession"]] = None

    def defer(self, session: "MpiCommSession", enqueue: Callable[[], None],
              futures: list[_RankFuture]) -> None:
        """Start the consumer before publishing a local batch under admission."""
        if self.drainer is None:
            try:
                self.drained.clear()
                self.drainer = threading.Thread(target=self._drain,
                                                name="MpiDeferredSubmit",
                                                daemon=True)
                self.drainer.start()
            except BaseException:
                self.drainer = None
                self.drained.set()
                raise
        batch = (session, enqueue, futures)
        try:
            self.queued.append(batch)
        except BaseException:
            if self.queued and self.queued[-1] is batch:
                self.queued.pop()
            raise

    def _drain(self) -> None:
        while True:
            error = None
            with self.lock.claim():
                if self.drainer is not threading.current_thread():
                    return
                if not self.queued:
                    self.drainer = None
                    self.drained.set()
                    return
                waiting = self.active.copy()
                # An abandoned borrower can be behind another local batch.
                index = next((i for i, batch in enumerate(self.queued)
                              if batch[0]._is_abandoned()), 0) if waiting else 0
                session, enqueue, futures = self.queued[index]
                manager = _manager(session)
                if manager is not None and not manager.is_alive():
                    _retire_dispatcher(self)
                if session._is_abandoned():
                    error = RuntimeError(
                        "MPI dispatcher retired before enqueue")
                if error is not None or not waiting:
                    del self.queued[index]
                    if error is None:
                        try:
                            enqueue()
                        except BaseException as exc:
                            error = exc
            if error is not None:
                for future in futures:
                    if not future.done():
                        future.set_exception(error)
                session._forget(futures)
            elif waiting:
                futures_wait(waiting, timeout=0.05)
            del session, enqueue, futures, waiting


def _retire_dispatcher(dispatcher: _Rank0Dispatcher) -> None:
    """Wake the pool owner even when another session lost a rank."""
    dispatcher.abandoned = True
    if isinstance(dispatcher.lock, _Admission):
        dispatcher.lock.wake()
    owner_ref = getattr(dispatcher, "shutdown_owner", None)
    owner = owner_ref() if owner_ref is not None else None
    if owner is not None and not getattr(owner, "_abandoned", False):
        owner.release_exit_joins()


def _pid_domain() -> Optional[tuple[bytes, int]]:
    """Identify the local kernel and PID namespace."""
    try:
        with open("/proc/sys/kernel/random/boot_id", "rb") as boot_id:
            return boot_id.read(), os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _worker_identity(
        domain: Optional[tuple[bytes, int]]) -> tuple[int, Optional[bytes]]:
    """Return a usable PID only for a worker in the driver's PID namespace."""
    pid = os.getpid()
    if domain is None or domain != _pid_domain():
        return pid, None
    return pid, _process_start_time(pid)


def _terminate_pool_workers(identities: tuple) -> bool:
    """Signal only verified local workers. Never signal a recycled PID."""
    import signal

    if not hasattr(os, "pidfd_open") or not hasattr(signal,
                                                    "pidfd_send_signal"):
        logger.warning("Cannot terminate MPI workers without pidfd support")
        return False
    sent = False
    for pid, start in identities:
        if pid <= 1 or pid == os.getpid() or start is None:
            continue
        try:
            fd = os.pidfd_open(pid)
            try:
                if _process_start_time(pid) == start:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    sent = True
            finally:
                os.close(fd)
        except ProcessLookupError:
            continue
        except OSError as error:
            logger.warning(f"Cannot terminate MPI worker {pid}: {error}")
    return sent


_SESSION_SYNC_INIT_LOCK = threading.RLock()


class MpiPoolSession(MpiSession):

    _aborting = False
    _termination_requested = False
    _owned_by_server = False
    _closing = False
    _borrowed_workers: set[Future] | None = None
    _termination_pending: set[tuple] | None = None
    _termination_sent: set[tuple] | None = None
    _termination_callbacks: set[Future] | None = None
    _worker_identities: Tuple = ()
    _identity_futures: tuple[Future, ...] | None = ()

    def __init__(self,
                 n_workers: int,
                 wait_shutdown: bool = False,
                 env_overrides: Optional[Dict[str, str]] = None,
                 mpi_info: Optional[_MpiSpawnInfo] = None):
        """Spawn a pool of MPI worker processes.

        Args:
            n_workers: number of MPI workers to spawn.
            wait_shutdown: when True, ``shutdown()`` blocks until the spawned
                worker processes have actually exited.
                ``MPIPoolExecutor.shutdown`` returns at disconnect, but a
                worker's GPU memory is only released when its process exits;
                callers that start new GPU work right after ``shutdown()``
                (e.g. CI test infrastructure handing a pre-spawned pool to the
                next test) race that release and can OOM. Off by default:
                production teardown does not need the barrier and keeps its
                current latency.
            env_overrides: extra environment variables to set in the WORKERS at
                spawn, on top of the TRTLLM*/TLLM* variables forwarded from the
                parent. The parent process environment is never touched — this
                replaces the racy "set os.environ around the spawn, then
                restore" pattern for callers that spawn pools from background
                threads.
            mpi_info: MPI info for spawning the workers, as ``MPIPoolExecutor``
                takes it (an ``MPI.Info`` or a mapping), e.g. to allow
                oversubscription. ``None`` spawns with mpi4py's defaults.
                Open MPI cache and NVCC environment hints override forwarded
                parent settings. ``env_overrides`` takes precedence over both.
        """
        self.comm = MPI.COMM_WORLD
        self.n_workers = n_workers
        self._wait_shutdown = wait_shutdown
        self._env_overrides = dict(env_overrides) if env_overrides else {}
        self._mpi_info = mpi_info
        # Keeps the copies of one submission contiguous in the pool's queue
        # and prevents destructive shutdown from splitting a multi-rank submit.
        self._submit_lock = _Admission()
        self._shutting_down = False
        self._shutdown_done = threading.Event()
        self._shutdown_wait_claimed = False
        self._shutdown_wait_done = threading.Event()
        self._shutdown_error: Optional[BaseException] = None
        self._shutdown_wait_error: Optional[BaseException] = None
        self._shutdown_pool: Optional[MPIPoolExecutor] = None
        self._shutdown_pool_thread = None
        self.mpi_pool: Optional[MPIPoolExecutor] = None
        self._start_mpi_pool()
        if wait_shutdown:
            self._worker_identities = self._collect_worker_identities()
        else:
            self._identity_futures = None

    def _get_submit_lock(self) -> _Admission:
        lock = getattr(self, '_submit_lock', None)
        if lock is None:
            with _SESSION_SYNC_INIT_LOCK:
                lock = getattr(self, '_submit_lock', None)
                if lock is None:
                    lock = _Admission()
                    self._submit_lock = lock
        return lock

    def _get_shutdown_done(self) -> threading.Event:
        done = getattr(self, '_shutdown_done', None)
        if done is None:
            done = threading.Event()
            self._shutdown_done = done
        return done

    def _get_shutdown_wait_done(self) -> threading.Event:
        done = getattr(self, '_shutdown_wait_done', None)
        if done is None:
            done = threading.Event()
            self._shutdown_wait_done = done
        return done

    def get_comm(self):
        return self.comm

    def submit(self, task: Callable[..., T], *args,
               **kwargs) -> List[Future[T]]:
        """See ``MpiSession.submit``.

        The ranks are the ``n_workers`` spawned workers; this process is not
        one of them, and the workers' ``MPI_COMM_WORLD`` holds only them.

        Returns:
            One future per worker, in arbitrary order.
        """
        with _pre_dispatch(self):
            if self._closing or getattr(self, '_pool_dead', False):
                raise RuntimeError("MpiPoolSession is already shut down")
        with _submit_guard(self, self._get_submit_lock()):
            pool = self.mpi_pool
            try:
                with _pre_dispatch(self):
                    if (self._closing or getattr(self, '_shutting_down', False)
                            or getattr(self, '_pool_dead', False)
                            or pool is None):
                        raise RuntimeError(
                            "MpiPoolSession is already shut down")
                    borrowed = kwargs.get("_return_task_error") is True
                    self._check_borrowed_workers(borrowed)
                    _start_pool_manager(self, pool)
                    self._shutdown_pool_thread = _manager(self)
                    error = self.check_worker_error()
                    if error is not None:
                        self.release_exit_joins()
                        raise error
                if getattr(self, "_identity_futures", ()) is None:
                    # Keep spawn lazy. Queue one identity per worker before
                    # user work can block, without waiting on worker startup.
                    identify = partial(_worker_identity, _pid_domain())
                    try:
                        with _queue_batch(self, _run_pool_task) as run:
                            self._identity_futures = tuple(
                                pool.submit(run, identify, (), {})
                                for _ in range(self.n_workers))
                        if self._aborting or self._termination_requested:
                            self._terminate_workers()
                    except BaseException:
                        # Abort can precede publication or interrupt callback
                        # registration. Complete the handoff outside both locks.
                        if self._aborting or self._termination_requested:
                            try:
                                self._terminate_workers()
                            except BaseException as error:
                                logger.warning(
                                    f"MPI abort cleanup failed: {error!r}")
                        raise
                    if self._is_abandoned():
                        raise RuntimeError(
                            "MpiPoolSession is already shut down")
                with _queue_batch(self, _run_pool_task) as run:
                    futures = [
                        pool.submit(run, task, args, kwargs)
                        for _ in range(self.n_workers)
                    ]
                    if borrowed:
                        self._borrowed_workers = set(futures)
                        for future in futures:
                            future.add_done_callback(self._borrowed_worker_done)
                    return futures
            finally:
                if getattr(self, '_pool_dead', False):
                    _abandon_mpi_pool_threads(pool)

    def _known_workers(self) -> tuple:
        return self._worker_identities or tuple(
            f.result() for f in self._identity_futures or ()
            if f.done() and not f.cancelled() and f.exception() is None)

    def _borrowed_worker_done(self, future: Future) -> None:
        # Only classic borrowed workers return ordinary task errors as values.
        if not _rank_completed(future):
            self.release_exit_joins()
        if self._borrowed_workers is not None:
            self._borrowed_workers.discard(future)

    def _check_borrowed_workers(self, borrowed: bool) -> None:
        if self._borrowed_workers is None and not borrowed:
            return
        workers = self._borrowed_workers.copy() if self._borrowed_workers else (
        )
        if any(map(_worker_exited, self._known_workers())):
            self.release_exit_joins()
            raise RuntimeError("MPI pool worker exited")
        for future in workers:
            if not future.done():
                raise RuntimeError("MPI pool workers are still in use")
            if not _rank_completed(future):
                self.release_exit_joins()
                raise RuntimeError("MPI worker delivery failed")

    def submit_sync(self, task: Callable[..., T], *args, **kwargs) -> List[T]:
        """See ``MpiSession.submit_sync``.

        Returns:
            One result per worker, in arbitrary order.
        """
        check_completion_thread(self)
        return _batch_results(self, self.submit(task, *args, **kwargs))

    def shutdown(self, wait=True):
        if wait and not self._closed():
            check_completion_thread(self)
        self._closing = True
        submit_lock = self._get_submit_lock()
        pool = None
        with self._shutdown_guard(submit_lock, wait=wait) as acquired:
            if not acquired:
                return
            if (self._borrowed_workers is not None and not self._is_abandoned()
                    and not getattr(self, "_shutting_down", False)
                    and (any(map(_worker_exited, self._known_workers()))
                         or any(f.done() and not _rank_completed(f)
                                for f in self._borrowed_workers.copy()))):
                self.release_exit_joins()
            shutdown_done = self._get_shutdown_done()
            wait_done = self._get_shutdown_wait_done()
            pool_dead = getattr(self, '_pool_dead', False)
            if getattr(self, '_shutting_down', False):
                is_owner = False
                is_wait_owner = False
            elif self.mpi_pool is None:
                return
            else:
                self._shutting_down = True
                pool = self.mpi_pool
                self._shutdown_pool = pool
                pool_thread = getattr(getattr(pool, '_pool', None), 'thread',
                                      None)
                if pool_thread is not None:
                    self._shutdown_pool_thread = pool_thread
                is_owner = True
                if pool_dead:
                    # A dead pool can never be joined; never block on it, no matter
                    # what the caller asked for. Re-checked under submit_lock so a
                    # concurrent release_exit_joins() while waiting for submit() is
                    # never missed, and re-deregister in case the first submit()
                    # lazily created the pool manager thread after release_exit_joins().
                    wait = False
                    self._shutdown_wait_claimed = True
                    wait_done.set()
                    _abandon_mpi_pool_threads(pool)
                    _abandon_mpi_thread(pool_thread)
                is_wait_owner = bool(wait) and not pool_dead
                if is_wait_owner:
                    self._shutdown_wait_claimed = True
        if is_owner and pool is not None:
            try:
                try:
                    logger.info(
                        f"MpiPoolSession.shutdown: joining {self.n_workers} worker(s) "
                        f"(wait={wait})")
                    pool_thread = getattr(getattr(pool, '_pool', None),
                                          'thread', None)
                    if pool_thread is not None:
                        self._shutdown_pool_thread = pool_thread
                    if getattr(self, '_pool_dead', False):
                        wait = False
                        _abandon_mpi_pool_threads(pool)
                        _abandon_mpi_thread(
                            getattr(self, '_shutdown_pool_thread', None))
                    self._shutdown_manager = getattr(pool, "_pool", None)
                    self._shutdown_owned_executor(pool, wait=wait)
                    logger.info("MpiPoolSession.shutdown: done")
                finally:
                    with submit_lock.claim():
                        if self.mpi_pool is pool:
                            self.mpi_pool = None
                    if (not self._owned_by_server and not self._aborting
                            and self._failed_disconnect()):
                        self._terminate_workers()
                    elif (self._is_abandoned() and not self._aborting
                          and not self._owned_by_server
                          and not sys.is_finalizing() and
                          (self._worker_identities or self._identity_futures)):
                        # Only owner teardown can escalate. Give the manager
                        # time to disconnect before stopping remaining workers.
                        def escalate() -> None:
                            # Disconnected workers can still be finalizing.
                            if not self._disconnected() and (
                                    pool_thread is None
                                    or pool_thread.is_alive()
                                    or self._failed_disconnect()):
                                self._terminate_workers()

                        timer = threading.Timer(1.0, escalate)
                        timer.daemon = True
                        timer.start()
                if (wait and getattr(self, '_wait_shutdown', False)
                        and not getattr(self, '_pool_dead', False)):
                    self._wait_workers_exit()
            except BaseException as exc:
                self._shutdown_error = exc
                if is_wait_owner:
                    self._shutdown_wait_error = exc
                raise
            finally:
                shutdown_done.set()
                if is_wait_owner:
                    wait_done.set()
            return

        if not wait or getattr(self, '_pool_dead', False):
            return
        shutdown_done.wait()
        if getattr(self, '_pool_dead', False):
            return
        with submit_lock.claim():
            if getattr(self, '_pool_dead', False):
                return
            if not getattr(self, '_shutdown_wait_claimed', False):
                self._shutdown_wait_claimed = True
                is_wait_owner = True
                saved_pool = getattr(self, '_shutdown_pool', None)
            else:
                is_wait_owner = False
                saved_pool = None
        if not is_wait_owner:
            wait_done.wait()
            if getattr(self, '_pool_dead', False):
                return
            wait_err = getattr(self, '_shutdown_wait_error', None)
            if wait_err is not None:
                raise wait_err
            return
        try:
            shutdown_err = getattr(self, '_shutdown_error', None)
            if shutdown_err is not None:
                self._shutdown_wait_error = shutdown_err
                raise shutdown_err
            if saved_pool is not None and not getattr(self, '_pool_dead',
                                                      False):
                pool_thread = getattr(getattr(saved_pool, '_pool', None),
                                      'thread', None)
                if pool_thread is not None:
                    self._shutdown_pool_thread = pool_thread
                if getattr(self, '_pool_dead', False):
                    _abandon_mpi_pool_threads(saved_pool)
                    _abandon_mpi_thread(
                        getattr(self, '_shutdown_pool_thread', None))
                    return
                self._run_interruptible_join(
                    lambda: saved_pool.shutdown(wait=True))
                if (not self._owned_by_server and not self._aborting
                        and self._failed_disconnect()):
                    self._terminate_workers()
                if (getattr(self, '_wait_shutdown', False)
                        and not getattr(self, '_pool_dead', False)):
                    self._wait_workers_exit()
        except BaseException as exc:
            self._shutdown_wait_error = exc
            raise
        finally:
            wait_done.set()

    def _collect_worker_identities(self) -> Tuple:
        """(pid, start_time) of every worker, recorded right after spawn.

        FAIL-CLOSED (review requirement): ``wait_shutdown=True`` is a
        contract — shutdown blocks until the workers exited. A pool without
        complete identities cannot honor it, and returning it anyway would
        silently downgrade to the old non-waiting behavior (the timeout can
        trip on a slow-but-healthy bootstrap, and ``futures_wait`` does not
        cancel the pending tasks). Instead of handing out such a pool, tear
        it down and raise; callers fall back to a fresh spawn.
        """
        timeout = _identity_barrier_timeout()
        try:
            futures = self.submit(partial(_worker_identity, _pid_domain()))
            done, not_done = futures_wait(futures, timeout=timeout)
            identities = tuple(f.result() for f in done)
        except Exception as e:
            self._teardown_unidentified_pool(())
            raise RuntimeError(
                f"MpiPoolSession(wait_shutdown=True): worker identity "
                f"collection failed ({e}); pool torn down") from e
        if (not_done or len(identities) != self.n_workers
                or len({pid
                        for pid, _ in identities}) != self.n_workers
                or any(start is None for _, start in identities)):
            self._teardown_unidentified_pool(identities)
            raise RuntimeError(
                "MpiPoolSession(wait_shutdown=True): worker identity "
                f"collection incomplete ({len(identities)}/{self.n_workers} "
                "valid identities); pool torn down instead of handing out a "
                "session that cannot honor the wait_shutdown contract. Raise "
                "TRTLLM_MPI_IDENTITY_TIMEOUT if worker bootstrap is merely "
                f"slow (deadline was {timeout}s)")
        return identities

    def _teardown_unidentified_pool(self, partial_identities: Tuple) -> None:
        """Dispose of a pool whose identity collection failed.

        The workers may be stuck in the collection barrier (one of them
        never picked up its task), so a graceful blocking shutdown could
        hang; disconnect without waiting and SIGKILL the workers we did
        identify (with the pid-recycling guard). Workers we never identified
        exit with the MPI runtime teardown; if one is truly wedged it leaks
        until job end — the same bounded leak class as any wedged pool.
        """
        try:
            self.mpi_pool.shutdown(wait=False)
        except Exception:
            pass
        self.mpi_pool = None
        _terminate_pool_workers(partial_identities)

    def _wait_workers_exit(self, timeout: float = 30.0) -> None:
        """Block until the spawned worker processes have actually exited.

        Bounded: a wedged worker stops blocking the caller after ``timeout``
        (its memory is not coming back anyway; the caller's own recovery —
        e.g. an OOM retry or a fresh spawn — takes over from there).
        """
        deadline = time.monotonic() + timeout
        for pid, start in self._worker_identities:
            if start is None:
                continue
            while _process_start_time(pid) == start:
                if getattr(self, '_pool_dead', False):
                    return
                if time.monotonic() >= deadline:
                    logger.warning(
                        f"MpiPoolSession.shutdown: worker pid {pid} still "
                        f"alive after {timeout}s; not waiting further")
                    return
                time.sleep(0.05)

    def _pool_manager(self) -> Any:
        pool = self.mpi_pool or getattr(self, "_shutdown_pool", None)
        return (getattr(self, "_shutdown_manager", None)
                or getattr(pool, "_pool", None))

    def _disconnected(self) -> bool:
        return getattr(self._pool_manager(), "disconnected", False) is True

    def _failed_disconnect(self) -> bool:
        """Only the owned manager can confirm failure before disconnect."""
        return (not self._disconnected()
                and getattr(self._pool_manager(), "failed", False) is True)

    def check_worker_error(
            self,
            futures: Iterable[Future] | None = None) -> Optional[BaseException]:
        """A failed spawn or manager exit can leave worker futures pending."""
        if self._is_abandoned() and futures is not None:
            if any(not f.done() for f in futures):
                return RuntimeError(
                    "MPI pool retired with pending worker tasks")
            return None
        thread = _manager(self)
        if thread is None or not hasattr(thread,
                                         "is_alive") or thread.is_alive():
            return None
        if futures is not None:
            if not any(not future.done() for future in futures):
                return None
        elif self.mpi_pool is None or getattr(self.mpi_pool, "_shutdown",
                                              False) is True:
            return None
        return RuntimeError(
            "MPI pool manager thread died (worker spawn failed?)")

    def release_exit_joins(self):
        # Publish _pool_dead BEFORE inspecting mpi_pool so concurrent submit()
        # (in its finally) and shutdown() (under _submit_lock) can never miss a
        # lazily spawned manager thread regardless of thread interleaving.
        with self._get_abort_lock():
            self._pool_dead = True
        self._notify_abandoned()
        self._get_submit_lock().wake()
        pool = self.mpi_pool or getattr(self, '_shutdown_pool', None)
        if isinstance(pool, _OwnedPoolExecutor):
            pool._retire()
        if pool is not None:
            _abandon_mpi_pool_threads(pool)
        saved_thread = getattr(self, '_shutdown_pool_thread', None)
        if saved_thread is not None:
            _abandon_mpi_thread(saved_thread)
        done = getattr(self, '_shutdown_done', None)
        if done is not None:
            done.set()
        wait_done = getattr(self, '_shutdown_wait_done', None)
        if wait_done is not None:
            wait_done.set()

    def _finish_server_shutdown(self, deadline: float) -> None:
        """Complete the server's one cleanup decision before process exit."""
        if not self._is_abandoned() and not self._failed_disconnect():
            return
        if not getattr(self, "_shutting_down", False):
            try:
                self.shutdown(wait=False)
            except Exception as error:
                logger.warning(f"MPI shutdown failed: {error!r}")
        while True:
            if self._disconnected():
                return
            identities = self._known_workers()
            local = [
                identity for identity in identities if identity[1] is not None
            ]
            exited = all(map(_worker_exited, local))
            if len(local) == self.n_workers and exited:
                return
            thread = _manager(self)
            if (thread is not None and not thread.is_alive()
                    and self._identity_futures is not None
                    and (len(identities) == self.n_workers
                         or len(self._identity_futures) == self.n_workers)
                    and all(f.done()
                            for f in self._identity_futures) and exited):
                logger.warning("Cannot confirm MPI worker cleanup")
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if not self._disconnected():
                    self._terminate_workers()
                return
            time.sleep(min(remaining, 0.05))

    def _terminate_worker(self, identity: tuple) -> None:
        if identity[1] is None or (not self._aborting and self._disconnected()):
            return
        with _SESSION_SYNC_INIT_LOCK:
            if self._termination_pending is None:
                self._termination_pending = set()
            if self._termination_sent is None:
                self._termination_sent = set()
            pending, sent = self._termination_pending, self._termination_sent
        claimed = False
        try:
            with _SESSION_SYNC_INIT_LOCK:
                if identity in sent or identity in pending:
                    return
                claimed = True
                pending.add(identity)
            if _terminate_pool_workers((identity, )):
                with _SESSION_SYNC_INIT_LOCK:
                    sent.add(identity)
        finally:
            if claimed:
                with _SESSION_SYNC_INIT_LOCK:
                    pending.discard(identity)

    def _terminate_probe(self, future: Future) -> None:
        if not future.cancelled() and future.exception() is None:
            self._terminate_worker(future.result())

    def _terminate_workers(self) -> None:
        # A deadline can expire before the submitter publishes its probes.
        self._termination_requested = True
        for identity in self._worker_identities:
            self._terminate_worker(identity)
        for future in self._identity_futures or ():
            if future.done():
                self._terminate_probe(future)
                continue
            with _SESSION_SYNC_INIT_LOCK:
                if self._termination_callbacks is None:
                    self._termination_callbacks = set()
                callbacks = self._termination_callbacks
            claimed = False
            try:
                with _SESSION_SYNC_INIT_LOCK:
                    if future in callbacks:
                        continue
                    claimed = True
                    callbacks.add(future)
                future.add_done_callback(self._terminate_probe)
            except BaseException:
                if claimed:
                    with _SESSION_SYNC_INIT_LOCK:
                        callbacks.discard(future)
                raise

    def _on_shutdown_timeout(self) -> None:
        if self._disconnected():
            self.release_exit_joins()
        else:
            self.abort()

    def abort(self):
        # COMM_WORLD belongs to the driver. Only stop this pool.
        with _SESSION_SYNC_INIT_LOCK:
            self._aborting = True
        self.release_exit_joins()
        try:
            self._terminate_workers()
        finally:
            self.shutdown(wait=False)

    def _start_mpi_pool(self):
        assert not self.mpi_pool, 'MPI session already started'

        self.mpi_pool = create_mpi_pool_executor(max_workers=self.n_workers,
                                                 path=sys.path,
                                                 env=self._env_overrides,
                                                 mpi_info=self._mpi_info)

    def __del__(self):
        if (getattr(self, "mpi_pool", None) is not None
                or getattr(self, "_shutdown_pool", None) is not None):
            self._finalize()

    def __reduce__(self):
        raise TypeError('cannot pickle MPI session')


def _rank_completed(future: Future) -> bool:
    """Only successful native delivery certifies that this rank returned."""
    if isinstance(future, _RankFuture):
        native = future.native
        return future.returned or (native is not None
                                   and _rank_completed(native))
    return future.done() and not future.cancelled() and future.exception(
    ) is None


def _native_rank(future: Future) -> Future | None:
    return future.native if isinstance(future, _RankFuture) else future


class MpiCommSession(MpiSession):

    _enqueuing = False
    _closing = False
    _rank_futures: set[Future] | None = None
    _peer_futures: set[Future] | None = None

    def __init__(self, comm=None, n_workers: int = 1):
        # TODO: MpiCommSession in fact can only run on _utils.comm, so these
        #  arguments are redundant and should be removed.
        self.comm = comm
        self.n_workers = n_workers

        self.mpi_pool: Optional[MPIPoolExecutor] = None
        self.owns_mpi_pool = False  # Track if this instance owns the mpi_pool
        # Shared by every session on the same mpi_pool.
        self._rank0_dispatcher: Optional[_Rank0Dispatcher] = None
        self._shutting_down = False
        self._abandoned = False
        self._shutdown_lock = _Admission()
        self._shutdown_done = threading.Event()
        self._shutdown_wait_claimed = False
        self._shutdown_wait_done = threading.Event()
        self._shutdown_error: Optional[BaseException] = None
        self._shutdown_wait_error: Optional[BaseException] = None
        self._shutdown_pool = None
        self._shutdown_pool_thread = None
        self._shutdown_dispatcher: Optional[_Rank0Dispatcher] = None

        if n_workers <= 0:
            raise ValueError(
                f'n_workers must be non-negative, but got {n_workers}')

        if ENABLE_MULTI_DEVICE:
            if not self.comm:
                self.comm = mpi4py.MPI.COMM_WORLD

            if self.comm.Get_rank() != 0:
                raise RuntimeError(
                    f'only rank 0 can start multi-node session, got {self.comm.Get_rank()}'
                )

            if self.comm.Get_size() != n_workers:
                raise ValueError(
                    f'n_workers must be equal to the number of processes in MPI, got {n_workers} vs {get_mpi_world_size()}'
                )

            if mpi4py.MPI.Comm.Compare(
                    self.comm, _utils.comm) not in (mpi4py.MPI.IDENT,
                                                    mpi4py.MPI.CONGRUENT):
                raise ValueError(
                    'MpiCommSession comm must match the process-wide MPI '
                    'communicator; call tensorrt_llm._utils.set_mpi_comm(comm) '
                    'on every rank of comm before creating the session')

        self._start_mpi_pool()

    def get_comm(self):
        return self.comm

    def _is_abandoned(self) -> bool:
        # The global MPI pool and its dispatcher can outlive an individual session.
        dispatcher = (getattr(self, '_rank0_dispatcher', None)
                      or getattr(self, '_shutdown_dispatcher', None))
        return super()._is_abandoned() or getattr(dispatcher, 'abandoned',
                                                  False)

    def submit(self, task: Callable[..., T], *args,
               **kwargs) -> List[Future[T]]:
        """See ``MpiSession.submit``.

        The ranks are those of ``comm``. This process is rank 0 and runs its
        copy on a dedicated thread; the other ranks serve tasks through
        ``MPICommExecutor``.

        Returns:
            One future per rank, in arbitrary order.
        """
        with _pre_dispatch(self):
            dispatcher = self._rank0_dispatcher
            if (dispatcher is None or self._closing or dispatcher.closing
                    or self._is_abandoned()):
                raise RuntimeError("MpiCommSession is already shut down")
        with _submit_guard(self, dispatcher.lock):
            pool = self.mpi_pool
            try:
                with _pre_dispatch(self):
                    if (self._closing or dispatcher.closing or pool is None
                            or self._rank0_dispatcher is not dispatcher
                            or self._is_abandoned()):
                        raise RuntimeError(
                            "MpiCommSession is already shut down")
                    try:
                        ensure_started = getattr(dispatcher.executor,
                                                 "ensure_started", None)
                        if ensure_started is not None:
                            ensure_started()
                    except BaseException:
                        if getattr(dispatcher.executor, "_shutdown",
                                   False) is True:
                            _retire_dispatcher(dispatcher)
                        raise
                    if self.n_workers > 1:
                        _start_pool_manager(self, pool)
                        self._shutdown_pool_thread = _manager(self)
                        if (self._shutdown_pool_thread is not None
                                and not self._shutdown_pool_thread.is_alive()):
                            _retire_dispatcher(dispatcher)
                            raise RuntimeError(
                                "MPI manager exited before submission")
                    deferred = bool(dispatcher.active or dispatcher.queued)
                    if self._rank_futures is None:
                        self._rank_futures = set()
                    if self._peer_futures is None:
                        self._peer_futures = set()
                    targets = [
                        _RankFuture(
                            getattr(dispatcher.executor, "_thread", None))
                        for _ in range(self.n_workers)
                    ]

                def enqueue() -> None:
                    assert pool is not None
                    with self._get_abort_lock():
                        if self._is_abandoned():
                            raise RuntimeError(
                                "MPI dispatcher retired before enqueue")
                        self._enqueuing = True
                    try:
                        with _queue_batch(self, _run_on_each_rank) as run:
                            workers = [
                                pool.submit(run, task, args, kwargs)
                                for _ in range(self.n_workers - 1)
                            ]
                            leader = dispatcher.executor.submit(
                                run, task, args, kwargs)
                            native = [leader, *workers]
                            dispatcher.active.update(native)
                            for target, source in zip(targets, native):
                                target.native = source
                            self._enqueuing = False
                            for target, source in zip(targets, native):
                                source.add_done_callback(
                                    partial(self._rank_done, dispatcher,
                                            target))
                    except BaseException:
                        _retire_dispatcher(dispatcher)
                        raise
                    finally:
                        self._enqueuing = False

                with self._get_abort_lock():
                    with _pre_dispatch(self):
                        if (self._rank0_dispatcher is not dispatcher
                                or self._closing or dispatcher.closing
                                or self._is_abandoned()):
                            raise RuntimeError(
                                "MpiCommSession is already shut down")
                    self._rank_futures.update(targets)
                    self._peer_futures.update(targets[1:])
                    if deferred:
                        try:
                            with _pre_dispatch(self):
                                dispatcher.defer(self, enqueue, targets)
                        except BaseException:
                            self._forget(targets)
                            raise
                    else:
                        self._enqueuing = True
                if not deferred:
                    try:
                        enqueue()
                    except BaseException:
                        self._forget(targets)
                        raise
                return list(targets)
            finally:
                self._enqueuing = False
                if getattr(dispatcher, "abandoned", False):
                    _abandon_mpi_pool_threads(pool)
                    _abandon_thread_pool_threads(dispatcher.executor)

    def _forget(self, futures: Iterable[Future]) -> None:
        for future in futures:
            if self._peer_futures is not None:
                self._peer_futures.discard(future)
            if self._rank_futures is not None:
                self._rank_futures.discard(future)

    def _rank_done(self, dispatcher: _Rank0Dispatcher, target: _RankFuture,
                   source: Future) -> None:
        if not _rank_completed(source):
            _retire_dispatcher(dispatcher)
        dispatcher.active.discard(source)
        self._forget((target, ))
        target.publish(source)

    def submit_sync(self, task: Callable[..., T], *args, **kwargs) -> List[T]:
        """See ``MpiSession.submit_sync``.

        Returns:
            One result per rank of ``comm``, in arbitrary order.
        """
        check_completion_thread(self)
        return _batch_results(self, self.submit(task, *args, **kwargs))

    def _get_shutdown_lock(self) -> _Admission:
        lock = getattr(self, '_shutdown_lock', None)
        if lock is None:
            with _SESSION_SYNC_INIT_LOCK:
                lock = getattr(self, '_shutdown_lock', None)
                if lock is None:
                    lock = _Admission()
                    self._shutdown_lock = lock
        return lock

    def _get_shutdown_done(self) -> threading.Event:
        done = getattr(self, '_shutdown_done', None)
        if done is None:
            done = threading.Event()
            self._shutdown_done = done
        return done

    def _get_shutdown_wait_done(self) -> threading.Event:
        done = getattr(self, '_shutdown_wait_done', None)
        if done is None:
            done = threading.Event()
            self._shutdown_wait_done = done
        return done

    def check_worker_error(
            self,
            futures: Iterable[Future] | None = None) -> Optional[BaseException]:
        peers = self._peer_futures
        manager = _manager(self)
        failed = peers and manager is not None and not manager.is_alive()
        retired = self._is_abandoned()
        if not failed and not retired:
            return None
        batch = (self._rank_futures
                 or set()).copy() if futures is None else futures
        for future in batch:
            native = _native_rank(future)
            if future.done() or (native is not None
                                 and native.done()) or _rank_completed(future):
                continue
            if failed and native is not None and future in peers:
                return RuntimeError(
                    "MPI manager exited with pending peer tasks")
            if retired:
                return RuntimeError(
                    "MPI dispatcher retired with pending rank tasks")
        return None

    def _wait_rank_futures(self, futures: List[Future]) -> None:
        if not futures:
            return
        pending = futures
        while pending and not self._is_abandoned():
            futures_wait([_native_rank(f) or f for f in pending], timeout=0.05)
            pending = [
                f for f in pending if not f.done() and not _rank_completed(f)
            ]
            if not pending:
                break
            error = check_batch_error(self, pending)
            if error is not None and not self._is_abandoned():
                self._shutdown_wait_error = error
                self.release_exit_joins()
                raise error
        if self._is_abandoned():
            self.release_exit_joins()

    def _release_world_joins(self, dispatcher: Optional[_Rank0Dispatcher],
                             pool: Optional[MPIPoolExecutor]) -> None:
        if not (getattr(self, "owns_mpi_pool", False)
                or getattr(dispatcher, "abandoned", False)):
            return
        _abandon_mpi_pool_threads(pool)
        _abandon_mpi_thread(getattr(self, "_shutdown_pool_thread", None))
        if dispatcher is not None:
            _abandon_thread_pool_threads(dispatcher.executor)

    def release_exit_joins(self):
        with self._get_abort_lock():
            first_release = not getattr(self, "_abandoned", False)
            self._abandoned = True
            dispatcher = (getattr(self, '_rank0_dispatcher', None)
                          or getattr(self, '_shutdown_dispatcher', None))
            if first_release and dispatcher is not None:
                if self._enqueuing or any(
                        _native_rank(f) is not None and not _rank_completed(f)
                        for f in (self._rank_futures or set()).copy()):
                    _retire_dispatcher(dispatcher)
                if isinstance(dispatcher.lock, _Admission):
                    dispatcher.lock.wake()
        self._notify_abandoned()
        self._get_shutdown_lock().wake()
        pool = self.mpi_pool or getattr(self, '_shutdown_pool', None)
        self._release_world_joins(dispatcher, pool)
        done = getattr(self, '_shutdown_done', None)
        if done is not None:
            done.set()
        wait_done = getattr(self, '_shutdown_wait_done', None)
        if wait_done is not None:
            wait_done.set()

    def shutdown(self, wait=True):
        if wait and not self._closed():
            check_completion_thread(self)
        self._closing = True
        dispatcher = getattr(self, "_rank0_dispatcher", None)
        if self.owns_mpi_pool and dispatcher is not None:
            dispatcher.closing = True
        self._shutdown_session(wait)
        # Retirement wakes concurrent joiners before the owner returns.
        error = getattr(self, '_shutdown_wait_error', None)
        if wait and error is not None:
            raise error

    def _shutdown_session(self, wait: bool) -> None:
        shutdown_lock = self._get_shutdown_lock()
        pool = None
        dispatcher: Optional[_Rank0Dispatcher] = None
        # An owner can be waiting for the drainer, including its callbacks.
        # A nonblocking close on a callback must not wait for that owner.
        with self._shutdown_guard(shutdown_lock, wait=wait) as acquired:
            if not acquired:
                return
            shutdown_done = self._get_shutdown_done()
            wait_done = self._get_shutdown_wait_done()
            abandoned = self._is_abandoned()
            if getattr(self, '_shutting_down', False):
                is_owner = False
                is_wait_owner = False
            else:
                dispatcher = self._rank0_dispatcher
                with self._get_abort_lock():
                    self._closing = True
                    serialize = dispatcher is not None and (self.owns_mpi_pool
                                                            or self._enqueuing)
                if serialize and dispatcher is not None:
                    with self._shutdown_guard(dispatcher.lock,
                                              wait=wait) as acquired:
                        if not acquired:
                            return
                        if self.owns_mpi_pool:
                            dispatcher.shutdown_owner = weakref.ref(self)
                    if (self.owns_mpi_pool
                            and getattr(dispatcher, "drainer", None)
                            and not dispatcher.drained.is_set()
                            and not self._is_abandoned()):
                        if not wait and threading.current_thread(
                        ) is not self._deferred_shutdown_thread:
                            self._defer_shutdown()
                            return
                        while not dispatcher.drained.wait(0.05):
                            if self._is_abandoned():
                                break
                abandoned = self._is_abandoned()
                self._shutting_down = True
                pool = self.mpi_pool
                self._shutdown_pool = pool
                self._shutdown_dispatcher = dispatcher
                self.mpi_pool = None
                self._rank0_dispatcher = None
                pool_thread = getattr(getattr(pool, '_pool', None), 'thread',
                                      None)
                if pool_thread is not None:
                    self._shutdown_pool_thread = pool_thread
                is_owner = True
                if abandoned:
                    wait = False
                    self._shutdown_wait_claimed = True
                    wait_done.set()
                    self._release_world_joins(dispatcher, pool)
                is_wait_owner = bool(wait) and not abandoned
                if is_wait_owner:
                    self._shutdown_wait_claimed = True
        if is_owner:
            try:
                pool_thread = getattr(getattr(pool, '_pool', None), 'thread',
                                      None)
                if pool_thread is not None:
                    self._shutdown_pool_thread = pool_thread
                if self._is_abandoned():
                    wait = False
                    self._release_world_joins(dispatcher, pool)
                # Only shutdown the mpi_pool if this instance created it
                # For shared global mpi_pool, we don't shut it down
                if pool is not None and self.owns_mpi_pool:
                    logger.info(
                        f"MpiCommSession.shutdown: joining {self.n_workers - 1} worker(s) "
                        f"(wait={wait})")
                    self._shutdown_owned_executor(pool, wait=wait)
                    logger.info("MpiCommSession.shutdown: mpi_pool done")
                if dispatcher is not None:
                    if self.owns_mpi_pool:
                        self._shutdown_owned_executor(dispatcher.executor,
                                                      wait=wait)
                    elif wait and not self._is_abandoned():
                        self._wait_rank_futures(list(self._rank_futures or ()))
            except BaseException as exc:
                self._shutdown_error = exc
                if is_wait_owner:
                    self._shutdown_wait_error = exc
                raise
            finally:
                shutdown_done.set()
                if is_wait_owner:
                    wait_done.set()
            return

        if not wait or self._is_abandoned():
            return
        shutdown_done.wait()
        if self._is_abandoned():
            return
        with shutdown_lock.claim():
            if self._is_abandoned():
                return
            if not getattr(self, '_shutdown_wait_claimed', False):
                self._shutdown_wait_claimed = True
                is_wait_owner = True
                saved_pool = getattr(self, '_shutdown_pool', None)
                saved_disp = getattr(self, '_shutdown_dispatcher', None)
            else:
                is_wait_owner = False
                saved_pool = None
                saved_disp = None
        if not is_wait_owner:
            wait_done.wait()
            return
        try:
            shutdown_err = getattr(self, '_shutdown_error', None)
            if shutdown_err is not None:
                self._shutdown_wait_error = shutdown_err
                raise shutdown_err
            if (saved_pool is not None and self.owns_mpi_pool
                    and not self._is_abandoned()):
                pool_thread = getattr(getattr(saved_pool, '_pool', None),
                                      'thread', None)
                if pool_thread is not None:
                    self._shutdown_pool_thread = pool_thread
                if self._is_abandoned():
                    _abandon_mpi_pool_threads(saved_pool)
                    _abandon_mpi_thread(
                        getattr(self, '_shutdown_pool_thread', None))
                    return
                self._run_interruptible_join(
                    lambda: saved_pool.shutdown(wait=True))
            if (saved_disp is not None and not self._is_abandoned()):
                if self.owns_mpi_pool:
                    self._run_interruptible_join(
                        lambda: saved_disp.executor.shutdown(wait=True))
                else:
                    self._wait_rank_futures(list(self._rank_futures or ()))
        except BaseException as exc:
            self._shutdown_wait_error = exc
            raise
        finally:
            wait_done.set()

    def _on_shutdown_timeout(self) -> None:
        # Rank zero runs in the driver. Reserve a world abort for explicit
        # teardown of a dedicated server process.
        self.release_exit_joins()

    def abort(self):
        self.get_comm().Abort(1)

    def _start_mpi_pool(self):
        assert not self.mpi_pool, 'MPI session already started'

        # Use global MPICommExecutor if using COMM_WORLD
        # This is necessary because MPICommExecutor can only be created once per MPI process
        logger_debug(
            f"_start_mpi_pool: ENABLE_MULTI_DEVICE={ENABLE_MULTI_DEVICE}, self.comm={self.comm}\n",
            "grey")
        if ENABLE_MULTI_DEVICE:
            logger_debug(
                f"_start_mpi_pool: Checking if self.comm == mpi4py.MPI.COMM_WORLD: {self.comm == mpi4py.MPI.COMM_WORLD}\n",
                "grey")
        if ENABLE_MULTI_DEVICE and self.comm == mpi4py.MPI.COMM_WORLD:
            if MPINodeState._global_comm_executor is None:
                logger_debug("Creating global MPICommExecutor for COMM_WORLD\n",
                             "yellow")
                MPINodeState._global_comm_executor = MPICommExecutor(self.comm)
                MPINodeState._global_mpi_pool = MPINodeState._global_comm_executor.__enter__(
                )
                MPINodeState._global_rank0_dispatcher = _Rank0Dispatcher()
            else:
                logger_debug("Reusing global MPICommExecutor for COMM_WORLD\n",
                             "yellow")
            self.mpi_pool = MPINodeState._global_mpi_pool
            self._rank0_dispatcher = MPINodeState._global_rank0_dispatcher
            self.owns_mpi_pool = False
        else:
            logger_debug(
                "_start_mpi_pool: Creating new MPICommExecutor (not COMM_WORLD or ENABLE_MULTI_DEVICE=False)\n",
                "grey")
            # For non-COMM_WORLD communicators, create a new executor
            comm_executor = MPICommExecutor(self.comm)
            self.mpi_pool = comm_executor.__enter__()
            self._rank0_dispatcher = _Rank0Dispatcher()
            self.owns_mpi_pool = True

    def __del__(self):
        if (not getattr(self, "owns_mpi_pool", False) and not self._rank_futures
                and not self._enqueuing):
            return
        self._finalize()

    def __reduce__(self):
        raise TypeError('cannot pickle MPI session')


class RemoteTask(NamedTuple):
    task: Callable[..., T]
    args: Tuple[Any, ...]
    kwargs: Dict[str, Any]
    sync: bool = False  # if True, the result will be sent back to the client
    # Submitting client's sys.path, applied on every rank by task_wrapper.
    sys_path: Tuple[str, ...] = ()


class RemoteWorkerDeath(NamedTuple):
    """Worker-death notification forwarded by RemoteMpiCommSessionServer.

    Async (fire-and-forget) task submissions have no result channel, so a
    crashed worker would otherwise be invisible to the client and pending
    requests would block forever. The exception is carried as strings (not
    the exception object) because arbitrary exceptions may not pickle.
    """
    exc_type: str
    message: str

    @classmethod
    def from_exception(cls, e: BaseException) -> "RemoteWorkerDeath":
        # Application formatters can raise or return an unpicklable str subclass.
        try:
            exc_type = str.__str__(type(e).__name__)
        except BaseException:
            exc_type = "Exception"
        try:
            detail = str.__str__(str(e))
        except BaseException:
            detail = "Could not format remote exception"
        return cls(exc_type=exc_type, message=detail)

    def to_exception(self) -> RuntimeError:
        return RuntimeError(
            f"Remote MPI worker died: {self.exc_type}: {self.message}")


class _RemoteRefusal(NamedTuple):
    """The server could not start a synchronous task on a usable world."""
    reason: RemoteWorkerDeath


class _DecodeFailure(NamedTuple):
    error: Exception


class RemoteMpiCommSessionClient(MpiSession):
    """RemoteMpiCommSessionClient is a variant of MpiCommSession that is used to connect to a remote MPI pool.

    Note: This class uses a global singleton pattern because ZeroMQ PAIR sockets only support
    one connection at a time. Multiple LLM instances will reuse the same client connection.
    """
    _global_instance = None
    _global_instance_lock = threading.Lock()
    _worker_death: Optional[RemoteWorkerDeath] = None
    _worker_death_unreported: bool = False
    _abandoned: bool = False

    def __new__(cls, addr: str, hmac_key: bytes):
        # Implement singleton pattern to reuse the same client connection
        # for multiple LLM instances, since PAIR sockets only support one connection
        with cls._global_instance_lock:
            if cls._global_instance is None or cls._global_instance.addr != addr:
                logger_debug(
                    f"Creating new global RemoteMpiCommSessionClient for {addr}\n",
                    "yellow")
                instance = super().__new__(cls)
                instance.addr = addr
                instance._initialized = False
                cls._global_instance = instance
            else:
                logger_debug(
                    f"Reusing existing global RemoteMpiCommSessionClient for {addr}\n",
                    "yellow")
            return cls._global_instance

    def __init__(self, addr: str, hmac_key: bytes):
        with self._global_instance_lock:
            # Only initialize once
            if self._initialized:
                return

            # FIXME: this is a hack to avoid circular import, resolve later
            from tensorrt_llm.executor.ipc import ZeroMqQueue
            self.addr = addr
            logger_debug(f"RemoteMpiCommSessionClient connecting to {addr}\n",
                         "yellow")
            self.queue = ZeroMqQueue((addr, hmac_key),
                                     is_server=False,
                                     socket_type=zmq.PAIR,
                                     socket_options={
                                         zmq.SNDTIMEO: 1000,
                                         zmq.LINGER: 1000
                                     },
                                     use_hmac_encryption=True)
            self._is_shutdown = False
            # Non-error messages consumed by check_worker_error() while scanning
            # for RemoteWorkerDeath are buffered here for poll() (submit_sync).
            self._pending_responses: list = []
            self._worker_death = None
            self._worker_death_unreported = False
            self._io_lock = threading.Lock()
            self._exchange_lock = threading.RLock()
            self._initialized = True

    def _record_worker_death_locked(self, death: RemoteWorkerDeath) -> None:
        if self._worker_death is None:
            self._worker_death = death
            self._worker_death_unreported = True

    def _check_available(self) -> None:
        if self._worker_death is not None:
            raise self._worker_death.to_exception()
        if self._abandoned:
            raise RuntimeError(
                "Remote MPI session was abandoned and cannot be reused")

    def submit(self,
               task: Callable[..., T],
               *args,
               sync: bool = False,
               **kwargs) -> list:
        """See ``MpiSession.submit``.

        The ``RemoteMpiCommSessionServer`` runs the task through its own
        ``MpiCommSession`` or ``MpiPoolSession``, after appending this
        client's ``sys.path`` on every rank.

        Returns:
            An empty list: the client gets no futures. A rank whose copy of
            an async task raises is reported through ``check_worker_error``.
        """
        dispatching = False
        try:
            self._check_available()
            if self._is_shutdown:
                raise RuntimeError("Remote MPI session is already shut down")
            logger_debug(
                f"RemoteMpiCommSessionClient [rank{global_mpi_rank()}] sending task {task} to {self.addr}\n",
                "yellow")
            # Resolve relative entries (including "" for the cwd) against this
            # client's working directory; the ranks only adopt absolute entries.
            client_sys_path = tuple(
                path if os.path.isabs(path) else os.path.abspath(path)
                for path in sys.path)
            remote_task = RemoteTask(task,
                                     args,
                                     kwargs,
                                     sync=sync,
                                     sys_path=client_sys_path)
            frame = self.queue._prepare_data(remote_task)
            with self._io_lock:
                self._check_available()
                # Check affinity before lazy setup or any possible delivery.
                self.queue._check_thread_safety()
                try:
                    dispatching = True
                    self.queue.send_raw(frame)
                except BaseException:
                    if dispatching:
                        # Retire before releasing the socket to another sender.
                        self.release_exit_joins()
                    raise
        except BaseException as error:
            if dispatching:
                vars(error).pop("_mpi_pre_dispatch", None)
            else:
                # This includes interruption during native lock entry.
                vars(error)["_mpi_pre_dispatch"] = (_PRE_DISPATCH, id(self))
            raise
        return []

    def submit_sync(self, task, *args, **kwargs) -> List[T]:
        """See ``MpiSession.submit_sync``.

        Return small, portable values that every rank, the launcher and the
        client can deserialize. For custom results, return bytes and decode
        them after this call returns. Either reader can deserialize a reply
        under the shared socket lock. A blocking constructor can stall other
        engines even after retirement. A decode failure retires the client
        because an untagged frame could also report a worker failure.

        Returns:
            One result per rank of the server's session, in arbitrary order.
        """
        # PAIR replies have no request ID. Serialize the entire exchange,
        # including a possible retirement before the next caller can send.
        with self._exchange_lock:
            sent = False
            try:
                self.submit(task, *args, sync=True, **kwargs)
                sent = True
                while not (res := self.poll()):
                    if self._is_shutdown:
                        raise RuntimeError("Remote MPI session shut down")
            except BaseException as error:
                if sent or not is_pre_dispatch_failure(error, self):
                    self.release_exit_joins()
                raise
            if isinstance(res, _RemoteRefusal):
                reason = res.reason
                raise RuntimeError(
                    f"Remote MPI submit refused: {reason.exc_type}: {reason.message}"
                )
            return res

    def poll(self) -> Any:
        """Poll the queue for a response.

        Returns:
            The next buffered or received response, or ``False`` if none is
            ready before the poll interval expires.
        """
        if self._is_shutdown:
            return False
        with self._io_lock:
            if self._pending_responses:
                response = self._pending_responses.pop(0)
                if isinstance(response, _DecodeFailure):
                    raise response.error
                return response
            self._check_available()
            if not self.queue.poll(0.1):
                return False
            msg = self.queue.get()
            if isinstance(msg, RemoteWorkerDeath):
                self._record_worker_death_locked(msg)
                raise self._worker_death.to_exception()
            return msg

    def peek_worker_error(self) -> Optional[BaseException]:
        """Read a terminal worker failure without consuming the monitor notification."""
        death = self._worker_death
        if death is not None:
            return death.to_exception()
        return self._read_worker_error(consume=False)

    def check_worker_error(self) -> Optional[BaseException]:
        """Deliver the worker failure to the monitor once."""
        return self._read_worker_error(consume=True)

    def _scan_worker_errors_locked(self, deadline: float | None = None) -> None:
        """Buffer synchronous replies in order while looking for a death."""
        while self._worker_death is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Remote MPI health scan timed out")
            if not self.queue.poll(0):
                return
            try:
                if deadline is None:
                    msg = self.queue.get()
                else:
                    msg = self.queue.get(timeout=0)
            except (Empty, zmq.ZMQError):
                if deadline is None:
                    return
                raise
            except Exception as error:
                # The socket consumed this frame before decoding failed.
                self._pending_responses.append(_DecodeFailure(error))
                if deadline is not None:
                    raise
                continue
            if isinstance(msg, RemoteWorkerDeath):
                self._record_worker_death_locked(msg)
            else:
                self._pending_responses.append(msg)

    def _check_shutdown_health(self, deadline: float) -> None:
        """Check readable failures on the PAIR owner after rank zero's ACK."""
        self._check_available()
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._io_lock.acquire(timeout=remaining):
            raise TimeoutError("Remote MPI socket remained busy at shutdown")
        try:
            self._check_available()
            if (self._is_shutdown or self.queue.socket is None
                    or self.queue.socket.closed is True):
                raise RuntimeError("Remote MPI socket unavailable at shutdown")
            self._scan_worker_errors_locked(deadline)
            self._check_available()
            for response in self._pending_responses:
                if isinstance(response, _DecodeFailure):
                    raise response.error
            if time.monotonic() >= deadline:
                raise TimeoutError("Remote MPI health scan timed out")
        finally:
            self._io_lock.release()

    def _read_worker_error(self, *, consume: bool) -> Optional[BaseException]:
        if self._is_shutdown or not self._io_lock.acquire(blocking=False):
            return None
        try:
            self._scan_worker_errors_locked()
            if self._worker_death is not None and (
                    not consume or self._worker_death_unreported):
                if consume:
                    self._worker_death_unreported = False
                return self._worker_death.to_exception()
        except Exception as e:
            logger_debug(f"check_worker_error poll failed: {e}\n", "grey")
        finally:
            self._io_lock.release()
        return None

    def abort(self):
        self.shutdown()

    def shutdown(self, wait=True):
        # NOTE: We do NOT close the queue or mark as shutdown for the singleton instance.
        # The RemoteMpiCommSessionClient is a global singleton that's reused across multiple
        # LLM instances. Marking it as shutdown would prevent subsequent LLM instances from
        # using it. The connection stays open for the entire lifetime of the mgmn setup.
        logger_debug(
            "RemoteMpiCommSessionClient.shutdown() called (no-op for singleton)\n",
            "grey")

    def release_exit_joins(self):
        # Never wait for the remote socket while retiring the shared client.
        self._abandoned = True

    def shutdown_abort(self, grace: float = 60, reason=None):
        self.release_exit_joins()
        self.shutdown()


_BUILTIN_SUBMITS = (MpiPoolSession.submit, MpiCommSession.submit,
                    RemoteMpiCommSessionClient.submit)


class RemoteMpiCommSessionServer():
    """RemoteMpiCommSessionServer is a variant of MpiCommSession that is used to create a remote MPI pool.
    """

    def __init__(self,
                 hmac_key: bytes,
                 n_workers: int = 0,
                 addr: str = 'tcp://127.0.0.1:*',
                 comm=None,
                 is_comm: bool = False):
        # FIXME: this is a hack to avoid circular import, resolve later
        from tensorrt_llm.executor.ipc import ZeroMqQueue
        self.addr = addr
        self.queue = ZeroMqQueue((addr, hmac_key),
                                 is_server=True,
                                 socket_type=zmq.PAIR,
                                 use_hmac_encryption=True)
        self.comm = comm

        if self.comm is not None:
            self.session = MpiCommSession(n_workers=self.comm.Get_size(),
                                          comm=self.comm)
        elif is_comm:
            self.session = MpiCommSession(n_workers=n_workers)
        else:
            pool = MpiPoolSession(n_workers=n_workers)
            pool._owned_by_server = True
            self.session = pool

    @staticmethod
    def task_wrapper(client_sys_path: Tuple[str, ...], task: Callable[..., T],
                     /, *args, **kwargs) -> T:
        # Adopt the client's sys.path before the task runs, so objects it later
        # unpickles -- per-request payloads such as a caller-defined logits
        # processor -- can resolve their classes on this rank. Appending keeps
        # this process's own environment ahead of the client's; relative entries
        # are dropped because they would resolve against this process's working
        # directory rather than the client's.
        for path in client_sys_path:
            if os.path.isabs(path) and path not in sys.path:
                sys.path.append(path)
        logger_debug(
            f"MpiCommSession rank{mpi_rank()} with world_size {mpi_world_size()}\n",
            "green")
        logger_debug(
            f"MpiCommSession rank{mpi_rank()} start task [{task}] with args: {args} and kwargs: {kwargs}\n",
            "green")

        try:
            return task(*args, **kwargs)
        except Exception as e:
            print_colored(
                f"MpiCommSession rank{mpi_rank()} task [{task}] failed with exception: {e}\n",
                "red")
            traceback.print_exc()
            raise
        finally:
            logger_debug(
                f"MpiCommSession rank{mpi_rank()} task [{task}] finished\n",
                "green")
            # Let exceptions reach their futures even when a peer is stuck.
            # The server gates the next batch on completion of all futures.

    SHUTDOWN_ACK = "shutdown-ack"

    @staticmethod
    def _close_global_comm_executor(
            grace: float = 60.0,
            abort: Optional[Callable[[], None]] = None) -> None:
        """Release the shared COMM_WORLD ``MPICommExecutor`` so peers exit.

        The server's shutdown is the END of the MPI world's life, and it is
        the only place that can close the global executor:
        ``MpiCommSession.shutdown()`` deliberately leaves the shared pool
        running (multiple LLM instances reuse it), and the client-side
        session's shutdown is a no-op for the same reason. Without this
        close, the non-leader ranks stay blocked in ``MPICommExecutor``'s
        task loop after the client is gone, and the job ends only when
        something hard-kills it.

        ``__exit__`` joins the worker ranks, which can block forever if one
        is wedged (e.g. stranded in a collective by an asymmetric crash), so
        the join runs under a grace period with an ``Abort`` escalation --
        the same shape as ``MpiSession.shutdown_abort``.
        """
        executor = MPINodeState._global_comm_executor
        if executor is None:
            return
        MPINodeState._global_comm_executor = None
        MPINodeState._global_mpi_pool = None
        dispatcher = MPINodeState._global_rank0_dispatcher
        MPINodeState._global_rank0_dispatcher = None
        if dispatcher is not None:
            dispatcher.executor.shutdown(wait=False)
        if abort is None:
            abort = lambda: mpi4py.MPI.COMM_WORLD.Abort(1)  # noqa: E731

        closed = threading.Event()
        close_failed = threading.Event()

        def _close():
            try:
                executor.__exit__(None, None, None)
            except Exception as e:  # noqa: BLE001 - teardown must not raise
                logger.error(f"global MPICommExecutor close failed: {e!r}")
                close_failed.set()
            finally:
                closed.set()

        closer = threading.Thread(target=_close,
                                  name="MpiCommExecutorCloser",
                                  daemon=True)
        closer.start()
        if not closed.wait(grace):
            logger.critical(
                f"global MPICommExecutor did not close within {grace}s; "
                "calling MPI_Abort to free stuck ranks...")
            abort()
        elif close_failed.is_set():
            # A raised __exit__ means the executor did not cleanly release, so
            # peers can stay blocked in the task loop; the global refs are
            # already cleared, so nothing else will close them. Escalate the
            # same way a timeout does.
            logger.critical(
                "global MPICommExecutor close raised; calling MPI_Abort to "
                "free stuck ranks...")
            abort()

    def _shutdown_session(self, grace: float) -> None:
        """Close the server's world and bound the wait for its workers.

        MpiCommSession.shutdown deliberately leaves the shared COMM_WORLD pool
        alive for reuse. Only the server's final shutdown owns closing it.
        """
        if isinstance(self.session, MpiPoolSession):
            self.session._owned_by_server = True
        deadline = time.monotonic() + max(0.0, grace)

        def finish_failed_shutdown() -> None:
            if isinstance(self.session, MpiPoolSession):
                # Even a failed join can follow a clean manager disconnect.
                self.session.release_exit_joins()
                self.session._finish_server_shutdown(deadline)
            else:
                self.session.abort()

        if grace <= 0:
            finish_failed_shutdown()
            return
        uses_global_pool = (isinstance(self.session, MpiCommSession)
                            and self.session.mpi_pool is not None
                            and self.session.mpi_pool
                            is MPINodeState._global_mpi_pool)
        errors: list[BaseException] = []

        def shutdown() -> None:
            try:
                self.session.shutdown()
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=shutdown,
                                  name="RemoteMpiSessionShutdown",
                                  daemon=True)
        try:
            thread.start()
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        except BaseException:
            if isinstance(self.session, MpiPoolSession):
                finish_failed_shutdown()
            raise
        if thread.is_alive():
            logger.error(f"Remote MPI shutdown exceeded {grace}s")
            finish_failed_shutdown()
        elif errors:
            failure = RemoteWorkerDeath.from_exception(errors[0])
            logger.error(f"Remote MPI shutdown failed: {failure.exc_type}: "
                         f"{failure.message}")
            finish_failed_shutdown()
        else:
            # An interrupted join can return while ranks are still running.
            # This dedicated server owns the world and cannot leave it behind.
            if isinstance(self.session, MpiPoolSession):
                self.session._finish_server_shutdown(deadline)
            elif isinstance(self.session,
                            MpiCommSession) and self.session._is_abandoned():
                logger.error(
                    "Remote MPI world abandoned during shutdown; aborting")
                self.session.abort()
            elif uses_global_pool:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.session.abort()
                else:
                    self._close_global_comm_executor(grace=remaining,
                                                     abort=self.session.abort)

    def serve(self) -> None:
        """Handle completions and control messages without waiting on a rank.

        All socket operations run here, never in executor callbacks. Normal
        tasks are serialized by batch; a stop request can bypass that gate.
        """
        grace = _mgmn_shutdown_grace_seconds()
        # A disconnected client must not prevent world teardown. Allow a short
        # delivery window, including for the first worker-death notification.
        self.queue.socket.setsockopt(zmq.SNDTIMEO, 1000)
        self.queue.socket.setsockopt(zmq.LINGER, 1000)
        queued_tasks = deque()
        pending = []
        results = []
        sync = False
        first_error = None
        terminal_error = False
        drain_deadline = None
        stop_deadline = None

        def fail_session(error: BaseException) -> None:
            nonlocal first_error, terminal_error, drain_deadline
            first_error = error
            terminal_error = True
            queued_tasks.clear()
            self.queue.put(RemoteWorkerDeath.from_exception(error))
            # Allow the client to request stop after it receives the frame.
            # A synchronous failure can already have started a shorter drain.
            if drain_deadline is None:
                drain_deadline = time.monotonic() + grace

        try:
            while True:
                for future in pending[:]:
                    if not future.done():
                        continue
                    pending.remove(future)
                    # Inspect stored worker failures without raising them here;
                    # server-local interrupts must still propagate normally.
                    error = (CancelledError()
                             if future.cancelled() else future.exception())
                    if error is None:
                        results.append(future.result())
                    else:
                        logger.error(f"Remote MPI worker failed: {error!r}")
                        if first_error is None:
                            if sync:
                                # A synchronous task owns one exception response.
                                first_error = error
                                self.queue.put(error)
                                drain_deadline = time.monotonic() + grace
                            else:
                                fail_session(error)

                if pending and not terminal_error:
                    failure = check_batch_error(self.session, pending)
                    if failure is not None:
                        fail_session(failure)

                if terminal_error:
                    if (stop_deadline is not None
                            or time.monotonic() >= drain_deadline):
                        raise RuntimeError("Remote MPI asynchronous task failed"
                                           ) from first_error
                elif drain_deadline is not None and pending:
                    if time.monotonic() >= drain_deadline:
                        error = RuntimeError(
                            "MPI workers did not drain after a task failure")
                        cause = first_error
                        if queued_tasks:
                            fail_session(error)
                        raise error from cause

                if not pending and not terminal_error:
                    if sync and first_error is None:
                        self.queue.put(results)
                    # Results and error state belong to a single submitted batch.
                    results = []
                    sync = False
                    first_error = None
                    drain_deadline = None
                    if queued_tasks:
                        if (stop_deadline is not None
                                and time.monotonic() >= stop_deadline):
                            raise RuntimeError(
                                "Remote MPI shutdown deadline expired")
                        message = queued_tasks.popleft()
                        try:
                            pending = list(
                                self.session.submit(self.task_wrapper,
                                                    message.sys_path,
                                                    message.task, *message.args,
                                                    **message.kwargs))
                            if len(pending) != self.session.n_workers:
                                raise RuntimeError(
                                    "Incomplete MPI worker submission")
                        except BaseException as error:
                            if (message.sync and isinstance(error, Exception)
                                    and not isinstance(error, CancelledError)
                                    and is_pre_dispatch_failure(
                                        error, self.session)
                                    and not self.session._is_abandoned()
                                    and not getattr(self.session,
                                                    "_shutting_down", False)
                                    and self.session.mpi_pool is not None):
                                self.queue.put(
                                    _RemoteRefusal(
                                        RemoteWorkerDeath.from_exception(
                                            error)))
                                continue
                            # No futures may exist. Notify all queued clients and
                            # keep the stop channel open without replaying the task.
                            fail_session(error)
                            if not isinstance(error, Exception):
                                raise
                            continue
                        sync = message.sync

                if stop_deadline is not None:
                    if not pending and not queued_tasks:
                        break
                    if time.monotonic() >= stop_deadline:
                        raise RuntimeError(
                            "Remote MPI shutdown deadline expired")
                    # Keep servicing reconnecting stop clients while the
                    # original shutdown deadline bounds the worker drain.

                # Keep receiving stop requests even while workers are stuck.
                # Other requests wait until every future in the batch is done.
                if self.queue.poll(0.1):
                    message = self.queue.get()
                    if message is None:
                        self.queue.put_noblock(self.SHUTDOWN_ACK, retry=2)
                        if stop_deadline is None:
                            stop_deadline = time.monotonic() + grace
                    elif stop_deadline is None and not terminal_error:
                        queued_tasks.append(message)
        finally:
            try:
                deadlines = [
                    deadline for deadline in (drain_deadline, stop_deadline)
                    if deadline is not None
                ]
                if deadlines:
                    grace = max(0.0,
                                min(grace,
                                    min(deadlines) - time.monotonic()))
                self._shutdown_session(grace)
            finally:
                self.queue.close()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def find_free_ipc_addr() -> str:
    import os
    import tempfile
    import uuid
    return f'ipc://{os.path.join(tempfile.gettempdir(), "rpc_" + str(uuid.uuid4()))}'


def get_mpi_world_size() -> int:
    # avoid cyclic import
    from .utils import get_spawn_proxy_process_env

    # If the proxy process is spawned, the MPI-related env will be cleaned in the proxy process, thus we made another env for the mpi_world_size
    if get_spawn_proxy_process_env():
        return int(os.getenv("tllm_mpi_size") or 1)
    else:
        return mpi_world_size()


def split_mpi_env(mpi_env_keys: List[str] | None = None) -> Tuple[dict, dict]:
    """Splits the environment variables into MPI-related and non-MPI-related dictionaries.

    Args:
        mpi_env_keys: Additional environment variables to be considered as MPI-related.

    Returns:
        Tuple[dict, dict]: (non_mpi_env, mpi_env)
            - non_mpi_env: Environment dictionary without MPI-related variables
            - mpi_env: Environment dictionary containing only MPI-related variables
    """
    current_env = os.environ.copy()

    # Identify MPI-related variables
    mpi_vars = set(
        itertools.chain([
            var for var in current_env if var.startswith((
                'MPI_',
                'OMPI_',
                'PMIX_',
                'PMI_',
                'OMPI_',
                'PMIX_',
                'PMI_',
                'SLURM_',
                'MPI_',
                'UCX_',
                'I_MPI_',
                'HYDRA_',
                'KMP_',
                'MPICH_',
                'MV2_',
                'CRAY_',
            ))
        ], mpi_env_keys or []))

    # Split into two dictionaries
    non_mpi_env = {k: v for k, v in current_env.items() if k not in mpi_vars}
    mpi_env = {k: v for k, v in current_env.items() if k in mpi_vars}

    return non_mpi_env, mpi_env
