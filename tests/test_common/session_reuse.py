# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Automatic MPI session reuse for bare ``LLM(...)`` tests — zero test changes.

Instead of destroying its ``MpiPoolSession`` at ``LLM`` shutdown, the pool is
returned to a per-size cache and handed to the NEXT bare ``LLM(...)`` of the
same size, saving the ~50-65s worker spawn+import per reuse. This delivers the
same reuse the explicit fixtures in this PR provide, but through shared test
infrastructure only: no test signature changes, no wrapper functions.

Pool isolation and reuse rules:
- size mismatch            -> incompatible cached pools drained before handout
- env/sys.path mismatch    -> cached pool retired (workers froze that state
                              at spawn; a stale pool would silently miss it)
- RPC-owned pools          -> private, never cached; their construction seam
                              drains the cache first
- LLM tests using RPC      -> require ``private_mpi_session``: LLM creates its
                              pool before the RPC executor, bypassing the RPC
                              construction seam. Reused IPC workers have
                              thread-local allreduce state incompatible with
                              RPC's rank-0 engine-setup thread.
- child processes          -> a test starting one drains the cache first:
                              the child cannot use cached pools but shares
                              their GPUs (nvidia-smi is exempt; os.fork and
                              os.posix_spawn are not intercepted)
- tests passing their own ``_mpi_session`` (the explicit fixtures) -> never
  reach the patched seam
- ``@pytest.mark.private_mpi_session`` -> explicit opt-out: the cache is
  drained and the test gets an untracked fresh pool
- torch.compile tests      -> private pool; the process-global Userbuffers
                              Manager assumes one Engine per process
- use-count cap            -> pool retired after N handouts (default 16),
                              bounding worker state accumulation
- a test failed while the pool was checked out -> retired when returned, never
  cached again (the failure fence in ``session_reuse_hooks`` drains only
  cached pools; a fixture's LLM still holds its pool then)

Between eligible handouts every worker runs a health probe and defensive
torch.compile/Dynamo reset (exactly once per worker, barrier-pinned:
``grouped_test_utils.submit_sync_per_worker``). Handover cannot race the
previous worker's GPU-memory release: every pool these layers build is
constructed with ``wait_shutdown=True``, so its shutdown blocks until the
workers actually exited.

Cache misses (first pool of a size, post-drain rebuild, post-retire
replacement) take a shadow pool pre-spawned by the session-prefetch layer
when it is wired (``_prefetcher``), hiding the ~50s spawn; each miss restocks
one shadow for the next.

Enable/disable with ``TRTLLM_TEST_REUSE_SESSION`` (default on; ``0`` disables).
Disabled under pytest-xdist workers (parallel tests would multiply live pools).
"""

import inspect
import os
import sys
import threading
import time
from typing import Protocol

# The spawn snapshot is shared with the session-prefetch layer (both hand a
# live pool to a test that did not spawn it — same invariant).
from test_common._session_utils import _isinstance_transparent_shim, _spawn_snapshot
from test_common.grouped_test_utils import reset_worker_torch_compile_state, submit_sync_per_worker

# The only places in the library that construct MpiPoolSession for a bare
# LLM(...); tests passing their own _mpi_session never reach these lines.
_PATCH_TARGETS = (
    "tensorrt_llm.llmapi.engine_client.proxy",
    "tensorrt_llm.llmapi.llm",
)
# RPC executors that construct their own pool use a drain-then-build factory.
# LLM creates its pool earlier and needs the per-test opt-out described above
# to avoid carrying IPC thread-local state into RPC engine setup.
_RPC_PATCH_TARGET = "tensorrt_llm.llmapi.engine_client.rpc_proxy"
_ALL_PATCH_TARGETS = _PATCH_TARGETS + (_RPC_PATCH_TARGET,)


_RETIRE_THREADS: list[threading.Thread] = []
_RETIRE_LOCK = threading.Lock()
# Graceful-shutdown bound of a retired pool, as drain()'s default timeout is
# for a cached one: past it, the pool's recorded workers are SIGKILLed.
_RETIRE_TIMEOUT_S = 60.0


class _PoolSession(Protocol):
    _reuse_worker_pids: tuple[tuple[int, bytes | None], ...]

    def shutdown(self) -> None: ...

    def release_exit_joins(self) -> None: ...


def _escalation_windows(timeout: float) -> tuple[float, float]:
    """The SIGKILL reap window and the exit-join release window after ``timeout``."""
    return min(max(timeout, 1.0), 5.0), min(max(timeout, 1.0), 30.0)


def _safe_log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass


def _reap_retires(timeout: float | None = None) -> None:
    """Join in-flight retire threads (bounded); no-op when none are running.

    A retired pool's workers hold their (full-model) GPU memory until they
    exit; the retire thread blocks on that exit (``wait_shutdown=True``), but
    it is a BACKGROUND thread — the test hot path never waits on it. Before
    an instant cached-pool handover, joining in-flight retires is what makes
    the handover safe against a corpse still releasing (e.g. the duplicate
    retired by ``_release`` moments earlier); every other path spawns fresh
    (~50s), which outlasts the release naturally. Also called at drain
    rendezvous points so disposals cannot leak past the session.

    Each retire bounds its own shutdown (``_escalate_pool_shutdowns``), so the
    default join outlasts that whole escalation: a handover cannot race
    workers that a retire was still about to kill.
    """
    if timeout is None:
        timeout = _RETIRE_TIMEOUT_S + sum(_escalation_windows(_RETIRE_TIMEOUT_S)) + 5.0
    with _RETIRE_LOCK:
        in_flight = list(_RETIRE_THREADS)
    for t in in_flight:
        t.join(timeout=timeout)
        if t.is_alive():
            _safe_log(
                f"[session-reuse] WARNING: pool retirement did not finish within {timeout:g}s"
            )
    with _RETIRE_LOCK:
        for t in in_flight:
            if not t.is_alive() and t in _RETIRE_THREADS:
                _RETIRE_THREADS.remove(t)


def _worker_start_time(pid: int) -> bytes | None:
    """Read a worker's kernel start time without loading TRT-LLM eagerly."""
    from tensorrt_llm.executor.mpi_session import _process_start_time

    return _process_start_time(pid)


def _kill_recorded_workers(real: _PoolSession) -> int:
    """SIGKILL this pool's recorded workers, guarded against PID reuse.

    Where the kernel supports it, the signal goes through a pidfd. Opening the
    pidfd binds this loop to one exact process, so the start-time recheck below
    it can no longer be invalidated by the PID being recycled before the signal
    lands. Without pidfd the start-time recheck alone still guards the kill: that
    leaves a microsecond-wide window, but this is the path that reaps wedged
    workers, so refusing to signal at all would strand them on exactly the
    platforms the reaper exists for.
    """
    import signal

    send_via_pidfd = getattr(signal, "pidfd_send_signal", None)
    open_pidfd = getattr(os, "pidfd_open", None)

    killed = 0
    for pid, start_time in getattr(real, "_reuse_worker_pids", ()):
        if start_time is None:
            continue
        handle = None
        if send_via_pidfd is not None and open_pidfd is not None:
            try:
                handle = open_pidfd(pid)
            except (OSError, ValueError):
                handle = None
        try:
            # Recheck identity AFTER pinning the handle: only kill if the
            # process at this PID is still the worker recorded at spawn.
            if _worker_start_time(pid) != start_time:
                continue
            try:
                if handle is not None:
                    send_via_pidfd(handle, signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError, OSError):
                pass
        finally:
            if handle is not None:
                os.close(handle)
    return killed


def _recorded_workers_exited(real: _PoolSession, deadline: float) -> bool:
    """Wait until ``deadline`` for this pool's recorded workers to exit."""
    for pid, start_time in getattr(real, "_reuse_worker_pids", ()):
        if start_time is None:
            continue
        while _worker_start_time(pid) == start_time:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
    return True


def _escalate_pool_shutdowns(
    pools: list[_PoolSession], threads: list[threading.Thread], timeout: float
) -> list[_PoolSession]:
    """Bound graceful shutdowns already running on ``threads``, one per pool.

    A shutdown that returns within ``timeout`` with its recorded workers gone
    stays graceful. Past ``timeout`` the recorded workers are SIGKILLed in two
    cases: the shutdown is still running, or it returned while they are still
    alive. The second is the dead-engine case: the pool was marked dead
    (``release_exit_joins``), so its shutdown only queues the stop and skips
    the executor join, the stop never reaches workers whose tasks never
    return, and the library stops waiting for their exit after 30s. Workers
    slower than that to exit land there too. Never starts a second
    ``shutdown()``.

    Returns the pools whose shutdown thread is still running at the end.
    """
    deadline = time.monotonic() + timeout
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))

    wedged, lingering = [], []
    for pool, thread in zip(pools, threads):
        if thread.is_alive():
            wedged.append((pool, thread))
        elif not _recorded_workers_exited(pool, deadline):
            lingering.append(pool)
    for pool, _ in wedged:
        killed = _kill_recorded_workers(pool)
        _safe_log(
            "[session-reuse] WARNING: pool shutdown did not finish within "
            f"{timeout:g}s; sent SIGKILL to {killed} recorded worker(s)"
        )
    for pool in lingering:
        killed = _kill_recorded_workers(pool)
        _safe_log(
            "[session-reuse] WARNING: pool shut down but its workers were still "
            f"alive after {timeout:g}s; sent SIGKILL to {killed} recorded worker(s)"
        )

    # Killing a wedged worker releases its GPU allocation, and lets the
    # already-running shutdown return if MPI reports the dead peers. Give
    # that original thread a short bounded reap window; never start a
    # concurrent second shutdown.
    # A lingering pool's shutdown already returned, so nothing else waits
    # for its killed workers to exit: wait here, so that the next pool does
    # not race their GPU-memory release.
    reap_window, release_window = _escalation_windows(timeout)
    reap_deadline = time.monotonic() + reap_window
    for _, t in wedged:
        t.join(timeout=max(0.0, reap_deadline - time.monotonic()))
    for pool in lingering:
        _recorded_workers_exited(pool, reap_deadline)

    still_alive = [(pool, thread) for pool, thread in wedged if thread.is_alive()]
    for pool, _ in still_alive:
        pool.release_exit_joins()

    # release_exit_joins() marks the pool dead. It cannot unpark a thread
    # already inside MPIPoolExecutor.shutdown(wait=True), which joins the
    # executor's manager thread directly, and by then the executor no
    # longer exposes that thread for the exit-join release either: the
    # thread finishes only if MPI reports the killed peers. Give it this
    # last bounded chance instead of returning immediately: drain runs
    # inside a test (RPC construction seam, opt-out setup, failure fence),
    # so a thread that terminates a moment later takes its transport
    # threads with it across the test boundary, and pytest-threadleak
    # charges the leak to whatever test happens to be running next.
    release_deadline = time.monotonic() + release_window
    for _, t in still_alive:
        t.join(timeout=max(0.0, release_deadline - time.monotonic()))

    return [pool for pool, thread in still_alive if thread.is_alive()]


def _prefetcher():
    """The session-prefetch singleton when that layer is wired, else None.

    Mirror of the prefetcher's own reuse probe: coordination goes through
    sys.modules so neither layer imports the other at module load (a suite
    wired with only one layer pays nothing for the other). The prefetcher
    yields the pool SEAMS to reuse; reuse in turn consumes prefetched
    shadows on its cache misses — the two layers compose, not compete.
    """
    mod = sys.modules.get("test_common.session_prefetcher")
    return getattr(mod, "PREFETCHER", None)


def _describe_mismatch(spawn_snap, now_snap, uses, max_uses):
    """One line naming WHY a cached pool cannot be handed out (observability)."""
    if uses >= max_uses:
        return f"lifetime cap reached ({uses}/{max_uses} uses)"
    spawn_env, spawn_path = spawn_snap
    now_env, now_path = now_snap
    changed = [k for k in set(spawn_env) | set(now_env) if spawn_env.get(k) != now_env.get(k)]
    if changed:
        return f"env changed since spawn: {sorted(changed)[:6]}"
    if spawn_path != now_path:
        added = [p for p in now_path if p not in spawn_path]
        removed = [p for p in spawn_path if p not in now_path]
        return f"sys.path changed since spawn: +{added[:3]} -{removed[:3]}"
    return "snapshot mismatch"


def _shutdown_nonblocking(real: _PoolSession) -> None:
    """Invoke ``real.shutdown(wait=False)`` synchronously.

    Falls back to ``real.shutdown()`` only for minimal test fakes whose
    ``shutdown`` signature accepts no ``wait`` parameter.
    """
    fn = real.shutdown
    try:
        sig = inspect.signature(fn)
        accepts_wait = "wait" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_wait = True
    if accepts_wait:
        fn(wait=False)
    else:
        fn()


class _ReusableSession:
    """A pool wrapper whose ``shutdown()`` returns it to the cache.

    Everything else delegates to the real ``MpiPoolSession``. ``shutdown_abort``
    marks the pool dead so a crashed pool is never handed out again.

    ``shutdown()`` retires the pool instead when a test failed while it was
    checked out: a class- or module-scoped LLM holds its pool across tests and
    returns it only at the scope's last teardown, after the failure fence in
    ``session_reuse_hooks`` has run, so the fence cannot reach it.
    """

    def __init__(self, real, cache):
        self._real = real
        self._cache = cache
        self._lock = threading.Lock()
        self._dead = False
        self._exit_joins_released = False
        self._released = False
        self._returned_to_cache = False
        self._inflight_submits = 0
        self._submit_failed = False
        self._submitted_futures = []
        self._failed_items_at_acquire = cache.failed_items

    def __getattr__(self, name):
        # Only fires for names NOT set on the wrapper (plain attribute reads
        # of _real/_cache/... resolve normally, no recursion hazard). Reads
        # after release stay delegated (harmless); destructive calls are
        # gated in submit()/submit_sync()/shutdown()/release_exit_joins()/
        # abandon()/shutdown_abort() below.
        return getattr(self.__dict__["_real"], name)

    def submit(self, *args, **kwargs):
        with self._lock:
            if self._released or self._dead:
                raise RuntimeError("MpiPoolSession is already shut down")
            self._inflight_submits += 1
        try:
            futures = self._real.submit(*args, **kwargs)
        except BaseException:
            with self._lock:
                self._inflight_submits -= 1
                self._submit_failed = True
            raise
        with self._lock:
            self._inflight_submits -= 1
            if isinstance(futures, (list, tuple)) and not self._released and not self._dead:
                self._submitted_futures.extend(futures)
        return futures

    def submit_sync(self, *args, **kwargs):
        submit_fn = getattr(self._real, "submit", None)
        if callable(submit_fn):
            futures = self.submit(*args, **kwargs)
            return [future.result() for future in futures]
        with self._lock:
            if self._released or self._dead:
                raise RuntimeError("MpiPoolSession is already shut down")
            self._inflight_submits += 1
        try:
            return self._real.submit_sync(*args, **kwargs)
        except BaseException:
            with self._lock:
                self._submit_failed = True
            raise
        finally:
            with self._lock:
                self._inflight_submits -= 1

    def _is_real_dead(self) -> bool:
        if (
            self._exit_joins_released
            or getattr(self._real, "_pool_dead", False)
            or getattr(self._real, "_abandoned", False)
        ):
            return True
        check_error = getattr(self._real, "check_worker_error", None)
        if callable(check_error):
            try:
                if check_error() is not None:
                    return True
            except Exception:
                return True
        return False

    def _future_state(self) -> tuple[bool, bool]:
        has_failed = False
        has_pending = False
        for fut in self._submitted_futures:
            done_fn = getattr(fut, "done", None)
            if not callable(done_fn):
                continue
            if not done_fn():
                has_pending = True
                continue
            cancelled_fn = getattr(fut, "cancelled", None)
            if callable(cancelled_fn) and cancelled_fn():
                has_failed = True
                break
            exc_fn = getattr(fut, "exception", None)
            if callable(exc_fn):
                try:
                    if exc_fn() is not None:
                        has_failed = True
                        break
                except BaseException:
                    has_failed = True
                    break
        return has_failed, has_pending

    def _retire_dead(self) -> None:
        try:
            self._real.release_exit_joins()
        finally:
            try:
                _shutdown_nonblocking(self._real)
            finally:
                self._cache._reap_dead_workers(self._real)

    def shutdown(self, *args, **kwargs):
        with self._lock:
            if self._dead or self._released:
                return
            real_dead = self._is_real_dead()
            has_failed, has_pending = self._future_state()
            dead = real_dead or has_failed
            has_inflight = self._inflight_submits > 0
            submit_failed = self._submit_failed
            test_failed = self._cache.failed_items > self._failed_items_at_acquire
            self._released = True
            self._submitted_futures.clear()
            if dead:
                self._dead = True
                self._exit_joins_released = True
                self._cache._forget(self._real)
                action = "retire_dead"
                reason = (
                    "submitted future failed before shutdown"
                    if has_failed and not real_dead
                    else "marked dead before shutdown"
                )
            elif has_pending or has_inflight or submit_failed:
                self._dead = True
                self._cache._forget(self._real)
                action = "retire_graceful"
                reason = (
                    "submit failed while pool was checked out"
                    if submit_failed
                    else "submitted futures still pending at shutdown"
                )
            elif test_failed:
                self._dead = True
                self._cache._forget(self._real)
                action = "retire_graceful"
                reason = "a test failed while it was checked out"
            elif self._cache._try_cache(self._real):
                self._returned_to_cache = True
                action = "cached"
                reason = ""
            else:
                self._dead = True
                action = "retire_duplicate"
                reason = ""

        if action == "retire_dead":
            _safe_log(f"[session-reuse] retiring pool: {reason}")
            self._retire_dead()
            return
        if action == "retire_graceful":
            _safe_log(f"[session-reuse] retiring pool: {reason}")
            self._cache._retire(self._real)
            return
        if action == "retire_duplicate":
            self._cache._retire(self._real)

    def release_exit_joins(self):
        with self._lock:
            if self._returned_to_cache:
                return None
            self._exit_joins_released = True
            self._cache._forget(self._real)
        return self._real.release_exit_joins()

    def abandon(self):
        with self._lock:
            if self._dead or self._released:
                return None
            self._dead = True
            self._exit_joins_released = True
            self._released = True
            self._submitted_futures.clear()
            self._cache._forget(self._real)
        self._retire_dead()
        return None

    def shutdown_abort(self, *args, **kwargs):
        with self._lock:
            if self._released:
                # The pool was already returned to the cache or claimed for
                # teardown: never kill a recycled pool or start a duplicate abort.
                return None
            self._dead = True
            self._submitted_futures.clear()
            self._cache._forget(self._real)
        return self._real.shutdown_abort(*args, **kwargs)


class SessionReuseCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._pools = {}  # n_workers -> MpiPoolSession
        self._patched = set()
        self._suspended = False
        # Failed test reports so far (session_reuse_hooks counts them): a pool
        # checked out across a failure is retired at shutdown, not cached.
        self.failed_items = 0

    @property
    def enabled(self) -> bool:
        if os.environ.get("PYTEST_XDIST_WORKER"):
            return False  # parallel workers would multiply live pools
        return os.environ.get("TRTLLM_TEST_REUSE_SESSION", "1").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    def is_active(self) -> bool:
        """Public probe for sibling layers: does reuse own the pool seams?

        The session prefetcher yields the ``MpiPoolSession`` seams when this
        returns True (reuse eliminates the respawn outright; prefetch could
        only hide it). Deliberately ignores ``_suspended``: a per-test
        cache bypass (``private_mpi_session``) does not change seam
        ownership.
        """
        return self.enabled

    @property
    def max_uses(self) -> int:
        return int(os.environ.get("TRTLLM_TEST_REUSE_MAX_USES", "16"))

    @staticmethod
    def _retire(real: _PoolSession, broken: bool = False) -> None:
        """Dispose of a pool in the background without blocking the test.

        Other retires (lifetime cap, stale env snapshot, duplicate cache
        slot, a test failed while the pool was checked out) use a graceful
        ``shutdown()``: idle workers exit cleanly, and killing MPI-spawned
        children abnormally can upset the MPI runtime in the parent process.
        A pool checked out across a failed test may belong to a dead engine
        whose workers never stop, and a retired pool is no longer cached, so
        no later ``drain()`` reaches it: the retire bounds that shutdown
        itself, as drain() does, and SIGKILLs the recorded workers only once
        ``_RETIRE_TIMEOUT_S`` has passed without them exiting.

        ``broken=True`` (failed health probe) means the workers may be wedged
        in a collective: a graceful shutdown would block forever and leak
        their GPU memory into subsequent tests, and ``shutdown_abort`` calls
        ``MPI_COMM_WORLD.Abort``, which kills the parent test process too.
        Instead SIGKILL the worker PIDs recorded at spawn (a discarded pool
        needs no graceful stop; the driver reclaims GPU memory on process
        death) and then reap the client side without joining the killed
        worker world, which would never complete: the pool is marked dead
        first (``release_exit_joins``, as ``MpiSession.abandon()`` does), so
        its shutdown skips the executor join and only waits for the exit.
        """
        timeout = _RETIRE_TIMEOUT_S

        def _shutdown() -> None:
            try:
                real.shutdown()
            except Exception:
                pass

        def _dispose() -> None:
            if broken:
                _kill_recorded_workers(real)
                real.release_exit_joins()
            # The one shutdown runs on its own thread so that this thread can
            # bound it; daemon for the same reason as drain()'s threads.
            shutdown = threading.Thread(
                target=_shutdown, name="session-reuse-shutdown", daemon=True
            )
            try:
                shutdown.start()
            except RuntimeError:
                try:
                    real.release_exit_joins()
                finally:
                    _shutdown_nonblocking(real)
                return
            if _escalate_pool_shutdowns([real], [shutdown], timeout):
                _safe_log(
                    "[session-reuse] WARNING: a retired pool's shutdown thread "
                    "remains after worker termination"
                )

        t = threading.Thread(target=_dispose, daemon=True, name="session-reuse-retire")
        # Track in-flight disposals atomically with thread start so concurrent
        # _reap_retires() / drain() callers cannot miss a running disposal.
        with _RETIRE_LOCK:
            try:
                t.start()
            except RuntimeError:
                started = False
            else:
                _RETIRE_THREADS.append(t)
                started = True
        if not started:
            if broken:
                _kill_recorded_workers(real)
            try:
                real.release_exit_joins()
            finally:
                _shutdown_nonblocking(real)

    @staticmethod
    def _reap_dead_workers(real: _PoolSession) -> None:
        """Defer worker reaping for a dead pool already stopped with ``shutdown(wait=False)``.

        Past ``_RETIRE_TIMEOUT_S``, any recorded worker still alive is SIGKILLed
        and waited on for the bounded reap window. If interpreter finalization
        rejects starting the reaper thread, skip deferred reaping rather than
        failing teardown after nonblocking shutdown has already run.
        """
        pids = getattr(real, "_reuse_worker_pids", ())
        if not any(start_time is not None for _, start_time in pids):
            return
        timeout = _RETIRE_TIMEOUT_S

        def _reap() -> None:
            deadline = time.monotonic() + timeout
            if _recorded_workers_exited(real, deadline):
                return
            killed = _kill_recorded_workers(real)
            _safe_log(
                "[session-reuse] WARNING: dead pool workers were still alive "
                f"after {timeout:g}s; sent SIGKILL to {killed} recorded worker(s)"
            )
            reap_window, _ = _escalation_windows(timeout)
            _recorded_workers_exited(real, time.monotonic() + reap_window)

        t = threading.Thread(target=_reap, daemon=True, name="session-reuse-reap")
        with _RETIRE_LOCK:
            try:
                t.start()
            except RuntimeError:
                return
            _RETIRE_THREADS.append(t)

    # ---- factory installed at the pool-creation seam ----

    def install_pool_factory_if_loaded(self) -> None:
        """Lazily patch the pool-creation seams (idempotent).

        Only patches target modules ALREADY imported by the test suite, so
        suites that never create MPI pools pay nothing — not even the
        tensorrt_llm import. Called from ``pytest_runtest_setup``.
        """
        if len(self._patched) == len(_ALL_PATCH_TARGETS):
            return  # fully installed: skip the env reads and module scan
        if not self.enabled:
            return
        pending = [n for n in _ALL_PATCH_TARGETS if n in sys.modules and n not in self._patched]
        if not pending:
            return
        from tensorrt_llm.executor.mpi_session import MpiPoolSession as real_cls

        cache = self

        def factory(n_workers, *args, **kwargs):
            if args or kwargs:  # unknown calling convention: stay out of the way
                print(
                    "[session-reuse] bypassing reuse: MpiPoolSession called with "
                    "unexpected arguments (library signature changed?)",
                    flush=True,
                )
                return real_cls(n_workers, *args, **kwargs)
            return cache.acquire(real_cls, n_workers)

        def rpc_factory(n_workers, *args, **kwargs):
            # Fires exactly when an RPC executor is constructed, whatever the
            # test is named — no name heuristics.
            cache.drain()
            if args or kwargs:
                return real_cls(n_workers, *args, **kwargs)
            # wait_shutdown: the private pool dies at LLM shutdown; block
            # there until its workers exited so the next pool (often handed
            # over instantly from the cache) cannot race the GPU release.
            return real_cls(n_workers=n_workers, wait_shutdown=True)

        for name in pending:
            mod = sys.modules[name]
            if getattr(mod, "MpiPoolSession", None) is real_cls:
                mod.MpiPoolSession = _isinstance_transparent_shim(
                    real_cls, rpc_factory if name == _RPC_PATCH_TARGET else factory
                )
            self._patched.add(name)

    # ---- cache operations ----

    def acquire(self, real_cls, n_workers):
        """Hand out a cached same-size pool (workers reset) or build one."""
        if self._suspended or not self.enabled:
            # Opt-out test (private_mpi_session) or the kill switch flipped
            # after the seams were patched: untracked fresh pool that the LLM
            # owns and destroys normally (wait_shutdown: its shutdown blocks
            # until the workers exited, so the next handover cannot race the
            # GPU-memory release).
            return real_cls(n_workers=n_workers, wait_shutdown=True)
        with self._lock:
            real = self._pools.pop(n_workers, None)
        # Idle pools of other sizes still hold GPU memory.
        self.drain()
        if real is not None:
            # Compare against the state FROZEN INTO the workers at spawn time:
            # if the current test expects different env/sys.path, the cached
            # workers would silently miss it.
            snap = _spawn_snapshot()
            if real._reuse_spawn_snapshot != snap or real._reuse_uses >= self.max_uses:
                print(
                    "[session-reuse] retiring cached pool: "
                    + _describe_mismatch(
                        real._reuse_spawn_snapshot,
                        snap,
                        real._reuse_uses,
                        self.max_uses,
                    ),
                    flush=True,
                )
                self._retire(real)  # stale worker state or lifetime cap
            else:
                try:
                    # An instant handover must not race a corpse still
                    # releasing its GPU memory. Retire threads block on the
                    # workers' exit (wait_shutdown=True) but run in the
                    # BACKGROUND, so join any in flight (a duplicate retired
                    # by _release moments ago held full model memory). No-op
                    # on the common path; every non-cached path spawns fresh
                    # (~50s), which outlasts the release naturally.
                    _reap_retires()
                    submit_sync_per_worker(real, reset_worker_torch_compile_state)
                    print(
                        f"[session-reuse] reusing {n_workers}-worker pool "
                        f"(use #{real._reuse_uses + 1})",
                        flush=True,
                    )
                    return _ReusableSession(real, self)
                except Exception as e:  # unhealthy pool: discard, build fresh
                    print(
                        f"[session-reuse] cached pool failed reset, rebuilding: {e}",
                        flush=True,
                    )
                    self._retire(real, broken=True)
        return _ReusableSession(self._spawn_fresh(real_cls, n_workers), self)

    def _spawn_fresh(self, real_cls, n_workers):
        """Obtain a cache-managed pool: prefetched if one is armed, else spawn.

        Every cache miss lands here (first pool of a size, post-drain
        rebuild, post-retire replacement). When the session-prefetch layer is
        wired, a shadow pool armed at the PREVIOUS miss is taken instantly —
        hiding the ~50s spawn the miss would otherwise pay — and a
        replacement shadow is armed for the next miss of this size. Without
        the prefetch layer (or on a shadow miss) the synchronous spawn is
        unchanged.

        The workers inherit the suite's environment unchanged, so checkpoint
        loading in a reused pool takes the same path as in production.
        wait_shutdown: shutdown of this pool blocks until its workers exited,
        so a successor cannot race the GPU-memory release.
        """
        snapshot = _spawn_snapshot()
        real = None
        prefetcher = _prefetcher()
        if prefetcher is not None:
            # A timeout must fail closed: starting a synchronous replacement
            # would create two MPI pools concurrently on the same allocation.
            # Unexpected prefetcher errors also propagate instead of silently
            # hiding lifecycle bugs behind a synchronous fallback.
            real = prefetcher.take(n_workers)
        if real is None:
            # One attempt gets the full worker-bootstrap deadline. If identity
            # collection still fails, unidentified workers may remain alive;
            # an immediate retry would overlap another MPI bootstrap with
            # them, so propagate the fail-closed error.
            real = real_cls(n_workers=n_workers, wait_shutdown=True)
        if prefetcher is not None:
            try:
                # Restock only after the current pool is ready. On a shadow
                # miss, scheduling before the synchronous spawn would make
                # two MPI pools bootstrap concurrently on the same GPUs.
                prefetcher.schedule_shadow(n_workers)
            except Exception:
                pass
        real._reuse_uses = 0
        real._reuse_spawn_snapshot = snapshot
        # (pid, start_time) per worker, recorded by the library at spawn
        # (wait_shutdown=True above). _retire uses them to SIGKILL wedged
        # workers; best effort — empty means graceful shutdown only.
        real._reuse_worker_pids = getattr(real, "_worker_identities", ())
        return real

    def _try_cache(self, real) -> bool:
        real._reuse_uses += 1
        with self._lock:
            prior = self._pools.get(real.n_workers)
            if prior is not None and prior is not real:
                return False
            self._pools[real.n_workers] = real
            return True

    def _release(self, real):
        if not self._try_cache(real):
            self._retire(real)  # a pool of this size is already cached

    def _forget(self, real):
        with self._lock:
            if self._pools.get(real.n_workers) is real:
                del self._pools[real.n_workers]

    def suspend(self, suspended: bool) -> None:
        """Bypass the cache for the current test (private_mpi_session)."""
        self._suspended = suspended

    def drain(self, timeout: float = 60.0, reason: str | None = None) -> None:
        """Shut down all cached pools in parallel (frees GPU/CPU footprint).

        Also reaps in-flight retire threads: drain runs at natural rendezvous
        points (failure fence, opt-out, session finish), so waiting here keeps
        disposals from leaking into subsequent handouts. The join is bounded
        for the same reason as below.
        """
        _reap_retires()
        with self._lock:
            pools, self._pools = list(self._pools.values()), {}
        if not pools:
            return
        if reason:
            print(f"[session-reuse] draining before {reason}", flush=True)

        threads = [
            # daemon: a wedged pool shutdown must not keep the interpreter
            # alive at exit (a non-daemon thread would hang the CI stage).
            threading.Thread(target=p.shutdown, name="session-reuse-drain", daemon=True)
            for p in pools
        ]
        for t in threads:
            t.start()

        # Bound the whole parallel drain, rather than waiting ``timeout`` for
        # every pool in sequence. A healthy shutdown remains graceful.
        leaked = _escalate_pool_shutdowns(pools, threads, timeout)
        if leaked:
            print(
                f"[session-reuse] WARNING: {len(leaked)} pool shutdown thread(s) "
                "remain after worker termination",
                flush=True,
            )
        else:
            print(f"[session-reuse] drained {len(pools)} cached pool(s)", flush=True)


REUSE = SessionReuseCache()
