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

import functools
import inspect
import os
import sys
import threading
import time
import weakref
from typing import Any, Callable, Protocol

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


_LOCK_STATE = threading.local()


def _lock_owned(lock: Any) -> bool:
    is_owned = getattr(lock, "_is_owned", None)
    return bool(is_owned()) if callable(is_owned) else False


class _SessionLockBox:
    """Cycle-free lock holder so cyclic GC never clears its weakref before ``__del__``."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.RLock()


_ACTIVE_LOCK_BOXES: dict[int, weakref.ReferenceType[_SessionLockBox]] = {}


def _drop_lock_box_ref(ref: weakref.ReferenceType[_SessionLockBox]) -> None:
    _ACTIVE_LOCK_BOXES.pop(id(ref), None)


def _active_lock_state() -> threading.local:
    """Return the thread-local lock/deferred state bound to the current thread."""
    return getattr(threading.current_thread(), "_reuse_lock_state", None) or _LOCK_STATE


def _bind_thread_lock_state(lock_state: threading.local) -> None:
    threading.current_thread()._reuse_lock_state = lock_state  # type: ignore[attr-defined]


def _track_lock(lock: Any) -> None:
    """Keep a strong thread-local reference to ``lock`` while held (cyclic-GC safe)."""
    state = _active_lock_state()
    tracked = getattr(state, "tracked_locks", None)
    if tracked is None:
        tracked = []
        state.tracked_locks = tracked
    if lock not in tracked:
        tracked.append(lock)


def _any_session_lock_owned() -> bool:
    tracked = getattr(_active_lock_state(), "tracked_locks", None)
    if tracked:
        alive = [lk for lk in tracked if _lock_owned(lk)]
        if len(alive) != len(tracked):
            tracked[:] = alive
        if alive:
            return True
    while True:
        try:
            refs = tuple(_ACTIVE_LOCK_BOXES.values())
            break
        except RuntimeError:
            continue
    for ref in refs:
        box = ref()
        if box is not None and _lock_owned(box.lock):
            return True
    return False


_ORPHANED_DEFERRED_LOCK = threading.RLock()
_ORPHANED_DEFERRED: list[Any] = []
_GLOBAL_FLUSH_COUNT = [0]


def _flush_count() -> int:
    return getattr(_active_lock_state(), "flush_count", 0)


def _global_flush_count() -> int:
    return _GLOBAL_FLUSH_COUNT[0]


def _defer_reentrant(fn: Callable[[], None], key: Any = None) -> None:
    state = _active_lock_state()
    pending = getattr(state, "deferred", None)
    if pending is None:
        pending = []
        state.deferred = pending
    pending.append((fn, key))


def _stash_orphaned_deferred(entries: list[Any], queue: list[Any] | None = None) -> None:
    if not entries:
        return
    target = _ORPHANED_DEFERRED if queue is None else queue
    with _ORPHANED_DEFERRED_LOCK:
        target.extend(entries)


def _flush_deferred_on_thread_exit(
    orphaned_queue: list[Any] | None = None,
    lock_state: threading.local | None = None,
) -> None:
    """Flush deferred finalizers before a helper thread exits; hand off leftovers.

    A background retire/reap thread holds ``_RETIRE_LOCK`` while running. If
    cyclic GC invokes another session's ``__del__`` on that thread, the
    re-entrant release lands in that thread's thread-local deferred queue.
    Flushing here (using the thread-local state captured at launch time as
    well as the current ``_LOCK_STATE``) runs it while the thread is still
    alive, and moving any remaining entries to ``orphaned_queue`` prevents
    them from vanishing when the thread exits or when a test fixture swaps
    module globals.
    """
    states: list[threading.local] = []
    if lock_state is not None:
        states.append(lock_state)
    active = _active_lock_state()
    if active not in states:
        states.append(active)
    if _LOCK_STATE not in states:
        states.append(_LOCK_STATE)
    try:
        for state in states:
            _flush_deferred(lock_state=state, orphaned_queue=orphaned_queue)
    finally:
        for state in states:
            leftover = getattr(state, "deferred", None)
            if leftover:
                state.deferred = []
                _stash_orphaned_deferred(list(leftover), queue=orphaned_queue)


def _run_deferred_callback(entry: Any, lock_state: threading.local | None = None) -> bool:
    state = _active_lock_state() if lock_state is None else lock_state
    if isinstance(entry, tuple) and len(entry) == 2:
        fn, key = entry
    else:
        fn, key = entry, None
    pending_before = len(getattr(state, "deferred", None) or ())
    global_before = (
        len(getattr(_LOCK_STATE, "deferred", None) or ()) if _LOCK_STATE is not state else 0
    )
    try:
        fn()
    except Exception as exc:
        _safe_log(f"[session-reuse] deferred finalizer release failed: {exc}")
        return True
    if key is None:
        return True
    pending_after = getattr(state, "deferred", None) or ()
    if any(
        isinstance(item, tuple) and len(item) == 2 and item[1] == key
        for item in pending_after[pending_before:]
    ):
        return False
    if _LOCK_STATE is not state:
        global_after = getattr(_LOCK_STATE, "deferred", None) or ()
        if any(
            isinstance(item, tuple) and len(item) == 2 and item[1] == key
            for item in global_after[global_before:]
        ):
            return False
    return True


def _flush_deferred(
    lock_state: threading.local | None = None,
    orphaned_queue: list[Any] | None = None,
) -> None:
    state = _active_lock_state() if lock_state is None else lock_state
    orphaned = _ORPHANED_DEFERRED if orphaned_queue is None else orphaned_queue
    if getattr(state, "flushing", False):
        return
    if not getattr(state, "deferred", None) and not orphaned:
        return
    batch: list[Any] | None = None
    lock_held = [False]
    try:
        state.flushing = True
        while True:
            pending = getattr(state, "deferred", None) or []
            if not pending and not orphaned:
                break
            batch = list(pending)
            state.deferred = []
            if orphaned:
                lock_held[0] = _ORPHANED_DEFERRED_LOCK.acquire()
                if orphaned:
                    (batch.extend(orphaned), orphaned.clear())
                (_ORPHANED_DEFERRED_LOCK.release(), lock_held.__setitem__(0, False))
            made_progress = False
            while batch:
                progressed = _run_deferred_callback(batch[0], lock_state=state)
                batch.pop(0)
                if progressed:
                    made_progress = True
                    state.flush_count = getattr(state, "flush_count", 0) + 1
                    lock_held[0] = _ORPHANED_DEFERRED_LOCK.acquire()
                    _GLOBAL_FLUSH_COUNT[0] += 1
                    (_ORPHANED_DEFERRED_LOCK.release(), lock_held.__setitem__(0, False))
            if not made_progress:
                break
        state.flushing = False
    finally:
        if lock_held[0]:
            (_ORPHANED_DEFERRED_LOCK.release(), lock_held.__setitem__(0, False))
        if batch and getattr(state, "deferred", None) is not batch:
            deferred = getattr(state, "deferred", None)
            if deferred is None:
                state.deferred = list(batch)
            else:
                deferred[:0] = batch
        state.flushing = False


class _OwnershipClaim:
    """Per-operation pool ownership handoff tracker (never shared across calls)."""

    __slots__ = (
        "claimed",
        "cached",
        "claim_done",
        "sync_done",
        "_needs_shutdown",
        "mark_shutdown",
    )

    def __init__(self) -> None:
        self.claimed = False
        self.cached = False
        self.claim_done: threading.Event | None = None
        self.sync_done: threading.Event | None = None
        self._needs_shutdown = [True]
        # Bound C list.clear so marking shutdown complete emits no Python line event.
        self.mark_shutdown = self._needs_shutdown.clear

    @property
    def needs_shutdown(self) -> bool:
        return bool(self._needs_shutdown)


def _release_claim_done_locked(claim: _OwnershipClaim | None) -> None:
    """Complete and deregister a claim-phase retirement event (caller holds ``_RETIRE_LOCK``)."""
    if claim is None:
        return
    done = claim.claim_done
    if done is None:
        return
    done.set()
    if done in _RETIRE_EVENTS:
        _RETIRE_EVENTS.remove(done)
    claim.claim_done = None


_RETIRE_THREADS: list[threading.Thread] = []
_RETIRE_THREAD_DONE: dict[threading.Thread, threading.Event] = {}
_RETIRE_THREAD_POOL: dict[threading.Thread, Any] = {}
_RETIRE_EVENTS: list[threading.Event] = []
# Pools whose cleanup/worker-reaping was interrupted or deferred when helper
# thread start failed outside interpreter finalization: (pool, needs_shutdown, broken).
_PENDING_REAP_POOLS: list[tuple[Any, bool, bool]] = []
_RETIRE_LOCK = threading.RLock()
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


class _ThreadHandoff:
    """Atomic caller/thread ownership handoff across ``Thread.start()`` interrupts."""

    __slots__ = ("_lock", "_thread_owns", "_caller_reclaimed")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread_owns = False
        self._caller_reclaimed = False

    def claim_for_thread(self) -> bool:
        """Claim ownership inside the launched thread; False if caller already reclaimed."""
        with self._lock:
            if self._caller_reclaimed:
                return False
            self._thread_owns = True
            return True

    def try_reclaim_for_caller(self) -> bool:
        """Reclaim ownership on the caller side if the thread has not claimed it yet."""
        with self._lock:
            if self._thread_owns:
                return False
            self._caller_reclaimed = True
            return True

    def is_reclaimed(self) -> bool:
        """Return whether the caller has reclaimed ownership."""
        with self._lock:
            return self._caller_reclaimed


def _enqueue_pending_reap_locked(
    real: Any,
    *,
    needs_shutdown: bool,
    broken: bool = False,
    queue: list[tuple[Any, bool, bool]] | None = None,
) -> None:
    """Record a pool for deferred bounded cleanup/reaping (caller holds ``_RETIRE_LOCK``)."""
    if sys.is_finalizing():
        return
    target = _PENDING_REAP_POOLS if queue is None else queue
    try:
        real._reuse_pending_reap = True
    except Exception:
        pass
    for idx, (existing, prev_shutdown, prev_broken) in enumerate(target):
        if existing is real:
            target[idx] = (
                real,
                prev_shutdown or needs_shutdown,
                prev_broken or broken,
            )
            return
    target.append((real, needs_shutdown, broken))


def _finalize_retire_event(
    done: threading.Event | None,
    on_locked: Callable[[], None] | None = None,
) -> None:
    """Run ``on_locked`` under ``_RETIRE_LOCK``, then always mark ``done`` set."""
    finalized = False
    try:
        with _RETIRE_LOCK:
            if on_locked is not None:
                on_locked()
            if done is not None:
                done.set()
                if done in _RETIRE_EVENTS:
                    _RETIRE_EVENTS.remove(done)
            finalized = True
    except BaseException:
        if not finalized:
            try:
                with _RETIRE_LOCK:
                    if on_locked is not None:
                        on_locked()
                    if done is not None:
                        done.set()
                        if done in _RETIRE_EVENTS:
                            _RETIRE_EVENTS.remove(done)
            finally:
                if done is not None:
                    done.set()
        raise


def _release_and_shutdown_nonblocking(
    pool: Any,
    *,
    on_start: Callable[[], None] | None = None,
    ignore_shutdown_error: bool = False,
) -> None:
    try:
        if ignore_shutdown_error:
            try:
                pool.release_exit_joins()
            except Exception:
                pass
        else:
            pool.release_exit_joins()
    finally:
        if ignore_shutdown_error:
            try:
                _shutdown_nonblocking(pool, on_start=on_start)
            except Exception:
                pass
        else:
            _shutdown_nonblocking(pool, on_start=on_start)


def _drain_pending_reap_pools(
    items: list[tuple[Any, bool, bool]],
    done: threading.Event,
    timeout: float,
) -> None:
    """Run bounded cleanup/worker-reaping for deferred pools; re-enqueue if interrupted.

    Shares one exit deadline and one post-SIGKILL reap window across the whole
    batch so concurrent ``_reap_retires()`` waiters cannot time out before the
    batch finishes.
    """
    batch_deadline = time.monotonic() + timeout
    reap_window, _ = _escalation_windows(timeout)
    remaining = list(items)
    lingering: list[tuple[Any, bool, bool]] = []
    try:
        for idx, (pool, needs_shutdown, broken) in enumerate(remaining):
            if not needs_shutdown:
                continue
            if broken:
                _kill_recorded_workers(pool)
            _release_and_shutdown_nonblocking(
                pool,
                on_start=functools.partial(remaining.__setitem__, idx, (pool, False, broken)),
                ignore_shutdown_error=True,
            )

        if sys.is_finalizing():
            remaining.clear()
        else:
            while remaining:
                entry = remaining[0]
                if not _recorded_workers_exited(entry[0], batch_deadline):
                    lingering.append(entry)
                remaining.pop(0)
            remaining = lingering
            lingering = []
            if remaining:
                for pool, _, _ in remaining:
                    _kill_recorded_workers(pool)
                post_kill_deadline = time.monotonic() + reap_window
                while remaining:
                    _recorded_workers_exited(remaining[0][0], post_kill_deadline)
                    remaining.pop(0)
        _finalize_retire_event(done)
    except BaseException:
        unreaped = lingering + remaining
        if not sys.is_finalizing() and unreaped:
            with _RETIRE_LOCK:
                for pool, needs_shutdown, broken in unreaped:
                    _enqueue_pending_reap_locked(pool, needs_shutdown=needs_shutdown, broken=broken)
        raise
    finally:
        if not done.is_set():
            _finalize_retire_event(done)


def _reap_retires(
    timeout: float | None = None,
    in_flight: tuple[list[threading.Thread], list[threading.Event]] | None = None,
) -> None:
    """Join in-flight retire threads and sync-fallback/drain events (bounded).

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
    reap_timeout = min(timeout, _RETIRE_TIMEOUT_S)
    waited_threads: set[threading.Thread] = set()
    waited_events: set[threading.Event] = set()
    while True:
        pending_items: list[tuple[_PoolSession, bool, bool]] = []
        pending_done: threading.Event | None = None
        flushed_before = _flush_count()
        try:
            if in_flight is None:
                with _RETIRE_LOCK:
                    in_flight_threads = [t for t in _RETIRE_THREADS if t not in waited_threads]
                    in_flight_events = [e for e in _RETIRE_EVENTS if e not in waited_events]
                    if _PENDING_REAP_POOLS:
                        pending_done = threading.Event()
                        _RETIRE_EVENTS.append(pending_done)
                        waited_events.add(pending_done)
                        pending_items = list(_PENDING_REAP_POOLS)
                        _PENDING_REAP_POOLS.clear()
                if not in_flight_threads and not in_flight_events and pending_done is None:
                    _flush_deferred()
                    if _flush_count() != flushed_before:
                        continue
                    return
            else:
                in_flight_threads, in_flight_events = in_flight
            waited_threads.update(in_flight_threads)
            waited_events.update(in_flight_events)
            for t in in_flight_threads:
                with _RETIRE_LOCK:
                    done = _RETIRE_THREAD_DONE.get(t)
                    esc_pool = _RETIRE_THREAD_POOL.get(t)
                wait_budget = reap_timeout if esc_pool is not None else timeout
                deadline = time.monotonic() + wait_budget
                try:
                    t.join(timeout=max(0.0, deadline - time.monotonic()))
                except RuntimeError:
                    # Thread may have been registered just before Thread._started was set
                    # (e.g. KeyboardInterrupt inside Thread.start()); fall back to done.wait().
                    pass
                if done is not None and not done.is_set():
                    done.wait(timeout=max(0.0, deadline - time.monotonic()))
                    try:
                        t.join(timeout=max(0.0, deadline - time.monotonic()))
                    except RuntimeError:
                        pass
                if esc_pool is not None and (
                    t.is_alive() or (done is not None and not done.is_set())
                ):
                    _escalate_pool_shutdowns([esc_pool], [t], 0.0, dones=[done])
                if t.is_alive() or (done is not None and not done.is_set()):
                    _safe_log(
                        f"[session-reuse] WARNING: pool retirement did not finish within {timeout:g}s"
                    )
            for ev in in_flight_events:
                if not ev.wait(timeout=timeout):
                    _safe_log(
                        f"[session-reuse] WARNING: pool retirement did not finish within {timeout:g}s"
                    )
            with _RETIRE_LOCK:
                for t in in_flight_threads:
                    done = _RETIRE_THREAD_DONE.get(t)
                    if (done is None or done.is_set()) and not t.is_alive():
                        if t in _RETIRE_THREADS:
                            _RETIRE_THREADS.remove(t)
                        _RETIRE_THREAD_DONE.pop(t, None)
                        _RETIRE_THREAD_POOL.pop(t, None)
                for ev in in_flight_events:
                    if ev.is_set() and ev in _RETIRE_EVENTS:
                        _RETIRE_EVENTS.remove(ev)
            if pending_done is not None:
                _drain_pending_reap_pools(pending_items, pending_done, reap_timeout)
            _flush_deferred()
        except BaseException:
            if (pending_items or pending_done is not None) and (
                pending_done is None or not pending_done.is_set()
            ):
                with _RETIRE_LOCK:
                    for pool, needs_shutdown, broken in pending_items:
                        _enqueue_pending_reap_locked(
                            pool, needs_shutdown=needs_shutdown, broken=broken
                        )
                    if pending_done is not None:
                        pending_done.set()
                        if pending_done in _RETIRE_EVENTS:
                            _RETIRE_EVENTS.remove(pending_done)
            raise
        if in_flight is not None:
            return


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
    pools: list[_PoolSession],
    threads: list[threading.Thread],
    timeout: float,
    dones: list[threading.Event | None] | None = None,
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
    done_list: list[threading.Event | None] = (
        list(dones) if dones is not None else [None] * len(threads)
    )

    def _still_running(thread: threading.Thread, done: threading.Event | None) -> bool:
        return thread.is_alive() or (done is not None and not done.is_set())

    def _wait_thread(
        thread: threading.Thread, done: threading.Event | None, deadline_ts: float
    ) -> None:
        try:
            thread.join(timeout=max(0.0, deadline_ts - time.monotonic()))
        except RuntimeError:
            pass
        if done is not None and not done.is_set():
            done.wait(timeout=max(0.0, deadline_ts - time.monotonic()))
            try:
                thread.join(timeout=max(0.0, deadline_ts - time.monotonic()))
            except RuntimeError:
                pass

    deadline = time.monotonic() + timeout
    for t, d in zip(threads, done_list):
        _wait_thread(t, d, deadline)

    wedged, lingering = [], []
    for pool, thread, done in zip(pools, threads, done_list):
        if _still_running(thread, done):
            wedged.append((pool, thread, done))
        elif not _recorded_workers_exited(pool, deadline):
            lingering.append(pool)
    for pool, _, _ in wedged:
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
    for _, t, d in wedged:
        _wait_thread(t, d, reap_deadline)
    for pool, _, _ in wedged:
        _recorded_workers_exited(pool, reap_deadline)
    for pool in lingering:
        _recorded_workers_exited(pool, reap_deadline)

    still_alive = [
        (pool, thread, done) for pool, thread, done in wedged if _still_running(thread, done)
    ]
    for pool, _, _ in still_alive:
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
    for _, t, d in still_alive:
        _wait_thread(t, d, release_deadline)

    return [pool for pool, thread, done in still_alive if _still_running(thread, done)]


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


def _finish_interrupted_mpi_shutdown(real: Any) -> None:
    """Complete teardown if ``MpiPoolSession.shutdown()`` was interrupted mid-claim.

    If a previous ``shutdown(wait=False)`` was interrupted after setting
    ``_shutting_down = True`` and before finishing executor teardown:
    - before entering ``try:`` -> ``mpi_pool`` is still non-None (even if
      ``release_exit_joins()`` already set ``_shutdown_done``);
    - inside ``try:`` before ``_shutdown_owned_executor`` completed ->
      ``finally:`` cleared ``mpi_pool`` and set ``_shutdown_done``, but
      ``_shutdown_pool`` still holds the executor and ``_shutdown_error``
      records the interrupting ``BaseException`` (e.g. ``KeyboardInterrupt``).
    A retry of ``real.shutdown(wait=False)`` returns early in both cases, so
    claim and shut down the underlying executor directly and clear the
    references so later retries remain idempotent.
    """
    if not getattr(real, "_shutting_down", False):
        return
    get_done = getattr(real, "_get_shutdown_done", None)
    done = get_done() if callable(get_done) else getattr(real, "_shutdown_done", None)
    get_lock = getattr(real, "_get_submit_lock", None)
    submit_lock = get_lock() if callable(get_lock) else None

    def _find_stranded_executor() -> Any:
        live_pool = getattr(real, "mpi_pool", None)
        saved_pool = getattr(real, "_shutdown_pool", None)
        err = getattr(real, "_shutdown_error", None)
        interrupted_by_base = isinstance(err, BaseException) and not isinstance(err, Exception)
        incomplete_done = done is not None and not done.is_set()
        if live_pool is not None:
            return live_pool
        if saved_pool is not None and (interrupted_by_base or incomplete_done):
            return saved_pool
        return None

    def _clear_stranded_refs() -> None:
        for attr in ("mpi_pool", "_shutdown_pool", "_shutdown_error"):
            if hasattr(real, attr):
                try:
                    setattr(real, attr, None)
                except Exception:
                    pass

    if submit_lock is not None:
        with submit_lock:
            mpi_pool = _find_stranded_executor()
    else:
        mpi_pool = _find_stranded_executor()

    if mpi_pool is None:
        return

    owned_shutdown = getattr(real, "_shutdown_owned_executor", None)
    pool_shutdown = getattr(mpi_pool, "shutdown", None)
    shutdown_finished = False
    try:
        if callable(owned_shutdown):
            owned_shutdown(mpi_pool, wait=False)
        elif callable(pool_shutdown):
            pool_shutdown(wait=False)
        shutdown_finished = True
    except Exception:
        shutdown_finished = True
    finally:
        if shutdown_finished:
            if submit_lock is not None:
                with submit_lock:
                    _clear_stranded_refs()
            else:
                _clear_stranded_refs()
    if done is not None and not done.is_set():
        try:
            done.set()
        except Exception:
            pass
    get_wait_done = getattr(real, "_get_shutdown_wait_done", None)
    wait_done = (
        get_wait_done() if callable(get_wait_done) else getattr(real, "_shutdown_wait_done", None)
    )
    if wait_done is not None and not wait_done.is_set():
        try:
            wait_done.set()
        except Exception:
            pass


def _shutdown_nonblocking(
    real: _PoolSession,
    on_start: Callable[[], None] | None = None,
) -> None:
    """Invoke ``real.shutdown(wait=False)`` synchronously.

    Falls back to ``real.shutdown()`` only for minimal test fakes whose
    ``shutdown`` signature accepts no ``wait`` parameter. ``on_start`` (if
    provided, and a C callable) runs on the same source line immediately
    after ``shutdown`` returns (or raises ``Exception``):
    - interrupts on any line outside ``shutdown`` invoke ``shutdown`` strictly
      once;
    - a ``BaseException`` (such as ``KeyboardInterrupt``) raised inside
      ``shutdown`` leaves ``on_start`` uncalled so recovery fails safe
      (at-least-once teardown; ``MpiPoolSession.shutdown`` is idempotent, and
      ``_finish_interrupted_mpi_shutdown`` finishes teardown if an earlier
      interrupt stranded ``_shutting_down = True`` with ``mpi_pool`` open).
    """
    _finish_interrupted_mpi_shutdown(real)
    fn: Any = real.shutdown
    try:
        sig = inspect.signature(fn)
        accepts_wait = "wait" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_wait = True
    try:
        if accepts_wait:
            (fn(wait=False), on_start() if on_start is not None else None)
        else:
            (fn(), on_start() if on_start is not None else None)
    except Exception:
        _finish_interrupted_mpi_shutdown(real)
        if on_start is not None:
            on_start()
        raise


def _run_sync_retire_fallback(
    real: _PoolSession,
    done: threading.Event | None,
    broken: bool = False,
    deadline: float | None = None,
    pending_queue: list[tuple[Any, bool, bool]] | None = None,
) -> None:
    """Synchronous retirement fallback when a helper thread cannot be started.

    Runs outside cache/wrapper locks. When ``done`` is provided (registered
    under ``_RETIRE_LOCK`` while holding ``cache._lock``), concurrent
    ``_reap_retires()`` callers wait until cleanup completes. Outside
    interpreter finalization, waits for recorded workers to exit (escalating
    to SIGKILL past ``deadline`` or ``_RETIRE_TIMEOUT_S``) before signaling
    completion.
    """
    needs_shutdown = [True]
    reap_completed = False
    event_finalized = False

    def _handoff_incomplete() -> None:
        if (not reap_completed or needs_shutdown) and not sys.is_finalizing():
            _enqueue_pending_reap_locked(
                real,
                needs_shutdown=bool(needs_shutdown),
                broken=broken and bool(needs_shutdown),
                queue=pending_queue,
            )

    def _stop_and_wait() -> None:
        nonlocal reap_completed
        try:
            if broken and not sys.is_finalizing():
                _kill_recorded_workers(real)
            _release_and_shutdown_nonblocking(real, on_start=needs_shutdown.clear)
        finally:
            if not sys.is_finalizing():
                wait_deadline = (
                    deadline if deadline is not None else time.monotonic() + _RETIRE_TIMEOUT_S
                )
                if not _recorded_workers_exited(real, wait_deadline):
                    _kill_recorded_workers(real)
                    reap_window, _ = _escalation_windows(_RETIRE_TIMEOUT_S)
                    _recorded_workers_exited(real, time.monotonic() + reap_window)
            reap_completed = True

    try:
        _stop_and_wait()
        _finalize_retire_event(done, on_locked=_handoff_incomplete)
        event_finalized = True
    finally:
        if not event_finalized:
            _finalize_retire_event(done, on_locked=_handoff_incomplete)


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
        self._lock_box = _SessionLockBox()
        self._lock = self._lock_box.lock
        self._dead = False
        self._exit_joins_released = False
        self._released = False
        self._returned_to_cache = False
        self._inflight_tokens: set[object] = set()
        self._submit_failed = False
        self._submitted_futures = []
        self._failed_items_at_acquire = cache.failed_items
        ref = weakref.ref(self._lock_box, _drop_lock_box_ref)
        _ACTIVE_LOCK_BOXES[id(ref)] = ref

    def __del__(self):
        # Safety net for wrappers dropped before the caller receives them
        # (for example, a KeyboardInterrupt on acquire()'s own return event).
        if getattr(self, "_released", True) or getattr(self._real, "_reuse_pending_reap", False):
            return
        if sys.is_finalizing():
            return
        try:
            self.shutdown()
        except Exception:
            pass

    @property
    def _inflight_submits(self) -> int:
        return len(self._inflight_tokens)

    def _is_reentrant(self) -> bool:
        return (
            _lock_owned(self._lock)
            or _any_session_lock_owned()
            or _lock_owned(self._cache._lock)
            or _lock_owned(_RETIRE_LOCK)
        )

    def __getattr__(self, name):
        # Only fires for names NOT set on the wrapper (plain attribute reads
        # of _real/_cache/... resolve normally, no recursion hazard). Reads
        # after release stay delegated (harmless); destructive calls are
        # gated in submit()/submit_sync()/shutdown()/release_exit_joins()/
        # abandon()/shutdown_abort() below.
        return getattr(self.__dict__["_real"], name)

    def submit(self, *args, **kwargs):
        def _run_submit():
            token = object()
            _track_lock(self._lock)
            try:
                with self._lock:
                    if self._released or self._dead:
                        raise RuntimeError("MpiPoolSession is already shut down")
                    self._inflight_tokens.add(token)
                futures = self._real.submit(*args, **kwargs)
                with self._lock:
                    if isinstance(futures, (list, tuple)) and not self._released and not self._dead:
                        self._submitted_futures.extend(futures)
                    self._inflight_tokens.discard(token)
                return futures
            except BaseException:
                with self._lock:
                    if token in self._inflight_tokens:
                        self._submit_failed = True
                        self._inflight_tokens.discard(token)
                raise

        try:
            return _run_submit()
        finally:
            if not self._is_reentrant():
                _flush_deferred()

    def submit_sync(self, *args, **kwargs):
        submit_fn = getattr(self._real, "submit", None)
        if callable(submit_fn):
            futures = self.submit(*args, **kwargs)
            return [future.result() for future in futures]

        def _run_submit_sync():
            token = object()
            _track_lock(self._lock)
            try:
                with self._lock:
                    if self._released or self._dead:
                        raise RuntimeError("MpiPoolSession is already shut down")
                    self._inflight_tokens.add(token)
                res = self._real.submit_sync(*args, **kwargs)
                with self._lock:
                    self._inflight_tokens.discard(token)
                return res
            except BaseException:
                with self._lock:
                    if token in self._inflight_tokens:
                        self._submit_failed = True
                        self._inflight_tokens.discard(token)
                raise

        try:
            return _run_submit_sync()
        finally:
            if not self._is_reentrant():
                _flush_deferred()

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

    def _retire_dead(self, claim: _OwnershipClaim | None = None) -> None:
        local_claim = claim if claim is not None else _OwnershipClaim()
        try:
            self._real.release_exit_joins()
        finally:
            self._cache._retire(self._real, nonblocking=True, claim=local_claim)

    def shutdown(self, *args, **kwargs):
        if self._is_reentrant():
            _defer_reentrant(self.shutdown, key=(id(self), "shutdown"))
            return
        action = ""
        reason = ""
        sync_fallback_done: threading.Event | None = None
        claim = _OwnershipClaim()

        def _handoff_to_cache_locked() -> None:
            nonlocal action, sync_fallback_done
            sync_done: threading.Event | None = None
            try:
                self._submitted_futures.clear()
                cached, sync_done = self._cache._try_cache_or_retire(self._real, claim=claim)
                if cached:
                    self._returned_to_cache = True
                    self._released = True
                    action = "cached"
                else:
                    self._dead = True
                    self._released = True
                    sync_fallback_done = sync_done
                    action = "retire_duplicate_sync" if sync_done is not None else "retired"
            except BaseException:
                pending_done = sync_done or claim.sync_done
                if pending_done is not None and not pending_done.is_set():
                    with _RETIRE_LOCK:
                        _enqueue_pending_reap_locked(self._real, needs_shutdown=True)
                        pending_done.set()
                        if pending_done in _RETIRE_EVENTS:
                            _RETIRE_EVENTS.remove(pending_done)
                    self._dead = True
                    self._released = True
                    sync_fallback_done = None
                elif claim.cached:
                    self._returned_to_cache = True
                    self._released = True
                elif claim.claimed or getattr(self._real, "_reuse_pending_reap", False):
                    self._dead = True
                    self._released = True
                raise

        def _claim_retire_locked(
            target_action: str,
            target_reason: str,
            *,
            mark_exit_joins: bool = False,
        ) -> None:
            nonlocal action, reason
            started = False
            try:
                started = True
                if mark_exit_joins:
                    self._exit_joins_released = True
                self._cache._forget_and_register_retire_event(self._real, claim)
                self._submitted_futures.clear()
                self._dead = True
                self._released = True
                action = target_action
                reason = target_reason
            except BaseException:
                if started:
                    self._dead = True
                    self._released = True
                    _finalize_retire_event(
                        claim.claim_done,
                        on_locked=lambda: _enqueue_pending_reap_locked(
                            self._real,
                            needs_shutdown=True,
                            broken=(target_action == "retire_dead"),
                        ),
                    )
                    claim.claim_done = None
                    claim.claimed = True
                raise

        _track_lock(self._lock)
        try:
            with self._lock:
                if self._dead or self._released:
                    return
                real_dead = self._is_real_dead()
                has_failed, has_pending = self._future_state()
                dead = real_dead or has_failed
                has_inflight = self._inflight_submits > 0
                submit_failed = self._submit_failed
                test_failed = self._cache.failed_items > self._failed_items_at_acquire
                if dead:
                    _claim_retire_locked(
                        "retire_dead",
                        "submitted future failed before shutdown"
                        if has_failed and not real_dead
                        else "marked dead before shutdown",
                        mark_exit_joins=True,
                    )
                elif has_pending or has_inflight or submit_failed:
                    _claim_retire_locked(
                        "retire_graceful",
                        "submit failed while pool was checked out"
                        if submit_failed
                        else "submitted futures still pending at shutdown",
                    )
                elif test_failed:
                    _claim_retire_locked(
                        "retire_graceful",
                        "a test failed while it was checked out",
                    )
                else:
                    _handoff_to_cache_locked()

            if action == "retire_dead":
                _safe_log(f"[session-reuse] retiring pool: {reason}")
                self._retire_dead(claim=claim)
                return
            if action == "retire_graceful":
                _safe_log(f"[session-reuse] retiring pool: {reason}")
                self._cache._retire(self._real, claim=claim)
                return
            if action == "retire_duplicate_sync":
                _run_sync_retire_fallback(self._real, sync_fallback_done)
        except BaseException:
            pending_done = sync_fallback_done or claim.sync_done
            if pending_done is not None and not pending_done.is_set():
                _finalize_retire_event(
                    pending_done,
                    on_locked=lambda: (
                        _enqueue_pending_reap_locked(self._real, needs_shutdown=True),
                        _release_claim_done_locked(claim),
                    ),
                )
                self._dead = True
                self._released = True
            elif action in ("retire_dead", "retire_graceful") and not claim.claimed:
                _finalize_retire_event(
                    claim.claim_done,
                    on_locked=lambda: _enqueue_pending_reap_locked(
                        self._real,
                        needs_shutdown=claim.needs_shutdown,
                        broken=(action == "retire_dead" and claim.needs_shutdown),
                    ),
                )
                claim.claim_done = None
                self._dead = True
                self._released = True
            elif claim.claim_done is not None:
                _finalize_retire_event(claim.claim_done)
                claim.claim_done = None
            raise
        finally:
            if not self._is_reentrant():
                _flush_deferred()

    def release_exit_joins(self):
        if self._is_reentrant():
            _defer_reentrant(self.release_exit_joins, key=(id(self), "release_exit_joins"))
            return None
        _track_lock(self._lock)
        try:
            with self._lock:
                if self._returned_to_cache:
                    return None
                self._exit_joins_released = True
                self._cache._forget(self._real)
            return self._real.release_exit_joins()
        finally:
            if not self._is_reentrant():
                _flush_deferred()

    def abandon(self):
        if self._is_reentrant():
            _defer_reentrant(self.abandon, key=(id(self), "abandon"))
            return None
        claimed = False
        claim = _OwnershipClaim()

        def _claim_abandon_locked() -> None:
            nonlocal claimed
            started = False
            try:
                if self._dead or self._released:
                    return
                started = True
                self._exit_joins_released = True
                self._submitted_futures.clear()
                self._cache._forget_and_register_retire_event(self._real, claim)
                self._dead = True
                self._released = True
                claimed = True
            except BaseException:
                if started:
                    self._dead = True
                    self._released = True
                    _finalize_retire_event(
                        claim.claim_done,
                        on_locked=lambda: _enqueue_pending_reap_locked(
                            self._real, needs_shutdown=True, broken=True
                        ),
                    )
                    claim.claim_done = None
                    claim.claimed = True
                raise

        _track_lock(self._lock)
        try:
            with self._lock:
                _claim_abandon_locked()
            if not claimed:
                return None
            self._retire_dead(claim=claim)
        except BaseException:
            if claimed and not claim.claimed:
                _finalize_retire_event(
                    claim.claim_done,
                    on_locked=lambda: _enqueue_pending_reap_locked(
                        self._real,
                        needs_shutdown=claim.needs_shutdown,
                        broken=claim.needs_shutdown,
                    ),
                )
                claim.claim_done = None
                self._dead = True
                self._released = True
            elif claim.claim_done is not None:
                _finalize_retire_event(claim.claim_done)
                claim.claim_done = None
            raise
        finally:
            if not self._is_reentrant():
                _flush_deferred()
        return None

    def shutdown_abort(self, *args, **kwargs):
        if self._is_reentrant():
            _defer_reentrant(
                lambda: self.shutdown_abort(*args, **kwargs), key=(id(self), "shutdown_abort")
            )
            return None
        claimed = False
        claim = _OwnershipClaim()
        abort_pending = [True]

        def _claim_abort_locked() -> None:
            nonlocal claimed
            started = False
            try:
                if self._released:
                    # The pool was already returned to the cache or claimed for
                    # teardown: never kill a recycled pool or start a duplicate abort.
                    return
                started = True
                self._cache._forget_and_register_retire_event(self._real, claim)
                self._dead = True
                self._released = True
                self._submitted_futures.clear()
                claimed = True
            except BaseException:
                if started:
                    self._dead = True
                    self._released = True
                    _finalize_retire_event(
                        claim.claim_done,
                        on_locked=lambda: _enqueue_pending_reap_locked(
                            self._real, needs_shutdown=True, broken=True
                        ),
                    )
                    claim.claim_done = None
                    abort_pending.clear()
                raise

        _track_lock(self._lock)
        try:
            with self._lock:
                _claim_abort_locked()
            if not claimed:
                return None
            result = (self._real.shutdown_abort(*args, **kwargs), abort_pending.clear())[0]
            _finalize_retire_event(claim.claim_done)
            claim.claim_done = None
            return result
        except BaseException:
            if claimed and abort_pending:
                _finalize_retire_event(
                    claim.claim_done,
                    on_locked=lambda: _enqueue_pending_reap_locked(
                        self._real, needs_shutdown=True, broken=True
                    ),
                )
                claim.claim_done = None
                self._released = True
            elif claim.claim_done is not None:
                _finalize_retire_event(claim.claim_done)
                claim.claim_done = None
            raise
        finally:
            if claim.claim_done is not None:
                _finalize_retire_event(claim.claim_done)
                claim.claim_done = None
            if not self._is_reentrant():
                _flush_deferred()


class SessionReuseCache:
    def __init__(self):
        self._lock = threading.RLock()
        self._pools = {}  # n_workers -> MpiPoolSession
        self._cache_version = 0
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
    def _start_retire(
        real: _PoolSession,
        broken: bool = False,
        claim: _OwnershipClaim | None = None,
        *,
        nonblocking: bool = False,
    ) -> threading.Event | None:
        """Start and register a background retirement thread.

        Returns ``None`` when the background thread was started and registered
        in ``_RETIRE_THREADS``. If ``Thread.start()`` raises ``RuntimeError``,
        registers a completion ``Event`` in ``_RETIRE_EVENTS`` under
        ``_RETIRE_LOCK`` and returns it so the caller runs
        ``_run_sync_retire_fallback`` outside locks while concurrent
        ``_reap_retires()`` callers wait for completion.
        """
        timeout = _RETIRE_TIMEOUT_S

        def _shutdown() -> None:
            try:
                if nonblocking:
                    _shutdown_nonblocking(real)
                else:
                    real.shutdown()
            except Exception:
                pass

        registered = False
        handoff = _ThreadHandoff()
        thread_done = threading.Event()
        fallback_done = threading.Event()
        # Bind the retirement containers active at launch time so a concurrent
        # test fixture swapping module globals cannot swallow this thread's
        # fallback tracking or deferred finalizers.
        pending_queue = _PENDING_REAP_POOLS
        retire_threads = _RETIRE_THREADS
        retire_thread_done = _RETIRE_THREAD_DONE
        retire_thread_pool = _RETIRE_THREAD_POOL
        orphaned_deferred = _ORPHANED_DEFERRED
        lock_state = _LOCK_STATE
        t: threading.Thread | None = None
        try:

            def _dispose() -> None:
                _bind_thread_lock_state(lock_state)
                if not handoff.claim_for_thread():
                    thread_done.set()
                    return
                shutdown_started = False
                fallback_owns_requeue = False
                completed = False
                shutdown: threading.Thread | None = None
                shutdown_done: threading.Event | None = None
                try:
                    if broken:
                        _kill_recorded_workers(real)
                        real.release_exit_joins()
                    shutdown_handoff = _ThreadHandoff()
                    shutdown_done = threading.Event()

                    def _run_shutdown() -> None:
                        _bind_thread_lock_state(lock_state)
                        if not shutdown_handoff.claim_for_thread():
                            assert shutdown_done is not None
                            shutdown_done.set()
                            return
                        shutdown_ok = False
                        try:
                            _shutdown()
                            shutdown_ok = True
                        finally:
                            try:
                                if not shutdown_ok:
                                    with _RETIRE_LOCK:
                                        _enqueue_pending_reap_locked(
                                            real,
                                            needs_shutdown=True,
                                            broken=broken or nonblocking,
                                            queue=pending_queue,
                                        )
                            finally:
                                try:
                                    _flush_deferred_on_thread_exit(
                                        orphaned_deferred, lock_state=lock_state
                                    )
                                finally:
                                    assert shutdown_done is not None
                                    shutdown_done.set()

                    # The one shutdown runs on its own thread so that this thread can
                    # bound it; daemon for the same reason as drain()'s threads.
                    shutdown = threading.Thread(
                        target=_run_shutdown, name="session-reuse-shutdown", daemon=True
                    )
                    try:
                        shutdown.start()
                    except RuntimeError:
                        if shutdown_handoff.try_reclaim_for_caller():
                            fallback_owns_requeue = True
                            _run_sync_retire_fallback(
                                real,
                                done=None,
                                broken=nonblocking,
                                pending_queue=pending_queue,
                            )
                            completed = True
                            return
                    except BaseException:
                        if not shutdown_handoff.try_reclaim_for_caller():
                            shutdown_started = True
                        raise
                    shutdown_started = True
                    if _escalate_pool_shutdowns([real], [shutdown], timeout, dones=[shutdown_done]):
                        _safe_log(
                            "[session-reuse] WARNING: a retired pool's shutdown thread "
                            "remains after worker termination"
                        )
                    completed = True
                except Exception as exc:
                    _safe_log(f"[session-reuse] background pool retirement failed: {exc}")
                finally:
                    try:
                        with _RETIRE_LOCK:
                            if not completed:
                                if (
                                    shutdown_started
                                    and shutdown is not None
                                    and shutdown_done is not None
                                    and not shutdown_done.is_set()
                                    and shutdown not in retire_threads
                                ):
                                    retire_threads.append(shutdown)
                                    retire_thread_done[shutdown] = shutdown_done
                                    retire_thread_pool[shutdown] = real
                                if not fallback_owns_requeue:
                                    _enqueue_pending_reap_locked(
                                        real,
                                        needs_shutdown=not shutdown_started,
                                        broken=(broken or nonblocking) and not shutdown_started,
                                        queue=pending_queue,
                                    )
                    finally:
                        try:
                            _flush_deferred_on_thread_exit(orphaned_deferred, lock_state=lock_state)
                        finally:
                            thread_done.set()

            t = threading.Thread(target=_dispose, daemon=True, name="session-reuse-retire")

            # Register BEFORE t.start() so even a KeyboardInterrupt inside
            # Thread.start()'s _started.wait() after the OS thread has spawned
            # cannot leave the retire thread untracked.
            def _start_locked() -> threading.Event | None:
                nonlocal registered
                try:
                    _RETIRE_THREADS.append(t)
                    _RETIRE_THREAD_DONE[t] = thread_done
                    t.start()
                    _release_claim_done_locked(claim)
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                    return None
                except RuntimeError:
                    if handoff.try_reclaim_for_caller():
                        if t in _RETIRE_THREADS:
                            _RETIRE_THREADS.remove(t)
                        _RETIRE_THREAD_DONE.pop(t, None)
                        if claim is not None and claim.claim_done is not None:
                            sync_ev = claim.claim_done
                            claim.sync_done = sync_ev
                            claim.claim_done = None
                            claim.claimed = True
                        else:
                            sync_ev = fallback_done
                            _RETIRE_EVENTS.append(sync_ev)
                            if claim is not None:
                                claim.sync_done = sync_ev
                                claim.claimed = True
                        registered = True
                        return sync_ev
                    _release_claim_done_locked(claim)
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                    return None
                except BaseException:
                    if handoff.try_reclaim_for_caller():
                        if t in _RETIRE_THREADS:
                            _RETIRE_THREADS.remove(t)
                        _RETIRE_THREAD_DONE.pop(t, None)
                        _enqueue_pending_reap_locked(
                            real, needs_shutdown=True, broken=broken or nonblocking
                        )
                    _release_claim_done_locked(claim)
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                    raise

            with _RETIRE_LOCK:
                return _start_locked()
        except BaseException:
            pending_sync = claim.sync_done if claim is not None else None
            if (
                not registered
                or (fallback_done in _RETIRE_EVENTS and not fallback_done.is_set())
                or (
                    pending_sync is not None
                    and pending_sync in _RETIRE_EVENTS
                    and not pending_sync.is_set()
                )
                or (claim is not None and claim.claim_done is not None)
            ):
                with _RETIRE_LOCK:
                    if t is None or handoff.is_reclaimed() or handoff.try_reclaim_for_caller():
                        if t is not None:
                            if t in _RETIRE_THREADS:
                                _RETIRE_THREADS.remove(t)
                            _RETIRE_THREAD_DONE.pop(t, None)
                        _enqueue_pending_reap_locked(
                            real, needs_shutdown=True, broken=broken or nonblocking
                        )
                    _release_claim_done_locked(claim)
                    if fallback_done in _RETIRE_EVENTS:
                        fallback_done.set()
                        _RETIRE_EVENTS.remove(fallback_done)
                    if pending_sync is not None and pending_sync in _RETIRE_EVENTS:
                        pending_sync.set()
                        _RETIRE_EVENTS.remove(pending_sync)
                if claim is not None:
                    claim.claimed = True
            raise

    @staticmethod
    def _retire(
        real: _PoolSession,
        broken: bool = False,
        claim: _OwnershipClaim | None = None,
        *,
        nonblocking: bool = False,
    ) -> None:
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
        local_claim = claim if claim is not None else _OwnershipClaim()
        sync_done: threading.Event | None = None
        try:
            sync_done = SessionReuseCache._start_retire(
                real, broken=broken, nonblocking=nonblocking, claim=local_claim
            )
            if sync_done is not None:
                _run_sync_retire_fallback(real, sync_done, broken=broken or nonblocking)
        except BaseException:
            pending_done = sync_done or local_claim.sync_done
            if pending_done is not None and not pending_done.is_set():
                _finalize_retire_event(
                    pending_done,
                    on_locked=lambda: (
                        _enqueue_pending_reap_locked(
                            real, needs_shutdown=True, broken=broken or nonblocking
                        ),
                        _release_claim_done_locked(local_claim),
                    ),
                )
                local_claim.claimed = True
            elif local_claim.claim_done is not None:
                _finalize_retire_event(
                    local_claim.claim_done,
                    on_locked=(
                        None
                        if local_claim.claimed
                        else lambda: _enqueue_pending_reap_locked(
                            real, needs_shutdown=True, broken=broken or nonblocking
                        )
                    ),
                )
                local_claim.claim_done = None
                local_claim.claimed = True
            raise
        finally:
            if claim is None and not _lock_owned(_RETIRE_LOCK):
                _flush_deferred()

    @staticmethod
    def _reap_dead_workers(
        real: _PoolSession,
        claim: _OwnershipClaim | None = None,
    ) -> None:
        """Defer worker reaping for a dead pool already stopped with ``shutdown(wait=False)``.

        Past ``_RETIRE_TIMEOUT_S``, any recorded worker still alive is SIGKILLed
        and waited on for the bounded reap window. If interpreter finalization
        rejects starting the reaper thread, skip deferred reaping rather than
        failing teardown after nonblocking shutdown has already run.
        """
        registered = False
        handoff = _ThreadHandoff()
        thread_done = threading.Event()
        pending_queue = _PENDING_REAP_POOLS
        orphaned_deferred = _ORPHANED_DEFERRED
        lock_state = _LOCK_STATE
        t: threading.Thread | None = None
        try:
            pids = getattr(real, "_reuse_worker_pids", ())
            if not any(start_time is not None for _, start_time in pids):
                registered = True
                if claim is not None:
                    claim.claimed = True
                return
            timeout = _RETIRE_TIMEOUT_S

            def _reap() -> None:
                _bind_thread_lock_state(lock_state)
                if not handoff.claim_for_thread():
                    thread_done.set()
                    return
                completed = False
                try:
                    deadline = time.monotonic() + timeout
                    if not _recorded_workers_exited(real, deadline):
                        killed = _kill_recorded_workers(real)
                        _safe_log(
                            "[session-reuse] WARNING: dead pool workers were still alive "
                            f"after {timeout:g}s; sent SIGKILL to {killed} recorded worker(s)"
                        )
                        reap_window, _ = _escalation_windows(timeout)
                        _recorded_workers_exited(real, time.monotonic() + reap_window)
                    completed = True
                except Exception as exc:
                    _safe_log(f"[session-reuse] background worker reaping failed: {exc}")
                finally:
                    try:
                        with _RETIRE_LOCK:
                            if not completed:
                                _enqueue_pending_reap_locked(
                                    real, needs_shutdown=False, queue=pending_queue
                                )
                    finally:
                        try:
                            _flush_deferred_on_thread_exit(orphaned_deferred, lock_state=lock_state)
                        finally:
                            thread_done.set()

            t = threading.Thread(target=_reap, daemon=True, name="session-reuse-reap")

            def _start_reap_locked() -> None:
                nonlocal registered
                try:
                    _RETIRE_THREADS.append(t)
                    _RETIRE_THREAD_DONE[t] = thread_done
                    t.start()
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                except RuntimeError:
                    if handoff.try_reclaim_for_caller():
                        if t in _RETIRE_THREADS:
                            _RETIRE_THREADS.remove(t)
                        _RETIRE_THREAD_DONE.pop(t, None)
                        _enqueue_pending_reap_locked(real, needs_shutdown=False)
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                except BaseException:
                    if handoff.try_reclaim_for_caller():
                        if t in _RETIRE_THREADS:
                            _RETIRE_THREADS.remove(t)
                        _RETIRE_THREAD_DONE.pop(t, None)
                        _enqueue_pending_reap_locked(real, needs_shutdown=False)
                    registered = True
                    if claim is not None:
                        claim.claimed = True
                    raise

            with _RETIRE_LOCK:
                _start_reap_locked()
        except BaseException:
            if not registered:
                with _RETIRE_LOCK:
                    if t is None or handoff.is_reclaimed() or handoff.try_reclaim_for_caller():
                        if t is not None:
                            if t in _RETIRE_THREADS:
                                _RETIRE_THREADS.remove(t)
                            _RETIRE_THREAD_DONE.pop(t, None)
                        _enqueue_pending_reap_locked(real, needs_shutdown=False)
                if claim is not None:
                    claim.claimed = True
            raise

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
        # Keep the active-pool ownership slot in the outer frame so every line
        # of ``_acquire_managed`` and ``_spawn_fresh`` — including their
        # ``return wrapper`` lines where CPython 3.12 places RETURN_VALUE
        # outside inner exception tables — is covered by one recovery handler.
        active: list[Any] = []
        pop_lock_held = [False]
        try:
            return self._acquire_managed(real_cls, n_workers, active, pop_lock_held)
        except BaseException:
            if pop_lock_held[0]:
                (self._lock.release(), pop_lock_held.__setitem__(0, False))
            if active:
                entry = active[-1]
                pool, drained, claim = entry[0], entry[1], entry[2]
                if len(entry) > 3:
                    wrapper = entry[3]
                    with wrapper._lock:
                        wrapper._released = True
                if pool is not None:
                    if not drained:
                        try:
                            self._release(pool)
                        except Exception as exc:
                            _safe_log(
                                f"[session-reuse] failed to restore pool after drain error: {exc}"
                            )
                            if not getattr(pool, "_reuse_pending_reap", False):
                                with _RETIRE_LOCK:
                                    _enqueue_pending_reap_locked(pool, needs_shutdown=True)
                    elif not claim.claimed and not getattr(pool, "_reuse_pending_reap", False):
                        with _RETIRE_LOCK:
                            _enqueue_pending_reap_locked(
                                pool,
                                needs_shutdown=claim.needs_shutdown,
                                broken=claim.needs_shutdown,
                            )
            raise

    def _acquire_managed(self, real_cls, n_workers, active: list[Any], pop_lock_held: list[bool]):
        retire_claim = _OwnershipClaim()
        # Idle pools of other sizes still hold GPU memory. Pop and record
        # ownership on the same line inside ``self._lock`` so any interrupt
        # during ``drain()``, reset, retirement, or wrapper handoff returns
        # the pool to cache management rather than orphaning its workers.
        try:
            pop_lock_held[0] = self._lock.acquire()
            if n_workers in self._pools:
                active.append([self._pools.pop(n_workers), False, retire_claim])
        finally:
            if pop_lock_held[0]:
                (self._lock.release(), pop_lock_held.__setitem__(0, False))
        self.drain()
        if active:
            active[-1][1] = True
            real = active[-1][0]
            # Compare against the state FROZEN INTO the workers at spawn time:
            # if the current test expects different env/sys.path, the cached
            # workers would silently miss it.
            snap = _spawn_snapshot()
            if real._reuse_spawn_snapshot != snap or real._reuse_uses >= self.max_uses:
                _safe_log(
                    "[session-reuse] retiring cached pool: "
                    + _describe_mismatch(
                        real._reuse_spawn_snapshot,
                        snap,
                        real._reuse_uses,
                        self.max_uses,
                    )
                )
                self._retire(real, claim=retire_claim)  # stale worker state or lifetime cap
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
                    _safe_log(
                        f"[session-reuse] reusing {n_workers}-worker pool "
                        f"(use #{real._reuse_uses + 1})"
                    )
                    active[-1].append(_ReusableSession(real, self))
                    return active[-1][-1]
                except Exception as e:  # unhealthy pool: discard, build fresh
                    _safe_log(f"[session-reuse] cached pool failed reset, rebuilding: {e}")
                    self._retire(real, broken=True, claim=retire_claim)
            active.clear()
        fresh = self._spawn_fresh(real_cls, n_workers, active=active)
        active[-1].append(_ReusableSession(fresh, self))
        return active[-1][-1]

    def _spawn_fresh(self, real_cls, n_workers, active: list[Any] | None = None):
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
        slot = active if active is not None else []
        fresh_claim = _OwnershipClaim()
        prefetcher = _prefetcher()
        if prefetcher is not None:
            # A timeout must fail closed: starting a synchronous replacement
            # would create two MPI pools concurrently on the same allocation.
            # Unexpected prefetcher errors also propagate instead of silently
            # hiding lifecycle bugs behind a synchronous fallback.
            slot.append([prefetcher.take(n_workers), True, fresh_claim])
            if slot[-1][0] is None:
                slot.pop()
        if not slot:
            # One attempt gets the full worker-bootstrap deadline. If identity
            # collection still fails, unidentified workers may remain alive;
            # an immediate retry would overlap another MPI bootstrap with
            # them, so propagate the fail-closed error.
            slot.append([real_cls(n_workers=n_workers, wait_shutdown=True), True, fresh_claim])
        real = slot[-1][0]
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

    def _try_cache_or_retire(
        self, real, claim: _OwnershipClaim | None = None
    ) -> tuple[bool, threading.Event | None]:
        """Cache ``real`` if its size slot is free, else register retirement under ``self._lock``.

        Returns ``(cached, sync_fallback_done)``. Registering the duplicate's
        retirement (background thread or sync-fallback event) before releasing
        ``self._lock`` guarantees that concurrent ``acquire()`` / ``drain()``
        callers see the duplicate before handing out or finishing the retained pool.
        """
        if _lock_owned(self._lock) or _lock_owned(_RETIRE_LOCK):
            _defer_reentrant(lambda: self._release(real), key=(id(self), "release", id(real)))
            return False, None
        if getattr(real, "_reuse_pending_reap", False):
            return False, None
        result: tuple[bool, threading.Event | None] | None = None
        local_claim = claim if claim is not None else _OwnershipClaim()

        def _cache_or_retire_locked() -> None:
            nonlocal result
            dup_sync_done: threading.Event | None = None
            try:
                prior = self._pools.get(real.n_workers)
                if prior is not None and prior is not real:
                    dup_sync_done = self._start_retire(real, claim=local_claim)
                    result = (False, dup_sync_done)
                else:
                    self._pools[real.n_workers] = real
                    self._cache_version += 1
                    local_claim.cached = True
                    local_claim.claimed = True
                    result = (True, None)
            except BaseException:
                pending_done = dup_sync_done or local_claim.sync_done
                if pending_done is not None and not pending_done.is_set():
                    with _RETIRE_LOCK:
                        _enqueue_pending_reap_locked(real, needs_shutdown=True)
                        pending_done.set()
                        if pending_done in _RETIRE_EVENTS:
                            _RETIRE_EVENTS.remove(pending_done)
                    local_claim.claimed = True
                    result = None
                elif self._pools.get(real.n_workers) is real:
                    local_claim.cached = True
                    local_claim.claimed = True
                elif not local_claim.claimed:
                    with _RETIRE_LOCK:
                        _enqueue_pending_reap_locked(real, needs_shutdown=True)
                    local_claim.claimed = True
                raise

        try:
            real._reuse_uses += 1
            with self._lock:
                _cache_or_retire_locked()
            assert result is not None
            return result
        except BaseException:
            pending_done = (
                result[1]
                if result is not None and not result[0] and result[1] is not None
                else local_claim.sync_done
            )
            if pending_done is not None and not pending_done.is_set():
                with _RETIRE_LOCK:
                    _enqueue_pending_reap_locked(real, needs_shutdown=True)
                    pending_done.set()
                    if pending_done in _RETIRE_EVENTS:
                        _RETIRE_EVENTS.remove(pending_done)
                local_claim.claimed = True
            elif not local_claim.claimed:
                with _RETIRE_LOCK:
                    _enqueue_pending_reap_locked(real, needs_shutdown=True)
                local_claim.claimed = True
            raise

    def _release(self, real):
        local_claim = _OwnershipClaim()
        sync_done: threading.Event | None = None
        try:
            cached, sync_done = self._try_cache_or_retire(real, claim=local_claim)
            if not cached and sync_done is not None:
                _run_sync_retire_fallback(real, sync_done)
        except BaseException:
            pending_done = sync_done or local_claim.sync_done
            if pending_done is not None and not pending_done.is_set():
                with _RETIRE_LOCK:
                    _enqueue_pending_reap_locked(real, needs_shutdown=True)
                    pending_done.set()
                    if pending_done in _RETIRE_EVENTS:
                        _RETIRE_EVENTS.remove(pending_done)
            raise
        finally:
            if not (_lock_owned(self._lock) or _lock_owned(_RETIRE_LOCK)):
                _flush_deferred()

    def _forget(self, real):
        if _lock_owned(self._lock) or _lock_owned(_RETIRE_LOCK):
            _defer_reentrant(lambda: self._forget(real), key=(id(self), "forget", id(real)))
            return
        with self._lock:
            if self._pools.get(real.n_workers) is real:
                del self._pools[real.n_workers]

    def _forget_and_register_retire_event(
        self, real: Any, claim: _OwnershipClaim
    ) -> threading.Event:
        """Forget ``real`` and register a claim-phase retire event under ``self._lock``."""
        done = threading.Event()
        claim.claim_done = done
        with self._lock:
            if self._pools.get(real.n_workers) is real:
                del self._pools[real.n_workers]
            with _RETIRE_LOCK:
                _RETIRE_EVENTS.append(done)
        return done

    def suspend(self, suspended: bool) -> None:
        """Bypass the cache for the current test (private_mpi_session)."""
        self._suspended = suspended

    def drain(self, timeout: float | None = None, reason: str | None = None) -> None:
        """Shut down all cached pools in parallel (frees GPU/CPU footprint).

        Reaps any prior in-flight retires before detaching cached pools, then
        detaches cached pools and registers a completion event atomically under
        ``self._lock`` -> ``_RETIRE_LOCK``:
        - prior duplicate-slot retires are reaped before ``drain()`` returns;
        - interrupts while waiting on prior retires or acquiring
          ``_RETIRE_LOCK`` leave ``self._pools`` intact so no pool is orphaned
          and concurrent ``acquire()`` callers still drain incompatible pools;
        - concurrent ``acquire()`` / ``drain()`` callers wait for the detached
          pools to finish shutting down before spawning fresh pools.
        """
        if timeout is None:
            timeout = _RETIRE_TIMEOUT_S
        waited_threads: set[threading.Thread] = set()
        waited_events: set[threading.Event] = set()
        while True:
            flushed_before = _global_flush_count()
            with self._lock:
                cache_version_before = self._cache_version
            drain_done: threading.Event | None = None
            started_entries: list[
                tuple[_PoolSession, threading.Thread, threading.Event, _ThreadHandoff]
            ] = []
            failed_pools: set[_PoolSession] = set()
            unstarted_pools: list[_PoolSession] = []
            unstarted_released: set[_PoolSession] = set()
            unstarted_stopped: set[_PoolSession] = set()
            pending_pools: list[_PoolSession] = []
            drain_completed = False
            empty = False

            def _handoff_started_threads() -> None:
                if not drain_completed:
                    for p, t, t_done, t_handoff in started_entries:
                        if (
                            not t_handoff.is_reclaimed()
                            and not t_done.is_set()
                            and t not in _RETIRE_THREADS
                        ):
                            if t_handoff.try_reclaim_for_caller():
                                _enqueue_pending_reap_locked(p, needs_shutdown=True)
                            else:
                                _RETIRE_THREADS.append(t)
                                _RETIRE_THREAD_DONE[t] = t_done
                                _RETIRE_THREAD_POOL[t] = p

            def _detach_or_reap() -> bool:
                nonlocal drain_done
                while True:
                    pending_items: list[tuple[_PoolSession, bool, bool]] = []
                    pending_done: threading.Event | None = None
                    try:
                        with self._lock:
                            with _RETIRE_LOCK:
                                prior_threads = [
                                    t for t in _RETIRE_THREADS if t not in waited_threads
                                ]
                                prior_events = [e for e in _RETIRE_EVENTS if e not in waited_events]
                                if _PENDING_REAP_POOLS:
                                    pending_done = threading.Event()
                                    _RETIRE_EVENTS.append(pending_done)
                                    waited_events.add(pending_done)
                                    pending_items = list(_PENDING_REAP_POOLS)
                                    _PENDING_REAP_POOLS.clear()
                                elif not prior_threads and not prior_events:
                                    if not self._pools:
                                        return True
                                    drain_done = threading.Event()
                                    _RETIRE_EVENTS.append(drain_done)
                                    while self._pools:
                                        pending_pools.append(self._pools.popitem()[1])
                                    return False
                        if pending_done is not None:
                            _drain_pending_reap_pools(pending_items, pending_done, timeout)
                            continue
                    except BaseException:
                        if (pending_items or pending_done is not None) and (
                            pending_done is None or not pending_done.is_set()
                        ):
                            with _RETIRE_LOCK:
                                for pool, needs_shutdown, broken in pending_items:
                                    _enqueue_pending_reap_locked(
                                        pool, needs_shutdown=needs_shutdown, broken=broken
                                    )
                                if pending_done is not None:
                                    pending_done.set()
                                    if pending_done in _RETIRE_EVENTS:
                                        _RETIRE_EVENTS.remove(pending_done)
                        raise
                    waited_threads.update(prior_threads)
                    waited_events.update(prior_events)
                    _reap_retires(in_flight=(prior_threads, prior_events))

            def _move_reclaimed_to_unstarted(pool: _PoolSession) -> None:
                try:
                    if started_entries and started_entries[-1][0] is pool:
                        started_entries.pop()
                    if pending_pools and pending_pools[0] is pool:
                        pending_pools.pop(0)
                    if pool not in unstarted_pools:
                        unstarted_pools.append(pool)
                finally:
                    if started_entries and started_entries[-1][0] is pool:
                        started_entries.pop()
                    if pending_pools and pending_pools[0] is pool:
                        pending_pools.pop(0)
                    if pool not in unstarted_pools:
                        unstarted_pools.append(pool)

            def _start_next_pending_pool() -> None:
                p = pending_pools[0]
                t_handoff = _ThreadHandoff()
                t_done = threading.Event()

                pending_queue = _PENDING_REAP_POOLS
                orphaned_deferred = _ORPHANED_DEFERRED
                drain_lock_state = _LOCK_STATE

                def _run_pool_shutdown(
                    pool: _PoolSession = p,
                    handoff: _ThreadHandoff = t_handoff,
                    done: threading.Event = t_done,
                    reap_queue: list[tuple[Any, bool, bool]] = pending_queue,
                    orphaned_queue: list[Any] = orphaned_deferred,
                    lock_state: threading.local = drain_lock_state,
                ) -> None:
                    _bind_thread_lock_state(lock_state)
                    if not handoff.claim_for_thread():
                        done.set()
                        return
                    completed = False
                    try:
                        pool.shutdown()
                        completed = True
                    except Exception as exc:
                        _safe_log(f"[session-reuse] drain pool shutdown failed: {exc}")
                    finally:
                        try:
                            if not completed:
                                failed_pools.add(pool)
                                with _RETIRE_LOCK:
                                    _enqueue_pending_reap_locked(
                                        pool, needs_shutdown=True, queue=reap_queue
                                    )
                        finally:
                            try:
                                _flush_deferred_on_thread_exit(
                                    orphaned_queue, lock_state=lock_state
                                )
                            finally:
                                done.set()

                # daemon: a wedged pool shutdown must not keep the interpreter
                # alive at exit (a non-daemon thread would hang the CI stage).
                t = threading.Thread(
                    target=_run_pool_shutdown, name="session-reuse-drain", daemon=True
                )
                # Move p from pending_pools into started_entries inside the guarded
                # t.start() block so an interrupt on any transfer line restores p
                # atomically via t_handoff.
                try:
                    started_entries.append((p, t, t_done, t_handoff))
                    pending_pools.pop(0)
                    t.start()
                except RuntimeError:
                    if t_handoff.try_reclaim_for_caller():
                        _move_reclaimed_to_unstarted(p)
                except BaseException:
                    if t_handoff.try_reclaim_for_caller():
                        if started_entries and started_entries[-1][0] is p:
                            started_entries.pop()
                        if not pending_pools or pending_pools[0] is not p:
                            pending_pools.insert(0, p)
                    raise

            def _stop_unstarted_pool(pool: _PoolSession) -> BaseException | None:
                try:
                    unstarted_released.add(pool)
                    try:
                        pool.release_exit_joins()
                    finally:
                        _shutdown_nonblocking(
                            pool,
                            on_start=functools.partial(unstarted_stopped.add, pool),
                        )
                except BaseException as exc:
                    return exc
                return None

            def _wait_and_escalate_pools() -> tuple[list[_PoolSession], BaseException | None]:
                # Bound the whole drain (both started shutdown threads and any
                # sync-fallback pools) by a single shared deadline and a single
                # shared post-SIGKILL reap window so concurrent _reap_retires()
                # waiters do not time out before drain finishes.
                drain_deadline = time.monotonic() + timeout
                first_err: BaseException | None = None
                leaked: list[_PoolSession] = []

                def _drain_unstarted() -> None:
                    nonlocal first_err
                    try:
                        for p in unstarted_pools:
                            err = _stop_unstarted_pool(p)
                            if err is not None and first_err is None:
                                first_err = err
                    finally:
                        if not sys.is_finalizing():
                            lingering = [
                                p
                                for p in unstarted_pools
                                if p in unstarted_stopped
                                and not _recorded_workers_exited(p, drain_deadline)
                            ]
                            if lingering:
                                for p in lingering:
                                    _kill_recorded_workers(p)
                                reap_window, _ = _escalation_windows(timeout)
                                reap_deadline = time.monotonic() + reap_window
                                for p in lingering:
                                    _recorded_workers_exited(p, reap_deadline)

                try:
                    if unstarted_pools:
                        _drain_unstarted()
                finally:
                    active_entries = [e for e in started_entries if not e[3].is_reclaimed()]
                    if active_entries:
                        remaining = max(0.0, drain_deadline - time.monotonic())
                        leaked = _escalate_pool_shutdowns(
                            [e[0] for e in active_entries],
                            [e[1] for e in active_entries],
                            remaining,
                            dones=[e[2] for e in active_entries],
                        )
                return leaked, first_err

            try:
                empty = _detach_or_reap()
                _flush_deferred()
                if empty:
                    drain_completed = True
                else:
                    pools_count = len(pending_pools)
                    if reason:
                        _safe_log(f"[session-reuse] draining before {reason}")

                    while pending_pools:
                        _start_next_pending_pool()

                    leaked, first_err = _wait_and_escalate_pools()
                    if first_err is not None:
                        raise first_err
                    drain_completed = True
                    if leaked:
                        _safe_log(
                            f"[session-reuse] WARNING: {len(leaked)} pool shutdown thread(s) "
                            "remain after worker termination"
                        )
                    elif failed_pools:
                        drained_ok = pools_count - len(failed_pools)
                        _safe_log(
                            f"[session-reuse] WARNING: {len(failed_pools)}/{pools_count} "
                            f"pool shutdown(s) failed during drain (drained {drained_ok}); "
                            "queued for pending reap"
                        )
                    else:
                        _safe_log(f"[session-reuse] drained {pools_count} cached pool(s)")
                    if drain_done is not None:
                        _finalize_retire_event(drain_done, on_locked=_handoff_started_threads)
            finally:
                recovery_err: BaseException | None = None
                try:
                    if not drain_completed:
                        for p in pending_pools:
                            try:
                                self._release(p)
                            except BaseException as exc:
                                if recovery_err is None:
                                    recovery_err = exc
                        for p in unstarted_pools:
                            if p not in unstarted_stopped:
                                if p in unstarted_released:
                                    with _RETIRE_LOCK:
                                        _enqueue_pending_reap_locked(p, needs_shutdown=True)
                                else:
                                    try:
                                        self._release(p)
                                    except BaseException as exc:
                                        if recovery_err is None:
                                            recovery_err = exc
                            else:
                                try:
                                    SessionReuseCache._reap_dead_workers(p)
                                except BaseException as exc:
                                    if recovery_err is None:
                                        recovery_err = exc
                        # Hand off bounded worker-exit reaping for any started pool whose
                        # shutdown may have returned before its OS workers finished exiting
                        # (registered before drain_done is released so subsequent acquire()
                        # callers wait without invoking pool.shutdown() a second time).
                        for p, _, _, t_handoff in started_entries:
                            try:
                                if t_handoff.is_reclaimed() or t_handoff.try_reclaim_for_caller():
                                    if p not in pending_pools and p not in unstarted_pools:
                                        self._release(p)
                                else:
                                    SessionReuseCache._reap_dead_workers(p)
                            except BaseException as exc:
                                if recovery_err is None:
                                    recovery_err = exc
                        if recovery_err is not None:
                            raise recovery_err
                    if drain_done is not None:
                        _finalize_retire_event(drain_done, on_locked=_handoff_started_threads)
                finally:
                    if drain_done is not None and not drain_done.is_set():
                        _finalize_retire_event(drain_done, on_locked=_handoff_started_threads)
            _flush_deferred()
            lock_state = _active_lock_state()
            with self._lock:
                with _RETIRE_LOCK:
                    has_unwaited_retires = bool(_PENDING_REAP_POOLS)
                    if not has_unwaited_retires:
                        for t in _RETIRE_THREADS:
                            if t not in waited_threads:
                                has_unwaited_retires = True
                                break
                    if not has_unwaited_retires:
                        for ev in _RETIRE_EVENTS:
                            if ev not in waited_events:
                                has_unwaited_retires = True
                                break
                    if (
                        not self._pools
                        and self._cache_version == cache_version_before
                        and not has_unwaited_retires
                        and not _ORPHANED_DEFERRED
                        and _global_flush_count() == flushed_before
                        and not getattr(lock_state, "deferred", None)
                    ):
                        return


REUSE = SessionReuseCache()
