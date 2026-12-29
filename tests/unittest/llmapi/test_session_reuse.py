# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic tests for automatic MPI session reuse — no MPI, no GPU."""

import concurrent.futures
import contextlib
import gc
import multiprocessing
import signal
import subprocess
import sys
import threading
import time
import types
import weakref
from typing import Any

import pytest
from test_common import session_reuse
from test_common.session_reuse import SessionReuseCache

pytestmark = pytest.mark.cpu_only


class _FakePool:
    _reuse_uses: int
    _reuse_worker_pids: tuple[tuple[int, bytes | None], ...]

    def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
        self.n_workers = n_workers
        self.wait_shutdown = wait_shutdown
        self.env_overrides = dict(env_overrides or {})
        self.shut = False
        self.exit_joins_released = False
        import os

        # What the workers freeze at spawn: TRTLLM* forwarded from the parent
        # env plus explicit overrides (mirrors MpiPoolSession._start_mpi_pool).
        self.spawn_env_weight_cache = self.env_overrides.get(
            "TRTLLM_HF_WEIGHT_CACHE", os.environ.get("TRTLLM_HF_WEIGHT_CACHE")
        )

    def shutdown(self):
        self.shut = True

    def release_exit_joins(self) -> None:
        self.exit_joins_released = True

    def shutdown_abort(self, *args, **kwargs):
        self.shut = True


@contextlib.contextmanager
def _restore_trace(trace_fn):
    """Install ``trace_fn`` temporarily and restore the previous ``sys.gettrace()`` hook."""
    prev = sys.gettrace()
    sys.settrace(trace_fn)
    try:
        yield
    finally:
        sys.settrace(prev)


def _make_reuse_cache(monkeypatch):
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(session_reuse, "_PENDING_REAP_POOLS", [])
    monkeypatch.setattr(session_reuse, "_RETIRE_EVENTS", [])
    monkeypatch.setattr(session_reuse, "_RETIRE_THREADS", [])
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_DONE", {})
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_POOL", {})
    monkeypatch.setattr(session_reuse, "_ORPHANED_DEFERRED", [])
    # Reset only the current test thread's attributes on _LOCK_STATE so
    # concurrent background threads keep their live thread-local container.
    monkeypatch.setattr(session_reuse._LOCK_STATE, "deferred", [], raising=False)
    monkeypatch.setattr(session_reuse._LOCK_STATE, "flushing", False, raising=False)
    monkeypatch.setattr(session_reuse._LOCK_STATE, "flush_count", 0, raising=False)
    monkeypatch.setattr(session_reuse._LOCK_STATE, "tracked_locks", [], raising=False)
    # No real MPI / NVML in pure-logic tests: record the calls instead.
    resets = []
    monkeypatch.setattr(session_reuse, "submit_sync_per_worker", lambda s, fn: resets.append(s))

    # Hermetic: the REAL prefetcher singleton must not start background MPI
    # builds from these tests; vend/record through a fake instead.
    class _FakePrefetcher:
        def __init__(self):
            self.shadow = None  # pool vended on the next take()
            self.restocks = []

        def take(self, n):
            pool, self.shadow = self.shadow, None
            return pool

        def schedule_shadow(self, n):
            self.restocks.append(n)

    class RecordingCache(SessionReuseCache):
        resets: list[_FakePool]
        prefetch: _FakePrefetcher

    cache = RecordingCache()
    cache.resets = resets
    cache.prefetch = _FakePrefetcher()
    monkeypatch.setattr(session_reuse, "_prefetcher", lambda: cache.prefetch)
    return cache


@pytest.fixture
def reuse_cache(monkeypatch):
    return _make_reuse_cache(monkeypatch)


def _wait(pred, timeout=5.0):
    import time

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_reuse_hands_back_same_pool(reuse_cache):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    assert len(reuse_cache.prefetch.restocks) == 1  # armed only on the cache miss
    # Cache-managed pools block their (real) shutdown on worker exit, so a
    # replacement spawned right after a retire cannot race the GPU release.
    assert real.wait_shutdown
    s1.shutdown()  # released to cache, not killed
    assert not real.shut
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is real  # the SAME pool, reused
    assert reuse_cache.resets  # workers were reset between handouts
    assert len(reuse_cache.prefetch.restocks) == 1  # reuse does not create a shadow


def test_cached_handover_reaps_in_flight_retires(reuse_cache):
    # Two same-size pools released back-to-back (concurrent LLMs in one
    # test): the duplicate is retired in a BACKGROUND thread while holding
    # full model GPU memory until its workers exit. The next instant
    # cached-pool handover must join that retire first — the corpse race the
    # deleted NVML settle barrier used to cover.
    s1 = reuse_cache.acquire(_FakePool, 2)
    s2 = reuse_cache.acquire(_FakePool, 2)  # cache miss: second pool
    kept, dup = s1._real, s2._real
    s1.shutdown()  # released: cached
    s2.shutdown()  # duplicate slot: retired in background
    assert session_reuse._RETIRE_THREADS  # retire in flight (or just done)
    s3 = reuse_cache.acquire(_FakePool, 2)
    assert s3._real is kept
    assert not session_reuse._RETIRE_THREADS  # handover joined the retire
    assert dup.shut  # corpse fully disposed before the handover returned


def test_cache_miss_takes_prefetched_shadow(reuse_cache):
    # A shadow armed at the PREVIOUS miss is consumed instantly on this one
    # (no synchronous spawn), and a replacement is restocked for the next
    # miss.
    shadow = _FakePool(2, wait_shutdown=True)
    reuse_cache.prefetch.shadow = shadow
    s = reuse_cache.acquire(_FakePool, 2)
    assert s._real is shadow
    assert s._real._reuse_uses == 0  # adopted as a cache-managed pool
    assert reuse_cache.prefetch.restocks == [2]


def test_cache_miss_falls_back_to_sync_spawn_and_restocks(reuse_cache):
    events = []

    class _OrderedPool(_FakePool):
        def __init__(self, *args, **kwargs):
            events.append("sync pool ready")
            super().__init__(*args, **kwargs)

    original_schedule = reuse_cache.prefetch.schedule_shadow

    def _record_schedule(*args, **kwargs):
        events.append("shadow scheduled")
        original_schedule(*args, **kwargs)

    reuse_cache.prefetch.schedule_shadow = _record_schedule
    s = reuse_cache.acquire(_OrderedPool, 2)  # nothing armed: sync spawn
    assert isinstance(s._real, _FakePool) and s._real.wait_shutdown
    assert reuse_cache.prefetch.restocks  # shadow armed for the NEXT miss
    assert events == ["sync pool ready", "shadow scheduled"]


def test_shadow_timeout_does_not_start_sync_pool(reuse_cache):
    calls = []

    def _timeout(_n_workers):
        raise TimeoutError("shadow bootstrap still running")

    reuse_cache.prefetch.take = _timeout

    class _RecordingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            super().__init__(*args, **kwargs)

    with pytest.raises(TimeoutError, match="still running"):
        reuse_cache.acquire(_RecordingPool, 2)
    assert calls == []
    assert reuse_cache.prefetch.restocks == []


def test_prefetcher_programming_error_propagates(reuse_cache):
    calls = []

    def _fail(_n_workers):
        raise ValueError("prefetch lifecycle bug")

    reuse_cache.prefetch.take = _fail

    class _RecordingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            super().__init__(*args, **kwargs)

    with pytest.raises(ValueError, match="prefetch lifecycle bug"):
        reuse_cache.acquire(_RecordingPool, 2)
    assert calls == []
    assert reuse_cache.prefetch.restocks == []


def test_spawn_failure_propagates_without_retry(reuse_cache):
    # The attempt already waited for the full bootstrap deadline. Retrying
    # could overlap workers that the failed identity barrier could not reap.
    calls = []

    class _FailingPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            calls.append(1)
            raise RuntimeError("identity collection incomplete")

    with pytest.raises(RuntimeError, match="identity collection incomplete"):
        reuse_cache.acquire(_FailingPool, 2)
    assert calls == [1]
    assert reuse_cache.prefetch.restocks == []


def test_reuse_size_mismatch_builds_new(reuse_cache):
    s1 = reuse_cache.acquire(_FakePool, 2)
    s1.shutdown()

    def _take_after_shutdown(_n_workers: int) -> None:
        assert s1._real.shut

    reuse_cache.prefetch.take = _take_after_shutdown
    s2 = reuse_cache.acquire(_FakePool, 4)
    assert s2._real.n_workers == 4 and s2._real is not s1._real


def test_reuse_env_change_retires_pool(reuse_cache, monkeypatch):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown()
    monkeypatch.setenv("SOME_TEST_KNOB", "changed-after-spawn")
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real  # stale-env pool not handed out
    assert _wait(lambda: real.shut)  # and it was retired in the background


def test_reuse_syspath_change_retires_pool(reuse_cache, monkeypatch):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown()
    monkeypatch.syspath_prepend("/oot/example/path")
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real  # frozen workers could not import from it


def test_reuse_max_uses_retires_pool(reuse_cache, monkeypatch):
    monkeypatch.setenv("TRTLLM_TEST_REUSE_MAX_USES", "2")
    s = reuse_cache.acquire(_FakePool, 2)
    first = s._real
    s.shutdown()
    s = reuse_cache.acquire(_FakePool, 2)  # use #2 (cap)
    assert s._real is first
    s.shutdown()
    s = reuse_cache.acquire(_FakePool, 2)  # over the cap -> fresh pool
    assert s._real is not first
    assert _wait(lambda: first.shut)


def test_reuse_abort_never_recycles(reuse_cache):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown_abort()
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real


def test_reuse_failed_reset_rebuilds(reuse_cache, monkeypatch):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown()

    def _boom(session, fn):
        raise RuntimeError("worker died")

    monkeypatch.setattr(session_reuse, "submit_sync_per_worker", _boom)
    s2 = reuse_cache.acquire(_FakePool, 2)  # health probe fails -> fresh pool
    assert s2._real is not real
    assert _wait(lambda: real.shut)


def test_suspended_gives_private_untracked_pool(reuse_cache):
    reuse_cache.suspend(True)
    s = reuse_cache.acquire(_FakePool, 2)
    assert isinstance(s, _FakePool)  # raw pool: the LLM owns and destroys it
    reuse_cache.suspend(False)


def test_disabled_under_xdist(monkeypatch):
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "1")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    assert not SessionReuseCache().enabled


def test_weight_cache_left_at_default(reuse_cache, monkeypatch):
    # Reused pools load checkpoints as production does: nothing turns the HF
    # weight cache on for their workers.
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    s = reuse_cache.acquire(_FakePool, 2)
    assert not s._real.env_overrides
    assert s._real.spawn_env_weight_cache is None


@pytest.mark.parametrize("value", ["0", "1"])
def test_weight_cache_env_respects_user_setting(reuse_cache, monkeypatch, value):
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", value)
    s = reuse_cache.acquire(_FakePool, 2)
    assert s._real.spawn_env_weight_cache == value  # explicit user value wins


def test_abort_after_release_never_kills_cached_pool(reuse_cache):
    # Late executor error paths can call shutdown_abort AFTER shutdown already
    # returned the pool to the cache; the pool may belong to the NEXT test by
    # then and must not be killed through the stale wrapper.
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown()  # released to cache
    s1.shutdown_abort()  # late abort on the stale wrapper: must be a no-op
    assert not real.shut
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is real  # still reusable


@pytest.mark.parametrize("how", ["release_exit_joins", "pool_dead_flag", "abandon"])
def test_dead_or_abandoned_pool_is_retired_never_cached(reuse_cache, how):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    if how == "release_exit_joins":
        s1.release_exit_joins()
        s1.shutdown()
        assert real.exit_joins_released
    elif how == "pool_dead_flag":
        real._pool_dead = True
        s1.shutdown()
    else:
        s1.abandon()
        s1.shutdown()
        assert real.exit_joins_released

    assert reuse_cache._pools == {}
    assert _wait(lambda: real.shut)
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real


def test_late_abandon_or_release_exit_joins_after_release_keeps_cached_pool(reuse_cache):
    s1 = reuse_cache.acquire(_FakePool, 2)
    real = s1._real
    s1.shutdown()
    s1.release_exit_joins()
    s1.abandon()
    assert not real.exit_joins_released
    assert not real.shut
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is real


def test_abandon_after_shutdown_abort_does_not_retire_twice(reuse_cache):
    shutdown_calls = []

    class _CountingPool(_FakePool):
        def shutdown(self):
            shutdown_calls.append("shutdown")
            super().shutdown()

        def shutdown_abort(self, *args, **kwargs):
            shutdown_calls.append("shutdown_abort")
            super().shutdown_abort(*args, **kwargs)

    s1 = reuse_cache.acquire(_CountingPool, 2)
    real = s1._real
    s1.shutdown_abort()
    s1.release_exit_joins()
    s1.abandon()
    reuse_cache.drain()
    assert real.exit_joins_released
    assert shutdown_calls == ["shutdown_abort"]


def test_failed_future_retires_pool_before_done_callback_runs(reuse_cache):
    import concurrent.futures

    class _SubmittingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []
            self._futures: list[concurrent.futures.Future] = []

        def submit(self, task, *args, **kwargs):
            f0: concurrent.futures.Future = concurrent.futures.Future()
            f1: concurrent.futures.Future = concurrent.futures.Future()
            self._futures = [f0, f1]
            return self._futures

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_SubmittingPool, 2)
    real = s1._real
    f0, f1 = s1.submit(lambda: None)
    f0.set_exception(RuntimeError("rank 0 died"))
    f1.set_result(None)

    # Simulate proxy observing the failed future in shutdown() before
    # mpi_done_callback has called release_exit_joins().
    s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]

    # Late done-callback notification after shutdown() is a safe no-op.
    s1.release_exit_joins()
    s2 = reuse_cache.acquire(_SubmittingPool, 2)
    assert s2._real is not real


def test_failed_future_with_pending_peer_retires_immediately(reuse_cache):
    import concurrent.futures

    class _SubmittingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []

        def submit(self, task, *args, **kwargs):
            return [concurrent.futures.Future(), concurrent.futures.Future()]

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_SubmittingPool, 2)
    real = s1._real
    f0, _f1_pending = s1.submit(lambda: None)
    f0.set_exception(RuntimeError("rank 0 crashed"))

    s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]


def test_pending_future_at_shutdown_is_retired_and_accepts_late_death_signal(reuse_cache):
    import concurrent.futures

    class _PendingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_entered = threading.Event()
            self.unblock_shutdown = threading.Event()

        def submit(self, task, *args, **kwargs):
            return [concurrent.futures.Future()]

        def shutdown(self):
            self.shutdown_entered.set()
            self.unblock_shutdown.wait(timeout=5.0)
            super().shutdown()

        def release_exit_joins(self) -> None:
            super().release_exit_joins()
            self.unblock_shutdown.set()

    s1 = reuse_cache.acquire(_PendingPool, 1)
    real = s1._real
    s1.submit(lambda: None)
    s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.shutdown_entered.wait(timeout=5.0)
    # Late death notification on a retiring (non-cached) pool must still reach
    # real.release_exit_joins() rather than being dropped.
    s1.release_exit_joins()
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    s2 = reuse_cache.acquire(_PendingPool, 1)
    assert s2._real is not real


def test_cancelled_future_retires_pool_synchronously(reuse_cache):
    import concurrent.futures

    class _SubmittingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []

        def submit(self, task, *args, **kwargs):
            return [concurrent.futures.Future()]

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_SubmittingPool, 1)
    real = s1._real
    (fut,) = s1.submit(lambda: None)
    assert fut.cancel()
    s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]


def test_submit_sync_partial_failure_retires_pool_never_caches(reuse_cache):
    import concurrent.futures

    class _SubmittingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []

        def submit(self, task, *args, **kwargs):
            f0: concurrent.futures.Future = concurrent.futures.Future()
            f1_pending: concurrent.futures.Future = concurrent.futures.Future()
            f0.set_exception(RuntimeError("rank 0 download failed"))
            return [f0, f1_pending]

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_SubmittingPool, 2)
    real = s1._real
    with pytest.raises(RuntimeError, match="rank 0 download failed"):
        s1.submit_sync(lambda: None)
    s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]


def test_inflight_submit_prevents_caching_and_released_wrapper_rejects_submit(reuse_cache):
    import concurrent.futures

    entered = threading.Event()
    proceed = threading.Event()

    class _BlockingSubmitPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.submit_calls = 0

        def submit(self, task, *args, **kwargs):
            self.submit_calls += 1
            entered.set()
            assert proceed.wait(timeout=5.0)
            fut: concurrent.futures.Future = concurrent.futures.Future()
            fut.set_result(None)
            return [fut]

    # Case 1: shutdown() races an in-flight submit() before futures are registered.
    s1 = reuse_cache.acquire(_BlockingSubmitPool, 1)
    real = s1._real
    errors: list[BaseException] = []

    def _run_submit():
        try:
            s1.submit(lambda: None)
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_submit)
    t.start()
    assert entered.wait(timeout=5.0)
    s1.shutdown()
    proceed.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert not errors
    assert reuse_cache._pools == {}
    session_reuse._reap_retires()
    assert real.shut

    # Case 2: a stale wrapper that already returned its pool to the cache must
    # never submit work to the recycled pool.
    entered.clear()
    proceed.set()
    s2 = reuse_cache.acquire(_BlockingSubmitPool, 1)
    cached_real = s2._real
    s2.shutdown()
    assert reuse_cache._pools.get(1) is cached_real
    with pytest.raises(RuntimeError, match="already shut down"):
        s2.submit(lambda: None)
    assert cached_real.submit_calls == 0


def test_retire_dead_runs_nonblocking_shutdown_even_when_release_or_stdout_fails(
    reuse_cache, monkeypatch
):
    import io

    class _FailingReleasePool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []
            self._worker_identities = ((999999, b"owned"),)

        def release_exit_joins(self) -> None:
            super().release_exit_joins()
            raise RuntimeError("release_exit_joins boom")

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    closed_out = io.StringIO()
    closed_out.close()
    monkeypatch.setattr(sys, "stdout", closed_out)

    s1 = reuse_cache.acquire(_FailingReleasePool, 1)
    real = s1._real
    real._pool_dead = True
    monkeypatch.setattr(session_reuse, "_recorded_workers_exited", lambda *a, **k: True)

    with pytest.raises(RuntimeError, match="release_exit_joins boom"):
        s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]


def test_duplicate_slot_retirement_accepts_late_death_signal(reuse_cache):
    class _GatedPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_entered = threading.Event()
            self.unblock_shutdown = threading.Event()

        def shutdown(self):
            self.shutdown_entered.set()
            self.unblock_shutdown.wait(timeout=5.0)
            super().shutdown()

        def release_exit_joins(self) -> None:
            super().release_exit_joins()
            self.unblock_shutdown.set()

    s1 = reuse_cache.acquire(_GatedPool, 2)
    s2 = reuse_cache.acquire(_GatedPool, 2)
    kept, dup = s1._real, s2._real
    s1.shutdown()  # cached in slot 2
    s2.shutdown()  # duplicate slot -> retired in background, not cached
    assert reuse_cache._pools.get(2) is kept
    assert dup.shutdown_entered.wait(timeout=5.0)
    s2.release_exit_joins()
    assert dup.exit_joins_released
    assert not kept.exit_joins_released
    session_reuse._reap_retires()
    assert dup.shut
    assert not kept.shut


def test_duplicate_slot_registers_retire_before_releasing_cache_lock(reuse_cache, monkeypatch):
    """A concurrent acquire() popping the retained pool must see the duplicate's retire thread."""

    class _GatedPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_entered = threading.Event()
            self.unblock_shutdown = threading.Event()

        def shutdown(self):
            self.shutdown_entered.set()
            self.unblock_shutdown.wait(timeout=5.0)
            super().shutdown()

    s1 = reuse_cache.acquire(_GatedPool, 2)
    s2 = reuse_cache.acquire(_GatedPool, 2)
    kept, dup = s1._real, s2._real
    s1.shutdown()  # cached in slot 2

    lock_held_during_register = []
    orig_start_retire = session_reuse.SessionReuseCache._start_retire

    def _spy_start_retire(real, broken=False, **kwargs):
        # cache._lock must still be held when the duplicate's retire thread is registered.
        lock_held_during_register.append(session_reuse._lock_owned(reuse_cache._lock))
        return orig_start_retire(real, broken=broken, **kwargs)

    monkeypatch.setattr(
        session_reuse.SessionReuseCache, "_start_retire", staticmethod(_spy_start_retire)
    )

    s2.shutdown()  # duplicate slot -> retires under cache._lock
    assert lock_held_during_register == [True]
    assert dup.shutdown_entered.wait(timeout=5.0)

    # A concurrent acquire() popping the retained pool must actually call join()
    # on the duplicate's retire thread and block until shutdown completes.
    with session_reuse._RETIRE_LOCK:
        assert len(session_reuse._RETIRE_THREADS) == 1
        retire_thread = session_reuse._RETIRE_THREADS[0]

    join_entered = threading.Event()
    orig_join = retire_thread.join

    def _spy_join(timeout=None):
        join_entered.set()
        return orig_join(timeout=timeout)

    retire_thread.join = _spy_join  # type: ignore[method-assign]

    acquired_session = []
    acquire_done = threading.Event()

    def _run_acquire():
        acquired_session.append(reuse_cache.acquire(_GatedPool, 2))
        acquire_done.set()

    t = threading.Thread(target=_run_acquire)
    t.start()
    try:
        assert join_entered.wait(timeout=5.0)
        assert not acquire_done.is_set()
        dup.unblock_shutdown.set()
        assert acquire_done.wait(timeout=5.0)
    finally:
        dup.unblock_shutdown.set()
        t.join(timeout=5.0)

    assert len(acquired_session) == 1
    assert acquired_session[0]._real is kept
    assert dup.shut
    assert not kept.shut


def test_drain_reaps_duplicate_retire_and_gates_concurrent_acquire(reuse_cache, monkeypatch):
    """drain() reaps prior retires before detaching cached pools and gates concurrent acquire()."""

    class _GatedPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_entered = threading.Event()
            self.unblock_shutdown = threading.Event()

        def shutdown(self):
            self.shutdown_entered.set()
            self.unblock_shutdown.wait(timeout=5.0)
            super().shutdown()

    s1 = reuse_cache.acquire(_GatedPool, 2)
    s2 = reuse_cache.acquire(_GatedPool, 2)
    kept, dup = s1._real, s2._real
    s1.shutdown()

    s2.shutdown()
    assert dup.shutdown_entered.wait(timeout=5.0)
    with session_reuse._RETIRE_LOCK:
        assert len(session_reuse._RETIRE_THREADS) == 1
        retire_thread = session_reuse._RETIRE_THREADS[0]

    reap_observations = []
    reap_join_entered = threading.Event()
    orig_reap = session_reuse._reap_retires

    def _spy_reap(timeout=None, in_flight=None):
        if threading.current_thread() is t_drain:
            with session_reuse._RETIRE_LOCK:
                registered_events = list(session_reuse._RETIRE_EVENTS)
            reap_observations.append(
                (
                    reuse_cache._pools == {2: kept},
                    len(registered_events),
                    in_flight is not None and retire_thread in in_flight[0],
                )
            )
        return orig_reap(timeout=timeout, in_flight=in_flight)

    orig_join = retire_thread.join

    def _spy_join(timeout=None):
        if threading.current_thread() is t_drain:
            reap_join_entered.set()
        return orig_join(timeout=timeout)

    monkeypatch.setattr(session_reuse, "_reap_retires", _spy_reap)
    retire_thread.join = _spy_join  # type: ignore[method-assign]

    drain_done = threading.Event()
    t_drain = threading.Thread(target=lambda: (reuse_cache.drain(), drain_done.set()))
    acquired_session = []
    acquire_done = threading.Event()
    t_acquire = threading.Thread(
        target=lambda: (
            acquired_session.append(reuse_cache.acquire(_GatedPool, 2)),
            acquire_done.set(),
        )
    )
    try:
        t_drain.start()
        assert reap_join_entered.wait(timeout=5.0)
        assert reap_observations == [(True, 0, True)]
        assert not drain_done.is_set()

        # Release duplicate so drain() proceeds to shut down detached pool `kept`
        # (which is still gated). A concurrent acquire() must wait for `drain()`
        # to finish shutting down `kept` before spawning a new pool.
        dup.unblock_shutdown.set()
        assert kept.shutdown_entered.wait(timeout=5.0)

        with session_reuse._RETIRE_LOCK:
            assert len(session_reuse._RETIRE_EVENTS) == 1
            drain_event = session_reuse._RETIRE_EVENTS[0]
        drain_wait_entered = threading.Event()
        orig_ev_wait = drain_event.wait

        def _spy_drain_wait(timeout=None):
            drain_wait_entered.set()
            return orig_ev_wait(timeout=timeout)

        drain_event.wait = _spy_drain_wait  # type: ignore[method-assign]

        t_acquire.start()
        assert drain_wait_entered.wait(timeout=5.0)
        assert not acquire_done.is_set()
        assert not kept.shut

        kept.unblock_shutdown.set()
        assert drain_done.wait(timeout=5.0)
        assert acquire_done.wait(timeout=5.0)
    finally:
        dup.unblock_shutdown.set()
        kept.unblock_shutdown.set()
        t_drain.join(timeout=5.0)
        if t_acquire.ident is not None:
            t_acquire.join(timeout=5.0)

    assert dup.shut
    assert kept.shut
    assert len(acquired_session) == 1
    assert acquired_session[0]._real is not kept


def test_duplicate_slot_sync_fallback_runs_outside_locks_and_blocks_acquire(
    reuse_cache, monkeypatch
):
    """When thread start fails, duplicate fallback runs outside locks and still gates acquire()."""

    class _WaitTrackingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []
            self.shutdown_entered = threading.Event()
            self.unblock_shutdown = threading.Event()

        def shutdown(self, wait=True):
            self.shutdown_waits.append(wait)
            self.shutdown_entered.set()
            self.unblock_shutdown.wait(timeout=5.0)
            super().shutdown()

    s1 = reuse_cache.acquire(_WaitTrackingPool, 2)
    s2 = reuse_cache.acquire(_WaitTrackingPool, 2)
    kept, dup = s1._real, s2._real
    kept.unblock_shutdown.set()
    s1.shutdown()

    lock_states = []
    orig_release_joins = dup.release_exit_joins

    def _spy_release_joins():
        cache_free = not session_reuse._lock_owned(reuse_cache._lock)
        wrapper_free = not session_reuse._lock_owned(s2._lock)
        lock_states.append((cache_free, wrapper_free))
        return orig_release_joins()

    dup.release_exit_joins = _spy_release_joins

    orig_thread_start = threading.Thread.start

    def _reject_retire_start(self):
        if self.name == "session-reuse-retire":
            raise RuntimeError("can't create new thread")
        return orig_thread_start(self)

    monkeypatch.setattr(threading.Thread, "start", _reject_retire_start)

    retire_done = threading.Event()
    t_retire = threading.Thread(target=lambda: (s2.shutdown(), retire_done.set()))
    t_retire.start()

    acquired_session = []
    acquire_done = threading.Event()
    t_acquire = threading.Thread(
        target=lambda: (
            acquired_session.append(reuse_cache.acquire(_WaitTrackingPool, 2)),
            acquire_done.set(),
        )
    )
    try:
        assert dup.shutdown_entered.wait(timeout=5.0)
        with session_reuse._RETIRE_LOCK:
            assert len(session_reuse._RETIRE_EVENTS) == 1
            fallback_event = session_reuse._RETIRE_EVENTS[0]

        wait_entered = threading.Event()
        orig_wait = fallback_event.wait

        def _spy_wait(timeout=None):
            wait_entered.set()
            return orig_wait(timeout=timeout)

        fallback_event.wait = _spy_wait  # type: ignore[method-assign]

        t_acquire.start()
        assert wait_entered.wait(timeout=5.0)
        assert not acquire_done.is_set()
        dup.unblock_shutdown.set()
        assert retire_done.wait(timeout=5.0)
        assert acquire_done.wait(timeout=5.0)
    finally:
        dup.unblock_shutdown.set()
        t_retire.join(timeout=5.0)
        if t_acquire.ident is not None:
            t_acquire.join(timeout=5.0)

    assert lock_states == [(True, True)]
    assert dup.exit_joins_released
    assert dup.shutdown_waits == [False]
    assert dup.shut
    assert not kept.shut
    assert len(acquired_session) == 1
    assert acquired_session[0]._real is kept


@pytest.mark.parametrize("failing_step", ["release_exit_joins", "shutdown"])
def test_sync_fallback_reaps_workers_even_when_cleanup_raises(
    reuse_cache, monkeypatch, failing_step
):
    """Sync fallback still checks/kills recorded workers before clearing its gate event on error."""
    s1 = reuse_cache.acquire(_FakePool, 2)
    s2 = reuse_cache.acquire(_FakePool, 2)
    kept, dup = s1._real, s2._real
    s1.shutdown()

    if failing_step == "release_exit_joins":
        dup.release_exit_joins = lambda: (_ for _ in ()).throw(RuntimeError("release boom"))
    else:
        dup.shutdown = lambda wait=True: (_ for _ in ()).throw(RuntimeError("shutdown boom"))

    calls = []
    gate_active_during_reap = []

    def _record_gate_state():
        with session_reuse._RETIRE_LOCK:
            gate_active_during_reap.append(
                len(session_reuse._RETIRE_EVENTS) == 1
                and not session_reuse._RETIRE_EVENTS[0].is_set()
            )

    def _spy_exited(real, deadline):
        _record_gate_state()
        calls.append("poll")
        return len(calls) > 1

    def _spy_kill(real):
        _record_gate_state()
        calls.append("kill")
        return 1

    monkeypatch.setattr(session_reuse, "_recorded_workers_exited", _spy_exited)
    monkeypatch.setattr(session_reuse, "_kill_recorded_workers", _spy_kill)
    orig_thread_start = threading.Thread.start
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda self: (_ for _ in ()).throw(RuntimeError("no thread"))
        if self.name == "session-reuse-retire"
        else orig_thread_start(self),
    )

    with pytest.raises(RuntimeError, match="boom"):
        s2.shutdown()

    assert calls == ["poll", "kill", "poll"]
    assert gate_active_during_reap == [True, True, True]
    with session_reuse._RETIRE_LOCK:
        assert session_reuse._RETIRE_EVENTS == []
    assert reuse_cache._pools.get(2) is kept


def test_drain_thread_start_failure_runs_sync_fallback_before_releasing_gate(
    reuse_cache, monkeypatch
):
    """If drain()'s shutdown thread fails to start, sync fallback shuts down the pool before gating clears."""

    class _TrackingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []
            self.gate_active_during_shutdown: list[bool] = []

        def shutdown(self, wait=True):
            self.shutdown_waits.append(wait)
            with session_reuse._RETIRE_LOCK:
                self.gate_active_during_shutdown.append(
                    len(session_reuse._RETIRE_EVENTS) == 1
                    and not session_reuse._RETIRE_EVENTS[0].is_set()
                )
            super().shutdown()

    s1 = reuse_cache.acquire(_TrackingPool, 2)
    real = s1._real
    s1.shutdown()

    orig_thread_start = threading.Thread.start
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda self: (_ for _ in ()).throw(RuntimeError("no thread"))
        if self.name == "session-reuse-drain"
        else orig_thread_start(self),
    )

    reuse_cache.drain()
    assert real.exit_joins_released
    assert real.shutdown_waits == [False]
    assert real.gate_active_during_shutdown == [True]
    assert real.shut
    with session_reuse._RETIRE_LOCK:
        assert session_reuse._RETIRE_EVENTS == []


def test_drain_mixed_started_and_unstarted_pools_share_single_deadline(reuse_cache, monkeypatch):
    """Many unstarted sync-fallback pools plus started threads share one timeout and one reap window."""
    now = [0.0]
    shutdown_times = {}

    class _TimedPool(_FakePool):
        def shutdown(self, wait=True):
            shutdown_times[self.n_workers] = now[0]
            return super().shutdown()

    sessions = [reuse_cache.acquire(_TimedPool, n) for n in range(1, 11)]
    pools = [s._real for s in sessions]
    for p in pools:
        p._reuse_worker_pids = ((p.n_workers, b"owned"),)
    for s in sessions:
        s.shutdown()
    assert set(reuse_cache._pools.keys()) == set(range(1, 11))

    def _sleep(sec):
        now[0] = round(now[0] + sec, 4)

    orig_start = threading.Thread.start
    drain_thread_starts = [0]

    def _reject_all_except_first(self):
        if self.name == "session-reuse-drain":
            drain_thread_starts[0] += 1
            if drain_thread_starts[0] > 1:
                raise RuntimeError("no thread")
        orig_start(self)
        if self.name == "session-reuse-drain":
            self.join()

    kills = []
    monkeypatch.setattr(session_reuse.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(session_reuse.time, "sleep", _sleep)
    monkeypatch.setattr(threading.Thread, "start", _reject_all_except_first)
    monkeypatch.setattr(session_reuse, "_worker_start_time", lambda pid: b"owned")
    monkeypatch.setattr(
        session_reuse,
        "_kill_recorded_workers",
        lambda p: kills.append((p.n_workers, now[0])) or 1,
    )

    reuse_cache.drain(timeout=60.0)
    # Every unstarted pool received nonblocking shutdown at t=0 before waiting.
    assert all(shutdown_times[n] == 0.0 for n in range(1, 11))
    # All 10 pools killed and reaped well within _reap_retires()'s 100s budget.
    assert len(kills) == 10
    assert now[0] < 75.0
    assert all(p.shut for p in pools)


def test_drain_requeues_detached_pools_when_reap_prior_is_interrupted(reuse_cache, monkeypatch):
    """Interrupts before pool shutdown starts leave cached pools intact for concurrent callers."""
    s1 = reuse_cache.acquire(_FakePool, 1)
    s2 = reuse_cache.acquire(_FakePool, 2)
    p1, p2 = s1._real, s2._real
    s1.shutdown()
    s2.shutdown()
    assert reuse_cache._pools == {1: p1, 2: p2}

    # 1) Interrupt while acquiring _RETIRE_LOCK must not clear self._pools.
    class _InterruptLock:
        def __enter__(self):
            raise KeyboardInterrupt()

        def __exit__(self, *args):
            return False

    with monkeypatch.context() as mp:
        mp.setattr(session_reuse, "_RETIRE_LOCK", _InterruptLock())
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
    assert reuse_cache._pools == {1: p1, 2: p2}
    assert not p1.shut and not p2.shut

    # 2) Interrupt while waiting on prior retires leaves self._pools intact so a
    #    concurrent acquire() of a different size still drains old pools first.
    prior = threading.Event()
    with session_reuse._RETIRE_LOCK:
        session_reuse._RETIRE_EVENTS.append(prior)
    concurrent_acquired: list[session_reuse._ReusableSession] = []
    other_waiting = threading.Event()
    orig_wait = prior.wait

    def _interrupt_main(timeout=None):
        if threading.current_thread() is threading.main_thread():
            t_other.start()
            assert other_waiting.wait(timeout=5.0)
            with session_reuse._RETIRE_LOCK:
                if prior in session_reuse._RETIRE_EVENTS:
                    session_reuse._RETIRE_EVENTS.remove(prior)
            prior.set()
            raise KeyboardInterrupt()
        other_waiting.set()
        return orig_wait(timeout=5.0)

    monkeypatch.setattr(prior, "wait", _interrupt_main)
    t_other = threading.Thread(
        target=lambda: concurrent_acquired.append(reuse_cache.acquire(_FakePool, 3))
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
        t_other.join(timeout=5.0)
        assert not t_other.is_alive()
        assert len(concurrent_acquired) == 1
        assert p1.shut and p2.shut
        assert reuse_cache._pools == {}
    finally:
        with session_reuse._RETIRE_LOCK:
            if prior in session_reuse._RETIRE_EVENTS:
                session_reuse._RETIRE_EVENTS.remove(prior)
        prior.set()
        if t_other.is_alive():
            t_other.join(timeout=5.0)
    for sess in concurrent_acquired:
        sess.shutdown()
    reuse_cache.drain()
    assert reuse_cache._pools == {}

    # 3) Closed stdout with drain(reason=...) must not abort before shutting down pools.
    import io

    s_closed = reuse_cache.acquire(_FakePool, 2)
    p_closed = s_closed._real
    s_closed.shutdown()
    closed_out = io.StringIO()
    closed_out.close()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdout", closed_out)
        reuse_cache.drain(reason="child process")
    assert p_closed.shut
    assert reuse_cache._pools == {}

    # 4) Interrupt during _escalate_pool_shutdowns() hands still-running drain
    #    threads into _RETIRE_THREADS/_RETIRE_THREAD_DONE so a later acquire()
    #    waits for shutdown completion before spawning a different-size pool.
    class _SlowPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.enter = threading.Event()
            self.unblock = threading.Event()

        def shutdown(self, wait=True):
            self.enter.set()
            self.unblock.wait(timeout=5.0)
            super().shutdown()

    s_slow = reuse_cache.acquire(_SlowPool, 2)
    p_slow = s_slow._real
    s_slow.shutdown()
    with monkeypatch.context() as mp:

        def _interrupt_escalate(pools, threads, timeout, dones=None):
            assert p_slow.enter.wait(timeout=5.0)
            raise KeyboardInterrupt()

        mp.setattr(session_reuse, "_escalate_pool_shutdowns", _interrupt_escalate)
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
    with session_reuse._RETIRE_LOCK:
        assert len(session_reuse._RETIRE_THREADS) == 1
        handoff_t = session_reuse._RETIRE_THREADS[0]
        handoff_done = session_reuse._RETIRE_THREAD_DONE[handoff_t]
    assert not handoff_done.is_set()
    # Even if Thread.is_alive() falsely reports False after an interrupted join,
    # _reap_retires() must not prune handoff_t while handoff_done is unset.
    with monkeypatch.context() as mp:
        mp.setattr(handoff_t, "is_alive", lambda: False)
        session_reuse._reap_retires(timeout=0.01)
    with session_reuse._RETIRE_LOCK:
        assert handoff_t in session_reuse._RETIRE_THREADS
    p_slow.unblock.set()
    session_reuse._reap_retires()
    assert p_slow.shut
    assert handoff_done.is_set()
    with session_reuse._RETIRE_LOCK:
        assert session_reuse._RETIRE_THREADS == []
        assert session_reuse._RETIRE_THREAD_DONE == {}


def test_acquire_preserves_interrupt_when_recovery_release_fails(reuse_cache, monkeypatch):
    """If drain() raises KeyboardInterrupt and restoring the popped pool fails, KeyboardInterrupt wins."""
    s1 = reuse_cache.acquire(_FakePool, 1)
    s2 = reuse_cache.acquire(_FakePool, 2)
    p1 = s1._real
    s1.shutdown()
    s2.shutdown()

    monkeypatch.setattr(
        reuse_cache, "drain", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    monkeypatch.setattr(
        reuse_cache, "_release", lambda real: (_ for _ in ()).throw(RuntimeError("restore boom"))
    )
    with pytest.raises(KeyboardInterrupt):
        reuse_cache.acquire(_FakePool, 1)
    p1.shutdown()


def test_interrupt_in_thread_start_and_worker_reap_preserves_tracking(reuse_cache, monkeypatch):
    """Interrupts inside Thread.start() or post-shutdown worker polling still hand off cleanup."""
    import _thread

    base_thread = threading.Thread

    def _make_interrupt_after_claim(target_name: str, claimed: threading.Event):
        fired = [False]

        class _InterruptAfterClaim(base_thread):
            def start(self):
                super().start()
                if self.name == target_name and not fired[0]:
                    fired[0] = True
                    assert claimed.wait(timeout=5.0)
                    raise KeyboardInterrupt("injected after thread claimed handoff")

        return _InterruptAfterClaim

    # 1) Interrupt inside drain()'s Thread.start() after the OS thread claimed handoff.
    s1 = reuse_cache.acquire(_FakePool, 2)
    p1 = s1._real
    s1.shutdown()
    started = threading.Event()
    release = threading.Event()

    def _slow_shutdown():
        started.set()
        release.wait(timeout=5.0)
        p1.shut = True

    p1.shutdown = _slow_shutdown

    with monkeypatch.context() as mp:
        mp.setattr(threading, "Thread", _make_interrupt_after_claim("session-reuse-drain", started))
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
    assert started.is_set()
    with session_reuse._RETIRE_LOCK:
        assert len(session_reuse._RETIRE_THREADS) == 1
    release.set()
    session_reuse._reap_retires()
    assert p1.shut

    # 2) Interrupt during drain()'s worker-exit polling after shutdown() returned
    #    hands off worker reaping via _reap_dead_workers() without double-shutdown;
    #    if helper thread creation is rejected, defers to _PENDING_REAP_POOLS.
    s2 = reuse_cache.acquire(_FakePool, 2)
    p2 = s2._real
    p2._reuse_worker_pids = ((123456789, b"fake"),)
    s2.shutdown()
    orig_start = threading.Thread.start
    poll_calls = []

    def _interrupt_worker_poll(pid):
        poll_calls.append(pid)
        if len(poll_calls) == 1:
            _thread.interrupt_main()
        return b"fake"

    def _reject_reaper_start(self):
        if self.name == "session-reuse-reap":
            raise RuntimeError("no reaper thread")
        return orig_start(self)

    kills = []
    prev_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(threading.Thread, "start", _reject_reaper_start)
            mp.setattr(session_reuse, "_worker_start_time", _interrupt_worker_poll)
            mp.setattr(
                session_reuse, "_kill_recorded_workers", lambda real: kills.append(real) or 1
            )
            mp.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.01)
            with pytest.raises(KeyboardInterrupt):
                reuse_cache.drain(timeout=0.1)
            assert p2.shut
            with session_reuse._RETIRE_LOCK:
                assert any(p is p2 for p, _, _ in session_reuse._PENDING_REAP_POOLS)
            # Next acquire() drains _PENDING_REAP_POOLS before spawning a new pool.
            s2_next = reuse_cache.acquire(_FakePool, 3)
            assert p2 in kills
            s2_next.shutdown()
            reuse_cache.drain(timeout=0.05)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    # 3) Interrupt inside _start_retire()'s Thread.start() after OS thread launch
    #    keeps duplicate pool tracked; pre-spawn interrupt defers to _PENDING_REAP_POOLS.
    s3 = reuse_cache.acquire(_FakePool, 2)
    s4 = reuse_cache.acquire(_FakePool, 2)
    dup = s4._real
    s3.shutdown()
    dup_started = threading.Event()
    dup_release = threading.Event()

    def _dup_shutdown():
        dup_started.set()
        dup_release.wait(timeout=5.0)
        dup.shut = True

    dup.shutdown = _dup_shutdown
    with monkeypatch.context() as mp:
        mp.setattr(
            threading, "Thread", _make_interrupt_after_claim("session-reuse-retire", dup_started)
        )
        with pytest.raises(KeyboardInterrupt):
            s4.shutdown()
    assert dup_started.is_set()
    with session_reuse._RETIRE_LOCK:
        assert len(session_reuse._RETIRE_THREADS) == 1
    dup_release.set()
    session_reuse._reap_retires()
    assert dup.shut

    s5 = reuse_cache.acquire(_FakePool, 2)
    s6 = reuse_cache.acquire(_FakePool, 2)
    dup2 = s6._real
    s5.shutdown()  # fills slot 2 so s6.shutdown() hits duplicate-slot retire
    with monkeypatch.context() as mp:

        def _interrupt_before_spawn(self):
            if self.name == "session-reuse-retire":
                raise KeyboardInterrupt()
            return orig_start(self)

        mp.setattr(threading.Thread, "start", _interrupt_before_spawn)
        with pytest.raises(KeyboardInterrupt):
            s6.shutdown()
    assert not dup2.shut
    with session_reuse._RETIRE_LOCK:
        assert any(p is dup2 and ns for p, ns, _ in session_reuse._PENDING_REAP_POOLS)
    reuse_cache.drain(timeout=0.05)
    assert dup2.shut

    # 4) Delayed thread bootstrap + caller interrupt: caller reclaims pool atomically,
    #    and when the delayed OS thread finally enters its body it sees caller ownership
    #    and exits without shutting down the re-acquired pool.
    s7 = reuse_cache.acquire(_FakePool, 2)
    p7 = s7._real
    s7.shutdown()
    bootstrap_gate = threading.Event()
    bootstrap_exited = threading.Event()

    class _DelayedBootstrapThread(base_thread):
        def start(self):
            if self.name == "session-reuse-drain":
                target = self._target

                def _delayed():
                    bootstrap_gate.wait(timeout=5.0)
                    try:
                        target()
                    finally:
                        bootstrap_exited.set()

                self._target = _delayed
                super().start()
                raise KeyboardInterrupt()
            return super().start()

    with monkeypatch.context() as mp:
        mp.setattr(threading, "Thread", _DelayedBootstrapThread)
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain(timeout=0.05)
    s7_reused = reuse_cache.acquire(_FakePool, 2)
    assert s7_reused._real is p7
    bootstrap_gate.set()
    assert bootstrap_exited.wait(timeout=5.0)
    assert not p7.shut  # delayed thread yielded ownership instead of shutting down in-use pool
    s7_reused.shutdown()
    reuse_cache.drain(timeout=0.05)

    # 5) Background _reap_dead_workers() thread aborting with BaseException re-enqueues
    #    the pool in _PENDING_REAP_POOLS before setting thread_done.
    s8 = reuse_cache.acquire(_FakePool, 2)
    p8 = s8._real
    p8._reuse_worker_pids = ((223456789, b"fake"),)
    reap_kills = []
    poll_count = [0]

    def _boom_once(pool, deadline):
        poll_count[0] += 1
        if poll_count[0] == 1:
            raise KeyboardInterrupt("injected into background reaper")
        return False

    with monkeypatch.context() as mp:
        mp.setattr(threading, "excepthook", lambda args: None)
        mp.setattr(session_reuse, "_recorded_workers_exited", _boom_once)
        mp.setattr(
            session_reuse, "_kill_recorded_workers", lambda pool: reap_kills.append(pool) or 1
        )
        mp.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.01)
        s8.abandon()
        # Wait for the background reaper thread to abort and re-enqueue p8, then
        # verify the next acquire() drains _PENDING_REAP_POOLS and kills p8.
        s8_next = reuse_cache.acquire(_FakePool, 3)
        assert p8 in reap_kills
        s8_next.shutdown()
        reuse_cache.drain(timeout=0.05)

    # 6) Multiple pending pools in _PENDING_REAP_POOLS share one exit deadline and one
    #    post-kill reap window even when drained via default _reap_retires() (100s join timeout).
    from types import SimpleNamespace

    fake_now = [0.0]
    batch_kills = []
    pa, pb = _FakePool(1), _FakePool(2)
    pa._reuse_worker_pids = ((111, b"a"),)
    pb._reuse_worker_pids = ((222, b"b"),)

    def _sim_exited(pool, deadline):
        if deadline > fake_now[0]:
            fake_now[0] = deadline
        return False

    with monkeypatch.context() as mp:
        mp.setattr(session_reuse, "time", SimpleNamespace(monotonic=lambda: fake_now[0]))
        mp.setattr(session_reuse, "_recorded_workers_exited", _sim_exited)
        mp.setattr(
            session_reuse,
            "_kill_recorded_workers",
            lambda pool: batch_kills.append((pool.n_workers, fake_now[0])) or 1,
        )
        with session_reuse._RETIRE_LOCK:
            session_reuse._enqueue_pending_reap_locked(pa, needs_shutdown=False)
            session_reuse._enqueue_pending_reap_locked(pb, needs_shutdown=False)
        session_reuse._reap_retires()
    assert batch_kills == [(1, 60.0), (2, 60.0)]
    assert fake_now[0] == 65.0  # shared 60s exit + 5s post-kill reap (< 100s _RETIRE_TIMEOUT)

    # 7) _dispose() abnormal abort re-enqueues and default _reap_retires() loops to drain it;
    #    drain() interrupt inside Thread.__init__() restores pool; RuntimeError after claim
    #    does not double-shutdown.
    p9 = _FakePool(2)
    p9._reuse_worker_pids = ((333333, b"c"),)
    dispose_kills = []
    dispose_polls = [0]

    def _dispose_boom_once(pool, deadline):
        dispose_polls[0] += 1
        if dispose_polls[0] == 1:
            raise KeyboardInterrupt("injected into _dispose worker poll")
        return False

    with monkeypatch.context() as mp:
        mp.setattr(threading, "excepthook", lambda args: None)
        mp.setattr(session_reuse, "_recorded_workers_exited", _dispose_boom_once)
        mp.setattr(
            session_reuse, "_kill_recorded_workers", lambda pool: dispose_kills.append(pool) or 1
        )
        mp.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.01)
        session_reuse.SessionReuseCache._retire(p9)
        session_reuse._reap_retires()
    assert p9 in dispose_kills
    with session_reuse._RETIRE_LOCK:
        assert not session_reuse._PENDING_REAP_POOLS

    s10 = reuse_cache.acquire(_FakePool, 2)
    p10 = s10._real
    s10.shutdown()

    class _InterruptOnInit(base_thread):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.name == "session-reuse-drain":
                raise KeyboardInterrupt("injected during Thread.__init__")

    with monkeypatch.context() as mp:
        mp.setattr(threading, "Thread", _InterruptOnInit)
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
    assert reuse_cache._pools.get(2) is p10
    assert not p10.shut

    s11 = reuse_cache.acquire(_FakePool, 2)
    p11 = s11._real
    s11.shutdown()
    p11_calls = []
    p11_claimed = threading.Event()

    def _counted_shutdown(wait=True):
        p11_calls.append(wait)
        p11_claimed.set()
        p11.shut = True

    p11.shutdown = _counted_shutdown

    class _RuntimeErrorAfterClaim(base_thread):
        def start(self):
            super().start()
            if self.name == "session-reuse-drain":
                assert p11_claimed.wait(timeout=5.0)
                raise RuntimeError("post-claim RuntimeError")

    with monkeypatch.context() as mp:
        mp.setattr(threading, "Thread", _RuntimeErrorAfterClaim)
        reuse_cache.drain()
    assert len(p11_calls) == 1

    # Multi-pool drain: first Thread.start() fails with RuntimeError (moving p12
    # to unstarted_pools), second Thread.start() is interrupted before the
    # unstarted fallback runs — both pools must be re-cached cleanly without
    # UnboundLocalError and shut down on a subsequent drain().
    s12 = reuse_cache.acquire(_FakePool, 1)
    s13 = reuse_cache.acquire(_FakePool, 2)
    p12, p13 = s12._real, s13._real
    s12.shutdown()
    s13.shutdown()
    start_errors = iter([RuntimeError("no thread"), KeyboardInterrupt("second start")])

    def _fail_then_interrupt(self):
        raise next(start_errors)

    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", _fail_then_interrupt)
        with pytest.raises(KeyboardInterrupt, match="second start"):
            reuse_cache.drain()
    assert reuse_cache._pools == {1: p12, 2: p13}
    assert not p12.shut and not p13.shut
    reuse_cache.drain()
    assert p12.shut and p13.shut
    assert reuse_cache._pools == {}

    # Real signal/interrupt_main() inside Thread.join(): on CPython 3.12 an
    # interrupted join() can flip thread.is_alive() to False while shutdown() is
    # still wedged waiting for release_exit_joins(). Subsequent _reap_retires()
    # must check the completion Event, escalate via release_exit_joins() without
    # calling shutdown() a second time, and clear all tracking dicts.
    s14 = reuse_cache.acquire(_FakePool, 1)
    p14 = s14._real
    p14._reuse_worker_pids = ((444444, b"d"),)
    p14_entered = threading.Event()
    p14_released = threading.Event()
    p14_shutdown_calls = [0]

    def _wedged_shutdown():
        p14_shutdown_calls[0] += 1
        p14_entered.set()
        p14_released.wait(timeout=5.0)
        p14.shut = True

    p14.shutdown = _wedged_shutdown
    p14.release_exit_joins = p14_released.set
    s14.shutdown()

    p14_join_entered = threading.Event()
    base_thread = threading.Thread

    class _JoinSignalThread(base_thread):
        def join(self, timeout=None):
            if self.name == "session-reuse-drain":
                p14_join_entered.set()
            return super().join(timeout=timeout)

    def _signal_main_once_entered():
        import time

        assert p14_entered.wait(timeout=5.0)
        assert p14_join_entered.wait(timeout=5.0)
        time.sleep(0.02)
        _thread.interrupt_main()

    interrupter = threading.Thread(target=_signal_main_once_entered, daemon=True)
    prev_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(threading, "Thread", _JoinSignalThread)
            mp.setattr(session_reuse, "_worker_start_time", lambda pid: None)
            mp.setattr(session_reuse, "_kill_recorded_workers", lambda pool: 0)
            interrupter.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    reuse_cache.drain(timeout=2.0)
            finally:
                interrupter.join(timeout=5.0)
            session_reuse._reap_retires(timeout=0.02)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
    assert p14_join_entered.is_set()
    assert p14_shutdown_calls == [1]
    assert p14_released.is_set()
    assert p14.shut
    assert session_reuse._RETIRE_THREADS == []
    assert session_reuse._RETIRE_THREAD_DONE == {}
    assert session_reuse._RETIRE_THREAD_POOL == {}


def test_acquire_requeues_popped_pool_when_drain_raises(reuse_cache, monkeypatch):
    """If drain() raises while clearing other-size pools, the popped pool stays cache-managed."""
    s1 = reuse_cache.acquire(_FakePool, 1)
    s2 = reuse_cache.acquire(_FakePool, 2)
    p1, p2 = s1._real, s2._real
    s1.shutdown()
    s2.shutdown()
    assert reuse_cache._pools == {1: p1, 2: p2}

    p2.shutdown = lambda wait=True: (_ for _ in ()).throw(RuntimeError("fallback shutdown failed"))
    orig_start = threading.Thread.start
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda self: (_ for _ in ()).throw(RuntimeError("no thread"))
        if self.name == "session-reuse-drain"
        else orig_start(self),
    )

    with pytest.raises(RuntimeError, match="fallback shutdown failed"):
        reuse_cache.acquire(_FakePool, 1)

    assert reuse_cache._pools == {1: p1}
    assert not p1.shut
    reuse_cache.drain()
    assert p1.shut
    assert reuse_cache._pools == {}


def test_escalate_pool_shutdowns_releases_exit_joins_when_stdout_closed(monkeypatch):
    import io

    class _WedgedPool(_FakePool):
        def __init__(self):
            super().__init__(1)
            self.unblock = threading.Event()

        def shutdown(self):
            self.unblock.wait(timeout=5.0)
            super().shutdown()

        def release_exit_joins(self) -> None:
            super().release_exit_joins()
            self.unblock.set()

    closed_out = io.StringIO()
    closed_out.close()
    monkeypatch.setattr(sys, "stdout", closed_out)

    pool = _WedgedPool()
    t = threading.Thread(target=pool.shutdown, daemon=True)
    t.start()
    leaked = session_reuse._escalate_pool_shutdowns([pool], [t], timeout=0.01)
    assert leaked == []
    assert pool.exit_joins_released
    assert pool.shut


def test_concurrent_reap_retires_wait_for_same_in_flight_reaper(
    reuse_cache, monkeypatch, stand_in_workers
):
    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    base_cls = _stand_in_worker_pool(stand_in_workers, "returns")

    class _ReapPool(base_cls):
        def shutdown(self, wait: bool = True):
            super().shutdown()

    s1 = reuse_cache.acquire(_ReapPool, 1)
    real = s1._real
    s1.abandon()

    barrier = threading.Barrier(2)
    saw_exited: list[bool] = []
    errors: list[BaseException] = []

    def _wait_reap():
        try:
            barrier.wait(timeout=5.0)
            session_reuse._reap_retires()
            saw_exited.append(real.worker.poll() is not None)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_wait_reap)
    t2 = threading.Thread(target=_wait_reap)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    assert saw_exited == [True, True]
    assert not session_reuse._RETIRE_THREADS


@pytest.mark.parametrize("how", ["abandon", "release_exit_joins", "failed_future"])
def test_dead_shutdown_is_synchronous_nonblocking_and_defers_only_reaping(
    reuse_cache, monkeypatch, stand_in_workers, how
):
    import concurrent.futures
    import signal

    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    base_cls = _stand_in_worker_pool(stand_in_workers, "returns")

    class _WaitTrackingPool(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []

        def submit(self, task, *args, **kwargs):
            return [concurrent.futures.Future()]

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_WaitTrackingPool, 1)
    real = s1._real
    if how == "abandon":
        s1.abandon()
    elif how == "release_exit_joins":
        s1.release_exit_joins()
        s1.shutdown()
    else:
        (fut,) = s1.submit(lambda: None)
        fut.set_exception(RuntimeError("worker crashed"))
        s1.shutdown()

    # Exit-join release completed synchronously, while nonblocking shutdown and
    # bounded worker reaping run independently on background retirement threads.
    assert reuse_cache._pools == {}
    assert real.exit_joins_released

    session_reuse._reap_retires()
    assert real.shut
    assert real.shutdown_waits == [False]
    assert real.worker.returncode == -signal.SIGKILL
    assert real.shutdown_calls == 1


@pytest.mark.parametrize("how", ["abandon", "release_exit_joins", "failed_future"])
def test_dead_shutdown_survives_thread_start_rejection_during_finalization(
    reuse_cache, monkeypatch, how
):
    import concurrent.futures

    class _FinalizingPool(_FakePool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []
            self._worker_identities = ((999999, b"owned"),)

        def submit(self, task, *args, **kwargs):
            return [concurrent.futures.Future()]

        def shutdown(self, wait: bool = True):
            self.shutdown_waits.append(wait)
            super().shutdown()

    s1 = reuse_cache.acquire(_FinalizingPool, 1)
    real = s1._real
    if how == "failed_future":
        (fut,) = s1.submit(lambda: None)
        fut.set_exception(RuntimeError("worker died"))

    def _reject_thread_start(self):
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(threading.Thread, "start", _reject_thread_start)
    monkeypatch.setattr(session_reuse.sys, "is_finalizing", lambda: True)

    if how == "abandon":
        s1.abandon()
    elif how == "release_exit_joins":
        s1.release_exit_joins()
        s1.shutdown()
    else:
        s1.shutdown()

    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    assert real.shut
    assert real.shutdown_waits == [False]


@pytest.mark.parametrize("other_op", ["release_exit_joins", "abandon"])
def test_concurrent_shutdown_and_death_handoff_is_atomic(reuse_cache, other_op):
    for _ in range(50):
        s1 = reuse_cache.acquire(_FakePool, 2)
        real = s1._real
        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def _run_shutdown():
            try:
                barrier.wait(timeout=5.0)
                s1.shutdown()
            except BaseException as exc:
                errors.append(exc)

        def _run_other():
            try:
                barrier.wait(timeout=5.0)
                getattr(s1, other_op)()
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_run_shutdown)
        t2 = threading.Thread(target=_run_other)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert not errors
        if reuse_cache._pools.get(2) is real:
            # shutdown() won the handoff: the late death call must not poison
            # the cached pool.
            assert not real.exit_joins_released
            assert not real.shut
            reuse_cache.drain()
        else:
            # death notification won the handoff: pool was retired and stopped,
            # never cached.
            assert reuse_cache._pools == {}
            assert real.exit_joins_released
            session_reuse._reap_retires()
            assert real.shut


def test_disable_after_patch_bypasses_cache(reuse_cache, monkeypatch):
    # The kill switch must keep meaning "off" even after the seams were
    # patched: acquire() consults it on every call.
    s1 = reuse_cache.acquire(_FakePool, 2)
    s1.shutdown()
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "0")
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert isinstance(s2, _FakePool)  # raw private pool, cache untouched


def test_drain_shuts_cached_pools(reuse_cache):
    s = reuse_cache.acquire(_FakePool, 2)
    real = s._real
    s.shutdown()
    reuse_cache.drain()
    assert real.shut


def test_drain_kills_recorded_worker_when_shutdown_wedges(
    reuse_cache: SessionReuseCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import subprocess
    import sys

    monkeypatch.setattr(session_reuse, "_worker_start_time", lambda _pid: b"owned")

    class _WedgedPool(_FakePool):
        def __init__(
            self,
            n_workers: int,
            wait_shutdown: bool = False,
            env_overrides: dict | None = None,
        ) -> None:
            super().__init__(n_workers, wait_shutdown, env_overrides)
            self.worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
            self._worker_identities = ((self.worker.pid, b"owned"),)

        def shutdown(self) -> None:
            self.worker.wait()
            self.shut = True

    session = reuse_cache.acquire(_WedgedPool, 1)
    pool = session._real
    session.shutdown()
    try:
        reuse_cache.drain(timeout=0.2)
        assert pool.worker.returncode == -signal.SIGKILL
        assert pool.shut
    finally:
        if pool.worker.poll() is None:
            pool.worker.kill()
        pool.worker.wait()


def test_drain_releases_exit_joins_when_shutdown_remains_wedged(
    reuse_cache: SessionReuseCache,
) -> None:
    import time

    class _ManagerWedgedPool(_FakePool):
        def __init__(
            self,
            n_workers: int,
            wait_shutdown: bool = False,
            env_overrides: dict | None = None,
        ) -> None:
            super().__init__(n_workers, wait_shutdown, env_overrides)
            self.shutdown_released = threading.Event()

        def shutdown(self) -> None:
            self.shutdown_released.wait()
            # Dropping the exit joins only unparks the thread; the real
            # shutdown still has to unwind (close the transport, reap its
            # connection threads) before it returns.
            time.sleep(0.05)
            self.shut = True

        def release_exit_joins(self) -> None:
            super().release_exit_joins()
            self.shutdown_released.set()

    session = reuse_cache.acquire(_ManagerWedgedPool, 1)
    pool = session._real
    session.shutdown()
    reuse_cache.drain(timeout=0.01)
    assert pool.exit_joins_released
    assert pool.shutdown_released.is_set()
    # drain must not return while the released shutdown is still unwinding:
    # it runs inside a test, so a thread that finishes a moment later drags
    # its transport threads across the test boundary and pytest-threadleak
    # blames whichever test runs next.
    assert pool.shut
    assert not [t for t in threading.enumerate() if t.name == "session-reuse-drain"]


def test_kill_recorded_workers_skips_recycled_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FakePool(1)
    pool._reuse_worker_pids = ((123, b"owned"),)
    kills = []
    monkeypatch.setattr(session_reuse, "_worker_start_time", lambda _pid: b"recycled")
    monkeypatch.setattr(session_reuse.os, "kill", lambda pid, sig: kills.append((pid, sig)))

    assert session_reuse._kill_recorded_workers(pool) == 0
    assert kills == []


def test_kill_recorded_workers_signals_through_pidfd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pidfd handle is pinned BEFORE the identity recheck, and closed after.

    The ordering is the whole invariant: opening the pidfd first pins the process
    so the start-time recheck cannot be invalidated by the PID being recycled
    before the signal lands. One ordered event log is what proves that. Separate
    per-call lists record only that each call happened, so a regression that
    rechecks first and opens the handle afterwards still satisfies them.
    """
    pool = _FakePool(1)
    pool._reuse_worker_pids = ((123, b"owned"),)
    events: list[tuple] = []

    def _start_time(pid):
        events.append(("start_time", pid))
        return b"owned"

    def _pidfd_open(pid):
        events.append(("open", pid))
        return 77

    monkeypatch.setattr(session_reuse, "_worker_start_time", _start_time)
    monkeypatch.setattr(session_reuse.os, "pidfd_open", _pidfd_open, raising=False)
    monkeypatch.setattr(session_reuse.os, "close", lambda fd: events.append(("close", fd)))
    monkeypatch.setattr(
        session_reuse.os,
        "kill",
        lambda pid, sig: pytest.fail("os.kill used while pidfd was available"),
    )
    import signal as _signal

    monkeypatch.setattr(
        _signal,
        "pidfd_send_signal",
        lambda fd, sig: events.append(("signal", fd, sig)),
        raising=False,
    )

    assert session_reuse._kill_recorded_workers(pool) == 1
    assert events == [
        ("open", 123),
        ("start_time", 123),
        ("signal", 77, _signal.SIGKILL),
        ("close", 77),
    ]


def test_kill_recorded_workers_falls_back_without_pidfd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No pidfd support must still reap: the wedged worker is the whole point."""
    pool = _FakePool(1)
    pool._reuse_worker_pids = ((123, b"owned"),)
    kills = []
    monkeypatch.setattr(session_reuse, "_worker_start_time", lambda _pid: b"owned")
    monkeypatch.delattr(session_reuse.os, "pidfd_open", raising=False)
    monkeypatch.setattr(session_reuse.os, "kill", lambda pid, sig: kills.append((pid, sig)))

    import signal as _signal

    assert session_reuse._kill_recorded_workers(pool) == 1
    assert kills == [(123, _signal.SIGKILL)]


def test_torch_compile_nodeids_are_private():
    from test_common.session_reuse_hooks import _is_private_nodeid

    assert _is_private_nodeid(
        "accuracy/test_llm_api_pytorch.py::TestQwen3_30B_A3B::test_fp8[latency-torch_compile=True]"
    )
    assert _is_private_nodeid(
        "accuracy/test_llm_api_pytorch.py::TestDeepSeekV32::"
        "test_nvfp4_multi_gpus_piecewise_cuda_graph[baseline]"
    )
    assert not _is_private_nodeid(
        "accuracy/test_llm_api_pytorch.py::TestQwen3_30B_A3B::test_fp8[latency-torch_compile=False]"
    )
    assert not _is_private_nodeid(
        "unittest/llmapi/test_llm_args.py::test_torch_compile_config_round_trip"
    )


def test_failed_item_fences_cached_pools(reuse_cache, monkeypatch):
    """After a failed item the next acquire must NOT reuse the cached pool."""
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)

    s = reuse_cache.acquire(_FakePool, 2)
    real = s._real
    s.shutdown()  # pool returned to the cache

    class _FailedReport:
        failed = True
        nodeid = "tests/foo.py::test_bar"

    hooks.pytest_runtest_logreport(_FailedReport)
    hooks.pytest_runtest_logfinish(_FailedReport.nodeid, None)

    assert real.shut  # fence drained the cached pool
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real  # fresh pool, no reuse across the failure


def test_pool_checked_out_across_a_failed_item_is_retired(reuse_cache, monkeypatch):
    """A pool checked out across a failed test is retired, not cached.

    A class- or module-scoped LLM holds its pool across its tests and returns it
    at the scope's last teardown, after the failure fence ran.
    """
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)

    s = reuse_cache.acquire(_FakePool, 2)  # the class fixture's LLM
    real = s._real

    class _FailedReport:
        failed = True
        nodeid = "tests/foo.py::TestBar::test_first"

    hooks.pytest_runtest_logreport(_FailedReport)
    hooks.pytest_runtest_logfinish(_FailedReport.nodeid, None)
    assert not real.shut  # still checked out: the fence cannot reach it

    s.shutdown()  # the class fixture's teardown
    session_reuse._reap_retires()
    assert real.shut  # retired, not cached
    assert reuse_cache._pools == {}
    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is not real  # fresh pool, no reuse across the failure


def test_pool_checked_out_and_acquired_after_a_failure_is_cached(reuse_cache, monkeypatch):
    """A pool acquired after an earlier failure goes back to the cache.

    Only failures while a pool is checked out retire it.
    """
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)

    class _FailedReport:
        failed = True
        nodeid = "tests/foo.py::test_earlier"

    hooks.pytest_runtest_logreport(_FailedReport)
    hooks.pytest_runtest_logfinish(_FailedReport.nodeid, None)

    s = reuse_cache.acquire(_FakePool, 2)
    real = s._real
    s.shutdown()
    assert not real.shut
    assert reuse_cache._pools == {2: real}


class _StandInWorkers(dict):
    """pid -> stand-in worker process, plus the release of parked world joins."""

    def __init__(self):
        super().__init__()
        self.unjoin = threading.Event()


def _stand_in_worker_pool(workers: _StandInWorkers, shutdown_mode: str) -> type:
    """A ``_FakePool`` whose one recorded worker is a real child process.

    The worker exits 0 shortly after its stdin closes (a graceful stop).
    ``shutdown_mode`` is what the pool's graceful ``shutdown()`` does:
    ``"blocks"`` until the worker dies (a worker that never finishes its task,
    so ``mpi_pool.shutdown(wait=True)`` never returns), ``"returns"`` leaving
    it running (a pool marked dead skips that join, and the library stops
    waiting for the workers' exit), ``"graceful"`` stops it and returns
    before it exited, ``"joins_world"`` joins the worker world unless the
    pool was marked dead first, and that join never returns (the executor
    join of a world whose workers were killed).
    """

    class _StandInPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            super().__init__(n_workers, wait_shutdown, env_overrides)
            self.shutdown_calls = 0
            self.worker = subprocess.Popen(
                [sys.executable, "-c", "import sys, time; sys.stdin.read(); time.sleep(0.2)"],
                stdin=subprocess.PIPE,
            )
            workers[self.worker.pid] = self.worker
            self._worker_identities = ((self.worker.pid, b"owned"),)

        def shutdown(self):
            self.shutdown_calls += 1
            if shutdown_mode == "blocks":
                self.worker.wait()
            elif shutdown_mode == "graceful":
                assert self.worker.stdin is not None
                self.worker.stdin.close()
            elif shutdown_mode == "joins_world" and not self.exit_joins_released:
                workers.unjoin.wait()
            self.shut = True

    return _StandInPool


@pytest.fixture
def stand_in_workers(monkeypatch):
    """Child processes standing in for MPI workers, reaped at teardown.

    A recorded identity holds while its process runs. ``poll`` reaps an exited
    child, as a real worker's own parent does, so the reuse layer's exit
    checks and its kill guard see the real process state.
    """
    workers = _StandInWorkers()

    def _start_time(pid):
        proc = workers.get(pid)
        return b"owned" if proc is not None and proc.poll() is None else None

    monkeypatch.setattr(session_reuse, "_worker_start_time", _start_time)
    yield workers
    workers.unjoin.set()
    for proc in workers.values():
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()


def _retire_after_failed_item(reuse_cache, monkeypatch, pool_cls):
    """Retire a class-scoped LLM's pool the way a failed test of its class does."""
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)
    session = reuse_cache.acquire(pool_cls, 1)

    class _FailedReport:
        failed = True
        nodeid = "tests/foo.py::TestBar::test_first"

    hooks.pytest_runtest_logreport(_FailedReport)
    hooks.pytest_runtest_logfinish(_FailedReport.nodeid, None)
    session.shutdown()  # the class fixture's teardown: retired, not cached
    assert reuse_cache._pools == {}
    return session._real


def test_failed_item_retire_kills_workers_when_shutdown_blocks(
    reuse_cache, monkeypatch, stand_in_workers
):
    import signal

    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    pool = _retire_after_failed_item(
        reuse_cache, monkeypatch, _stand_in_worker_pool(stand_in_workers, "blocks")
    )
    # acquire() joins in-flight retires before an instant handover: the join
    # must not return before the retire killed the worker it could not stop.
    session_reuse._reap_retires()
    assert pool.shut  # the one graceful shutdown returned once its worker died
    assert pool.worker.returncode == -signal.SIGKILL
    assert pool.shutdown_calls == 1  # never a second, concurrent shutdown


def test_failed_item_retire_kills_workers_left_alive_by_shutdown(
    reuse_cache, monkeypatch, stand_in_workers
):
    import signal

    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    pool = _retire_after_failed_item(
        reuse_cache, monkeypatch, _stand_in_worker_pool(stand_in_workers, "returns")
    )
    session_reuse._reap_retires()
    assert pool.worker.returncode == -signal.SIGKILL
    assert pool.shutdown_calls == 1


def test_failed_item_retire_stays_graceful(reuse_cache, monkeypatch, stand_in_workers):
    kills = []
    kill = session_reuse._kill_recorded_workers
    monkeypatch.setattr(
        session_reuse, "_kill_recorded_workers", lambda real: kills.append(real) or kill(real)
    )
    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 10.0)
    pool = _retire_after_failed_item(
        reuse_cache, monkeypatch, _stand_in_worker_pool(stand_in_workers, "graceful")
    )
    session_reuse._reap_retires()
    # The worker exited on its own after shutdown returned; the retire waited
    # for that exit (a handover cannot race it) instead of killing it.
    assert pool.worker.returncode == 0
    assert kills == []
    assert pool.shutdown_calls == 1


def test_drain_kills_recorded_worker_left_alive_by_shutdown(reuse_cache, stand_in_workers):
    import signal

    session = reuse_cache.acquire(_stand_in_worker_pool(stand_in_workers, "returns"), 1)
    pool = session._real
    session.shutdown()  # cached
    reuse_cache.drain(timeout=0.2)
    assert pool.worker.returncode == -signal.SIGKILL
    assert pool.shutdown_calls == 1


def test_failed_probe_retire_does_not_join_the_killed_world(
    reuse_cache, monkeypatch, stand_in_workers
):
    import signal

    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    pool_cls = _stand_in_worker_pool(stand_in_workers, "joins_world")
    session = reuse_cache.acquire(pool_cls, 1)
    pool = session._real
    session.shutdown()  # cached

    def _probe_fails(session, fn):
        raise RuntimeError("health probe timed out")

    monkeypatch.setattr(session_reuse, "submit_sync_per_worker", _probe_fails)
    reuse_cache.acquire(pool_cls, 1)  # retires the cached pool as broken
    session_reuse._reap_retires()
    assert pool.worker.returncode == -signal.SIGKILL
    # Marked dead before its one shutdown, which therefore returned instead of
    # joining the killed worker world.
    assert pool.exit_joins_released and pool.shut
    assert pool.shutdown_calls == 1


class _FakeProbeSession:
    """Fakes MpiPoolSession.submit for master-side submit_sync_per_worker tests.

    Worker-side behaviour needs real MPI and is covered by the multi-GPU
    validation runs; here each entry stands for one worker's
    future: a (rank, result) tuple, an Exception, or None (never completes,
    i.e. a wedged worker).
    """

    def __init__(self, outcomes):
        import concurrent.futures

        self.n_workers = len(outcomes)
        self._futures = []
        for outcome in outcomes:
            f = concurrent.futures.Future()
            if isinstance(outcome, Exception):
                f.set_exception(outcome)
            elif outcome is not None:
                f.set_result(outcome)
            self._futures.append(f)

    def submit(self, task, *args):
        return self._futures


def test_probe_returns_results_ordered_by_rank():
    from test_common.grouped_test_utils import submit_sync_per_worker

    session = _FakeProbeSession([(2, "c"), (0, "a"), (1, "b")])
    assert submit_sync_per_worker(session, lambda: None) == ["a", "b", "c"]


def test_probe_times_out_on_wedged_worker():
    from test_common.grouped_test_utils import submit_sync_per_worker

    session = _FakeProbeSession([(0, "a"), None])  # rank 1 never returns
    with pytest.raises(RuntimeError, match="timed out"):
        submit_sync_per_worker(session, lambda: None, timeout=0.2)


def test_probe_propagates_worker_exception():
    from test_common.grouped_test_utils import submit_sync_per_worker

    session = _FakeProbeSession([(0, "a"), ValueError("worker died")])
    with pytest.raises(ValueError, match="worker died"):
        submit_sync_per_worker(session, lambda: None)


def test_probe_flags_missing_rank():
    from test_common.grouped_test_utils import submit_sync_per_worker

    session = _FakeProbeSession([(0, "a"), (0, "a")])  # rank 1 never covered
    with pytest.raises(RuntimeError, match=r"ranks \[1\]"):
        submit_sync_per_worker(session, lambda: None)


def test_passing_item_keeps_reuse(reuse_cache, monkeypatch):
    """The fence must not fire for passing items; reuse stays intact."""
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)

    s = reuse_cache.acquire(_FakePool, 2)
    real = s._real
    s.shutdown()

    class _PassedReport:
        failed = False
        nodeid = "tests/foo.py::test_ok"

    hooks.pytest_runtest_logreport(_PassedReport)
    hooks.pytest_runtest_logfinish(_PassedReport.nodeid, None)

    s2 = reuse_cache.acquire(_FakePool, 2)
    assert s2._real is real  # pool survived and was reused


class _PlainItem:
    nodeid = "test_e2e.py::test_ptp_quickstart_advanced"

    @staticmethod
    def get_closest_marker(name):
        return None


@pytest.fixture
def cached_pool_hooks(reuse_cache, monkeypatch):
    """The hooks bound to ``reuse_cache``, which holds one idle 4-worker pool."""
    from test_common import session_reuse_hooks as hooks

    monkeypatch.setattr(hooks, "REUSE", reuse_cache)
    monkeypatch.setattr(reuse_cache, "install_pool_factory_if_loaded", lambda: None)
    s = reuse_cache.acquire(_FakePool, 4)
    s.shutdown()
    yield hooks, s._real
    hooks.pytest_runtest_teardown(_PlainItem())


def test_child_process_drains_cached_pools(cached_pool_hooks, capfd):
    hooks, pool = cached_pool_hooks
    hooks.pytest_runtest_setup(_PlainItem())
    subprocess.run([sys.executable, "-c", "pass"], check=True, timeout=60)
    assert pool.shut
    assert "draining before child process" in capfd.readouterr().out
    hooks.pytest_runtest_teardown(_PlainItem())


def test_multiprocessing_child_drains_cached_pools(cached_pool_hooks):
    hooks, pool = cached_pool_hooks
    hooks.pytest_runtest_setup(_PlainItem())
    process = multiprocessing.get_context("spawn").Process(target=int)
    process.start()
    process.join()
    assert pool.shut
    hooks.pytest_runtest_teardown(_PlainItem())


def test_device_query_keeps_cached_pools(cached_pool_hooks):
    # The skip-marker fixtures run nvidia-smi before most multi-GPU tests.
    hooks, pool = cached_pool_hooks
    hooks.pytest_runtest_setup(_PlainItem())
    subprocess.run("nvidia-smi -L", shell=True, capture_output=True, timeout=60)
    with contextlib.suppress(FileNotFoundError):  # no driver on this host
        subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=60)
    hooks.pytest_runtest_teardown(_PlainItem())
    assert not pool.shut


def test_spawn_after_teardown_keeps_cached_pools(cached_pool_hooks):
    # Finalizer cleanup commands must not cost the next test its pool.
    hooks, pool = cached_pool_hooks
    hooks.pytest_runtest_setup(_PlainItem())
    hooks.pytest_runtest_teardown(_PlainItem())
    subprocess.run([sys.executable, "-c", "pass"], check=True, timeout=60)
    assert not pool.shut


def test_seam_shim_is_isinstance_transparent():
    # Reproduces the #16338 breakage class: library code doing
    # isinstance(x, MpiPoolSession) against the PATCHED seam attribute. A
    # plain function there raised TypeError and killed every LLM creation;
    # the shim must behave as a type that answers for the real class.
    class _Real:
        pass

    made = []
    shim = session_reuse._isinstance_transparent_shim(
        _Real, lambda *a, **k: (made.append((a, k)), _Real())[1]
    )
    obj = shim(2, key="v")  # construction still routed to the factory
    assert made == [((2,), {"key": "v"})]
    assert isinstance(obj, shim)  # instance checks answer for the real class
    assert isinstance(_Real(), shim)
    assert not isinstance(object(), shim)
    assert issubclass(_Real, shim)


def test_patched_library_seam_survives_isinstance(reuse_cache):
    # End to end against the real seam: whatever currently sits on
    # tensorrt_llm.llmapi.engine_client.proxy.MpiPoolSession (the real class, or the
    # shim installed by the session-reuse plugin active in this test
    # session), the proxy.py isinstance pattern must not raise. On the
    # pre-fix code (function at the seam) this raises TypeError.
    proxy = pytest.importorskip("tensorrt_llm.llmapi.engine_client.proxy")
    reuse_cache.install_pool_factory_if_loaded()
    assert isinstance(object(), proxy.MpiPoolSession) in (False, True)
    assert issubclass(type(object()), proxy.MpiPoolSession) in (False, True)


def test_finalizer_reentrant_shutdown_defers_without_deadlock_or_corruption(
    reuse_cache, monkeypatch
):
    """A GC finalizer firing while cache or retire locks are held must defer, not deadlock."""

    class _CyclicOwner:
        def __init__(self, sess):
            self.sess = sess
            self.cycle = self

        def __del__(self):
            self.sess.shutdown()

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        # 1) Finalizer fires between _pools.get() and _pools[n] = real inside _try_cache_or_retire().
        #    The outer store must keep p1 cached and defer p2's release until after cache._lock exits,
        #    where p2 is retired as a duplicate without deadlocking or mutating _pools mid-update.
        s1 = reuse_cache.acquire(_FakePool, 1)
        s2 = reuse_cache.acquire(_FakePool, 1)
        p1, p2 = s1._real, s2._real
        owner = _CyclicOwner(s2)
        del owner, s2
        triggered = [False]
        pools_snapshot_in_outer: list[dict] = []

        class _GcTriggeringPools(dict):
            def get(self, key, default=None):
                res = super().get(key, default)
                if not triggered[0]:
                    triggered[0] = True
                    gc.collect()
                    # Finalizer must not have mutated _pools while outer lock is held.
                    pools_snapshot_in_outer.append(dict(self))
                return res

        reuse_cache._pools = _GcTriggeringPools()
        s1.shutdown()
        session_reuse._reap_retires()
        assert triggered == [True]
        assert pools_snapshot_in_outer == [{}]
        assert reuse_cache._pools == {1: p1}
        assert not p1.shut
        assert p2.shut

        # 2) Finalizer fires during drain() while both cache._lock and _RETIRE_LOCK are held.
        #    Must not deadlock, and drain() must also shut down the deferred pool.
        s3 = reuse_cache.acquire(_FakePool, 2)
        p3 = s3._real
        owner3 = _CyclicOwner(s3)
        del owner3, s3
        drain_triggered = [False]

        class _DrainGcPools(dict):
            def popitem(self):
                if not drain_triggered[0]:
                    drain_triggered[0] = True
                    gc.collect()
                return super().popitem()

        reuse_cache._pools = _DrainGcPools({1: p1})
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert drain_triggered == [True]
        assert reuse_cache._pools == {}
        assert p1.shut
        assert p3.shut

        # 3) Finalizer fires while only _RETIRE_LOCK is held (dead pool path calling _forget + reap).
        #    Must not deadlock (no self-deadlock on _RETIRE_LOCK and no AB-BA lock inversion).
        s4 = reuse_cache.acquire(_FakePool, 1)
        p4 = s4._real
        p4._pool_dead = True
        with session_reuse._RETIRE_LOCK:
            s4.shutdown()
            assert not p4.shut
        session_reuse._reap_retires()
        assert p4.shut
        assert reuse_cache._pools == {}

        # 4) Finalizer fires during drain() when _pools is initially empty.
        s5 = reuse_cache.acquire(_FakePool, 3)
        p5 = s5._real
        owner5 = _CyclicOwner(s5)
        del owner5, s5
        empty_drain_triggered = [False]

        class _EmptyDrainGcPools(dict):
            def __bool__(self):
                if not empty_drain_triggered[0]:
                    empty_drain_triggered[0] = True
                    gc.collect()
                return len(self) > 0

        reuse_cache._pools = _EmptyDrainGcPools()
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert empty_drain_triggered == [True]
        assert reuse_cache._pools == {}
        assert p5.shut

        # 5) Finalizer fires during drain()'s final _RETIRE_EVENTS.remove() lock release.
        #    drain() must re-drain any pool cached by the late deferred finalizer.
        s6 = reuse_cache.acquire(_FakePool, 1)
        s7 = reuse_cache.acquire(_FakePool, 2)
        p6, p7 = s6._real, s7._real
        late_triggered = [False]

        class _LateEvents(list):
            def remove(self, ev):
                if not late_triggered[0]:
                    late_triggered[0] = True
                    s7.shutdown()
                return super().remove(ev)

        monkeypatch.setattr(session_reuse, "_RETIRE_EVENTS", _LateEvents())
        reuse_cache._pools = {1: p6}
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert late_triggered == [True]
        assert reuse_cache._pools == {}
        assert p6.shut
        assert p7.shut

        # 6a) KeyboardInterrupt inside _flush_deferred() must keep the interrupted finalizer
        #     queued (not dropped), even when the callback holds the last reference to the session.
        monkeypatch.setattr(session_reuse, "_RETIRE_EVENTS", [])
        s_keep = reuse_cache.acquire(_FakePool, 4)
        p_keep = s_keep._real
        fail_keep = [True]

        def _interrupt_keep():
            if fail_keep[0]:
                raise KeyboardInterrupt
            return False

        s_keep._is_real_dead = _interrupt_keep
        s_keep_ref = weakref.ref(s_keep)
        try:
            with reuse_cache._lock:
                s_keep.shutdown()
                del s_keep
            with pytest.raises(KeyboardInterrupt):
                session_reuse._flush_deferred()
            gc.collect()
            assert s_keep_ref() is not None
            assert len(getattr(session_reuse._LOCK_STATE, "deferred", [])) == 1
        finally:
            fail_keep[0] = False
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert p_keep.shut
        assert reuse_cache._pools == {}
        assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []

        # 6b) KeyboardInterrupt raised by a deferred callback on drain()'s detach lock exit
        #     must restore detached pools, finalize drain_done, and preserve the deferred pool.
        s8 = reuse_cache.acquire(_FakePool, 1)
        s9 = reuse_cache.acquire(_FakePool, 2)
        p8, p9 = s8._real, s9._real
        interrupt_once = [True]

        def _interrupt_dead():
            if interrupt_once[0]:
                interrupt_once[0] = False
                raise KeyboardInterrupt
            return False

        s9._is_real_dead = _interrupt_dead
        owner9 = _CyclicOwner(s9)
        del owner9, s9
        interrupt_triggered = [False]

        class _InterruptDrainPools(dict):
            def popitem(self):
                if not interrupt_triggered[0]:
                    interrupt_triggered[0] = True
                    gc.collect()
                return super().popitem()

        reuse_cache._pools = _InterruptDrainPools({1: p8})
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.drain()
        assert interrupt_triggered == [True]
        assert reuse_cache._pools == {1: p8, 2: p9}
        assert not p8.shut
        assert not p9.shut
        assert session_reuse._RETIRE_EVENTS == []
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert p8.shut
        assert p9.shut
        assert reuse_cache._pools == {}
        assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []

        # 7) Same-session reentrant shutdown() while outer session._lock + cache._lock are held
        #    must neither deadlock nor spin infinitely, and must flush cleanly after outer exit.
        s_self = reuse_cache.acquire(_FakePool, 1)
        s_other = reuse_cache.acquire(_FakePool, 1)
        p_self, p_other = s_self._real, s_other._real
        self_triggered = [False]

        class _SelfReentrantPools(dict):
            def get(self, key, default=None):
                res = super().get(key, default)
                if not self_triggered[0]:
                    self_triggered[0] = True
                    s_self.shutdown()
                    s_other.shutdown()
                return res

        reuse_cache._pools = _SelfReentrantPools()
        s_self.shutdown()
        session_reuse._reap_retires()
        assert self_triggered == [True]
        assert reuse_cache._pools == {1: p_self}
        assert not p_self.shut
        assert p_other.shut
        assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []
        reuse_cache.drain()
        session_reuse._reap_retires()
        assert p_self.shut

        # 8) Locks must be pure C RLock instances (no Python __enter__/__exit__ frame that
        #    can leak lock ownership on KeyboardInterrupt).
        for lk in (reuse_cache._lock, session_reuse._RETIRE_LOCK, s_self._lock):
            assert not hasattr(lk.__enter__, "__code__")
            assert not hasattr(lk.__exit__, "__code__")
            assert not session_reuse._lock_owned(lk)

        # 9) _flush_deferred() interrupted at every line must never leave flushing=True
        #    and must never drop the pending callback.
        flush_code = session_reuse._flush_deferred.__code__
        flush_lines = sorted(
            {
                lineno
                for _, _, lineno in flush_code.co_lines()
                if lineno is not None and lineno > flush_code.co_firstlineno
            }
        )
        saw_flush_interrupt = False
        for target_line in flush_lines:
            ran = [0]
            session_reuse._LOCK_STATE.deferred = [lambda: ran.__setitem__(0, ran[0] + 1)]
            session_reuse._LOCK_STATE.flushing = False
            fired = [False]

            def _trace_flush(frame, event, arg, target=target_line, flag=fired):
                if (
                    event == "line"
                    and not flag[0]
                    and frame.f_code is flush_code
                    and frame.f_lineno == target
                ):
                    flag[0] = True
                    raise KeyboardInterrupt
                return _trace_flush

            with _restore_trace(_trace_flush):
                try:
                    session_reuse._flush_deferred()
                except KeyboardInterrupt:
                    saw_flush_interrupt = True
            assert not getattr(session_reuse._LOCK_STATE, "flushing", False), (
                f"_flush_deferred line {target_line} left flushing=True"
            )
            session_reuse._flush_deferred()
            assert ran[0] >= 1, f"_flush_deferred line {target_line} dropped callback (ran={ran})"
            assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []
        assert saw_flush_interrupt

        # 10) Interrupting _ReusableSession.shutdown() or _try_cache_or_retire() at any line
        #     must never drop the pool, double-own it, or leave locks held.
        for code in (
            session_reuse._ReusableSession.shutdown.__code__,
            session_reuse.SessionReuseCache._try_cache_or_retire.__code__,
        ):
            code_lines = sorted(
                {
                    lineno
                    for _, _, lineno in code.co_lines()
                    if lineno is not None and lineno > code.co_firstlineno
                }
            )
            saw_code_interrupt = False
            for target_line in code_lines:
                reuse_cache._pools = {}
                session_reuse._PENDING_REAP_POOLS.clear()
                session_reuse._RETIRE_EVENTS.clear()
                s_iso = reuse_cache.acquire(_FakePool, 1)
                p_iso = s_iso._real
                fired = [False]

                def _trace_shut(
                    frame, event, arg, target=target_line, flag=fired, target_code=code
                ):
                    if (
                        event == "line"
                        and not flag[0]
                        and frame.f_code is target_code
                        and frame.f_lineno == target
                    ):
                        flag[0] = True
                        raise KeyboardInterrupt
                    return _trace_shut

                with _restore_trace(_trace_shut):
                    try:
                        s_iso.shutdown()
                    except KeyboardInterrupt:
                        saw_code_interrupt = True
                in_pools = reuse_cache._pools.get(1) is p_iso
                in_pending = any(p is p_iso for p, _, _ in session_reuse._PENDING_REAP_POOLS)
                assert not (in_pools and in_pending), (
                    f"{code.co_name} line {target_line}: pool in BOTH _pools and _PENDING_REAP_POOLS"
                )
                assert not session_reuse._lock_owned(s_iso._lock)
                assert not session_reuse._lock_owned(reuse_cache._lock)
                assert not session_reuse._lock_owned(session_reuse._RETIRE_LOCK)
                s_iso.shutdown()
                reuse_cache.drain()
                session_reuse._reap_retires()
                assert p_iso.shut, f"{code.co_name} line {target_line} dropped pool on retry"
                assert reuse_cache._pools == {}
                assert session_reuse._PENDING_REAP_POOLS == []
                assert session_reuse._RETIRE_EVENTS == []
            assert saw_code_interrupt

        def _collect_code_objects(root_code):
            codes = [root_code]
            for const in root_code.co_consts:
                if hasattr(const, "co_lines"):
                    codes.extend(_collect_code_objects(const))
            return codes

        # 11) Interrupting drain() (or any of its inner helpers) at any line while draining
        #     a cached pool (including moving pending_pools -> started_* and finally cleanup)
        #     must never lose the pool or leave an unset event in _RETIRE_EVENTS.
        drain_codes = [
            c
            for c in _collect_code_objects(session_reuse.SessionReuseCache.drain.__code__)
            if c.co_name != "_run_pool_shutdown"
        ]
        saw_drain_interrupt = False
        for target_code in drain_codes:
            code_lines = sorted(
                {
                    lineno
                    for _, _, lineno in target_code.co_lines()
                    if lineno is not None and lineno > target_code.co_firstlineno
                }
            )
            for target_line in code_lines:
                p_cached = _FakePool(n_workers=1)
                p_cached._reuse_uses = 0
                reuse_cache._pools = {1: p_cached}
                session_reuse._PENDING_REAP_POOLS.clear()
                session_reuse._RETIRE_EVENTS.clear()
                fired = [False]

                def _trace_drain(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                    if (
                        event == "line"
                        and not flag[0]
                        and frame.f_code is tc
                        and frame.f_lineno == target
                    ):
                        flag[0] = True
                        raise KeyboardInterrupt
                    return _trace_drain

                with _restore_trace(_trace_drain):
                    try:
                        reuse_cache.drain()
                    except KeyboardInterrupt:
                        saw_drain_interrupt = True
                assert all(ev.is_set() for ev in session_reuse._RETIRE_EVENTS), (
                    f"drain/{target_code.co_name} line {target_line} left unset retire event"
                )
                assert not session_reuse._lock_owned(reuse_cache._lock)
                assert not session_reuse._lock_owned(session_reuse._RETIRE_LOCK)
                reuse_cache.drain()
                session_reuse._reap_retires()
                assert p_cached.shut, (
                    f"drain/{target_code.co_name} line {target_line} dropped cached pool"
                )
                assert reuse_cache._pools == {}
                assert session_reuse._PENDING_REAP_POOLS == []
                assert session_reuse._RETIRE_EVENTS == []
        assert saw_drain_interrupt

        # 12) Interrupting drain() or _reap_retires() at any line while detaching
        #     _PENDING_REAP_POOLS must never lose pending pools or leave stuck events.
        for fn, root_code in (
            (reuse_cache.drain, session_reuse.SessionReuseCache.drain.__code__),
            (session_reuse._reap_retires, session_reuse._reap_retires.__code__),
        ):
            for target_code in _collect_code_objects(root_code):
                if target_code.co_name == "_run_pool_shutdown":
                    continue
                fn_lines = sorted(
                    {
                        lineno
                        for _, _, lineno in target_code.co_lines()
                        if lineno is not None and lineno > target_code.co_firstlineno
                    }
                )
                for target_line in fn_lines:
                    p_pend = _FakePool(n_workers=1)
                    p_pend._reuse_uses = 0
                    session_reuse._PENDING_REAP_POOLS[:] = [(p_pend, True, False)]
                    session_reuse._RETIRE_EVENTS.clear()
                    fired = [False]

                    def _trace_fn(
                        frame, event, arg, target=target_line, flag=fired, tc=target_code
                    ):
                        if (
                            event == "line"
                            and not flag[0]
                            and frame.f_code is tc
                            and frame.f_lineno == target
                        ):
                            flag[0] = True
                            raise KeyboardInterrupt
                        return _trace_fn

                    with _restore_trace(_trace_fn):
                        try:
                            fn()
                        except KeyboardInterrupt:
                            pass
                    if not p_pend.shut:
                        assert any(p is p_pend for p, _, _ in session_reuse._PENDING_REAP_POOLS), (
                            f"{fn.__name__}/{target_code.co_name} line {target_line} dropped pending pool"
                        )
                    assert all(ev.is_set() for ev in session_reuse._RETIRE_EVENTS), (
                        f"{fn.__name__}/{target_code.co_name} line {target_line} left unset retire event"
                    )
                    session_reuse._PENDING_REAP_POOLS.clear()
                    session_reuse._RETIRE_EVENTS.clear()
    finally:
        if gc_was_enabled:
            gc.enable()


def test_cross_session_deferred_flush_does_not_deadlock(reuse_cache):
    """P1-1 / Round-5 P1-2: Cross-session reentrant finalizers must defer without AB-BA deadlock."""
    # 1) Deferred callback enqueued under s1._lock + cache._lock must not flush while s1._lock
    #    is still held (classic AB-BA with T2 holding s2._lock).
    s1 = reuse_cache.acquire(_FakePool, 1)
    s2 = reuse_cache.acquire(_FakePool, 2)
    t1_in_cache = threading.Event()
    t2_holds_s2 = threading.Event()
    release_t1 = threading.Event()
    t2_done = threading.Event()
    t1_done = threading.Event()
    errors: list[BaseException] = []

    class _SyncPools(dict):
        def get(self, key, default=None):
            res = super().get(key, default)
            if key == 1 and not t1_in_cache.is_set():
                t1_in_cache.set()
                release_t1.wait(timeout=5)
                # Finalizer runs while T1 holds s1._lock and cache._lock: defers s2.shutdown().
                s2.shutdown()
            return res

    reuse_cache._pools = _SyncPools()

    def _run_t1():
        try:
            s1.shutdown()
        except BaseException as exc:
            errors.append(exc)
        finally:
            t1_done.set()

    def _run_t2():
        try:
            with s2._lock:
                t2_holds_s2.set()
                assert t1_in_cache.wait(timeout=5)
                release_t1.set()
                time.sleep(0.05)
                s1.shutdown()
        except BaseException as exc:
            errors.append(exc)
        finally:
            t2_done.set()

    th1 = threading.Thread(target=_run_t1, daemon=True)
    th2 = threading.Thread(target=_run_t2, daemon=True)
    th1.start()
    th2.start()
    assert t1_done.wait(timeout=5), "T1 deadlocked across session locks"
    assert t2_done.wait(timeout=5), "T2 deadlocked across session locks"
    th1.join(timeout=1)
    th2.join(timeout=1)
    assert not errors
    assert s1._returned_to_cache and s2._returned_to_cache
    reuse_cache.drain()

    # 2) Symmetric two-thread __del__ finalizer AB-BA:
    #    T1: sa.shutdown -> clear() -> __del__ -> sb.shutdown
    #    T2: sb.shutdown -> clear() -> __del__ -> sa.shutdown
    #    Must defer cross-session shutdown while holding any session lock and never deadlock.
    barrier = threading.Barrier(2)
    del_errors: list[BaseException] = []

    class _CrossSessionFinalizer:
        def __init__(self, other):
            self.other = other

        def __del__(self):
            try:
                barrier.wait(timeout=5)
                self.other.shutdown()
            except BaseException as exc:
                del_errors.append(exc)

    sa = reuse_cache.acquire(_FakePool, 1)
    sb = reuse_cache.acquire(_FakePool, 2)
    sa._submit_failed = True
    sb._submit_failed = True
    sa._submitted_futures.append(_CrossSessionFinalizer(sb))
    sb._submitted_futures.append(_CrossSessionFinalizer(sa))
    ta = threading.Thread(target=sa.shutdown, daemon=True)
    tb = threading.Thread(target=sb.shutdown, daemon=True)
    ta.start()
    tb.start()
    ta.join(timeout=5)
    tb.join(timeout=5)
    assert not ta.is_alive(), "Symmetric cross-session __del__ deadlocked thread A"
    assert not tb.is_alive(), "Symmetric cross-session __del__ deadlocked thread B"
    assert not del_errors
    session_reuse._reap_retires()
    assert sa._real.shut and sb._real.shut

    # 3) Cyclic GC finalization: when a session lives inside an unreachable reference cycle,
    #    CPython clears weakrefs to the session BEFORE running __del__. Lock ownership must
    #    still be detected so reentrant shutdown defers instead of running twice.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        reentrant_observations: list[tuple[bool, bool]] = []
        gc_shutdown_calls: list[bool] = []

        class _GcPool(_FakePool):
            def shutdown(self, wait=True):
                gc_shutdown_calls.append(wait)
                super().shutdown()

        class _CyclicOwner:
            def __init__(self, sess):
                self.sess = sess
                self.peer = None

            def __del__(self):
                self.sess.shutdown()

        class _ReentrantFuture:
            def __init__(self, sess):
                self.sess = sess

            def done(self):
                reentrant_observations.append(
                    (session_reuse._lock_owned(self.sess._lock), self.sess._is_reentrant())
                )
                self.sess.shutdown()
                return True

            def cancelled(self):
                return False

            def exception(self):
                return None

        s_cyc = reuse_cache.acquire(_GcPool, 1)
        s_cyc._submit_failed = True
        s_cyc._submitted_futures.append(_ReentrantFuture(s_cyc))
        o1 = _CyclicOwner(s_cyc)
        o2 = _CyclicOwner(s_cyc)
        o1.peer = o2
        o2.peer = o1
        s_cyc._cycle_backref = o1
        del s_cyc, o1, o2
        gc.collect()
        session_reuse._reap_retires()
        assert reentrant_observations, "Cyclic GC __del__ did not run"
        assert all(owned and reentrant for owned, reentrant in reentrant_observations), (
            f"Cyclic GC broke reentrancy detection: {reentrant_observations}"
        )
        assert len(gc_shutdown_calls) == 1, (
            f"Cyclic GC reentrant shutdown ran {len(gc_shutdown_calls)} times"
        )
    finally:
        if gc_was_enabled:
            gc.enable()


def test_shutdown_interrupt_ownership_and_dead_retire_coverage(reuse_cache, monkeypatch):
    """Comprehensive line-by-line interrupt ownership & concurrency coverage (no shared undo)."""

    class _CountingPool(_FakePool):
        def __init__(self, n_workers, worker_pids=(), **kwargs):
            super().__init__(n_workers, **kwargs)
            self.shutdown_calls = 0
            self._reuse_worker_pids = worker_pids

        def shutdown(self, wait=True):
            self.shutdown_calls += 1
            self.shut = True

        def shutdown_abort(self, *args, **kwargs):
            self.shutdown_calls += 1
            self.shut = True

    def _collect_codes(code):
        out = [code]
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                out.extend(_collect_codes(const))
        return out

    # 1) Prior retire must not pollute a subsequent session's interrupted shutdown.
    s_prev = reuse_cache.acquire(_FakePool, 1)
    s_prev._submit_failed = True
    s_prev.shutdown()
    session_reuse._reap_retires()

    s_next = reuse_cache.acquire(_FakePool, 1)
    p_next = s_next._real
    s_next._submit_failed = True
    with monkeypatch.context() as mp:
        mp.setattr(
            session_reuse,
            "_safe_log",
            lambda msg: (_ for _ in ()).throw(KeyboardInterrupt())
            if "retiring pool:" in msg
            else None,
        )
        with pytest.raises(KeyboardInterrupt):
            s_next.shutdown()
    assert any(p is p_next for p, _, _ in session_reuse._PENDING_REAP_POOLS)
    reuse_cache.drain()
    session_reuse._reap_retires()
    assert p_next.shut

    # 2) Interrupting _try_cache_or_retire (including nested _cache_or_retire_locked) on any
    #    line must never produce double ownership (in both _pools and _PENDING_REAP_POOLS)
    #    or shut down a pool twice.
    for target_code in _collect_codes(
        session_reuse.SessionReuseCache._try_cache_or_retire.__code__
    ):
        lines = sorted(
            {
                lineno
                for _, _, lineno in target_code.co_lines()
                if lineno is not None and lineno > target_code.co_firstlineno
            }
        )
        for target_line in lines:
            s_c = reuse_cache.acquire(_CountingPool, 1)
            p_c = s_c._real
            fired = [False]

            def _trace_cache(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                if (
                    event == "line"
                    and not flag[0]
                    and frame.f_code is tc
                    and frame.f_lineno == target
                ):
                    flag[0] = True
                    raise KeyboardInterrupt
                return _trace_cache

            with _restore_trace(_trace_cache):
                try:
                    s_c.shutdown()
                except KeyboardInterrupt:
                    pass
            in_cache = reuse_cache._pools.get(1) is p_c
            in_pending = any(p is p_c for p, _, _ in session_reuse._PENDING_REAP_POOLS)
            assert not (in_cache and in_pending), (
                f"_try_cache_or_retire/{target_code.co_name} line {target_line} double-owned pool"
            )
            if in_cache:
                assert s_c._returned_to_cache is True and s_c._released is True
            reuse_cache.drain()
            session_reuse._reap_retires()
            if in_cache or in_pending:
                assert p_c.shutdown_calls == 1, (
                    f"_try_cache_or_retire/{target_code.co_name} line {target_line} "
                    f"shutdown_calls={p_c.shutdown_calls}"
                )

    # 3) Concurrent shutdown() interrupt + release_exit_joins() race: wrapper ownership state
    #    must be finalized BEFORE releasing self._lock so T2 cannot corrupt the cached pool.
    s_race = reuse_cache.acquire(_CountingPool, 1)
    p_race = s_race._real
    t2_go = threading.Event()
    t2_done = threading.Event()

    def _racer():
        if t2_go.wait(timeout=5):
            s_race.release_exit_joins()
            t2_done.set()

    racer_thread = threading.Thread(target=_racer, daemon=True)
    racer_thread.start()
    orig_try_cache = reuse_cache._try_cache_or_retire

    def _interrupt_after_cache(real, claim=None):
        orig_try_cache(real, claim=claim)
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(reuse_cache, "_try_cache_or_retire", _interrupt_after_cache)
        with pytest.raises(KeyboardInterrupt):
            s_race.shutdown()
    t2_go.set()
    assert t2_done.wait(timeout=5)
    racer_thread.join(timeout=1)
    assert s_race._returned_to_cache is True
    assert s_race._released is True
    assert reuse_cache._pools.get(1) is p_race
    assert not p_race.exit_joins_released
    reuse_cache.drain()
    assert p_race.shutdown_calls == 1

    # 4) Dead-pool shutdown + worker reaping line-by-line interrupt coverage across _retire_dead,
    #    _shutdown_nonblocking, and _reap_dead_workers with recorded worker identities:
    #    must shut down exactly once and never drop worker reaping.
    with monkeypatch.context() as mp:
        mp.setattr(session_reuse, "_recorded_workers_exited", lambda *a, **k: True)
        mp.setattr(session_reuse, "_kill_recorded_workers", lambda *a, **k: 0)
        for root_code in (
            session_reuse._ReusableSession._retire_dead.__code__,
            session_reuse._shutdown_nonblocking.__code__,
            session_reuse.SessionReuseCache._reap_dead_workers.__code__,
        ):
            for target_code in _collect_codes(root_code):
                if target_code.co_name == "_reap":
                    continue
                lines = sorted(
                    {
                        lineno
                        for _, _, lineno in target_code.co_lines()
                        if lineno is not None and lineno > target_code.co_firstlineno
                    }
                )
                for target_line in lines:
                    s_dead = reuse_cache.acquire(_CountingPool, 1)
                    p_dead = s_dead._real
                    p_dead._reuse_worker_pids = ((123456, b"fake-start"),)
                    p_dead._pool_dead = True
                    fired = [False]

                    def _trace_dead(
                        frame, event, arg, target=target_line, flag=fired, tc=target_code
                    ):
                        if (
                            event == "line"
                            and not flag[0]
                            and frame.f_code is tc
                            and frame.f_lineno == target
                        ):
                            flag[0] = True
                            raise KeyboardInterrupt
                        return _trace_dead

                    with _restore_trace(_trace_dead):
                        try:
                            s_dead.shutdown()
                        except KeyboardInterrupt:
                            pass
                    has_reaper = bool(session_reuse._RETIRE_THREADS)
                    has_pending = any(p is p_dead for p, _, _ in session_reuse._PENDING_REAP_POOLS)
                    assert has_reaper or has_pending, (
                        f"{target_code.co_name} line {target_line} dropped dead-pool reaping"
                    )
                    reuse_cache.drain()
                    session_reuse._reap_retires()
                    assert p_dead.shutdown_calls == 1, (
                        f"{target_code.co_name} line {target_line} "
                        f"shutdown_calls={p_dead.shutdown_calls}"
                    )

    # 5) Interrupting submit() while recording unfinished futures must never allow shutdown()
    #    to return the still-busy pool to the cache.
    for target_code in _collect_codes(session_reuse._ReusableSession.submit.__code__):
        lines = sorted(
            {
                lineno
                for _, _, lineno in target_code.co_lines()
                if lineno is not None and lineno > target_code.co_firstlineno
            }
        )
        for target_line in lines:
            s_sub = reuse_cache.acquire(_CountingPool, 1)
            p_sub = s_sub._real
            unfinished = concurrent.futures.Future()
            submitted = [False]

            def _submit_unfinished(*a, **k):
                submitted[0] = True
                return [unfinished]

            p_sub.submit = _submit_unfinished
            fired = [False]

            def _trace_sub(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                if (
                    event == "line"
                    and not flag[0]
                    and frame.f_code is tc
                    and frame.f_lineno == target
                ):
                    flag[0] = True
                    raise KeyboardInterrupt
                return _trace_sub

            with _restore_trace(_trace_sub):
                try:
                    s_sub.submit(lambda: None)
                except KeyboardInterrupt:
                    pass
            assert s_sub._inflight_submits == 0, (
                f"submit/{target_code.co_name} line {target_line} leaked _inflight_submits="
                f"{s_sub._inflight_submits}"
            )
            s_sub.shutdown()
            if submitted[0]:
                assert reuse_cache._pools.get(1) is not p_sub, (
                    f"submit/{target_code.co_name} line {target_line} cached pool with pending work"
                )
            reuse_cache.drain()
            session_reuse._reap_retires()

    # 6) Interrupting abandon(), shutdown_abort(), or shutdown() graceful-retire inside
    #    self._lock must finalize ownership BEFORE releasing self._lock (never double-owned
    #    with a concurrent shutdown()/shutdown_abort(), never shut down twice, never lost).
    for op_name, root_code in (
        ("abandon", session_reuse._ReusableSession.abandon.__code__),
        ("shutdown_abort", session_reuse._ReusableSession.shutdown_abort.__code__),
        ("shutdown_graceful", session_reuse._ReusableSession.shutdown.__code__),
    ):
        for target_code in _collect_codes(root_code):
            lines = sorted(
                {
                    lineno
                    for _, _, lineno in target_code.co_lines()
                    if lineno is not None and lineno > target_code.co_firstlineno
                }
            )
            for target_line in lines:
                s_op = reuse_cache.acquire(_CountingPool, 1)
                p_op = s_op._real
                if op_name == "shutdown_graceful":
                    s_op._submit_failed = True
                fired = [False]

                def _trace_op(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                    if (
                        event == "line"
                        and not flag[0]
                        and frame.f_code is tc
                        and frame.f_lineno == target
                    ):
                        flag[0] = True
                        raise KeyboardInterrupt
                    return _trace_op

                with _restore_trace(_trace_op):
                    try:
                        if op_name == "abandon":
                            s_op.abandon()
                        elif op_name == "shutdown_abort":
                            s_op.shutdown_abort()
                        else:
                            s_op.shutdown()
                    except KeyboardInterrupt:
                        pass
                # Simulate a concurrent thread immediately invoking shutdown() / shutdown_abort().
                if op_name == "shutdown_graceful":
                    s_op.shutdown_abort()
                else:
                    s_op.shutdown()
                in_cache = reuse_cache._pools.get(1) is p_op
                in_pending = any(p is p_op for p, _, _ in session_reuse._PENDING_REAP_POOLS)
                assert not (in_cache and in_pending), (
                    f"{op_name}/{target_code.co_name} line {target_line} double-owned pool"
                )
                reuse_cache.drain()
                session_reuse._reap_retires()
                assert p_op.shutdown_calls == 1, (
                    f"{op_name}/{target_code.co_name} line {target_line} "
                    f"shutdown_calls={p_op.shutdown_calls}"
                )

    # 7) Interrupting _start_retire() at every line (normal + RuntimeError fallback)
    #    must never leave an unstarted thread in _RETIRE_THREADS or an unset event in _RETIRE_EVENTS.
    for force_runtime_error in (False, True):
        for target_code in _collect_codes(session_reuse.SessionReuseCache._start_retire.__code__):
            if target_code.co_name in ("_dispose", "_shutdown"):
                continue
            lines = sorted(
                {
                    lineno
                    for _, _, lineno in target_code.co_lines()
                    if lineno is not None and lineno > target_code.co_firstlineno
                }
            )
            for target_line in lines:
                s_first = reuse_cache.acquire(_FakePool, 1)
                s_dup = reuse_cache.acquire(_FakePool, 1)
                p_dup = s_dup._real
                s_first.shutdown()
                fired = [False]

                def _trace_start(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                    if (
                        event == "line"
                        and not flag[0]
                        and frame.f_code is tc
                        and frame.f_lineno == target
                    ):
                        flag[0] = True
                        raise KeyboardInterrupt
                    return _trace_start

                with monkeypatch.context() as mp:
                    if force_runtime_error:
                        mp.setattr(
                            threading.Thread,
                            "start",
                            lambda self: (_ for _ in ()).throw(
                                RuntimeError("can't start new thread")
                            ),
                        )
                    with _restore_trace(_trace_start):
                        try:
                            s_dup.shutdown()
                        except KeyboardInterrupt:
                            pass
                assert all(ev.is_set() for ev in session_reuse._RETIRE_EVENTS), (
                    f"_start_retire/{target_code.co_name} line {target_line} "
                    f"(rt={force_runtime_error}) left unset event"
                )
                assert all(
                    t.ident is not None or session_reuse._RETIRE_THREAD_DONE[t].is_set()
                    for t in session_reuse._RETIRE_THREADS
                ), (
                    f"_start_retire/{target_code.co_name} line {target_line} "
                    f"(rt={force_runtime_error}) left unstarted thread"
                )
                reuse_cache.drain()
                session_reuse._reap_retires()
                assert p_dup.shut, (
                    f"_start_retire/{target_code.co_name} line {target_line} "
                    f"(rt={force_runtime_error}) dropped duplicate pool"
                )

    # 8) Interrupting drain() during Thread.start() RuntimeError fallback must never drop pools
    #    or shut down any pool more than once.
    for target_code in _collect_codes(session_reuse.SessionReuseCache.drain.__code__):
        if target_code.co_name == "_run_pool_shutdown":
            continue
        lines = sorted(
            {
                lineno
                for _, _, lineno in target_code.co_lines()
                if lineno is not None and lineno > target_code.co_firstlineno
            }
        )
        for target_line in lines:
            p_cached = _CountingPool(n_workers=1)
            p_cached._reuse_uses = 0
            reuse_cache._pools = {1: p_cached}
            fired = [False]

            def _trace_drain_rt(frame, event, arg, target=target_line, flag=fired, tc=target_code):
                if (
                    event == "line"
                    and not flag[0]
                    and frame.f_code is tc
                    and frame.f_lineno == target
                ):
                    flag[0] = True
                    raise KeyboardInterrupt
                return _trace_drain_rt

            with monkeypatch.context() as mp:
                mp.setattr(
                    threading.Thread,
                    "start",
                    lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread")),
                )
                with _restore_trace(_trace_drain_rt):
                    try:
                        reuse_cache.drain()
                    except KeyboardInterrupt:
                        pass
            reuse_cache.drain()
            session_reuse._reap_retires()
            assert p_cached.shutdown_calls == 1, (
                f"drain(RuntimeError)/{target_code.co_name} line {target_line} "
                f"shutdown_calls={p_cached.shutdown_calls}"
            )

    # 9) Interrupting acquire() during cached worker reset must enqueue the popped pool for
    #    retirement instead of orphaning it; duplicate/concurrent shutdown_abort() must run once;
    #    and _restore_trace() must preserve any pre-existing tracer.
    s_acq = reuse_cache.acquire(_CountingPool, 1)
    p_acq = s_acq._real
    s_acq.shutdown()
    assert reuse_cache._pools.get(1) is p_acq
    with monkeypatch.context() as mp:
        mp.setattr(
            session_reuse,
            "submit_sync_per_worker",
            lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        with pytest.raises(KeyboardInterrupt):
            reuse_cache.acquire(_CountingPool, 1)
    assert any(p is p_acq for p, _, _ in session_reuse._PENDING_REAP_POOLS)
    reuse_cache.drain()
    session_reuse._reap_retires()
    assert p_acq.shutdown_calls == 1

    # Duplicate sequential and concurrent shutdown_abort() calls must invoke abort at most once.
    s_dup_ab = reuse_cache.acquire(_CountingPool, 1)
    p_dup_ab = s_dup_ab._real
    s_dup_ab.shutdown_abort()
    s_dup_ab.shutdown_abort()
    assert s_dup_ab._released is True
    assert p_dup_ab.shutdown_calls == 1

    s_conc_ab = reuse_cache.acquire(_CountingPool, 1)
    p_conc_ab = s_conc_ab._real
    ab_barrier = threading.Barrier(2)
    ab_threads = [
        threading.Thread(
            target=lambda: (ab_barrier.wait(timeout=5), s_conc_ab.shutdown_abort()),
            daemon=True,
        )
        for _ in range(2)
    ]
    for th in ab_threads:
        th.start()
    for th in ab_threads:
        th.join(timeout=5)
    assert s_conc_ab._released is True
    assert p_conc_ab.shutdown_calls == 1

    def _sentinel_trace(frame, event, arg):
        return _sentinel_trace

    prev_outer = sys.gettrace()
    sys.settrace(_sentinel_trace)
    try:
        with _restore_trace(lambda f, e, a: None):
            pass
        assert sys.gettrace() is _sentinel_trace
    finally:
        sys.settrace(prev_outer)


def test_chained_deferred_callbacks_and_submit_flush(reuse_cache):
    """P1-8 & P2-1/P2-2: Chained deferred callbacks flush completely; submit/submit_sync defer then flush."""
    # P1-8: Callback A completing while deferring independent callback B (and B -> C)
    # must count as progress so drain() finishes the entire chain in one call.
    sa = reuse_cache.acquire(_FakePool, 1)
    sb = reuse_cache.acquire(_FakePool, 2)
    sc = reuse_cache.acquire(_FakePool, 3)
    pa, pb, pc = sa._real, sb._real, sc._real
    chained_b = [False]
    chained_c = [False]

    class _ChainPools(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key == 1 and not chained_b[0]:
                chained_b[0] = True
                sb.shutdown()
            elif key == 2 and not chained_c[0]:
                chained_c[0] = True
                sc.shutdown()

    reuse_cache._pools = _ChainPools()
    with reuse_cache._lock:
        sa.shutdown()
    assert len(getattr(session_reuse._LOCK_STATE, "deferred", [])) == 1
    reuse_cache.drain()
    assert pa.shut and pb.shut and pc.shut
    assert reuse_cache._pools == {}
    assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []

    # P2-1 / P2-2: submit() must actually defer cross-session shutdown while self._lock is held,
    # then flush it on exit.
    s_submit = reuse_cache.acquire(_FakePool, 1)
    s_other = reuse_cache.acquire(_FakePool, 2)
    p_other = s_other._real
    saw_deferred_in_submit = [False]

    class _DeferringSubmitList(list):
        def extend(self, items):
            super().extend(items)
            s_other.shutdown()
            # s_submit._lock is currently held: s_other.shutdown() MUST be deferred, not run inline.
            assert len(getattr(session_reuse._LOCK_STATE, "deferred", [])) == 1
            assert 2 not in reuse_cache._pools
            saw_deferred_in_submit[0] = True

    s_submit._submitted_futures = _DeferringSubmitList()
    fut = concurrent.futures.Future()
    fut.set_result(42)
    s_submit._real.submit = lambda *a, **k: [fut]
    s_submit.submit(lambda: 42)
    assert saw_deferred_in_submit == [True]
    assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []
    assert reuse_cache._pools.get(2) is p_other

    # submit_sync() without .submit() must also defer while lock is held and flush on exit.
    s_sync = reuse_cache.acquire(_FakePool, 3)
    s_other2 = reuse_cache.acquire(_FakePool, 4)
    p_other2 = s_other2._real
    s_sync._real.submit = None
    saw_deferred_in_sync = [False]

    def _sync_fn(*a, **k):
        with s_sync._lock:
            s_other2.shutdown()
            assert len(getattr(session_reuse._LOCK_STATE, "deferred", [])) == 1
            assert 4 not in reuse_cache._pools
            saw_deferred_in_sync[0] = True
        return [99]

    s_sync._real.submit_sync = _sync_fn
    assert s_sync.submit_sync(lambda: 99) == [99]
    assert saw_deferred_in_sync == [True]
    assert getattr(session_reuse._LOCK_STATE, "deferred", []) == []
    assert reuse_cache._pools.get(4) is p_other2
    s_submit.shutdown()
    s_sync.shutdown()


def test_acquire_and_spawn_fresh_interrupt_every_line_preserves_ownership(reuse_cache):
    """Every line of acquire()/_acquire_managed()/_spawn_fresh() keeps pool ownership."""
    created: list["_TrackedPool"] = []

    class _TrackedPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            super().__init__(n_workers, wait_shutdown=wait_shutdown, env_overrides=env_overrides)
            self.shutdown_calls = 0
            created.append(self)

        def shutdown(self, wait=True):
            self.shutdown_calls += 1
            self.shut = True

    def _collect_lines(scenario: str) -> list[tuple[str, int]]:
        lines: list[tuple[str, int]] = []
        target_names = {"acquire", "_acquire_managed", "_spawn_fresh"}

        def _rec(frame, event, arg):
            if event == "line" and frame.f_code.co_name in target_names:
                lines.append((frame.f_code.co_name, frame.f_lineno))
            return _rec

        if scenario == "cached":
            s0 = reuse_cache.acquire(_TrackedPool, 2)
            s0.shutdown()
        with _restore_trace(_rec):
            s = reuse_cache.acquire(_TrackedPool, 2)
        s.shutdown()
        reuse_cache.drain()
        return lines

    for scenario in ("cached", "fresh"):
        seq = _collect_lines(scenario)
        assert seq
        for idx, (fn_name, lineno) in enumerate(seq):
            created.clear()
            reuse_cache.drain()
            if scenario == "cached":
                s0 = reuse_cache.acquire(_TrackedPool, 2)
                s0.shutdown()

            seen = [0]

            def _inject(frame, event, arg, target_idx=idx, target_fn=fn_name, target_line=lineno):
                if event == "line" and frame.f_code.co_name in {
                    "acquire",
                    "_acquire_managed",
                    "_spawn_fresh",
                }:
                    cur = seen[0]
                    seen[0] += 1
                    if cur == target_idx:
                        assert (frame.f_code.co_name, frame.f_lineno) == (target_fn, target_line)
                        raise KeyboardInterrupt(f"interrupt {target_fn}:{target_line}")
                return _inject

            with pytest.raises(KeyboardInterrupt):
                with _restore_trace(_inject):
                    reuse_cache.acquire(_TrackedPool, 2)

            reuse_cache.drain()
            gc.collect()
            reuse_cache.drain()
            for pool in created:
                assert pool.shutdown_calls == 1, (
                    f"scenario={scenario} {fn_name}:{lineno} left shutdown_calls={pool.shutdown_calls}"
                )


def test_background_retire_thread_flushes_deferred_cyclic_gc_finalizer(reuse_cache, monkeypatch):
    """Deferred cyclic-GC finalizer on a background retire thread must not vanish on thread exit."""

    class _CountingPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            super().__init__(n_workers, wait_shutdown=wait_shutdown, env_overrides=env_overrides)
            self.shutdown_calls = 0

        def shutdown(self, wait=True):
            self.shutdown_calls += 1
            self.shut = True

    s_victim = reuse_cache.acquire(_CountingPool, 2)
    victim_pool = s_victim._real

    class _CyclicOwner:
        def __init__(self, session):
            self.session = session
            self.other = None

        def __del__(self):
            self.session.shutdown()

    # Create an unreachable reference cycle owning s_victim so cyclic GC
    # invokes _CyclicOwner.__del__() -> s_victim.shutdown() on whichever
    # thread triggers gc.collect().
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        owner_a = _CyclicOwner(s_victim)
        owner_b = {"owner": owner_a}
        owner_a.other = owner_b
        victim_ref = weakref.ref(s_victim)
        del s_victim, owner_a, owner_b

        s_retire = reuse_cache.acquire(_CountingPool, 3)
        s_retire._real._reuse_worker_pids = ()
        orig_enqueue = session_reuse._enqueue_pending_reap_locked
        triggered = threading.Event()
        saw_deferred = [0]

        def _gc_under_retire_lock(real, **kwargs):
            orig_enqueue(real, **kwargs)
            if not triggered.is_set() and threading.current_thread().name == "session-reuse-retire":
                triggered.set()
                gc.collect()
                saw_deferred[0] = len(getattr(session_reuse._LOCK_STATE, "deferred", []) or ())

        monkeypatch.setattr(session_reuse, "_enqueue_pending_reap_locked", _gc_under_retire_lock)
        # Force _dispose() to hit its incomplete-retirement path under _RETIRE_LOCK.
        s_retire._real.release_exit_joins = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        reuse_cache._start_retire(s_retire._real, broken=True)
        session_reuse._reap_retires()
        reuse_cache.drain()
    finally:
        if gc_was_enabled:
            gc.enable()

    assert triggered.is_set()
    assert saw_deferred[0] >= 1
    assert victim_ref() is None
    assert victim_pool.shutdown_calls == 1


def test_submit_and_submit_sync_interrupt_during_error_handling_never_recaches(reuse_cache):
    """Interrupt on any line of submit()/submit_sync() error cleanup must never re-cache."""
    for mode in ("submit", "submit_sync"):
        s_probe = reuse_cache.acquire(_FakePool, 2)
        if mode == "submit":
            s_probe._real.submit = lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("submit boom")
            )
        else:
            s_probe._real.submit = None
            s_probe._real.submit_sync = lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("submit_sync boom")
            )

        err_lines: list[int] = []
        in_handler = [False]
        fn_name = "_run_submit" if mode == "submit" else "_run_submit_sync"

        def _rec(frame, event, arg):
            if frame.f_code.co_name == fn_name:
                if event == "exception":
                    in_handler[0] = True
                elif event == "line" and in_handler[0]:
                    err_lines.append(frame.f_lineno)
            return _rec

        with pytest.raises(RuntimeError):
            with _restore_trace(_rec):
                getattr(s_probe, mode)(lambda: None)
        s_probe.shutdown()
        reuse_cache.drain()
        assert err_lines

        for target_line in err_lines:
            s = reuse_cache.acquire(_FakePool, 2)
            real = s._real
            if mode == "submit":
                real.submit = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("submit boom"))
            else:
                real.submit = None
                real.submit_sync = lambda *a, **k: (_ for _ in ()).throw(
                    RuntimeError("submit_sync boom")
                )

            saw_exc = [False]
            injected = [False]

            def _inject(frame, event, arg, line=target_line):
                if frame.f_code.co_name == fn_name:
                    if event == "exception" and isinstance(arg[1], RuntimeError):
                        saw_exc[0] = True
                    elif (
                        event == "line"
                        and saw_exc[0]
                        and not injected[0]
                        and frame.f_lineno == line
                    ):
                        injected[0] = True
                        raise KeyboardInterrupt(f"interrupt {mode} handler line {line}")
                return _inject

            with pytest.raises(KeyboardInterrupt):
                with _restore_trace(_inject):
                    getattr(s, mode)(lambda: None)
            assert injected[0]
            s.shutdown()
            assert 2 not in reuse_cache._pools, (
                f"{mode} error-handler interrupt at line {target_line} wrongly re-cached pool"
            )
            reuse_cache.drain()
            assert real.shut


def test_shutdown_nonblocking_entry_and_return_event_interrupts(reuse_cache, monkeypatch):
    """Entry-line interrupt inside shutdown() must retry; return-event interrupt fails safe."""
    monkeypatch.setattr(session_reuse, "_worker_start_time", lambda _pid: None)

    class _IdempotentPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            super().__init__(n_workers, wait_shutdown=wait_shutdown, env_overrides=env_overrides)
            self.call_count = 0
            self.teardown_count = 0

        def shutdown(self, wait=True):
            self.call_count += 1
            if not self.shut:
                self.shut = True
                self.teardown_count += 1

    # Case 1: KeyboardInterrupt on the FIRST executable line inside real.shutdown()
    # during synchronous nonblocking retirement fallback (before teardown starts).
    # Recovery must keep needs_shutdown=True and retry on drain().
    s1 = reuse_cache.acquire(_IdempotentPool, 2)
    real1 = s1._real
    real1._reuse_worker_pids = ((999999999, b"dummy-start"),)
    s1.release_exit_joins()
    entry_injected = [False]

    def _inject_on_entry(frame, event, arg):
        if event == "line" and frame.f_code.co_name == "shutdown" and not entry_injected[0]:
            if frame.f_locals.get("self") is real1:
                entry_injected[0] = True
                raise KeyboardInterrupt("interrupt on shutdown entry")
        return _inject_on_entry

    with monkeypatch.context() as mp:
        mp.setattr(
            threading.Thread,
            "start",
            lambda self: (_ for _ in ()).throw(RuntimeError("thread start rejected")),
        )
        with pytest.raises(KeyboardInterrupt):
            with _restore_trace(_inject_on_entry):
                s1.shutdown()

    assert entry_injected[0]
    assert not real1.shut
    assert real1.call_count == 0
    assert any(p is real1 and needs_sd for p, needs_sd, _ in session_reuse._PENDING_REAP_POOLS)
    reuse_cache.drain()
    assert real1.shut
    assert real1.teardown_count == 1
    assert real1.call_count == 1

    # Case 2: KeyboardInterrupt on real.shutdown()'s return event inside pending-reap drain.
    # Recovery keeps needs_shutdown=True (fail-safe at-least-once) and idempotent shutdown
    # performs real teardown exactly once.
    pool2 = _IdempotentPool(2, wait_shutdown=True)
    pool2._reuse_worker_pids = ((999999999, b"dummy-start"),)
    done2 = threading.Event()
    session_reuse._RETIRE_EVENTS.append(done2)
    return_injected = [False]

    def _inject_on_return(frame, event, arg):
        if event == "return" and frame.f_code.co_name == "shutdown" and not return_injected[0]:
            if frame.f_locals.get("self") is pool2:
                return_injected[0] = True
                raise KeyboardInterrupt("interrupt on pending-reap shutdown return")
        return _inject_on_return

    with pytest.raises(KeyboardInterrupt):
        with _restore_trace(_inject_on_return):
            session_reuse._drain_pending_reap_pools([(pool2, True, False)], done2, 1.0)

    assert return_injected[0]
    assert pool2.shut
    assert pool2.teardown_count == 1
    assert any(p is pool2 and needs_sd for p, needs_sd, _ in session_reuse._PENDING_REAP_POOLS)
    reuse_cache.drain()
    assert pool2.shut
    assert pool2.teardown_count == 1


def test_flush_deferred_orphaned_queue_interrupt_every_line_preserves_callbacks(reuse_cache):
    """Interrupt on any line of _flush_deferred() must never drop _ORPHANED_DEFERRED entries."""
    lines: list[int] = []
    outer_frame: list[object] = [None]

    def _rec(frame, event, arg):
        if frame.f_code.co_name == "_flush_deferred":
            if event == "call" and outer_frame[0] is None:
                outer_frame[0] = frame
            elif event == "line" and frame is outer_frame[0]:
                lines.append(frame.f_lineno)
        return _rec

    s_probe = reuse_cache.acquire(_FakePool, 2)
    session_reuse._ORPHANED_DEFERRED.append((s_probe.shutdown, (id(s_probe), "shutdown")))
    with _restore_trace(_rec):
        session_reuse._flush_deferred()
    assert s_probe._released
    reuse_cache.drain()
    assert lines

    for idx, target_line in enumerate(lines):
        s = reuse_cache.acquire(_FakePool, 2)
        real = s._real
        session_reuse._ORPHANED_DEFERRED.clear()
        session_reuse._LOCK_STATE.deferred = []
        session_reuse._ORPHANED_DEFERRED.append((s.shutdown, (id(s), "shutdown")))
        seen = [0]
        inj_frame: list[object] = [None]

        def _inject(frame, event, arg, ti=idx, tl=target_line):
            if frame.f_code.co_name == "_flush_deferred":
                if event == "call" and inj_frame[0] is None:
                    inj_frame[0] = frame
                elif event == "line" and frame is inj_frame[0]:
                    cur = seen[0]
                    seen[0] += 1
                    if cur == ti:
                        assert frame.f_lineno == tl
                        raise KeyboardInterrupt(f"interrupt _flush_deferred:{tl}")
            return _inject

        with pytest.raises(KeyboardInterrupt):
            with _restore_trace(_inject):
                session_reuse._flush_deferred()

        reuse_cache.drain()
        assert s._released, f"_flush_deferred:{target_line} dropped orphaned deferred callback"
        assert real.shut, f"_flush_deferred:{target_line} left pool un-shutdown after drain()"


def test_drain_loops_when_background_shutdown_thread_returns_another_pool(reuse_cache):
    """A pool returned to cache by a background drain thread's deferred finalizer must also drain."""
    s_keep = reuse_cache.acquire(_FakePool, 2)
    keep_pool = s_keep._real
    s_drain = reuse_cache.acquire(_FakePool, 3)
    drain_pool = s_drain._real

    def _shutdown_triggering_deferred(wait=True):
        drain_pool.shut = True
        with session_reuse._RETIRE_LOCK:
            # Simulates cyclic GC invoking s_keep.shutdown() while the drain thread holds a lock.
            s_keep.shutdown()
            assert len(getattr(session_reuse._LOCK_STATE, "deferred", []) or ()) == 1

    drain_pool.shutdown = _shutdown_triggering_deferred
    s_drain.shutdown()
    assert 3 in reuse_cache._pools

    reuse_cache.drain()
    assert reuse_cache._pools == {}
    assert drain_pool.shut
    assert keep_pool.shut


def test_acquire_own_return_event_interrupt_cleans_up_pool(reuse_cache):
    """KeyboardInterrupt on acquire()'s own return event must still release the pool via __del__."""

    class _CountingPool(_FakePool):
        def __init__(self, n_workers, wait_shutdown=False, env_overrides=None):
            super().__init__(n_workers, wait_shutdown=wait_shutdown, env_overrides=env_overrides)
            self.shutdown_calls = 0

        def shutdown(self, wait=True):
            self.shutdown_calls += 1
            self.shut = True

    created: list[_CountingPool] = []

    def _make_pool(*args, **kwargs):
        p = _CountingPool(*args, **kwargs)
        created.append(p)
        return p

    injected = [False]

    def _inject_acquire_return(frame, event, arg):
        if event == "return" and frame.f_code.co_name == "acquire" and not injected[0]:
            injected[0] = True
            raise KeyboardInterrupt("interrupt on acquire return")
        return _inject_acquire_return

    with pytest.raises(KeyboardInterrupt):
        with _restore_trace(_inject_acquire_return):
            reuse_cache.acquire(_make_pool, 2)

    assert injected[0]
    assert len(created) == 1
    gc.collect()
    reuse_cache.drain()
    assert created[0].shutdown_calls == 1


def test_reuse_cache_fixture_does_not_swallow_outer_retire_thread_fallback(monkeypatch):
    """Outer background retire thread fallback and thread-local deferred callbacks survive fixture swap."""
    outer_pending: list = []
    outer_threads: list = []
    outer_done: dict = {}
    outer_pool: dict = {}
    outer_orphaned: list = []
    outer_lock_state = threading.local()
    monkeypatch.setattr(session_reuse, "_PENDING_REAP_POOLS", outer_pending)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREADS", outer_threads)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_DONE", outer_done)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_POOL", outer_pool)
    monkeypatch.setattr(session_reuse, "_ORPHANED_DEFERRED", outer_orphaned)
    monkeypatch.setattr(session_reuse, "_LOCK_STATE", outer_lock_state)

    entered = threading.Event()
    release_outer = threading.Event()
    outer_cache = SessionReuseCache()
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(session_reuse, "_prefetcher", lambda: None)
    monkeypatch.setattr(session_reuse, "submit_sync_per_worker", lambda _s, _fn: None)
    outer_victim = outer_cache.acquire(_FakePool, 4)
    outer_victim_pool = outer_victim._real

    class _BlockingPool(_FakePool):
        def __init__(self):
            super().__init__(2, wait_shutdown=True)
            self.shutdown_calls = 0

        def release_exit_joins(self):
            with session_reuse._RETIRE_LOCK:
                # Queue a deferred callback on this thread's outer_lock_state BEFORE
                # the inner reuse_cache fixture replaces session_reuse._LOCK_STATE.
                outer_victim.shutdown()
            entered.set()
            assert release_outer.wait(timeout=5.0)
            raise RuntimeError("outer retire failed")

        def shutdown(self, wait=True):
            self.shutdown_calls += 1
            self.shut = True

    pool = _BlockingPool()
    SessionReuseCache._start_retire(pool, broken=True)
    assert entered.wait(timeout=5.0)

    with pytest.MonkeyPatch.context() as inner_mp:
        _ = _make_reuse_cache(inner_mp)
        inner_pending = session_reuse._PENDING_REAP_POOLS
        release_outer.set()
        for t in list(outer_threads):
            t.join(timeout=5.0)
        assert inner_pending == []

    assert any(p is pool and needs_sd for p, needs_sd, _ in outer_pending)
    session_reuse._reap_retires()
    outer_cache.drain()
    assert pool.shutdown_calls == 1
    assert outer_victim._released
    assert outer_victim_pool.shut


def test_drain_catches_pool_returned_by_unlocked_gc_finalizer_on_background_thread(
    reuse_cache,
):
    """drain() must not exit while a background GC finalizer directly re-caches a pool."""
    finalizer_threads: list[threading.Thread] = []

    class _CyclicWrapper:
        def __init__(self, session):
            self.session = session
            self.ref = None

        def __del__(self):
            finalizer_threads.append(threading.current_thread())
            self.session.shutdown()

    class _GcTriggerPool(_FakePool):
        def shutdown(self, wait=True):
            # Trigger cyclic GC outside any reuse lock so __del__ returns victim_pool
            # directly into reuse_cache._pools without incrementing _GLOBAL_FLUSH_COUNT.
            gc.collect()
            super().shutdown()

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        victim = reuse_cache.acquire(_FakePool, 2)
        victim_pool = victim._real
        cyc = _CyclicWrapper(victim)
        cyc.ref = cyc
        del victim, cyc

        s_trigger = reuse_cache.acquire(_GcTriggerPool, 3)
        s_trigger.shutdown()

        assert not finalizer_threads
        assert not victim_pool.shut
        flushed_before = session_reuse._global_flush_count()
        reuse_cache.drain()
        assert len(finalizer_threads) == 1
        assert finalizer_threads[0] is not threading.current_thread()
        assert session_reuse._global_flush_count() == flushed_before
        assert reuse_cache._pools == {}
        assert victim_pool.shut

        # Also verify a background GC finalizer that retires (rather than re-caches)
        # a pool is joined before drain() returns.
        finalizer_threads.clear()
        victim2 = reuse_cache.acquire(_FakePool, 2)
        victim2_pool = victim2._real
        victim2._submit_failed = True
        cyc2 = _CyclicWrapper(victim2)
        cyc2.ref = cyc2
        del victim2, cyc2

        s_trigger2 = reuse_cache.acquire(_GcTriggerPool, 3)
        s_trigger2.shutdown()
        assert not finalizer_threads
        assert not victim2_pool.shut
        reuse_cache.drain()
        assert len(finalizer_threads) == 1
        assert finalizer_threads[0] is not threading.current_thread()
        assert reuse_cache._pools == {}
        assert victim2_pool.shut
        assert not session_reuse._RETIRE_THREADS

        # Also verify cyclic GC firing on ANY line of drain()'s final exit check
        # before the terminal ``return`` (which emits only RETURN_CONST + C lock
        # __exit__ with no allocations) is caught and drained before drain() returns.
        drain_code = SessionReuseCache.drain.__code__
        final_check_lines = sorted(
            {
                lineno
                for _, _, lineno in drain_code.co_lines()
                if lineno is not None and lineno >= drain_code.co_firstlineno
            }
        )[-12:-1]
        assert final_check_lines
        fired_count = 0
        for target_line in final_check_lines:
            finalizer_threads.clear()
            victim3 = reuse_cache.acquire(_FakePool, 2)
            victim3_pool = victim3._real
            cyc3 = _CyclicWrapper(victim3)
            cyc3.ref = cyc3
            del victim3, cyc3

            gc_fired = [False]

            def _trace_final_lock_check(
                frame, event, arg, tgt=target_line, flag=gc_fired, dc=drain_code
            ):
                if event == "line" and not flag[0] and frame.f_code is dc and frame.f_lineno == tgt:
                    flag[0] = True
                    gc.collect()
                return _trace_final_lock_check

            assert not finalizer_threads
            assert not victim3_pool.shut
            with _restore_trace(_trace_final_lock_check):
                reuse_cache.drain()
            if gc_fired[0]:
                fired_count += 1
                assert len(finalizer_threads) == 1
                assert finalizer_threads[0] is threading.current_thread()
                assert reuse_cache._pools == {}, f"drain line {target_line} left pool cached"
                assert victim3_pool.shut, f"drain line {target_line} left pool unshut"
                assert not getattr(session_reuse._LOCK_STATE, "deferred", None)
            else:
                assert not finalizer_threads
                gc.collect()
                reuse_cache.drain()
                assert len(finalizer_threads) == 1
        assert fired_count >= 5
    finally:
        if gc_was_enabled:
            gc.enable()


def test_sync_fallback_return_event_interrupt_preserves_pool_ownership(reuse_cache, monkeypatch):
    """Interrupting on the return event of _start_retire or _try_cache_or_retire preserves ownership."""

    def _fail_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _fail_start)

    for target_name, target_code in (
        ("_start_retire", SessionReuseCache._start_retire.__code__),
        ("_try_cache_or_retire", SessionReuseCache._try_cache_or_retire.__code__),
    ):
        s_keep = reuse_cache.acquire(_FakePool, 2)
        s_dup = reuse_cache.acquire(_FakePool, 2)
        dup_pool = s_dup._real
        s_keep.shutdown()

        fired = [False]

        def _trace_return(frame, event, arg, tc=target_code, flag=fired):
            if event == "return" and not flag[0] and frame.f_code is tc:
                flag[0] = True
                raise KeyboardInterrupt
            return _trace_return

        with _restore_trace(_trace_return):
            with pytest.raises(KeyboardInterrupt):
                s_dup.shutdown()

        assert fired[0], f"return-event trace did not fire for {target_name}"
        assert s_dup._released
        assert not [e for e in session_reuse._RETIRE_EVENTS if not e.is_set()]
        assert any(
            p is dup_pool and needs_sd for p, needs_sd, _ in session_reuse._PENDING_REAP_POOLS
        )
        reuse_cache.drain()
        assert dup_pool.shut


def test_outer_thread_deferred_callback_during_lock_state_swap_is_not_stranded(monkeypatch):
    """Deferred callbacks queued by an outer thread while _LOCK_STATE is swapped still flush."""
    outer_pending: list = []
    outer_threads: list = []
    outer_done: dict = {}
    outer_pool: dict = {}
    outer_orphaned: list = []
    outer_lock_state = threading.local()
    monkeypatch.setattr(session_reuse, "_PENDING_REAP_POOLS", outer_pending)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREADS", outer_threads)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_DONE", outer_done)
    monkeypatch.setattr(session_reuse, "_RETIRE_THREAD_POOL", outer_pool)
    monkeypatch.setattr(session_reuse, "_ORPHANED_DEFERRED", outer_orphaned)
    monkeypatch.setattr(session_reuse, "_LOCK_STATE", outer_lock_state)
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(session_reuse, "_prefetcher", lambda: None)
    monkeypatch.setattr(session_reuse, "submit_sync_per_worker", lambda _s, _fn: None)

    outer_cache = SessionReuseCache()
    victim = outer_cache.acquire(_FakePool, 4)
    victim_pool = victim._real

    entered = threading.Event()
    swapped = threading.Event()
    queued = threading.Event()
    restored = threading.Event()

    class _SwappedDeferredPool(_FakePool):
        def release_exit_joins(self):
            entered.set()
            assert swapped.wait(timeout=5.0)
            with session_reuse._RETIRE_LOCK:
                victim.shutdown()
            queued.set()
            assert restored.wait(timeout=5.0)

    SessionReuseCache._start_retire(_SwappedDeferredPool(2), broken=True)
    assert entered.wait(timeout=5.0)

    with pytest.MonkeyPatch.context() as inner_mp:
        inner_mp.setattr(session_reuse, "_LOCK_STATE", threading.local())
        swapped.set()
        assert queued.wait(timeout=5.0)

    restored.set()
    for t in list(outer_threads):
        t.join(timeout=5.0)

    outer_cache.drain()
    assert victim._released
    assert victim_pool.shut


def test_real_mpi_pool_session_shutdown_interrupted_mid_claim_is_recovered(reuse_cache):
    """If MpiPoolSession.shutdown() is interrupted after claiming _shutting_down, retry finishes teardown."""
    import ast
    import pathlib

    # Load MpiPoolSession.shutdown and release_exit_joins's real method bodies
    # without importing mpi4py/bindings.
    mpi_src = (
        pathlib.Path(__file__).resolve().parents[3] / "tensorrt_llm" / "executor" / "mpi_session.py"
    ).read_text()
    tree = ast.parse(mpi_src)
    methods: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MpiPoolSession":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in (
                    "shutdown",
                    "release_exit_joins",
                ):
                    methods[item.name] = item
    assert set(methods) == {"shutdown", "release_exit_joins"}
    ns: dict[str, Any] = {
        "threading": threading,
        "logger": type(
            "L",
            (),
            {
                "info": staticmethod(lambda *a, **k: None),
                "warning": staticmethod(lambda *a, **k: None),
            },
        )(),
        "_abandon_mpi_pool_threads": lambda *_a, **_k: None,
        "_abandon_mpi_thread": lambda *_a, **_k: None,
    }
    exec(
        compile(
            ast.Module(body=[methods["shutdown"], methods["release_exit_joins"]], type_ignores=[]),
            "<mpi_session>",
            "exec",
        ),
        ns,
    )
    real_shutdown = ns["shutdown"]
    real_release_exit_joins = ns["release_exit_joins"]

    owned_exec_line = None
    for sub in ast.walk(methods["shutdown"]):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "_shutdown_owned_executor"
        ):
            owned_exec_line = sub.lineno
            break
    assert owned_exec_line is not None

    class _FakeExecutor:
        def __init__(self):
            self.shutdown_calls = []

        def shutdown(self, wait=True):
            self.shutdown_calls.append(wait)

    class _RealLikeMpiPoolSession:
        def __init__(self, n_workers):
            self.n_workers = n_workers
            self.mpi_pool = _FakeExecutor()
            self._submit_lock = threading.Lock()
            self._abort_lock = threading.Lock()
            self._shutting_down = False
            self._shutdown_done = threading.Event()
            self._shutdown_wait_done = threading.Event()
            self._shutdown_pool = None
            self._shutdown_pool_thread = None
            self._shutdown_wait_claimed = False
            self._shutdown_error = None
            self._shutdown_wait_error = None
            self._pool_dead = False
            self._reuse_worker_pids = ()

        def _get_submit_lock(self):
            return self._submit_lock

        def _get_abort_lock(self):
            return self._abort_lock

        def _notify_abandoned(self):
            pass

        def _get_shutdown_done(self):
            return self._shutdown_done

        def _get_shutdown_wait_done(self):
            return self._shutdown_wait_done

        def _shutdown_owned_executor(self, pool, wait=True):
            pool.shutdown(wait=wait)

        release_exit_joins = real_release_exit_joins
        shutdown = real_shutdown

    # Case 1: interrupted right after setting _shutting_down = True (before try:).
    # Case 2: interrupted inside try: right before _shutdown_owned_executor().
    for mode in ("after_claim", "before_executor"):
        fake_session = _RealLikeMpiPoolSession(2)
        exec_pool = fake_session.mpi_pool
        session_reuse._PENDING_REAP_POOLS.append((fake_session, True, False))

        fired = [False]

        def _interrupt(frame, event, arg, cur_mode=mode, cur_sess=fake_session, flag=fired):
            if (
                event == "line"
                and not flag[0]
                and frame.f_code is real_shutdown.__code__
                and frame.f_locals.get("self") is cur_sess
            ):
                should_fire = (
                    cur_sess._shutting_down
                    if cur_mode == "after_claim"
                    else frame.f_lineno == owned_exec_line
                )
                if should_fire:
                    flag[0] = True
                    raise KeyboardInterrupt
            return _interrupt

        with _restore_trace(_interrupt):
            with pytest.raises(KeyboardInterrupt):
                reuse_cache.drain()

        assert fired[0], f"interrupt did not fire for {mode}"
        assert fake_session._shutting_down
        assert exec_pool.shutdown_calls == []
        assert any(
            p is fake_session and needs_sd for p, needs_sd, _ in session_reuse._PENDING_REAP_POOLS
        )

        # Retry 1: interrupt recovery itself right before owned_shutdown(mpi_pool, wait=False).
        # Ownership must stay recoverable for Retry 2.
        recovery_fired = [False]

        def _interrupt_recovery(frame, event, arg, cur_exec=exec_pool, flag=recovery_fired):
            if (
                event == "line"
                and not flag[0]
                and frame.f_code is session_reuse._finish_interrupted_mpi_shutdown.__code__
                and frame.f_locals.get("mpi_pool") is cur_exec
                and "shutdown_finished" in frame.f_locals
            ):
                flag[0] = True
                raise KeyboardInterrupt
            return _interrupt_recovery

        with _restore_trace(_interrupt_recovery):
            with pytest.raises(KeyboardInterrupt):
                reuse_cache.drain()

        assert recovery_fired[0], f"recovery interrupt did not fire for {mode}"
        assert exec_pool.shutdown_calls == []
        assert any(
            p is fake_session and needs_sd for p, needs_sd, _ in session_reuse._PENDING_REAP_POOLS
        )

        # Retry 2 uses real release_exit_joins() (which sets _shutdown_done before shutdown()).
        reuse_cache.drain()
        assert exec_pool.shutdown_calls == [False], f"{mode}: executor not shut down on retry"
        assert fake_session.mpi_pool is None
        assert fake_session._shutdown_pool is None
        assert fake_session._shutdown_done.is_set()
        assert not session_reuse._PENDING_REAP_POOLS

        # A subsequent retry must stay idempotent (no duplicate executor shutdown).
        session_reuse._shutdown_nonblocking(fake_session)
        assert exec_pool.shutdown_calls == [False]

    # Case 3: a normal completed shutdown must not be double-closed by _shutdown_nonblocking.
    normal = _RealLikeMpiPoolSession(2)
    normal_exec = normal.mpi_pool
    normal.shutdown(wait=False)
    assert normal_exec.shutdown_calls == [False]
    session_reuse._shutdown_nonblocking(normal)
    assert normal_exec.shutdown_calls == [False]


def test_drain_pool_shutdown_failure_enqueues_pending_reap_for_retry(reuse_cache, capfd):
    """A pool whose shutdown() raises inside drain() is retried via pending-reap escalation."""

    class _FlakyShutdownPool(_FakePool):
        def __init__(self, n_workers, **kwargs):
            super().__init__(n_workers, **kwargs)
            self.calls = 0

        def shutdown(self, wait=True):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient shutdown failure")
            super().shutdown()

    s = reuse_cache.acquire(_FlakyShutdownPool, 2)
    pool = s._real
    s.shutdown()

    reuse_cache.drain()
    out = capfd.readouterr().out
    assert "drained 1 cached pool(s)" not in out
    assert "queued for pending reap" in out
    assert pool.shut
    assert pool.calls == 2
    assert not session_reuse._PENDING_REAP_POOLS

    # Persistent shutdown failure must still terminate boundedly and reap workers.
    class _AlwaysFailShutdownPool(_FakePool):
        def __init__(self, n_workers, **kwargs):
            super().__init__(n_workers, **kwargs)
            self.calls = 0

        def shutdown(self, wait=True):
            self.calls += 1
            raise RuntimeError("persistent shutdown failure")

    s2 = reuse_cache.acquire(_AlwaysFailShutdownPool, 3)
    pool2 = s2._real
    s2.shutdown()

    reuse_cache.drain()
    out2 = capfd.readouterr().out
    assert "drained 1 cached pool(s)" not in out2
    assert pool2.calls == 2
    assert pool2.exit_joins_released
    assert not session_reuse._PENDING_REAP_POOLS


@pytest.mark.parametrize("mode", ["retire", "reap"])
def test_retire_and_reaper_threads_set_thread_done_after_final_deferred_flush(
    reuse_cache, monkeypatch, mode
):
    """Both retire and reaper threads must set thread_done only after final deferred flush."""
    second_started = threading.Event()
    second_release = threading.Event()

    class _GatedSecondPool(_FakePool):
        def shutdown(self, wait=True):
            second_started.set()
            assert second_release.wait(timeout=5.0)
            self.shut = True

    second_session = reuse_cache.acquire(_GatedSecondPool, 3)
    second_pool = second_session._real
    second_session._submit_failed = True

    in_flush = threading.Event()
    release_flush = threading.Event()
    done_before_flush: list[bool | None] = []
    done_after_flush: list[bool | None] = []
    primary_thread_holder: list[threading.Thread] = []
    primary_done_holder: list[threading.Event] = []
    target_thread_name = "session-reuse-retire" if mode == "retire" else "session-reuse-reap"

    orig_flush = session_reuse._flush_deferred_on_thread_exit

    def _gated_flush(*args, **kwargs):
        cur = threading.current_thread()
        if cur.name == target_thread_name and (
            not primary_thread_holder or cur is primary_thread_holder[0]
        ):
            done = session_reuse._RETIRE_THREAD_DONE.get(cur)
            done_before_flush.append(done.is_set() if done is not None else None)
            if not primary_thread_holder:
                primary_thread_holder.append(cur)
                if done is not None:
                    primary_done_holder.append(done)
            in_flush.set()
            assert release_flush.wait(timeout=5.0)
            orig_flush(*args, **kwargs)
            second_session.shutdown()
            done_after_flush.append(done.is_set() if done is not None else None)
            return
        orig_flush(*args, **kwargs)

    monkeypatch.setattr(session_reuse, "_flush_deferred_on_thread_exit", _gated_flush)

    primary_mp = pytest.MonkeyPatch()
    caller: threading.Thread | None = None
    try:
        primary_pool = _FakePool(2)
        if mode == "retire":
            primary_pool._reuse_worker_pids = ()
            SessionReuseCache._start_retire(primary_pool, broken=False)
        else:
            primary_pool._reuse_worker_pids = ((12345, b"1"),)
            monkeypatch.setattr(session_reuse, "_recorded_workers_exited", lambda *_a, **_k: True)
            SessionReuseCache._reap_dead_workers(primary_pool)

        assert in_flush.wait(timeout=5.0)
        assert len(primary_thread_holder) == 1
        assert len(primary_done_holder) == 1
        primary_thread = primary_thread_holder[0]
        primary_done = primary_done_holder[0]

        # Simulate an interrupted join() leaving is_alive() False while the thread is
        # still inside its final deferred flush.
        orig_done_wait = primary_done.wait
        reap_waiting_on_done = threading.Event()

        def _tracked_done_wait(timeout=None):
            reap_waiting_on_done.set()
            return orig_done_wait(timeout=timeout)

        primary_mp.setattr(primary_thread, "is_alive", lambda: False)
        primary_mp.setattr(primary_thread, "join", lambda timeout=None: None)
        primary_mp.setattr(primary_done, "wait", _tracked_done_wait)

        reap_finished = threading.Event()
        reap_errors: list[BaseException] = []

        def _caller_reap():
            try:
                session_reuse._reap_retires()
            except BaseException as exc:
                reap_errors.append(exc)
            finally:
                reap_finished.set()

        caller = threading.Thread(target=_caller_reap, daemon=True)
        caller.start()

        assert reap_waiting_on_done.wait(timeout=5.0)
        assert not reap_finished.is_set()
        assert primary_thread in session_reuse._RETIRE_THREADS

        release_flush.set()
        assert second_started.wait(timeout=5.0)
        assert not reap_finished.is_set()

        second_release.set()
        assert reap_finished.wait(timeout=5.0)
        caller.join(timeout=5.0)
        assert not reap_errors
        assert done_before_flush == [False]
        assert done_after_flush == [False]
        assert primary_done.is_set()
        assert second_pool.shut
        assert not session_reuse._RETIRE_THREADS
    finally:
        release_flush.set()
        second_release.set()
        primary_mp.undo()

        def _join_started(thread: threading.Thread) -> None:
            if thread.ident is not None:
                thread.join(timeout=5.0)

        joined: set[threading.Thread] = set()
        for t in list(primary_thread_holder):
            _join_started(t)
            joined.add(t)
        if caller is not None:
            _join_started(caller)
        for _ in range(3):
            with session_reuse._RETIRE_LOCK:
                pending = [t for t in session_reuse._RETIRE_THREADS if t not in joined]
            if not pending:
                break
            for t in pending:
                _join_started(t)
                joined.add(t)


@pytest.mark.parametrize("how", ["abandon", "shutdown"])
def test_retire_dead_does_not_block_on_stalled_submit_lock_and_kills_workers(
    reuse_cache, monkeypatch, stand_in_workers, how
):
    """abandon()/shutdown() on a dead pool must not block on a stalled submit lock."""
    import concurrent.futures
    import signal

    monkeypatch.setattr(session_reuse, "_RETIRE_TIMEOUT_S", 0.2)
    base_cls = _stand_in_worker_pool(stand_in_workers, "returns")

    submit_lock = threading.Lock()
    submit_entered = threading.Event()
    release_submit = threading.Event()
    shutdown_entered = threading.Event()

    class _StalledSubmitPool(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.shutdown_waits: list[bool] = []

        def submit(self, task, *args, **kwargs):
            with submit_lock:
                submit_entered.set()
                release_submit.wait(timeout=30.0)
                return [concurrent.futures.Future()]

        def shutdown(self, wait: bool = True):
            shutdown_entered.set()
            with submit_lock:
                self.shutdown_waits.append(wait)
                super().shutdown()

    s1 = reuse_cache.acquire(_StalledSubmitPool, 1)
    real = s1._real
    submit_errors: list[BaseException] = []

    def _run_stalled_submit() -> None:
        try:
            s1.submit(lambda: None)
        except BaseException as exc:
            submit_errors.append(exc)

    submit_thread = threading.Thread(target=_run_stalled_submit, daemon=True)
    retire_done = threading.Event()
    retire_errors: list[BaseException] = []

    def _run_retire() -> None:
        try:
            if how == "abandon":
                s1.abandon()
            else:
                s1.release_exit_joins()
                s1.shutdown()
        except BaseException as exc:
            retire_errors.append(exc)
        finally:
            retire_done.set()

    retire_thread = threading.Thread(target=_run_retire, daemon=True)
    try:
        submit_thread.start()
        assert submit_entered.wait(timeout=5.0)

        retire_thread.start()
        # Must return promptly even while submit() still holds submit_lock.
        assert retire_done.wait(timeout=2.0)
        assert not retire_errors
        assert reuse_cache._pools == {}
        assert real.exit_joins_released
        assert shutdown_entered.wait(timeout=2.0)

        # Even with submit_lock still held, the independent reaper escalates to
        # SIGKILL after _RETIRE_TIMEOUT_S and releases GPU workers.
        assert _wait(lambda: real.worker.poll() == -signal.SIGKILL, timeout=5.0)
        assert submit_thread.is_alive()
        assert submit_lock.locked()
    finally:
        release_submit.set()
        submit_thread.join(timeout=5.0)
        retire_thread.join(timeout=5.0)
        session_reuse._reap_retires()

    assert not submit_thread.is_alive()
    assert not retire_thread.is_alive()
    assert not submit_errors
    assert real.worker.returncode == -signal.SIGKILL
    assert real.shut
    assert real.shutdown_waits == [False]


@pytest.mark.parametrize("mode", ["retire_graceful", "retire_dead", "abandon", "shutdown_abort"])
def test_claim_retire_registers_event_under_cache_lock_before_concurrent_acquire(
    reuse_cache, monkeypatch, mode
):
    """Concurrent acquire() must wait across the claim-to-reaper gap and teardown."""
    shutdown_entered = threading.Event()
    release_shutdown = threading.Event()

    class _GatedPool(_FakePool):
        def shutdown(self, wait: bool = True):
            shutdown_entered.set()
            release_shutdown.wait(timeout=5.0)
            super().shutdown()

        def shutdown_abort(self, *args, **kwargs):
            shutdown_entered.set()
            release_shutdown.wait(timeout=5.0)
            super().shutdown_abort(*args, **kwargs)

    # Pool 1 is cached in slot 2; Pool 2 is checked out and about to retire.
    s_cached = reuse_cache.acquire(_GatedPool, 2)
    cached_real = s_cached._real
    s_retiring = reuse_cache.acquire(_GatedPool, 2)
    retiring_real = s_retiring._real
    s_cached.shutdown()
    assert reuse_cache._pools.get(2) is cached_real

    # Pause right after claim releases cache._lock and before teardown/reaper starts.
    gap_entered = threading.Event()
    release_gap = threading.Event()

    if mode == "retire_graceful":
        s_retiring._submit_failed = True
        orig_retire = reuse_cache._retire

        def _gated_retire(real, *args, **kwargs):
            if real is retiring_real:
                gap_entered.set()
                release_gap.wait(timeout=5.0)
            return orig_retire(real, *args, **kwargs)

        monkeypatch.setattr(reuse_cache, "_retire", _gated_retire)
    elif mode in ("retire_dead", "abandon"):
        if mode == "retire_dead":
            retiring_real._pool_dead = True
        orig_retire_dead = s_retiring._retire_dead

        def _gated_retire_dead(*args, **kwargs):
            gap_entered.set()
            release_gap.wait(timeout=5.0)
            return orig_retire_dead(*args, **kwargs)

        monkeypatch.setattr(s_retiring, "_retire_dead", _gated_retire_dead)
    else:
        orig_abort = retiring_real.shutdown_abort

        def _gated_abort(*args, **kwargs):
            gap_entered.set()
            release_gap.wait(timeout=5.0)
            return orig_abort(*args, **kwargs)

        monkeypatch.setattr(retiring_real, "shutdown_abort", _gated_abort)

    retire_errors: list[BaseException] = []
    acquire_results: list[object] = []
    acquire_errors: list[BaseException] = []
    acquire_done = threading.Event()
    reap_waiting = threading.Event()

    orig_reap_retires = session_reuse._reap_retires

    def _tracked_reap_retires(*args, **kwargs):
        reap_waiting.set()
        return orig_reap_retires(*args, **kwargs)

    monkeypatch.setattr(session_reuse, "_reap_retires", _tracked_reap_retires)

    def _run_retire() -> None:
        try:
            if mode == "abandon":
                s_retiring.abandon()
            elif mode == "shutdown_abort":
                s_retiring.shutdown_abort()
            else:
                s_retiring.shutdown()
        except BaseException as exc:
            retire_errors.append(exc)

    def _run_acquire() -> None:
        try:
            acquire_results.append(reuse_cache.acquire(_GatedPool, 2))
        except BaseException as exc:
            acquire_errors.append(exc)
        finally:
            acquire_done.set()

    t_retire = threading.Thread(target=_run_retire, daemon=True)
    t_acquire = threading.Thread(target=_run_acquire, daemon=True)
    try:
        t_retire.start()
        assert gap_entered.wait(timeout=5.0)
        assert session_reuse._RETIRE_EVENTS, "claim_done event must be registered under cache lock"

        t_acquire.start()
        assert reap_waiting.wait(timeout=5.0)
        # Must remain blocked during the claim-to-reaper gap.
        assert not acquire_done.wait(timeout=0.1)

        # Transfer from claim_done to reaper thread / synchronous abort: acquire()
        # must still stay blocked until retiring_real's teardown finishes.
        release_gap.set()
        assert shutdown_entered.wait(timeout=5.0)
        assert not acquire_done.wait(timeout=0.1)

        release_shutdown.set()
        assert acquire_done.wait(timeout=5.0)
    finally:
        release_gap.set()
        release_shutdown.set()
        t_retire.join(timeout=5.0)
        t_acquire.join(timeout=5.0)
        session_reuse._reap_retires()

    assert not retire_errors
    assert not acquire_errors
    assert retiring_real.shut
    assert len(acquire_results) == 1
    assert acquire_results[0]._real is cached_real
    assert not session_reuse._RETIRE_EVENTS
    assert not session_reuse._RETIRE_THREADS


def test_dead_retire_thread_start_interrupt_enqueues_broken_kill_before_shutdown(
    reuse_cache, monkeypatch
):
    """Interrupted dead-pool thread start must enqueue broken=True so workers are killed first."""
    order: list[str] = []

    class _OrderPool(_FakePool):
        def shutdown(self, wait: bool = True):
            order.append(f"shutdown({wait})")
            super().shutdown()

    s1 = reuse_cache.acquire(_OrderPool, 1)
    real = s1._real
    monkeypatch.setattr(
        session_reuse, "_kill_recorded_workers", lambda pool: (order.append("kill"), 1)[1]
    )
    monkeypatch.setattr(session_reuse, "_recorded_workers_exited", lambda *a, **k: True)

    with monkeypatch.context() as mp:
        mp.setattr(
            threading.Thread,
            "start",
            lambda self: (_ for _ in ()).throw(KeyboardInterrupt("interrupted thread start")),
        )
        with pytest.raises(KeyboardInterrupt, match="interrupted thread start"):
            s1.abandon()

    assert not session_reuse._RETIRE_EVENTS
    assert any(
        p is real and needs_sd and brk for p, needs_sd, brk in session_reuse._PENDING_REAP_POOLS
    )
    session_reuse._reap_retires()
    assert real.shut
    assert order == ["kill", "shutdown(False)"]
