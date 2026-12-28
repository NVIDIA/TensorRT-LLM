# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic tests for automatic MPI session reuse — no MPI, no GPU."""

import contextlib
import multiprocessing
import subprocess
import sys
import threading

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


@pytest.fixture
def reuse_cache(monkeypatch):
    monkeypatch.setenv("TRTLLM_TEST_REUSE_SESSION", "1")
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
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
    reaped = []
    monkeypatch.setattr(reuse_cache, "_reap_dead_workers", lambda pool: reaped.append(pool))

    with pytest.raises(RuntimeError, match="release_exit_joins boom"):
        s1.shutdown()
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    assert real.shut
    assert real.shutdown_waits == [False]
    assert reaped == [real]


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

    # Nonblocking shutdown and exit-join release already completed synchronously
    # before returning, while worker reaping is deferred to the background thread.
    assert reuse_cache._pools == {}
    assert real.exit_joins_released
    assert real.shut
    assert real.shutdown_waits == [False]
    assert real.shutdown_calls == 1

    session_reuse._reap_retires()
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
