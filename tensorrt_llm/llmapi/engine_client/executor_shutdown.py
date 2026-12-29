# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate RPC and Ray executor teardown separately from LLM-owned resources."""

from __future__ import annotations

import atexit
import threading
import weakref
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout

from ...executor import mpi_session as mpi


class _Attempt(Future):
    """One immutable choice of session and completion for all callers of this attempt."""

    def __init__(self):
        super().__init__()
        self.runner = threading.current_thread()
        self.session = None
        self.terminal = False
        self.owner_waiting = False
        self.started = False
        self.timer = None

    def join(self):
        while True:
            if self.session is not None:
                mpi.check_completion_thread(self.session)
            try:
                return self.result(timeout=0.1)
            except FutureTimeout:
                if self.done():
                    return self.result()


class OwnerCleanup:
    """Keep the handles needed by a retry, without keeping the frontend alive."""

    def __init__(self, frontend):
        self.frontend = weakref.ref(frontend)
        self.encoder = getattr(frontend, "_encoder_executor", None)
        self.session = (
            getattr(frontend, "mpi_session", None)
            if getattr(frontend, "_owns_mpi_session", True)
            else None
        )
        self.lock = threading.Lock()
        self.attempt = None

    def detach(self, executor):
        frontend = self.frontend()
        if frontend is not None and getattr(frontend, "_executor", None) is executor:
            frontend._executor = None

    def __call__(self):
        candidate = _Attempt()
        with self.lock:
            active = self.attempt
            if active is None:
                candidate.session = self.session
                self.attempt = candidate
            elif active.runner is threading.current_thread():
                return
        if active is not None:
            return active.join()
        try:
            if self.encoder is not None:
                self.encoder.shutdown()
                self.encoder = None
                frontend = self.frontend()
                if frontend is not None:
                    frontend._encoder_executor = None
                del frontend
            if self.session is not None:
                mpi.check_completion_thread(self.session)
                self.session.shutdown()
                self.session = None
                frontend = self.frontend()
                if frontend is not None:
                    frontend.mpi_session = None
        except BaseException as error:
            candidate.set_exception(error)
            raise
        else:
            candidate.set_result(None)
        finally:
            with self.lock:
                self.attempt = None


def _finish(executor, attempt, failure):
    # Publish executor completion before any LLM-owned disconnect. Direct
    # executor waiters, including atexit, have no dependency on the latter.
    release = None
    interrupted = None
    try:
        executor._shutdown_lock.acquire()
    except BaseException as error:
        # This runner already owns a published attempt. It must wake joiners.
        interrupted = error
        executor._shutdown_lock.acquire()
    try:
        if executor._shutdown_attempt is not attempt:
            return
        if executor._teardown_complete():
            attempt.terminal = True
            release = executor._owner_cleanup
            if isinstance(release, OwnerCleanup):
                release.detach(executor)
            executor._owner_cleanup = None
            executor._joining_session = None
        executor._shutdown_attempt = None
        if failure is not None:
            attempt.set_exception(failure)
        elif interrupted is not None:
            attempt.set_exception(interrupted)
        else:
            attempt.set_result(None)
    finally:
        executor._shutdown_lock.release()
    if attempt.terminal:
        atexit.unregister(executor.shutdown)
    if release is not None and not attempt.owner_waiting:
        # A reentrant frontend or a finalizer cannot perform its own release.
        if isinstance(release, OwnerCleanup):
            threading.Thread(target=release, daemon=True).start()
        else:
            release()
    if interrupted is not None and failure is None:
        raise interrupted


def _run(executor, attempt):
    failure = None
    running = False
    try:
        with executor._shutdown_lock:
            if executor._shutdown_attempt is not attempt or attempt.started:
                return
            attempt.runner = threading.current_thread()
            running = attempt.started = True
        if attempt.timer is not None:
            attempt.timer.cancel()
        executor._shutdown_backend()
    except BaseException as error:
        failure = error
        if (
            running
            and attempt.timer is not None
            and executor._retry_timer is None
            and not executor._shutdown_event.is_set()
        ):
            try:
                executor._arm_retry_drain()
            except BaseException as drain_error:
                raise error from drain_error
        raise
    finally:
        if running:
            _finish(executor, attempt, failure)


def _unstarted(executor, candidate, error):
    # Thread.start may raise *after* dispatch. Only the runner can settle
    # an attempt it has started. A later retry may already own the slot.
    with executor._shutdown_lock:
        if executor._shutdown_attempt is not candidate or candidate.started:
            return
        candidate.started = True
        executor._retry_timer = None
    try:
        if candidate.timer is not None:
            try:
                candidate.timer.cancel()
            finally:
                executor._arm_retry_drain()
    except BaseException as drain_error:
        raise error from drain_error
    finally:
        _finish(executor, candidate, error)


def _deferred(executor, attempt):
    try:
        _run(executor, attempt)
    except BaseException as error:
        if not attempt.started:
            _unstarted(executor, attempt, error)
        from ...logger import logger

        logger.warning(f"Deferred executor shutdown failed: {error}")


def shutdown_with_owner(executor, cleanup=None, session=None):
    """Claim once, or join precisely the attempt seen under the lock."""
    current = threading.current_thread()
    client = getattr(executor, "rpc_client", None)
    internal = (
        current is getattr(executor, "main_loop_thread", None)
        or current is getattr(client, "_loop_thread", None)
        or (getattr(client, "_in_worker_thread", lambda: False)() is True)
        or getattr(getattr(executor, "_memory_control_lock", None), "_is_owned", lambda: False)()
    )
    # Creating a Future can run arbitrary finalizers. Do it before taking the lock.
    candidate = _Attempt()
    lock = executor.__dict__.setdefault("_shutdown_lock", threading.Lock())
    claimed = False
    attempt = None
    try:
        with lock:
            attempt = executor._shutdown_attempt
            if attempt is None and executor._teardown_complete():
                if isinstance(cleanup, OwnerCleanup):
                    cleanup.detach(executor)
            else:
                if attempt is None:
                    candidate.session = executor._joining_session
                    if candidate.session is None:
                        candidate.session = getattr(executor, "mpi_session", None)
                    if candidate.session is None:
                        candidate.session = session
                    if candidate.session is not None:
                        mpi.check_completion_thread(candidate.session)
                    candidate.timer = executor._retry_timer
                    claimed = True
                    executor._shutdown_attempt = attempt = candidate
                    executor._retry_timer = None
                    executor._joining_session = candidate.session
                if cleanup is not None and executor._owner_cleanup is None:
                    executor._owner_cleanup = cleanup
                if not claimed and (attempt.runner is current or internal):
                    return
                if cleanup is not None and not internal:
                    if not claimed and attempt.session is not None:
                        mpi.check_completion_thread(attempt.session)
                    attempt.owner_waiting = True
        if attempt is None:
            if cleanup is not None:
                if internal:
                    threading.Thread(target=cleanup, daemon=True).start()
                else:
                    cleanup()
            return
        if internal:
            threading.Thread(target=_deferred, args=(executor, attempt), daemon=True).start()
            return
        if claimed:
            _run(executor, attempt)
        else:
            attempt.join()
    except BaseException as error:
        if claimed and not candidate.started:
            _unstarted(executor, candidate, error)
        if cleanup is not None and attempt is not None and attempt.terminal and not internal:
            try:
                cleanup()
            except BaseException as release_error:
                raise error from release_error
        raise
    else:
        if cleanup is not None and attempt is not None and attempt.terminal:
            cleanup()
