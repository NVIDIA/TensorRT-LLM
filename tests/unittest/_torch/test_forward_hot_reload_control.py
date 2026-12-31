# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU control protocol tests; runnable directly without TensorRT or torch."""

import ast
import functools
import hashlib
import importlib.util
import logging
import os
import pathlib
import queue
import sys
import threading
import time
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:
    pass

ROOT = pathlib.Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runtime = load(
    "hot_reload_runtime_control_test", "tensorrt_llm/_torch/_experimental/forward_hot_reload.py"
)
control = load("hot_reload_control_test", "tensorrt_llm/_torch/pyexecutor/forward_hot_reload.py")
state = load(
    "hot_reload_state_control_test", "tensorrt_llm/_torch/pyexecutor/forward_hot_reload_state.py"
)
# The production module imports the logger and its sibling state module lazily
# through these seams. Owner discovery is stubbed: a core lists its owners in ``owners``.
control._logger = lambda: logging.getLogger("forward_hot_reload_test")
control._state_module = lambda: SimpleNamespace(
    ResettableForwardState=state.ResettableForwardState,
    forward_state_owners=lambda root, exclude=(): [
        owner for owner in getattr(root, "owners", ()) if all(owner is not x for x in exclude)
    ],
    reset_forward_state=state.reset_forward_state,
)
# Torch stand-in for the adapter's resets: records entering inference mode.
EVENTS = []


@contextmanager
def _inference_mode():
    EVENTS.append("inference>")
    yield
    EVENTS.append("<inference")


FAKE_TORCH = SimpleNamespace(inference_mode=_inference_mode)


class Core:
    def forward(self, value):
        return value + 1


class Adapter:
    def __init__(self):
        self.core = Core()
        self.reject = self.fail = False
        self.captures = 0

    def check_supported(self):
        if self.reject:
            raise ValueError("unsupported rank")

    def retire_graphs(self):
        pass

    def reset_state(self):
        pass

    def warmup_and_capture(self):
        self.captures += 1
        if self.fail:
            raise RuntimeError("capture failed")


class Collective:
    """In-process all-gather keyed by phase; a stand-in for the MPI control transport."""

    def __init__(self, count):
        self.count = count
        self.condition = threading.Condition()
        self.rounds = {}

    def exchange(self, rank, phase, value, deadline):
        with self.condition:
            values = self.rounds.setdefault(phase, {})
            values[rank] = value
            self.condition.notify_all()
            while len(values) < self.count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("peer absent")
                self.condition.wait(remaining)
            return [values[i] for i in range(self.count)]

    def gather(self, rank, phase, value, deadline):
        with self.condition:
            values = self.rounds.setdefault(phase, {})
            values[rank] = value
            self.condition.notify_all()
            if rank != 0:
                return None
            while len(values) < self.count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("peer absent")
                self.condition.wait(remaining)
            return [values[i] for i in range(self.count)]


class Worker:
    """One rank's WorkerReloadControl; its control requests run on a separate executor thread."""

    SOURCE = b"def forward(core, value): return value * 4"
    DIGEST = hashlib.sha256(SOURCE).hexdigest()

    def __init__(self, rank=0, world_size=1):
        self.adapter = Adapter()
        self.executor_fences, self.reopens = [], 0
        self.queue = SimpleNamespace(
            state="running",
            can_enqueue_control_request=lambda: True,
            begin_sleep_transition=self._begin,
            abort_sleep_transition=self._abort,
            fail_sleep_wakeup_transition=lambda: setattr(self.queue, "state", "failed"),
            enqueue_control_request=lambda **kw: self.commands.put(kw["control_id"]),
        )
        self.engine = SimpleNamespace(
            dist=SimpleNamespace(rank=rank, world_size=world_size),
            _sleep_wakeup_lock=threading.Lock(),
            executor_request_queue=self.queue,
            fail_sleep_wakeup_transition=lambda: self.executor_fences.append(True),
        )
        self.controller = control.WorkerReloadControl(
            self.engine, self.adapter, runtime.ForwardHotReload
        )
        self.controller.timeout_s = 5  # bounds a test that fails mid-transaction
        self.commands = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _begin(self, tags):
        if self.queue.state != "running":
            raise RuntimeError("admission already closed")
        self.queue.state = "parking"

    def _abort(self):
        self.reopens += 1
        if self.queue.state != "failed":
            self.queue.state = "running"

    def _run(self):
        while (control_id := self.commands.get()) is not None:
            try:
                self.controller.execute_safe_point(control_id)
            except Exception:
                pass

    def submit(self, operation_id="operation-a", **kwargs):
        return self.controller.submit("install", operation_id, self.SOURCE, self.DIGEST, **kwargs)

    def stop(self):
        self.commands.put(None)
        self.thread.join(2)
        assert not self.thread.is_alive()


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.worker = self.new_worker()

    def new_worker(self, **kwargs):
        worker = Worker(**kwargs)
        self.addCleanup(worker.stop)
        return worker

    def test_submit_is_idempotent_per_operation_id(self):
        w = self.worker
        with patch.object(control, "RESULT_HISTORY_SIZE", 2):
            result = w.submit("a")
            self.assertIs(w.submit("a"), result)
            with self.assertRaisesRegex(ValueError, "different content"):
                w.controller.submit("restore", "a")
            w.submit("b")
            w.submit("c")
            with self.assertRaisesRegex(RuntimeError, "expired"):
                w.submit("a")
        self.assertEqual(w.adapter.captures, 3)
        self.assertEqual(w.adapter.core.forward(3), 12)

    def test_admission_reopens_only_when_ready_and_not_held(self):
        w = self.new_worker()
        w.controller.hold("pd-1")
        w.adapter.reject = True
        with self.assertRaises(RuntimeError):
            w.controller.submit(
                "install",
                "op",
                w.SOURCE,
                hashlib.sha256(w.SOURCE).hexdigest(),
                transaction_id="pd-1",
            )
        self.assertEqual(w.queue.state, "parking")
        self.assertEqual(w.controller.status()["state"], "HELD")

    def test_drain_and_install_each_get_their_own_timeout(self):
        w = self.worker
        w.controller.timeout_s = 0.5
        w.adapter.warmup_and_capture = lambda: time.sleep(0.3)
        timers = []

        def delayed_enqueue(**kw):
            t = threading.Timer(0.3, w.commands.put, args=(kw["control_id"],))
            timers.append(t)
            t.start()

        w.queue.enqueue_control_request = delayed_enqueue  # requests still draining
        try:
            w.submit()
        finally:
            for t in timers:
                t.cancel()
                t.join(2)
        self.assertEqual((w.adapter.core.forward(3), w.queue.state), (12, "running"))
        # A fast drain must not give the install two timeout periods: overrun fences.
        w_over = self.new_worker()
        w_over.controller.timeout_s = 0.15
        w_over.adapter.warmup_and_capture = lambda: time.sleep(0.25)
        with self.assertRaises(TimeoutError):
            w_over.submit("install-overrun")
        self.assertEqual(w_over.queue.state, "failed")
        self.assertEqual(w_over.controller.status()["state"], "FAILED")
        # A control request that never reaches the safe point times out and fences.
        w.queue.enqueue_control_request = lambda **kw: None
        w.controller.timeout_s = 0.02
        with self.assertRaises(TimeoutError):
            w.submit("never-drained")
        self.assertEqual(w.queue.state, "failed")

    def test_drain_deadline_rejects_late_entry_and_accepts_delayed_waiter(self):
        # Use a deterministic test-local monotonic clock (zero wall-clock timer races).
        # 1. Late safe-point entry: advance clock past drain_deadline inside enqueue hook
        # AFTER submit() sets drain_deadline, wait for completion outside _wait_cond, and
        # assert TimeoutError + FAILED + zero captures.
        now = [100.0]
        w_late = self.new_worker()
        w_late.controller.timeout_s = 0.05
        late_done = threading.Event()
        orig_late_exec = w_late.controller.execute_safe_point

        def tracked_late_exec(op_id):
            try:
                return orig_late_exec(op_id)
            finally:
                late_done.set()

        w_late.controller.execute_safe_point = tracked_late_exec

        def late_enqueue(**kw):
            # Submit has already recorded drain_deadline = 100.05; advance past it
            # and wait for the executor thread to finish the late safe-point entry
            # so submit() sees both done.is_set() and _safe_point_started_at = 100.08.
            now[0] = 100.08
            w_late.commands.put(kw["control_id"])
            self.assertTrue(late_done.wait(2))

        w_late.queue.enqueue_control_request = late_enqueue

        with patch.object(control.time, "monotonic", side_effect=lambda: now[0]):
            with self.assertRaises(TimeoutError):
                w_late.submit("late-drain-entry")
        self.assertEqual(w_late.controller._safe_point_started_at, 100.08)
        self.assertEqual(w_late.queue.state, "failed")
        self.assertEqual(w_late.controller.status()["state"], "FAILED")
        self.assertEqual(w_late.adapter.captures, 0)

        # 2. On-time safe-point entry and completion with delayed waiter: safe point runs
        # on time (100.02 -> 100.03), then clock advances past BOTH deadlines (100.20) only
        # AFTER completion before the waiter resumes -> must return READY with admission open.
        now[0] = 100.0
        w_ok = self.new_worker()
        w_ok.controller.timeout_s = 0.05
        ok_done = threading.Event()
        orig_ok_exec = w_ok.controller.execute_safe_point

        def tracked_ok_exec(op_id):
            now[0] = 100.02
            try:
                return orig_ok_exec(op_id)
            finally:
                now[0] = 100.03
                ok_done.set()

        w_ok.controller.execute_safe_point = tracked_ok_exec
        orig_wait_ok = w_ok.controller._wait_cond.wait

        def delayed_wait_ok(timeout=None):
            w_ok.controller._wait_cond.release()
            try:
                self.assertTrue(ok_done.wait(2))
                # Advance past both drain_deadline (100.05) and install_deadline (100.07).
                now[0] = 100.20
            finally:
                w_ok.controller._wait_cond.acquire()
            return orig_wait_ok(0.001)

        with (
            patch.object(control.time, "monotonic", side_effect=lambda: now[0]),
            patch.object(w_ok.controller._wait_cond, "wait", side_effect=delayed_wait_ok),
        ):
            res = w_ok.submit("ontime-entry-delayed-waiter")
        self.assertEqual(res["state"], "READY")
        self.assertEqual(w_ok.queue.state, "running")

    def test_close_releases_a_dropped_submit_without_overwriting_a_finished_one(self):
        w = self.worker
        w.queue.enqueue_control_request = lambda **kw: None  # behind the shutdown sentinel
        w.controller.comm = SimpleNamespace(Free=lambda: w.executor_fences.append("free"))
        outcomes = []

        def run_submit():
            try:
                outcomes.append(("result", w.submit()))
            except BaseException as exc:
                outcomes.append(("error", exc))

        thread = threading.Thread(target=run_submit)
        thread.start()
        deadline = time.monotonic() + 2
        while w.controller._pending is None:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)
        pending_record = w.controller._pending[2]
        w.controller.close()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0][0], "error")
        self.assertIsInstance(outcomes[0][1], RuntimeError)
        self.assertRegex(str(outcomes[0][1]), "closed")
        self.assertRegex(pending_record["error"], "closed")
        self.assertEqual(w.controller.status()["state"], "CLOSED")
        self.assertEqual(w.executor_fences, ["free"])
        w.controller.fence(RuntimeError("late"))  # must not reach the dropped executor
        w.controller.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            w.submit("after-close")
        # A submit that already finished keeps its result.
        w = self.new_worker()
        done, record = threading.Event(), dict(result="installed", error=None)
        done.set()
        w.controller._pending = (dict(action="install"), done, record)
        w.controller.close()
        self.assertIsNone(record["error"])

    def test_close_waits_for_the_sleep_lock_with_a_bound(self):
        w = self.worker
        w.controller.timeout_s = 0.05
        with w.engine._sleep_wakeup_lock:  # a sleep RPC racing shutdown
            with self.assertRaisesRegex(RuntimeError, "sleep/wakeup lock"):
                w.controller.close()
        self.assertNotEqual(w.controller.status()["state"], "CLOSED")

    def test_fence_fails_queue_admission_only_and_still_closes(self):
        w = self.worker
        w.controller.hold("pd-1")
        w.controller.fence(RuntimeError("peer failed"))
        self.assertEqual((w.queue.state, w.executor_fences), ("failed", []))
        self.assertEqual(w.controller.status()["state"], "FAILED")
        with self.assertRaisesRegex(RuntimeError, "worker is not READY"):
            w.controller.release("pd-1", "baseline")
        w.controller.close()
        self.assertEqual(w.controller.status()["state"], "CLOSED")

    def test_release_needs_the_held_transaction_and_expected_version(self):
        w = self.worker
        w.controller.hold("pd-1")
        with self.assertRaisesRegex(RuntimeError, "transaction"):
            w.controller.release("wrong", "baseline")
        w.submit("same", transaction_id="pd-1")
        with self.assertRaisesRegex(RuntimeError, "version"):
            w.controller.release("pd-1", "baseline")
        self.assertEqual(w.queue.state, "parking")
        result = w.controller.release("pd-1", w.DIGEST)
        self.assertIs(w.controller.release("pd-1", w.DIGEST), result)  # retried reply
        self.assertEqual(w.queue.state, "running")
        # Another operation retires that reply; a cached result never crosses transactions.
        w.controller.submit("restore", "restore-a")
        with self.assertRaisesRegex(RuntimeError, "transaction"):
            w.controller.release("pd-1", w.DIGEST)
        w.controller.hold("pd-2")
        with self.assertRaisesRegex(ValueError, "different content"):
            w.submit("same", transaction_id="pd-2")
        self.assertEqual(w.adapter.captures, 2)

    def test_shutdown_and_pd_without_hold_are_refused_before_admission(self):
        w = self.worker
        w.engine.kv_cache_transceiver = object()
        with self.assertRaisesRegex(RuntimeError, "held transaction"):
            w.submit()
        w.queue.can_enqueue_control_request = lambda: False
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            w.submit()
        self.assertEqual((w.adapter.captures, w.queue.state), (0, "running"))


class MultiRankTests(unittest.TestCase):
    def setUp(self):
        self.workers = [Worker(rank, 3) for rank in range(3)]
        self.root = self.workers[0]
        self.shared = Collective(3)
        for worker in self.workers:
            worker.controller.timeout_s = 0.5
            self.addCleanup(worker.stop)
        exchange = patch.object(
            control.MPIControlTransport, "exchange", lambda *args: self.exchange(*args)
        )
        exchange.start()
        self.addCleanup(exchange.stop)
        gather = patch.object(
            control.MPIControlTransport, "gather", lambda *args: self.gather(*args)
        )
        gather.start()
        self.addCleanup(gather.stop)
        self.root.queue.enqueue_control_request = self.enqueue

    def exchange(self, transport, phase, value, deadline):
        return self.shared.exchange(
            transport.rank, transport.operation_id + ":" + phase, value, deadline
        )

    def gather(self, transport, phase, value, deadline):
        return self.shared.gather(
            transport.rank, transport.operation_id + ":" + phase, value, deadline
        )

    def enqueue(self, **kwargs):
        for worker in self.workers:
            worker.commands.put(kwargs["control_id"])

    def states(self):
        return [w.controller.status()["state"] for w in self.workers]

    def test_publish_only_after_every_rank_installed(self):
        captures_at_publish = []
        for worker in self.workers:
            publish = worker.controller.session.publish_ready
            worker.controller.session.publish_ready = lambda publish=publish: (
                captures_at_publish.append([w.adapter.captures for w in self.workers]) or publish()
            )
        self.root.submit()
        self.assertEqual(captures_at_publish, [[1, 1, 1]] * 3)
        self.assertEqual([w.adapter.core.forward(3) for w in self.workers], [12] * 3)

    def test_prepare_rejection_on_one_rank_is_agreed_without_fencing(self):
        for source in (Worker.SOURCE, b"raise SystemExit('candidate exit')"):
            with self.subTest(source=source):
                self.setUp()
                self.workers[1].adapter.reject = source == Worker.SOURCE
                with self.assertRaisesRegex(RuntimeError, "prepare rejected"):
                    self.root.controller.submit(
                        "install", "op", source, hashlib.sha256(source).hexdigest()
                    )
                self.assertEqual((self.states(), self.root.queue.state), (["READY"] * 3, "running"))
                self.assertEqual([w.adapter.captures for w in self.workers], [0] * 3)

    def test_install_failure_on_one_rank_fences_every_rank(self):
        self.workers[1].adapter.fail = True
        with self.assertRaisesRegex(RuntimeError, "installation failed"):
            self.root.submit()
        self.wait_for_all_failed()
        self.assertEqual(self.root.queue.state, "failed")

    def test_every_rank_keeps_the_transaction_until_release(self):
        self.root.controller.hold("pd")
        self.assertEqual((self.states(), self.root.queue.state), (["HELD"] * 3, "parking"))
        self.root.submit("install", transaction_id="pd")
        self.assertEqual([w.adapter.core.forward(3) for w in self.workers], [12] * 3)
        self.assertEqual(
            [w.controller.status()["transaction_id"] for w in self.workers], ["pd"] * 3
        )
        self.assertEqual(self.root.queue.state, "parking")
        self.root.controller.release("pd", self.root.DIGEST)
        self.assertEqual((self.states(), self.root.queue.state), (["READY"] * 3, "running"))

    def wait_for_all_failed(self):
        deadline = time.monotonic() + 2
        while self.states() != ["FAILED"] * 3:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

    def test_protocol_error_on_one_rank_fences_every_rank_and_all_close(self):
        for divergence in ("ownership", "version"):
            with self.subTest(divergence):
                self.setUp()
                self.root.controller.hold("pd")
                if divergence == "ownership":
                    self.workers[1].controller._held_transaction = "other"
                    with self.assertRaisesRegex(RuntimeError, "ownership rejected"):
                        self.root.submit("install", transaction_id="pd")
                else:
                    self.workers[2].controller.session._active_version = "divergent"
                    with self.assertRaisesRegex(RuntimeError, "release rejected"):
                        self.root.controller.release("pd", "baseline")
                self.wait_for_all_failed()
                self.assertEqual([w.adapter.captures for w in self.workers], [0] * 3)
                self.assertEqual(self.root.queue.state, "failed")
                for worker in self.workers:
                    worker.controller.close()
                self.assertEqual(self.states(), ["CLOSED"] * 3)

    def test_stale_safe_point_raises_on_every_rank(self):
        delayed = []
        self.root.queue.enqueue_control_request = lambda **kw: delayed.append(kw)
        with self.assertRaises(TimeoutError):
            self.root.submit("op-1")
        self.enqueue(**delayed[0])  # the group drains late: rank 0 has no command
        self.wait_for_all_failed()
        for worker in self.workers[1:]:
            self.assertIn("stale", worker.controller.status()["error"])
        for worker in self.workers:
            worker.controller.close()
        self.assertEqual(self.states(), ["CLOSED"] * 3)

    def test_fence_during_release_never_reopens_admission(self):
        self.root.controller.hold("pd")
        entered, finish = threading.Event(), threading.Event()

        def exchange(transport, phase, value, deadline):
            result = self.exchange(transport, phase, value, deadline)
            if phase == "published" and transport.rank == 0:  # after the release vote
                entered.set()
                finish.wait(2)
            return result

        outcomes = []

        def run_release():
            try:
                outcomes.append(("result", self.root.controller.release("pd", "baseline")))
            except BaseException as exc:
                outcomes.append(("error", exc))

        with patch.object(control.MPIControlTransport, "exchange", exchange):
            thread = threading.Thread(target=run_release)
            thread.start()
            self.assertTrue(entered.wait(1))
            self.root.controller.fence(RuntimeError("coordinator failed"))
            finish.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0][0], "error")
        self.assertIsInstance(outcomes[0][1], RuntimeError)
        self.assertEqual((self.root.reopens, self.root.queue.state), (0, "failed"))
        self.assertEqual(self.root.controller.status()["state"], "FAILED")

    def test_one_rank_prepare_failure_skips_collective_warmup_and_fences_all_ranks(self):
        bad_source = b"""
def prepare(core):
    if core.fail_prepare:
        raise RuntimeError("rank-local prepare failed")

def forward(core, value):
    return value * 3
"""
        self.workers[0].adapter.core.fail_prepare = False
        self.workers[1].adapter.core.fail_prepare = True
        self.workers[2].adapter.core.fail_prepare = False
        with self.assertRaisesRegex(RuntimeError, "failed before warmup"):
            self.root.controller.submit(
                "install",
                "op-prep-fail",
                source=bad_source,
                sha256=hashlib.sha256(bad_source).hexdigest(),
            )
        self.wait_for_all_failed()
        self.assertEqual([w.adapter.captures for w in self.workers], [0] * 3)
        self.assertEqual(self.root.queue.state, "failed")

    def test_pre_warmup_exchange_exception_does_not_enter_install(self):
        phases = []

        def failing_exchange(transport, phase, value, deadline):
            phases.append(phase)
            if phase == "pre_warmup":
                raise TimeoutError("pre_warmup transport lost")
            return self.exchange(transport, phase, value, deadline)

        with patch.object(control.MPIControlTransport, "exchange", failing_exchange):
            with self.assertRaisesRegex(RuntimeError, "pre_warmup transport lost"):
                self.root.submit("op-pre-exc")
        self.wait_for_all_failed()
        self.assertNotIn("install", phases)
        self.assertEqual([w.adapter.captures for w in self.workers], [0] * 3)

    def test_published_status_mismatch_fences_all_ranks(self):
        def diverged_publish(transport, phase, value, deadline):
            result = self.exchange(transport, phase, value, deadline)
            if phase == "published":
                return [
                    dict(item, state="FAILED") if rank == 1 else item
                    for rank, item in enumerate(result)
                ]
            return result

        with patch.object(control.MPIControlTransport, "exchange", diverged_publish):
            with self.assertRaisesRegex(RuntimeError, "published status mismatch"):
                self.root.submit("op-pub-mismatch")
        self.wait_for_all_failed()

    def test_acked_gather_timeout_fences_root_without_reopening_admission(self):
        def failing_gather(transport, phase, value, deadline):
            if phase == "acked" and transport.rank == 0:
                raise TimeoutError("acked gather timed out")
            return self.gather(transport, phase, value, deadline)

        with patch.object(control.MPIControlTransport, "gather", failing_gather):
            with self.assertRaisesRegex(RuntimeError, "acked gather timed out"):
                self.root.submit("op-ack-timeout")
        self.assertEqual((self.root.reopens, self.root.queue.state), (0, "failed"))
        self.assertEqual(self.root.controller.status()["state"], "FAILED")
        self.assertIsNone(self.root.controller._operations["op-ack-timeout"]["result"])
        self.assertEqual(self.root.queue.state, "failed")

    def test_multi_rank_install_overrun_fences_all_ranks_without_split_brain(self):
        # Synchronize all 3 ranks leaving warmup, advance ONLY the protocol clock past
        # root's install_deadline while letting the "install" exchange complete, and
        # assert every rank reports rejection and ZERO ranks ever call publish_ready().
        proto_now = [1000.0]
        warmup_barrier = threading.Barrier(3, timeout=2)
        publish_calls = []
        rank_errors = {}
        exited = [threading.Event() for _ in range(3)]

        for worker in self.workers:
            rank = worker.engine.dist.rank
            worker.controller.timeout_s = 5.0
            orig_warmup = worker.adapter.warmup_and_capture

            def synced_warmup(fn=orig_warmup, r=rank):
                fn()
                warmup_barrier.wait()
                if r == 0:
                    # Advance protocol clock past install_deadline (1005.0).
                    proto_now[0] = 1010.0

            worker.adapter.warmup_and_capture = synced_warmup
            orig_publish = worker.controller.session.publish_ready

            def guarded_publish(fn=orig_publish, r=rank):
                publish_calls.append(r)
                return fn()

            worker.controller.session.publish_ready = guarded_publish
            orig_exec = worker.controller.execute_safe_point

            def tracked_exec(op_id, fn=orig_exec, r=rank):
                try:
                    return fn(op_id)
                except BaseException as exc:
                    rank_errors[r] = str(exc)
                    raise
                finally:
                    exited[r].set()

            worker.controller.execute_safe_point = tracked_exec

        # Keep Collective exchange using real wall-clock deadline while protocol checks proto_now.
        real_monotonic = time.monotonic

        def exchange_with_real_deadline(transport, phase, value, deadline):
            return self.exchange(transport, phase, value, real_monotonic() + 2.0)

        with (
            patch.object(control.time, "monotonic", side_effect=lambda: proto_now[0]),
            patch.object(control.MPIControlTransport, "exchange", exchange_with_real_deadline),
        ):
            with self.assertRaises((TimeoutError, RuntimeError)):
                self.root.submit("op-multirank-overrun")
            for ev in exited:
                self.assertTrue(ev.wait(2))
        self.assertEqual(publish_calls, [])
        self.assertEqual(set(rank_errors.keys()), {0, 1, 2})
        self.wait_for_all_failed()
        self.assertEqual([w.controller.status()["state"] for w in self.workers], ["FAILED"] * 3)

    def test_keep_cache_arm_transport_error_short_circuits_without_hanging(self):
        # Bring all 3 ranks to keep_cache_arm, simulate rank 1 leaving, and keep the exchange
        # recorder active until every worker exits execute_safe_point() so even a delayed
        # follower-only regression cannot escape detection.
        arm_barrier = threading.Barrier(3, timeout=2)
        attempted_lock = threading.Lock()
        attempted = []
        observed_errors = {}
        exited = [threading.Event() for _ in range(3)]

        for worker in self.workers:
            rank = worker.engine.dist.rank
            worker.controller.timeout_s = 1.0
            worker.adapter._control_allgather = None
            worker.adapter.set_control_allgather = lambda ex, a=worker.adapter: setattr(
                a, "_control_allgather", ex
            )
            orig_exec = worker.controller.execute_safe_point

            def tracked_exec(op_id, fn=orig_exec, r=rank):
                try:
                    return fn(op_id)
                finally:
                    exited[r].set()

            worker.controller.execute_safe_point = tracked_exec
            original_warmup = worker.adapter.warmup_and_capture

            def arm_warmup(w=worker, orig=original_warmup):
                if w.adapter._control_allgather is not None:
                    try:
                        w.adapter._control_allgather("keep_cache_arm", ([1], [1], 1))
                    except BaseException as exc:
                        with attempted_lock:
                            observed_errors[w.engine.dist.rank] = str(exc)
                        raise
                return orig()

            worker.adapter.warmup_and_capture = arm_warmup

        def fail_arm(transport, phase, value, deadline):
            with attempted_lock:
                attempted.append((transport.rank, phase))
            if phase == "keep_cache_arm":
                arm_barrier.wait()
                if transport.rank == 1:
                    raise RuntimeError("rank 1 peer departed during keep_cache_arm")
                raise RuntimeError("Stale or divergent forward hot reload control message")
            return self.exchange(transport, phase, value, deadline)

        with patch.object(control.MPIControlTransport, "exchange", fail_arm):
            with self.assertRaisesRegex(RuntimeError, "divergent"):
                self.root.submit("op-arm-desync")
            for ev in exited:
                self.assertTrue(ev.wait(2))
        self.wait_for_all_failed()
        self.assertIn("divergent", observed_errors.get(0, ""))
        self.assertIn("divergent", observed_errors.get(2, ""))
        self.assertNotIn((0, "install"), attempted)
        self.assertNotIn((2, "install"), attempted)


class MailboxComm:
    def __init__(self, rank, boxes):
        self.rank, self.boxes = rank, boxes

    def isend(self, value, dest, tag):
        self.boxes.setdefault((dest, self.rank, tag), queue.Queue()).put(value)
        return SimpleNamespace(test=lambda: True)

    def iprobe(self, source, tag):
        box = self.boxes.get((self.rank, source, tag))
        return box is not None and not box.empty()

    def recv(self, source, tag):
        return self.boxes[self.rank, source, tag].get_nowait()


class StartupAndTransportTests(unittest.TestCase):
    def test_real_decoder_adapter_keep_cache_uses_control_channel_not_inference_allgather(self):
        # Exercise real DecoderAdapter + real MPIControlTransport(MailboxComm) with inference
        # dist.allgather poisoned: both keep_cache_plan and keep_cache_arm must use the control
        # channel, and a rank-0 fence after prepare must exit every peer cleanly to FAILED.
        import collections

        kv_src = (
            b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\ndef forward(core, value): return value * 4\n"
        )
        kv_sha = hashlib.sha256(kv_src).hexdigest()

        def build_real_workers(world_size=2):
            boxes = collections.defaultdict(queue.Queue)
            built = []
            for rank in range(world_size):
                ex = make_executor()
                ex.kv_cache_transceiver = None
                mgr = FakeManagerV2()
                mgr.arm_forward_hot_reload_keep_cache = (
                    lambda allgather, *, min_blocks=0, long_seq_min_tokens=0, r=rank: (
                        allgather((r, min_blocks, long_seq_min_tokens))
                        if allgather is not None
                        else None
                    )
                )
                ex.kv_cache_manager = mgr

                class _Engine(SimpleNamespace):
                    def warmup_without_kv_cleanup(self, resources):
                        self.model.model.forward(1)

                    def warmup(self, resources):
                        self.model.model.forward(1)

                ex.model_engine = _Engine(
                    **{k: v for k, v in vars(ex.model_engine).items() if k != "warmup"}
                )
                ex.dist = SimpleNamespace(
                    rank=rank,
                    world_size=world_size,
                    pp_size=1,
                    cp_size=1,
                    allgather=lambda val: (_ for _ in ()).throw(
                        AssertionError("blocking inference dist.allgather must not be called")
                    ),
                )
                with patch.dict(os.environ, {control.KEEP_PREFIX_CACHE_ENV: "1"}):
                    adapter = control.DecoderAdapter(ex)
                w = Worker(rank=rank, world_size=world_size)
                w.stop()
                w.adapter = adapter
                w.controller = control.WorkerReloadControl(
                    w.engine, adapter, runtime.ForwardHotReload
                )
                w.controller.comm = MailboxComm(rank, boxes)
                w.controller.timeout_s = 0.5
                w.thread = threading.Thread(target=w._run, daemon=True)
                w.thread.start()
                self.addCleanup(w.stop)
                built.append(w)
            return built

        seen_phases = []
        orig_exchange = control.MPIControlTransport.exchange

        def record_exchange(transport, phase, value, deadline):
            seen_phases.append((transport.rank, phase))
            return orig_exchange(transport, phase, value, deadline)

        with (
            patch.object(control, "_kv_cache_manager_v2_type", lambda: FakeManagerV2),
            patch.dict(sys.modules, torch=FAKE_TORCH),
            patch.object(control.MPIControlTransport, "exchange", record_exchange),
        ):
            ok_workers = build_real_workers(2)
            ok_workers[0].queue.enqueue_control_request = lambda **kw: [
                w.commands.put(kw["control_id"]) for w in ok_workers
            ]
            res = ok_workers[0].controller.submit("install", "op-real-kc-ok", kv_src, kv_sha)
            self.assertEqual(res["state"], "READY")
            self.assertIn((0, "keep_cache_plan"), seen_phases)
            self.assertIn((1, "keep_cache_plan"), seen_phases)
            self.assertIn((0, "keep_cache_arm"), seen_phases)
            self.assertIn((1, "keep_cache_arm"), seen_phases)

            fence_workers = build_real_workers(2)
            fence_workers[0].queue.enqueue_control_request = lambda **kw: [
                w.commands.put(kw["control_id"]) for w in fence_workers
            ]

            def fence_root_after_prepare(transport, phase, value, deadline):
                out = orig_exchange(transport, phase, value, deadline)
                if phase == "prepare" and transport.rank == 0:
                    fence_workers[0].controller.fence(RuntimeError("rank 0 fenced after prepare"))
                return out

            with patch.object(control.MPIControlTransport, "exchange", fence_root_after_prepare):
                with self.assertRaises((RuntimeError, TimeoutError)):
                    fence_workers[0].controller.submit(
                        "install", "op-real-kc-fence", kv_src, kv_sha
                    )
            deadline = time.monotonic() + 2
            while any(w.controller.status()["state"] != "FAILED" for w in fence_workers):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.005)

    def test_host_fence_during_real_pre_warmup_exchange_and_post_commit_fence(self):
        # Exercise REAL production MPIControlTransport.exchange() over MailboxComm (no mock!).
        # Case A: Host fences rank 0 while pre_warmup is in flight (before reply): rank 0
        # broadcasts the exact fence reason and ZERO ranks call warmup_and_capture() (<0.2s).
        import collections

        def make_mailbox_workers():
            boxes = collections.defaultdict(queue.Queue)
            ws = [Worker(rank=r, world_size=2) for r in range(2)]
            for r, w in enumerate(ws):
                w.controller.comm = MailboxComm(r, boxes)
                w.controller.timeout_s = 1.0
                self.addCleanup(w.stop)
            ws[0].queue.enqueue_control_request = lambda **kw: [
                w.commands.put(kw["control_id"]) for w in ws
            ]
            return ws

        ws_a = make_mailbox_workers()
        orig_commit = ws_a[0].controller.session.commit_capture_entry

        def fence_before_commit():
            ws_a[0].controller.fence(RuntimeError("host fenced before commit"))
            return orig_commit()

        ws_a[0].controller.session.commit_capture_entry = fence_before_commit
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "host fenced before commit"):
            ws_a[0].submit("op-real-pre-warmup-fence")
        self.assertLess(time.monotonic() - start, 0.5)
        deadline = time.monotonic() + 2
        while any(w.controller.status()["state"] != "FAILED" for w in ws_a):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)
        self.assertEqual([w.adapter.captures for w in ws_a], [0, 0])
        self.assertIn("host fenced before commit", ws_a[1].controller.status()["error"] or "")

        # Case B: Host fences rank 0 AFTER commit_capture_entry() authorizes warmup: both ranks
        # finish warmup without stranding, admission stays closed, and neither publishes READY.
        ws_b = make_mailbox_workers()
        orig_commit_b = ws_b[0].controller.session.commit_capture_entry

        def fence_after_commit():
            out = orig_commit_b()
            ws_b[0].controller.fence(RuntimeError("host fenced after commit"))
            return out

        ws_b[0].controller.session.commit_capture_entry = fence_after_commit
        with self.assertRaisesRegex(RuntimeError, "host fenced after commit"):
            ws_b[0].submit("op-real-post-commit-fence")
        deadline = time.monotonic() + 2
        while any(w.controller.status()["state"] != "FAILED" for w in ws_b):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)
        self.assertEqual([w.adapter.captures for w in ws_b], [1, 1])
        self.assertEqual(ws_b[0].queue.state, "failed")

    def test_mpi_transport_abort_tag_isolation_and_pending_request_retention(self):
        # 1. Blocker #1: A valid tag-1 reply arriving while a peer's tag-0 send is still
        # incomplete must NOT be consumed as an abort; a genuine tag-2 abort must fail fast.
        class _Req:
            def __init__(self, tests_before_done=0, raise_on_test=False):
                self.remaining = tests_before_done
                self.raise_on_test = raise_on_test
                self.cancelled = False

            def test(self):
                if self.raise_on_test:
                    raise RuntimeError("MPI test error")
                if self.remaining > 0:
                    self.remaining -= 1
                    return False
                return True

            def Test(self):
                return self.test()

            def cancel(self):
                self.cancelled = True

            def Cancel(self):
                self.cancel()

        class _DelayedSendComm:
            def __init__(self, req_factory):
                self.boxes = {}
                self.req_factory = req_factory
                self.freed = False

            def isend(self, value, dest, tag):
                self.boxes.setdefault((dest, tag), []).append(value)
                return self.req_factory(dest, tag)

            def iprobe(self, source, tag):
                return bool(self.boxes.get((0 if source != 0 else 1, tag)))

            def recv(self, source, tag):
                return self.boxes[0 if source != 0 else 1, tag].pop(0)

            def Free(self):
                self.freed = True

        # Peer send incomplete on first test() while a valid tag-1 reply is already queued.
        comm_ok = _DelayedSendComm(lambda dest, tag: _Req(tests_before_done=1))
        comm_ok.boxes[(1, control._TAG_REPLY)] = [
            dict(operation_id="op-tag", phase="prepare", value=["r0", "r1"])
        ]
        peer = control.MPIControlTransport(comm_ok, rank=1, world_size=2, operation_id="op-tag")
        self.assertEqual(peer.exchange("prepare", "r1", time.monotonic() + 0.5), ["r0", "r1"])

        # Genuine tag-2 abort arriving while peer send is stuck fails fast & retains request ONCE.
        stuck_req = _Req(tests_before_done=10**9)
        comm_abort = _DelayedSendComm(lambda dest, tag: stuck_req)
        comm_abort.boxes[(1, control._TAG_ABORT)] = [
            dict(operation_id="op-abort", phase="__abort__", value=None)
        ]
        peer_abort = control.MPIControlTransport(
            comm_abort, rank=1, world_size=2, operation_id="op-abort"
        )
        with self.assertRaisesRegex(RuntimeError, "aborted by rank 0"):
            peer_abort.exchange("prepare", "r1", time.monotonic() + 0.5)
        self.assertTrue(stuck_req.cancelled)
        del peer_abort
        with control._PENDING_MPI_REQUESTS_LOCK:
            matches = [s[0] for s in control._PENDING_MPI_REQUESTS if s[0] is stuck_req]
        self.assertEqual(len(matches), 1)
        # Reap on worker startup (even when reload is disabled on reused worker).
        stuck_req.remaining = 0
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(control.initialize_worker_reload_control(SimpleNamespace()))
        with control._PENDING_MPI_REQUESTS_LOCK:
            self.assertFalse(any(s[0] is stuck_req for s in control._PENDING_MPI_REQUESTS))

        # 2. Blocker #1 P2: _broadcast_abort() retains posted aborts WITHOUT cancelling them!
        abort_req = _Req(tests_before_done=10**9)
        comm_bcast_abort = _DelayedSendComm(lambda dest, tag: abort_req)
        root_abort = control.MPIControlTransport(
            comm_bcast_abort, rank=0, world_size=2, operation_id="op-ba"
        )
        root_abort._broadcast_abort()
        self.assertFalse(abort_req.cancelled)
        abort_req.remaining = 0
        control._reap_pending_mpi_requests()

        # 3. Blocker #3 & #4: Uppercase buffer-mode Isend/Irecv/Iprobe + partial-post + Test() error
        # all retain unconfirmed requests/buffers across transport GC until completion is confirmed.
        import pickle
        import types

        class _FakeStatus:
            def __init__(self):
                self.count = 0

            def Get_count(self, dt):
                return self.count

        fake_mpi = types.SimpleNamespace(BYTE=1, Status=_FakeStatus)
        rank1_req = _Req(tests_before_done=10**9)

        class _BufComm:
            def __init__(self, fail_dest=None, r2_req=None):
                self.fail_dest = fail_dest
                self.r2_req = r2_req
                self.incoming = [
                    pickle.dumps(dict(operation_id="op-buf", phase="p", value="v1")),
                    pickle.dumps(dict(operation_id="op-buf", phase="p", value="v2")),
                ]

            def Iprobe(self, source, tag, status):
                if not self.incoming:
                    return False
                status.count = len(self.incoming[0])
                return True

            def Irecv(self, buf_spec, source, tag):
                data = self.incoming.pop(0)
                buf_spec[0][:] = data
                return _Req(tests_before_done=0)

            def Isend(self, buf_spec, dest, tag):
                if dest == self.fail_dest:
                    raise RuntimeError("rank 2 Isend post failed")
                return rank1_req if dest == 1 else self.r2_req

        with patch.dict(sys.modules, {"mpi4py": types.SimpleNamespace(MPI=fake_mpi)}):
            # Case 3a: Partial-post failure on rank 2 retains rank 1's posted buffer & request.
            root_b = control.MPIControlTransport(
                _BufComm(fail_dest=2), rank=0, world_size=3, operation_id="op-buf"
            )
            with self.assertRaisesRegex(RuntimeError, "rank 2 Isend post failed"):
                root_b.exchange("p", "v0", time.monotonic() + 0.5)
            self.assertTrue(rank1_req.cancelled)
            with control._PENDING_MPI_REQUESTS_LOCK:
                self.assertTrue(any(s[0] is rank1_req for s in control._PENDING_MPI_REQUESTS))
            rank1_req.remaining = 0
            control._reap_pending_mpi_requests()

            # Case 3b: Polling Test() exception on rank 2 still retains incomplete rank 1 request.
            rank1_poll_req = _Req(tests_before_done=10**9)
            rank2_err_req = _Req(raise_on_test=True)
            bcomm_poll = _BufComm(r2_req=rank2_err_req)
            bcomm_poll.Isend = lambda buf_spec, dest, tag: (
                rank1_poll_req if dest == 1 else rank2_err_req
            )
            root_p = control.MPIControlTransport(
                bcomm_poll, rank=0, world_size=3, operation_id="op-buf"
            )
            with self.assertRaisesRegex(RuntimeError, "MPI test error"):
                root_p.exchange("p", "v0", time.monotonic() + 0.5)
            with control._PENDING_MPI_REQUESTS_LOCK:
                self.assertTrue(any(s[0] is rank1_poll_req for s in control._PENDING_MPI_REQUESTS))
            rank1_poll_req.remaining = 0
            rank2_err_req.raise_on_test = False
            control._reap_pending_mpi_requests()

    def test_startup_options_reach_worker_overrides(self):
        args = SimpleNamespace(env_overrides={"OTHER": "x", control.ADAPTER_ENV: ""})
        values = {name: f"value-{index}" for index, name in enumerate(control.STARTUP_ENV)}
        with patch.dict(os.environ, values, clear=True):
            copied = control.propagate_startup_environment(args, copy_args=True)
            self.assertIsNot(copied, args)
            self.assertEqual(args.env_overrides, {"OTHER": "x", control.ADAPTER_ENV: ""})
            self.assertEqual(copied.env_overrides[control.ADAPTER_ENV], "")
            # Even when all STARTUP_ENV keys are already explicit, copy_args=True still returns a copy.
            copied2 = control.propagate_startup_environment(copied, copy_args=True)
            self.assertIsNot(copied2, copied)
            copied.env_overrides["OTHER"] = "mutated"
            self.assertEqual(copied2.env_overrides["OTHER"], "x")
            control.propagate_startup_environment(args)
        # Every startup option is carried, but an explicit worker override wins.
        self.assertEqual(args.env_overrides, dict(values, OTHER="x", **{control.ADAPTER_ENV: ""}))
        # Absent startup options are explicitly cleared to "" so reused MPI workers drop stale opt-in.
        clean_args = SimpleNamespace(env_overrides=None)
        with patch.dict(os.environ, {}, clear=True):
            control.propagate_startup_environment(clean_args)
        self.assertEqual(clean_args.env_overrides, {name: "" for name in control.STARTUP_ENV})

    def test_startup_collectives(self):
        """All ranks agree on startup config; enabled ranks agree on factory outcome before Dup."""

        def comm(*peer_values):
            gathered = iter(peer_values)
            return SimpleNamespace(
                allgather=lambda value: [value, next(gathered)],
                Dup=lambda: "duplicated",
            )

        # All-disabled ranks ignore secondary env-var skew and return None without factory/Dup.
        disabled_env = {"TLLM_FORWARD_HOT_RELOAD_STATELESS": "1"}
        empty_cfg = ("",) * len(control.STARTUP_ENV)
        with patch.dict(os.environ, disabled_env, clear=True):
            self.assertIsNone(control.initialize_worker_reload_control(object(), comm(empty_cfg)))
            # Disabled rank vs enabled peer raises instead of deadlocking.
            with self.assertRaisesRegex(RuntimeError, "differs across ranks"):
                control.initialize_worker_reload_control(object(), comm(("default", "", "", "")))
        enabled = {control.ADAPTER_ENV: "host:factory"}
        config = tuple(enabled.get(name, "") for name in control.STARTUP_ENV)
        with (
            patch.dict(os.environ, enabled, clear=True),
            patch.object(control, "create_worker_reload_control") as factory,
        ):
            # Enabled ranks agree on their configuration before building anything.
            with self.assertRaisesRegex(RuntimeError, "differs across ranks"):
                control.initialize_worker_reload_control(object(), comm(("",) * len(config)))
            factory.assert_not_called()
            # A factory failure (including SystemExit) on any rank fails every rank before the Dup.
            for exc in (ValueError("missing dependency"), SystemExit("missing tool")):
                factory.side_effect = exc
                with self.assertRaisesRegex(RuntimeError, str(exc)):
                    control.initialize_worker_reload_control(object(), comm(config, None))
            factory.side_effect, factory.return_value = None, SimpleNamespace(comm=None)
            with self.assertRaisesRegex(RuntimeError, r"\[None, 'peer failed'\]"):
                control.initialize_worker_reload_control(object(), comm(config, "peer failed"))
            self.assertIsNone(factory.return_value.comm)
            built = control.initialize_worker_reload_control(object(), comm(config, None))
            self.assertEqual(built.comm, "duplicated")

    @staticmethod
    def boxes(size):
        return {(d, s, t): queue.Queue() for d in range(size) for s in range(size) for t in (0, 1)}

    def test_mpi_transport_exchange_is_bounded_with_peer_grace(self):
        boxes = self.boxes(3)
        results = [None] * 3

        def run(rank):
            transport = control.MPIControlTransport(MailboxComm(rank, boxes), rank, 3, "op")
            results[rank] = transport.exchange("prepare", rank * 10, time.monotonic() + 1)

        threads = [threading.Thread(target=run, args=(rank,)) for rank in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(2)
        self.assertEqual(results, [[0, 10, 20]] * 3)
        # A message of another operation is refused; a missing peer is bounded.
        boxes = self.boxes(2)
        boxes[0, 1, 0].put(dict(operation_id="old-op", phase="prepare", value=True))
        transport = control.MPIControlTransport(MailboxComm(0, boxes), 0, 2, "op")
        with self.assertRaisesRegex(RuntimeError, "Stale or divergent"):
            transport.exchange("prepare", True, time.monotonic() + 1)
        with self.assertRaises(TimeoutError):
            transport.exchange("prepare", True, time.monotonic() + 0.01)
        # A peer waits past the shared deadline for rank 0's final broadcast.
        message = dict(operation_id="op", phase="published", value=[True, True])
        timer = threading.Timer(0.2, boxes[1, 0, 1].put, args=(message,))
        timer.start()
        try:
            transport = control.MPIControlTransport(MailboxComm(1, boxes), 1, 2, "op")
            self.assertEqual(
                transport.exchange("published", True, time.monotonic() + 0.05), [True, True]
            )
        finally:
            timer.cancel()
            timer.join(2)
            self.assertFalse(timer.is_alive())

    def test_mpi_transport_gather_delivers_to_root_only(self):
        single = control.MPIControlTransport(None, 0, 1, "op")
        self.assertEqual(single.gather("acked", True, time.monotonic() + 1), [True])
        boxes = self.boxes(3)
        results = ["unset"] * 3

        def run(rank):
            transport = control.MPIControlTransport(MailboxComm(rank, boxes), rank, 3, "op")
            results[rank] = transport.gather("acked", rank * 10, time.monotonic() + 1)

        threads = [threading.Thread(target=run, args=(rank,)) for rank in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(2)
        self.assertEqual(results, [[0, 10, 20], None, None])
        # Stale peer message and missing peer are bounded on root.
        boxes = self.boxes(2)
        boxes[0, 1, 0].put(dict(operation_id="old-op", phase="acked", value=True))
        transport = control.MPIControlTransport(MailboxComm(0, boxes), 0, 2, "op")
        with self.assertRaisesRegex(RuntimeError, "Stale or divergent"):
            transport.gather("acked", True, time.monotonic() + 1)
        with self.assertRaises(TimeoutError):
            transport.gather("acked", True, time.monotonic() + 0.01)


class Owner:
    """A forward-state owner whose class implements the reset hook."""

    def reset_forward_hot_reload_state(self):
        EVENTS.append("core-reset")


def make_executor():
    """A supported executor: one owner, a recurrent v2 manager with its hook, embedded DSpark."""
    EVENTS.clear()
    model_engine = SimpleNamespace(
        model=SimpleNamespace(
            model=Core(),
            spec_worker=SimpleNamespace(
                reset_forward_hot_reload_state=lambda: EVENTS.append("spec-reset")
            ),
        ),
        spec_config=SimpleNamespace(draft_is_embedded_in_target=True),
        _runner=object(),
        _release_model_owned_cuda_graphs=lambda: EVENTS.append("model-graphs"),
        _release_cuda_graphs=lambda: EVENTS.append("graphs"),
        warmup=lambda resources: (model_engine.model.model.forward(1), EVENTS.append("capture")),
    )
    model_engine.model.model.owners = [Owner()]
    manager = SimpleNamespace(
        keeps_recurrent_state=True,
        reset_forward_hot_reload_state=lambda: EVENTS.append("recurrent-reset"),
    )
    return SimpleNamespace(
        model_engine=model_engine,
        llm_args=SimpleNamespace(prefill_cuda_graph_backend="disabled"),
        dist=SimpleNamespace(world_size=1, pp_size=1, cp_size=1),
        resource_manager=SimpleNamespace(
            resource_managers={
                "KV_CACHE_MANAGER": manager,
                "SEQ_SLOT_MANAGER": object(),
                "DRAFT_KV_CACHE_MANAGER": None,  # disabled pools are placeholders
            }
        ),
        kv_cache_transceiver=SimpleNamespace(is_forward_hot_reload_idle=lambda: True),
        reset_prefix_cache=lambda: EVENTS.append("prefix"),
        _synchronize_forward_hot_reload=lambda: EVENTS.append("sync"),
    )


class AdapterTests(unittest.TestCase):
    def test_supported_configurations_are_accepted(self):
        executor = make_executor()
        with patch.dict(os.environ, {}, clear=True):
            control.DecoderAdapter(executor).check_supported()
        # A core without owners needs the host's statement that it keeps no request state.
        executor.model_engine.model.model.owners = []
        with patch.dict(os.environ, TLLM_FORWARD_HOT_RELOAD_STATELESS="1"):
            control.DecoderAdapter(executor).check_supported()
        self.assertEqual(EVENTS, [])

    def test_unsupported_configurations_are_refused_before_mutation(self):
        class ForgotReset(state.ResettableForwardState):
            pass

        class InstanceOnlyHook:
            def __init__(self):
                self.reset_forward_hot_reload_state = lambda: None

        owners = "model_engine.model.model.owners"
        kv_manager = "resource_manager.resource_managers.KV_CACHE_MANAGER."
        cases = [
            ({owners: []}, "no forward-state owner"),
            ({owners: [ForgotReset()]}, "ForgotReset does not implement"),
            ({owners: [InstanceOnlyHook()]}, "InstanceOnlyHook does not implement"),
            ({kv_manager + "reset_forward_hot_reload_state": None}, "recurrent request state"),
            ({kv_manager + "_guard_page_value": 0}, "guard pages"),
            ({"kv_cache_transceiver": object()}, "idle contract"),
            ({"dense_dwdp_manager": object()}, "dense_dwdp_manager"),
            ({"model_engine.spec_config.draft_is_embedded_in_target": False}, "drafted inside"),
            (
                {"model_engine.model.spec_worker": object(), "model_engine.spec_config": None},
                "spec worker",
            ),
            ({"drafter": object()}, "drafter"),
            ({"draft_model_engine": object()}, "draft_model_engine"),
            ({"kv_connector_manager": object()}, "kv_connector_manager"),
            ({"llm_args.lora_config": object()}, "lora_config"),
            ({"llm_args.torch_compile_config": object()}, "torch.compile"),
            ({"model_engine.model.model._orig_mod": object()}, "Compiled submodules"),
            ({"resource_manager.resource_managers.ENGRAM": object()}, "ENGRAM"),
            ({"model_engine._runner": None}, "decoder runner"),
            ({"model_engine.model": SimpleNamespace()}, "model_engine.model.model"),
        ]
        for changes, message in cases:
            with self.subTest(message), patch.dict(os.environ, {}, clear=True):
                executor = make_executor()
                for path, value in changes.items():
                    *parents, name = path.split(".")
                    target = functools.reduce(
                        lambda obj, key: obj[key] if isinstance(obj, dict) else getattr(obj, key),
                        parents,
                        executor,
                    )
                    if isinstance(target, dict):
                        target[name] = value
                    else:
                        setattr(target, name, value)
                with self.assertRaisesRegex(ValueError, message):
                    control.DecoderAdapter(executor).check_supported()
                self.assertEqual(EVENTS, [])

    def test_reset_lifecycle(self):
        """Graphs retire before dummies are freed; resets run under inference mode between syncs."""
        executor = make_executor()
        dummy, dummies = object(), {}
        executor.model_engine.cuda_graph_runner = SimpleNamespace(
            _padding_dummy_caches=lambda: (dummies,),
            _padding_dummy_managers=lambda resources: [
                SimpleNamespace(free_resources=lambda r: EVENTS.append(("free", r is dummy)))
            ],
        )
        dummies[0] = dummy
        # The spec worker is reset whenever it exists, even without a spec config.
        executor.model_engine.spec_config = None
        adapter = control.DecoderAdapter(executor)
        resets = ["inference>", "recurrent-reset", "core-reset", "spec-reset", "<inference"]
        with patch.dict(sys.modules, torch=FAKE_TORCH):
            adapter.retire_graphs()
            # Padding dummies are freed only after no graph refers to them.
            self.assertEqual(EVENTS, ["sync", "model-graphs", "graphs", ("free", True)])
            EVENTS.clear()
            adapter.reset_state()
            self.assertEqual(EVENTS, ["sync", resets[0], "prefix", *resets[1:], "sync"])
            EVENTS.clear()
            adapter.warmup_and_capture()
            # The new padding dummy stays open: the post-capture reset keeps the prefix cache.
            adapter.reset_captured_state()
            self.assertEqual(EVENTS, ["capture", "sync", "sync", *resets, "sync"])

    def test_pipeline_and_context_parallelism_are_refused_for_every_adapter(self):
        built = []
        factory_module = SimpleNamespace(make=built.append)
        for size, message in (("pp_size", "pipeline parallelism"), ("cp_size", "context")):
            for specification in ("default", "custom_adapter:make"):
                with (
                    self.subTest(size=size, adapter=specification),
                    patch.dict(os.environ, {control.ADAPTER_ENV: specification}, clear=True),
                    patch.dict(sys.modules, custom_adapter=factory_module),
                ):
                    executor = make_executor()
                    setattr(executor.dist, size, 2)
                    with self.assertRaisesRegex(ValueError, message):
                        control.create_worker_reload_control(executor)
        self.assertEqual(built, [])

    def test_default_selects_the_built_in_adapter(self):
        with (
            patch.dict(os.environ, {control.ADAPTER_ENV: "default"}, clear=True),
            patch.object(control, "WorkerReloadControl", lambda executor, adapter: adapter),
        ):
            adapter = control.create_worker_reload_control(make_executor())
            self.assertIsInstance(adapter, control.DecoderAdapter)
        for name in ("stateful", "stateless"):
            with patch.dict(os.environ, {control.ADAPTER_ENV: name}, clear=True):
                with self.assertRaisesRegex(ValueError, "module:factory"):
                    control.create_worker_reload_control(make_executor())


class FakeManagerV2:
    def __init__(self, blocker=None):
        self.blocker = blocker

    def forward_hot_reload_keep_cache_support(self):
        if isinstance(self.blocker, Exception):
            raise self.blocker
        return self.blocker

    def begin_forward_hot_reload_keep_cache(self):
        EVENTS.append("begin-scope")

    def arm_forward_hot_reload_keep_cache(self, allgather, *, min_blocks=0, long_seq_min_tokens=0):
        EVENTS.append(("arm", allgather is not None))

    def end_forward_hot_reload_keep_cache(self, finish=True):
        EVENTS.append("end-scope" if finish else "close-scope")
        return {"zeroed_pages": 3} if finish else {}


class KeepPrefixCacheTests(unittest.TestCase):
    """TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE: the adapter's keep-cache plan."""

    def setUp(self):
        patcher = patch.object(control, "_kv_cache_manager_v2_type", lambda: FakeManagerV2)
        patcher.start()
        self.addCleanup(patcher.stop)

    def adapter(self, value="1", blocker=None, peers=None):
        executor = make_executor()
        executor.kv_cache_transceiver = None
        self.manager = executor.kv_cache_manager = FakeManagerV2(blocker)

        class Engine(SimpleNamespace):
            def warmup_without_kv_cleanup(self, resources):
                self.model.model.forward(1)
                EVENTS.append("capture")

            def warmup(self, resources):
                self.warmup_without_kv_cleanup(resources)
                EVENTS.append("scrub-every-pool")

        fields = {k: v for k, v in vars(executor.model_engine).items() if k != "warmup"}
        executor.model_engine = Engine(**fields)
        self.gathered = []
        if peers is not None:
            executor.dist.world_size = len(peers) + 1
            executor.dist.allgather = lambda value: self.gathered.append(value) or [value, *peers]
        with patch.dict(os.environ, {control.KEEP_PREFIX_CACHE_ENV: value}):
            return control.DecoderAdapter(executor)

    def install(self, adapter, kv_compatible=True):
        with patch.dict(sys.modules, torch=FAKE_TORCH):
            adapter.begin_install(kv_compatible=kv_compatible)
            adapter.retire_graphs()
            adapter.reset_state()
            adapter.warmup_and_capture()
            adapter.reset_captured_state()

    def test_plan_is_agreed_on_all_ranks(self):
        """Keep the prefix cache only if every rank can; otherwise reset it and say why."""
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            self.adapter("yes")
        cases = {
            "off by default": (dict(value=""), None, None),
            "undeclared candidate": (dict(), "reset", "KV_COMPATIBLE"),
            "blocked here": (dict(blocker="locality domains"), "reset", "locality"),
            "blocked on a peer": (dict(peers=["sparse KV pools"]), "reset", "blocked on rank"),
            # A rank whose check raises still joins the agreement.
            "check error": (
                dict(blocker=RuntimeError("no stats"), peers=[None]),
                "reset",
                "no stats",
            ),
            "every rank can keep": (dict(peers=[None]), "kept", None),
        }
        for name, (kwargs, outcome, reason) in cases.items():
            with self.subTest(name):
                adapter = self.adapter(**kwargs)
                self.install(adapter, kv_compatible=name != "undeclared candidate")
                report = adapter.install_report()
                self.assertEqual(report and report["prefix_cache"], outcome)
                if reason:
                    self.assertIn(reason, report["reason"])
                kept = outcome == "kept"
                if "peers" in kwargs:
                    self.assertEqual(len(self.gathered), 1)
                    self.assertEqual(("arm", True) in EVENTS, kept)
                self.assertEqual(EVENTS.count("prefix"), 0 if kept else 1)
                self.assertEqual("scrub-every-pool" in EVENTS, not kept)

    def test_report_goes_planned_then_kept(self):
        adapter = self.adapter()
        with patch.dict(sys.modules, torch=FAKE_TORCH):
            adapter.begin_install(kv_compatible=True)
        self.assertEqual(adapter.install_report()["prefix_cache"], "planned")
        EVENTS.clear()
        self.install(adapter)
        # The scope records the retired padding dummies' pages, then the warmup's.
        self.assertLess(EVENTS.index("begin-scope"), EVENTS.index("model-graphs"))
        self.assertEqual(
            [e for e in EVENTS if e in ("capture", "end-scope") or isinstance(e, tuple)],
            [("arm", False), "capture", "end-scope"],
        )
        self.assertEqual(
            adapter.install_report(), {"prefix_cache": "kept", "reason": None, "zeroed_pages": 3}
        )

    def test_failures_report_failed_and_close_the_scope_without_zeroing(self):
        def raises(*args, **kwargs):
            raise RuntimeError("boom")

        for name in ("scope start", "warmup", "zeroing"):
            with self.subTest(name):
                adapter = self.adapter(peers=[None])
                if name == "scope start":
                    self.manager.begin_forward_hot_reload_keep_cache = raises
                elif name == "warmup":
                    adapter.engine.warmup_without_kv_cleanup = raises
                else:
                    self.manager.end_forward_hot_reload_keep_cache = raises
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    self.install(adapter)
                self.assertEqual(adapter.install_report()["prefix_cache"], "failed")
                self.assertNotIn("end-scope", EVENTS)
                if name != "zeroing":
                    self.assertEqual(EVENTS[-1], "close-scope")
                if name == "scope start":
                    # The error stands in for this rank's arm vote, so peers fail too.
                    self.assertEqual(self.gathered, [None, "RuntimeError: boom"])
                    self.assertNotIn("capture", EVENTS)

    def test_keep_cache_requires_validation_forward_and_catches_broken_candidate(self):
        # 1. Both normal and keep-cache warmup paths must count ONLY successful forward returns:
        # if every warmup shape raises OOM (caught and skipped by warmup like _general_warmup_impl),
        # install must fail (never report kept / READY).
        class FakeOOM(RuntimeError):
            pass

        for keep_cache in ("", "1"):
            with self.subTest(case="all-oom-skipped", keep_cache=keep_cache):
                adapter = self.adapter(value=keep_cache)
                adapter.core.forward = lambda *a, **kw: (_ for _ in ()).throw(FakeOOM("OOM"))

                def oom_warmup(resources, a=adapter):
                    for _ in range(4):
                        try:
                            a.core.forward(1)
                        except FakeOOM:
                            EVENTS.append("oom-skipped")

                adapter.engine.warmup = oom_warmup
                adapter.engine.warmup_without_kv_cleanup = oom_warmup
                with self.assertRaisesRegex(RuntimeError, "zero successful validation forwards"):
                    self.install(adapter)
                if keep_cache == "1":
                    self.assertEqual(adapter.install_report()["prefix_cache"], "failed")

            with self.subTest(case="reentrant-outer-oom", keep_cache=keep_cache):
                adapter = self.adapter(value=keep_cache)
                in_call = [False]

                def reentrant_oom(x):
                    if not in_call[0]:
                        in_call[0] = True
                        try:
                            adapter.core.forward(x)  # inner call succeeds
                            raise FakeOOM("outer OOM after inner call")
                        finally:
                            in_call[0] = False
                    return x + 1

                adapter.core.forward = reentrant_oom

                def oom_warmup_re(resources, a=adapter):
                    for _ in range(2):
                        try:
                            a.core.forward(1)
                        except FakeOOM:
                            pass

                adapter.engine.warmup = oom_warmup_re
                adapter.engine.warmup_without_kv_cleanup = oom_warmup_re
                with self.assertRaisesRegex(RuntimeError, "zero successful validation forwards"):
                    self.install(adapter)

            with self.subTest(case="post-core-logits-oom", keep_cache=keep_cache):
                adapter = self.adapter(value=keep_cache)

                def outer_logits_oom(x, a=adapter):
                    a.core.forward(x)  # core succeeds, then logits processing OOMs
                    raise FakeOOM("logits OOM")

                adapter.engine.model.forward = outer_logits_oom

                def outer_warmup(resources, a=adapter):
                    for _ in range(2):
                        try:
                            a.engine.model.forward(1)
                        except FakeOOM:
                            pass

                adapter.engine.warmup = outer_warmup
                adapter.engine.warmup_without_kv_cleanup = outer_warmup
                with self.assertRaisesRegex(RuntimeError, "zero successful validation forwards"):
                    self.install(adapter)

            with self.subTest(case="oom-then-success", keep_cache=keep_cache):
                adapter = self.adapter(value=keep_cache)
                attempts = [0]

                def recover_forward(x):
                    attempts[0] += 1
                    if attempts[0] <= 2:
                        raise FakeOOM("OOM on large shape")
                    return x + 1

                adapter.core.forward = recover_forward

                def mixed_warmup(resources, a=adapter):
                    for _ in range(3):
                        try:
                            a.core.forward(1)
                        except FakeOOM:
                            pass

                adapter.engine.warmup = mixed_warmup
                adapter.engine.warmup_without_kv_cleanup = mixed_warmup
                self.install(adapter)
                self.assertEqual(attempts[0], 3)
                if keep_cache == "1":
                    self.assertEqual(adapter.install_report()["prefix_cache"], "kept")

        # 2. A candidate raising an uncaught error on first forward fails install.
        adapter = self.adapter()
        adapter.core.forward = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("broken candidate forward")
        )
        with self.assertRaisesRegex(RuntimeError, "broken candidate forward"):
            self.install(adapter)
        self.assertEqual(adapter.install_report()["prefix_cache"], "failed")

    def test_arm_internal_type_error_does_not_repeat_vote(self):
        # An internal TypeError raised after the keep_cache_arm allgather must close the scope
        # after a single vote rather than retrying the collective.
        adapter = self.adapter(peers=[None])
        arm_calls = []

        def broken_arm(allgather, *, min_blocks=0, long_seq_min_tokens=0):
            arm_calls.append(min_blocks)
            if allgather is not None:
                allgather(([1], [1], min_blocks, long_seq_min_tokens))
            raise TypeError("internal post-vote type error")

        self.manager.arm_forward_hot_reload_keep_cache = broken_arm
        with self.assertRaisesRegex(TypeError, "internal post-vote type error"):
            self.install(adapter)
        self.assertEqual(len(arm_calls), 1)
        self.assertEqual(adapter.install_report()["prefix_cache"], "failed")
        self.assertEqual(EVENTS[-1], "close-scope")

    def test_remote_tail_adp_idle_rows_restored_on_both_warmup_paths(self):
        class FakeScheduler:
            pass

        init_remote_tail = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "_initialize_remote_tail_adp",
            KVCacheV2Scheduler=FakeScheduler,
            get_llm_scheduler=lambda scheduler: scheduler,
            DSparkDecodingConfig=object,
            cast=lambda _typ, val: val,
            get_static_draft_len=lambda spec_cfg: int(getattr(spec_cfg, "max_draft_len", 0)),
        )
        for keep_cache in ("", "1"):
            with self.subTest(keep_cache=keep_cache):
                EVENTS.clear()
                adapter = self.adapter(value=keep_cache)
                adapter.core.disagg_remote_tail_replay = True
                adapter.core.disagg_context_only = False
                padding_dummies = {0: "stale-0", 1: "stale-1"}

                class Runner:
                    enabled = True
                    padding_enabled = True
                    padding_dummy_requests = padding_dummies

                    def _padding_dummy_caches(self):
                        return (self.padding_dummy_requests,)

                    def _padding_dummy_managers(self, resource_manager):
                        return ()

                    def _get_or_create_padding_dummy(self, resource_manager, draft_len):
                        dummy = f"restored-dummy-{draft_len}"
                        self.padding_dummy_requests[draft_len] = dummy
                        EVENTS.append(f"reserve-idle-{draft_len}")
                        return dummy

                runner = Runner()
                adapter.engine.cuda_graph_runner = runner
                adapter.engine.cuda_graph_batch_sizes = [1]
                adapter.engine.spec_config = SimpleNamespace(
                    draft_is_embedded_in_target=True,
                    max_draft_len=1,
                    spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
                )
                adapter.engine._release_cuda_graphs = lambda: padding_dummies.clear()
                adapter.executor.enable_attention_dp = True
                adapter.executor.kv_cache_transceiver = SimpleNamespace(
                    is_forward_hot_reload_idle=lambda: True
                )
                adapter.executor.scheduler = FakeScheduler()
                adapter.executor.max_beam_width = 1
                adapter.executor._enable_remote_tail_adp = True
                adapter.executor._initialize_remote_tail_adp = lambda ex=adapter.executor: (
                    init_remote_tail(ex)
                )
                self.install(adapter)
                # Retirement cleared stale idle rows, warmup [1] skipped preallocation,
                # and _restore_remote_tail_adp restored every draft_len for uneven batches.
                self.assertEqual(padding_dummies, {0: "restored-dummy-0", 1: "restored-dummy-1"})
                # Uneven batch after reload: busy rank runs real work while idle rank reads dummy.
                for draft_len in (0, 1):
                    self.assertEqual(
                        runner.padding_dummy_requests[draft_len], f"restored-dummy-{draft_len}"
                    )

    def test_proxy_and_rpc_proxy_relative_imports_resolve_forward_hot_reload(self):
        # Verify both engine_client proxies resolve propagate_startup_environment cleanly
        # (guards against relative-import depth drift when proxy modules move).
        for rel_path in (
            "tensorrt_llm/llmapi/engine_client/proxy.py",
            "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        ):
            parts = pathlib.Path(rel_path).with_suffix("").parts
            pkg_parts = parts[:-1]
            tree = ast.parse((ROOT / rel_path).read_text())
            found = False
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    a.name == "propagate_startup_environment" for a in node.names
                ):
                    found = True
                    target = pkg_parts[: len(pkg_parts) - node.level + 1] + tuple(
                        (node.module or "").split(".")
                    )
                    self.assertEqual(
                        ".".join(target),
                        "tensorrt_llm._torch.pyexecutor.forward_hot_reload",
                        f"{rel_path} imports from wrong package: {'.'.join(target)}",
                    )
            self.assertTrue(found, f"{rel_path} missing propagate_startup_environment import")


def production_method(path, owner, name=None, **namespace):
    """A class, or one method minus its local imports, from a module that needs CUDA to import."""
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    if name is not None:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name)
        node.body = [item for item in node.body if not isinstance(item, ast.ImportFrom)]
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace[node.name]


PY_EXECUTOR = "tensorrt_llm/_torch/pyexecutor/py_executor.py"


class ExecutorHookTests(unittest.TestCase):
    def test_reload_votes_drain_with_transfers_idle_and_runs_on_the_executor_thread(self):
        handle = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "_handle_control_request",
            transfers_idle=state.transfers_idle,
            torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: EVENTS.append("cuda"))),
            logger=SimpleNamespace(debug=lambda message: None),
            nullcontext=nullcontext,
        )
        votes = []
        executor = SimpleNamespace(
            control_requests=[
                SimpleNamespace(
                    control_requires_drain=True,
                    control_id="op",
                    control_strict_transfer_drain=True,
                    control_handler=control.CONTROL_HANDLER,
                )
            ],
            active_requests=[],
            waiting_queue=[],
            enable_attention_dp=False,
            dist=SimpleNamespace(tp_allgather=lambda vote: votes.append(vote) or [vote, 1]),
            _has_pending_connector_transfers=lambda: False,
            _num_inflight_kv_transfers=lambda: 0,
            _control_drain_ready=lambda transfers, connector: True,
            _dist_size=lambda dist, name: 2 if name == "tp_size" else 1,
            _retire_inflight_batch_for_control=lambda: EVENTS.append("retire"),
            _flush_staged_responses=lambda: EVENTS.append("flush"),
            _control_handlers={
                control.CONTROL_HANDLER: lambda op: (
                    EVENTS.append("sync"),
                    EVENTS.append((op, threading.get_ident())),
                )
            },
            # Past the generic transfer deadline, a reload still waits for PD owners.
            async_transfer_manager=SimpleNamespace(has_any_inflight_requests=lambda: True),
        )
        EVENTS.clear()
        handle(executor)
        self.assertEqual((votes, EVENTS, len(executor.control_requests)), ([0], [], 1))
        executor.async_transfer_manager.has_any_inflight_requests = lambda: False
        handle(executor)
        self.assertEqual(votes, [0, 1])
        self.assertEqual(EVENTS, ["cuda", "retire", "flush", "sync", ("op", threading.get_ident())])
        # An unregistered control handler raises instead of waiting on control_action_done.
        executor.control_requests.append(
            SimpleNamespace(
                control_requires_drain=True,
                control_id="op-missing",
                control_strict_transfer_drain=False,
                control_handler="unregistered_handler",
            )
        )
        with self.assertRaisesRegex(RuntimeError, "Unregistered control handler"):
            handle(executor)

    def test_control_action_runs_only_while_hot_reload_is_ready(self):
        from typing import Iterator

        action = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "control_action",
            contextmanager=contextmanager,
            Iterator=Iterator,
            Optional=Optional,
            time=time,
        )
        enqueued = []
        # No _sleep_wakeup_lock: sleep/wakeup already hold it around control_action.
        executor = SimpleNamespace(
            dist=SimpleNamespace(rank=0),
            checkpoint=None,
            _control_action_lock=threading.Lock(),
            executor_request_queue=SimpleNamespace(
                enqueue_control_request=lambda **kw: enqueued.append(kw),
                checkpoint_admission_closed=lambda: False,
            ),
            control_request_barrier=SimpleNamespace(
                wait=lambda timeout=None: True, clear=lambda: None
            ),
            control_action_done=threading.Event(),
        )
        for state in ("HELD", "DRAINING", "READY"):
            executor._forward_hot_reload = SimpleNamespace(status=lambda s=state: {"state": s})
            if state == "READY":
                with action(executor, control_id="sleep"):
                    pass
            else:
                with self.assertRaisesRegex(RuntimeError, "hot reload"), action(executor):
                    pass
        self.assertEqual(len(enqueued), 1)

    def test_teardown_closes_hot_reload_before_graphs_and_managers(self):
        import types

        retained = {}
        close = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "_close_forward_hot_reload",
            _failed_forward_hot_reload_executors=retained,
            CONTROL_HANDLER=control.CONTROL_HANDLER,
        )
        release = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "_release_execution_resources",
            ResourceManagerType=SimpleNamespace(KV_CACHE_COMPRESSION_MANAGER="kv_compression"),
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
        )
        fake_ops = types.ModuleType("tensorrt_llm._torch.custom_ops.torch_custom_ops")
        fake_ops.MoERunner = SimpleNamespace(
            clear_all_workspaces=lambda: EVENTS.append("moe-workspaces")
        )
        fake_custom_ops = types.ModuleType("tensorrt_llm._torch.custom_ops")
        fake_custom_ops.torch_custom_ops = fake_ops
        fake_torch_pkg = types.ModuleType("tensorrt_llm._torch")
        fake_torch_pkg.custom_ops = fake_custom_ops
        fake_root_pkg = types.ModuleType("tensorrt_llm")
        fake_root_pkg._torch = fake_torch_pkg
        injected = {
            "tensorrt_llm": fake_root_pkg,
            "tensorrt_llm._torch": fake_torch_pkg,
            "tensorrt_llm._torch.custom_ops": fake_custom_ops,
            "tensorrt_llm._torch.custom_ops.torch_custom_ops": fake_ops,
        }
        with patch.dict(sys.modules, injected):
            for release_graphs in (False, True):
                for fails in (False, True):
                    with self.subTest(release_graphs=release_graphs, fails=fails):
                        EVENTS.clear()
                        retained.clear()
                        reload_control = SimpleNamespace(
                            can_close=(lambda: not fails),
                            close=(
                                (lambda: EVENTS.append("close") or 1 / 0)
                                if fails
                                else (lambda: EVENTS.append("close"))
                            ),
                        )
                        executor = SimpleNamespace(
                            worker_started=False,
                            enable_attention_dp=False,
                            kv_connector_manager=None,
                            _kv_connector_failed=False,
                            hang_detector=None,
                            _profile_manager=SimpleNamespace(cleanup=lambda: None),
                            _retire_store_host_donor=lambda: None,
                            _release_memory_monitor=lambda: None,
                            _shutdown_sleep_wakeup_listeners=lambda: None,
                            _shutdown_sampler_complete=True,
                            _shutdown_resource_managers=lambda managers: [
                                m.shutdown() for m in managers
                            ],
                            dist=SimpleNamespace(pp_size=1),
                            _forward_hot_reload=reload_control,
                            model_engine=SimpleNamespace(
                                release_executor_resources=lambda **kw: EVENTS.append("graphs")
                            ),
                            draft_model_engine=None,
                            kv_cache_transceiver=None,
                            resource_manager=SimpleNamespace(
                                resource_managers={
                                    "kv": SimpleNamespace(shutdown=lambda: EVENTS.append("kv"))
                                }
                            ),
                            _release_execution_pools=lambda: True,
                        )
                        executor._close_forward_hot_reload = lambda ex=executor: close(ex)
                        if fails:
                            # Unsafe failure (can_close() == False): refuse teardown *before*
                            # MoERunner.clear_all_workspaces() so workspaces remain intact.
                            with self.assertRaises(ZeroDivisionError):
                                release(executor, release_model_owned_graphs=release_graphs)
                            self.assertEqual(EVENTS, ["close"])
                            self.assertIs(retained[id(executor)], executor)
                            # After a safe retry, workspaces release before graph pools.
                            reload_control.can_close = lambda: True
                            reload_control.close = lambda: EVENTS.append("close-retry")
                            self.assertTrue(
                                release(executor, release_model_owned_graphs=release_graphs)
                            )
                            expected = (
                                ["close", "moe-workspaces", "close-retry", "graphs", "kv"]
                                if release_graphs
                                else ["close", "close-retry", "graphs", "kv"]
                            )
                            self.assertEqual(EVENTS, expected)
                            self.assertNotIn(id(executor), retained)
                            self.assertIsNone(executor._forward_hot_reload)
                        else:
                            self.assertTrue(
                                release(executor, release_model_owned_graphs=release_graphs)
                            )
                            expected = (
                                ["moe-workspaces", "close", "graphs", "kv"]
                                if release_graphs
                                else ["close", "graphs", "kv"]
                            )
                            self.assertEqual(EVENTS, expected)
                            self.assertIsNone(executor._forward_hot_reload)

            # Real ForwardHotReload + WorkerReloadControl can_close() check:
            # a closable coordinator fence during READY keeps can_close() == True
            # (so MoE workspaces clear before graph teardown), whereas an unsafe
            # mid-capture failure sets can_close() == False (workspaces retained).
            w_closable = Worker()
            w_closable.stop()
            w_closable.controller.fence(RuntimeError("host fence while READY"))
            self.assertTrue(w_closable.controller.can_close())
            w_unsafe = Worker()
            w_unsafe.stop()
            w_unsafe.controller.session._state = "FAILED"
            w_unsafe.controller.session._closable_failure = False
            self.assertFalse(w_unsafe.controller.can_close())

    def test_transceiver_resets_prefix_cache_on_install_and_restore_while_aggregated_keeps_it(self):
        # 1. Aggregated worker (no transceiver): KV-compatible install keeps the prefix cache.
        with (
            patch.dict(sys.modules, torch=FAKE_TORCH),
            patch.object(control, "_kv_cache_manager_v2_type", lambda: FakeManagerV2),
            patch.dict(os.environ, {control.KEEP_PREFIX_CACHE_ENV: "1"}),
        ):
            agg_ex = make_executor()
            agg_ex.kv_cache_manager = FakeManagerV2()
            agg_ex.kv_cache_transceiver = None
            agg_ex.model_engine.warmup_without_kv_cleanup = lambda resources: None
            agg_adapter = control.DecoderAdapter(agg_ex)
            self.assertIsNone(agg_adapter._keep_cache_blocker(True))

            # 2. P/D worker with transceiver: keep-cache is blocked on BOTH install and restore,
            # forcing a full prefix reset while still restoring remote-tail padding rows.
            pd_ex = make_executor()
            pd_ex.kv_cache_manager = FakeManagerV2()
            pd_ex.kv_cache_transceiver = SimpleNamespace(is_forward_hot_reload_idle=lambda: True)
            pd_ex.model_engine.warmup_without_kv_cleanup = lambda resources: None
            resets = []
            pd_ex.reset_prefix_cache = lambda: resets.append("reset-prefix")
            pd_ex._enable_remote_tail_adp = True
            restored_tail = []
            pd_ex._initialize_remote_tail_adp = lambda: restored_tail.append("tail")
            pd_ex.model_engine.model.model.disagg_remote_tail_replay = True
            pd_ex.model_engine.model.model.disagg_context_only = False
            pd_ex.model_engine.warmup = lambda resources: pd_ex.model_engine.model.model.forward(1)
            pd_adapter = control.DecoderAdapter(pd_ex)
            self.assertIn("transceiver", pd_adapter._keep_cache_blocker(True))
            session = runtime.ForwardHotReload(pd_adapter)
            src = (
                b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\n"
                b"def forward(core, value): return value * 5\n"
            )
            session.prepare(src, hashlib.sha256(src).hexdigest())
            session.install()
            session.publish_ready()
            self.assertEqual(pd_adapter.install_report()["prefix_cache"], "reset")
            session.prepare_restore()
            session.install()
            session.publish_ready()
            self.assertEqual(pd_adapter.install_report()["prefix_cache"], "reset")
            self.assertEqual(len(resets), 2)
            self.assertEqual(len(restored_tail), 2)

    def test_route_capture_disables_keep_cache_and_discards_stale_rows_without_replacing_buffers(
        self,
    ):
        # Load real RouteCapture methods from source (no CUDA required) and verify:
        # 1) keep-cache is disabled when route_capture is active;
        # 2) reset_forward_hot_reload_state drains & discards pending async D2H copies and
        #    unfinished producer rows without replacing _buf or _copier;
        # 3) post-install and post-restore prefix hits never repopulate pre-reload routes.
        from collections import OrderedDict
        from collections.abc import Iterable
        from typing import Optional

        rc_path = "tensorrt_llm/_torch/route_capture.py"
        clear_shared = production_method(
            rc_path, "RouteCapture", "clear_shared", Optional=Optional, Iterable=Iterable
        )
        reset_rc = production_method(
            rc_path, "RouteCapture", "reset_forward_hot_reload_state", _MISSING=-1
        )
        inc_pop = production_method(rc_path, "RouteCapture", "_incremental_populate")

        drained_force = []

        class FakeCopier:
            def __init__(self):
                self.pending = [("stale-rows", [(7, 0)])]

            def drain(self, cb, force=False):
                drained_force.append(force)
                while self.pending:
                    rows, layout = self.pending.pop(0)
                    cb(rows, layout)

        class FakeBuf:
            def __init__(self):
                self.values = [17, 18]

            def fill_(self, val):
                self.values[:] = [val] * len(self.values)

        orig_buf = FakeBuf()
        orig_copier = FakeCopier()
        rc = SimpleNamespace(
            _copier=orig_copier,
            _buf=orig_buf,
            _layout=[(7, 0)],
            _had_context=True,
            _store={7: {0: "old-route-0"}},
            _gen_count={7: 2},
            _req_toks={7: [10, 11]},
            _req_plen={7: 2},
            _req_hashes={7: [111, 222]},
            _req_reused={7: 1},
            _attached={7},
            _stale_rids={7},
            _recompute_shared={7: {0: "old-recompute-0"}},
            _shared=OrderedDict({111: "old-route-0"}),
            _shared_cap=16,
            _readback_done={7},
            _prefix_populated=set(),
            _pop_cursor={7: 0},
        )
        rc.clear_shared = lambda: clear_shared(rc)
        rc.reset_forward_hot_reload_state = lambda: reset_rc(rc)

        with (
            patch.dict(sys.modules, torch=FAKE_TORCH),
            patch.object(control, "_kv_cache_manager_v2_type", lambda: FakeManagerV2),
            patch.dict(os.environ, {control.KEEP_PREFIX_CACHE_ENV: "1"}),
        ):
            ex = make_executor()
            ex.kv_cache_manager = FakeManagerV2()
            ex.kv_cache_transceiver = None
            ex.model_engine.warmup_without_kv_cleanup = lambda resources: None
            ex.model_engine.route_capture = rc
            resets = []
            ex.reset_prefix_cache = lambda: (resets.append("reset"), rc.clear_shared())
            ex.model_engine.warmup = lambda resources: ex.model_engine.model.model.forward(1)
            adapter = control.DecoderAdapter(ex)
            self.assertIn("route capture", adapter._keep_cache_blocker(True))
            session = runtime.ForwardHotReload(adapter)
            src = (
                b"FORWARD_HOT_RELOAD_KV_COMPATIBLE = True\n"
                b"def forward(core, value): return value * 6\n"
            )
            session.prepare(src, hashlib.sha256(src).hexdigest())
            session.install()
            session.publish_ready()
            self.assertEqual(adapter.install_report()["prefix_cache"], "reset")
            # Pending D2H was force-drained & discarded; buffers kept at exact same identity.
            self.assertTrue(all(drained_force) and len(drained_force) >= 1)
            self.assertIs(rc._buf, orig_buf)
            self.assertEqual(orig_buf.values, [-1, -1])
            self.assertIs(rc._copier, orig_copier)
            self.assertEqual(rc._store, {})
            self.assertEqual(rc._req_toks, {})
            self.assertEqual(rc._stale_rids, set())
            self.assertEqual(rc._recompute_shared, {})
            self.assertEqual(dict(rc._shared), {})
            # Subsequent incremental populate cannot repopulate stale pre-reload routes.
            inc_pop(rc)
            self.assertEqual(dict(rc._shared), {})

            # Simulate candidate routes + unfinished producer, then restore baseline.
            rc._store[9] = {0: "cand-route-0"}
            rc._req_toks[9] = [10, 11]
            rc._req_plen[9] = 2
            rc._shared[111] = "cand-route-0"
            rc._copier.pending.append(("cand-pending", [(9, 1)]))
            session.prepare_restore()
            session.install()
            session.publish_ready()
            self.assertEqual(adapter.install_report()["prefix_cache"], "reset")
            self.assertIs(rc._buf, orig_buf)
            self.assertEqual(rc._store, {})
            self.assertEqual(dict(rc._shared), {})
            self.assertEqual(len(resets), 2)

    def test_ipc_response_thread_starts_once_during_reload_hold_and_delivers_first_rejection(self):
        start_thread = production_method(
            "tensorrt_llm/executor/worker.py",
            "GenerationExecutorWorker",
            "start_thread",
            ManagedThread=object,
            _START_THREAD_LOCK=threading.Lock(),
            RequestError=RuntimeError,
        )
        is_reload_leader = production_method(
            "tensorrt_llm/executor/base_worker.py",
            "BaseWorker",
            "_is_forward_hot_reload_leader",
        )

        # 1. Concurrent start_thread calls on a reload-enabled rank-0 worker with closed
        # admission must start the response thread exactly once (and never restart an exited one).
        delivered = queue.Queue()
        temp_errors = queue.Queue()
        starts = []
        stop_ev = threading.Event()
        self.addCleanup(stop_ev.set)

        class ResponseThread(threading.Thread):
            def run(self):
                starts.append(threading.get_ident())
                while not stop_ev.is_set():
                    try:
                        delivered.put(temp_errors.get(timeout=0.02))
                    except queue.Empty:
                        pass

        resp_thread = ResponseThread(daemon=True)
        worker_obj = SimpleNamespace(
            rank=0,
            engine=SimpleNamespace(
                can_enqueue_requests=lambda: False,
                _forward_hot_reload=object(),
                _event_loop_error=None,
            ),
            _start_thread_lock=threading.Lock(),
            _is_checkpoint_leader=lambda: False,
        )
        worker_obj._is_forward_hot_reload_leader = lambda: is_reload_leader(worker_obj)

        # Follower (rank 1) must NOT start response thread while admission is closed.
        follower_obj = SimpleNamespace(
            rank=1,
            engine=worker_obj.engine,
            _start_thread_lock=threading.Lock(),
            _is_checkpoint_leader=lambda: False,
        )
        follower_obj._is_forward_hot_reload_leader = lambda: is_reload_leader(follower_obj)
        follower_thread = ResponseThread(daemon=True)
        start_thread(follower_obj, follower_thread)
        self.assertIsNone(follower_thread.ident)

        # Concurrent starts on rank 0 during hold launch exactly one thread and deliver
        # the first rejected request before any release occurs.
        barrier = threading.Barrier(4, timeout=2)
        errs = []

        def call_start():
            try:
                barrier.wait()
                start_thread(worker_obj, resp_thread)
            except BaseException as exc:
                errs.append(exc)

        callers = [threading.Thread(target=call_start) for _ in range(4)]
        for t in callers:
            t.start()
        for t in callers:
            t.join(2)
        self.assertEqual(errs, [])
        self.assertTrue(resp_thread.is_alive())
        # First rejected submission reaches client immediately while admission is still closed.
        temp_errors.put(("req-1", "admission-closed-during-hold"))
        self.assertEqual(delivered.get(timeout=2), ("req-1", "admission-closed-during-hold"))
        self.assertEqual(len(starts), 1)
        # Stopping the thread must never allow start_thread to restart it.
        stop_ev.set()
        resp_thread.join(2)
        start_thread(worker_obj, resp_thread)
        self.assertEqual(len(starts), 1)

    def test_checkpoint_and_hot_reload_rejected_on_all_ranks_before_checkpoint_listener_starts(
        self,
    ):
        # Verify both single-rank and 2-rank MPI (including rank-0-only checkpoint) reject
        # checkpoint + hot reload BEFORE checkpoint.start() is ever called on any rank.
        import collections

        start_worker = production_method(
            PY_EXECUTOR,
            "PyExecutor",
            "start_worker",
            os=os,
            CONTROL_HANDLER=control.CONTROL_HANDLER,
            initialize_worker_reload_control=control.initialize_worker_reload_control,
            mpi_comm=lambda: None,
            _reapply_current_thread_affinity_to_all_threads=lambda: None,
        )

        # Single-rank rejection before checkpoint.start().
        cp_starts = []
        ex1 = make_executor()
        ex1.worker_lock = threading.Lock()
        ex1.worker_started = False
        ex1.is_warmup = False
        ex1._disable_mpi = True
        ex1.checkpoint = SimpleNamespace(start=lambda: cp_starts.append("started"))
        ex1._control_handlers = {}
        ex1._run_forward_hot_reload_safe_point = lambda cid: None
        with patch.dict(os.environ, {control.ADAPTER_ENV: "default"}):
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                start_worker(ex1)
        self.assertEqual(cp_starts, [])

        # Multi-rank rejection (even when only rank 0 carries checkpoint): ALL ranks fail
        # before checkpoint.start() is called on any rank.
        class _AllgatherComm:
            def __init__(self, rank, world, shared):
                self.rank, self.world, self.shared = rank, world, shared
                self.step = 0

            def allgather(self, val):
                step = self.step
                self.step += 1
                with self.shared["cond"]:
                    self.shared["vals"][step][self.rank] = val
                    self.shared["cond"].notify_all()
                    while len(self.shared["vals"][step]) < self.world:
                        self.shared["cond"].wait(2)
                    return [self.shared["vals"][step][r] for r in range(self.world)]

        shared = {"cond": threading.Condition(), "vals": collections.defaultdict(dict)}
        rank_errors = {}
        rank_cp_starts = []

        def run_rank(r):
            comm_r = _AllgatherComm(r, 2, shared)
            sw_r = production_method(
                PY_EXECUTOR,
                "PyExecutor",
                "start_worker",
                os=os,
                CONTROL_HANDLER=control.CONTROL_HANDLER,
                initialize_worker_reload_control=control.initialize_worker_reload_control,
                mpi_comm=lambda c=comm_r: c,
                _reapply_current_thread_affinity_to_all_threads=lambda: None,
            )
            ex = make_executor()
            ex.dist = SimpleNamespace(rank=r, world_size=2, pp_size=1, cp_size=1)
            ex.worker_lock = threading.Lock()
            ex.worker_started = False
            ex.is_warmup = False
            ex._disable_mpi = False
            ex.checkpoint = (
                SimpleNamespace(start=lambda rank=r: rank_cp_starts.append(rank))
                if r == 0
                else None
            )
            ex._control_handlers = {}
            ex._run_forward_hot_reload_safe_point = lambda cid: None
            try:
                sw_r(ex)
            except BaseException as exc:
                rank_errors[r] = str(exc)

        with patch.dict(os.environ, {control.ADAPTER_ENV: "default"}):
            threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(3)
        self.assertEqual(set(rank_errors.keys()), {0, 1})
        self.assertTrue(all("checkpoint" in msg for msg in rank_errors.values()), rank_errors)
        self.assertEqual(rank_cp_starts, [])


if __name__ == "__main__":
    unittest.main()
