# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-group transactions using the real worker controller on CPU."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_forward_hot_reload_control import Worker, load

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:
    pass

pd = load("pd_reload_test", "examples/forward_hot_reload/pd_client.py")


class PDTests(unittest.TestCase):
    def setUp(self):
        self.workers = [Worker(), Worker()]
        for worker in self.workers:
            worker.engine.kv_cache_transceiver = object()
            self.addCleanup(worker.stop)
        self.calls = []
        self.endpoints = {name: self.endpoint(i) for i, name in enumerate(("prefill", "decode"))}
        self.sources = {
            "prefill": b"def forward(core, value): return value * 2",
            "decode": b"def forward(core, value): return value * 3",
        }
        self.resumed = False
        self.ingress = SimpleNamespace(quiesce=lambda: None, resume=self.resume)

    def resume(self):
        self.assertEqual(self.admission(), ["running", "running"])
        self.resumed = True

    def admission(self):
        return [worker.queue.state for worker in self.workers]

    def endpoint(self, index):
        def call(method, **kwargs):
            self.calls.append((index, method))
            controller = self.workers[index].controller
            if method == "forward_hot_reload_hold":
                return controller.hold(**kwargs)
            if method == "forward_hot_reload_release":
                return controller.release(**kwargs)
            if method == "forward_hot_reload_status":
                return controller.status()
            if method == "forward_hot_reload_fence":
                controller.fence(
                    RuntimeError(kwargs["reason"]),
                    expected_transaction_id=kwargs.get("expected_transaction_id"),
                )
                return controller.status()
            action = method.removeprefix("forward_hot_reload_")
            return controller.submit(action, **kwargs)

        return call

    def wrap(self, name, method, before=None, after=None, finally_=None):
        original = self.endpoints[name]

        def call(called, **kwargs):
            try:
                if called == method and before:
                    before()
                result = original(called, **kwargs)
                return after(result) if called == method and after else result
            finally:
                if called == method and finally_:
                    finally_()

        self.endpoints[name] = call

    def reload(self, **kwargs):
        with self.assertRaisesRegex(RuntimeError, "PD hot reload"):
            pd.reload_pd(self.endpoints, self.ingress, self.sources, **kwargs)
        self.assertFalse(self.resumed)

    def test_install_and_restore_resume_only_after_every_group_is_ready(self):
        result = pd.reload_pd(self.endpoints, self.ingress, self.sources, operation_id="trial-a")
        self.assertEqual(result["state"], "READY")
        self.assertEqual([w.adapter.core.forward(4) for w in self.workers], [8, 12])
        self.assertTrue(self.resumed)
        first_install = [method for _, method in self.calls].index("forward_hot_reload_install")
        self.assertEqual(sum(m.endswith("hold") for _, m in self.calls[:first_install]), 2)
        self.resumed = False
        pd.reload_pd(self.endpoints, self.ingress, None, operation_id="restore-a")
        self.assertEqual([w.adapter.core.forward(4) for w in self.workers], [5, 5])
        self.assertTrue(self.resumed)

    def test_failure_after_hold_fences_this_operations_holders_only(self):
        self.wrap(
            "decode", "forward_hot_reload_install", after=lambda r: r | {"active_version": "x"}
        )
        self.reload()
        self.assertFalse(any(method.endswith("release") for _, method in self.calls))
        self.assertEqual(self.admission(), ["failed", "failed"])

    def test_hold_acknowledged_after_another_group_failed_is_still_fenced(self):
        self.workers[1].controller.hold("other-transaction")
        rejected, decode = threading.Event(), self.endpoints["decode"]

        class _WorkerRefusal(RuntimeError):
            def __init__(self, cause):
                super().__init__(str(cause))
                self.cause = cause

        def reject_hold(method, **kwargs):
            try:
                return decode(method, **kwargs)
            except RuntimeError as exc:
                if method == "forward_hot_reload_hold":
                    raise _WorkerRefusal(exc) from exc
                raise
            finally:
                rejected.set()

        self.endpoints["decode"] = reject_hold
        # Prefill acknowledges only after decode's hold was definitively refused by the worker.
        self.wrap("prefill", "forward_hot_reload_hold", before=lambda: rejected.wait(2))
        with self.assertRaises(RuntimeError) as ctx:
            pd.reload_pd(self.endpoints, self.ingress, self.sources, timeout_s=5)
        self.assertTrue(rejected.is_set())
        self.assertNotIn("unresolved holds=", str(ctx.exception))
        self.assertEqual(self.admission(), ["failed", "parking"])

    def test_ambiguous_release_fences_every_holder(self):
        def lose_reply(result):
            raise TimeoutError("release reply lost")

        self.wrap("decode", "forward_hot_reload_release", after=lose_reply)
        self.reload()
        self.assertEqual(self.admission(), ["failed", "failed"])

    def test_phase_timeout_is_bounded(self):
        finish, completed = threading.Event(), threading.Event()
        self.addCleanup(finish.set)
        self.wrap(
            "decode",
            "forward_hot_reload_install",
            before=lambda: finish.wait(5),
            finally_=completed.set,
        )
        start = time.monotonic()
        self.reload(timeout_s=0.1)
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(self.admission(), ["failed", "failed"])
        finish.set()  # the late install completes into a fenced group
        self.assertTrue(completed.wait(5))
        self.assertEqual(self.admission(), ["failed", "failed"])
        self.assertFalse(self.resumed)

    def test_ingress_drains_admitted_requests_before_any_hold(self):
        gate = pd.ExperimentIngress(timeout_s=5)
        entered, finish = threading.Event(), threading.Event()

        def request():
            with gate.request():
                entered.set()
                finish.wait()  # P finished, but D/frontend completion has not.

        client = threading.Thread(target=request)
        results = []
        reload = threading.Thread(
            target=lambda: results.append(pd.reload_pd(self.endpoints, gate, self.sources))
        )

        def cleanup():
            finish.set()
            if client.is_alive():
                client.join(5)
            if reload.is_alive():
                reload.join(5)

        self.addCleanup(cleanup)
        client.start()
        self.assertTrue(entered.wait(5))
        reload.start()
        self.assertTrue(gate.closed.wait(5))
        self.assertEqual(self.calls, [])  # no group is held while a request is admitted
        with self.assertRaises(RuntimeError), gate.request():
            pass
        finish.set()
        client.join(5)
        reload.join(5)
        self.assertFalse(client.is_alive())
        self.assertFalse(reload.is_alive())
        self.assertEqual(results[0]["state"], "READY")
        with gate.request():
            pass

    def test_late_hold_after_timeout_is_still_fenced(self):
        finish, fenced = threading.Event(), threading.Event()
        self.addCleanup(finish.set)
        self.wrap("decode", "forward_hot_reload_hold", before=lambda: finish.wait(5))
        self.wrap("decode", "forward_hot_reload_fence", finally_=fenced.set)
        self.reload(timeout_s=0.1)
        self.assertEqual(self.admission()[0], "failed")
        finish.set()  # decode's late hold returns after timeout and must self-fence
        self.assertTrue(fenced.wait(5))
        self.assertEqual(self.admission(), ["failed", "failed"])
        self.assertFalse(self.resumed)

    def test_reply_lost_hold_is_found_and_fenced(self):
        def lose_reply(result):
            raise TimeoutError("hold reply lost")

        self.wrap("decode", "forward_hot_reload_hold", after=lose_reply)
        self.reload()
        self.assertIn((1, "forward_hot_reload_status"), self.calls)
        self.assertEqual(self.admission(), ["failed", "failed"])

    def test_rpc_endpoint_close_is_nonblocking_and_rejects_post_close_calls(self):
        entered, release = threading.Event(), threading.Event()
        closed_clients = []
        self.addCleanup(release.set)

        class FakeClient:
            def __init__(self):
                self.closed = False

            def slow_call(self):
                def remote():
                    entered.set()
                    release.wait(5)
                    return "ok"

                return SimpleNamespace(remote=remote)

            def close(self):
                self.closed = True
                closed_clients.append(self)

        with tempfile.TemporaryDirectory() as tmpdir:
            conn_file = Path(tmpdir) / "conn.json"
            conn_file.write_text(json.dumps({"address": "ipc://fake", "hmac_key_hex": "00" * 32}))
            endpoint = pd._RpcEndpoint(conn_file, timeout_s=5)
            with patch.object(endpoint, "_connect", side_effect=FakeClient):
                results = []
                thread = threading.Thread(target=lambda: results.append(endpoint("slow_call")))
                thread.start()
                self.assertTrue(entered.wait(2))
                start = time.monotonic()
                endpoint.close()
                self.assertLess(time.monotonic() - start, 0.5)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    endpoint("slow_call")
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    endpoint("forward_hot_reload_fence", reason="direct-after-close")
                release.set()
                thread.join(2)
                self.assertFalse(thread.is_alive())
            self.assertEqual(results, ["ok"])
            self.assertEqual(len(closed_clients), 1)
            self.assertTrue(closed_clients[0].closed)

    def test_delayed_hold_through_cli_rpc_endpoint_fences_after_exit_stack_closes(self):
        from contextlib import ExitStack

        finish, fenced = threading.Event(), threading.Event()
        self.addCleanup(finish.set)
        closed_clients = []

        def make_client(controller, delay_hold=False):
            class Client:
                def __getattr__(self, method):
                    def call(**kwargs):
                        def remote():
                            if delay_hold and method == "forward_hot_reload_hold":
                                finish.wait(5)
                            if method == "forward_hot_reload_hold":
                                return controller.hold(**kwargs)
                            if method == "forward_hot_reload_fence":
                                try:
                                    return controller.fence(RuntimeError(kwargs["reason"]))
                                finally:
                                    if delay_hold:
                                        fenced.set()
                            if method == "forward_hot_reload_status":
                                return controller.status()
                            raise AssertionError(f"unexpected {method}")

                        return SimpleNamespace(remote=remote)

                    return call

                def close(self):
                    closed_clients.append(self)

            return Client

        with tempfile.TemporaryDirectory() as tmpdir:
            p_file = Path(tmpdir) / "p.json"
            d_file = Path(tmpdir) / "d.json"
            p_file.write_text(json.dumps({"address": "ipc://fake-p", "hmac_key_hex": "00" * 32}))
            d_file.write_text(json.dumps({"address": "ipc://fake-d", "hmac_key_hex": "00" * 32}))
            with self.assertRaises(RuntimeError):
                with ExitStack() as stack:
                    p_ep = stack.enter_context(pd.rpc_endpoint(p_file, timeout_s=5))
                    d_ep = stack.enter_context(pd.rpc_endpoint(d_file, timeout_s=5))
                    p_ep._connect = make_client(self.workers[0].controller, delay_hold=False)
                    d_ep._connect = make_client(self.workers[1].controller, delay_hold=True)
                    pd.reload_pd({"prefill": p_ep, "decode": d_ep}, self.ingress, timeout_s=0.1)
            # ExitStack has closed both _RpcEndpoints; release delayed hold now.
            finish.set()
            self.assertTrue(fenced.wait(5))
            self.assertEqual(self.admission(), ["failed", "failed"])
            self.assertGreaterEqual(len(closed_clients), 2)

    def test_late_status_reply_after_recovery_timeout_reports_and_fences(self):
        from contextlib import ExitStack

        status_entered, release_status, late_fenced = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        self.addCleanup(release_status.set)

        def make_client(controller, slow_status=False):
            class Client:
                def __getattr__(self, method):
                    def call(**kwargs):
                        def remote():
                            if method == "forward_hot_reload_hold":
                                res = controller.hold(**kwargs)
                                if slow_status:
                                    # Hold succeeded on decode, then its reply was lost.
                                    raise RuntimeError("hold reply lost")
                                return res
                            if method == "forward_hot_reload_status":
                                if slow_status:
                                    status_entered.set()
                                    release_status.wait(5)
                                return controller.status()
                            if method == "forward_hot_reload_fence":
                                try:
                                    return controller.fence(RuntimeError(kwargs["reason"]))
                                finally:
                                    if slow_status:
                                        late_fenced.set()
                            raise AssertionError(f"unexpected {method}")

                        return SimpleNamespace(remote=remote)

                    return call

                def close(self):
                    pass

            return Client

        with tempfile.TemporaryDirectory() as tmpdir:
            p_file = Path(tmpdir) / "p.json"
            d_file = Path(tmpdir) / "d.json"
            p_file.write_text(json.dumps({"address": "ipc://fake-p", "hmac_key_hex": "00" * 32}))
            d_file.write_text(json.dumps({"address": "ipc://fake-d", "hmac_key_hex": "00" * 32}))
            with self.assertRaises(RuntimeError) as ctx:
                with ExitStack() as stack:
                    p_ep = stack.enter_context(pd.rpc_endpoint(p_file, timeout_s=5))
                    d_ep = stack.enter_context(pd.rpc_endpoint(d_file, timeout_s=5))
                    p_ep._connect = make_client(self.workers[0].controller, slow_status=False)
                    d_ep._connect = make_client(self.workers[1].controller, slow_status=True)
                    pd.reload_pd({"prefill": p_ep, "decode": d_ep}, self.ingress, timeout_s=0.1)
            self.assertIn("decode", str(ctx.exception))
            self.assertIn("status check timed out", str(ctx.exception))
            self.assertTrue(status_entered.wait(2))
            release_status.set()
            self.assertTrue(late_fenced.wait(5))
            self.assertEqual(self.admission(), ["failed", "failed"])

    def test_delayed_hold_with_lost_reply_fences_after_exit_stack_closes(self):
        from contextlib import ExitStack

        # Recovery sees READY on decode first, ExitStack closes, THEN decode's delayed hold
        # executes on the worker and its reply is lost (raises): hold() must recheck ownership
        # through the retained cleanup lease and fence ONLY this transaction.
        finish, fenced = threading.Event(), threading.Event()
        self.addCleanup(finish.set)

        def make_client(controller, delay_and_lose=False):
            class Client:
                def __getattr__(self, method):
                    def call(**kwargs):
                        def remote():
                            if method == "forward_hot_reload_hold":
                                if delay_and_lose:
                                    finish.wait(5)
                                    controller.hold(**kwargs)
                                    raise TimeoutError("late hold reply lost")
                                return controller.hold(**kwargs)
                            if method == "forward_hot_reload_status":
                                return controller.status()
                            if method == "forward_hot_reload_fence":
                                try:
                                    controller.fence(
                                        RuntimeError(kwargs["reason"]),
                                        expected_transaction_id=kwargs.get(
                                            "expected_transaction_id"
                                        ),
                                    )
                                    return controller.status()
                                finally:
                                    if delay_and_lose:
                                        fenced.set()
                            raise AssertionError(f"unexpected {method}")

                        return SimpleNamespace(remote=remote)

                    return call

                def close(self):
                    pass

            return Client

        with tempfile.TemporaryDirectory() as tmpdir:
            p_file = Path(tmpdir) / "p.json"
            d_file = Path(tmpdir) / "d.json"
            p_file.write_text(json.dumps({"address": "ipc://fake-p", "hmac_key_hex": "00" * 32}))
            d_file.write_text(json.dumps({"address": "ipc://fake-d", "hmac_key_hex": "00" * 32}))
            with self.assertRaises(RuntimeError):
                with ExitStack() as stack:
                    p_ep = stack.enter_context(pd.rpc_endpoint(p_file, timeout_s=5))
                    d_ep = stack.enter_context(pd.rpc_endpoint(d_file, timeout_s=5))
                    p_ep._connect = make_client(self.workers[0].controller, delay_and_lose=False)
                    d_ep._connect = make_client(self.workers[1].controller, delay_and_lose=True)
                    pd.reload_pd({"prefill": p_ep, "decode": d_ep}, self.ingress, timeout_s=0.1)
            # Recovery saw decode READY and ExitStack closed; now decode's hold takes effect and loses reply.
            finish.set()
            self.assertTrue(fenced.wait(5))
            self.assertEqual(self.admission(), ["failed", "failed"])

        # Verify a late hold error on a worker owned by another transaction does NOT fence it.
        other_done = threading.Event()
        w_other = Worker()
        w_other.engine.kv_cache_transceiver = object()
        self.addCleanup(w_other.stop)
        w_other.controller.hold("other-tx")
        finish2 = threading.Event()
        self.addCleanup(finish2.set)

        def make_other_client():
            class Client:
                def __getattr__(self, method):
                    def call(**kwargs):
                        def remote():
                            if method == "forward_hot_reload_hold":
                                finish2.wait(5)
                                try:
                                    raise RuntimeError("already held by other-tx")
                                finally:
                                    other_done.set()
                            if method == "forward_hot_reload_status":
                                return w_other.controller.status()
                            if method == "forward_hot_reload_fence":
                                w_other.controller.fence(
                                    RuntimeError(kwargs["reason"]),
                                    expected_transaction_id=kwargs.get("expected_transaction_id"),
                                )
                                return w_other.controller.status()
                            raise AssertionError(f"unexpected {method}")

                        return SimpleNamespace(remote=remote)

                    return call

                def close(self):
                    pass

            return Client

        w_p = Worker()
        w_p.engine.kv_cache_transceiver = object()
        self.addCleanup(w_p.stop)
        with tempfile.TemporaryDirectory() as tmpdir:
            p_file = Path(tmpdir) / "p.json"
            d_file = Path(tmpdir) / "d.json"
            p_file.write_text(json.dumps({"address": "ipc://fake-p", "hmac_key_hex": "00" * 32}))
            d_file.write_text(json.dumps({"address": "ipc://fake-d", "hmac_key_hex": "00" * 32}))
            with self.assertRaises(RuntimeError):
                with ExitStack() as stack:
                    p_ep = stack.enter_context(pd.rpc_endpoint(p_file, timeout_s=5))
                    d_ep = stack.enter_context(pd.rpc_endpoint(d_file, timeout_s=5))
                    p_ep._connect = make_client(w_p.controller, delay_and_lose=False)
                    d_ep._connect = make_other_client()
                    pd.reload_pd({"prefill": p_ep, "decode": d_ep}, self.ingress, timeout_s=0.1)
            finish2.set()
            self.assertTrue(other_done.wait(5))
            time.sleep(0.05)
            self.assertEqual(w_other.queue.state, "parking")
            self.assertEqual(w_other.controller.status()["transaction_id"], "other-tx")

    def test_duplicate_endpoints_rejected_and_stale_fence_preserves_newer_transaction(self):
        # 1. Duplicate endpoint object or duplicate RPC address is rejected before quiesce().
        with self.assertRaisesRegex(ValueError, "distinct"):
            pd.reload_pd(
                {"prefill": self.endpoints["prefill"], "decode": self.endpoints["prefill"]},
                self.ingress,
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            conn = Path(tmpdir) / "same.json"
            conn.write_text(json.dumps({"address": "ipc://dup", "hmac_key_hex": "00" * 32}))
            ep1, ep2 = pd._RpcEndpoint(conn), pd._RpcEndpoint(conn)
            self.addCleanup(ep1.close)
            self.addCleanup(ep2.close)
            with self.assertRaisesRegex(ValueError, "same RPC address"):
                pd.reload_pd({"prefill": ep1, "decode": ep2}, self.ingress)
            # Invalid descriptors (bad hex, wrong key length, non-ipc, empty ipc) fail eagerly.
            for bad_payload, pat in (
                ({"address": "ipc://ok", "hmac_key_hex": "not-hex"}, "valid hex"),
                ({"address": "ipc://ok", "hmac_key_hex": "00"}, "32 bytes"),
                ({"address": "ipc://ok", "hmac_key_hex": "  "}, "non-empty"),
                ({"address": "ipc://", "hmac_key_hex": "00" * 32}, "ipc://"),
                ({"address": "tcp://localhost:5555", "hmac_key_hex": "00" * 32}, "ipc://"),
            ):
                bad = Path(tmpdir) / "bad.json"
                bad.write_text(json.dumps(bad_payload))
                with self.assertRaisesRegex(ValueError, pat):
                    pd._RpcEndpoint(bad)
        # 2. Atomic fence authority transfer across drain, hold, and post-release:
        #    A can fence between its own release publication and receipt if unsuperseded,
        #    but CANNOT fence while B drains, while B holds, or after B releases to READY.
        w_auth = Worker()
        w_auth.engine.kv_cache_transceiver = object()
        self.addCleanup(w_auth.stop)
        w_auth.controller.hold("tx-A")
        w_auth.controller.release("tx-A", "baseline")
        # Unsuperseded release receipt: tx-A can still fence if no successor claimed the gate.
        w_auth_unsup = Worker()
        w_auth_unsup.engine.kv_cache_transceiver = object()
        self.addCleanup(w_auth_unsup.stop)
        w_auth_unsup.controller.hold("tx-A")
        w_auth_unsup.controller.release("tx-A", "baseline")
        w_auth_unsup.controller.fence(
            RuntimeError("A lost release reply"), expected_transaction_id="tx-A"
        )
        self.assertEqual(w_auth_unsup.controller.status()["state"], "FAILED")

        # While tx-B is DRAINING, tx-A's delayed fence is rejected.
        b_draining = threading.Event()
        release_b = threading.Event()
        self.addCleanup(release_b.set)
        orig_enq = w_auth.queue.enqueue_control_request

        def hold_b_in_drain(**kw):
            b_draining.set()
            release_b.wait(2)
            return orig_enq(**kw)

        w_auth.queue.enqueue_control_request = hold_b_in_drain
        b_thread = threading.Thread(target=lambda: w_auth.controller.hold("tx-B"))
        b_thread.start()
        self.assertTrue(b_draining.wait(2))
        with self.assertRaisesRegex(RuntimeError, "Fence rejected"):
            w_auth.controller.fence(
                RuntimeError("stale A during B drain"), expected_transaction_id="tx-A"
            )
        release_b.set()
        b_thread.join(2)
        # While tx-B is HELD, tx-A's fence is rejected.
        with self.assertRaisesRegex(RuntimeError, "Fence rejected"):
            w_auth.controller.fence(
                RuntimeError("stale A during B hold"), expected_transaction_id="tx-A"
            )
        self.assertEqual(w_auth.controller.status()["transaction_id"], "tx-B")
        # After tx-B releases to READY, tx-A's fence is STILL rejected (tx-B superseded tx-A).
        w_auth.queue.enqueue_control_request = orig_enq
        w_auth.controller.release("tx-B", "baseline")
        with self.assertRaisesRegex(RuntimeError, "Fence rejected"):
            w_auth.controller.fence(
                RuntimeError("stale A after B release"), expected_transaction_id="tx-A"
            )
        self.assertEqual(w_auth.controller.status()["state"], "READY")

        # 3. Atomic claim + authority transfer: a stale scoped fence from tx-A fired from
        # inside begin_sleep_transition() while tx-C is claiming admission must wait on
        # _status_lock and then be rejected, leaving the worker HELD by tx-C.
        w_race = Worker()
        w_race.engine.kv_cache_transceiver = object()
        self.addCleanup(w_race.stop)
        w_race.controller.hold("tx-A")
        w_race.controller.release("tx-A", "baseline")
        stale_outcome: list[BaseException | str] = []
        stale_thread: list[threading.Thread] = []
        orig_begin = w_race.queue.begin_sleep_transition

        def racing_begin(tags):
            orig_begin(tags)

            def send_stale_fence():
                try:
                    w_race.controller.fence(
                        RuntimeError("stale A during C claim"),
                        expected_transaction_id="tx-A",
                    )
                    stale_outcome.append("accepted")
                except BaseException as exc:
                    stale_outcome.append(exc)

            th = threading.Thread(target=send_stale_fence, daemon=True)
            stale_thread.append(th)
            th.start()
            # With atomic locking, th blocks on _status_lock until hold("tx-C") transfers authority.
            th.join(0.05)

        w_race.queue.begin_sleep_transition = racing_begin
        res_c = w_race.controller.hold("tx-C")
        self.assertEqual(len(stale_thread), 1)
        stale_thread[0].join(2)
        self.assertFalse(stale_thread[0].is_alive())
        self.assertEqual(len(stale_outcome), 1)
        self.assertIsInstance(stale_outcome[0], RuntimeError)
        self.assertIn("Fence rejected", str(stale_outcome[0]))
        self.assertEqual(res_c["state"], "HELD")
        self.assertEqual(w_race.controller.status()["transaction_id"], "tx-C")
        self.assertEqual(w_race.queue.state, "parking")

    def test_unscoped_type_error_no_retry_unresolved_lock_wait_and_coordinator_group_name(self):
        # 1. TypeError inside a fence endpoint must NOT trigger an unscoped retry.
        fence_calls = []

        def broken_ep(method, **kwargs):
            if method == "forward_hot_reload_hold":
                return {"state": "HELD", "transaction_id": kwargs["operation_id"]}
            if method == "forward_hot_reload_install":
                raise RuntimeError("install failed")
            if method == "forward_hot_reload_fence":
                fence_calls.append(dict(kwargs))
                raise TypeError("internal endpoint TypeError")
            return {"state": "READY"}

        def ok_ep(method, **kwargs):
            if method == "forward_hot_reload_hold":
                return {"state": "HELD", "transaction_id": kwargs["operation_id"]}
            if method == "forward_hot_reload_install":
                raise RuntimeError("install failed")
            if method == "forward_hot_reload_fence":
                return {"state": "FAILED"}
            return {"state": "READY"}

        with self.assertRaises(RuntimeError) as ctx:
            pd.reload_pd({"coordinator": broken_ep, "decode": ok_ep}, self.ingress, timeout_s=0.5)
        self.assertEqual(len(fence_calls), 1)
        self.assertIn("expected_transaction_id", fence_calls[0])
        self.assertIn("coordinator", str(ctx.exception))
        self.assertIn("TypeError", str(ctx.exception))

        # 2. Hold still blocked behind _sleep_wakeup_lock when recovery reads READY:
        # recovery must report decode + transaction as unresolved, keep ingress closed,
        # and log both group and transaction if the late fence fails.
        unlock_hold, late_done = threading.Event(), threading.Event()
        self.addCleanup(unlock_hold.set)

        def delayed_lock_ep(method, **kwargs):
            if method == "forward_hot_reload_hold":
                unlock_hold.wait(2)
                return {"state": "HELD", "transaction_id": kwargs["operation_id"]}
            if method == "forward_hot_reload_status":
                return {"state": "READY", "transaction_id": None}
            if method == "forward_hot_reload_fence":
                try:
                    raise RuntimeError("late fence transport down")
                finally:
                    late_done.set()
            raise AssertionError(method)

        with self.assertLogs(pd.__name__, level="WARNING") as logs:
            with self.assertRaises(RuntimeError) as ctx2:
                pd.reload_pd(
                    {"prefill": self.endpoints["prefill"], "decode": delayed_lock_ep},
                    self.ingress,
                    operation_id="tx-unresolved-1",
                    timeout_s=0.1,
                )
            self.assertIn("unresolved holds=", str(ctx2.exception))
            self.assertIn("decode", str(ctx2.exception))
            self.assertIn("tx-unresolved-1", str(ctx2.exception))
            self.assertFalse(self.resumed)
            unlock_hold.set()
            self.assertTrue(late_done.wait(2))
            time.sleep(0.05)
        self.assertTrue(
            any("decode" in line and "tx-unresolved-1" in line for line in logs.output),
            logs.output,
        )
        self.assertFalse(self.resumed)

        # 3. A hold RPC that raises TimeoutError BEFORE the coordinator aborts must NOT be
        # classified as a definitive worker refusal: recovery must still inspect status and
        # list decode under unresolved holds when the worker holds only after status read.
        status_read = threading.Event()
        late_held = threading.Event()
        w_d = Worker()
        w_d.engine.kv_cache_transceiver = object()
        self.addCleanup(w_d.stop)
        w_p2 = Worker()
        w_p2.engine.kv_cache_transceiver = object()
        self.addCleanup(w_p2.stop)

        def _make_ep(w):
            def call(method, **kwargs):
                if method == "forward_hot_reload_hold":
                    return w.controller.hold(**kwargs)
                if method == "forward_hot_reload_status":
                    return w.controller.status()
                if method == "forward_hot_reload_fence":
                    w.controller.fence(
                        RuntimeError(kwargs["reason"]),
                        expected_transaction_id=kwargs.get("expected_transaction_id"),
                    )
                    return w.controller.status()
                raise AssertionError(method)

            return call

        def early_timeout_decode(method, **kwargs):
            if method == "forward_hot_reload_hold":

                def delayed_server_hold():
                    status_read.wait(2)
                    w_d.controller.hold(**kwargs)
                    late_held.set()

                threading.Thread(target=delayed_server_hold, daemon=True).start()
                raise TimeoutError("per-endpoint RPC timeout before coordinator abort")
            if method == "forward_hot_reload_status":
                st = w_d.controller.status()
                status_read.set()
                return st
            if method == "forward_hot_reload_fence":
                w_d.controller.fence(
                    RuntimeError(kwargs["reason"]),
                    expected_transaction_id=kwargs.get("expected_transaction_id"),
                )
                return w_d.controller.status()
            raise AssertionError(method)

        with self.assertRaises(RuntimeError) as ctx3:
            pd.reload_pd(
                {"prefill": _make_ep(w_p2), "decode": early_timeout_decode},
                self.ingress,
                operation_id="tx-early-timeout",
                timeout_s=1.0,
            )
        self.assertTrue(status_read.is_set())
        self.assertTrue(late_held.wait(2))
        self.assertIn("unresolved holds=", str(ctx3.exception))
        self.assertIn("decode", str(ctx3.exception))
        self.assertIn("tx-early-timeout", str(ctx3.exception))
        self.assertEqual(w_p2.queue.state, "failed")
        self.assertFalse(self.resumed)


if __name__ == "__main__":
    unittest.main()
