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
                controller.fence(RuntimeError(kwargs["reason"]))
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

        def reject_hold(method, **kwargs):
            try:
                return decode(method, **kwargs)
            finally:
                rejected.set()

        self.endpoints["decode"] = reject_hold
        # Prefill acknowledges only after decode's hold was rejected.
        self.wrap("prefill", "forward_hot_reload_hold", before=lambda: rejected.wait(2))
        self.reload()
        self.assertTrue(rejected.is_set())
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
            conn_file.write_text(json.dumps({"address": "ipc://fake", "hmac_key_hex": "00"}))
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
            payload = json.dumps({"address": "ipc://fake", "hmac_key_hex": "00"})
            p_file.write_text(payload)
            d_file.write_text(payload)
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
            payload = json.dumps({"address": "ipc://fake", "hmac_key_hex": "00"})
            p_file.write_text(payload)
            d_file.write_text(payload)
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


if __name__ == "__main__":
    unittest.main()
