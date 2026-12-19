# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only tests for classic-path multi-frontend serving.

Multi-frontend serving (num_serve_frontends) on the classic IPC
executor path. Covers client-id namespacing, worker-side response-lane routing, and the
attached-frontend proxy lifecycle over real ipc:// sockets.
"""

import gc
import os
import pickle
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest

from tensorrt_llm.executor.utils import (
    FRONTEND_COUNTER_MASK,
    MAX_NUM_FRONTENDS,
    bucket_responses_by_frontend,
    frontend_lane_index,
    get_frontend_id,
    namespace_client_id,
)

pytestmark = pytest.mark.cpu_only


class TestClientIdNamespacing:
    def test_frontend_zero_keeps_legacy_ids(self):
        for client_id in (1, 42, FRONTEND_COUNTER_MASK):
            assert namespace_client_id(0, client_id) == client_id

    def test_roundtrip(self):
        for frontend_id in (0, 1, 7, MAX_NUM_FRONTENDS - 1):
            for counter in (1, 12345, FRONTEND_COUNTER_MASK):
                client_id = namespace_client_id(frontend_id, counter)
                assert get_frontend_id(client_id) == frontend_id
                assert client_id & FRONTEND_COUNTER_MASK == counter
                # Bit 63 stays clear: ids remain positive as signed int64.
                assert 0 < client_id < (1 << 63)

    def test_knob_cap_matches_encoding(self):
        from tensorrt_llm.llmapi.llm_args import BaseLlmArgs

        meta = BaseLlmArgs.model_fields["num_serve_frontends"].metadata
        assert any(getattr(m, "le", None) == MAX_NUM_FRONTENDS for m in meta)

    def test_counter_wraparound_stays_in_namespace(self):
        # A counter overflowing its field must not leak into the frontend bits.
        client_id = namespace_client_id(3, FRONTEND_COUNTER_MASK + 5)
        assert get_frontend_id(client_id) == 3
        assert client_id & FRONTEND_COUNTER_MASK == 4

    def test_non_int_client_id_routes_to_launcher(self):
        assert get_frontend_id(None) == 0

    def test_lane_index_clamps_to_launcher(self):
        assert frontend_lane_index(namespace_client_id(2, 7), 3) == 2
        assert frontend_lane_index(namespace_client_id(7, 1), 2) == 0
        assert frontend_lane_index(None, 4) == 0


def _response(client_id):
    return SimpleNamespace(client_id=client_id)


class TestClassicResponseBucketing:
    """The classic IPC path routes batches with bucket_responses_by_frontend."""

    def test_buckets_by_namespace(self):
        responses = [
            _response(namespace_client_id(0, 1)),
            _response(namespace_client_id(1, 1)),
            _response(namespace_client_id(1, 2)),
            _response(namespace_client_id(2, 1)),
        ]
        buckets = bucket_responses_by_frontend(responses, 3)
        assert [len(b) for b in buckets] == [1, 2, 1]
        assert all(get_frontend_id(r.client_id) == 1 for r in buckets[1])

    def test_none_client_id_routes_to_launcher(self):
        # ADP dummy responses carry client_id=None: they must land in the
        # launcher's lane (which silently discards them), not raise.
        buckets = bucket_responses_by_frontend([_response(None)], 4)
        assert len(buckets[0]) == 1
        assert all(not b for b in buckets[1:])

    def test_out_of_range_frontend_routes_to_launcher(self):
        buckets = bucket_responses_by_frontend([_response(namespace_client_id(7, 1))], 2)
        assert len(buckets[0]) == 1 and not buckets[1]


class _LaneStub:
    def __init__(self):
        self.items = []

    def put(self, obj):
        self.items.append(obj)


class TestClassicSendRspLaneRouting:
    """_send_rsp selects the origin frontend's lane on the non-postproc path."""

    @staticmethod
    def _fake_worker(num_lanes):
        pops = []
        return SimpleNamespace(
            result_queue=None,
            postproc_queues=None,
            frontend_result_queues=[_LaneStub() for _ in range(num_lanes)],
            _pop_result=pops.append,
        ), pops

    def test_error_response_routes_to_origin_lane(self):
        from tensorrt_llm.executor.base_worker import _send_rsp
        from tensorrt_llm.executor.utils import ErrorResponse

        worker, pops = self._fake_worker(3)
        client_id = namespace_client_id(2, 7)
        _send_rsp(worker, ErrorResponse(client_id, "boom", 1))
        assert [len(q.items) for q in worker.frontend_result_queues] == [0, 0, 1]
        assert pops == [client_id]

    def test_none_client_id_routes_to_launcher_lane(self):
        from tensorrt_llm.executor.base_worker import _send_rsp
        from tensorrt_llm.executor.utils import ErrorResponse

        worker, _ = self._fake_worker(2)
        _send_rsp(worker, ErrorResponse(None, "adp dummy", 1))
        assert len(worker.frontend_result_queues[0].items) == 1
        assert not worker.frontend_result_queues[1].items

    def test_rsp_batch_defers_lane_selection(self):
        from tensorrt_llm.executor.base_worker import _send_rsp
        from tensorrt_llm.executor.utils import ErrorResponse

        worker, _ = self._fake_worker(2)
        rsp_batch = []
        _send_rsp(worker, ErrorResponse(namespace_client_id(1, 3), "x", 1), rsp_batch=rsp_batch)
        assert len(rsp_batch) == 1
        assert all(not q.items for q in worker.frontend_result_queues)


class TestClassicFrontendProxyEndToEnd:
    """GenerationExecutorFrontendProxy against a fake rank0 worker.

    Real ipc:// sockets: namespaced submit, cancel-on-shutdown, and --
    critically -- that an attached frontend NEVER emits the None
    engine-shutdown sentinel.
    """

    @staticmethod
    def _make_proxy_and_fake_worker(
        tmpdir,
        frontend_id=1,
        num_frontends=2,
        *,
        serve_engine_wire_enabled: bool = False,
        serve_engine_wire_strict: bool = False,
    ):
        import zmq

        from tensorrt_llm.executor.ipc import IpcQueue
        from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy

        hmac_key = os.urandom(32)
        request_addr = f"ipc://{os.path.join(tmpdir, 'request.sock')}"
        result_addrs = [
            f"ipc://{os.path.join(tmpdir, f'result_{i}.sock')}" for i in range(num_frontends)
        ]
        # The fake rank0 worker binds the request ingress (PULL), exactly
        # like worker_main does in multi-frontend mode.
        worker_ingress = IpcQueue(
            (request_addr, hmac_key),
            is_server=True,
            socket_type=zmq.PULL,
            name="fake_worker_request_queue",
            serve_engine_wire_enabled=serve_engine_wire_enabled,
            serve_engine_wire_strict=serve_engine_wire_strict,
        )
        proxy = GenerationExecutorFrontendProxy(
            {
                "mode": "classic",
                "request_addr": request_addr,
                "result_addrs": result_addrs,
                "hmac_key": hmac_key.hex(),
            },
            frontend_id=frontend_id,
        )
        return proxy, worker_ingress, hmac_key, result_addrs

    @staticmethod
    def _stop_dispatch_thread(
        proxy, result_addrs, hmac_key, *, serve_engine_wire_strict: bool = False
    ):
        """End the dispatch thread the way the worker does at engine teardown.

        The worker fans a per-lane None sentinel to every frontend (see
        notify_proxy_threads_to_quit). Frontend shutdown deliberately leaves
        the thread to process teardown, which the threadleak checker would
        report as a leak.
        """
        import zmq

        from tensorrt_llm.executor.ipc import FusedIpcQueue

        worker_lane = FusedIpcQueue(
            (result_addrs[proxy._frontend_id], hmac_key),
            is_server=False,
            fuse_message=False,
            socket_type=zmq.PUSH,
            name="fake_worker_shutdown_lane",
            serve_engine_wire_enabled=serve_engine_wire_strict,
            serve_engine_wire_strict=serve_engine_wire_strict,
        )
        try:
            if serve_engine_wire_strict:
                from tensorrt_llm.executor.zmq_wire.worker_bridge import send_shutdown_sentinel

                send_shutdown_sentinel(worker_lane, sub_tag=proxy._frontend_id, strict=True)
            else:
                worker_lane.put(None)
            proxy.dispatch_result_thread.join(timeout=10)
            assert not proxy.dispatch_result_thread.is_alive()
        finally:
            worker_lane.close()

    def test_submit_namespaces_and_shutdown_never_sends_sentinel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The fake worker speaks pickle; keep the proxy on the pickle path too.
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")

        from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
        from tensorrt_llm.sampling_params import SamplingParams

        with tempfile.TemporaryDirectory() as tmpdir:
            proxy, worker_ingress, hmac_key, result_addrs = self._make_proxy_and_fake_worker(tmpdir)

            # Attributes read by OpenAIServer at init must exist (a missing
            # _resource_governor_queue crashed all siblings in the first e2e).
            assert proxy.resource_governor_queue is None

            result = proxy.submit(GenerationRequest([1, 2, 3], SamplingParams()))
            assert get_frontend_id(result.request_id) == 1
            assert worker_ingress.poll(5)
            received = worker_ingress.get()
            assert isinstance(received, GenerationRequest)
            assert received.id == result.request_id

            # Frontend shutdown aborts its in-flight requests (cancel) but
            # must NOT emit the None engine-shutdown sentinel.
            proxy.shutdown()
            assert worker_ingress.poll(5)
            cancel = worker_ingress.get()
            assert isinstance(cancel, CancellingRequest)
            assert cancel.id == result.request_id
            assert not worker_ingress.poll(1), (
                "an attached frontend must never send the engine-shutdown sentinel"
            )
            self._stop_dispatch_thread(proxy, result_addrs, hmac_key)

    @staticmethod
    def _drain_ingress_requests(
        worker_ingress, expected: int, *, timeout: float = 5.0
    ) -> list[object]:
        items: list[object] = []
        deadline = time.monotonic() + timeout
        while len(items) < expected:
            remaining = deadline - time.monotonic()
            assert remaining > 0 and worker_ingress.poll(remaining), (
                f"timed out waiting for {expected} ingress messages; got {len(items)}"
            )
            msg = worker_ingress.get()
            if isinstance(msg, list):
                items.extend(pickle.loads(payload) for payload in msg)  # nosec B301
            else:
                items.append(msg)
        return items

    @pytest.mark.parametrize("batch_requests", ["0", "1"])
    def test_check_health_and_submit_reflect_fatal_error(
        self, monkeypatch: pytest.MonkeyPatch, batch_requests: str
    ) -> None:
        # The fake worker speaks pickle; keep the proxy on the pickle path too.
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
        monkeypatch.setenv("TRTLLM_PROXY_BATCH_REQUESTS", batch_requests)

        from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
        from tensorrt_llm.executor.utils import EngineDeadError
        from tensorrt_llm.sampling_params import SamplingParams

        with tempfile.TemporaryDirectory() as tmpdir:
            proxy, worker_ingress, hmac_key, result_addrs = self._make_proxy_and_fake_worker(tmpdir)
            try:
                # Regression: this state lives in GenerationExecutorProxy.__init__,
                # which an attached frontend deliberately skips, so it must be
                # initialized explicitly (a missing _engine_dead broke the first
                # submit(); a missing _worker_process_monitor broke /health).
                assert proxy.check_health()
                assert proxy.model_world_size == 1

                res1 = proxy.submit(GenerationRequest([1, 2], SamplingParams()))
                res2 = proxy.submit(GenerationRequest([3, 4], SamplingParams()))
                submitted = self._drain_ingress_requests(worker_ingress, 2)
                submitted_ids: list[int] = []
                for req in submitted:
                    assert isinstance(req, GenerationRequest)
                    assert req.id is not None
                    submitted_ids.append(req.id)
                assert submitted_ids == [res1.request_id, res2.request_id]

                proxy._set_fatal_error(RuntimeError("frontend dispatcher failed"))
                assert not proxy.check_health()
                with pytest.raises(EngineDeadError):
                    proxy.submit(GenerationRequest([1], SamplingParams()))

                # A local fatal error does not confirm shared engine death.
                # Shutdown still sends one cancel for each in-flight request.
                proxy.shutdown()
                cancels = self._drain_ingress_requests(worker_ingress, 2)
                cancel_ids: list[int] = []
                for msg in cancels:
                    assert isinstance(msg, CancellingRequest)
                    cancel_ids.append(msg.id)
                assert sorted(cancel_ids) == sorted([res1.request_id, res2.request_id])
                assert not worker_ingress.poll(0.5), (
                    "an attached frontend must never send the engine-shutdown sentinel"
                )
            finally:
                try:
                    proxy.shutdown()
                finally:
                    try:
                        if (
                            proxy.dispatch_result_thread is not None
                            and proxy.dispatch_result_thread.is_alive()
                        ):
                            self._stop_dispatch_thread(proxy, result_addrs, hmac_key)
                    finally:
                        try:
                            if proxy.result_queue is not None and (
                                proxy.dispatch_result_thread is None
                                or not proxy.dispatch_result_thread.is_alive()
                            ):
                                proxy.result_queue.close()
                        finally:
                            worker_ingress.close()

    def test_dispatch_routes_own_lane_responses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The fake worker speaks pickle; keep the proxy on the pickle path too.
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")

        import zmq

        from tensorrt_llm.executor.ipc import FusedIpcQueue
        from tensorrt_llm.executor.request import GenerationRequest
        from tensorrt_llm.executor.utils import ErrorResponse
        from tensorrt_llm.sampling_params import SamplingParams

        with tempfile.TemporaryDirectory() as tmpdir:
            proxy, _, hmac_key, result_addrs = self._make_proxy_and_fake_worker(tmpdir)
            result = proxy.submit(GenerationRequest([1, 2, 3], SamplingParams()))
            client_id = result.request_id
            assert client_id in proxy._results

            # The fake worker pushes an ErrorResponse down this frontend's
            # result lane; the dispatcher must deliver it and retire the
            # request.
            worker_lane = FusedIpcQueue(
                (result_addrs[1], hmac_key),
                is_server=False,
                fuse_message=False,
                socket_type=zmq.PUSH,
                name="fake_worker_result_lane",
            )
            worker_lane.put(ErrorResponse(client_id, "boom", 1))
            deadline = time.time() + 5
            while client_id in proxy._results and time.time() < deadline:
                time.sleep(0.01)
            assert client_id not in proxy._results

            self._stop_dispatch_thread(proxy, result_addrs, hmac_key)

    @pytest.mark.parametrize("batch_requests", ["0", "1"])
    def test_strict_wire_submit_result_cancel_and_no_sentinel(
        self, monkeypatch: pytest.MonkeyPatch, batch_requests: str
    ) -> None:
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
        monkeypatch.setenv("TRTLLM_PROXY_BATCH_REQUESTS", batch_requests)

        import zmq

        from tensorrt_llm.executor.ipc import FusedIpcQueue, RawServeEngineFrame
        from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
        from tensorrt_llm.executor.zmq_wire.codec import (
            ZmqFinishReason,
            ZmqStepResponse,
            ZmqStepResult,
            encode_step_responses_bytes,
        )
        from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
        from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
        from tensorrt_llm.sampling_params import SamplingParams

        with tempfile.TemporaryDirectory() as tmpdir:
            proxy, worker_ingress, hmac_key, result_addrs = self._make_proxy_and_fake_worker(
                tmpdir,
                serve_engine_wire_enabled=True,
                serve_engine_wire_strict=True,
            )
            worker_lane = FusedIpcQueue(
                (result_addrs[1], hmac_key),
                is_server=False,
                fuse_message=False,
                socket_type=zmq.PUSH,
                name="fake_worker_strict_result_lane",
                serve_engine_wire_enabled=True,
                serve_engine_wire_strict=True,
            )
            try:
                # 1. Submit first request -> fake worker decodes RawServeEngineFrame.
                res1 = proxy.submit(GenerationRequest([10, 20, 30], SamplingParams()))
                assert get_frontend_id(res1.request_id) == 1
                assert res1.request_id in proxy._results

                assert worker_ingress.poll(5)
                frame1 = worker_ingress.get()
                assert isinstance(frame1, RawServeEngineFrame)
                decoded1 = worker_decode_raw_frame(frame1.data, hmac_key, strict=True)
                assert len(decoded1) == 1
                assert isinstance(decoded1[0], GenerationRequest)
                assert decoded1[0].id == res1.request_id
                assert list(decoded1[0].prompt_token_ids) == [10, 20, 30]

                # 2. Send a signed ServerMessage response on lane 1 -> dispatcher retires res1.
                step_rsp = ZmqStepResponse(
                    client_id=res1.request_id,
                    request_id=res1.request_id,
                    result=ZmqStepResult(
                        output_token_ids=[[42, 43]],
                        finish_reasons=[ZmqFinishReason.LENGTH],
                        is_final=True,
                        is_request_done=True,
                    ),
                )
                smsg_bytes = encode_step_responses_bytes([step_rsp], frame_seq=1)
                raw_rsp = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 1, smsg_bytes, hmac_key)
                worker_lane.queue.send_raw(raw_rsp)

                deadline = time.time() + 5
                while res1.request_id in proxy._results and time.time() < deadline:
                    time.sleep(0.01)
                assert res1.request_id not in proxy._results
                final_out = res1.result(timeout=5)
                assert final_out.outputs[0].token_ids == [42, 43]

                # 3. Submit second request, then shutdown attached frontend -> cancel frame is sent
                # and NO SHUTDOWN_SENTINEL (None) is emitted.
                res2 = proxy.submit(GenerationRequest([4, 5], SamplingParams()))
                assert get_frontend_id(res2.request_id) == 1
                assert worker_ingress.poll(5)
                frame2 = worker_ingress.get()
                assert isinstance(frame2, RawServeEngineFrame)
                decoded2 = worker_decode_raw_frame(frame2.data, hmac_key, strict=True)
                assert len(decoded2) == 1
                assert isinstance(decoded2[0], GenerationRequest)
                assert decoded2[0].id == res2.request_id

                proxy.shutdown()
                assert worker_ingress.poll(5)
                cancel_frame = worker_ingress.get()
                assert isinstance(cancel_frame, RawServeEngineFrame)
                decoded_cancel = worker_decode_raw_frame(cancel_frame.data, hmac_key, strict=True)
                assert len(decoded_cancel) == 1
                assert isinstance(decoded_cancel[0], CancellingRequest)
                assert decoded_cancel[0].id == res2.request_id
                assert not worker_ingress.poll(1), (
                    "an attached frontend must never send the engine-shutdown sentinel"
                )
            finally:
                try:
                    if (
                        proxy.dispatch_result_thread is not None
                        and proxy.dispatch_result_thread.is_alive()
                    ):
                        self._stop_dispatch_thread(
                            proxy, result_addrs, hmac_key, serve_engine_wire_strict=True
                        )
                finally:
                    try:
                        worker_lane.close()
                    finally:
                        worker_ingress.close()

    def test_strict_wire_postproc_init_failure_has_no_unraisable_gc_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

        from tensorrt_llm.executor.utils import PostprocWorkerConfig
        from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy

        unraisables: list[object] = []
        orig_hook = sys.unraisablehook

        def _capture_unraisable(unraisable: object) -> None:
            unraisables.append(unraisable)

        sys.unraisablehook = _capture_unraisable
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                attach_info = {
                    "mode": "classic",
                    "request_addr": f"ipc://{os.path.join(tmpdir, 'request.sock')}",
                    "result_addrs": [
                        f"ipc://{os.path.join(tmpdir, 'result_0.sock')}",
                        f"ipc://{os.path.join(tmpdir, 'result_1.sock')}",
                    ],
                    "hmac_key": os.urandom(32).hex(),
                }
                # Strict mode supports frontend postprocessing directly; verify both
                # clean startup/shutdown and control-negotiation init failure leave no
                # unraisable GC exceptions.
                proxy = GenerationExecutorFrontendProxy(
                    attach_info,
                    frontend_id=1,
                    postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                )
                proxy.shutdown()
                del proxy

                from tensorrt_llm.llmapi.engine_client.zmq_wire import StrictProtoWireError

                attach_info["control_addr"] = f"ipc://{os.path.join(tmpdir, 'control.sock')}"
                attach_info["rpc_hmac_key"] = attach_info["hmac_key"]
                monkeypatch.setattr(
                    GenerationExecutorFrontendProxy,
                    "_connect_control",
                    lambda self, addr, key: (_ for _ in ()).throw(
                        StrictProtoWireError("negotiation failed")
                    ),
                )
                with pytest.raises(StrictProtoWireError, match="negotiation failed"):
                    GenerationExecutorFrontendProxy(
                        attach_info,
                        frontend_id=1,
                        postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                    )
            gc.collect()
        finally:
            sys.unraisablehook = orig_hook

        assert unraisables == [], f"Unexpected unraisable GC exceptions: {unraisables!r}"
