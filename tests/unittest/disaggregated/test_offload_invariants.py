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
"""Behavior-focused barrier and fault-injection invariant tests for offloaded generation."""

import asyncio
import json
import pickle
import socket
import threading
import time
from collections import OrderedDict
from itertools import count
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
import zmq  # type: ignore[import-not-found]
from fastapi import HTTPException
from pydantic import BaseModel, Field, SecretStr

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.executor._direct_codec import (
    FRAME_DIRECT_ACK,
    FRAME_DIRECT_RESPONSES,
    _estimate_batch_bytes,
    decode_response_item,
    pack_direct_frame,
    unpack_direct_frame,
)
from tensorrt_llm.executor._offload_session import write_signed_manifest
from tensorrt_llm.executor.direct_postproc import DirectPostprocSender
from tensorrt_llm.executor.ipc import HmacVerificationError, ZeroMqQueue
from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
from tensorrt_llm.executor.utils import ErrorResponse, OffloadWorkerConfig, namespace_client_id
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi.disagg_utils import ServerRole, extract_disagg_cfg
from tensorrt_llm.llmapi.engine_client._offload_output import FrontendOutput, LauncherOutput
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.proxy import (
    GenerationExecutorFrontendProxy,
    GenerationExecutorProxy,
    OffloadNotReadyError,
    _DirectMetaGrantCoordinator,
    _RequestSender,
)
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve._offload_config import serialize_effective_llm_args
from tensorrt_llm.serve._offload_frontend import OffloadGenFrontendManager, _OffloadChildren
from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    DisaggregatedParams,
    DisaggScheduleStyle,
)
from tensorrt_llm.serve.router import (
    CoordinatorDelegatingRouter,
    LoadBalancingRouter,
    ServerPreparationPending,
)


def _wait_until(predicate, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"Condition timed out after {timeout_s}s")


@pytest.mark.cpu_only
def test_direct_metadata_reply_requires_authentication_and_rejects_imports() -> None:
    writer = object.__new__(_DirectMetaGrantCoordinator)
    writer._meta_hmac = b"test"
    reply = ("REJECT", 42, "busy")
    assert writer._parse_meta(writer._sign_meta(reply)) == reply

    frame = writer._sign_meta(("REJECT", 42, SimpleNamespace()))
    with pytest.raises(HmacVerificationError):
        writer._parse_meta(frame[:-1] + bytes([frame[-1] ^ 1]))
    with pytest.raises(ValueError, match="SimpleNamespace is not allowed"):
        writer._parse_meta(frame)


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", ["register", "gen_accepted", "gen_blocked", "gen_timeout"])
def test_cancel_or_timeout_settles_with_the_owner(phase):
    """Only GEN can cancel an accepted request. Otherwise PPW must release the grant."""
    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.RCVTIMEO, 3000)
    router.bind("tcp://127.0.0.1:*")
    endpoint = router.getsockopt_string(zmq.LAST_ENDPOINT)
    entered, release = threading.Event(), threading.Event()
    sent: list[bytes] = []

    def send_gen(data: bytes, timeout_ms=0) -> bool:
        if data == b"REQUEST":
            entered.set()
            assert release.wait(timeout=3)
            if phase != "gen_accepted":
                return False
        sent.append(data)
        return True

    req_q = SimpleNamespace(
        transfer_thread_ownership=lambda: None,
        close=lambda: None,
        setup_lazily=lambda: None,
        get_monitor_socket=lambda _: None,
        send_raw_noblock=send_gen,
        _prepare_data=lambda req: b"CANCEL" if isinstance(req, CancellingRequest) else b"OTHER",
    )
    result = SimpleNamespace(queue=Queue())
    proxy = SimpleNamespace(
        _fail_direct_request=lambda cid, res, reason: res.queue.put(
            ErrorResponse(cid, reason, cid)
        ),
        _set_fatal_error=lambda exc: pytest.fail(str(exc)),
    )
    coord = _DirectMetaGrantCoordinator(
        proxy,
        [endpoint, endpoint],
        b"test-key",
        req_q,
        frontend_id=1,
        close_timeout_s=0.5,
        grant_timeout_s=0.5 if phase == "gen_timeout" else 3.0,
    )
    reg = coord.sign_registration(("REG_FP_SYNC", 42))
    send = coord._send_dealer_noblock

    def send_meta(sock, data):
        send(sock, data)
        if data == reg and phase == "register":
            entered.set()
            assert release.wait(timeout=3)

    try:
        with patch.object(coord, "_send_dealer_noblock", send_meta):
            assert coord.submit_prepared_request(42, reg, b"REQUEST", result)
            peer, frame = router.recv_multipart()
            assert frame == reg
            router.send_multipart([peer, coord._sign_meta(("GRANT", 42))])
            assert entered.wait(timeout=3)
            if phase != "gen_timeout":
                assert coord.cancel_request(42)
            release.set()
            if phase == "gen_accepted":
                _wait_until(lambda: sent == [b"REQUEST", b"CANCEL"])
            else:
                peer, raw = router.recv_multipart()
                assert coord._parse_meta(raw) == ("DEREG_FP_SYNC", 42)
                if phase == "gen_timeout":
                    # Missing withdrawal confirmation pauses only its own lane.
                    _wait_until(lambda: coord.is_lane_degraded(42))
                    assert not coord.try_reserve_slot(44)
                    assert coord.try_reserve_slot(43)
                    coord.release_slot(43)
                    router.send_multipart([peer, coord._sign_meta(("GRANT", 42))])
                router.send_multipart([peer, coord._sign_meta(("DEREG_ACK", 42))])
                _wait_until(lambda: not coord.is_lane_degraded(42))
                terminal = result.queue.get(timeout=2)
                assert isinstance(terminal, ErrorResponse) and terminal.client_id == 42
                assert sent == []
    finally:
        release.set()
        try:
            coord.close()
        finally:
            router.close(0)
            ctx.term()


def _remote_frontend_proxy() -> Any:
    proxy: Any = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_remote_offload_frontend = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._offload_ready_lock = threading.Lock()
    proxy.rpc_client = Mock()
    proxy.rpc_client.get_offload_feedin_status.return_value.remote.return_value = {"ready": True}
    return proxy


@pytest.mark.cpu_only
def test_gen_reset_routes_pending_cancel_to_reconnected_peer(tmp_path):
    gen = ZeroMqQueue(("tcp://127.0.0.1:*", b"key"), is_server=True, socket_type=zmq.PULL)
    address = gen.address
    ingress = ZeroMqQueue(
        address, is_server=False, socket_type=zmq.PUSH, socket_options={zmq.IMMEDIATE: 1}
    )
    proxy = _remote_frontend_proxy()
    proxy._handle_remote_gen_disconnect = lambda: writer.cancel_request(7)
    proxy._set_fatal_error = lambda exc: pytest.fail(str(exc))
    proxy._uses_direct_meta_coordinator = True
    writer = proxy._direct_meta_coordinator = _DirectMetaGrantCoordinator(
        proxy, [f"ipc://{tmp_path}/meta.sock"], b"key", ingress, frontend_id=1
    )
    try:
        assert writer.send_control_frame(ingress._prepare_data("connected"))
        assert gen.get(timeout=3) == "connected"
        assert writer.try_reserve_slot(8)
        gen.close()
        _wait_until(lambda: writer.is_lane_degraded(8))
        # Drain the pending cancel before asserting the readiness samples.
        feedin_ready = proxy._probe_offload_readiness_once()
        cached_ready = proxy.check_offload_generation_ready()
        refreshed_ready = proxy.check_offload_generation_ready(force_refresh=True)
        gen = ZeroMqQueue(address, is_server=True, socket_type=zmq.PULL)
        cancel = gen.get(timeout=3)
        assert isinstance(cancel, CancellingRequest) and cancel.id == 7
        assert feedin_ready and not cached_ready and not refreshed_ready
        assert proxy.check_offload_generation_ready()
        assert not writer.submit_prepared_request(8, b"old", b"old", None, reserved_slot=True)
        writer.close_submissions()
        assert not proxy.check_offload_generation_ready()
    finally:
        try:
            writer.close()
            assert ingress.socket is None and ingress.context is None
        finally:
            ingress.close()
            gen.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.asyncio
async def test_gen_reset_reclaims_grant_after_local_push(started: bool) -> None:
    """A successful PUSH can lose the request or leave a partial PPW record."""

    class Proxy:
        _get_admission_lock = GenerationExecutorProxy._get_admission_lock
        _fail_results_once = GenerationExecutorProxy._fail_results_once
        _handle_remote_gen_disconnect = (
            GenerationExecutorFrontendProxy._handle_remote_gen_disconnect
        )

        def invalidate_offload_readiness_cache(self) -> None:
            pass

    cid = namespace_client_id(1, 7)
    result = SimpleNamespace(request_id=cid, queue=Queue())
    proxy: Any = Proxy()
    proxy._results = {cid: result}
    ppw: Any = object.__new__(PostprocWorker)
    ppw._records = {}
    ppw._direct_metadata = {}
    ppw._retired_frontend_epochs = set()
    ppw._direct_errored_cids = OrderedDict()
    ppw._direct_dereg_cids = OrderedDict()
    ppw._locally_finished_client_ids = OrderedDict()
    ppw._MAX_LOCALLY_FINISHED_CLIENT_IDS = 1
    ended = []
    ppw._post_processor_hook = SimpleNamespace(on_request_end=lambda rid, _: ended.append(rid))
    sent, meta = [], []
    ingress = SimpleNamespace(
        transfer_thread_ownership=lambda: None,
        close=lambda: None,
        _prepare_data=lambda req: req.id if isinstance(req, CancellingRequest) else None,
        send_raw_noblock=lambda frame, timeout_ms: sent.append(frame) or True,
    )
    # Drive the writer one step at a time without a live GEN peer.
    with patch.object(_DirectMetaGrantCoordinator, "_run", lambda self: self._ready.set()):
        writer = _DirectMetaGrantCoordinator(proxy, ["unused"], b"key", ingress, frontend_id=1)
    proxy._direct_meta_coordinator = writer
    dealer = SimpleNamespace(send=lambda frame, flags: meta.append(writer._parse_meta(frame)))
    with writer._rx, writer._tx:
        reg = ("REG_FP_SYNC", cid, None, None, None, True)
        assert writer.submit_request(cid, reg, b"request", result)
        writer._drive([dealer])
        grant = ppw._handle_direct_metadata(meta.pop(), False)
        assert grant == ("GRANT", cid)
        writer._reply(0, writer._sign_meta(grant))
        writer._drive([dealer])
        assert sent == [b"request"] and not writer._pending[0]
        if started:
            ppw._records[cid] = SimpleNamespace(id=cid)
            assert writer.cancel_request(cid)  # A queued GEN cancel must not mask withdrawal.
        writer._disconnected(None)
        writer._drive([dealer])
        error = result.queue.get_nowait()
        assert isinstance(error, ErrorResponse) and error.client_id == cid
        assert isinstance(error.error_msg, OffloadNotReadyError)
        assert error.error_msg.http_status == 503
        assert not proxy._results and sent == [b"request"]
        assert meta == [("DEREG_FP_SYNC", cid)]
        assert ppw._handle_direct_metadata(meta.pop(), False) == ("DEREG_ACK", cid)
        assert not ppw._direct_metadata and not ppw._records

        # Lose the first ACK. A stale grant must not resubmit the failed request.
        writer._disconnected(None)
        writer._reply(0, writer._sign_meta(grant))
        req = writer._pending[0][cid]
        writer._gen_disconnected = False
        writer._advance(0, dealer, req, req.deadline)
        assert writer.is_lane_degraded(cid)
        ack = ppw._handle_direct_metadata(meta.pop(), False)
        assert ack == ("DEREG_ACK", cid)
        assert ended == ([cid] if started else [])
        # Revocations must survive a reset larger than the local completion cache.
        ppw._handle_direct_metadata(("DEREG_FP_SYNC", cid + 2), False)
        assert ppw._handle_direct_metadata(reg, False)[0] == "REJECT"
        late = SimpleNamespace(client_id=cid, result=SimpleNamespace(is_final=True))
        batch = []
        await ppw._handle_direct_response(late, batch, None)
        assert not batch and not ppw._records
        writer._reply(0, writer._sign_meta(ack))
        assert not writer._pending[0] and result.queue.empty()
        assert not writer.is_lane_degraded(cid)
        assert writer.submit_request(cid + 1, (reg[0], cid + 1, *reg[2:]), b"next", None)
        writer._drive([dealer])
        grant = ppw._handle_direct_metadata(meta.pop(), False)
        assert grant == ("GRANT", cid + 1)
        writer._reply(0, writer._sign_meta(grant))
        writer._drive([dealer])
        assert sent == [b"request", cid, b"next"]
        writer.close()


@pytest.mark.cpu_only
def test_partial_sweep_retries_before_frontend_retirement(tmp_path: Path) -> None:
    dead = SimpleNamespace(poll=lambda: 1, pid=123, returncode=1)
    live = SimpleNamespace(poll=lambda: None)
    children = _OffloadChildren([dead, live], [], str(tmp_path), ["a", "b"], b"key", 3)
    marker = tmp_path / ".unsettled_frontend_1.json"
    marker.touch()
    with patch(
        "tensorrt_llm.serve._offload_frontend._sweep_dead_frontend_on_ppws", side_effect=[1, 2]
    ) as sweep:
        children.check()
        assert not children._retired and marker.exists()
        children.check()
        assert children._retired == {1} and not marker.exists()
        children.check()
        assert sweep.call_count == 2


def _submission_proxy() -> Any:
    proxy: Any = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy.doing_shutdown = False
    proxy._results = {}
    proxy._get_next_client_id = count(1).__next__
    proxy._start_dispatch_threads = lambda: None
    proxy._get_logprob_params = lambda _: None
    proxy._error_queue = Queue()
    proxy._serve_engine_wire_mode = "off"
    proxy.request_queue = Mock(_prepare_data=pickle.dumps)
    proxy._wire_decode_logged_handles = None
    return proxy


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch_requests", [True, False])
def test_offload_submission_failure_preserves_sender_capacity(batch_requests: bool) -> None:
    proxy = _submission_proxy()
    sender = proxy._request_sender = _RequestSender(
        proxy.request_queue,
        proxy._error_queue,
        batch_requests=batch_requests,
        max_pending=1,
        bounded_offload=True,
    )
    request: Any = GenerationRequest([1], SamplingParams(max_tokens=2))
    request.extra_payload = threading.Lock()
    with pytest.raises(TypeError):
        proxy.submit(request)
    assert not proxy._results and sender._reserved_submissions == 0

    def fail_result(*args, **kwargs) -> None:
        assert sender._reserved_submissions == 1
        raise RuntimeError("result creation failed")

    with (
        patch("tensorrt_llm.llmapi.engine_client.proxy.GenerationResult", side_effect=fail_result),
        pytest.raises(RuntimeError, match="result creation failed"),
    ):
        proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=2)))
    assert not proxy._results and sender._reserved_submissions == 0
    # The only slot must be available after the failed submission.
    with patch.object(sender, "_run", return_value=None):
        result = proxy.submit(GenerationRequest([1], SamplingParams(max_tokens=2)))
        sender.close()
    assert proxy._results == {result.request_id: result}
    assert sender._pending_submissions == 1 and sender._reserved_submissions == 0
    # The stubbed writer cannot deliver a terminal response.
    proxy._retire_postprocessed_result(result.request_id, result)


@pytest.mark.cpu_only
def test_offload_sender_bounds_distinct_cancellations() -> None:
    proxy = _submission_proxy()
    proxy.request_queue.send_raw_noblock.return_value = True
    sender = proxy._request_sender = _RequestSender(
        proxy.request_queue, proxy._error_queue, bounded_offload=True, cancel_reserve=2
    )
    result = SimpleNamespace(request_id=3, queue=Queue())
    proxy._results[3] = result
    try:
        # Keep the writer from draining the queue until all cancellations arrive.
        with sender._cond:
            proxy.abort_request(1)
            proxy.abort_request(2)
            proxy.abort_request(1)
            with pytest.raises(RuntimeError, match="request queue is saturated"):
                proxy.abort_request(3)
            proxy._fail_offload_launcher_waiters([3], "PPW disconnected")
            assert result.queue.get_nowait().should_abort
            assert len(sender._pending) == 2
            assert sender._pending_keys == {("cancel", 1), ("cancel", 2)}
    finally:
        sender.close(timeout=3)
    assert not sender.is_alive() and not sender._pending_keys and proxy._error_queue.empty()


@pytest.mark.cpu_only
def test_offloaded_frontend_rejects_profile_control_before_dispatch() -> None:
    proxy = Mock(spec=GenerationExecutorFrontendProxy)
    proxy._proto_admin_client = None
    proxy._is_remote_offload_frontend = True
    proxy.doing_shutdown = False
    proxy._submit_profile_control = GenerationExecutorProxy._submit_profile_control.__get__(proxy)
    proxy._profile_control_executor = Mock()
    for control in (GenerationExecutorProxy.start_profile, GenerationExecutorProxy.stop_profile):
        with pytest.raises(RuntimeError, match="Use the GEN launcher"):
            control(proxy)
    proxy._profile_control_executor.submit.assert_not_called()


@pytest.mark.cpu_only
def test_direct_registration_failure_is_service_unavailable() -> None:
    proxy = _submission_proxy()
    proxy._uses_direct_meta_coordinator = True
    coord = proxy._direct_meta_coordinator = Mock(is_closing_or_failed=False)
    coord.try_reserve_slot.return_value = True
    coord.submit_prepared_request.return_value = False
    with pytest.raises(ValueError, match="raw context logits"):
        proxy.submit(GenerationRequest([1], SamplingParams(return_context_logits=True)))
    coord.try_reserve_slot.assert_not_called()
    assert not proxy._results
    with pytest.raises(OffloadNotReadyError) as exc:
        proxy.submit(GenerationRequest([1], SamplingParams()))
    assert exc.value.http_status == 503
    coord.submit_prepared_request.assert_called_once()
    coord.release_slot.assert_called_once()
    assert not proxy._results

    result = SimpleNamespace(request_id=2, queue=Queue())
    proxy._results[2] = result
    proxy._fail_direct_request(2, result, "PostprocWorker registration capacity exhausted")
    error = result.queue.get_nowait()
    assert isinstance(error.error_msg, OffloadNotReadyError)
    assert error.error_msg.http_status == 503
    assert not proxy._results


@pytest.mark.cpu_only
@pytest.mark.parametrize("batch_requests", [False, True])
def test_remote_gen_reset_discards_failed_submissions(batch_requests: bool) -> None:
    proxy = _remote_frontend_proxy()
    # Request 1 may already be at GEN. Request 5 has a reservation but has not queued yet.
    results = [SimpleNamespace(request_id=i, queue=Queue()) for i in range(1, 6)]
    proxy._results = {r.request_id: r for r in results}
    attempts, sent, events = [], [], []
    connected = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED", zmq.EVENT_CONNECTED)
    reconnected = False
    allow_reconnect, cancel_sent = threading.Event(), threading.Event()

    def poll(timeout: int) -> None:
        nonlocal reconnected
        assert allow_reconnect.wait(3)
        events.append((connected, 0))
        reconnected = True

    def write(frame: bytes, timeout_ms: int) -> bool:
        payload = pickle.loads(frame)  # nosec B301 - local test data
        items = [pickle.loads(item) for item in payload] if batch_requests else [payload]
        attempts.append((reconnected, [item.id for item in items]))
        if len(attempts) == 1:
            events.append((zmq.EVENT_DISCONNECTED, 0))
            return False
        sent.extend(items)
        cancel_sent.set()
        return True

    monitor = SimpleNamespace(poll=poll, close=lambda linger: None)
    proxy.request_queue = SimpleNamespace(
        setup_lazily=lambda: None,
        get_monitor_socket=lambda mask: monitor,
        _prepare_data=pickle.dumps,
        send_raw_noblock=write,
        close=lambda: None,
    )
    errors: Queue = Queue()
    sender = proxy._request_sender = _RequestSender(
        proxy.request_queue,
        errors,
        bounded_offload=True,
        batch_requests=batch_requests,
        on_gen_disconnect=proxy._handle_remote_gen_disconnect,
    )

    def request(cid: int) -> GenerationRequest:
        return GenerationRequest(prompt_token_ids=[1], sampling_params=SamplingParams()).set_id(cid)

    with patch(
        "tensorrt_llm.llmapi.engine_client.proxy.poll_zmq_monitor_events",
        side_effect=lambda mon: [events.pop()] if events else [],
    ):
        try:
            with sender._cond:
                assert sender.try_reserve_submission()
                assert proxy._send_request(request(2))
                assert proxy._send_request(request(3))
                assert proxy._send_request(CancellingRequest(9))
                assert proxy._send_request(request(4))
            for result in results:
                error = result.queue.get(timeout=3)
                assert isinstance(error, ErrorResponse) and error.client_id == result.request_id
                assert isinstance(error.error_msg, OffloadNotReadyError)
                assert error.error_msg.http_status == 503
            assert not proxy._results
            assert proxy._send_request(request(5), reserved_submission=True)
            # The PPW readiness RPC can succeed while the GEN request socket is down.
            assert proxy._probe_offload_readiness_once()
            assert not proxy.check_offload_generation_ready(force_refresh=True)
            with pytest.raises(OffloadNotReadyError) as rejected:
                proxy.submit(GenerationRequest([1], SamplingParams()))
            assert rejected.value.http_status == 503
            assert not sender.try_reserve_submission()
            assert not sender.send(b"late", is_submission=True)
            assert not proxy._results and not sender._pending_submissions
            allow_reconnect.set()
            assert cancel_sent.wait(3)
            assert proxy.check_offload_generation_ready()
            proxy._results[6] = SimpleNamespace(request_id=6, queue=Queue())
            assert proxy._send_request(request(6))
        finally:
            allow_reconnect.set()
            sender.close(timeout=3)
            proxy._results.clear()
    assert not sender.is_alive() and errors.empty()
    assert not sender._pending_keys
    assert sender._pending_submissions == sender._reserved_submissions == 0
    assert attempts[0] == (False, [2, 3] if batch_requests else [2])
    assert [r.id for r in sent if isinstance(r, GenerationRequest)] == [6]
    assert all(ready for ready, _ in attempts[1:])
    assert [r.id for r in sent if isinstance(r, CancellingRequest)] == [9, 1, 2, 3, 4, 5]
    assert all(result.queue.empty() for result in results)


@pytest.mark.cpu_only
def test_remote_attached_shutdown_stops_idle_dispatcher_without_eof() -> None:
    proxy: Any = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_remote_offload_frontend = True
    proxy._results = {}
    proxy._error_queue = Queue()
    proxy.dispatch_result_thread = None
    proxy.garbage_collection_gen0_threshold = None
    waiting = threading.Event()
    inbox: Queue = Queue()
    closed = []

    def receive(timeout: float | None = None) -> object:
        waiting.set()
        return inbox.get(timeout=timeout)

    proxy.result_queue = SimpleNamespace(
        get=receive, close=lambda: closed.append(not proxy.dispatch_result_thread.is_alive())
    )
    proxy._start_dispatch_threads()
    thread = proxy.dispatch_result_thread
    try:
        assert waiting.wait(3)
        proxy.shutdown()
        assert not thread.is_alive() and closed == [True]
        assert proxy._error_queue.empty()
    finally:
        inbox.put(None)
        thread.join(timeout=3)


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_offload_feedin_tcp_disconnect_and_reconnect_restores_readiness() -> None:
    """Only a working PAIR pipe can become ready or acknowledge a final batch."""
    from tensorrt_llm.executor._offload_session import OffloadFeedinAuth
    from tensorrt_llm.executor.base_worker import AwaitResponseHelper

    worker: Any = object.__new__(GenerationExecutorWorker)
    worker.shutdown = lambda: None
    worker._offload_feedin_lock = threading.Lock()
    worker._offload_session_identity = {"session_nonce": "tcp-reconn"}
    worker._offload_feedin_epoch = 1
    worker.publisher_failure = None
    worker.engine = SimpleNamespace()
    failed: list[Exception] = []
    retired: list[int] = []
    worker._offload_session_fatal_callback = failed.append
    worker._pop_result = retired.append
    helper = worker._await_response_helper = object.__new__(AwaitResponseHelper)
    helper.worker = worker
    auth = OffloadFeedinAuth(b"test-hmac")
    auth.allow_epoch(1)
    feed = ZeroMqQueue(
        ("tcp://127.0.0.1:*", b"test-hmac"), is_server=True, socket_setup=auth.configure
    )
    worker.postproc_queues = [SimpleNamespace(queue=feed)]
    worker.start_offload_feedin_monitor(worker.postproc_queues)
    monitor = worker._offload_feedin_monitors[0]

    def ready() -> bool:
        return worker.get_offload_feedin_status("tcp-reconn")["ready"]

    ppw = PostprocWorker(
        feed.address,
        [],
        tokenizer_dir=None,
        record_creator=PostprocWorker.default_record_creator,
        coordinator_managed=True,
        feedin_epoch=1,
    )
    pipe = ppw._pull_pipe
    assert pipe is not None

    async def wait_for_probe() -> None:
        # POLLOUT can still refer to the old pipe. Keep polling GEN until PPW receives a probe.
        while True:
            worker._poll_offload_feedin()
            assert not ready() and not failed
            if await pipe.socket.poll(10, zmq.POLLIN):
                return

    async def confirm(stale_token: bytes | None = None) -> None:
        await asyncio.wait_for(wait_for_probe(), 3)
        if stale_token is not None:
            await pipe.socket.send(stale_token, flags=zmq.NOBLOCK)
            assert feed.socket.poll(3000)
            worker._poll_offload_feedin()
            assert not ready() and not failed
        assert await asyncio.wait_for(ppw._receive_feedin(pipe, probe=True), 3) is None
        assert feed.socket.poll(3000)
        worker._poll_offload_feedin()
        assert ready()

    def disconnect(fd: int) -> None:
        # Keep the same PAIR socket and let libzmq reconnect automatically.
        with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as peer:
            peer.shutdown(socket.SHUT_RDWR)
        assert monitor.poll(3000)
        worker._poll_offload_feedin()
        assert not ready() and not failed

    try:
        # Keep an unauthenticated connection open across the valid handshake.
        host, port = feed.address[0].removeprefix("tcp://").split(":")
        with socket.create_connection((host, int(port)), timeout=3):
            assert monitor.poll(3000)
            worker._poll_offload_feedin()
            unrelated = worker._offload_feedin_peer_fds[0].copy()
            await ppw._connect_and_confirm_feedin(timeout_s=3)
            # Lose a probe before its echo. The unrelated TCP peer keeps the peer set nonempty.
            await asyncio.wait_for(wait_for_probe(), 3)
            epoch, stale_token, batch = await asyncio.wait_for(pipe.get_async(), 3)
            assert epoch == 1 and batch is None
            (fd,) = worker._offload_feedin_peer_fds[0] - unrelated
            disconnect(fd)
            await confirm(stale_token)
            helper._flush_postproc_batches([[1]], [[1]])
        assert monitor.poll(3000)
        worker._poll_offload_feedin()
        assert ready() and not retired and not failed
        assert await asyncio.wait_for(ppw._receive_feedin(pipe), 3) == [1]
        assert feed.socket.poll(3000)
        worker._poll_offload_feedin()
        assert retired == [1]

        disconnect(worker._offload_feedin_owner_fds[0])
        await confirm()
        helper._flush_postproc_batches([[2]], [[2]])
        assert await asyncio.wait_for(ppw._receive_feedin(pipe), 3) == [2]
        assert feed.socket.poll(3000)
        worker._poll_offload_feedin()
        assert retired == [1, 2]

        # GEN accepts the final locally. Disconnect before PPW reads it.
        helper._flush_postproc_batches([[3]], [[3]])
        # A missing disconnect event must not leave GEN waiting indefinitely.
        with patch("tensorrt_llm.executor.worker.time") as clock:
            clock.monotonic.return_value = float("inf")
            with pytest.raises(TimeoutError, match="feed-in ACK timed out"):
                worker._poll_offload_feedin()
        ppw._close_legacy_pull_pipe()
        assert monitor.poll(3000)
        assert worker.await_response_task() is False
        assert not ready() and retired == [1, 2]
        assert failed == [worker.engine._event_loop_error]
        assert "feed-in disconnected" in str(failed[0])
    finally:
        ppw._close_legacy_pull_pipe()
        worker.stop_offload_feedin_monitor()
        feed.close()


def _launcher_proxy() -> Any:
    proxy: Any = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    proxy._serve_engine_wire_mode = "off"
    proxy._wire_decode_logged_handles = None
    proxy._offload_cfg = object()
    proxy._offload_num_ppw = 2
    proxy._offload_ppw_last_seen = {}
    proxy._offload_ppw_catchup_deadlines = {}
    proxy._offload_ppw_frames = 0
    proxy._offload_ppw_old_pipes = 0
    proxy._offload_ppw_sequences = {}
    proxy._offload_result_disconnect_at = None
    proxy._offload_partial_disconnect_grace_s = 1.5
    proxy._results = {}
    proxy._send_request = lambda _req: True
    return proxy


@pytest.mark.cpu_only
def test_launcher_dispatches_heartbeats_before_attach_without_local_requests() -> None:
    proxy = _launcher_proxy()
    proxy._num_frontends = 2
    proxy._offload_attach = {"offnode": True}
    proxy._start_dispatch_threads = Mock()
    assert proxy.multi_frontend_attach_info() == {"offnode": True}
    proxy._start_dispatch_threads.assert_called_once_with()


@pytest.mark.cpu_only
def test_launcher_resumes_reading_queued_heartbeats_before_expiring_a_lane() -> None:
    proxy = _launcher_proxy()
    proxy._offload_result_monitor = object()
    proxy._offload_result_had_peer = True
    proxy._offload_result_peer_fds = {10, 11}
    proxy._offload_result_disconnect_at = 1.0
    proxy._offload_last_disc_check = 2.2
    proxy.result_queue = Mock()
    proxy.result_queue.queue.socket.poll.return_value = True
    proxy._results = {7: SimpleNamespace(request_id=7, queue=Queue())}
    with (
        patch("tensorrt_llm.llmapi.engine_client.proxy.poll_zmq_monitor_events", return_value=[]),
        patch("tensorrt_llm.llmapi.engine_client.proxy.time") as clock,
    ):
        clock.monotonic.return_value = 2.0
        proxy._record_offload_ppw_output(LauncherOutput(1, "one", 0, []))
        # The last check was less than one grace period ago but the
        # next heartbeat on lane 1 has already been delayed by more.
        clock.monotonic.return_value = 3.6
        proxy._record_offload_ppw_output(LauncherOutput(0, "zero", 0, []))
        proxy._check_offload_launcher_disconnects()
        assert 7 in proxy._results
        # The heartbeat arrives while idle. A later pause must get a
        # fresh catch-up interval independent of the first one.
        del proxy._results[7]
        proxy._record_offload_ppw_output(LauncherOutput(1, "one", 1, []))
        proxy._check_offload_launcher_disconnects()
        proxy._results[9] = SimpleNamespace(request_id=9, queue=Queue())
        clock.monotonic.return_value = 5.5
        proxy._record_offload_ppw_output(LauncherOutput(0, "zero", 1, []))
        proxy._check_offload_launcher_disconnects()
        assert 9 in proxy._results

        # A second pause after a single read cannot exhaust a two-lane round.
        clock.monotonic.return_value = 7.3
        proxy._record_offload_ppw_output(LauncherOutput(0, "zero", 2, []))
        proxy._check_offload_launcher_disconnects()
        assert 9 in proxy._results

        # Unrelated traffic cannot keep a truly silent lane alive indefinitely.
        clock.monotonic.return_value = 7.4
        proxy._record_offload_ppw_output(LauncherOutput(0, "zero", 3, []))
        proxy._check_offload_launcher_disconnects()
        assert not proxy._results


@pytest.mark.cpu_only
@pytest.mark.parametrize("reconnect_after", [0, 1])
def test_launcher_drains_disconnected_pipes_before_expiring_a_healthy_lane(
    reconnect_after: int,
) -> None:
    proxy = _launcher_proxy()
    proxy._offload_num_ppw = 3
    proxy._offload_result_monitor = object()
    proxy._offload_result_had_peer = True
    proxy._offload_result_peer_fds = {10, 11, 12}
    proxy._offload_result_disconnect_at = 1.0
    proxy.result_queue = Mock()
    proxy.result_queue.queue.socket.poll.return_value = True
    proxy._results[11] = SimpleNamespace(request_id=11, queue=Queue())
    with (
        patch("tensorrt_llm.llmapi.engine_client.proxy.poll_zmq_monitor_events") as events,
        patch("tensorrt_llm.llmapi.engine_client.proxy.time") as clock,
    ):
        clock.monotonic.return_value = 3.0
        reconnect = [
            (zmq.EVENT_DISCONNECTED, 10),
            (zmq.EVENT_DISCONNECTED, 11),
            (zmq.EVENT_ACCEPTED, 13),
            (zmq.EVENT_ACCEPTED, 14),
        ]
        for index, lane in enumerate((0, 1, 0, 1, 2)):
            events.return_value = reconnect if index == reconnect_after else []
            seq = proxy._offload_ppw_sequences.get(lane, ("", 0))[1]
            proxy._record_offload_ppw_output(LauncherOutput(lane, str(lane), seq, []))
            proxy._check_offload_launcher_disconnects()
            assert 11 in proxy._results
        proxy.result_queue.queue.socket.poll.return_value = False
        proxy._check_offload_launcher_disconnects()
        assert proxy._offload_ppw_old_pipes == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("idle", [False, True])
def test_partial_ppw_result_disconnect_fails_dead_lane_and_preserves_healthy_lane(
    idle: bool,
) -> None:
    proxy = _launcher_proxy()
    proxy._offload_result_monitor = object()
    proxy._offload_result_had_peer = True
    proxy._offload_result_peer_fds = {10, 11}
    healthy = SimpleNamespace(request_id=12, queue=Queue())
    dead = SimpleNamespace(request_id=13, queue=Queue())
    if not idle:
        proxy._results.update({12: healthy, 13: dead})

    with (
        patch("tensorrt_llm.llmapi.engine_client.proxy.poll_zmq_monitor_events") as events,
        patch("tensorrt_llm.llmapi.engine_client.proxy.time") as clock,
    ):
        clock.monotonic.return_value = 1.0
        events.return_value = [(zmq.EVENT_DISCONNECTED, 10)]
        proxy._check_offload_launcher_disconnects()
        if idle:
            # An already queued heartbeat arrives before the new submission.
            proxy._record_offload_ppw_output(LauncherOutput(1, "dead", 0, []))
            proxy._results.update({12: healthy, 13: dead})
        assert set(proxy._results) == {12, 13}

        events.return_value = []
        clock.monotonic.return_value = 3.0
        proxy._record_offload_ppw_output(LauncherOutput(0, "healthy", 0, []))
        proxy._check_offload_launcher_disconnects()
        # A second submission must also fail while the lane stays silent.
        proxy._results[15] = later = SimpleNamespace(request_id=15, queue=Queue())
        proxy._check_offload_launcher_disconnects()

    assert proxy._results == {12: healthy} and healthy.queue.empty()
    for waiter in (dead, later):
        err = waiter.queue.get_nowait()
        assert isinstance(err, ErrorResponse) and err.client_id == waiter.request_id
        assert isinstance(err.error_msg, OffloadNotReadyError) and err.error_msg.http_status == 503
        assert waiter.queue.empty()


@pytest.mark.cpu_only
@pytest.mark.parametrize("lost_final", [False, True])
def test_launcher_output_gap_precedes_final_or_heartbeat(lost_final: bool) -> None:
    """A missing batch must fail its lane before dispatch publishes a later final."""
    proxy = _launcher_proxy()
    receiver = ZeroMqQueue(("tcp://127.0.0.1:*", b"key"), is_server=True, socket_type=zmq.PULL)
    proxy.result_queue = receiver
    sender = ZeroMqQueue(receiver.address, is_server=False, socket_type=zmq.PUSH)
    output = FrontendOutput(sender, 0, lambda: pytest.fail("stopped"), launcher_source=(1, "ppw"))
    affected, sibling = Queue(), Queue()
    proxy._results = {
        7: SimpleNamespace(request_id=7, queue=affected),
        8: SimpleNamespace(request_id=8, queue=sibling),
    }

    def dispatch() -> None:
        assert receiver.socket.poll(3000)
        assert proxy.dispatch_result_task()

    try:
        if not lost_final:
            output.send([PostprocWorker.Output(7, "first", False)])
            dispatch()
            assert affected.get_nowait().res == "first"
        output.send([PostprocWorker.Output(7, "missing", lost_final)])
        # Remove exactly one authenticated message before the dispatcher reads it.
        missing = receiver.get(timeout=3)
        assert isinstance(missing, LauncherOutput)
        assert missing.sequence == (0 if lost_final else 1)
        sender.socket.disconnect(sender.address_endpoint)
        sender.socket.connect(sender.address_endpoint)
        output.send([] if lost_final else [PostprocWorker.Output(7, "final", True)])
        dispatch()
        err = affected.get_nowait()
        assert isinstance(err, ErrorResponse) and err.client_id == 7
        assert isinstance(err.error_msg, OffloadNotReadyError) and err.error_msg.http_status == 503
        assert "sequence gap" in str(err.error_msg)
        assert set(proxy._results) == {8} and sibling.empty()

        recovered = Queue()
        proxy._results[9] = SimpleNamespace(request_id=9, queue=recovered)
        output.send([ErrorResponse(7, "late sweep", 7), PostprocWorker.Output(9, "new", True)])
        dispatch()
        assert affected.empty() and recovered.get_nowait().res == "new"
        sender.put(LauncherOutput(0, "other", 0, [PostprocWorker.Output(8, "ok", True)]))
        dispatch()
        assert sibling.get_nowait().res == "ok" and not proxy._results
    finally:
        sender.close()
        receiver.close()


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_launcher_heartbeat_cannot_overtake_buffered_output() -> None:
    pipe = SimpleNamespace(_prepare_data=pickle.dumps)
    output = FrontendOutput(pipe, 0, lambda: pytest.fail("stopped"), launcher_source=(0, "ppw"))
    sent = []
    with patch.object(output, "_try_send", return_value=False):
        output.send([1])
        output.send([])
    with patch.object(
        output, "_try_send", side_effect=lambda raw: sent.append(pickle.loads(raw)) or True
    ):
        await output.finish(1)
        output.send([])
    assert sent == [LauncherOutput(0, "ppw", 0, [1]), LauncherOutput(0, "ppw", 1, [])]


@pytest.mark.cpu_only
@pytest.mark.parametrize("acknowledge", [True, False])
def test_terminal_delivery_requires_ppw_ack(tmp_path, acknowledge):
    """DirectPostprocSender must not retire a final client_id until PPW sends FRAME_DIRECT_ACK."""
    auth, nonce = b"ack-auth", "ack-nonce"
    hmac_key = b"\x22" * 32
    ctx = zmq.Context()
    r1 = ctx.socket(zmq.ROUTER)
    r1.setsockopt(zmq.LINGER, 0)
    r1.bind("tcp://127.0.0.1:*")
    ep1 = r1.getsockopt_string(zmq.LAST_ENDPOINT)

    mf = tmp_path / ".offnode_ppw_direct.json"
    write_signed_manifest(
        str(mf),
        {"ppw_direct_addrs": [ep1], "num_ppw": 1},
        auth_key=auth,
        session_nonce=nonce,
        purpose="manifest:direct_ppw",
    )
    ocfg = OffloadWorkerConfig(
        str(tmp_path / "ep.json"),
        str(mf),
        "127.0.0.1",
        nonce,
        auth,
        hmac_key,
        [hmac_key],
    )
    retired: list[int] = []
    sender = DirectPostprocSender(
        ocfg, rank=0, wait_timeout_s=0.5, send_timeout_ms=500, on_retire_client_ids=retired.extend
    )
    try:
        cid1 = namespace_client_id(1, 101)
        # Keep the serialized result above the minimum batch charge of 64 bytes.
        tokens = list(range(4, 12))
        request = LlmRequest(
            request_id=101,
            client_id=cid1,
            input_tokens=[1, 2],
            max_new_tokens=len(tokens),
            sampling_config=tllm.SamplingConfig(),
            is_streaming=True,
        )
        for token in tokens:
            request.add_new_tokens([token])
        request.state = LlmRequestState.GENERATION_COMPLETE
        response = request.create_response()
        assert response is not None and isinstance(response.result._result, bytes)
        batch = [(101, response)]
        assert _estimate_batch_bytes(batch) == len(response.result._result)
        sender.send_responses(batch)
        assert r1.poll(timeout=2000)
        _id1, raw1 = r1.recv_multipart()
        ftype1, body1 = unpack_direct_frame(raw1, hmac_key)
        assert ftype1 == FRAME_DIRECT_RESPONSES and len(body1) == 1
        rid, received = decode_response_item(body1[0])
        assert rid == 101 and received.client_id == cid1
        assert received.result.is_final
        native = received.result.get_result()
        assert native.is_final and native.output_token_ids == [tokens]
        assert retired == []
        if acknowledge:
            r1.send_multipart([_id1, pack_direct_frame(FRAME_DIRECT_ACK, [cid1, cid1], hmac_key)])
            _wait_until(lambda: retired == [cid1])
            assert sender.close() is None
        else:
            _wait_until(lambda: sender.error is not None)
            assert "ACK timed out" in str(sender.close())
            assert retired == []
    finally:
        sender.close()
        r1.close()
        ctx.term()


@pytest.mark.cpu_only
def test_standalone_manifest_strips_nested_watermark_key_and_secrets():
    """Manifest serialization must strip watermark_config and any nested secret keys or SecretStr."""

    class _NestedCfg(BaseModel):
        public_name: str = "ok"
        label: SecretStr = Field(default=SecretStr("super-secret"))
        hidden_field: str = Field(default="repr-hidden", repr=False)
        description: str = Field(
            default="telemetry-hidden", json_schema_extra={"telemetry": {"exclude": True}}
        )
        signing_key: str = "never-serialize"

    sanitized = serialize_effective_llm_args(
        {
            "model": "/models/test",
            "watermark_config": {"key": 1234567, "delta": 2.0},
            "internal_request_auth_key": "top-secret-auth",
            "custom_nested": _NestedCfg(),
            "extra_dict": {"nested": {"api_token": "tok-999", "keep": 42}},
        }
    )
    assert sanitized == {
        "model": "/models/test",
        "custom_nested": {"public_name": "ok"},
        "extra_dict": {"nested": {"keep": 42}},
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("offload", [False, True])
def test_offload_rpc_overrides_pair_only_for_shared_workers(monkeypatch, offload: bool) -> None:
    from tensorrt_llm.executor.rpc import RPCClient
    from tensorrt_llm.executor.rpc.rpc_common import get_unique_ipc_addr
    from tensorrt_llm.executor.rpc_worker_mixin import RpcWorkerMixin

    monkeypatch.setenv("TLLM_LLMAPI_ZMQ_PAIR", "1")
    worker = SimpleNamespace(
        rank=0,
        num_workers=1,
        hmac_key=b"rpc-test",
        rpc_addr=get_unique_ipc_addr(),
        _offload_force_router_rpc=offload,
        echo=lambda value: value,
    )
    RpcWorkerMixin.start_rpc_server(worker)
    try:
        with RPCClient(worker.rpc_addr, hmac_key=worker.hmac_key, force_router=offload) as first:
            if not offload:
                assert worker.rpc_server._client_socket.socket_type == zmq.PAIR
                assert first._client_socket.socket_type == zmq.PAIR
                assert first.echo(1).remote(timeout=2) == 1
                return
            with RPCClient(worker.rpc_addr, hmac_key=worker.hmac_key, force_router=True) as second:
                assert first.echo(1).remote(timeout=2) == 1
                assert second.echo(2).remote(timeout=2) == 2
    finally:
        worker.rpc_server.shutdown()


def _image_request() -> ChatCompletionRequest:
    image = {"type": "image_url", "image_url": {"url": "https://example.com/test.png"}}
    return ChatCompletionRequest(model="test", messages=[{"role": "user", "content": [image]}])


@pytest.fixture
def offload_service(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    service = OpenAIDisaggregatedService.__new__(OpenAIDisaggregatedService)
    service._config = SimpleNamespace(
        offload_generation_frontend=True, conditional_disagg_config={}
    )
    service._schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
    service._strip_gen_message_history = False
    service._subagent_affinity_scope = "both"
    service._tokids_ctxbytes = False
    service._output_length_priority = None
    service._coordinator = SimpleNamespace(get_disagg_request_id=AsyncMock(return_value=1))
    service._check_conditional_disagg = AsyncMock(
        side_effect=AssertionError("unexpected GEN prefill")
    )
    service._ctx_router = SimpleNamespace(get_next_server=AsyncMock(return_value=("ctx", {})))
    service._gen_router = SimpleNamespace(get_next_server=AsyncMock(return_value=("gen", {})))
    service._ctx_client = SimpleNamespace(send_request=AsyncMock())
    service._gen_client = SimpleNamespace(send_request=AsyncMock())
    return service


@pytest.mark.cpu_only
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", ["gen-only", "bounded_replay", "prompt_embeds", "mRoPE", "block reuse"]
)
async def test_offload_rejects_nonportable_prefill(
    offload_service, monkeypatch, policy: str
) -> None:
    service = offload_service
    request = _image_request()
    if policy == "gen-only":
        monkeypatch.setenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", "1")
    elif policy == "bounded_replay":
        service._config.bounded_replay_on_generation = True
    elif policy == "prompt_embeds":
        request = CompletionRequest(model="test", prompt_embeds="AAAAAA==")
    elif policy == "mRoPE":
        service._ctx_router._server_info = {"ctx": {"use_mrope": True}}
    else:
        service._gen_router._server_info = {"gen": {"kv_cache_enable_block_reuse": True}}

    with pytest.raises(HTTPException) as exc:
        await service._send_disagg_request_ctx_first_impl(request, None, None)
    assert exc.value.status_code == 400 and policy in exc.value.detail
    service._coordinator.get_disagg_request_id.assert_not_awaited()


@pytest.mark.cpu_only
@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [True, False])
async def test_offload_fleet_image_admission(offload_service, reuse: bool, tmp_path: Path) -> None:
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(role=ServerRole.GENERATION))
        generator = server.generator
        generator._disaggregated_params = {}
        generator._startup_metrics = {}
        generator._executor.get_kv_cache_capacity = Mock(return_value={})
        generator.args.kv_cache_config = (
            KvCacheConfig(enable_block_reuse=False) if reuse else KvCacheConfig()
        )
        configured = json.loads((await server.get_server_info()).body)
        assert configured["kv_cache_enable_block_reuse"] is (not reuse)
        with patch.object(generator._executor, "_offload_block_reuse", reuse, create=True):
            info = json.loads((await server.get_server_info()).body)
        assert info["kv_cache_enable_block_reuse"] is reuse

    service = offload_service
    local = LoadBalancingRouter(ServerRole.GENERATION, [])
    router = CoordinatorDelegatingRouter("http://localhost", local, "generation")
    service._gen_router = router
    await router.sync_servers(["gen:8002"])
    service._coordinator.get_disagg_request_id.side_effect = StopAsyncIteration

    async def admit() -> None:
        await service._send_disagg_request_ctx_first_impl(_image_request(), None, None)

    with patch.object(
        local,
        "_fetch_server_info",
        side_effect=[RuntimeError(), info],
    ) as fetch:
        with pytest.raises(ServerPreparationPending):
            await admit()
        service._coordinator.get_disagg_request_id.assert_not_awaited()
        if reuse:
            with pytest.raises(HTTPException, match="block reuse") as exc:
                await admit()
            assert exc.value.status_code == 400
            service._coordinator.get_disagg_request_id.assert_not_awaited()
        else:
            with pytest.raises(StopAsyncIteration):
                await admit()
            service._coordinator.get_disagg_request_id.assert_awaited_once()
        assert fetch.await_count == 2
    service._ctx_client.send_request.assert_not_awaited()


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_offload_gen_first_rejects_media_only(offload_service) -> None:
    service = offload_service
    with pytest.raises(HTTPException, match="generation_first") as exc:
        await service._send_disagg_request_gen_first(_image_request())
    assert exc.value.status_code == 400
    service._coordinator.get_disagg_request_id.assert_not_awaited()

    service._ctx_router.get_next_server.side_effect = StopAsyncIteration
    with pytest.raises(StopAsyncIteration):
        await service._send_disagg_request_gen_first(CompletionRequest(model="test", prompt="text"))
    service._ctx_router.get_next_server.assert_awaited_once()


class _LocalCtxParams(DisaggregatedParams):
    """The test CTX client returns handles in memory. The HTTP schema rejects these fields."""

    multimodal_embedding_handles: list[dict] | None = None
    mrope_position_ids_handle: dict | None = None
    mrope_position_deltas_handle: dict | None = None


@pytest.mark.cpu_only
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish, handoff, tokens, expected",
    [
        ("length", {}, {}, "authoritative"),
        ("length", {}, {"prompt_token_ids": [1]}, "gen"),
        ("length", {}, {"prompt_token_ids_b64": "AQAAAA=="}, "gen"),
        ("stop", {"remote_tail_start": 0}, {}, "authoritative"),
        ("stop", {}, {}, "ctx"),
        *[
            pytest.param(
                "length", {field: value}, {"prompt_token_ids": [1]}, "node-local", id=field
            )
            for field, value in (
                ("multimodal_embedding_handles", [{"tensor_size": [1, 16]}]),
                ("mrope_position_ids_handle", {"tensor_size": [3, 1, 3]}),
                ("mrope_position_deltas_handle", {"tensor_size": [1, 1]}),
            )
        ],
    ],
)
async def test_offload_image_ctx_handoff(
    offload_service, finish, handoff, tokens, expected
) -> None:
    service = offload_service
    service._gen_router._server_info = {"gen": {"kv_cache_enable_block_reuse": False}}
    params_type = _LocalCtxParams if expected == "node-local" else DisaggregatedParams
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": "ok"},
        "finish_reason": finish,
        "disaggregated_params": params_type(
            request_type="context_only",
            ctx_request_id=2,
            disagg_request_id=1,
            **handoff,
        ),
    }
    ctx = ChatCompletionResponse(model="test", choices=[choice], usage={}, **tokens)
    service._ctx_client.send_request.return_value = ctx
    run = service._send_disagg_request_ctx_first_impl(_image_request(), None, None)
    if expected in ("authoritative", "node-local"):
        with pytest.raises(HTTPException, match=expected) as exc:
            await run
        assert exc.value.status_code == 400
    elif expected == "ctx":
        assert await run is ctx
    else:
        assert await run is service._gen_client.send_request.return_value
        service._gen_client.send_request.assert_awaited_once()
        forwarded = service._gen_client.send_request.await_args.args[0]
        assert forwarded.prompt_token_ids == tokens.get("prompt_token_ids")
        assert forwarded.prompt_token_ids_b64 == tokens.get("prompt_token_ids_b64")
    service._check_conditional_disagg.assert_not_awaited()
    service._ctx_client.send_request.assert_awaited_once()
    if expected != "gen":
        service._gen_client.send_request.assert_not_awaited()


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_ctx_first_offload_disabled_skips_raw_media_scan(offload_service):
    offload_service._config.offload_generation_frontend = False
    offload_service._coordinator.get_disagg_request_id.side_effect = StopAsyncIteration
    with (
        patch("tensorrt_llm.serve.openai_disagg_service._request_has_raw_media") as scan,
        pytest.raises(StopAsyncIteration),
    ):
        await offload_service._send_disagg_request_ctx_first_impl(_image_request(), None, None)
    scan.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("supervised", [False, True])
def test_tcp_attach_without_offload_uses_existing_request_key(supervised):
    """Custom TCP endpoints alone do not select the remote offload protocol."""
    key = b"test-key"
    info = {
        "mode": "supervised" if supervised else "classic",
        "lane_id": 1,
        "rcvhwm": 2,
        "sndhwm": 2,
        "bounded_send_timeout_ms": 500,
        "request_addr": "tcp://127.0.0.1:19999",
        "result_addrs": ["ipc:///tmp/unused0", "ipc:///tmp/unused1"],
        "hmac_key": key.hex(),
    }
    with patch(
        "tensorrt_llm.llmapi.engine_client.proxy.IpcQueue",
        side_effect=RuntimeError("reached request queue"),
    ) as queue:
        with pytest.raises(RuntimeError, match="reached request queue"):
            GenerationExecutorFrontendProxy(info, frontend_id=1)
    assert queue.call_args.args[0] == (info["request_addr"], key)


@pytest.mark.cpu_only
def test_offload_adp_rejects_proxy_batch_requests_early(monkeypatch, tmp_path):
    """TRTLLM_PROXY_BATCH_REQUESTS=1 must be rejected at config, manager, and proxy attach boundaries."""
    monkeypatch.setenv("TRTLLM_PROXY_BATCH_REQUESTS", "1")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
    with pytest.raises(ValueError, match="TRTLLM_PROXY_BATCH_REQUESTS=1"):
        extract_disagg_cfg(
            hostname="127.0.0.1",
            port=8000,
            internal_request_auth_key="test-key",
            offload_generation_frontend=True,
            generation_servers={
                "num_instances": 1,
                "urls": ["10.0.0.2:8003"],
                "num_serve_frontends": 2,
                "num_postprocess_workers": 1,
                "enable_attention_dp": True,
            },
        )

    with pytest.raises(ValueError, match="TRTLLM_PROXY_BATCH_REQUESTS=1"):
        GenerationExecutorFrontendProxy(
            {
                "mode": "classic",
                "offnode": True,
                "request_addr": "tcp://127.0.0.1:19999",
                "ppw_meta_addrs": ["ipc:///tmp/fake_meta.sock"],
                "hmac_key": (b"\x11" * 32).hex(),
                "rpc_addr": "tcp://127.0.0.1:19998",
                "rpc_hmac_key": (b"\x22" * 32).hex(),
                "result_addrs": ["ipc:///tmp/fake_res0.sock", "ipc:///tmp/fake_res1.sock"],
            },
            frontend_id=1,
            postproc_worker_config=None,
        )

    manager = OffloadGenFrontendManager(
        str(tmp_path / "attach.json"), local_port=18677, auth_key="test-key"
    )
    manifest = {
        "trust_remote_code": False,
        "input_processor_runs_without_gpu": True,
        "num_frontends": 2,
        "attach_info": {"direct_postproc_active": True, "ppw_feedin_addrs": ["unused"]},
    }
    with (
        patch.object(manager, "acquire_ownership"),
        patch.object(manager, "_wait_for_live_manifest", return_value=(manifest, "session", 1)),
        patch(
            "tensorrt_llm.serve._offload_frontend.resolve_frontend_launch", return_value=({}, None)
        ),
        patch.object(manager, "_spawn_group") as spawn,
    ):
        manager._run()
    assert isinstance(manager.startup_error, ValueError)
    assert "TRTLLM_PROXY_BATCH_REQUESTS=1" in str(manager.startup_error)
    spawn.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_stalled_output_isolated_before_stream_can_resume(tmp_path):
    """Overflow cannot splice a successful final onto a truncated stream."""
    pipe = SimpleNamespace(
        address_endpoint=f"ipc://{tmp_path}/result_1.sock", _prepare_data=pickle.dumps
    )
    sent = []
    slow = FrontendOutput(pipe, 1, lambda: pytest.fail("sibling stopped"), capacity=1)
    fast = FrontendOutput(pipe, 2, lambda: pytest.fail("sibling stopped"))
    with (
        patch.object(slow, "_try_send", return_value=False),
        patch.object(
            fast,
            "_try_send",
            side_effect=lambda frame: sent.append(pickle.loads(frame)) or True,
        ),
    ):
        slow.send([1])
        fast.send([2])
        slow.send([3])
        await slow.finish(1)
    with patch.object(slow, "_try_send") as resumed:
        slow.send([4])
        resumed.assert_not_called()
    assert sent == [[2]]
    assert (tmp_path / ".unsettled_frontend_1.json").is_file()
    assert not (tmp_path / ".unsettled_frontend_2.json").exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["ray", "rpc"])
def test_offload_rejects_resolved_non_ipc_executor(monkeypatch, mode):
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    args = Mock(spec=TorchLlmArgs)
    args.orchestrator_type = mode
    with pytest.raises(ValueError, match=f"does not support orchestrator_type='{mode}'"):
        GenerationExecutor.create(
            world_size=1, llm_args=args, offload_frontend_config={"dir": "unused"}
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["grpc", "classic", "supervised"])
def test_offload_launcher_cannot_attach_to_an_existing_engine(monkeypatch, mode):
    from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor

    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    settings = {}
    if mode == "grpc":
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:1234")
    elif mode == "classic":
        monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", '{"mode":"classic"}')
    else:
        settings["_supervised_attach_info"] = {"mode": "supervised"}
    with pytest.raises(ValueError, match="Offload launch requires a local generation engine"):
        GenerationExecutor.create(offload_frontend_config={"dir": "unused"}, **settings)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["packed_postproc", "TRTLLM_SHM_POSTPROC_RELAY"])
def test_offload_launcher_rejects_local_postprocessing_modes(monkeypatch, mode):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
    args = Mock(spec=TorchLlmArgs)
    args.executor_runtime_config = SimpleNamespace(packed_postproc=mode == "packed_postproc")
    args.env_overrides = {
        "TRTLLM_SHM_POSTPROC_RELAY": "1" if mode == "TRTLLM_SHM_POSTPROC_RELAY" else "0"
    }
    with pytest.raises(ValueError, match=f"{mode} requires local postprocessing"):
        GenerationExecutorProxy({"llm_args": args}, offload_frontend_config={"dir": "unused"})


@pytest.mark.cpu_only
def test_postproc_processor_respects_tokenizer_ownership():
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocProcessor

    with patch("tensorrt_llm.llmapi.engine_client.postproc_worker.load_hf_tokenizer") as load:
        tokenizer = load.return_value
        frontend = PostprocProcessor(
            "unused", PostprocWorker.default_record_creator, tokenizer=tokenizer
        )
        assert frontend._tokenizer is tokenizer
        load.assert_not_called()
        PostprocProcessor(
            "offloaded", PostprocWorker.default_record_creator, trust_remote_code=False
        )
        load.assert_called_once_with("offloaded", trust_remote_code=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.asyncio
async def test_offload_metrics_use_only_the_gen_clock(calibrated):
    from tensorrt_llm.serve.openai_server import OpenAIServer

    server = SimpleNamespace(
        _collect_perf_metrics=True,
        _is_offload_attached_frontend=True,
        _remote_gen_clock_calibrated=calibrated,
        _remote_gen_clock=object(),
        metrics_collector=None,
    )
    res = SimpleNamespace(finished=True)
    req = SimpleNamespace(state=SimpleNamespace(server_first_token_time=1, perf_metrics_records=[]))
    with patch("tensorrt_llm.serve.openai_server.build_request_metrics_record") as record:
        await OpenAIServer._extract_metrics(server, res, req)
        record.assert_called_once_with(
            res,
            req,
            adjusted_clock=server._remote_gen_clock if calibrated else None,
            omit_uncalibrated_engine_times=not calibrated,
        )
        assert req.state.perf_metrics_records == [record.return_value]


@pytest.mark.cpu_only
@pytest.mark.asyncio
async def test_reconnect_during_feedin_confirmation_preserves_first_batch() -> None:
    """The echo can be lost before GEN publishes readiness through RPC."""
    started = threading.Event()
    confirmed = threading.Event()
    messages: asyncio.Queue = asyncio.Queue()
    echoed = []

    def confirm():
        started.set()
        assert confirmed.wait(3)

    async def poll(timeout, flags):
        assert flags == zmq.POLLIN
        assert await asyncio.to_thread(started.wait, 2)
        return not messages.empty()

    async def send(token, flags):
        echoed.append(token)
        if token == b"batch":
            confirmed.set()

    ppw: Any = object.__new__(PostprocWorker)
    ppw._on_feedin_ready = confirm
    ppw._feedin_ready_fired = False
    ppw._coordinator_managed = True
    ppw._feedin_epoch = 7
    ppw._to_stop = asyncio.Event()
    ppw._push_pipes = []
    ppw._pull_pipe = pipe = SimpleNamespace(
        _setup_done=True, get_async=messages.get, socket=SimpleNamespace(poll=poll, send=send)
    )
    messages.put_nowait((7, b"lost", None))
    messages.put_nowait((7, b"new", None))
    messages.put_nowait((7, b"batch", [1]))
    await ppw._connect_and_confirm_feedin()
    assert ppw._feedin_ready_fired and echoed == [b"lost", b"new", b"batch"]
    messages.put_nowait((7, b"next", [2]))
    assert await asyncio.wait_for(ppw._receive_feedin(pipe), 2) == [1]
    assert await asyncio.wait_for(ppw._receive_feedin(pipe), 2) == [2]
    assert echoed[-1] == b"next"
