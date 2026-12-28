# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for request batching between the proxy and the rank-0 worker.

``TRTLLM_PROXY_BATCH_REQUESTS=1`` makes the proxy pickle each request on the
submitting thread and send bursts of payloads as one list; the worker unpickles
each payload.
"""

import pickle
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

__extra_import_path__ = ["."]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _zmq_wire_test_helpers import InMemoryZmqQueue, ZmqRawSocketWrapper  # noqa: E402

from tensorrt_llm.executor.worker import _incoming_requests
from tensorrt_llm.llmapi.engine_client.proxy import (
    GenerationExecutorProxy,
    _create_request_sender,
    _RequestSender,
)

pytestmark = pytest.mark.cpu_only


class _RecordingQueue:
    """Request-queue stand-in that records each message; the first put can block.

    Like ``ZeroMqQueue`` with ``TLLM_LLMAPI_ZMQ_DEBUG=1``, it rejects a write from
    any thread other than the first one that wrote.
    """

    def __init__(self, block_first_put: bool = False):
        self.messages = []
        self.writer = None
        self.first_put_started = threading.Event()
        self.release_first_put = threading.Event()
        if not block_first_put:
            self.release_first_put.set()

    def _check_writer(self):
        if self.writer is None:
            self.writer = threading.get_ident()
        elif self.writer != threading.get_ident():
            raise RuntimeError("request queue written from a second thread")

    def put(self, msg):
        self._check_writer()
        if not self.messages:
            self.first_put_started.set()
            self.release_first_put.wait(timeout=10)
        self.messages.append(msg)

    def put_noblock(self, msg, *, retry=1, wait_time=0.001):
        self._check_writer()
        self.messages.append(msg)


def _payloads(*items):
    return [pickle.dumps(item) for item in items]


def _bare_proxy():
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    # Keeps the __del__ -> shutdown() path a no-op at GC time.
    proxy.workers_started = False
    proxy.doing_shutdown = False
    proxy._thinking_requests = {}
    proxy._thinking_lock = threading.Lock()
    return proxy


def _pre_shutdown(proxy):
    """Run ``pre_shutdown`` on a bare proxy with live workers, on a new thread."""
    proxy.workers_started = True
    proxy.doing_shutdown = False
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy._results = {}
    proxy._thinking_lock = threading.Lock()
    proxy.mpi_futures = []
    shutdown = threading.Thread(target=proxy.pre_shutdown)
    shutdown.start()
    return shutdown


def test_batching_is_opt_in(monkeypatch):
    monkeypatch.delenv("TRTLLM_PROXY_BATCH_REQUESTS", raising=False)
    assert _create_request_sender(_RecordingQueue(), queue.Queue()) is None
    managed = _create_request_sender(_RecordingQueue(), queue.Queue(), managed_standby=True)
    assert managed is not None and managed._batch_limit == 1
    strict_sender = _create_request_sender(_RecordingQueue(), queue.Queue(), "strict")
    assert strict_sender is not None and strict_sender._batch_limit == 1
    monkeypatch.setenv("TRTLLM_PROXY_BATCH_REQUESTS", "1")
    assert isinstance(_create_request_sender(_RecordingQueue(), queue.Queue()), _RequestSender)


def test_lone_request_is_sent_as_one_payload_list():
    request_queue = _RecordingQueue()
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps("a"))
    sender.close(timeout=10)
    assert request_queue.messages == [_payloads("a")]


def test_burst_is_sent_as_one_list_in_order():
    request_queue = _RecordingQueue(block_first_put=True)
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps(0))
    assert request_queue.first_put_started.wait(timeout=10)
    # Everything queued while the first send is in flight goes out as one list.
    for item in range(1, 6):
        sender.send(pickle.dumps(item))
    request_queue.release_first_put.set()
    sender.close(timeout=10)
    assert request_queue.messages == [_payloads(0), _payloads(1, 2, 3, 4, 5)]


def test_close_flushes_queued_requests_and_drops_later_ones():
    request_queue = _RecordingQueue(block_first_put=True)
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps("first"))
    assert request_queue.first_put_started.wait(timeout=10)
    sender.send(pickle.dumps("queued"))
    closer = threading.Thread(target=sender.close, kwargs={"timeout": 10})
    closer.start()
    request_queue.release_first_put.set()
    closer.join(timeout=10)
    assert not closer.is_alive()
    assert request_queue.messages == [_payloads("first"), _payloads("queued")]
    sender.send(pickle.dumps("late"))
    assert request_queue.messages == [_payloads("first"), _payloads("queued")]


def test_close_is_idempotent():
    request_queue = _RecordingQueue()
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps("a"))
    sender.close(timeout=10)
    assert sender._thread is None
    sender.close(timeout=10)
    assert request_queue.messages == [_payloads("a")]


def test_sender_thread_sends_the_sentinel_after_the_queued_requests():
    request_queue = _RecordingQueue(block_first_put=True)
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps("first"))
    assert request_queue.first_put_started.wait(timeout=10)
    sender.send(pickle.dumps("queued"))
    result = []
    closer = threading.Thread(
        target=lambda: result.append(sender.close(timeout=10, send_sentinel=True))
    )
    closer.start()
    request_queue.release_first_put.set()
    closer.join(timeout=10)
    assert result == [False]
    # A bare None after the payload lists, written by the sender thread.
    assert request_queue.messages == [_payloads("first"), _payloads("queued"), None]


def test_caller_sends_the_sentinel_when_the_sender_thread_did_not():
    # The thread never started, so nothing has written the queue yet.
    assert _RequestSender(_RecordingQueue(), queue.Queue()).close(send_sentinel=True)
    # The thread stopped before the sentinel was asked for.
    sender = _RequestSender(_RecordingQueue(), queue.Queue())
    sender.send(pickle.dumps("a"))
    sender.close(timeout=10)
    assert sender.close(timeout=10, send_sentinel=True)


def test_close_during_interpreter_finalization_does_not_join():
    request_queue = _RecordingQueue(block_first_put=True)
    sender = _RequestSender(request_queue, queue.Queue())
    sender.send(pickle.dumps("first"))
    assert request_queue.first_put_started.wait(timeout=10)
    sender.send(pickle.dumps("queued"))
    # Joining would wait for the blocked send; at teardown close() must return at
    # once, and must not ask anyone to send the sentinel.
    sender._is_finalizing = lambda: True
    assert sender.close(send_sentinel=True) is False
    assert sender._thread is not None
    # Outside finalization the same sender still flushes and stops.
    sender._is_finalizing = lambda: False
    request_queue.release_first_put.set()
    sender.close(timeout=10)
    assert sender._thread is None
    assert request_queue.messages == [_payloads("first"), _payloads("queued")]


def test_pre_shutdown_flushes_batched_requests_before_the_sentinel():
    request_queue = _RecordingQueue(block_first_put=True)
    proxy = _bare_proxy()
    proxy.request_queue = request_queue
    proxy._request_sender = _RequestSender(request_queue, queue.Queue())
    proxy._send_request("first")
    assert request_queue.first_put_started.wait(timeout=10)
    proxy._send_request("queued")

    shutdown = _pre_shutdown(proxy)
    request_queue.release_first_put.set()
    shutdown.join(timeout=10)
    assert not shutdown.is_alive()
    proxy.workers_started = False
    # The sender thread wrote everything, the sentinel included.
    first, queued, sentinel = request_queue.messages
    assert [[pickle.loads(m) for m in batch] for batch in (first, queued)] == [
        ["first"],
        ["queued"],
    ]
    assert sentinel is None
    assert request_queue.writer != shutdown.ident


@pytest.mark.parametrize("batching", [True, False])
def test_pre_shutdown_sends_the_sentinel_itself_if_nothing_else_wrote(batching):
    request_queue = _RecordingQueue()
    proxy = _bare_proxy()
    proxy.request_queue = request_queue
    if batching:
        proxy._request_sender = _RequestSender(request_queue, queue.Queue())

    shutdown = _pre_shutdown(proxy)
    shutdown.join(timeout=10)
    assert not shutdown.is_alive()
    proxy.workers_started = False
    assert request_queue.messages == [None]
    assert request_queue.writer == shutdown.ident


def test_transport_error_reaches_error_queue():
    class _FailingQueue:
        def put(self, msg):
            raise RuntimeError("socket closed")

    error_queue = queue.Queue()
    sender = _RequestSender(_FailingQueue(), error_queue)
    sender.send(pickle.dumps("a"))
    sender.close(timeout=10)
    error = error_queue.get_nowait()
    assert isinstance(error, RuntimeError)
    assert str(error) == "socket closed"


def test_batched_request_is_captured_when_sent():
    proxy = _bare_proxy()
    sent = []
    proxy._request_sender = SimpleNamespace(send=sent.append, close=lambda **_: False)

    request = {"max_tokens": 1}
    proxy._send_request(request)
    # A change after submission does not reach the worker.
    request["max_tokens"] = 2
    assert pickle.loads(sent[0]) == {"max_tokens": 1}

    # A request that cannot be pickled fails in its caller, and nothing is queued.
    with pytest.raises(TypeError):
        proxy._send_request({"lock": threading.Lock()})
    assert len(sent) == 1


def test_unbatched_request_is_put_directly():
    proxy = _bare_proxy()
    request_queue = _RecordingQueue()
    proxy.request_queue = request_queue
    proxy._send_request("a")
    assert request_queue.messages == ["a"]


def test_worker_unpacks_batched_requests_in_order():
    class _ListQueue:
        def __init__(self, messages):
            self._messages = list(messages)

        def get(self):
            return self._messages.pop(0)

    request_queue = _ListQueue(["a", _payloads("b", "c"), "d", None, "after sentinel"])
    assert list(_incoming_requests(request_queue)) == ["a", "b", "c", "d"]


def test_proxy_decode_raw_frame_out_of_order_multi_beam_preserves_order_and_row_extra() -> None:
    """Out-of-order multi-beam rows [seq=1, seq=0] sort by sequence_index and retain seq=0 RowExtra."""
    import os
    import struct

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.utils import ResponseWrapper
    from tensorrt_llm.executor.zmq_wire.codec import (
        RawTensor,
        ZmqStepResponse,
        encode_prompt_logprobs,
        encode_tensor_ref,
    )
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        ZmqContextPhaseParams,
        encode_prefill_usage,
        encode_result_handoff,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    handle = 4242
    engine_req_id = 994242
    ctx_logits_vals = [0.25, 0.5, 0.75, 1.0]
    gen_logits_vals = [1.25, 1.5, 1.75, 2.0]
    ctx_logits_raw = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 4),
        data=struct.pack("<4f", *ctx_logits_vals),
    )
    gen_logits_raw = RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=(1, 4),
        data=struct.pack("<4f", *gen_logits_vals),
    )

    handoff_stub = SimpleNamespace(
        context_phase_params=ZmqContextPhaseParams(
            first_gen_tokens=[101, 201],
            req_id=engine_req_id,
            opaque_state=b"handoff-opaque",
            ctx_dp_rank=2,
            disagg_info_endpoint="tcp://10.0.0.2:19000",
        ),
        first_gen_log_probs=[-0.15, -0.35],
    )
    signed_handoff = encode_result_handoff(handoff_stub, handle)

    extra_seq0 = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(
            engine_request_id=engine_req_id,
            prompt_len=3,
            max_tokens=16,
            prompt_logprobs=encode_prompt_logprobs(
                [{10: Logprob(-0.2, 1)}, {20: Logprob(-0.4, 1)}],
                [10, 20],
            ),
            tensors=[
                pb.output_pb2.OutputTensor(
                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                    token_range=pb.common_pb2.TokenRange(begin=0, end=3),
                    ref=encode_tensor_ref(ctx_logits_raw),
                )
            ],
        ),
        handoff=signed_handoff,
        final_info=pb.output_pb2.FinalInfo(
            usage=pb.output_pb2.Usage(prompt_tokens=3, completion_tokens=2, cached_tokens=1),
            prefill_usage=encode_prefill_usage(
                {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 1}}
            ),
            decoding=pb.output_pb2.DecodingStats(
                decoding_iter=5,
                avg_decoded_tokens_per_iter=1.5,
            ),
            spec=pb.output_pb2.SpecDecodingStats(
                drafted_per_pos=[4, 2],
                accepted_per_pos=[3, 1],
                total_accepted=4,
                total_drafted=6,
            ),
            timing=pb.output_pb2.RequestTiming(
                host_accept_ns=1_000_000_000,
                first_scheduled_us=500,
                first_token_us=1_500,
                last_token_us=4_500,
                first_iter=1,
                last_iter=5,
            ),
            tensors=[
                pb.output_pb2.OutputTensor(
                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                    token_range=pb.common_pb2.TokenRange(begin=0, end=2),
                    ref=encode_tensor_ref(gen_logits_raw),
                )
            ],
        ),
    )

    # Frame arrives out-of-order: seq=1 (without RowExtra) precedes seq=0 (with full RowExtra).
    row_seq1 = wc.FrameRow(
        handle=handle,
        seq=1,
        tokens=[201, 202],
        finish=pb.common_pb2.FINISH_REASON_END_ID,
        row_flags=wc.ROW_FLAG_SEQ_FINAL,
        replace_from=0,
        cum_logprob=-1.75,
        decoding_iter=4,
        cached_tokens=0,
        lp_sampled=[-0.5, -1.25],
    )
    row_seq0 = wc.FrameRow(
        handle=handle,
        seq=0,
        tokens=[101, 102],
        finish=pb.common_pb2.FINISH_REASON_END_ID,
        row_flags=(
            wc.ROW_FLAG_FIRST_ROW
            | wc.ROW_FLAG_SEQ_FINAL
            | wc.ROW_FLAG_REQUEST_DONE
            | wc.ROW_FLAG_HAS_EXTRA
        ),
        replace_from=0,
        cum_logprob=-0.6,
        decoding_iter=5,
        cached_tokens=1,
        lp_sampled=[-0.2, -0.4],
        extra=extra_seq0,
    )

    frame_bytes = wc.encode_frame_bytes(
        [row_seq1, row_seq0],
        frame_seq=7,
        iter_first=5,
        iter_last=5,
        server_message=True,
    )
    hmac_key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, frame_bytes, hmac_key)
    results_map = {
        handle: SimpleNamespace(
            sampling_params=SamplingParams(
                max_tokens=16,
                use_beam_search=True,
                best_of=2,
                return_perf_metrics=True,
            )
        )
    }

    decoded = proxy_decode_raw_frame(raw, hmac_key, results_map=results_map)
    assert decoded is not None and len(decoded) == 1
    wrapped = decoded[0]
    assert isinstance(wrapped, ResponseWrapper)
    assert wrapped.logprobs is not None and wrapped.logprobs.prompt is not None
    assert len(wrapped.logprobs.prompt) == 2
    assert 10 in wrapped.logprobs.prompt[0]
    assert wrapped.logprobs.prompt[0][10].logprob == pytest.approx(-0.2)
    assert 20 in wrapped.logprobs.prompt[1]
    assert wrapped.logprobs.prompt[1][20].logprob == pytest.approx(-0.4)
    assert wrapped.request_perf_metrics is not None

    rsp = wrapped._response
    assert isinstance(rsp, ZmqStepResponse)
    assert rsp.client_id == handle
    assert rsp.request_id == engine_req_id
    res = rsp.result
    assert res is not None
    assert res.sequence_index == 0
    assert res.is_request_done is True
    assert res.is_final is True

    # (a) Beam 0 and beam 1 tokens, cum_log_probs, and log_probs are sorted [beam0, beam1].
    assert res.output_token_ids == [[101, 102], [201, 202]]
    assert res.cum_log_probs is not None
    assert res.cum_log_probs == pytest.approx([-0.6, -1.75])
    assert res.log_probs is not None and len(res.log_probs) == 2
    assert res.log_probs[0] == pytest.approx([-0.2, -0.4])
    assert res.log_probs[1] == pytest.approx([-0.5, -1.25])

    # (b) All RowExtra-derived metadata from seq=0 are preserved on the coalesced result.
    assert res.prompt_logprobs is not None
    assert res.prompt_logprobs["ids"] == [10, 20]
    assert res.prompt_len == 3
    assert res.effective_max_tokens == 16
    assert res.context_phase_params is not None
    assert res.context_phase_params.req_id == engine_req_id
    assert res.context_phase_params.first_gen_tokens == [101, 201]
    assert res.context_phase_params.opaque_state == b"handoff-opaque"
    assert res.context_phase_params.ctx_dp_rank == 2
    assert res.context_phase_params.disagg_info_endpoint == "tcp://10.0.0.2:19000"
    assert res.signed_handoff is not None
    assert res.context_logits is not None
    assert res.context_logits.reshape(-1).tolist() == pytest.approx(ctx_logits_vals)
    assert res.generation_logits is not None
    assert res.generation_logits.reshape(-1).tolist() == pytest.approx(gen_logits_vals)
    assert res.request_perf_metrics is not None
    assert res.request_perf_metrics.first_iter == 1
    assert res.request_perf_metrics.last_iter == 5
    assert res.ctx_usage == {
        "prompt_tokens": 3,
        "completion_tokens": 0,
        "total_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 1},
    }
    assert res.spec_dec_totals == (4, 6)
    assert res.per_pos_drafted == [4, 2]
    assert res.per_pos_accepted == [3, 1]
    assert res.decoding_iter == 5
    assert res.cached_tokens == 1
    assert res.avg_decoded_tokens_per_iter == pytest.approx(1.5)


def test_zero_delta_iter_zero_final_timing_reconstructs_milestones_without_negative_ttft() -> None:
    """Explicit 0us milestones reconstruct as base_s while omitted milestones decode as 0.0."""
    import datetime

    from tensorrt_llm.llmapi.engine_client.zmq_wire import (
        _build_native_perf_metrics,
        _timing_dict_to_event_metrics,
    )
    from tensorrt_llm.metrics.enums import RequestEventTiming

    base_s = 250.25
    timing_iter0_zero_delta: dict[str, object] = {
        "host_accept_ns": int(base_s * 1e9),
        "first_scheduled_us": 0,
        "first_token_us": 0,
        "last_token_us": 0,
        "first_iter": 0,
        "last_iter": 0,
    }

    # Explicit 0us means the milestone was reached at arrival (base_s), regardless of is_final.
    for is_final in (True, False):
        ev_reached = _timing_dict_to_event_metrics(timing_iter0_zero_delta, is_final=is_final)
        assert ev_reached[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(base_s)
        assert ev_reached[RequestEventTiming.FIRST_SCHEDULED_TIME] == pytest.approx(base_s)
        assert ev_reached[RequestEventTiming.FIRST_TOKEN_TIME] == pytest.approx(base_s)
        assert ev_reached[RequestEventTiming.LAST_TOKEN_TIME] == pytest.approx(base_s)

        rpm_reached = _build_native_perf_metrics(timing_iter0_zero_delta, is_final=is_final)
        expected_td = datetime.timedelta(seconds=base_s)
        assert rpm_reached.timing_metrics.arrival_time == expected_td
        assert rpm_reached.timing_metrics.first_scheduled_time == expected_td
        assert rpm_reached.timing_metrics.first_token_time == expected_td
        assert rpm_reached.timing_metrics.last_token_time == expected_td
        assert rpm_reached.first_iter == 0
        assert rpm_reached.last_iter == 0

    # Omitted (or None) optional milestones stay unreached (0.0 / timedelta(0)).
    timing_unreached: dict[str, object] = {
        "host_accept_ns": int(base_s * 1e9),
        "first_iter": 0,
        "last_iter": 0,
    }
    ev_unreached = _timing_dict_to_event_metrics(timing_unreached, is_final=False)
    assert ev_unreached[RequestEventTiming.ARRIVAL_TIME] == pytest.approx(base_s)
    assert ev_unreached[RequestEventTiming.FIRST_SCHEDULED_TIME] == 0.0
    assert ev_unreached[RequestEventTiming.FIRST_TOKEN_TIME] == 0.0
    assert ev_unreached[RequestEventTiming.LAST_TOKEN_TIME] == 0.0

    rpm_unreached = _build_native_perf_metrics(timing_unreached, is_final=False)
    expected_td = datetime.timedelta(seconds=base_s)
    assert rpm_unreached.timing_metrics.arrival_time == expected_td
    assert rpm_unreached.timing_metrics.first_scheduled_time == datetime.timedelta(0)
    assert rpm_unreached.timing_metrics.first_token_time == datetime.timedelta(0)
    assert rpm_unreached.timing_metrics.last_token_time == datetime.timedelta(0)
    assert rpm_unreached.last_iter == 0


def test_proxy_decode_suppresses_perf_metrics_when_disabled_but_anchors_time_breakdown() -> None:
    """When return_perf_metrics=False, RequestPerfMetrics is suppressed while time_breakdown stays anchored."""
    import os

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.utils import ResponseWrapper
    from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    handle = 7777
    base_s = 1_000.0
    extra = pb.output_pb2.RowExtra(
        final_info=pb.output_pb2.FinalInfo(
            timing=pb.output_pb2.RequestTiming(
                host_accept_ns=int(base_s * 1e9),
                first_scheduled_us=500,
                first_token_us=1_500,
                last_token_us=3_500,
                first_iter=1,
                last_iter=2,
            ),
            time_breakdown=pb.output_pb2.TimeBreakdown(
                steps=[
                    pb.output_pb2.StepTiming(
                        iter=1,
                        forward_start_us=1_000,
                        forward_end_us=2_000,
                        sample_start_us=2_000,
                        sample_end_us=2_500,
                        gpu_forward_ms=0.75,
                        gpu_sample_ms=0.1,
                        token_us=3_000,
                    )
                ],
                ctx_gpu_forward_ms=1.25,
                ctx_gpu_sample_ms=0.2,
            ),
        )
    )
    row = wc.FrameRow(
        handle=handle,
        seq=0,
        tokens=[42],
        finish=pb.common_pb2.FINISH_REASON_END_ID,
        row_flags=(
            wc.ROW_FLAG_FIRST_ROW
            | wc.ROW_FLAG_SEQ_FINAL
            | wc.ROW_FLAG_REQUEST_DONE
            | wc.ROW_FLAG_HAS_EXTRA
        ),
        replace_from=wc.NO_REPLACE_FROM,
        decoding_iter=2,
        cached_tokens=0,
        extra=extra,
    )
    frame_bytes = wc.encode_frame_bytes(
        [row],
        frame_seq=3,
        iter_first=1,
        iter_last=2,
        server_message=True,
    )
    hmac_key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, frame_bytes, hmac_key)
    results_map: dict[int, object] = {
        handle: SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=8, return_perf_metrics=False)
        )
    }

    decoded = proxy_decode_raw_frame(raw, hmac_key, results_map=results_map)
    assert decoded is not None and len(decoded) == 1
    rsp = decoded[0]
    assert not isinstance(rsp, ResponseWrapper)
    assert isinstance(rsp, ZmqStepResponse)
    assert rsp.result is not None
    assert rsp.result.request_perf_metrics is None
    tb = rsp.result.time_breakdown_metrics
    assert isinstance(tb, dict)
    assert len(tb["step_metrics"]) == 1
    step = tb["step_metrics"][0]
    assert step["iter"] == 1
    assert step["forward_start_time"] == pytest.approx(base_s + 0.001)
    assert step["forward_end_time"] == pytest.approx(base_s + 0.002)
    assert step["sample_start_time"] == pytest.approx(base_s + 0.002)
    assert step["sample_end_time"] == pytest.approx(base_s + 0.0025)
    assert step["token_time"] == pytest.approx(base_s + 0.003)
    assert step["gpu_forward_time"] == pytest.approx(0.75)
    assert step["gpu_sample_time"] == pytest.approx(0.1)
    assert tb["ctx_gpu_forward_time"] == pytest.approx(1.25)
    assert tb["ctx_gpu_sample_time"] == pytest.approx(0.2)


def _fail_frontend_postproc_startup(_proxy: GenerationExecutorProxy, _config: object) -> None:
    raise ValueError("frontend postprocessing startup failed")


def test_proxy_early_shutdown_cleans_ipc_dir_and_wire_session_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early shutdown before workers start removes _multi_frontend_ipc_dir and wire seq state."""
    import os
    import tempfile

    from tensorrt_llm.executor.utils import PostprocWorkerConfig
    from tensorrt_llm.llmapi.engine_client import zmq_wire

    # 1. Fail frontend postprocessing startup after wire state is initialized.
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(
        GenerationExecutorProxy, "_configure_frontend_postproc", _fail_frontend_postproc_startup
    )
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    with pytest.raises(ValueError, match="frontend postprocessing startup failed"):
        GenerationExecutorProxy.__init__(
            proxy,
            worker_kwargs={},
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
        )

    assert proxy.workers_started is False
    assert proxy._serve_engine_wire_mode == "strict"
    session_key = proxy._wire_session_key
    assert session_key is not None

    # Simulate an IPC directory created and a consumed frame sequence recorded before failure.
    ipc_dir = tempfile.mkdtemp(prefix="trtllm_test_early_shutdown_")
    try:
        proxy._multi_frontend_ipc_dir = ipc_dir
        with zmq_wire._PROXY_SEQ_LOCK:
            zmq_wire._PROXY_CONSUMED_SEQ[(session_key, 0)] = 42

        proxy.shutdown()

        assert not os.path.exists(ipc_dir)
        assert proxy._multi_frontend_ipc_dir is None
        with zmq_wire._PROXY_SEQ_LOCK:
            assert (session_key, 0) not in zmq_wire._PROXY_CONSUMED_SEQ
    finally:
        if os.path.exists(ipc_dir):
            os.rmdir(ipc_dir)
        with zmq_wire._PROXY_SEQ_LOCK:
            zmq_wire._PROXY_CONSUMED_SEQ.pop((session_key, 0), None)

    # 2. Bare instance without workers_started set must not raise AttributeError in shutdown().
    bare = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    bare.shutdown()


def test_send_raw_noblock_honors_full_timeout_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spurious early poll(0) returns and sub-ms remainders retry until the monotonic deadline."""
    import zmq

    from tensorrt_llm.executor import ipc

    class _FakeSocket:
        def __init__(self, fail_sends: int, clock: list[float], poll_times: list[float]) -> None:
            self._fail_sends = fail_sends
            self._clock = clock
            self._poll_times = list(poll_times)
            self.send_calls: int = 0
            self.poll_timeouts: list[int] = []
            self.sent: list[bytes] = []

        def send(self, data: bytes, flags: int = 0) -> None:
            assert flags == zmq.NOBLOCK
            self.send_calls += 1
            if self.send_calls <= self._fail_sends:
                raise zmq.Again()
            self.sent.append(data)

        def poll(self, timeout: int, flags: int = 0) -> int:
            assert flags == zmq.POLLOUT
            self.poll_timeouts.append(timeout)
            if self._poll_times:
                self._clock[0] = self._poll_times.pop(0)
            return 0

        def getsockopt(self, opt: int) -> int:
            return 0

        def close(self) -> None:
            pass

    def _make_queue(sock: _FakeSocket) -> ipc.ZeroMqQueue:
        q = ipc.ZeroMqQueue.__new__(ipc.ZeroMqQueue)
        q._setup_done = True
        q.socket = sock
        q.context = None
        q.socket_type = zmq.PUSH
        q.name = "test_send_raw_noblock"
        return q

    # Case 1: poll returns 0 early before the deadline (including a sub-ms remainder);
    # send_raw_noblock keeps retrying and succeeds before the deadline.
    clock_ok = [0.0]
    monkeypatch.setattr(ipc.time, "monotonic", lambda: clock_ok[0])
    # timeout_ms=2 -> deadline=0.002.
    # Poll 1 advances to 0.0005 (1.5ms left -> ceil=2ms);
    # Poll 2 advances to 0.0016 (0.4ms left -> ceil=1ms, not truncated to 0);
    # Poll 3 advances to 0.0019 (still < deadline), then send #4 succeeds.
    sock_ok = _FakeSocket(fail_sends=3, clock=clock_ok, poll_times=[0.0005, 0.0016, 0.0019])
    q_ok = _make_queue(sock_ok)

    assert q_ok.send_raw_noblock(b"frame", timeout_ms=2) is True
    assert sock_ok.sent == [b"frame"]
    assert sock_ok.send_calls == 4
    assert sock_ok.poll_timeouts == [2, 2, 1]

    # Case 2: once the monotonic clock reaches deadline after poll returns 0, it stops and returns False.
    clock_timeout = [0.0]
    deadline_timeout = 2 / 1000.0
    monkeypatch.setattr(ipc.time, "monotonic", lambda: clock_timeout[0])
    # Poll 1 advances to 0.0015 (0.5ms left -> ceil=1ms);
    # Poll 2 advances to exact deadline -> loop breaks without a 3rd send.
    sock_timeout = _FakeSocket(
        fail_sends=10,
        clock=clock_timeout,
        poll_times=[0.0015, deadline_timeout],
    )
    q_timeout = _make_queue(sock_timeout)

    assert q_timeout.send_raw_noblock(b"frame", timeout_ms=2) is False
    assert sock_timeout.sent == []
    assert sock_timeout.send_calls == 2
    assert sock_timeout.poll_timeouts == [2, 1]


def test_router_recv_frame_validates_multipart_frame_count() -> None:
    """ROUTER recv_frame accepts 2-part and 3-part delimited frames and rejects malformed parts."""
    import os

    from tensorrt_llm.executor.zmq_wire.transport import (
        ChannelTag,
        FrameFormatError,
        pack_raw_frame,
    )

    hmac_key = os.urandom(32)
    payload = b"hello-router"
    frame = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 7, payload, hmac_key)
    identity = b"dealer-1"

    class _FakeRouterSocket:
        def __init__(self, messages: list[list[bytes]]) -> None:
            self._messages = list(messages)

        def poll(self, timeout: int = 0) -> int:
            del timeout
            return 1 if self._messages else 0

        def recv_multipart(self) -> list[bytes]:
            return self._messages.pop(0)

    # 1. Raw socket branch: valid 2-part and 3-part empty-delimited frames succeed.
    fake_sock = _FakeRouterSocket(
        [
            [identity, frame],
            [identity, b"", frame],
            [identity],
            [identity, b"bad", frame],
            [identity, b"", frame, b"extra"],
        ]
    )
    wrapper = ZmqRawSocketWrapper(fake_sock, hmac_key, mode="strict", is_router=True)

    rec, rec_id = wrapper.recv_frame(return_identity=True)
    assert rec == (ChannelTag.CLIENT_MESSAGE, 7, payload)
    assert rec_id == identity

    rec, rec_id = wrapper.recv_frame(return_identity=True)
    assert rec == (ChannelTag.CLIENT_MESSAGE, 7, payload)
    assert rec_id == identity

    for _ in range(3):
        with pytest.raises(FrameFormatError):
            wrapper.recv_frame()

    # 2. InMemoryZmqQueue branch: valid 2-part / 3-part delimited frames succeed; malformed fail.
    router_q = InMemoryZmqQueue.make_router(name="test-router")
    inmem_wrapper = ZmqRawSocketWrapper(router_q, hmac_key, mode="strict", is_router=True)

    router_q._enqueue_local([identity, frame])
    rec, rec_id = inmem_wrapper.recv_frame(return_identity=True)
    assert rec == (ChannelTag.CLIENT_MESSAGE, 7, payload)
    assert rec_id == identity

    router_q._enqueue_local([identity, b"", frame])
    rec, rec_id = inmem_wrapper.recv_frame(return_identity=True)
    assert rec == (ChannelTag.CLIENT_MESSAGE, 7, payload)
    assert rec_id == identity

    for bad_parts in (
        [identity],
        [identity, b"bad", frame],
        [identity, b"", frame, b"extra"],
    ):
        router_q._enqueue_local(bad_parts)
        with pytest.raises(FrameFormatError):
            inmem_wrapper.recv_frame()


def test_worker_main_strict_mode_rejects_postproc_workers_before_spawning_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """worker_main in strict mode fails fast before creating result_queues or ProcessPoolExecutor."""
    import os

    from tensorrt_llm.executor import worker as worker_mod
    from tensorrt_llm.executor.utils import PostprocWorkerConfig, WorkerCommIpcAddrs
    from tensorrt_llm.executor.zmq_wire.transport import StrictProtoWireError

    key = os.urandom(32)
    events: list[str] = []

    class _StubComm:
        def barrier(self) -> None:
            return None

    class _ForbiddenQueue:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            events.append("queue_created")
            raise AssertionError("Queue must not be created when strict + postproc fails fast")

    class _ForbiddenPool:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            events.append("pool_created")
            raise AssertionError(
                "ProcessPoolExecutor must not be created when strict + postproc fails fast"
            )

    addrs = WorkerCommIpcAddrs(
        request_queue_addr=("inproc://strict-pp-req", key),
        worker_init_status_queue_addr=("inproc://strict-pp-status", key),
        result_queue_addr=("inproc://strict-pp-res", key),
    )

    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setattr(worker_mod, "mpi_comm", lambda: _StubComm())
    monkeypatch.setattr(worker_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_mod, "set_mpi_session_cpp", lambda _comm: None)
    monkeypatch.setattr(worker_mod, "IpcQueue", _ForbiddenQueue)
    monkeypatch.setattr(worker_mod, "FusedIpcQueue", _ForbiddenQueue)
    monkeypatch.setattr(worker_mod, "ProcessPoolExecutor", _ForbiddenPool)

    with pytest.raises(StrictProtoWireError, match="postprocess workers"):
        worker_mod.worker_main(
            worker_queues=addrs,
            log_level="error",
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            ready_signal="READY",
        )
    assert events == []


def test_proxy_init_early_failure_gc_finalizes_without_unraisable_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early __init__ failure finalizes via __del__ -> shutdown() with no unraisable exceptions."""
    import gc
    import sys

    from tensorrt_llm.executor.utils import PostprocWorkerConfig

    # Flush any unreachable objects from earlier tests before capturing unraisable hooks.
    gc.collect()
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")

    unraisable: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    observed_instances: list[dict[str, object]] = []
    orig_shutdown = GenerationExecutorProxy.shutdown

    def _spy_shutdown(self: GenerationExecutorProxy) -> None:
        observed_instances.append(dict(self.__dict__))
        orig_shutdown(self)

    monkeypatch.setattr(GenerationExecutorProxy, "shutdown", _spy_shutdown)
    monkeypatch.setattr(
        GenerationExecutorProxy, "_configure_frontend_postproc", _fail_frontend_postproc_startup
    )

    def _construct_and_fail() -> None:
        with pytest.raises(ValueError, match="frontend postprocessing startup failed"):
            GenerationExecutorProxy(
                worker_kwargs={},
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            )

    _construct_and_fail()
    gc.collect()

    assert unraisable == []
    assert len(observed_instances) == 1
    inst_dict = observed_instances[0]
    assert inst_dict["workers_started"] is False
    assert "_request_sender" in inst_dict and inst_dict["_request_sender"] is None
    assert "_multi_frontend_ipc_dir" in inst_dict and inst_dict["_multi_frontend_ipc_dir"] is None

    # Defense-in-depth: a bare __new__ instance without _request_sender on instance or class
    # also finalizes cleanly via __del__ -> shutdown() -> _close_request_sender().
    monkeypatch.delattr(GenerationExecutorProxy, "_request_sender")

    def _allocate_bare_and_drop() -> None:
        GenerationExecutorProxy.__new__(GenerationExecutorProxy)

    _allocate_bare_and_drop()
    gc.collect()

    assert unraisable == []
    assert len(observed_instances) == 2


def test_proxy_reset_wire_state_skips_import_during_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_reset_proxy_wire_state is a no-op when sys.is_finalizing() is True during __del__."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod

    proxy = _bare_proxy()
    proxy._serve_engine_wire_mode = "auto"
    proxy._wire_session_key = object()
    monkeypatch.setattr(proxy_mod.sys, "is_finalizing", lambda: True)

    # Must not raise TypeError / ImportError when interpreter shutdown is in progress.
    proxy._reset_proxy_wire_state()


def test_proxy_send_request_preserves_rebuild_local_handles_on_fallback_and_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto mode without hmac_key skips encoding; failed/dropped sends restore REBUILD_LOCAL."""
    import os
    import struct
    import sys
    import types

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import RawTensor
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.sampling_params import SamplingParams

    try:
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
        from tensorrt_llm._torch.shared_tensor.shared_tensor import (
            _LocalTensorStore,
            _SharedTensorRebuildMethodRegistry,
        )
    except ImportError:

        class _StubRebuildRegistry:
            REBUILD_CUDA = 0
            REBUILD_CPU = 1
            REBUILD_LOCAL = 2

        class _StubLocalStore:
            _store: dict[int, object] = {}
            _lock = threading.Lock()
            _next_token = 1

            @classmethod
            def stash(cls, tensor: object) -> int:
                with cls._lock:
                    tok = cls._next_token
                    cls._next_token += 1
                    cls._store[tok] = tensor
                    return tok

            @classmethod
            def pop(cls, token: int) -> object:
                with cls._lock:
                    return cls._store.pop(token, None)

        class _StubSharedTensorContainer:
            def __init__(self, method_key: int, tensor_handle: dict[str, object]) -> None:
                self.method_key = method_key
                self.tensor_handle = tensor_handle

            @classmethod
            def from_dict(cls, tensor_info: dict[str, object]) -> "_StubSharedTensorContainer":
                return cls(int(tensor_info["method_key"]), dict(tensor_info))

            def get_local_view(self) -> object:
                if self.method_key == _StubRebuildRegistry.REBUILD_LOCAL:
                    if self.tensor_handle["producer_pid"] != os.getpid():
                        raise RuntimeError("REBUILD_LOCAL handle crossed a process boundary")
                    tensor = _StubLocalStore.pop(int(self.tensor_handle["local_token"]))
                    if tensor is None:
                        raise RuntimeError("REBUILD_LOCAL tensor missing from store")
                    return tensor
                raise RuntimeError("unsupported rebuild method")

        stub_pkg = types.ModuleType("tensorrt_llm._torch.shared_tensor")
        stub_mod = types.ModuleType("tensorrt_llm._torch.shared_tensor.shared_tensor")
        stub_pkg.SharedTensorContainer = _StubSharedTensorContainer
        stub_pkg._SharedTensorRebuildMethodRegistry = _StubRebuildRegistry
        stub_mod.SharedTensorContainer = _StubSharedTensorContainer
        stub_mod._SharedTensorRebuildMethodRegistry = _StubRebuildRegistry
        stub_mod._LocalTensorStore = _StubLocalStore
        monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.shared_tensor", stub_pkg)
        monkeypatch.setitem(
            sys.modules, "tensorrt_llm._torch.shared_tensor.shared_tensor", stub_mod
        )
        SharedTensorContainer = _StubSharedTensorContainer
        _LocalTensorStore = _StubLocalStore
        _SharedTensorRebuildMethodRegistry = _StubRebuildRegistry

    def _make_local_request(
        req_id: int, vals: tuple[float, float]
    ) -> tuple[GenerationRequest, dict[str, object], RawTensor]:
        tensor = RawTensor(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=(2,),
            data=struct.pack("<2f", *vals),
        )
        token = _LocalTensorStore.stash(tensor)
        handle_dict: dict[str, object] = {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL,
            "local_token": token,
            "producer_pid": os.getpid(),
        }
        req = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(
                multimodal_data={"image": {"pixel_values": handle_dict}}
            ),
        ).set_id(req_id)
        return req, handle_dict, tensor

    reset_global_wire_stats()
    try:
        # 1. Auto mode without hmac_key falls back before calling encode_generation_requests,
        # preserving the stashed REBUILD_LOCAL handle and incrementing pickle_fallbacks.
        req_no_key, handle_no_key, tensor_no_key = _make_local_request(5101, (1.0, 2.0))
        encode_calls: list[object] = []
        orig_encode = proxy_wire.encode_generation_requests

        def _spy_encode(*args: object, **kwargs: object) -> object:
            encode_calls.append((args, kwargs))
            return orig_encode(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(proxy_wire, "encode_generation_requests", _spy_encode)
            no_key_q = SimpleNamespace(hmac_key=None)
            assert proxy_wire.proxy_send_request(no_key_q, req_no_key, mode="auto") is False

        assert encode_calls == []
        assert get_global_wire_stats()["pickle_fallbacks"] == 1
        assert SharedTensorContainer.from_dict(handle_no_key).get_local_view() is tensor_no_key

        key = os.urandom(32)

        # 2. Closed request_sender returns sent == 0 -> rollback restores REBUILD_LOCAL handle.
        req_closed, handle_closed, tensor_closed = _make_local_request(5102, (3.0, 4.0))
        closed_q = SimpleNamespace(hmac_key=key)
        closed_sender = _RequestSender(closed_q, queue.Queue(), serve_engine_wire_mode="auto")
        closed_sender.close(timeout=5.0)
        assert (
            proxy_wire.proxy_send_request(
                closed_q,
                req_closed,
                mode="auto",
                request_sender=closed_sender,
            )
            is False
        )
        assert SharedTensorContainer.from_dict(handle_closed).get_local_view() is tensor_closed

        # 3. Synchronous send_raw failure -> finally block rolls back REBUILD_LOCAL handle.
        req_sync_fail, handle_sync_fail, tensor_sync_fail = _make_local_request(5103, (5.0, 6.0))

        class _SyncFailQueue:
            hmac_key = key

            def send_raw(self, _data: bytes) -> None:
                raise RuntimeError("sync transport boom")

        with pytest.raises(RuntimeError, match="sync transport boom"):
            proxy_wire.proxy_send_request(_SyncFailQueue(), req_sync_fail, mode="strict")
        assert (
            SharedTensorContainer.from_dict(handle_sync_fail).get_local_view() is tensor_sync_fail
        )

        # 4. Queued frame later fails asynchronously on _RequestSender -> on_drop restores handle.
        req_async_fail, handle_async_fail, tensor_async_fail = _make_local_request(5104, (7.0, 8.0))

        class _AsyncFailQueue:
            hmac_key = key

            def send_raw(self, _data: bytes) -> None:
                raise RuntimeError("async transport boom")

        async_err_q: queue.Queue[Exception] = queue.Queue()
        async_sender = _RequestSender(
            _AsyncFailQueue(), async_err_q, serve_engine_wire_mode="strict"
        )
        assert (
            proxy_wire.proxy_send_request(
                _AsyncFailQueue(),
                req_async_fail,
                mode="strict",
                request_sender=async_sender,
            )
            is True
        )
        async_sender.close(timeout=5.0)
        assert isinstance(async_err_q.get_nowait(), RuntimeError)
        assert (
            SharedTensorContainer.from_dict(handle_async_fail).get_local_view() is tensor_async_fail
        )
    finally:
        reset_global_wire_stats()


def test_raw_socket_wrapper_auto_mode_rejects_malformed_magic_frames() -> None:
    """ZmqRawSocketWrapper.recv_frame in auto mode rejects malformed 0x53 frames without fallback."""
    import hashlib
    import hmac
    import os
    import struct

    from tensorrt_llm.executor.zmq_wire.transport import (
        FRAME_MAGIC,
        FrameAuthError,
        FrameFormatError,
    )

    key = os.urandom(32)
    q_cli, q_srv = InMemoryZmqQueue.make_pair()
    fallback_calls: list[bytes] = []

    def _forbidden_fallback(raw: bytes) -> object:
        fallback_calls.append(raw)
        raise AssertionError("pickle_recv_fallback must not be called for 0x53 frames")

    w_cli = ZmqRawSocketWrapper(q_cli, key, mode="auto")
    w_srv = ZmqRawSocketWrapper(q_srv, key, mode="auto", pickle_recv_fallback=_forbidden_fallback)

    # 1. Truncated 0x53-prefixed frame raises FrameFormatError (never invokes fallback).
    w_cli.send_raw_bytes(b"S\x01\x00")
    with pytest.raises(FrameFormatError, match="Truncated raw proto frame"):
        w_srv.recv_frame(timeout=1.0)
    assert fallback_calls == []
    assert w_srv.pickle_fallbacks == 0

    # 2. Signed 0x53-prefixed frame with unknown channel_tag 0xFF raises FrameFormatError.
    unknown_header = struct.pack("<BBI", FRAME_MAGIC, 0xFF, 0)
    unknown_body = unknown_header + b"payload"
    unknown_mac = hmac.new(key, unknown_body, hashlib.sha256).digest()
    w_cli.send_raw_bytes(unknown_body + unknown_mac)
    with pytest.raises(FrameFormatError, match="Unknown channel_tag 0xff"):
        w_srv.recv_frame(timeout=1.0)
    assert fallback_calls == []
    assert w_srv.pickle_fallbacks == 0

    # 3. Unsigned/forged 0x53-prefixed frame with unknown channel_tag 0xFF raises FrameAuthError.
    w_cli.send_raw_bytes(unknown_body + b"\x00" * 32)
    with pytest.raises(FrameAuthError):
        w_srv.recv_frame(timeout=1.0)
    assert fallback_calls == []
    assert w_srv.pickle_fallbacks == 0


def test_send_shutdown_sentinel_warning_on_false_and_raises_on_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """send_shutdown_sentinel returning False logs a warning; transport exceptions still propagate."""
    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod
    from tensorrt_llm.llmapi.engine_client.proxy import _send_shutdown_sentinel

    warnings_seen: list[str] = []
    monkeypatch.setattr(
        proxy_mod.logger, "warning", lambda msg, *_a, **_kw: warnings_seen.append(str(msg))
    )

    # 1. Undelivered sentinel (returns False, e.g. peer already gone) logs warning and does not raise.
    with monkeypatch.context() as mp:
        mp.setattr(worker_bridge, "send_shutdown_sentinel", lambda *_a, **_kw: False)
        _send_shutdown_sentinel(_RecordingQueue(), "strict")
        assert len(warnings_seen) == 1
        assert "shutdown sentinel" in warnings_seen[0]

        err_q_false: queue.Queue[Exception] = queue.Queue()
        sender_false = _RequestSender(
            _RecordingQueue(), err_q_false, serve_engine_wire_mode="strict"
        )
        sender_false.send(b"payload")
        sender_false.close(timeout=5.0, send_sentinel=True)
        assert err_q_false.empty()
        assert len(warnings_seen) == 2

    # 2. Transport exception raised by send_shutdown_sentinel propagates in direct & sender paths.
    def _raise_transport(*_a: object, **_kw: object) -> bool:
        raise RuntimeError("zmq transport error")

    with monkeypatch.context() as mp:
        mp.setattr(worker_bridge, "send_shutdown_sentinel", _raise_transport)
        with pytest.raises(RuntimeError, match="zmq transport error"):
            _send_shutdown_sentinel(_RecordingQueue(), "strict")

        err_q_exc: queue.Queue[Exception] = queue.Queue()
        sender_exc = _RequestSender(_RecordingQueue(), err_q_exc, serve_engine_wire_mode="strict")
        sender_exc.send(b"payload")
        sender_exc.close(timeout=5.0, send_sentinel=True)
        err = err_q_exc.get_nowait()
        assert isinstance(err, RuntimeError)
        assert "zmq transport error" in str(err)


def test_proxy_submit_raises_runtime_or_engine_dead_error_when_sender_rejects_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """submit() raises RuntimeError on orderly shutdown and EngineDeadError when engine is dead."""
    import types

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = _bare_proxy()
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._results = {}
    proxy._num_frontends = 1
    proxy._last_client_id = 100
    proxy._prompt_tail = None
    monkeypatch.setattr(proxy, "_start_dispatch_threads", lambda: None)
    monkeypatch.setattr(proxy, "_get_logprob_params", lambda _req: None)
    proxy._handle_background_error = types.MethodType(lambda _self: None, proxy)
    monkeypatch.setattr(proxy, "_send_request", lambda _req: False)

    # 1. Orderly shutdown (_engine_dead=False, _fatal_error=None): raises RuntimeError, NOT EngineDeadError.
    req = GenerationRequest([1, 2, 3], SamplingParams(max_tokens=4))
    with pytest.raises(RuntimeError, match="rejected submission during shutdown") as exc_info:
        proxy.submit(req)
    assert not isinstance(exc_info.value, EngineDeadError)
    assert proxy._results == {}

    # 2. _engine_dead=True: raises EngineDeadError.
    proxy._engine_dead = True
    req_dead = GenerationRequest([1, 2, 3], SamplingParams(max_tokens=4))
    with pytest.raises(EngineDeadError):
        proxy.submit(req_dead)
    assert proxy._results == {}

    # 3. _fatal_error set (even if _engine_dead flips during _send_request): raises EngineDeadError.
    proxy._engine_dead = False
    proxy._fatal_error = None

    def _reject_and_mark_fatal(_req: object) -> bool:
        proxy._fatal_error = RuntimeError("worker crashed")
        return False

    monkeypatch.setattr(proxy, "_send_request", _reject_and_mark_fatal)
    req_fatal = GenerationRequest([1, 2, 3], SamplingParams(max_tokens=4))
    with pytest.raises(EngineDeadError, match="worker crashed"):
        proxy.submit(req_fatal)
    assert proxy._results == {}


def test_proxy_shutdown_sentinel_false_logs_warning_and_exception_completes_teardown_before_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shutdown() warns cleanly on False sentinel and completes full teardown before raising send errors."""
    import os
    import tempfile

    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod
    from tensorrt_llm.llmapi.engine_client import zmq_wire

    class _Closable:
        def __init__(self, label: str, log: list[str]) -> None:
            self._label = label
            self._log = log

        def close(self) -> None:
            self._log.append(self._label)

        def shutdown(self) -> None:
            self._log.append(self._label)

        def abandon(self) -> None:
            self._log.append(f"{self._label}:abandon")

    def _make_teardown_proxy(
        session_key: object, ipc_dir: str, closed_events: list[str], *, engine_dead: bool = False
    ) -> GenerationExecutorProxy:
        proxy = _bare_proxy()
        proxy.workers_started = True
        proxy.doing_shutdown = False
        proxy._engine_dead = engine_dead
        proxy._fatal_error = RuntimeError("rank 0 exited while idle") if engine_dead else None
        proxy._serve_engine_wire_mode = "strict"
        proxy._frontend_id = 0
        proxy._wire_session_key = session_key
        proxy._multi_frontend_ipc_dir = ipc_dir
        proxy._shutdown_event = threading.Event()
        proxy._worker_process_monitor = _Closable("monitor", closed_events)
        proxy._results = {}
        proxy.mpi_futures = []
        proxy.dispatch_result_thread = None
        proxy.rpc_client = _Closable("rpc_client", closed_events)
        proxy.request_queue = _Closable("request_queue", closed_events)
        proxy.worker_init_status_queue = _Closable("worker_init_status_queue", closed_events)
        proxy.result_queue = _Closable("result_queue", closed_events)
        proxy._resource_governor_queue = _Closable("resource_governor_queue", closed_events)
        proxy.profile_ack_queue = _Closable("profile_ack_queue", closed_events)
        proxy._owns_mpi_session = True
        proxy.mpi_session = _Closable("mpi_session", closed_events)
        proxy._error_queue = queue.Queue()
        proxy._request_sender = None
        proxy._shutdown_sentinel_error = None
        return proxy

    warnings_seen: list[str] = []
    monkeypatch.setattr(
        proxy_mod.logger, "warning", lambda msg, *_a, **_kw: warnings_seen.append(str(msg))
    )

    # 1. send_shutdown_sentinel returning False (normal & dead-while-idle): warns and finishes cleanly.
    for engine_dead in (False, True):
        closed_events: list[str] = []
        ipc_dir = tempfile.mkdtemp(prefix="trtllm_test_sentinel_false_")
        session_key = object()
        warnings_seen.clear()
        try:
            proxy = _make_teardown_proxy(
                session_key, ipc_dir, closed_events, engine_dead=engine_dead
            )
            with zmq_wire._PROXY_SEQ_LOCK:
                zmq_wire._PROXY_CONSUMED_SEQ[(session_key, 0)] = 99
            with monkeypatch.context() as mp:
                mp.setattr(worker_bridge, "send_shutdown_sentinel", lambda *_a, **_kw: False)
                proxy.shutdown()
            assert len(warnings_seen) == 1
            assert "shutdown sentinel" in warnings_seen[0]
            assert "request_queue" in closed_events
            assert "worker_init_status_queue" in closed_events
            assert "result_queue" in closed_events
            assert "profile_ack_queue" in closed_events
            assert ("mpi_session:abandon" if engine_dead else "mpi_session") in closed_events
            assert not os.path.exists(ipc_dir)
            assert proxy._multi_frontend_ipc_dir is None
            assert proxy.workers_started is False
            assert proxy._shutdown_sentinel_error is None
            with zmq_wire._PROXY_SEQ_LOCK:
                assert (session_key, 0) not in zmq_wire._PROXY_CONSUMED_SEQ
        finally:
            if os.path.exists(ipc_dir):
                os.rmdir(ipc_dir)
            zmq_wire.reset_proxy_wire_state(0, session_key=session_key)

    # 2. send_shutdown_sentinel raising RuntimeError: completes full teardown, clears deferred error,
    #    then re-raises the transport exception at the end of shutdown().
    closed_exc: list[str] = []
    ipc_dir_exc = tempfile.mkdtemp(prefix="trtllm_test_sentinel_teardown_")
    session_key_exc = object()
    try:
        proxy_exc = _make_teardown_proxy(session_key_exc, ipc_dir_exc, closed_exc)
        with zmq_wire._PROXY_SEQ_LOCK:
            zmq_wire._PROXY_CONSUMED_SEQ[(session_key_exc, 0)] = 99

        def _raise_transport(*_a: object, **_kw: object) -> bool:
            raise RuntimeError("zmq transport error")

        with monkeypatch.context() as mp:
            mp.setattr(worker_bridge, "send_shutdown_sentinel", _raise_transport)
            with pytest.raises(RuntimeError, match="zmq transport error"):
                proxy_exc.shutdown()

        assert "request_queue" in closed_exc
        assert "worker_init_status_queue" in closed_exc
        assert "result_queue" in closed_exc
        assert "profile_ack_queue" in closed_exc
        assert "mpi_session" in closed_exc
        assert not os.path.exists(ipc_dir_exc)
        assert proxy_exc._multi_frontend_ipc_dir is None
        assert proxy_exc.workers_started is False
        assert proxy_exc._shutdown_sentinel_error is None
        with zmq_wire._PROXY_SEQ_LOCK:
            assert (session_key_exc, 0) not in zmq_wire._PROXY_CONSUMED_SEQ
    finally:
        if os.path.exists(ipc_dir_exc):
            os.rmdir(ipc_dir_exc)
        zmq_wire.reset_proxy_wire_state(0, session_key=session_key_exc)


def test_proxy_pending_shm_reclaimed_on_reset_and_cleared_on_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sent request SHM is unlinked on reset_proxy_wire_state if unread, and untracked on response."""
    import os
    import struct

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import (
        RawTensor,
        ZmqFinishReason,
        ZmqStepResponse,
        ZmqStepResult,
        encode_step_responses_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    session_death = object()
    session_ok = object()

    class _RecordingRawQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    def _make_shm_request(req_id: int) -> GenerationRequest:
        # > 256 KiB inline threshold so tensor delivery selects SHM.
        n_floats = 70_000
        raw_t = RawTensor(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=(n_floats,),
            data=struct.pack("<f", 1.25) * n_floats,
        )
        return GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(multimodal_data={"image": {"pixel_values": raw_t}}),
        ).set_id(req_id)

    orig_encode = proxy_wire.encode_generation_requests

    def _force_shm_encode(*args: object, **kwargs: object) -> object:
        kwargs["delivery_pref"] = (pb.common_pb2.TENSOR_DELIVERY_SHM,)
        kwargs["max_inline_bytes"] = 0
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(proxy_wire, "encode_generation_requests", _force_shm_encode)

    created_paths: list[object] = []
    try:
        # 1. Worker dies / proxy wire state resets before any response arrives -> SHM unlinked.
        q1 = _RecordingRawQueue(key)
        req1 = _make_shm_request(6101)
        assert (
            proxy_wire.proxy_send_request(
                q1, req1, mode="strict", frontend_id=0, session_key=session_death
            )
            is True
        )
        with proxy_wire._PROXY_SEQ_LOCK:
            tracked_1 = list(proxy_wire._PROXY_PENDING_SHM[(session_death, 0)][6101])
        assert len(tracked_1) == 1
        assert isinstance(tracked_1[0], pb.common_pb2.ShmLocation)
        path_1 = wc._shm_path_for_name(tracked_1[0].name)
        created_paths.append(path_1)
        assert path_1.exists()

        proxy_wire.reset_proxy_wire_state(0, session_key=session_death)
        assert not path_1.exists()
        with proxy_wire._PROXY_SEQ_LOCK:
            assert (session_death, 0) not in proxy_wire._PROXY_PENDING_SHM

        # 2. Normal response arrives for handle -> removes tracking without prematurely unlinking.
        q2 = _RecordingRawQueue(key)
        req2 = _make_shm_request(6102)
        assert (
            proxy_wire.proxy_send_request(
                q2, req2, mode="strict", frontend_id=0, session_key=session_ok
            )
            is True
        )
        with proxy_wire._PROXY_SEQ_LOCK:
            tracked_2 = list(proxy_wire._PROXY_PENDING_SHM[(session_ok, 0)][6102])
        assert len(tracked_2) == 1
        assert isinstance(tracked_2[0], pb.common_pb2.ShmLocation)
        path_2 = wc._shm_path_for_name(tracked_2[0].name)
        created_paths.append(path_2)
        assert path_2.exists()

        step_rsp = ZmqStepResponse(
            client_id=6102,
            request_id=6102,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                output_token_ids=[[42]],
                finish_reasons=[ZmqFinishReason.NOT_FINISHED],
            ),
        )
        smsg_bytes = encode_step_responses_bytes([step_rsp], frame_seq=1)
        raw_rsp = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_bytes, key)
        decoded = proxy_wire.proxy_decode_raw_frame(
            raw_rsp, key, frontend_id=0, session_key=session_ok
        )
        assert decoded is not None and len(decoded) == 1
        with proxy_wire._PROXY_SEQ_LOCK:
            assert (session_ok, 0) not in proxy_wire._PROXY_PENDING_SHM
        # Tracking was cleared on response arrival without unlinking the simulated unread file.
        assert path_2.exists()
    finally:
        proxy_wire.reset_proxy_wire_state(0, session_key=session_death)
        proxy_wire.reset_proxy_wire_state(0, session_key=session_ok)
        for p in created_paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def test_request_sender_merges_consecutive_raw_submit_batch_frames() -> None:
    """_RequestSender merges consecutive SubmitBatch RawServeEngineFrames into one frame."""
    import os

    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import encode_generation_requests
    from tensorrt_llm.executor.zmq_wire.transport import ChannelTag, pack_raw_frame
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)

    class _BlockingRawQueue:
        def __init__(self) -> None:
            self.hmac_key = key
            self.raw_frames: list[bytes] = []
            self.first_started = threading.Event()
            self.release_first = threading.Event()

        def send_raw(self, data: bytes) -> None:
            if not self.raw_frames:
                self.first_started.set()
                self.release_first.wait(timeout=10.0)
            self.raw_frames.append(data)

    def _make_raw_submit(req_id: int, prompt: list[int], consumed_seq: int) -> RawServeEngineFrame:
        req = GenerationRequest(prompt, sampling_params=SamplingParams(max_tokens=4)).set_id(req_id)
        cmsg = encode_generation_requests([req], consumed_frame_seq=consumed_seq, strict=True)
        raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, cmsg.SerializeToString(), key)
        return RawServeEngineFrame(raw)

    raw_q = _BlockingRawQueue()
    err_q: queue.Queue[Exception] = queue.Queue()
    sender = _RequestSender(raw_q, err_q, serve_engine_wire_mode="strict")

    sender.send(_make_raw_submit(7001, [1, 2], consumed_seq=1))
    assert raw_q.first_started.wait(timeout=10.0)

    # Queue three consecutive SubmitBatch frames while the first send is blocked.
    sender.send(_make_raw_submit(7002, [3, 4], consumed_seq=2))
    sender.send(_make_raw_submit(7003, [5, 6], consumed_seq=5))
    sender.send(_make_raw_submit(7004, [7, 8], consumed_seq=4))

    raw_q.release_first.set()
    sender.close(timeout=10.0)
    assert err_q.empty()

    # First frame sent alone; the three queued frames were merged into a single signed frame.
    assert len(raw_q.raw_frames) == 2
    decoded_first = worker_decode_raw_frame(raw_q.raw_frames[0], key, strict=True)
    assert [r.id for r in decoded_first] == [7001]

    decoded_merged = worker_decode_raw_frame(raw_q.raw_frames[1], key, strict=True)
    assert [r.id for r in decoded_merged] == [7002, 7003, 7004]
    assert [list(r.prompt_token_ids) for r in decoded_merged] == [[3, 4], [5, 6], [7, 8]]


def test_proxy_shutdown_stops_dispatcher_before_closing_result_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing shutdown sentinel still stops dispatch_result_thread cleanly before closing result_queue."""
    import zmq

    from tensorrt_llm.executor.ipc import FusedIpcQueue, RawServeEngineFrame
    from tensorrt_llm.llmapi.utils import ManagedThread

    monkeypatch.setattr(GenerationExecutorProxy, "_DISPATCH_DRAIN_TIMEOUT_S", 0.05)

    class _Closable:
        def __init__(self) -> None:
            self.closed = False
            self.abandoned = False

        def abandon_on_del(self) -> None:
            self.abandoned = True

        def close(self) -> None:
            self.closed = True

    class _TrackedFusedIpcQueue(FusedIpcQueue):
        def __init__(self) -> None:
            super().__init__(
                is_server=True,
                fuse_message=False,
                socket_type=zmq.PAIR,
                recv_timeout=0.05,
                name="test_missing_sentinel_result_queue",
            )
            self.get_entered = threading.Event()
            self.close_saw_dispatcher_alive: bool | None = None
            self.close_called = False
            self._dispatcher_ref: ManagedThread | None = None

        def get(self, timeout: float | None = None) -> object:
            self.get_entered.set()
            return super().get(timeout=timeout)

        def close(self) -> None:
            self.close_called = True
            if self._dispatcher_ref is not None:
                self.close_saw_dispatcher_alive = self._dispatcher_ref.is_alive()
            super().close()

    # 1. Real FusedIpcQueue with no peer / no sentinel: bounded poll lets stop_event exit the
    #    dispatcher thread before result_queue.close() runs.
    result_queue = _TrackedFusedIpcQueue()
    dispatcher: ManagedThread | None = None
    try:
        proxy = _bare_proxy()
        proxy.workers_started = True
        proxy.doing_shutdown = True
        proxy._engine_dead = False
        proxy._fatal_error = None
        proxy._results = {}
        proxy.mpi_futures = []
        proxy._error_monitor_thread = threading.Thread()
        proxy._profile_control_executor = None
        proxy.rpc_client = None
        proxy.request_queue = _Closable()
        proxy.worker_init_status_queue = _Closable()
        proxy.result_queue = result_queue
        proxy._resource_governor_queue = None
        proxy._multi_frontend_ipc_dir = None
        proxy.profile_ack_queue = None
        proxy._serve_engine_wire_mode = "off"
        proxy._wire_session_key = None
        proxy._owns_mpi_session = False
        proxy._error_queue = queue.Queue()
        proxy._handle_background_error = lambda: None

        dispatcher = ManagedThread(
            proxy.dispatch_result_task,
            error_queue=proxy._error_queue,
            name="test_proxy_dispatch_result_thread",
        )
        result_queue._dispatcher_ref = dispatcher
        proxy.dispatch_result_thread = dispatcher
        dispatcher.start()
        assert result_queue.get_entered.wait(timeout=5.0)

        proxy.shutdown()

        assert not dispatcher.is_alive()
        assert result_queue.close_called is True
        assert result_queue.close_saw_dispatcher_alive is False
        assert proxy._error_queue.empty()
    finally:
        if dispatcher is not None and dispatcher.is_alive():
            dispatcher.stop()
            dispatcher.join(timeout=5.0)
        if not result_queue.close_called:
            if dispatcher is not None and dispatcher.is_alive():
                result_queue.abandon_on_del()
            else:
                result_queue.close()

    # 2. If a non-interruptible custom dispatcher stays alive past join timeout, shutdown()
    #    skips result_queue.close() instead of closing the socket from another thread.
    monkeypatch.setattr(GenerationExecutorProxy, "_DISPATCH_STOP_TIMEOUT_S", 0.05)

    class _StuckThread:
        def __init__(self) -> None:
            self.stopped = False

        def is_alive(self) -> bool:
            return True

        def stop(self) -> None:
            self.stopped = True

        def join(self, timeout: float | None = None) -> None:
            del timeout

    stuck_thread = _StuckThread()
    stuck_result_q = _Closable()
    proxy_stuck = _bare_proxy()
    proxy_stuck.workers_started = True
    proxy_stuck.doing_shutdown = True
    proxy_stuck._engine_dead = False
    proxy_stuck._fatal_error = None
    proxy_stuck.mpi_futures = []
    proxy_stuck._error_monitor_thread = threading.Thread()
    proxy_stuck.dispatch_result_thread = stuck_thread
    proxy_stuck._profile_control_executor = None
    proxy_stuck.rpc_client = None
    proxy_stuck.request_queue = _Closable()
    proxy_stuck.worker_init_status_queue = _Closable()
    proxy_stuck.result_queue = stuck_result_q
    proxy_stuck._resource_governor_queue = None
    proxy_stuck._multi_frontend_ipc_dir = None
    proxy_stuck.profile_ack_queue = None
    proxy_stuck._serve_engine_wire_mode = "off"
    proxy_stuck._wire_session_key = None
    proxy_stuck._owns_mpi_session = False
    proxy_stuck._handle_background_error = lambda: None

    proxy_stuck.shutdown()
    assert stuck_thread.stopped is True
    assert stuck_result_q.closed is False
    assert stuck_result_q.abandoned is True

    # 3. If _RequestSender stays alive past join timeout (e.g. blocked send_raw), shutdown()
    #    must skip request_queue.close() and call abandon_on_del() instead of closing cross-thread.
    send_entered = threading.Event()
    release_send = threading.Event()

    class _BlockedSendQueue(_Closable):
        def send_raw(self, data: bytes) -> None:
            del data
            send_entered.set()
            release_send.wait(timeout=5.0)

    blocked_req_q = _BlockedSendQueue()
    sender_err_q: queue.Queue[Exception] = queue.Queue()
    stuck_sender = _RequestSender(blocked_req_q, sender_err_q, serve_engine_wire_mode="strict")
    stuck_sender.send(RawServeEngineFrame(b"blocked"))
    assert send_entered.wait(timeout=5.0)
    try:
        monkeypatch.setattr(
            stuck_sender,
            "close",
            lambda timeout=None, send_sentinel=False: False,
        )
        proxy_req_stuck = _bare_proxy()
        proxy_req_stuck.workers_started = True
        proxy_req_stuck.doing_shutdown = True
        proxy_req_stuck._engine_dead = False
        proxy_req_stuck._fatal_error = None
        proxy_req_stuck.mpi_futures = []
        proxy_req_stuck._error_monitor_thread = threading.Thread()
        proxy_req_stuck.dispatch_result_thread = None
        proxy_req_stuck._profile_control_executor = None
        proxy_req_stuck.rpc_client = None
        proxy_req_stuck._request_sender = stuck_sender
        proxy_req_stuck.request_queue = blocked_req_q
        proxy_req_stuck.worker_init_status_queue = _Closable()
        proxy_req_stuck.result_queue = _Closable()
        proxy_req_stuck._resource_governor_queue = None
        proxy_req_stuck._multi_frontend_ipc_dir = None
        proxy_req_stuck.profile_ack_queue = None
        proxy_req_stuck._serve_engine_wire_mode = "off"
        proxy_req_stuck._wire_session_key = None
        proxy_req_stuck._owns_mpi_session = False
        proxy_req_stuck._handle_background_error = lambda: None

        proxy_req_stuck.shutdown()
        assert blocked_req_q.closed is False
        assert blocked_req_q.abandoned is True
    finally:
        release_send.set()
        if stuck_sender._thread is not None:
            with stuck_sender._cond:
                stuck_sender._closed = True
                stuck_sender._cond.notify()
            stuck_sender._thread.join(timeout=5.0)


def test_send_raw_and_send_raw_noblock_enforce_zmq_thread_safety() -> None:
    """ZeroMqQueue.send_raw and send_raw_noblock check thread affinity under TLLM_LLMAPI_ZMQ_DEBUG."""
    import zmq

    from tensorrt_llm.executor import ipc

    class _DummySocket:
        def __init__(self) -> None:
            self.sent: list[bytes] = []

        def send(self, data: bytes, flags: int = 0) -> None:
            del flags
            self.sent.append(data)

        def poll(self, timeout: int, flags: int = 0) -> int:
            del timeout, flags
            return zmq.POLLOUT

        def getsockopt(self, opt: int) -> int:
            del opt
            return 0

        def close(self) -> None:
            return None

    def _make_debug_queue() -> ipc.ZeroMqQueue:
        q = ipc.ZeroMqQueue.__new__(ipc.ZeroMqQueue)
        q._setup_done = True
        q._zmq_debug_enabled = True
        q._zmq_thread_id = None
        q.socket = _DummySocket()
        q.context = None
        q.socket_type = zmq.PUSH
        q.name = "test_raw_thread_safety"
        return q

    # 1. send_raw records the owning thread and raises on cross-thread access.
    q_raw = _make_debug_queue()
    q_raw.send_raw(b"first")
    assert q_raw._zmq_thread_id == threading.get_ident()

    raw_errors: list[BaseException] = []

    def _call_send_raw() -> None:
        try:
            q_raw.send_raw(b"second")
        except BaseException as exc:
            raw_errors.append(exc)

    t1 = threading.Thread(target=_call_send_raw)
    t1.start()
    t1.join(timeout=5.0)
    assert len(raw_errors) == 1
    assert isinstance(raw_errors[0], RuntimeError)
    assert "thread safety violation" in str(raw_errors[0])

    # 2. send_raw_noblock records the owning thread and raises on cross-thread access.
    q_nb = _make_debug_queue()
    assert q_nb.send_raw_noblock(b"first", timeout_ms=10) is True
    assert q_nb._zmq_thread_id == threading.get_ident()

    nb_errors: list[BaseException] = []

    def _call_send_raw_noblock() -> None:
        try:
            q_nb.send_raw_noblock(b"second", timeout_ms=10)
        except BaseException as exc:
            nb_errors.append(exc)

    t2 = threading.Thread(target=_call_send_raw_noblock)
    t2.start()
    t2.join(timeout=5.0)
    assert len(nb_errors) == 1
    assert isinstance(nb_errors[0], RuntimeError)
    assert "thread safety violation" in str(nb_errors[0])

    # 3. After an explicit ownership transfer (e.g. post-join handoff on shutdown), a new thread
    #    can legally claim the socket and send without a false-positive violation.
    q_nb.transfer_thread_ownership()
    assert q_nb._zmq_thread_id is None
    handoff_results: list[bool] = []

    def _call_after_transfer() -> None:
        handoff_results.append(q_nb.send_raw_noblock(b"after-transfer", timeout_ms=10))

    t3 = threading.Thread(target=_call_after_transfer)
    t3.start()
    t3.join(timeout=5.0)
    assert handoff_results == [True]
    assert q_nb._zmq_thread_id == t3.ident


def test_attached_frontend_shutdown_keeps_shm_readable_for_live_worker_and_unlinks_when_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attached frontend shutdown preserves queued SHM for a live worker and unlinks if engine is dead."""
    import os
    import struct

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import RawTensor
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    orig_encode = proxy_wire.encode_generation_requests

    def _force_shm_encode(*args: object, **kwargs: object) -> object:
        kwargs["delivery_pref"] = (pb.common_pb2.TENSOR_DELIVERY_SHM,)
        kwargs["max_inline_bytes"] = 0
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(proxy_wire, "encode_generation_requests", _force_shm_encode)

    class _RecordingRawQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    def _make_shm_request(req_id: int) -> GenerationRequest:
        n_floats = 16
        raw_t = RawTensor(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=(n_floats,),
            data=struct.pack("<f", 2.5) * n_floats,
        )
        return GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(multimodal_data={"image": {"pixel_values": raw_t}}),
        ).set_id(req_id)

    def _make_attached_frontend(
        frontend_id: int,
        session_key: object,
        raw_q: _RecordingRawQueue,
        *,
        engine_dead: bool,
    ) -> GenerationExecutorFrontendProxy:
        frontend = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
        frontend.workers_started = False
        frontend.doing_shutdown = False
        frontend._results = {}
        frontend._request_sender = None
        frontend.rpc_client = None
        frontend._worker_process_monitor = None
        frontend._frontend_id = frontend_id
        frontend._serve_engine_wire_mode = "strict"
        frontend._wire_session_key = session_key
        frontend._engine_dead = engine_dead
        frontend._fatal_error = RuntimeError("worker died") if engine_dead else None
        frontend.request_queue = raw_q
        return frontend

    session_live = object()
    session_dead = object()
    created_paths: list[Path] = []
    try:
        # 1. Live worker: attached frontend exits before worker reads the queued SHM request frame.
        #    Local tracking is released, SHM stays readable on disk, and worker decodes + unlinks it.
        q_live = _RecordingRawQueue(key)
        frontend_live = _make_attached_frontend(1, session_live, q_live, engine_dead=False)
        with proxy_wire._PROXY_SEQ_LOCK:
            proxy_wire._PROXY_CONSUMED_SEQ[(session_live, 1)] = 7
        req_live = _make_shm_request(8101)
        assert frontend_live._send_request(req_live) is True
        assert len(q_live.sent) == 1
        with proxy_wire._PROXY_SEQ_LOCK:
            tracked_live = list(proxy_wire._PROXY_PENDING_SHM[(session_live, 1)][8101])
        assert len(tracked_live) == 1
        assert isinstance(tracked_live[0], pb.common_pb2.ShmLocation)
        path_live = wc._shm_path_for_name(tracked_live[0].name)
        created_paths.append(path_live)
        assert path_live.exists()

        frontend_live.shutdown()

        with proxy_wire._PROXY_SEQ_LOCK:
            assert (session_live, 1) not in proxy_wire._PROXY_PENDING_SHM
            assert (session_live, 1) not in proxy_wire._PROXY_CONSUMED_SEQ
        assert path_live.exists()

        decoded = worker_decode_raw_frame(q_live.sent[0], key, strict=True)
        assert len(decoded) == 1
        assert isinstance(decoded[0], GenerationRequest)
        assert decoded[0].id == 8101
        assert decoded[0].multimodal_params is not None
        assert "image" in decoded[0].multimodal_params.multimodal_data
        assert not path_live.exists()

        # 2. Dead worker: attached frontend shutdown unlinks orphaned request SHM immediately.
        q_dead = _RecordingRawQueue(key)
        frontend_dead = _make_attached_frontend(2, session_dead, q_dead, engine_dead=True)
        with proxy_wire._PROXY_SEQ_LOCK:
            proxy_wire._PROXY_CONSUMED_SEQ[(session_dead, 2)] = 9
        req_dead = _make_shm_request(8102)
        assert frontend_dead._send_request(req_dead) is True
        with proxy_wire._PROXY_SEQ_LOCK:
            tracked_dead = list(proxy_wire._PROXY_PENDING_SHM[(session_dead, 2)][8102])
        assert len(tracked_dead) == 1
        assert isinstance(tracked_dead[0], pb.common_pb2.ShmLocation)
        path_dead = wc._shm_path_for_name(tracked_dead[0].name)
        created_paths.append(path_dead)
        assert path_dead.exists()

        frontend_dead.shutdown()

        with proxy_wire._PROXY_SEQ_LOCK:
            assert (session_dead, 2) not in proxy_wire._PROXY_PENDING_SHM
            assert (session_dead, 2) not in proxy_wire._PROXY_CONSUMED_SEQ
        assert not path_dead.exists()

        # 3. Early __init__ failure (out-of-range frontend_id) before _error_queue is set must not
        #    raise a secondary AttributeError during shutdown() / __del__().
        with pytest.raises(ValueError, match="out of range"):
            GenerationExecutorFrontendProxy(
                {"result_addrs": ["inproc://a", "inproc://b"]},
                frontend_id=0,
            )
        partial_frontend = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
        partial_frontend.workers_started = False
        partial_frontend.doing_shutdown = False
        partial_frontend._results = {}
        partial_frontend._request_sender = None
        partial_frontend.rpc_client = None
        partial_frontend._worker_process_monitor = None
        partial_frontend._frontend_id = 0
        partial_frontend._serve_engine_wire_mode = "off"
        partial_frontend._wire_session_key = None
        partial_frontend.shutdown()
    finally:
        proxy_wire.reset_proxy_wire_state(1, session_key=session_live)
        proxy_wire.reset_proxy_wire_state(2, session_key=session_dead)
        for path in created_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def test_request_sender_survives_merge_raw_submit_frames_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_RequestSender falls back to sending individual raw frames when merge_raw_submit_frames raises."""
    import os

    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    key = os.urandom(32)

    class _BlockingRawQueue:
        def __init__(self) -> None:
            self.hmac_key = key
            self.sent_raw: list[bytes] = []
            self.first_started = threading.Event()
            self.release_first = threading.Event()

        def send_raw(self, raw: bytes) -> None:
            if not self.sent_raw:
                self.first_started.set()
                self.release_first.wait(timeout=10.0)
            self.sent_raw.append(raw)

    def _boom_merge(_frames: object, _hmac_key: object) -> None:
        raise RuntimeError("simulated merge failure")

    warnings_seen: list[str] = []
    monkeypatch.setattr(proxy_wire, "merge_raw_submit_frames", _boom_merge)
    monkeypatch.setattr(
        proxy_mod.logger, "warning", lambda msg, *_a, **_kw: warnings_seen.append(str(msg))
    )

    q = _BlockingRawQueue()
    err_q: queue.Queue[Exception] = queue.Queue()
    sender = _RequestSender(q, err_q, serve_engine_wire_mode="strict")
    try:
        # First frame blocks the sender thread so frames 2 and 3 coalesce into a single batch.
        assert sender.send(RawServeEngineFrame(b"frame-0")) is True
        assert q.first_started.wait(timeout=5.0)
        assert sender.send(RawServeEngineFrame(b"frame-1")) is True
        assert sender.send(RawServeEngineFrame(b"frame-2")) is True
        q.release_first.set()
        sender.close(timeout=5.0)
    finally:
        q.release_first.set()

    assert err_q.empty()
    assert q.sent_raw == [b"frame-0", b"frame-1", b"frame-2"]
    assert any("sending individually" in w for w in warnings_seen)


def test_pending_shm_stores_detached_copies_and_clears_on_pickled_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_PROXY_PENDING_SHM stores detached ShmLocation copies and clears on pickled response dispatch."""
    import os
    import struct

    from tensorrt_llm.contracts.engine.v1 import bindings as pb
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import RawTensor
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    orig_encode = proxy_wire.encode_generation_requests
    captured_cmsgs: list[object] = []

    def _force_shm_encode(*args: object, **kwargs: object) -> object:
        kwargs["delivery_pref"] = (pb.common_pb2.TENSOR_DELIVERY_SHM,)
        kwargs["max_inline_bytes"] = 0
        cmsg = orig_encode(*args, **kwargs)
        captured_cmsgs.append(cmsg)
        return cmsg

    monkeypatch.setattr(proxy_wire, "encode_generation_requests", _force_shm_encode)

    class _RawCapQueue:
        def __init__(self) -> None:
            self.hmac_key = key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    class _PickledResultQueue:
        def __init__(self, items: list[object]) -> None:
            self._items = list(items)

        def get(self) -> object:
            return self._items.pop(0)

    session_key = object()
    created_paths: list[Path] = []
    try:
        n_floats = 16
        raw_t = RawTensor(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=(n_floats,),
            data=struct.pack("<f", 1.5) * n_floats,
        )
        req = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=MultimodalParams(multimodal_data={"image": {"pixel_values": raw_t}}),
        ).set_id(8201)

        req_q = _RawCapQueue()
        assert proxy_wire.proxy_send_request(
            req_q, req, mode="auto", frontend_id=0, session_key=session_key
        )
        assert len(captured_cmsgs) == 1
        orig_locs = proxy_wire.shm_locations_in(captured_cmsgs[0])
        assert len(orig_locs) == 1
        with proxy_wire._PROXY_SEQ_LOCK:
            tracked = list(proxy_wire._PROXY_PENDING_SHM[(session_key, 0)][8201])
        assert len(tracked) == 1
        assert isinstance(tracked[0], pb.common_pb2.ShmLocation)
        # Detached copy: distinct object from the protobuf submessage inside cmsg, same metadata.
        assert tracked[0] is not orig_locs[0]
        assert tracked[0].name == orig_locs[0].name
        assert tracked[0].offset == orig_locs[0].offset
        assert tracked[0].size == orig_locs[0].size

        shm_path = wc._shm_path_for_name(tracked[0].name)
        created_paths.append(shm_path)
        assert shm_path.exists()

        # Simulate a pickled response delivered through dispatch_result_task in auto mode:
        # pending SHM handle is cleared without unlinking the file.
        delivered_q: queue.Queue[object] = queue.Queue()
        pickled_rsp = SimpleNamespace(
            client_id=8201,
            request_id=8201,
            has_error=lambda: False,
            result=SimpleNamespace(is_final=True),
        )
        proxy = _bare_proxy()
        proxy._serve_engine_wire_mode = "auto"
        proxy._frontend_id = 0
        proxy._wire_session_key = session_key
        proxy._wire_decode_logged_handles = set()
        proxy._results = {8201: SimpleNamespace(queue=delivered_q)}
        proxy.result_queue = _PickledResultQueue([pickled_rsp])

        assert proxy.dispatch_result_task() is True
        assert delivered_q.get_nowait() is pickled_rsp
        assert 8201 not in proxy._results
        with proxy_wire._PROXY_SEQ_LOCK:
            assert (session_key, 0) not in proxy_wire._PROXY_PENDING_SHM
        assert shm_path.exists()
    finally:
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key)
        for path in created_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
