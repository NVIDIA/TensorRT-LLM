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
        proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.05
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
        frontend_dead = _make_attached_frontend(2, session_dead, q_dead, engine_dead=False)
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

        # Worker dies after the request was sent and before frontend shutdown.
        frontend_dead._engine_dead = True
        frontend_dead._fatal_error = RuntimeError("worker died")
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


def test_request_send_lock_wait_is_interrupted_by_shutdown_and_engine_death():
    """Callers waiting for _request_send_lock unwind promptly on shutdown or engine death."""
    import time

    from tensorrt_llm.executor.ipc import RequestSendCancelled

    proxy = _bare_proxy()
    proxy.doing_shutdown = False
    proxy._engine_dead = False
    proxy.request_queue = SimpleNamespace()
    lock = proxy._get_request_send_lock()
    lock.acquire()
    try:
        error_holder: list[BaseException] = []

        def worker():
            try:
                proxy._send_request(object())
            except BaseException as exc:
                error_holder.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        time.sleep(0.05)
        proxy._engine_dead = True
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(error_holder) == 1
        assert isinstance(error_holder[0], RequestSendCancelled)
    finally:
        lock.release()


def test_sender_close_overrun_warns_abandons_queue_and_retries_cleanly(monkeypatch):
    """When _RequestSender overruns shutdown timeout, proxy warns, abandons socket, and retries."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    release = threading.Event()
    entered = threading.Event()

    class _BlockingQueue:
        def __init__(self):
            self.abandoned = 0
            self.closed = 0
            self.transferred = 0

        def put_interruptible(self, payload, should_stop):
            entered.set()
            release.wait(timeout=5.0)

        def abandon_on_del(self):
            self.abandoned += 1

        def transfer_thread_ownership(self):
            self.transferred += 1

        def close(self):
            self.closed += 1

    blocking_q = _BlockingQueue()
    error_q: queue.Queue = queue.Queue()
    sender = _RequestSender(blocking_q, error_q, should_stop=lambda: False)
    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy.doing_shutdown = True
    proxy.request_queue = blocking_q
    proxy._request_sender = sender
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    warnings: list[str] = []
    monkeypatch.setattr(proxy_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    try:
        assert sender.send("blocked") is True
        assert entered.wait(timeout=2.0)
        # First shutdown overruns: warns, abandons queue, does NOT close socket or mark complete.
        proxy.shutdown()
        assert not proxy._shutdown_complete
        assert blocking_q.abandoned >= 1
        assert blocking_q.closed == 0
        assert warnings

        # Release the stuck send; second shutdown retries and finishes local cleanup.
        release.set()
        proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 2.0
        proxy.shutdown()
        assert proxy._shutdown_complete
        assert not sender.is_alive()
        assert blocking_q.closed == 1
    finally:
        release.set()
        sender.close(timeout=2.0)


def test_sender_close_returns_caller_sends_sentinel_when_inflight_send_cancelled():
    """If an in-flight send is cancelled before sentinel delivery, close(send_sentinel=True) returns True."""
    import time

    from tensorrt_llm.executor.ipc import RequestSendCancelled

    entered = threading.Event()
    cancel = threading.Event()

    class _CancellableQueue:
        def __init__(self):
            self.sent: list[object] = []
            self.transfers = 0

        def put_interruptible(self, payload, should_stop):
            entered.set()
            assert cancel.wait(timeout=2.0)
            raise RequestSendCancelled("cancelled in flight")

        def put_noblock(self, payload, retry=0):
            self.sent.append(payload)

        def transfer_thread_ownership(self):
            self.transfers += 1

    q = _CancellableQueue()
    error_q: queue.Queue = queue.Queue()
    sender = _RequestSender(q, error_q, should_stop=lambda: cancel.is_set())
    dropped = []
    assert sender.send(b"payload", on_drop=lambda: dropped.append(True)) is True
    assert entered.wait(timeout=2.0)

    def _trigger_cancel():
        time.sleep(0.02)
        cancel.set()

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()
    try:
        caller_must_send = sender.close(timeout=2.0, send_sentinel=True)
        assert caller_must_send is True
        assert q.transfers >= 1
        assert dropped == [True]
        assert error_q.empty()
        assert not sender.is_alive()
    finally:
        cancel.set()
        t.join(timeout=2.0)


def test_concurrent_proxy_shutdown_serializes_and_closes_socket_once():
    """Two threads calling proxy.shutdown() concurrently serialize and close request_queue once."""
    import concurrent.futures

    barrier = threading.Barrier(2)
    close_calls = 0
    close_lock = threading.Lock()

    class _CountedQueue:
        def transfer_thread_ownership(self):
            pass

        def close(self):
            nonlocal close_calls
            with close_lock:
                close_calls += 1

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy.request_queue = _CountedQueue()

    def _run():
        barrier.wait(timeout=2.0)
        proxy.shutdown()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run) for _ in range(2)]
        for fut in futs:
            fut.result(timeout=5.0)

    assert proxy._shutdown_complete is True
    assert close_calls == 1


def test_direct_send_transfers_zmq_thread_ownership_under_debug(monkeypatch):
    """Direct sends across two threads succeed under TLLM_LLMAPI_ZMQ_DEBUG=1."""
    import concurrent.futures

    import zmq

    from tensorrt_llm.executor.ipc import IpcQueue

    monkeypatch.setenv("TLLM_LLMAPI_ZMQ_DEBUG", "1")
    server = IpcQueue(is_server=True, socket_type=zmq.PUSH, name="test_direct_zmq_debug")
    peer = IpcQueue(
        server.address,
        is_server=False,
        socket_type=zmq.PULL,
        name="test_direct_zmq_debug_peer",
    )
    proxy = _bare_proxy()
    proxy._serve_engine_wire_mode = "off"
    proxy.request_queue = server
    proxy._request_sender = None
    try:
        peer.setup_lazily()
        assert proxy._send_request("from_main_thread") is True
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            assert (
                pool.submit(proxy._send_request, "from_worker_thread").result(timeout=2.0) is True
            )
        assert peer.get(timeout=2.0) == "from_main_thread"
        assert peer.get(timeout=2.0) == "from_worker_thread"
    finally:
        proxy.workers_started = False
        proxy.shutdown()
        peer.close()


def test_request_sender_stop_callback_does_not_prevent_proxy_gc():
    """_make_request_send_stop_callback() uses weakref so live _RequestSender does not pin proxy."""
    import gc
    import weakref

    class _NoopQueue:
        def put_interruptible(self, payload, should_stop):
            pass

        def transfer_thread_ownership(self):
            pass

        def close(self):
            pass

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy.request_queue = _NoopQueue()
    sender = _RequestSender(
        proxy.request_queue,
        queue.Queue(),
        should_stop=proxy._make_request_send_stop_callback(),
    )
    proxy._request_sender = sender
    assert sender.send(b"hello") is True
    proxy_ref = weakref.ref(proxy)
    try:
        del proxy
        gc.collect()
        assert proxy_ref() is None
    finally:
        sender.close(timeout=2.0)


def test_partial_init_shutdown_with_frontend_postproc_does_not_raise_attribute_error():
    """shutdown() works after _init_lifecycle() + _configure_frontend_postproc() before MPI setup."""
    from unittest.mock import MagicMock

    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy._init_lifecycle()
    proxy.workers_started = False
    proxy._request_sender = None
    proxy._frontend_postproc_pool = MagicMock()
    proxy.shutdown()
    assert proxy._frontend_postproc_pool is None
    assert proxy._shutdown_complete is True


def test_proxy_delivers_shutdown_sentinel_exactly_once_after_sender_join_timeout(monkeypatch):
    """After sender join timeout + cancelled exit, retry shutdown still sends sentinel before close."""
    from tensorrt_llm.executor.ipc import RequestSendCancelled

    entered = threading.Event()
    release = threading.Event()
    events: list[str] = []

    class _RecordingQueue:
        def put_interruptible(self, payload, should_stop):
            if payload is None:
                events.append("sentinel")
                return
            entered.set()
            assert release.wait(timeout=2.0)
            raise RequestSendCancelled("cancelled in flight")

        def put_noblock(self, payload, retry=0):
            events.append("sentinel" if payload is None else "payload")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            events.append("abandoned")

        def close(self):
            events.append("closed")

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.01
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)
    q = _RecordingQueue()
    proxy.request_queue = q
    proxy._error_queue = queue.Queue()
    sender = _RequestSender(
        q, proxy._error_queue, should_stop=proxy._make_request_send_stop_callback()
    )
    proxy._request_sender = sender

    try:
        assert sender.send(b"req") is True
        assert entered.wait(timeout=2.0)
        # pre_shutdown requests sentinel, sender join times out.
        proxy.pre_shutdown()
        assert proxy._shutdown_sentinel_pending is True
        assert "sentinel" not in events
        assert "closed" not in events

        # Sender wakes up, aborts after cancellation without sending sentinel.
        release.set()
        sender._thread.join(timeout=2.0)
        assert not sender.is_alive()
        assert sender._sentinel_attempted is False

        # Subsequent shutdown() retry must deliver sentinel ONCE before closing socket.
        proxy.shutdown()
        assert events.count("sentinel") == 1
        assert events.count("closed") == 1
        assert events.index("sentinel") < events.index("closed")
        assert proxy._shutdown_sentinel_pending is False
        assert proxy._shutdown_complete is True
    finally:
        release.set()
        sender.close(timeout=2.0)


def test_deferred_result_queue_close_races_with_dispatcher_exit_closes_once():
    """Concurrent _on_dispatch_thread_exit() and shutdown() retry close result_queue exactly once."""
    import concurrent.futures

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy._result_queue_close_deferred = True
    proxy._dispatcher_exited = False
    closes: list[str] = []
    close_lock = threading.Lock()
    barrier = threading.Barrier(2)

    class _TrackedResultQueue:
        def close(self):
            with close_lock:
                closes.append("close")

    proxy.result_queue = _TrackedResultQueue()

    def run_dispatcher_exit() -> None:
        barrier.wait(timeout=2.0)
        proxy._on_dispatch_thread_exit()

    def run_shutdown_retry() -> None:
        barrier.wait(timeout=2.0)
        proxy.shutdown()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_dispatcher_exit)
        f2 = pool.submit(run_shutdown_retry)
        f1.result(timeout=5.0)
        f2.result(timeout=5.0)

    proxy.shutdown()
    assert closes == ["close"]
    assert proxy._shutdown_complete is True


def test_launcher_local_cleanup_error_continues_closing_remaining_resources():
    """If rpc_client.close() fails during shutdown, remaining queues still close and retry works."""
    rpc_err = RuntimeError("rpc close failed")
    rpc_attempts = 0
    req_closes = 0
    res_closes = 0

    class _FlakyRpcClient:
        _closed = False

        def close(self):
            nonlocal rpc_attempts
            rpc_attempts += 1
            if rpc_attempts == 1:
                raise rpc_err
            self._closed = True

    class _CountedQueue:
        def __init__(self, kind: str):
            self.kind = kind

        def transfer_thread_ownership(self):
            pass

        def close(self):
            nonlocal req_closes, res_closes
            if self.kind == "req":
                req_closes += 1
            else:
                res_closes += 1

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy.rpc_client = _FlakyRpcClient()
    proxy.request_queue = _CountedQueue("req")
    proxy.result_queue = _CountedQueue("res")
    proxy._result_queue_close_deferred = True
    proxy._dispatcher_exited = True

    with pytest.raises(RuntimeError, match="rpc close failed"):
        proxy.shutdown()
    assert req_closes == 1
    assert res_closes == 1
    assert proxy._shutdown_complete is False

    # Retry completes RPC client close without double-closing queues.
    proxy.shutdown()
    assert rpc_attempts == 2
    assert req_closes == 1
    assert res_closes == 1
    assert proxy._shutdown_complete is True


def test_close_request_sender_atomic_handoff_when_sender_exits_after_join_timeout(monkeypatch):
    """If sender exits via RequestSendCancelled right after close() timeout, sentinel is not lost."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    events: list[str] = []

    class _Queue:
        def put_interruptible(self, payload, should_stop):
            events.append("sentinel" if payload is None else "payload")

        def put_noblock(self, payload, retry=0):
            events.append("sentinel" if payload is None else "payload")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            events.append("abandoned")

        def close(self):
            events.append("closed")

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.01
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)
    q = _Queue()
    proxy.request_queue = q
    proxy._error_queue = queue.Queue()
    sender = _RequestSender(
        q, proxy._error_queue, should_stop=proxy._make_request_send_stop_callback()
    )
    proxy._request_sender = sender

    # Simulate sender.close() timing out (returning False) while thread exits right before
    # shutdown_sentinel_state() is checked with _sentinel_attempted == False.
    def fake_close(timeout=None, *, send_sentinel=False):
        with sender._cond:
            sender._closed = True
            sender._send_sentinel = sender._send_sentinel or send_sentinel
            sender._sentinel_attempted = False
            sender._thread = None
        return False

    sender.close = fake_close  # type: ignore[method-assign]

    assert proxy._close_request_sender(send_sentinel=True) is True
    assert events == ["sentinel"]
    assert proxy._shutdown_sentinel_pending is False
    proxy.workers_started = False
    proxy._shutdown_complete = True


def test_proxy_shutdown_delivers_pending_sentinel_while_waiting_on_mpi_futures(monkeypatch):
    """Pending sentinel is delivered during mpi_futures wait as soon as sender exits."""
    import concurrent.futures
    import time

    from tensorrt_llm.executor.ipc import RequestSendCancelled
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    entered = threading.Event()
    release = threading.Event()
    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    events: list[str] = []

    class _WakeWorkerQueue:
        def put_interruptible(self, payload, should_stop):
            if payload is None:
                events.append("sentinel")
                if not worker_future.done():
                    worker_future.set_result(None)
                return
            entered.set()
            assert release.wait(timeout=2.0)
            raise RequestSendCancelled("cancelled")

        def put_noblock(self, payload, retry=0):
            if payload is None:
                events.append("sentinel")
                if not worker_future.done():
                    worker_future.set_result(None)

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            events.append("abandoned")

        def close(self):
            events.append("closed")

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = [worker_future]
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.01
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 5.0
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    q = _WakeWorkerQueue()
    proxy.request_queue = q
    proxy._error_queue = queue.Queue()
    sender = _RequestSender(
        q, proxy._error_queue, should_stop=proxy._make_request_send_stop_callback()
    )
    proxy._request_sender = sender

    try:
        assert sender.send(b"req") is True
        assert entered.wait(timeout=2.0)
        proxy.pre_shutdown()
        assert proxy._shutdown_sentinel_pending is True
        assert not worker_future.done()

        # Release sender shortly after shutdown() enters the mpi_futures wait.
        releaser = threading.Timer(0.05, release.set)
        releaser.start()
        try:
            t0 = time.monotonic()
            proxy.shutdown()
            elapsed = time.monotonic() - t0
        finally:
            releaser.cancel()

        assert elapsed < 2.0
        assert proxy._engine_dead is False
        assert events.count("sentinel") == 1
        assert events.count("closed") == 1
        assert proxy._shutdown_complete is True
    finally:
        release.set()
        sender.close(timeout=2.0)


def test_deferred_result_queue_close_failure_in_dispatcher_is_retried_by_shutdown(monkeypatch):
    """If dispatcher's deferred result_queue.close() fails, retry shutdown closes it and sweeps SHM once."""
    from tensorrt_llm.contracts.engine.v1 import wire_codec

    close_calls = 0
    swept_tokens: list[str] = []

    class _FlakyResultQueue:
        def close(self):
            nonlocal close_calls
            close_calls += 1
            if close_calls == 1:
                raise OSError("transient close failure")

    monkeypatch.setattr(wire_codec, "sweep_shm_token", swept_tokens.append)

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy._serve_engine_wire_mode = "strict"
    proxy._rank0_process_dead = True
    proxy._mpi_session_closed = True
    proxy._worker_response_shm_token = "tok-deferred-sweep"
    proxy._result_queue_close_state = "pending"
    proxy._result_queue_close_deferred = True
    proxy._dispatcher_exited = False
    proxy.result_queue = _FlakyResultQueue()

    # While dispatcher is still alive, shutdown leaves result_queue deferred and does not sweep SHM.
    proxy.shutdown()
    assert close_calls == 0
    assert swept_tokens == []
    assert proxy._shutdown_complete is False

    with pytest.raises(OSError, match="transient close failure"):
        proxy._on_dispatch_thread_exit()

    assert close_calls == 1
    assert swept_tokens == []
    assert proxy._dispatcher_exited is True
    assert proxy._result_queue_close_state == "pending"
    assert proxy._result_queue_close_deferred is True
    assert proxy._shutdown_complete is False

    proxy.shutdown()
    assert close_calls == 2
    assert swept_tokens == ["tok-deferred-sweep"]
    assert proxy._result_queue_close_state == "closed"
    assert proxy._result_queue_close_deferred is False
    assert proxy._shutdown_complete is True
    # Subsequent shutdown is idempotent and does not sweep again.
    proxy.shutdown()
    assert swept_tokens == ["tok-deferred-sweep"]


@pytest.mark.parametrize("wire_mode", ["off", "strict"])
def test_proxy_shutdown_retries_sentinel_after_transient_hwm_failure(monkeypatch, wire_mode: str):
    """Transient sentinel delivery failure (zmq.Again or proto False) retries during mpi_futures wait."""
    import concurrent.futures
    import time

    import zmq

    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    attempts = 0

    class _FlakySentinelQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                if attempts == 1:
                    raise zmq.Again("HWM full")
                if not worker_future.done():
                    worker_future.set_result(None)

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    if wire_mode == "strict":

        def fake_proto_sentinel(request_queue, *, strict=False, **_kwargs):
            del request_queue, strict
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return False
            if not worker_future.done():
                worker_future.set_result(None)
            return True

        monkeypatch.setattr(worker_bridge, "send_shutdown_sentinel", fake_proto_sentinel)
        monkeypatch.setattr(worker_bridge, "dump_wire_stats_if_configured", lambda: None)

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = wire_mode
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = [worker_future]
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _FlakySentinelQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 5.0
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t0 = time.monotonic()
    proxy.shutdown()
    assert time.monotonic() - t0 < 2.0
    assert attempts == 2
    assert proxy._engine_dead is False
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True


@pytest.mark.parametrize("wire_mode", ["off", "strict"])
def test_proxy_shutdown_retries_sentinel_with_empty_mpi_futures(monkeypatch, wire_mode: str):
    """Remote MPI sessions (empty mpi_futures) still retry transient sentinel failures before closing."""
    import time

    import zmq

    from tensorrt_llm.executor.zmq_wire import worker_bridge
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    closed = False

    class _FlakyRemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                if attempts == 1:
                    raise zmq.Again("HWM full")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal closed
            closed = True

    if wire_mode == "strict":

        def fake_proto_sentinel(request_queue, *, strict=False, **_kwargs):
            del request_queue, strict
            nonlocal attempts
            attempts += 1
            return attempts >= 2

        monkeypatch.setattr(worker_bridge, "send_shutdown_sentinel", fake_proto_sentinel)
        monkeypatch.setattr(worker_bridge, "dump_wire_stats_if_configured", lambda: None)

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = wire_mode
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _FlakyRemoteQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 1.0
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t0 = time.monotonic()
    proxy.shutdown()
    assert time.monotonic() - t0 < 2.0
    assert attempts == 2
    assert closed is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True


def test_proxy_shutdown_pickle_sentinel_transport_error_completes_teardown_and_raises(monkeypatch):
    """Unexpected transport errors on pickle sentinel send are not swallowed as transient HWM retries."""
    import concurrent.futures
    import time

    import zmq

    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    closed = False
    worker_future: concurrent.futures.Future = concurrent.futures.Future()

    class _BrokenPickleQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                raise zmq.ZMQError(zmq.ENOTSOCK, "socket broken")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal closed
            closed = True

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = [worker_future]
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _BrokenPickleQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.1
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t0 = time.monotonic()
    with pytest.raises(zmq.ZMQError, match="socket broken"):
        proxy.shutdown()
    assert time.monotonic() - t0 < 1.0
    assert attempts == 1
    assert closed is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True


def test_proxy_shutdown_abort_transport_error_completes_teardown_and_raises(monkeypatch):
    """A transport error while aborting in-flight requests in pre_shutdown must not skip teardown."""
    import zmq

    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    closed = False
    sentinel_sent = False

    class _AbortFailingQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal sentinel_sent
            if payload is None:
                sentinel_sent = True
                return
            raise zmq.ZMQError(zmq.ENOTSOCK, "abort socket broken")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal closed
            closed = True

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {1: SimpleNamespace(abort=lambda: proxy.abort_request(1))}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _AbortFailingQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    with pytest.raises(zmq.ZMQError, match="abort socket broken"):
        proxy.shutdown()
    assert sentinel_sent is True
    assert closed is True
    assert proxy.workers_started is False
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("sender_stuck", [False, True])
def test_proxy_shutdown_remote_mpi_sentinel_exhaustion_closes_or_raises_if_sender_stuck(
    monkeypatch, sender_stuck
):
    """Remote MPI bounded sentinel exhaustion settles quit without cross-call retry.

    - When rank 0 never connects and no sender thread holds the lane, the first
      shutdown() logs the error, closes request_queue, and completes; a second
      shutdown() returns immediately without retrying.
    - When a sender thread still holds the lane, the first shutdown() raises
      TimeoutError, and the next call closes the lane immediately once the
      sender exits without burning another remote sentinel retry window.
    """
    import time

    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    events: list[str] = []
    logged_errors: list[str] = []
    sender_alive = sender_stuck

    class _FlakyRemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                raise zmq.Again("peer not connected")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            events.append("request_queue_abandoned")

        def close(self):
            events.append("request_queue_closed")

    class _StuckSender:
        def close(self, timeout=None, *, send_sentinel=True):
            del timeout, send_sentinel
            return False

        def is_alive(self):
            return sender_alive

        def consume_shutdown_sentinel_error(self):
            return None

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._remote_worker_dead = False
    proxy._rank0_process_identity = None
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _FlakyRemoteQueue()
    proxy._request_sender = _StuckSender() if sender_stuck else None  # type: ignore[assignment]
    proxy.result_queue = None
    proxy.worker_init_status_queue = SimpleNamespace(close=lambda: events.append("aux_closed"))
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.12
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)
    monkeypatch.setattr(
        proxy_module.logger,
        "error",
        lambda msg, *a, **kw: logged_errors.append(str(msg)),
    )

    if not sender_stuck:
        proxy.shutdown()
        assert attempts >= 2
        assert any(
            "Remote MPI shutdown sentinel could not be delivered" in m for m in logged_errors
        )
        assert "aux_closed" in events
        assert events.count("request_queue_closed") == 1
        assert proxy._shutdown_sentinel_pending is False
        assert proxy._request_queue_closed is True
        assert proxy.workers_started is False
        assert proxy._shutdown_complete is True

        # Second shutdown() returns at once without spending another retry budget.
        attempts_after_first = attempts
        t0 = time.monotonic()
        proxy.shutdown()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05
        assert attempts == attempts_after_first
        assert events.count("request_queue_closed") == 1
    else:
        with pytest.raises(TimeoutError, match="Remote MPI shutdown sentinel"):
            proxy.shutdown()
        assert any(
            "Remote MPI shutdown sentinel could not be delivered" in m for m in logged_errors
        )
        assert "aux_closed" in events
        assert "request_queue_abandoned" in events
        assert "request_queue_closed" not in events
        assert proxy._shutdown_sentinel_pending is False
        assert proxy._request_queue_closed is False
        assert proxy.workers_started is False
        assert proxy._shutdown_complete is False

        # Once the stuck sender exits, retry closes the lane immediately without retrying sentinel.
        attempts_after_first = attempts
        sender_alive = False
        t0 = time.monotonic()
        proxy.shutdown()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05
        assert attempts == attempts_after_first
        assert events.count("request_queue_closed") == 1
        assert proxy._request_queue_closed is True
        assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_remote_mpi_sentinel_retry_stops_on_worker_death(monkeypatch):
    """Remote sentinel retry polls check_worker_error() and stops immediately on worker death."""
    import time

    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    death_polls = 0
    events: list[str] = []

    class _UnwritableRemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                raise zmq.Again("peer gone")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            events.append("request_queue_closed")

    def fake_check_worker_error():
        nonlocal death_polls
        death_polls += 1
        # Report worker death between retry attempts while request_queue stays unwritable.
        if death_polls >= 2:
            return RuntimeError("remote rank 0 exited")
        return None

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.abandon = lambda: events.append("session_abandoned")  # type: ignore[method-assign]
    remote_session.check_worker_error = fake_check_worker_error  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _UnwritableRemoteQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 5.0
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="remote rank 0 exited"):
        proxy.shutdown()
    elapsed = time.monotonic() - t0
    # Stopped as soon as check_worker_error() reported death, well under the 5s retry budget.
    assert elapsed < 1.0
    assert death_polls >= 2
    assert attempts >= 2
    assert proxy._engine_dead is True
    assert "request_queue_closed" in events
    assert "session_abandoned" in events
    assert proxy._request_queue_closed is True
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_remote_mpi_sentinel_retry_transport_error_raises(monkeypatch):
    """Non-transient transport error during remote retry beats later service close error and does not leak."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    admin_closes = 0
    events: list[str] = []

    class _RemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                if attempts == 1:
                    raise zmq.Again("HWM full")
                raise zmq.ZMQError(zmq.ENOTSOCK, "transport broken on retry")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            events.append("request_queue_closed")

    class _FlakyAdminClient:
        def close(self):
            nonlocal admin_closes
            admin_closes += 1
            events.append("admin_close")
            if admin_closes == 1:
                raise RuntimeError("admin close failed")

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _RemoteQueue()
    proxy._request_sender = None
    proxy._proto_admin_client = _FlakyAdminClient()
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.2
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    # Attempt 1 in pre_shutdown hits zmq.Again; attempt 2 in _retry_remote_shutdown_sentinel
    # raises zmq.ZMQError. Independent cleanup continues even when admin close also fails,
    # and the caller receives the earlier transport error.
    with pytest.raises(zmq.ZMQError, match="transport broken on retry"):
        proxy.shutdown()
    assert attempts == 2
    assert admin_closes == 1
    assert "admin_close" in events
    assert "request_queue_closed" in events
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_sentinel_error is None
    assert proxy._request_queue_closed is True
    assert proxy._shutdown_complete is False

    # Retry completes remaining cleanup (admin close succeeds) without surfacing a stale transport error.
    proxy.shutdown()
    assert admin_closes == 2
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_concurrent_shutdown_does_not_close_request_lane_before_pre_shutdown_queues_quit(
    monkeypatch,
):
    """Concurrent shutdown() cannot close request_queue before pre_shutdown() queues quit."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    events: list[str] = []
    paused_after_doing_shutdown = threading.Event()
    resume_pre_shutdown = threading.Event()
    queue_closed = False

    class _TrackingRequestQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            assert not queue_closed, "quit attempted on closed request_queue"
            if payload is None:
                events.append("quit_delivered")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed
            queue_closed = True
            events.append("request_queue_closed")

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _TrackingRequestQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    orig_abort = proxy._abort_all_requests
    resume_wait_results: list[bool] = []

    def pause_in_pre_shutdown():
        paused_after_doing_shutdown.set()
        resume_wait_results.append(resume_pre_shutdown.wait(timeout=2.0))
        orig_abort()

    proxy._abort_all_requests = pause_in_pre_shutdown  # type: ignore[method-assign]

    t_pre = threading.Thread(target=proxy.pre_shutdown)
    t_pre.start()
    try:
        assert paused_after_doing_shutdown.wait(timeout=2.0)
        assert proxy.doing_shutdown is True
        # Concurrent shutdown runs while pre_shutdown is paused after setting doing_shutdown.
        proxy.shutdown()
        assert events == ["quit_delivered", "request_queue_closed"]
        assert proxy._shutdown_complete is True
    finally:
        resume_pre_shutdown.set()
        t_pre.join(timeout=2.0)
    assert not t_pre.is_alive()
    assert resume_wait_results == [True]
    # Resuming pre_shutdown must not attempt to write to the closed request_queue.
    assert events == ["quit_delivered", "request_queue_closed"]


@pytest.mark.cpu_only
def test_proxy_shutdown_waits_for_admission_lock_before_reading_doing_shutdown(monkeypatch):
    """Concurrent shutdown() cannot observe doing_shutdown=True before _shutdown_sentinel_pending=True."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    paused_between_flags = threading.Event()
    resume_pre = threading.Event()
    shutdown_waiting_on_lock = threading.Event()
    events: list[str] = []
    sync_results: list[bool] = []
    shutdown_thread_id: list[int] = []

    class _ObservableLock:
        def __init__(self):
            self._lock = threading.Lock()

        def acquire(self, *args, **kwargs):
            return self._lock.acquire(*args, **kwargs)

        def release(self):
            return self._lock.release()

        def __enter__(self):
            if (
                shutdown_thread_id
                and threading.get_ident() == shutdown_thread_id[0]
                and not shutdown_waiting_on_lock.is_set()
            ):
                assert not self._lock.acquire(blocking=False)
                shutdown_waiting_on_lock.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()
            return False

    class _TrackingRequestQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            if payload is None:
                events.append("quit_delivered")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            events.append("request_queue_closed")

    class _PausingProxy(GenerationExecutorProxy):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name == "doing_shutdown" and value is True:
                paused_between_flags.set()
                sync_results.append(resume_pre.wait(timeout=2.0))

    proxy = _PausingProxy.__new__(_PausingProxy)
    proxy._admission_lock = _ObservableLock()  # type: ignore[assignment]
    proxy.workers_started = True
    proxy.doing_shutdown = False
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._thinking_requests = {}
    proxy._thinking_lock = threading.Lock()
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _TrackingRequestQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    def run_shutdown():
        shutdown_thread_id.append(threading.get_ident())
        proxy.shutdown()

    t_pre = threading.Thread(target=proxy.pre_shutdown)
    t_shut = threading.Thread(target=run_shutdown)
    t_pre.start()
    try:
        assert paused_between_flags.wait(timeout=2.0)
        t_shut.start()
        # Deterministically wait until shutdown() is blocked acquiring admission_lock.
        assert shutdown_waiting_on_lock.wait(timeout=2.0)
        assert events == []
    finally:
        resume_pre.set()
        t_pre.join(timeout=2.0)
        t_shut.join(timeout=2.0)
    assert not t_pre.is_alive()
    assert not t_shut.is_alive()
    assert sync_results == [True]
    assert events == ["quit_delivered", "request_queue_closed"]
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_concurrent_pre_shutdown_transport_error_is_not_lost_by_shutdown(monkeypatch):
    """Transport error recorded under request_send_lock is surfaced even if pre_shutdown pauses right after."""
    import zmq

    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    paused_after_lock_release = threading.Event()
    resume_pre = threading.Event()
    sync_results: list[bool] = []
    closed = False

    class _PausingSendLock:
        def __init__(self):
            self._lock = threading.Lock()
            self._pause_next_release = False

        def acquire(self, *args, **kwargs):
            return self._lock.acquire(*args, **kwargs)

        def release(self):
            should_pause = self._pause_next_release
            self._pause_next_release = False
            self._lock.release()
            if should_pause:
                paused_after_lock_release.set()
                sync_results.append(resume_pre.wait(timeout=2.0))

        def __enter__(self):
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self.release()
            return False

    send_lock = _PausingSendLock()

    class _BrokenQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            if payload is None:
                send_lock._pause_next_release = True
                raise zmq.ZMQError(zmq.ENOTSOCK, "broken right before lock release")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal closed
            closed = True

    proxy = _bare_proxy()
    proxy._request_send_lock = send_lock  # type: ignore[assignment]
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _BrokenQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t_pre = threading.Thread(target=proxy.pre_shutdown)
    t_pre.start()
    try:
        assert paused_after_lock_release.wait(timeout=2.0)
        # Concurrent shutdown() runs while pre_shutdown is paused after releasing
        # request_send_lock and before entering its except block.
        with pytest.raises(zmq.ZMQError, match="broken right before lock release"):
            proxy.shutdown()
        assert closed is True
        assert proxy._shutdown_complete is True
    finally:
        resume_pre.set()
        t_pre.join(timeout=2.0)
    assert not t_pre.is_alive()
    assert sync_results == [True]
    # Resuming pre_shutdown must not re-store the already-consumed error.
    assert proxy._shutdown_sentinel_error is None
    proxy.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("errno", ["ENOTSOCK", "ETERM"])
@pytest.mark.parametrize("use_sender", [False, True])
def test_proxy_shutdown_strict_permanent_transport_error_raises_immediately(
    monkeypatch, errno, use_sender
):
    """Strict-mode ZeroMqQueue.send_raw_noblock propagates ENOTSOCK/ETERM once (direct & live _RequestSender)."""
    import time

    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    err_code = getattr(zmq, errno)
    warmup_sent = threading.Event()
    fail_next = not use_sender
    sentinel_send_calls = 0
    sender_thread_ids: list[int] = []
    sentinel_thread_ids: list[int] = []
    closed = False

    q = object.__new__(ZeroMqQueue)
    q.socket = object()
    q.name = "strict_request_queue"
    q.hmac_key = b"k" * 32
    q.setup_lazily = lambda: None  # type: ignore[method-assign]
    q._check_thread_safety = lambda: None  # type: ignore[method-assign]
    q.transfer_thread_ownership = lambda: None  # type: ignore[method-assign]
    q.abandon_on_del = lambda: None  # type: ignore[method-assign]

    def fake_send_data(data, flags=0):
        del data, flags
        nonlocal sentinel_send_calls
        if not fail_next:
            sender_thread_ids.append(threading.get_ident())
            warmup_sent.set()
            return
        sentinel_send_calls += 1
        sentinel_thread_ids.append(threading.get_ident())
        raise zmq.ZMQError(err_code, f"strict {errno}")

    def fake_close():
        nonlocal closed
        closed = True

    q._send_data = fake_send_data  # type: ignore[method-assign]
    q.close = fake_close  # type: ignore[method-assign]

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "strict"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = q
    if use_sender:
        sender = _RequestSender(
            q,
            proxy._error_queue,
            serve_engine_wire_mode="strict",
            should_stop=proxy._make_request_send_stop_callback(),
        )
        proxy._request_sender = sender
        assert sender.send(proxy_module.RawServeEngineFrame(b"warmup")) is True
        assert warmup_sent.wait(timeout=2.0)
        assert len(sender_thread_ids) == 1
        assert sender_thread_ids[0] != threading.get_ident()
        fail_next = True
    else:
        proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 5.0
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    t0 = time.monotonic()
    with pytest.raises(zmq.ZMQError) as exc_info:
        proxy.shutdown()
    assert time.monotonic() - t0 < 1.0
    assert exc_info.value.errno == err_code
    assert sentinel_send_calls == 1
    if use_sender:
        assert sentinel_thread_ids == sender_thread_ids
    else:
        assert sentinel_thread_ids == [threading.get_ident()]
    assert closed is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_sender_sentinel_error_survives_error_monitor_drain(monkeypatch):
    """Background _RequestSender sentinel error is still surfaced if error monitor drains _error_queue."""
    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    warmup_sent = threading.Event()
    fail_next = False
    closed = False

    q = object.__new__(ZeroMqQueue)
    q.socket = object()
    q.name = "strict_request_queue"
    q.hmac_key = b"k" * 32
    q.setup_lazily = lambda: None  # type: ignore[method-assign]
    q._check_thread_safety = lambda: None  # type: ignore[method-assign]
    q.transfer_thread_ownership = lambda: None  # type: ignore[method-assign]
    q.abandon_on_del = lambda: None  # type: ignore[method-assign]

    def fake_send_data(data, flags=0):
        del data, flags
        if not fail_next:
            warmup_sent.set()
            return
        raise zmq.ZMQError(zmq.ENOTSOCK, "sender thread sentinel ENOTSOCK")

    def fake_close():
        nonlocal closed
        closed = True

    q._send_data = fake_send_data  # type: ignore[method-assign]
    q.close = fake_close  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "strict"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = q
    sender = _RequestSender(
        q,
        proxy._error_queue,
        serve_engine_wire_mode="strict",
        should_stop=proxy._make_request_send_stop_callback(),
    )
    proxy._request_sender = sender
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    assert sender.send(proxy_module.RawServeEngineFrame(b"warmup")) is True
    assert warmup_sent.wait(timeout=2.0)
    fail_next = True

    proxy.pre_shutdown()
    # Simulate a racing error monitor thread draining _error_queue into _fatal_error
    # before shutdown() enters _drain_background_error_for_shutdown().
    drained = proxy._error_queue.get_nowait()
    assert isinstance(drained, zmq.ZMQError)
    proxy._fatal_error = drained
    assert proxy._error_queue.empty()

    with pytest.raises(zmq.ZMQError, match="sender thread sentinel ENOTSOCK"):
        proxy.shutdown()
    assert closed is True
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_remote_mpi_late_sender_exit_preserves_retry(monkeypatch):
    """Late _RequestSender exit under Remote MPI HWM keeps request_queue & wire sequence state for retry."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    peer_writable = False
    sender_exited = False
    reset_calls = 0
    events: list[str] = []

    class _LateExitSender:
        def __init__(self):
            self._closed = False

        def is_alive(self) -> bool:
            return not sender_exited

        def close(self, *, timeout=None, send_sentinel=False) -> bool:
            del timeout, send_sentinel
            self._closed = True
            return sender_exited

        def shutdown_sentinel_state(self):
            return (not sender_exited, sender_exited)

        def consume_sentinel_error(self):
            return None

    class _BackpressuredRemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            if payload is None:
                if not peer_writable:
                    raise zmq.Again("HWM full")
                events.append("sentinel_delivered")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            events.append("request_queue_abandoned")

        def close(self):
            events.append("request_queue_closed")

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _BackpressuredRemoteQueue()
    proxy._request_sender = _LateExitSender()  # type: ignore[assignment]
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.08
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    orig_retry = proxy._retry_remote_shutdown_sentinel

    def retry_then_sender_exits():
        nonlocal sender_exited
        err = orig_retry()
        # Sender exits right after remote retry budget is exhausted, just before _close_request_lane().
        sender_exited = True
        return err

    def spy_reset_wire_state(*, unlink_pending_shm=True):
        del unlink_pending_shm
        nonlocal reset_calls
        reset_calls += 1

    proxy._retry_remote_shutdown_sentinel = retry_then_sender_exits  # type: ignore[method-assign]
    proxy._reset_proxy_wire_state = spy_reset_wire_state  # type: ignore[method-assign]

    proxy.shutdown()
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._request_queue_closed is True
    assert proxy._shutdown_complete is True
    assert events.count("request_queue_closed") == 1
    assert reset_calls == 1

    # Subsequent shutdown() is a no-op.
    proxy._retry_remote_shutdown_sentinel = orig_retry  # type: ignore[method-assign]
    proxy.shutdown()
    assert events.count("request_queue_closed") == 1
    assert reset_calls == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "scenario",
    [
        "live_local_error",
        "remote_rank1_death_then_rank0_exits",
        "rank0_confirmed_dead_before_shutdown",
        "rank0_sigkilled_without_remote_death_notice",
    ],
)
def test_proxy_shutdown_remote_mpi_unlinks_request_shm_and_defers_response_shm(
    monkeypatch, scenario
):
    """Strict-mode Remote MPI unlinks unread request SHM at shutdown and defers response SHM until rank 0 exits.

    Exercises real ``_register_worker_processes`` under ``RemoteMpiCommSessionClient`` where
    ``_can_monitor_worker_processes()`` is False, proving:
    - Unread request SHM is unlinked immediately at shutdown so proxy-PID segments cannot leak
      in ``/dev/shm`` if rank 0 outlives this process.
    - Live rank 0 preserves worker response SHM and parks its token for deferred reclamation.
    - Non-zero rank death with successful sentinel still polls ``check_worker_error()``,
      surfaces remote death, preserves response SHM while rank 0 is alive, and sweeps it once
      rank 0 exits.
    - Confirmed rank-0 exit before shutdown reclaims request + response SHM immediately.
    - Confirmed rank-0 exit even WITHOUT a RemoteWorkerDeath notice stops sentinel retries,
      closes request_queue, and reclaims unread request + response SHM immediately.
    """
    import subprocess
    import sys
    import time
    import uuid

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    shm_name = f"{wc._SHM_DEFAULT_PREFIX}remote_{uuid.uuid4().hex[:12]}"
    shm_path = wc._shm_path_for_name(shm_name)
    shm_path.write_bytes(b"x" * 64)
    session_key = object()
    state_key = proxy_wire._seq_state_key(0, session_key=session_key)
    proxy_wire._track_pending_shm(
        state_key,
        42,
        [proxy_wire.pb.common_pb2.ShmLocation(name=shm_name, offset=0, size=64)],
    )

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        rank0_identity = capture_worker_process_identity(rank=0, pid=child.pid)
        assert rank0_identity.start_time is not None
        if scenario in (
            "rank0_confirmed_dead_before_shutdown",
            "rank0_sigkilled_without_remote_death_notice",
        ):
            child.terminate()
            child.wait(timeout=5)

        queue_closed = False

        class _StrictRemoteQueue:
            hmac_key = b"k" * 32

            def send_raw_interruptible(self, payload, should_stop):
                del payload, should_stop

            def send_raw_noblock(self, payload, timeout_ms=0, *, raise_on_transport_error=False):
                del payload, timeout_ms, raise_on_transport_error
                # Sentinel succeeds in live_local_error and remote_rank1_death_then_rank0_exits,
                # and stays backpressured in both rank-0-dead scenarios.
                return scenario not in (
                    "rank0_confirmed_dead_before_shutdown",
                    "rank0_sigkilled_without_remote_death_notice",
                )

            def transfer_thread_ownership(self):
                pass

            def abandon_on_del(self):
                pass

            def close(self):
                nonlocal queue_closed
                queue_closed = True

        death_checks = 0

        def fake_check_worker_error():
            nonlocal death_checks
            death_checks += 1
            if scenario == "remote_rank1_death_then_rank0_exits":
                return RuntimeError("remote rank 1 died while rank 0 still draining")
            if scenario == "rank0_confirmed_dead_before_shutdown":
                return RuntimeError("remote rank 0 dead")
            return None

        remote_session = object.__new__(RemoteMpiCommSessionClient)
        remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
        remote_session.abandon = lambda: None  # type: ignore[method-assign]
        remote_session.check_worker_error = fake_check_worker_error  # type: ignore[method-assign]

        proxy = _bare_proxy()
        proxy.workers_started = True
        proxy._engine_dead = False
        proxy._remote_worker_dead = False
        proxy._rank0_process_dead = False
        proxy._rank0_process_identity = None
        proxy._fatal_error = None
        proxy._error_queue = queue.Queue()
        if scenario == "live_local_error":
            # A local background error drained during shutdown unlinks unread request SHM
            # immediately while preserving worker response SHM while rank 0 is still alive.
            proxy._error_queue.put_nowait(RuntimeError("local dispatch warning"))
        proxy._serve_engine_wire_mode = "strict"
        proxy._frontend_id = 0
        proxy._num_frontends = 1
        proxy._wire_session_key = session_key
        response_shm_token = f"resp_{uuid.uuid4().hex[:12]}"
        response_shm_name = f"{wc._SHM_DEFAULT_PREFIX}{response_shm_token}_0"
        response_shm_path = wc._shm_path_for_name(response_shm_name)
        response_shm_path.write_bytes(b"r" * 64)
        proxy._worker_response_shm_token = response_shm_token
        proxy._results = {}
        proxy._worker_process_monitor = SimpleNamespace(
            register=lambda _ids: (_ for _ in ()).throw(
                AssertionError("RemoteMpiCommSessionClient must not register monitor")
            ),
            close=lambda: None,
        )
        proxy.mpi_futures = []
        proxy.mpi_session = remote_session
        proxy._owns_mpi_session = True
        assert proxy._can_monitor_worker_processes() is False
        proxy._register_worker_processes((proxy.READY_SIGNAL, None, [rank0_identity]))
        assert proxy._rank0_process_identity == rank0_identity

        proxy.request_queue = _StrictRemoteQueue()
        proxy._request_sender = None
        proxy.result_queue = None
        proxy.worker_stats_queue = None
        proxy.kv_cache_events_queue = None
        proxy.dispatch_result_thread = None
        proxy.dispatch_stats_thread = None
        proxy.dispatch_kv_cache_events_thread = None
        proxy._frontend_postproc_pool = None
        proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
        proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.05
        monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

        if scenario == "rank0_confirmed_dead_before_shutdown":
            with pytest.raises(RuntimeError, match="remote rank 0 dead"):
                proxy.shutdown()
            assert proxy._shutdown_complete is True
            assert proxy._remote_worker_dead is True
            assert proxy._rank0_process_dead is True
            assert queue_closed is True
            assert not shm_path.exists()
            assert not response_shm_path.exists()
        elif scenario == "rank0_sigkilled_without_remote_death_notice":
            # Remote server did not forward RemoteWorkerDeath, yet local /proc confirms
            # rank 0 exited: shutdown stops retrying sentinel without TimeoutError,
            # closes request_queue, and unlinks unread request + response SHM immediately.
            proxy.shutdown()
            assert proxy._shutdown_complete is True
            assert proxy._remote_worker_dead is False
            assert proxy._rank0_process_dead is True
            assert proxy._shutdown_sentinel_pending is False
            assert queue_closed is True
            assert not shm_path.exists()
            assert not response_shm_path.exists()
        elif scenario == "remote_rank1_death_then_rank0_exits":
            # Sentinel succeeded, yet shutdown() still polls check_worker_error(),
            # surfaces remote death, unlinks unread request SHM immediately, and
            # preserves worker response SHM while rank 0 is still alive.
            with pytest.raises(
                RuntimeError, match="remote rank 1 died while rank 0 still draining"
            ):
                proxy.shutdown()
            assert death_checks >= 1
            assert proxy._shutdown_complete is True
            assert proxy._remote_worker_dead is True
            assert not shm_path.exists()
            assert response_shm_path.exists()
            assert rank0_identity in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
            # Once the remote server aborts rank 0, the event-driven daemon reaper
            # automatically sweeps deferred response SHM without any manual reap call.
            child.terminate()
            child.wait(timeout=5)
            deadline = time.monotonic() + 5.0
            while (
                response_shm_path.exists()
                or rank0_identity in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
            ) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not response_shm_path.exists()
            assert rank0_identity not in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
        else:
            with pytest.raises(RuntimeError, match="local dispatch warning"):
                proxy.shutdown()
            assert death_checks >= 1
            assert proxy._shutdown_complete is True
            assert proxy._remote_worker_dead is False
            assert not shm_path.exists()
            assert response_shm_path.exists()
            assert rank0_identity in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
            # Once rank 0 exits later, response SHM is automatically swept too.
            child.terminate()
            child.wait(timeout=5)
            deadline = time.monotonic() + 5.0
            while (
                response_shm_path.exists()
                or rank0_identity in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
            ) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not response_shm_path.exists()
            assert rank0_identity not in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key, unlink_pending_shm=False)
        proxy_wire.reap_deferred_pending_shm()
        shm_path.unlink(missing_ok=True)
        response_shm_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    ["before_lane", "during_aux", "during_session", "late_delivery", "aux_failure_with_exit"],
)
def test_proxy_shutdown_late_local_rank0_exit_clears_stale_sentinel_timeout(monkeypatch, case):
    """Late rank-0 exit or sentinel delivery after timeout finishes cleanup without losing real errors."""
    import subprocess
    import sys
    import uuid

    import zmq

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    shm_name = f"{wc._SHM_DEFAULT_PREFIX}late_rank0_{uuid.uuid4().hex[:12]}"
    shm_path = wc._shm_path_for_name(shm_name)
    shm_path.write_bytes(b"z" * 64)
    response_shm_token = f"late_resp_{uuid.uuid4().hex[:12]}"
    response_shm_name = f"{wc._SHM_DEFAULT_PREFIX}{response_shm_token}_0"
    response_shm_path = wc._shm_path_for_name(response_shm_name)
    response_shm_path.write_bytes(b"r" * 64)
    session_key = object()
    state_key = proxy_wire._seq_state_key(0, session_key=session_key)
    proxy_wire._track_pending_shm(
        state_key,
        77,
        [proxy_wire.pb.common_pb2.ShmLocation(name=shm_name, offset=0, size=64)],
    )

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        rank0_identity = capture_worker_process_identity(rank=0, pid=child.pid)
        assert rank0_identity.start_time is not None
        queue_closed = False

        class _AlwaysBusyQueue:
            hmac_key = b"k" * 32

            def put_noblock(self, obj, retry=0):
                del obj, retry
                raise zmq.Again()

            def send_raw_interruptible(self, payload, should_stop):
                del payload, should_stop

            def send_raw_noblock(self, payload, timeout_ms=0, *, raise_on_transport_error=False):
                del payload, timeout_ms, raise_on_transport_error
                return False

            def transfer_thread_ownership(self):
                pass

            def abandon_on_del(self):
                pass

            def close(self):
                nonlocal queue_closed
                queue_closed = True

        remote_session = object.__new__(RemoteMpiCommSessionClient)
        remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
        remote_session.abandon = lambda: None  # type: ignore[method-assign]
        remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

        proxy = _bare_proxy()
        proxy.workers_started = True
        proxy.doing_shutdown = False
        proxy._shutdown_sentinel_pending = False
        proxy._serve_engine_wire_mode = "strict"
        proxy._frontend_id = 0
        proxy._num_frontends = 1
        proxy._wire_session_key = session_key
        proxy._worker_response_shm_token = response_shm_token
        proxy._engine_dead = False
        proxy._remote_worker_dead = False
        proxy._rank0_process_dead = False
        proxy._rank0_process_identity = rank0_identity
        proxy._fatal_error = None
        proxy._error_queue = queue.Queue()
        proxy._results = {}
        proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
        proxy.mpi_futures = []
        proxy.mpi_session = remote_session
        proxy._owns_mpi_session = True
        proxy.request_queue = _AlwaysBusyQueue()
        proxy._request_sender = None
        proxy.result_queue = None
        proxy.worker_stats_queue = None
        proxy.kv_cache_events_queue = None
        proxy.dispatch_result_thread = None
        proxy.dispatch_stats_thread = None
        proxy.dispatch_kv_cache_events_thread = None
        proxy._frontend_postproc_pool = None
        proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.02
        proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.02
        monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

        retry_results: list[BaseException | None] = []
        orig_retry = proxy._retry_remote_shutdown_sentinel

        def _recording_retry():
            res = orig_retry()
            retry_results.append(res)
            return res

        proxy._retry_remote_shutdown_sentinel = _recording_retry  # type: ignore[method-assign]

        def _kill_rank0():
            assert retry_results and isinstance(retry_results[-1], TimeoutError)
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)

        if case == "before_lane":
            orig_close_frontend = proxy._close_frontend_services

            def _kill_then_close_frontend():
                _kill_rank0()
                return orig_close_frontend()

            proxy._close_frontend_services = _kill_then_close_frontend  # type: ignore[method-assign]
        elif case == "during_aux":
            orig_close_aux = proxy._close_aux_ipc_queues

            def _kill_then_close_aux():
                _kill_rank0()
                return orig_close_aux()

            proxy._close_aux_ipc_queues = _kill_then_close_aux  # type: ignore[method-assign]
        elif case == "during_session":
            orig_session_shutdown = remote_session.shutdown

            def _kill_during_session(wait=True):
                _kill_rank0()
                return orig_session_shutdown(wait=wait)

            remote_session.shutdown = _kill_during_session  # type: ignore[method-assign]
        elif case == "late_delivery":
            orig_close_frontend = proxy._close_frontend_services

            def _deliver_late_sentinel():
                assert retry_results and isinstance(retry_results[-1], TimeoutError)
                proxy._mark_shutdown_sentinel_dispatched()
                return orig_close_frontend()

            proxy._close_frontend_services = _deliver_late_sentinel  # type: ignore[method-assign]
        else:
            assert case == "aux_failure_with_exit"
            aux_failed_once = False

            def _fail_aux_and_kill():
                nonlocal aux_failed_once
                if not aux_failed_once:
                    aux_failed_once = True
                    _kill_rank0()
                    return OSError("aux queue close boom")
                return None

            proxy._close_aux_ipc_queues = _fail_aux_and_kill  # type: ignore[method-assign]

        if case == "aux_failure_with_exit":
            with pytest.raises(OSError, match="aux queue close boom"):
                proxy.shutdown()
            assert proxy._rank0_process_dead is True
            assert queue_closed is True
            assert proxy._shutdown_sentinel_pending is False
            assert proxy._shutdown_complete is False
            assert not shm_path.exists()
            assert not response_shm_path.exists()
            # Subsequent retry completes cleanly once auxiliary queue close succeeds.
            proxy.shutdown()
            assert proxy._shutdown_complete is True
        elif case == "late_delivery":
            proxy.shutdown()
            assert proxy._rank0_process_dead is False
            assert queue_closed is True
            assert proxy._shutdown_sentinel_pending is False
            assert proxy._shutdown_complete is True
            # Request SHM is unlinked at shutdown; response SHM remains deferred while rank 0 is alive.
            assert not shm_path.exists()
            assert response_shm_path.exists()
        else:
            proxy.shutdown()
            assert proxy._rank0_process_dead is True
            assert queue_closed is True
            assert proxy._shutdown_sentinel_pending is False
            assert proxy._shutdown_complete is True
            assert not shm_path.exists()
            assert not response_shm_path.exists()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key, unlink_pending_shm=False)
        proxy_wire.reap_deferred_pending_shm()
        shm_path.unlink(missing_ok=True)
        response_shm_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_deferred_shm_reaper_atexit_coordination_and_transient_error_resilience(monkeypatch):
    """Atexit waits for in-flight daemon unlinks and transient errors do not kill the reaper."""
    import subprocess
    import sys
    import time
    import uuid

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor.worker_process_monitor import capture_worker_process_identity
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    shm_name_a = f"{wc._SHM_DEFAULT_PREFIX}reaper_err_{uuid.uuid4().hex[:12]}"
    shm_path_a = wc._shm_path_for_name(shm_name_a)
    shm_path_a.write_bytes(b"a" * 64)
    resp_only_token = f"reaper_resp_{uuid.uuid4().hex[:12]}"
    resp_only_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_only_token}_0")
    resp_only_path.write_bytes(b"b" * 64)

    shm_name_b = f"{wc._SHM_DEFAULT_PREFIX}reaper_atexit_{uuid.uuid4().hex[:12]}"
    shm_path_b = wc._shm_path_for_name(shm_name_b)
    shm_path_b.write_bytes(b"c" * 64)
    resp_retry_token = f"reaper_retry_{uuid.uuid4().hex[:12]}"
    resp_retry_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_retry_token}_0")

    child_a = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    child_b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    session_a = object()
    session_b = object()
    try:
        id_a = capture_worker_process_identity(rank=0, pid=child_a.pid)
        id_b = capture_worker_process_identity(rank=0, pid=child_b.pid)
        monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.05)

        # Part 1: Transient unlink OSError on shm_name_a requeues into the reaper and
        # must not kill the reaper; a subsequent iteration succeeds and ALSO sweeps
        # standalone response-only token once child_a exits.
        orig_unlink = wc.unlink_shm
        fail_count = {"n": 0}

        def _flaky_unlink(loc):
            if loc.name == shm_name_a and fail_count["n"] < 2:
                fail_count["n"] += 1
                raise OSError("transient unlink failure")
            return orig_unlink(loc)

        monkeypatch.setattr(wc, "unlink_shm", _flaky_unlink)
        proxy_wire._track_pending_shm(
            proxy_wire._seq_state_key(0, session_key=session_a),
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=shm_name_a, offset=0, size=64)],
        )
        assert proxy_wire.cleanup_proxy_pending_shm(0, session_key=session_a) == 0
        assert proxy_wire.defer_remote_response_shm_sweep(resp_only_token, id_a) is True
        child_a.terminate()
        child_a.wait(timeout=5)
        deadline = time.monotonic() + 5.0
        while (
            shm_path_a.exists()
            or resp_only_path.exists()
            or () in proxy_wire._DEFERRED_FUTURE_SHM
            or id_a in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
        ) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert fail_count["n"] == 2
        assert not shm_path_a.exists()
        assert not resp_only_path.exists()

        # Part 2: Concurrent _atexit_reap_deferred_shm() must wait for an in-flight
        # reaper unlink instead of returning early before unlink completes.
        in_unlink = threading.Event()
        release_unlink = threading.Event()
        b_calls = {"n": 0}

        def _blocking_unlink(loc):
            if loc.name == shm_name_b:
                b_calls["n"] += 1
                if b_calls["n"] == 1:
                    raise OSError("transient unlink failure to requeue for reaper")
                in_unlink.set()
                release_unlink.wait(timeout=5.0)
            return orig_unlink(loc)

        monkeypatch.setattr(wc, "unlink_shm", _blocking_unlink)
        proxy_wire._track_pending_shm(
            proxy_wire._seq_state_key(0, session_key=session_b),
            2,
            [proxy_wire.pb.common_pb2.ShmLocation(name=shm_name_b, offset=0, size=64)],
        )
        assert proxy_wire.cleanup_proxy_pending_shm(0, session_key=session_b) == 0
        assert in_unlink.wait(timeout=5.0)

        atexit_done = threading.Event()

        def _run_atexit():
            proxy_wire._atexit_reap_deferred_shm()
            atexit_done.set()

        t = threading.Thread(target=_run_atexit)
        t.start()
        assert not atexit_done.wait(timeout=0.1)
        release_unlink.set()
        t.join(timeout=5.0)
        assert atexit_done.is_set()
        assert not shm_path_b.exists()
        assert () not in proxy_wire._DEFERRED_FUTURE_SHM
        assert proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING is True

        # Part 3: Invalid SHM name (ValueError) must be dropped without blocking
        # valid deferred items, and response token sweep OSError must retain token
        # until a subsequent pass succeeds (with exponential backoff, no busy-loop).
        proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
        child_b.terminate()
        child_b.wait(timeout=5)
        resp_retry_path.write_bytes(b"d" * 64)
        bad_loc = proxy_wire.pb.common_pb2.ShmLocation(name="invalid/no_prefix", offset=0, size=1)
        monkeypatch.setattr(wc, "unlink_shm", orig_unlink)
        orig_sweep = wc.sweep_shm_token
        sweep_calls = {"count": 0}

        def _flaky_sweep(token, *, raise_on_error=False):
            if token == resp_retry_token:
                sweep_calls["count"] += 1
                if sweep_calls["count"] <= 2:
                    if raise_on_error:
                        raise OSError("transient iterdir failure")
                    return 0
            return orig_sweep(token, raise_on_error=raise_on_error)

        monkeypatch.setattr(wc, "sweep_shm_token", _flaky_sweep)
        proxy_wire._requeue_failed_unlink_locs(
            [bad_loc], futures_tuple=(), worker_identity=None, exiting=False
        )
        t_start = time.monotonic()
        assert proxy_wire.defer_remote_response_shm_sweep(resp_retry_token, id_b) is True
        deadline = time.monotonic() + 5.0
        while (
            resp_retry_path.exists()
            or () in proxy_wire._DEFERRED_FUTURE_SHM
            or id_b in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
        ) and time.monotonic() < deadline:
            time.sleep(0.02)
        elapsed = time.monotonic() - t_start
        assert sweep_calls["count"] == 3
        assert elapsed >= 0.05  # backed off instead of tight busy-loop
        assert not resp_retry_path.exists()
        assert () not in proxy_wire._DEFERRED_FUTURE_SHM
        assert id_b not in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
    finally:
        for ch in (child_a, child_b):
            if ch.poll() is None:
                ch.terminate()
                ch.wait(timeout=5)
        proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
        proxy_wire.reap_deferred_pending_shm()
        shm_path_a.unlink(missing_ok=True)
        resp_only_path.unlink(missing_ok=True)
        shm_path_b.unlink(missing_ok=True)
        resp_retry_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("workers_started", [True, False])
def test_proxy_shutdown_real_sender_late_sentinel_delivery_after_first_lane_close(
    monkeypatch, workers_started
):
    """Real _RequestSender finishing sentinel during aux close clears stale TimeoutError."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    warmup_sent = threading.Event()
    release_sentinel = threading.Event()
    sentinel_entered = threading.Event()
    sentinel_delivered = threading.Event()
    queue_closed = False

    class _DelayedSentinelQueue:
        hmac_key = b"k" * 32

        def put_interruptible(self, payload, should_stop):
            del should_stop
            if payload is None:
                sentinel_entered.set()
                release_sentinel.wait(timeout=5.0)
                sentinel_delivered.set()
                return
            warmup_sent.set()

        def put_noblock(self, payload, retry=0):
            del payload, retry
            raise zmq.Again()

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed
            queue_closed = True

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.abandon = lambda: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    req_q = _DelayedSentinelQueue()
    proxy = _bare_proxy()
    proxy.workers_started = workers_started
    proxy.doing_shutdown = not workers_started
    proxy._shutdown_sentinel_pending = not workers_started
    proxy._serve_engine_wire_mode = "off"
    proxy._engine_dead = False
    proxy._remote_worker_dead = False
    proxy._rank0_process_dead = False
    proxy._rank0_process_identity = None
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = req_q
    sender = proxy_module._RequestSender(
        req_q,
        proxy._error_queue,
        "off",
        should_stop=lambda: False,
    )
    assert sender.send(b"warmup") is True
    assert warmup_sent.wait(timeout=2.0)
    proxy._request_sender = sender
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.02
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.02
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    if not workers_started:
        # Kick off sender close so the sender thread is actively blocked delivering the sentinel
        # when shutdown() retry enters.
        sender.close(timeout=0.0, send_sentinel=True)
        assert sentinel_entered.wait(timeout=2.0)

    def _release_during_aux():
        assert sentinel_entered.wait(timeout=2.0)
        release_sentinel.set()
        assert sentinel_delivered.wait(timeout=2.0)
        sender._thread.join(timeout=2.0)
        assert not sender.is_alive()
        return None

    proxy._close_aux_ipc_queues = _release_during_aux  # type: ignore[method-assign]

    try:
        proxy.shutdown()
        assert sentinel_delivered.is_set()
        assert queue_closed is True
        assert not sender.is_alive()
        assert proxy._shutdown_sentinel_pending is False
        assert proxy._shutdown_complete is True
    finally:
        release_sentinel.set()
        sender.close(timeout=2.0)


@pytest.mark.cpu_only
def test_proxy_shutdown_real_sender_skips_direct_sentinel_after_rank0_confirmed_dead(monkeypatch):
    """After a live _RequestSender hits HWM and rank 0 exits, no second direct sentinel is sent."""
    import threading

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    send_threads: list[str] = []
    warmup_sent = threading.Event()
    queue_closed = False

    class _HwmThenDeadQueue:
        def put(self, payload):
            if payload in (b"warmup", [b"warmup"]):
                warmup_sent.set()

        def put_noblock(self, payload, retry=0):
            del retry
            if payload in (b"warmup", [b"warmup"]):
                warmup_sent.set()

        def put_interruptible(self, payload, should_stop):
            del should_stop
            if payload in (b"warmup", [b"warmup"]):
                warmup_sent.set()

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed
            queue_closed = True

    def _fake_send_sentinel(*args, **kwargs):
        del args, kwargs
        send_threads.append(threading.current_thread().name)
        if proxy._rank0_process_dead:
            raise OSError("should not resend after rank 0 confirmed dead")
        # Confirm rank 0 dead right as the sender thread hits HWM, BEFORE the
        # caller thread can attempt a first direct fallback send.
        proxy._rank0_process_dead = True
        return False

    monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", _fake_send_sentinel)

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.abandon = lambda: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "strict"
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _HwmThenDeadQueue()
    sender = proxy_module._RequestSender(proxy.request_queue, proxy._error_queue, "strict")
    proxy._request_sender = sender

    try:
        # Start the real sender thread with a warmup request.
        assert sender.send(b"warmup") is True
        assert warmup_sent.wait(timeout=2.0)

        # Sender thread attempts sentinel once, hits HWM, and rank 0 exits before direct send:
        # caller thread MUST skip the first direct fallback send completely.
        assert proxy._close_request_sender(send_sentinel=True) is True
        assert not sender.is_alive()
        assert send_threads == ["proxy_request_sender"]
        assert proxy._shutdown_sentinel_pending is False

        # Subsequent _close_request_lane() also performs zero extra sentinel sends.
        assert proxy._close_request_lane() is True
        assert send_threads == ["proxy_request_sender"]
        assert queue_closed is True
        assert proxy._shutdown_sentinel_pending is False
    finally:
        proxy.workers_started = False
        proxy._shutdown_complete = True
        sender.close(timeout=2.0)


@pytest.mark.cpu_only
def test_proxy_shutdown_local_background_error_retries_hwm_sentinel_for_living_rank0(monkeypatch):
    """Local proxy-side _engine_dead with living rank 0 retries HWM in-loop AND across shutdown() calls."""
    import concurrent.futures

    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    # Case 1: Attempts 1..3 hit HWM (pre_shutdown, pre-wait, and 1st in-loop slice),
    # forcing at least one bounded <=50ms wait slice before attempt 4 delivers sentinel.
    attempts = 0
    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    queue_closed = False
    wait_timeouts: list[float] = []
    real_wait = concurrent.futures.wait

    def _recording_wait(fs, timeout=None, **kwargs):
        if timeout is not None:
            wait_timeouts.append(timeout)
        return real_wait(fs, timeout=timeout, **kwargs)

    class _RecoveringQueue:
        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed
            queue_closed = True

    def _fake_send_sentinel(*args, **kwargs):
        del args, kwargs
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            return False
        worker_future.set_result(None)
        return True

    monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", _fake_send_sentinel)
    monkeypatch.setattr(concurrent.futures, "wait", _recording_wait)

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = True
    proxy._fatal_error = None
    proxy._rank0_process_dead = False
    proxy._rank0_process_identity = None
    proxy._error_queue = queue.Queue()
    proxy._results = {}
    proxy._serve_engine_wire_mode = "off"
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = [worker_future]
    proxy.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
    proxy._owns_mpi_session = True
    proxy.request_queue = _RecoveringQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None

    proxy.shutdown()
    assert attempts == 4
    assert any(t <= 0.05 + 1e-6 for t in wait_timeouts)
    assert worker_future.done()
    assert queue_closed is True
    assert proxy._shutdown_sentinel_dispatched is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True

    # Case 2: Persistent HWM across the entire 1st shutdown() wait window keeps
    # request_queue open and _shutdown_complete=False so a subsequent shutdown() retry
    # delivers the sentinel once the queue becomes writable.
    allow_send = False
    worker_future_2: concurrent.futures.Future = concurrent.futures.Future()
    queue_closed_2 = False

    class _Queue2:
        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed_2
            queue_closed_2 = True

    def _persistent_then_ok(*args, **kwargs):
        del args, kwargs
        if not allow_send:
            return False
        worker_future_2.set_result(None)
        return True

    monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", _persistent_then_ok)

    proxy2 = _bare_proxy()
    proxy2.workers_started = True
    proxy2._engine_dead = True
    proxy2._fatal_error = None
    proxy2._rank0_process_dead = False
    proxy2._rank0_process_identity = None
    proxy2._error_queue = queue.Queue()
    proxy2._results = {}
    proxy2._serve_engine_wire_mode = "off"
    proxy2._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy2.mpi_futures = [worker_future_2]
    proxy2.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
    proxy2._owns_mpi_session = True
    proxy2.request_queue = _Queue2()
    proxy2._request_sender = None
    proxy2.result_queue = None
    proxy2.worker_stats_queue = None
    proxy2.kv_cache_events_queue = None
    proxy2.dispatch_result_thread = None
    proxy2.dispatch_stats_thread = None
    proxy2.dispatch_kv_cache_events_thread = None
    proxy2._frontend_postproc_pool = None
    proxy2._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.08

    proxy2.shutdown()
    assert not worker_future_2.done()
    assert queue_closed_2 is False
    assert proxy2._shutdown_sentinel_pending is True
    assert proxy2._shutdown_sentinel_dispatched is False
    assert proxy2._shutdown_complete is False

    allow_send = True
    proxy2.shutdown()
    assert worker_future_2.done()
    assert queue_closed_2 is True
    assert proxy2._shutdown_sentinel_pending is False
    assert proxy2._shutdown_sentinel_dispatched is True
    assert proxy2._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_round19_remote_rank1_sentinel_local_shm_lock_budget_and_reaper_retry(
    monkeypatch,
):
    """Covers four shutdown contracts across remote/local MPI and deferred SHM reaping.

    1. Remote non-zero rank death with monitorable living rank 0 keeps retrying HWM sentinel.
    2. Local background error while mpi_futures are pending unlinks unread strict request SHM.
    3. _engine_dead wait loop honors _ENGINE_DEAD_WAIT_TIMEOUT_S even when _request_send_lock is held.
    4. Last-session shutdown keeps _shutdown_complete=False on reaper start failure and retries cleanly.
    """
    import concurrent.futures
    import os
    import subprocess
    import sys
    import time
    import uuid

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor import worker_process_monitor as wpm
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    orig_send_sentinel = proxy_module._send_shutdown_sentinel
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    local_shm_name = f"{wc._SHM_DEFAULT_PREFIX}loc_bg_{uuid.uuid4().hex[:12]}"
    local_shm_path = wc._shm_path_for_name(local_shm_name)
    local_shm_path.write_bytes(b"q" * 64)
    resp_tok = f"r19{uuid.uuid4().hex[:8]}"
    resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_tok}_0001")
    resp_path.write_bytes(b"r" * 64)
    try:
        rank0_id = wpm.capture_worker_process_identity(0, pid=child.pid)
        monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.05)

        # (1) Remote non-zero rank death + monitorable living rank 0 still retries HWM sentinel.
        sentinel_calls = 0
        remote_q_closed = False

        class _RemoteQ:
            def transfer_thread_ownership(self):
                pass

            def abandon_on_del(self):
                pass

            def close(self):
                nonlocal remote_q_closed
                remote_q_closed = True

        def _hwm_then_deliver(*args, **kwargs):
            del args, kwargs
            nonlocal sentinel_calls
            sentinel_calls += 1
            return sentinel_calls >= 2

        monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", _hwm_then_deliver)
        remote_session = object.__new__(RemoteMpiCommSessionClient)
        remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
        remote_session.abandon = lambda: None  # type: ignore[method-assign]
        remote_session.check_worker_error = lambda: RuntimeError("remote rank 1 died")  # type: ignore[method-assign]

        p1 = _bare_proxy()
        p1.workers_started = True
        p1._engine_dead = False
        p1._remote_worker_dead = True
        p1._remote_worker_death_error = RuntimeError("remote rank 1 died")
        p1._rank0_process_dead = False
        p1._rank0_process_identity = rank0_id
        p1._fatal_error = None
        p1._error_queue = queue.Queue()
        p1._error_queue.put(p1._remote_worker_death_error)
        p1._results = {}
        p1._serve_engine_wire_mode = "off"
        p1._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p1.mpi_futures = []
        p1.mpi_session = remote_session
        p1._owns_mpi_session = True
        p1.request_queue = _RemoteQ()
        p1._request_sender = None
        p1.result_queue = None
        p1.worker_stats_queue = None
        p1.kv_cache_events_queue = None
        p1.dispatch_result_thread = None
        p1.dispatch_stats_thread = None
        p1.dispatch_kv_cache_events_thread = None
        p1._frontend_postproc_pool = None
        p1._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.5

        with pytest.raises(RuntimeError, match="remote rank 1 died"):
            p1.shutdown()
        assert sentinel_calls == 2
        assert remote_q_closed is True
        assert p1._shutdown_sentinel_dispatched is True
        assert p1._shutdown_complete is True

        # (2) Local background error while mpi_futures pending unlinks unread request SHM immediately.
        loc_session_key = object()
        proxy_wire._track_pending_shm(
            proxy_wire._seq_state_key(0, session_key=loc_session_key),
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=local_shm_name, offset=0, size=64)],
        )
        p2 = _bare_proxy()
        p2._serve_engine_wire_mode = "strict"
        p2._wire_session_key = loc_session_key
        p2._frontend_id = 0
        p2._rank0_process_dead = False
        p2._rank0_process_identity = rank0_id
        p2._engine_dead = False
        p2._results = {}
        p2._frontend_postproc_pool = None
        p2.mpi_session = SimpleNamespace()
        p2.mpi_futures = [concurrent.futures.Future()]
        p2._mark_engine_dead(RuntimeError("local dispatcher failed"))
        assert not local_shm_path.exists()
        p2._shutdown_complete = True

        # (3) First shutdown() (doing_shutdown=False -> pre_shutdown()) AND retry
        # shutdown() (workers_started=False) with contended _request_send_lock both
        # stay bounded by configured timeout for local and remote MPI without +1s slack.
        monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 1.0)
        p3 = _bare_proxy()
        p3.workers_started = True
        p3.doing_shutdown = False
        p3._engine_dead = True
        p3._fatal_error = None
        p3._rank0_process_dead = False
        p3._rank0_process_identity = None
        p3._error_queue = queue.Queue()
        p3._results = {}
        p3._serve_engine_wire_mode = "off"
        p3._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p3.mpi_futures = [concurrent.futures.Future()]
        p3.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
        p3._owns_mpi_session = True
        p3.request_queue = _RemoteQ()
        p3._request_sender = None
        p3.result_queue = None
        p3.worker_stats_queue = None
        p3.kv_cache_events_queue = None
        p3.dispatch_result_thread = None
        p3.dispatch_stats_thread = None
        p3.dispatch_kv_cache_events_thread = None
        p3._frontend_postproc_pool = None
        p3._REQUEST_SHUTDOWN_TIMEOUT_S = 0.08
        p3._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.08
        lock_held = threading.Event()
        release_lock = threading.Event()

        def _hold_lock(proxy_obj, held_ev, rel_ev):
            with proxy_obj._get_request_send_lock():
                held_ev.set()
                rel_ev.wait(timeout=5.0)

        holder = threading.Thread(
            target=_hold_lock, args=(p3, lock_held, release_lock), daemon=True
        )
        holder.start()
        assert lock_held.wait(timeout=2.0)
        try:
            t0 = time.monotonic()
            p3.shutdown()
            assert (time.monotonic() - t0) < 0.45
            assert p3.workers_started is False
            assert p3._shutdown_complete is False
            # Second shutdown() on workers_started=False retry branch also stays bounded.
            t1 = time.monotonic()
            p3.shutdown()
            assert (time.monotonic() - t1) < 0.45
        finally:
            release_lock.set()
            holder.join(timeout=2.0)
            p3._shutdown_complete = True

        remote_alive_session = object.__new__(RemoteMpiCommSessionClient)
        remote_alive_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
        remote_alive_session.abandon = lambda: None  # type: ignore[method-assign]
        remote_alive_session.check_worker_error = lambda: None  # type: ignore[method-assign]
        p3r = _bare_proxy()
        p3r.workers_started = True
        p3r.doing_shutdown = False
        p3r._engine_dead = False
        p3r._remote_worker_dead = False
        p3r._rank0_process_dead = False
        p3r._rank0_process_identity = rank0_id
        p3r._fatal_error = None
        p3r._error_queue = queue.Queue()
        p3r._results = {1: SimpleNamespace(abort=lambda: p3r.abort_request(1))}
        p3r._serve_engine_wire_mode = "off"
        p3r._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p3r.mpi_futures = []
        p3r.mpi_session = remote_alive_session
        p3r._owns_mpi_session = True
        p3r.request_queue = _RemoteQ()
        p3r._request_sender = None
        p3r.result_queue = None
        p3r.worker_stats_queue = None
        p3r.kv_cache_events_queue = None
        p3r.dispatch_result_thread = None
        p3r.dispatch_stats_thread = None
        p3r.dispatch_kv_cache_events_thread = None
        p3r._frontend_postproc_pool = None
        # Deliberately larger _REQUEST_SHUTDOWN_TIMEOUT_S than _REMOTE_SENTINEL_RETRY_TIMEOUT_S:
        # aborting the in-flight request must stay bounded by the 40ms shutdown deadline, not 350ms.
        p3r._REQUEST_SHUTDOWN_TIMEOUT_S = 0.35
        p3r._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.04
        lock_held_r = threading.Event()
        release_lock_r = threading.Event()
        holder_r = threading.Thread(
            target=_hold_lock, args=(p3r, lock_held_r, release_lock_r), daemon=True
        )
        holder_r.start()
        assert lock_held_r.wait(timeout=2.0)
        try:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                p3r.shutdown()
            assert (time.monotonic() - t0) < 0.25
            assert p3r.workers_started is False
            t1 = time.monotonic()
            p3r.shutdown()
            assert (time.monotonic() - t1) < 0.25
            assert p3r._shutdown_complete is False
            assert p3r._request_queue_closed is False
        finally:
            release_lock_r.set()
            holder_r.join(timeout=2.0)
        p3r.shutdown()
        assert p3r._shutdown_complete is True
        assert p3r._request_queue_closed is True

        # (4) Last-session shutdown (including multi-frontend _num_frontends > 1) keeps
        # _shutdown_complete=False when reaper start fails, and a subsequent shutdown()
        # on the same proxy restarts the reaper and completes.
        proxy_wire._atexit_reap_deferred_shm()
        proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
        allow_reaper_start = False
        start_calls = 0
        real_start = threading.Thread.start

        def _gated_reaper_start(self):
            nonlocal start_calls
            if self.name == "proxy-deferred-shm-reaper":
                start_calls += 1
                if not allow_reaper_start:
                    raise RuntimeError("simulated thread exhaustion")
            return real_start(self)

        monkeypatch.setattr(threading.Thread, "start", _gated_reaper_start)
        monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", lambda *a, **kw: True)

        # Multi-frontend path with requeued failed-unlink SHM (no response token sweep).
        mf_shm_name = f"{wc._SHM_DEFAULT_PREFIX}mf_bg_{uuid.uuid4().hex[:12]}"
        mf_shm_path = wc._shm_path_for_name(mf_shm_name)
        mf_shm_path.write_bytes(b"m" * 64)
        orig_unlink_4 = wc.unlink_shm

        def _fail_mf_while_gated(loc):
            if loc.name == mf_shm_name and not allow_reaper_start:
                raise OSError("transient unlink failure on mf_shm_name")
            return orig_unlink_4(loc)

        try:
            monkeypatch.setattr(wc, "unlink_shm", _fail_mf_while_gated)
            mf_session_key = object()
            proxy_wire._track_pending_shm(
                proxy_wire._seq_state_key(0, session_key=mf_session_key),
                1,
                [proxy_wire.pb.common_pb2.ShmLocation(name=mf_shm_name, offset=0, size=64)],
            )
            p4_mf = _bare_proxy()
            p4_mf.workers_started = True
            p4_mf._num_frontends = 2
            p4_mf._engine_dead = True
            p4_mf._fatal_error = None
            p4_mf._rank0_process_dead = False
            p4_mf._rank0_process_identity = rank0_id
            p4_mf._worker_response_shm_token = None
            p4_mf._serve_engine_wire_mode = "strict"
            p4_mf._wire_session_key = mf_session_key
            p4_mf._frontend_id = 0
            p4_mf._error_queue = queue.Queue()
            p4_mf._results = {}
            p4_mf._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p4_mf.mpi_futures = [concurrent.futures.Future()]
            p4_mf.mpi_session = SimpleNamespace(
                shutdown=lambda wait=True: None, abandon=lambda: None
            )
            p4_mf._owns_mpi_session = True
            p4_mf.request_queue = _RemoteQ()
            p4_mf._request_sender = None
            p4_mf.result_queue = None
            p4_mf.worker_stats_queue = None
            p4_mf.kv_cache_events_queue = None
            p4_mf.dispatch_result_thread = None
            p4_mf.dispatch_stats_thread = None
            p4_mf.dispatch_kv_cache_events_thread = None
            p4_mf._frontend_postproc_pool = None
            p4_mf._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02

            p4_mf.shutdown()
            assert p4_mf._shutdown_complete is False
            assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is None
            allow_reaper_start = True
            p4_mf.shutdown()
            assert p4_mf._shutdown_complete is True
            deadline_mf = time.monotonic() + 3.0
            while mf_shm_path.exists() and time.monotonic() < deadline_mf:
                time.sleep(0.02)
            assert not mf_shm_path.exists()
            monkeypatch.setattr(wc, "unlink_shm", orig_unlink_4)

            # Reset reaper state for single-frontend + response token verification.
            proxy_wire._atexit_reap_deferred_shm()
            proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
            proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
            allow_reaper_start = False

            p4 = _bare_proxy()
            p4.workers_started = True
            p4._engine_dead = True
            p4._fatal_error = None
            p4._rank0_process_dead = False
            p4._rank0_process_identity = rank0_id
            p4._worker_response_shm_token = resp_tok
            p4._serve_engine_wire_mode = "strict"
            p4._wire_session_key = loc_session_key
            p4._frontend_id = 0
            p4._error_queue = queue.Queue()
            p4._results = {}
            p4._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p4.mpi_futures = [concurrent.futures.Future()]
            p4.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
            p4._owns_mpi_session = True
            p4.request_queue = _RemoteQ()
            p4._request_sender = None
            p4.result_queue = None
            p4.worker_stats_queue = None
            p4.kv_cache_events_queue = None
            p4.dispatch_result_thread = None
            p4.dispatch_stats_thread = None
            p4.dispatch_kv_cache_events_thread = None
            p4._frontend_postproc_pool = None
            p4._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02

            p4.shutdown()
            assert start_calls >= 1
            assert p4._shutdown_complete is False
            assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is None

            # Retry shutdown() on the same proxy once thread creation recovers:
            # reaper starts and shutdown completes without needing another session.
            allow_reaper_start = True
            p4.shutdown()
            assert p4._shutdown_complete is True
            assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is not None

            # Killing rank 0 lets the recovered reaper clean up deferred response SHM.
            child.kill()
            child.wait(timeout=5)
            deadline = time.monotonic() + 3.0
            while resp_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not resp_path.exists()
        finally:
            monkeypatch.setattr(wc, "unlink_shm", orig_unlink_4)
            mf_shm_path.unlink(missing_ok=True)

        # (5) Local same-PID rank 0 (MpiCommSession): unread request SHM is unlinked at
        # shutdown while deferred response SHM is reclaimed once pending local mpi_futures
        # complete, even though host PID stays alive.
        same_pid_req_name = f"{wc._SHM_DEFAULT_PREFIX}samepid_req_{uuid.uuid4().hex[:10]}"
        same_pid_req_path = wc._shm_path_for_name(same_pid_req_name)
        same_pid_req_path.write_bytes(b"s" * 64)
        same_pid_tok = f"sp{uuid.uuid4().hex[:8]}"
        same_pid_resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{same_pid_tok}_0001")
        same_pid_resp_path.write_bytes(b"t" * 64)
        try:
            same_pid_id = wpm.capture_worker_process_identity(0, pid=os.getpid())
            sp_session_key = object()
            proxy_wire._track_pending_shm(
                proxy_wire._seq_state_key(0, session_key=sp_session_key),
                1,
                [proxy_wire.pb.common_pb2.ShmLocation(name=same_pid_req_name, offset=0, size=64)],
            )
            delayed_fut: concurrent.futures.Future = concurrent.futures.Future()
            p5 = _bare_proxy()
            p5.workers_started = True
            p5._engine_dead = True
            p5._fatal_error = None
            p5._rank0_process_dead = False
            p5._rank0_process_identity = same_pid_id
            p5._worker_response_shm_token = same_pid_tok
            p5._serve_engine_wire_mode = "strict"
            p5._wire_session_key = sp_session_key
            p5._frontend_id = 0
            p5._error_queue = queue.Queue()
            p5._results = {}
            p5._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p5.mpi_futures = [delayed_fut]
            p5.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
            p5._owns_mpi_session = True
            p5.request_queue = _RemoteQ()
            p5._request_sender = None
            p5.result_queue = None
            p5.worker_stats_queue = None
            p5.kv_cache_events_queue = None
            p5.dispatch_result_thread = None
            p5.dispatch_stats_thread = None
            p5.dispatch_kv_cache_events_thread = None
            p5._frontend_postproc_pool = None
            p5._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02

            p5.shutdown()
            assert p5._shutdown_complete is True
            # Request SHM is unlinked at shutdown; response SHM stays deferred until future finishes.
            assert not same_pid_req_path.exists()
            assert same_pid_resp_path.exists()

            # Once local MPI future finishes after shutdown(), response SHM is reclaimed.
            delayed_fut.set_result(None)
            deadline = time.monotonic() + 3.0
            while same_pid_resp_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not same_pid_resp_path.exists()

            # (5b) Race where last local MPI future completes between sweep decision and
            # deferred registration: stable futures snapshot still reclaims immediately and
            # does not strand tokens in _DEFERRED_REMOTE_RESPONSE_TOKENS[same_pid].
            race_tok = f"rc{uuid.uuid4().hex[:8]}"
            race_resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{race_tok}_0001")
            race_resp_path.write_bytes(b"v" * 64)
            try:
                done_fut: concurrent.futures.Future = concurrent.futures.Future()
                done_fut.set_result(None)
                p5_race = _bare_proxy()
                p5_race._serve_engine_wire_mode = "strict"
                p5_race._wire_session_key = object()
                p5_race._frontend_id = 0
                p5_race._rank0_process_identity = same_pid_id
                p5_race._worker_response_shm_token = race_tok
                p5_race.mpi_futures = [done_fut]
                assert p5_race._defer_worker_response_shm_sweep() is True
                assert not race_resp_path.exists()
                assert same_pid_id not in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
                p5_race._shutdown_complete = True
            finally:
                race_resp_path.unlink(missing_ok=True)
        finally:
            same_pid_req_path.unlink(missing_ok=True)
            same_pid_resp_path.unlink(missing_ok=True)

        # (6) Normal MPI shutdown refreshes pending futures before timeout judgment:
        # if worker completes while sentinel retry consumes _WORKER_SHUTDOWN_TIMEOUT_S,
        # shutdown() must not call _mark_engine_dead() or session.abandon().
        session_ops: list[str] = []
        f6: concurrent.futures.Future = concurrent.futures.Future()
        p6 = _bare_proxy()
        p6.workers_started = True
        p6.doing_shutdown = True
        p6._engine_dead = False
        p6._fatal_error = None
        p6._rank0_process_dead = False
        p6._rank0_process_identity = None
        p6._error_queue = queue.Queue()
        p6._results = {}
        p6._serve_engine_wire_mode = "off"
        p6._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p6.mpi_futures = [f6]
        p6.mpi_session = SimpleNamespace(
            shutdown=lambda wait=True: session_ops.append("shutdown"),
            abandon=lambda: session_ops.append("abandon"),
        )
        p6._owns_mpi_session = True
        p6.request_queue = _RemoteQ()
        p6._request_sender = None
        p6.result_queue = None
        p6.worker_stats_queue = None
        p6.kv_cache_events_queue = None
        p6.dispatch_result_thread = None
        p6.dispatch_stats_thread = None
        p6.dispatch_kv_cache_events_thread = None
        p6._frontend_postproc_pool = None
        p6._WORKER_SHUTDOWN_TIMEOUT_S = 0.03
        p6._shutdown_sentinel_pending = True
        p6._shutdown_sentinel_dispatched = False

        sentinel_attempts_6 = 0

        def _slow_sentinel_completes_worker(*, deadline=None):
            nonlocal sentinel_attempts_6
            del deadline
            sentinel_attempts_6 += 1
            if sentinel_attempts_6 >= 2:
                # 2nd call runs inside the while-pending loop and exhausts the deadline
                # while completing the worker future, exercising the post-loop refresh.
                time.sleep(0.05)
                f6.set_result(None)
                p6._mark_shutdown_sentinel_dispatched()
            return None

        p6._try_deliver_pending_shutdown_sentinel = _slow_sentinel_completes_worker  # type: ignore[method-assign]
        p6.shutdown()
        assert sentinel_attempts_6 == 2
        assert p6._engine_dead is False
        assert session_ops == ["shutdown"]
        assert p6._shutdown_complete is True

        # (7) Persistent HWM on local MPI where shutdown() exhausts budget with
        # _shutdown_sentinel_pending=True unlinks unread request SHM immediately
        # while deferring worker response SHM until delayed future completion.
        monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", lambda *a, **kw: False)
        hwm_req_name = f"{wc._SHM_DEFAULT_PREFIX}hwm_req_{uuid.uuid4().hex[:10]}"
        hwm_req_path = wc._shm_path_for_name(hwm_req_name)
        hwm_req_path.write_bytes(b"h" * 64)
        hwm_resp_tok = f"hwmresp_{uuid.uuid4().hex[:8]}"
        hwm_resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{hwm_resp_tok}_0")
        hwm_resp_path.write_bytes(b"r" * 64)
        try:
            hwm_session_key = object()
            proxy_wire._track_pending_shm(
                proxy_wire._seq_state_key(0, session_key=hwm_session_key),
                1,
                [proxy_wire.pb.common_pb2.ShmLocation(name=hwm_req_name, offset=0, size=64)],
            )
            hwm_fut: concurrent.futures.Future = concurrent.futures.Future()
            p7 = _bare_proxy()
            p7.workers_started = True
            p7.doing_shutdown = True
            p7._engine_dead = True
            p7._fatal_error = None
            p7._rank0_process_dead = False
            p7._rank0_process_identity = wpm.capture_worker_process_identity(0, pid=os.getpid())
            p7._serve_engine_wire_mode = "strict"
            p7._wire_session_key = hwm_session_key
            p7._worker_response_shm_token = hwm_resp_tok
            p7._frontend_id = 0
            p7._error_queue = queue.Queue()
            p7._results = {}
            p7._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p7.mpi_futures = [hwm_fut]
            p7.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
            p7._owns_mpi_session = True
            p7.request_queue = _RemoteQ()
            p7._request_sender = None
            p7.result_queue = None
            p7.worker_stats_queue = None
            p7.kv_cache_events_queue = None
            p7.dispatch_result_thread = None
            p7.dispatch_stats_thread = None
            p7.dispatch_kv_cache_events_thread = None
            p7._frontend_postproc_pool = None
            p7._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.03
            p7._shutdown_sentinel_pending = True
            p7._shutdown_sentinel_dispatched = False

            p7.shutdown()
            assert p7._shutdown_sentinel_pending is True
            assert not hwm_req_path.exists()
            assert hwm_resp_path.exists()

            # Worker finishes later with NO second shutdown(): response SHM is reclaimed.
            hwm_fut.set_result(None)
            deadline = time.monotonic() + 3.0
            while hwm_resp_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not hwm_resp_path.exists()
            p7._shutdown_complete = True
        finally:
            hwm_req_path.unlink(missing_ok=True)
            hwm_resp_path.unlink(missing_ok=True)

        # (8) Remote MPI where rank 0 stays alive & monitorable, rank 1 dies during
        # sentinel retry, and sentinel keeps hitting HWM: remote worker death takes
        # priority over sentinel TimeoutError regardless of detection timing.
        child2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            rank0_id_2 = wpm.capture_worker_process_identity(0, pid=child2.pid)
            death_err = RuntimeError("rank 1 died during retry")
            death_checks = 0

            def _report_rank1_death_once():
                nonlocal death_checks
                death_checks += 1
                return death_err if death_checks == 1 else None

            remote_rank1_session = object.__new__(RemoteMpiCommSessionClient)
            remote_rank1_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
            remote_rank1_session.abandon = lambda: None  # type: ignore[method-assign]
            remote_rank1_session.check_worker_error = _report_rank1_death_once  # type: ignore[method-assign]

            p8 = _bare_proxy()
            p8.workers_started = True
            p8.doing_shutdown = True
            p8._engine_dead = False
            p8._remote_worker_dead = False
            p8._rank0_process_dead = False
            p8._rank0_process_identity = rank0_id_2
            p8._fatal_error = None
            p8._error_queue = queue.Queue()
            p8._results = {}
            p8._serve_engine_wire_mode = "off"
            p8._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p8.mpi_futures = []
            p8.mpi_session = remote_rank1_session
            p8._owns_mpi_session = True
            p8.request_queue = _RemoteQ()
            p8._request_sender = None
            p8.result_queue = None
            p8.worker_stats_queue = None
            p8.kv_cache_events_queue = None
            p8.dispatch_result_thread = None
            p8.dispatch_stats_thread = None
            p8.dispatch_kv_cache_events_thread = None
            p8._frontend_postproc_pool = None
            p8._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.04
            p8._shutdown_sentinel_pending = True
            p8._shutdown_sentinel_dispatched = False

            with pytest.raises(RuntimeError, match="rank 1 died during retry"):
                p8.shutdown()
            assert p8._shutdown_complete is True
            assert p8._request_queue_closed is True
            # Subsequent shutdown does not re-raise the already-reported rank 1 death error.
            p8.shutdown()
        finally:
            if child2.poll() is None:
                child2.kill()
                child2.wait(timeout=5)

        # (9) Local MPI with pending future and permanent sentinel send failure (both direct
        # and live _RequestSender) switches to bounded _ENGINE_DEAD_WAIT_TIMEOUT_S rather than
        # blocking for _WORKER_SHUTDOWN_TIMEOUT_S, abandons session, and raises original error.
        import zmq

        from tensorrt_llm.executor.ipc import ZeroMqQueue

        for use_sender_9 in (False, True):
            q9 = object.__new__(ZeroMqQueue)
            q9.socket = object()
            q9.name = f"local_perm_err_{use_sender_9}"
            q9.hmac_key = b"k" * 32
            q9.setup_lazily = lambda: None  # type: ignore[method-assign]
            q9._check_thread_safety = lambda: None  # type: ignore[method-assign]
            q9.transfer_thread_ownership = lambda: None  # type: ignore[method-assign]
            q9.abandon_on_del = lambda: None  # type: ignore[method-assign]
            q9.close = lambda: None  # type: ignore[method-assign]
            warmup_9 = threading.Event()
            fail_9 = not use_sender_9

            def _send_data_9(data, flags=0, *, _warmup=warmup_9):
                del data, flags
                if not fail_9:
                    _warmup.set()
                    return
                raise zmq.ZMQError(zmq.ETERM, "permanent local ETERM")

            q9._send_data = _send_data_9  # type: ignore[method-assign]

            ops_9: list[str] = []
            fut_9: concurrent.futures.Future = concurrent.futures.Future()
            p9 = _bare_proxy()
            p9.workers_started = True
            p9._engine_dead = False
            p9._fatal_error = None
            p9._error_queue = queue.Queue()
            p9._results = {}
            p9._serve_engine_wire_mode = "strict"
            p9._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p9.mpi_futures = [fut_9]
            p9.mpi_session = SimpleNamespace(
                shutdown=lambda wait=True: ops_9.append("shutdown"),
                abandon=lambda: ops_9.append("abandon"),
            )
            p9._owns_mpi_session = True
            p9.request_queue = q9
            if use_sender_9:
                sender_9 = _RequestSender(
                    q9,
                    p9._error_queue,
                    serve_engine_wire_mode="strict",
                    should_stop=p9._make_request_send_stop_callback(),
                )
                p9._request_sender = sender_9
                assert sender_9.send(proxy_module.RawServeEngineFrame(b"w")) is True
                assert warmup_9.wait(timeout=2.0)
                fail_9 = True
            else:
                p9._request_sender = None
            p9.result_queue = None
            p9.worker_stats_queue = None
            p9.kv_cache_events_queue = None
            p9.dispatch_result_thread = None
            p9.dispatch_stats_thread = None
            p9.dispatch_kv_cache_events_thread = None
            p9._frontend_postproc_pool = None
            p9._WORKER_SHUTDOWN_TIMEOUT_S = 0.5
            p9._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02
            p9._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05

            monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", orig_send_sentinel)
            t9 = time.monotonic()
            with pytest.raises(zmq.ZMQError) as exc9:
                p9.shutdown()
            elapsed_9 = time.monotonic() - t9
            assert exc9.value.errno == zmq.ETERM
            assert elapsed_9 < 0.25, f"use_sender={use_sender_9} took {elapsed_9:.3f}s"
            assert p9._engine_dead is True
            assert ops_9 == ["abandon"]
            p9._shutdown_complete = True

        # (9b) Prior abort error recorded before sender permanent failure still triggers
        # _mark_engine_dead() while preserving the first (abort) error's priority.
        q9b = object.__new__(ZeroMqQueue)
        q9b.socket = object()
        q9b.name = "local_abort_then_perm_err"
        q9b.hmac_key = b"k" * 32
        q9b.setup_lazily = lambda: None  # type: ignore[method-assign]
        q9b._check_thread_safety = lambda: None  # type: ignore[method-assign]
        q9b.transfer_thread_ownership = lambda: None  # type: ignore[method-assign]
        q9b.abandon_on_del = lambda: None  # type: ignore[method-assign]
        q9b.close = lambda: None  # type: ignore[method-assign]
        warmup_9b = threading.Event()
        fail_9b = False

        def _send_data_9b(data, flags=0):
            del data, flags
            if not fail_9b:
                warmup_9b.set()
                return
            raise zmq.ZMQError(zmq.ETERM, "sender ETERM after abort err")

        q9b._send_data = _send_data_9b  # type: ignore[method-assign]
        ops_9b: list[str] = []
        fut_9b: concurrent.futures.Future = concurrent.futures.Future()
        p9b = _bare_proxy()
        p9b.workers_started = True
        p9b._engine_dead = False
        p9b._fatal_error = None
        p9b._error_queue = queue.Queue()
        p9b._results = {
            1: SimpleNamespace(abort=lambda: (_ for _ in ()).throw(RuntimeError("abort failed")))
        }
        p9b._serve_engine_wire_mode = "strict"
        p9b._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p9b.mpi_futures = [fut_9b]
        p9b.mpi_session = SimpleNamespace(
            shutdown=lambda wait=True: ops_9b.append("shutdown"),
            abandon=lambda: ops_9b.append("abandon"),
        )
        p9b._owns_mpi_session = True
        p9b.request_queue = q9b
        sender_9b = _RequestSender(
            q9b,
            p9b._error_queue,
            serve_engine_wire_mode="strict",
            should_stop=p9b._make_request_send_stop_callback(),
        )
        p9b._request_sender = sender_9b
        assert sender_9b.send(proxy_module.RawServeEngineFrame(b"w")) is True
        assert warmup_9b.wait(timeout=2.0)
        fail_9b = True
        p9b.result_queue = None
        p9b.worker_stats_queue = None
        p9b.kv_cache_events_queue = None
        p9b.dispatch_result_thread = None
        p9b.dispatch_stats_thread = None
        p9b.dispatch_kv_cache_events_thread = None
        p9b._frontend_postproc_pool = None
        p9b._WORKER_SHUTDOWN_TIMEOUT_S = 0.5
        p9b._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02
        p9b._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
        t9b = time.monotonic()
        with pytest.raises(RuntimeError, match="abort failed"):
            p9b.shutdown()
        assert (time.monotonic() - t9b) < 0.25
        assert p9b._engine_dead is True
        assert ops_9b == ["abandon"]
        p9b._shutdown_complete = True

        # (9c) Concurrent _engine_dead transition after shutdown() enters the normal MPI
        # wait loop tightens the deadline to _ENGINE_DEAD_WAIT_TIMEOUT_S promptly.
        ops_9c: list[str] = []
        fut_9c: concurrent.futures.Future = concurrent.futures.Future()
        p9c = _bare_proxy()
        p9c.workers_started = True
        p9c.doing_shutdown = True
        p9c._engine_dead = False
        p9c._fatal_error = None
        p9c._error_queue = queue.Queue()
        p9c._results = {}
        p9c._serve_engine_wire_mode = "off"
        p9c._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p9c.mpi_futures = [fut_9c]
        p9c.mpi_session = SimpleNamespace(
            shutdown=lambda wait=True: ops_9c.append("shutdown"),
            abandon=lambda: ops_9c.append("abandon"),
        )
        p9c._owns_mpi_session = True
        p9c.request_queue = None
        p9c._request_sender = None
        p9c.result_queue = None
        p9c.worker_stats_queue = None
        p9c.kv_cache_events_queue = None
        p9c.dispatch_result_thread = None
        p9c.dispatch_stats_thread = None
        p9c.dispatch_kv_cache_events_thread = None
        p9c._frontend_postproc_pool = None
        p9c._WORKER_SHUTDOWN_TIMEOUT_S = 0.6
        p9c._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.02
        p9c._shutdown_sentinel_pending = False
        p9c._shutdown_sentinel_dispatched = True

        def _flip_dead_soon():
            time.sleep(0.03)
            p9c._mark_engine_dead(RuntimeError("concurrent sentinel death"))

        flipper_9c = threading.Thread(target=_flip_dead_soon, daemon=True)
        flipper_9c.start()
        try:
            t9c = time.monotonic()
            p9c.shutdown()
            assert (time.monotonic() - t9c) < 0.25
            assert p9c._engine_dead is True
            assert ops_9c == ["abandon"]
        finally:
            flipper_9c.join(timeout=2.0)
            p9c._shutdown_complete = True

        # (9d) Deterministic race between top-of-loop _engine_dead check and wait_slice,
        # plus tightening request_lane_deadline for subsequent sender close/join, plus
        # deduplicating a late-exiting sender error already surfaced via bg_err on retry.
        wait_timeouts_9d: list[float] = []
        orig_cf_wait = concurrent.futures.wait

        def _recording_wait(fs, timeout=None, return_when=concurrent.futures.ALL_COMPLETED):
            if timeout is not None:
                wait_timeouts_9d.append(timeout)
            return orig_cf_wait(fs, timeout=timeout, return_when=return_when)

        sender_join_timeouts_9d: list[float] = []
        shared_sender_err = OSError("late sender EIO")
        sender_alive_9d = True

        class _SlowThenDeadSender:
            _closed = True

            def close(self, timeout=None, send_sentinel=True):
                del send_sentinel
                if timeout is not None:
                    sender_join_timeouts_9d.append(timeout)
                return False

            def is_alive(self):
                return sender_alive_9d

            def shutdown_sentinel_state(self):
                return (sender_alive_9d, False)

            def consume_sentinel_error(self):
                return shared_sender_err if not sender_alive_9d else None

        fut_9d: concurrent.futures.Future = concurrent.futures.Future()
        p9d = _bare_proxy()
        p9d.workers_started = True
        p9d.doing_shutdown = True
        p9d._engine_dead = False
        p9d._fatal_error = None
        p9d._error_queue = queue.Queue()
        p9d._results = {}
        p9d._serve_engine_wire_mode = "off"
        p9d._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p9d.mpi_futures = [fut_9d]
        p9d.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
        p9d._owns_mpi_session = True
        p9d.request_queue = _RemoteQ()
        p9d._request_sender = _SlowThenDeadSender()
        p9d.result_queue = None
        p9d.worker_stats_queue = None
        p9d.kv_cache_events_queue = None
        p9d.dispatch_result_thread = None
        p9d.dispatch_stats_thread = None
        p9d.dispatch_kv_cache_events_thread = None
        p9d._frontend_postproc_pool = None
        p9d._WORKER_SHUTDOWN_TIMEOUT_S = 180.0
        p9d._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.01
        p9d._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
        p9d._shutdown_sentinel_pending = True
        p9d._shutdown_sentinel_dispatched = False

        # First _try_deliver_pending_shutdown_sentinel flips _engine_dead=True AND clears
        # _shutdown_sentinel_pending during the loop, verifying wait_slice stays bounded and
        # _close_request_lane gets tightened deadline (not 180s).
        flip_calls_9d = 0

        def _flip_during_retry(*, deadline=None):
            nonlocal flip_calls_9d
            del deadline
            flip_calls_9d += 1
            if flip_calls_9d == 2:
                p9d._shutdown_sentinel_pending = False
                p9d._engine_dead = True
            return None

        p9d._try_deliver_pending_shutdown_sentinel = _flip_during_retry  # type: ignore[method-assign]
        # Queue the late sender error right before bg_err drain on shutdown #1 (while sender
        # is still alive during _close_request_lane, then finishes right before shutdown #2).
        p9d._error_queue.put(shared_sender_err)
        monkeypatch.setattr(concurrent.futures, "wait", _recording_wait)
        try:
            t9d = time.monotonic()
            with pytest.raises(OSError, match="late sender EIO"):
                p9d.shutdown()
            assert (time.monotonic() - t9d) < 0.5
            assert all(t <= 0.1 for t in wait_timeouts_9d)
            assert sender_join_timeouts_9d and all(t <= 0.1 for t in sender_join_timeouts_9d)
            assert p9d._shutdown_complete is False

            # Sender now exits with the exact same exception already surfaced via bg_err;
            # retry shutdown must finish cleanly without re-raising the duplicate error.
            sender_alive_9d = False
            p9d._engine_dead = False
            p9d.shutdown()
            assert p9d._engine_dead is True
            assert p9d._shutdown_complete is True
        finally:
            monkeypatch.setattr(concurrent.futures, "wait", orig_cf_wait)
            p9d._shutdown_complete = True

        # (9e) Initial local-MPI sentinel retry uses a short slice when engine death has not
        # been observed yet, and flipping _engine_dead during that initial retry (or while
        # contending on request_send_lock) tightens request_lane_deadline before entering the
        # dead-engine branch and _close_request_lane().
        p9e = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
        p9e.workers_started = True
        p9e.doing_shutdown = True
        p9e._shutdown_complete = False
        p9e._engine_dead = False
        p9e._remote_worker_dead = False
        p9e._shutdown_sentinel_pending = True
        p9e._shutdown_sentinel_dispatched = False
        p9e._shutdown_sentinel_error = None
        p9e._shutdown_sentinel_error_recorded = False
        p9e._reported_shutdown_errors = []
        p9e._request_transport_closed = False
        p9e._request_queue_closed = False
        p9e._active_shutdown_deadline = None
        p9e._request_shutdown_deadline = None
        p9e._serve_engine_wire_mode = "off"
        p9e._worker_response_shm_token = None
        p9e._error_queue = queue.Queue()
        p9e._admission_lock = threading.Lock()
        p9e._shutdown_lock = threading.RLock()
        p9e._ENGINE_DEAD_WAIT_TIMEOUT_S = 0.01
        p9e._WORKER_SHUTDOWN_TIMEOUT_S = 180.0
        p9e.mpi_futures = [concurrent.futures.Future()]
        p9e.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
        p9e.request_queue = SimpleNamespace(close=lambda: None, abandon_on_del=lambda: None)
        p9e._stop_dispatch_thread = lambda drain=True: True  # type: ignore[method-assign]
        p9e._close_profile_control = lambda: True  # type: ignore[method-assign]
        p9e._close_frontend_services = lambda: None  # type: ignore[method-assign]
        p9e._close_rpc_client = lambda: True  # type: ignore[method-assign]
        p9e._close_aux_ipc_queues = lambda: None  # type: ignore[method-assign]
        p9e._flush_proxy_wire_on_shutdown = lambda **kw: True  # type: ignore[method-assign]

        lock_timeouts_9e: list[float | None] = []
        sender_timeouts_9e: list[float | None] = []

        class _ContendedLock9e:
            def acquire(self, blocking=True, timeout=-1):
                if not blocking:
                    lock_timeouts_9e.append(0.0)
                elif timeout < 0:
                    lock_timeouts_9e.append(None)
                else:
                    lock_timeouts_9e.append(float(timeout))
                p9e._engine_dead = True
                return False

            def release(self):
                pass

        class _LingeringSender9e:
            _closed = False

            def close(self, *, timeout=None, send_sentinel=False):
                del send_sentinel
                sender_timeouts_9e.append(None if timeout is None else float(timeout))
                self._closed = True
                return False

            def is_alive(self):
                return True

            def shutdown_sentinel_state(self):
                return (True, False)

            def consume_sentinel_error(self):
                return None

        # Sub-case 1: no sender, direct writer holds request_send_lock during initial retry
        # and engine dies mid-wait -> lock.acquire() gets bounded <= 0.1s slice, never 180s.
        p9e._request_send_lock = _ContendedLock9e()  # type: ignore[assignment]
        p9e._request_sender = None
        t9e = time.monotonic()
        p9e.shutdown()
        assert (time.monotonic() - t9e) < 0.5
        assert lock_timeouts_9e and all(t is not None and 0.0 <= t <= 0.1 for t in lock_timeouts_9e)
        assert p9e._engine_dead is True

        # Sub-case 2: _engine_dead flips True during initial retry (after initial check,
        # before entering `if self._engine_dead:`) -> _close_request_lane() receives the
        # tightened dead_deadline, so lingering sender.close() gets timeout <= 0.1s (not 180s).
        p9e.workers_started = True
        p9e._engine_dead = False
        p9e._shutdown_sentinel_pending = True
        p9e._active_shutdown_deadline = None
        p9e._request_shutdown_deadline = None
        p9e._request_send_lock = threading.Lock()
        p9e._request_sender = _LingeringSender9e()  # type: ignore[assignment]

        def _flip_on_first_retry(*, deadline=None):
            del deadline
            p9e._engine_dead = True
            p9e._shutdown_sentinel_pending = False
            return None

        p9e._try_deliver_pending_shutdown_sentinel = _flip_on_first_retry  # type: ignore[method-assign]
        t9e2 = time.monotonic()
        p9e.shutdown()
        assert (time.monotonic() - t9e2) < 0.5
        assert sender_timeouts_9e and all(
            t is not None and 0.0 <= t <= 0.1 for t in sender_timeouts_9e
        )

        # Sub-case 3: MPI futures already finished (_engine_dead=False entering final
        # _close_request_lane), and _engine_dead flips True while acquiring
        # request_send_lock or waiting on sender.close() -> lane deadline is capped by
        # _REQUEST_SHUTDOWN_TIMEOUT_S (never 180s), initial wait uses <=50ms slice, and
        # second wait after engine death tightens to _ENGINE_DEAD_WAIT_TIMEOUT_S (10ms).
        done_fut_9e = concurrent.futures.Future()
        done_fut_9e.set_result(None)
        p9e.mpi_futures = [done_fut_9e]
        p9e._REQUEST_SHUTDOWN_TIMEOUT_S = 0.25
        p9e.workers_started = True
        p9e._engine_dead = False
        p9e._shutdown_sentinel_pending = False
        p9e._request_transport_closed = True
        p9e._request_queue_closed = False
        p9e._active_shutdown_deadline = None
        p9e._request_shutdown_deadline = None
        p9e._request_sender = None
        lock_timeouts_9e.clear()
        p9e._request_send_lock = _ContendedLock9e()  # type: ignore[assignment]
        observed_lane_deadlines: list[float | None] = []
        orig_close_lane_9e = p9e._close_request_lane

        def _recording_close_lane_9e(*, deadline_override=None):
            observed_lane_deadlines.append(deadline_override)
            return orig_close_lane_9e(deadline_override=deadline_override)

        p9e._close_request_lane = _recording_close_lane_9e  # type: ignore[method-assign]
        t9e3 = time.monotonic()
        p9e.shutdown()
        assert (time.monotonic() - t9e3) < 0.5
        assert observed_lane_deadlines and all(
            d is not None and (d - t9e3) <= 1.0 for d in observed_lane_deadlines
        )
        assert len(lock_timeouts_9e) >= 2
        assert all(t is not None and t >= 0.0 for t in lock_timeouts_9e)
        assert 0.0 < lock_timeouts_9e[0] <= 0.05
        assert 0.0 <= lock_timeouts_9e[1] <= p9e._ENGINE_DEAD_WAIT_TIMEOUT_S + 0.02
        assert p9e._engine_dead is True

        p9e.workers_started = True
        p9e._engine_dead = False
        p9e._shutdown_sentinel_pending = False
        p9e._request_transport_closed = False
        p9e._request_queue_closed = False
        p9e._active_shutdown_deadline = None
        p9e._request_shutdown_deadline = None
        p9e._request_send_lock = threading.Lock()
        sender_timeouts_9e.clear()
        observed_lane_deadlines.clear()

        class _FlippingSender9e(_LingeringSender9e):
            def close(self, *, timeout=None, send_sentinel=False):
                res = super().close(timeout=timeout, send_sentinel=send_sentinel)
                p9e._engine_dead = True
                return res

        p9e._request_sender = _FlippingSender9e()  # type: ignore[assignment]
        t9e4 = time.monotonic()
        p9e.shutdown()
        assert (time.monotonic() - t9e4) < 0.5
        assert observed_lane_deadlines and all(
            d is not None and (d - t9e4) <= 1.0 for d in observed_lane_deadlines
        )
        assert len(sender_timeouts_9e) >= 2
        assert all(t is not None and t >= 0.0 for t in sender_timeouts_9e)
        assert 0.0 < sender_timeouts_9e[0] <= 0.05
        assert 0.0 <= sender_timeouts_9e[1] <= p9e._ENGINE_DEAD_WAIT_TIMEOUT_S + 0.02
        assert p9e._engine_dead is True
        p9e._shutdown_complete = True

        # (9f) Cross-session _DEFERRED_SHM_REAP_LOCK contention must NOT block normal
        # shutdown() in either wire_mode="off" (early return) or wire_mode="strict"
        # (non-blocking reap + daemon reaper).
        for wire_mode_9f in ("off", "strict"):
            p9f = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
            p9f.workers_started = True
            p9f.doing_shutdown = True
            p9f._shutdown_complete = False
            p9f._engine_dead = False
            p9f._remote_worker_dead = False
            p9f._shutdown_sentinel_pending = False
            p9f._shutdown_sentinel_dispatched = True
            p9f._shutdown_sentinel_error = None
            p9f._shutdown_sentinel_error_recorded = False
            p9f._reported_shutdown_errors = []
            p9f._request_transport_closed = True
            p9f._request_queue_closed = True
            p9f._active_shutdown_deadline = None
            p9f._request_shutdown_deadline = None
            p9f._serve_engine_wire_mode = wire_mode_9f
            p9f._worker_response_shm_token = None
            p9f._rank0_process_identity = None
            p9f._error_queue = queue.Queue()
            p9f._admission_lock = threading.Lock()
            p9f._shutdown_lock = threading.RLock()
            p9f._request_send_lock = threading.RLock()
            p9f._request_sender = None
            p9f._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
            p9f.mpi_futures = [done_fut_9e]
            p9f.mpi_session = SimpleNamespace(shutdown=lambda wait=True: None, abandon=lambda: None)
            p9f._owns_mpi_session = True
            p9f._mpi_session_closed = False
            p9f.request_queue = SimpleNamespace(close=lambda: None, abandon_on_del=lambda: None)
            p9f._stop_dispatch_thread = lambda drain=True: True  # type: ignore[method-assign]
            p9f._close_profile_control = lambda: True  # type: ignore[method-assign]
            p9f._close_frontend_services = lambda: None  # type: ignore[method-assign]
            p9f._close_rpc_client = lambda: True  # type: ignore[method-assign]
            p9f._close_aux_ipc_queues = lambda: None  # type: ignore[method-assign]
            p9f._flush_proxy_wire_on_shutdown = lambda **kw: True  # type: ignore[method-assign]

            with proxy_wire._DEFERRED_SHM_REAP_LOCK:
                t9f_thread = threading.Thread(target=p9f.shutdown, daemon=True)
                t9f_thread.start()
                t9f_thread.join(timeout=1.0)
                assert not t9f_thread.is_alive(), (
                    f"shutdown(wire_mode={wire_mode_9f!r}) blocked on _DEFERRED_SHM_REAP_LOCK"
                )
            assert p9f._shutdown_complete is True

        # (10) Immediate unlink paths preserve failed SHM locations on transient OSError
        # and let the deferred reaper reclaim them once the error clears.
        real_unlink_shm = wc.unlink_shm
        for fn_name, fn_call in (
            ("cleanup", proxy_wire.cleanup_proxy_pending_shm),
            ("reset", proxy_wire.reset_proxy_wire_state),
        ):
            tr_name = f"{wc._SHM_DEFAULT_PREFIX}tr_{fn_name}_{uuid.uuid4().hex[:10]}"
            tr_path = wc._shm_path_for_name(tr_name)
            tr_path.write_bytes(b"t" * 64)
            try:
                tr_session_key = object()
                proxy_wire._track_pending_shm(
                    proxy_wire._seq_state_key(0, session_key=tr_session_key),
                    1,
                    [proxy_wire.pb.common_pb2.ShmLocation(name=tr_name, offset=0, size=64)],
                )
                allow_unlink = threading.Event()

                def _flaky_unlink(loc, *, _target=tr_name, _allow=allow_unlink):
                    if loc.name == _target and not _allow.is_set():
                        raise OSError("transient unlink failure")
                    return real_unlink_shm(loc)

                monkeypatch.setattr(wc, "unlink_shm", _flaky_unlink)
                fn_call(0, session_key=tr_session_key)
                # While OSError persists, location stays on disk and tracked in _DEFERRED_FUTURE_SHM.
                assert tr_path.exists()
                with proxy_wire._PROXY_SEQ_LOCK:
                    tracked_names = {
                        loc.name
                        for entry in proxy_wire._DEFERRED_FUTURE_SHM.values()
                        for loc in entry.locs
                    }
                assert tr_name in tracked_names
                allow_unlink.set()
                deadline_10 = time.monotonic() + 3.0
                while tr_path.exists() and time.monotonic() < deadline_10:
                    time.sleep(0.02)
                assert not tr_path.exists()
            finally:
                monkeypatch.setattr(wc, "unlink_shm", real_unlink_shm)
                tr_path.unlink(missing_ok=True)

        # (11) End-to-end proxy shutdown retry with same-host pid_namespace=None rank 0:
        # first shutdown times out on sentinel (unlinking unread request SHM immediately
        # while retaining worker response SHM), then worker exits and RemoteWorkerDeath
        # lets retry shutdown sweep response SHM.
        unmon_id = wpm.WorkerProcessIdentity(
            rank=0,
            pid=child.pid,
            start_time=rank0_id.start_time,
            hostname=rank0_id.hostname,
            pid_namespace=None,
        )
        assert wpm.is_worker_process_deferrable(unmon_id) is False
        u_req_name = f"{wc._SHM_DEFAULT_PREFIX}unmon_e2e_{uuid.uuid4().hex[:10]}"
        u_req_path = wc._shm_path_for_name(u_req_name)
        u_req_path.write_bytes(b"q" * 64)
        u_resp_token = f"unmonr_{uuid.uuid4().hex[:10]}"
        u_resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{u_resp_token}_0")
        u_resp_path.write_bytes(b"r" * 64)
        u_e2e_session = object()
        u_e2e_key = proxy_wire._seq_state_key(0, session_key=u_e2e_session)
        try:
            proxy_wire._track_pending_shm(
                u_e2e_key,
                7,
                [proxy_wire.pb.common_pb2.ShmLocation(name=u_req_name, offset=0, size=64)],
            )
            u_remote_dead = {"dead": False}
            u_remote_session = object.__new__(RemoteMpiCommSessionClient)
            u_remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
            u_remote_session.abandon = lambda: None  # type: ignore[method-assign]
            u_remote_session.check_worker_error = (  # type: ignore[method-assign]
                lambda: RuntimeError("remote worker exited before reading")
                if u_remote_dead["dead"]
                else None
            )
            u_remote_session.has_worker_death = (  # type: ignore[method-assign]
                lambda: u_remote_dead["dead"]
            )

            class _BusyRemoteQ11:
                def __init__(self):
                    self.closed = False

                def put_raw_bytes(self, *args, **kwargs):
                    del args, kwargs
                    return False

                def close(self):
                    self.closed = True

            monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", lambda *a, **kw: False)
            p11 = _bare_proxy()
            p11.workers_started = True
            p11.doing_shutdown = False
            p11._engine_dead = False
            p11._remote_worker_dead = False
            p11._rank0_process_dead = False
            p11._rank0_process_identity = unmon_id
            p11._fatal_error = None
            p11._error_queue = queue.Queue()
            p11._results = {}
            p11._serve_engine_wire_mode = "strict"
            p11._wire_session_key = u_e2e_session
            p11._frontend_id = 0
            p11._worker_response_shm_token = u_resp_token
            p11._worker_process_monitor = SimpleNamespace(close=lambda: None)
            p11.mpi_futures = []
            p11.mpi_session = u_remote_session
            p11._owns_mpi_session = True
            p11.request_queue = _BusyRemoteQ11()
            p11._request_sender = None
            p11.result_queue = None
            p11.worker_stats_queue = None
            p11.kv_cache_events_queue = None
            p11.dispatch_result_thread = None
            p11.dispatch_stats_thread = None
            p11.dispatch_kv_cache_events_thread = None
            p11._frontend_postproc_pool = None
            p11._REQUEST_SHUTDOWN_TIMEOUT_S = 0.04
            p11._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.04

            p11.shutdown()
            assert p11._shutdown_complete is True
            assert p11.request_queue.closed is True
            assert not u_req_path.exists()
            assert u_resp_path.exists()
            with proxy_wire._PROXY_SEQ_LOCK:
                assert u_e2e_key not in proxy_wire._PROXY_PENDING_SHM

            u_remote_dead["dead"] = True
            p11.shutdown()
            assert p11._shutdown_complete is True
            assert not u_resp_path.exists()
        finally:
            proxy_wire.reset_proxy_wire_state(0, session_key=u_e2e_session, unlink_pending_shm=True)
            u_req_path.unlink(missing_ok=True)
            u_resp_path.unlink(missing_ok=True)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        proxy_wire.reap_deferred_pending_shm()
        proxy_wire._atexit_reap_deferred_shm()
        proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
        proxy_wire._DEFERRED_SHM_WAKE_EVENT.clear()
        local_shm_path.unlink(missing_ok=True)
        resp_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_proxy_shutdown_retries_direct_response_shm_sweep_after_transient_io_error(monkeypatch):
    """Direct response SHM sweep OSError keeps _shutdown_complete=False so retry sweeps and clears token."""
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

    calls = 0

    def _flaky_sweep(token, *, raise_on_error=False):
        nonlocal calls
        calls += 1
        if calls == 1:
            if raise_on_error:
                raise OSError("transient dir scan failure")
            return 0
        return 1

    monkeypatch.setattr(wc, "sweep_shm_token", _flaky_sweep)

    proxy = _bare_proxy()
    proxy.workers_started = False
    proxy._serve_engine_wire_mode = "strict"
    proxy._num_frontends = 1
    proxy._rank0_process_dead = True
    proxy._mpi_session_closed = True
    proxy._worker_response_shm_token = "tok_retry_direct"

    proxy.shutdown()
    assert calls == 1
    assert proxy._worker_response_shm_token == "tok_retry_direct"
    assert proxy._shutdown_complete is False

    proxy.shutdown()
    assert calls == 2
    assert proxy._worker_response_shm_token is None
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_deferred_shm_reaper_unverified_gone_pid_backs_off_and_atexit_does_not_spawn_reaper(
    monkeypatch,
):
    """Unverified exited PID backs off (no busy-loop), and executor atexit does not start a daemon reaper."""
    import subprocess
    import sys
    import time
    import uuid
    import weakref

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor import worker_process_monitor as wpm
    from tensorrt_llm.llmapi.engine_client import executor as executor_mod
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    # Part 1: Exited PID whose /proc namespace became unreadable must back off instead of busy-looping,
    # and transient unreadable /proc at registration must retain deferred SHM until recovery.
    self_id = wpm.capture_worker_process_identity(0)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=5)
    gone_id = self_id._replace(pid=child.pid, start_time=12345)
    probes = 0

    def _counting_dead(identity):
        nonlocal probes
        if identity == gone_id:
            probes += 1
            return False
        return wpm.is_worker_process_dead(identity)

    monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.05)
    monkeypatch.setattr(proxy_wire, "is_worker_process_dead", _counting_dead)
    monkeypatch.setattr(wpm, "_read_pid_namespace", lambda _pid: None)
    try:
        # Even with unreadable /proc/self/ns/pid, same-host identity is still deferrable.
        assert wpm.is_worker_process_deferrable(gone_id) is True
        assert proxy_wire.defer_remote_response_shm_sweep("tok_unverified", gone_id) is True
        time.sleep(0.18)
        assert 1 <= probes <= 10
    finally:
        proxy_wire._DEFERRED_SHM_STOP_EVENT.set()
        reaper = proxy_wire._DEFERRED_SHM_REAPER_THREAD
        if reaper is not None and reaper.is_alive():
            reaper.join(timeout=2.0)
        with proxy_wire._PROXY_SEQ_LOCK:
            proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.pop(gone_id, None)
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()

    # Part 2: First deferred registration triggered from GenerationExecutor's atexit
    # callback must NOT spawn a daemon reaper and must synchronously drain dead SHM.
    atexit_resp_tok = f"atexitexec_{uuid.uuid4().hex[:10]}"
    atexit_resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{atexit_resp_tok}_0")
    atexit_resp_path.write_bytes(b"e" * 64)
    try:
        orig_atexit_flag = executor_mod._EXECUTOR_ATEXIT_RUNNING
        seen_reaper_started = False

        class _DummyExec:
            def shutdown(self):
                nonlocal seen_reaper_started
                assert (
                    proxy_wire.defer_remote_response_shm_sweep(
                        atexit_resp_tok,
                        self_id._replace(pid=child.pid, start_time=1),
                    )
                    is True
                )
                seen_reaper_started = proxy_wire._DEFERRED_SHM_REAPER_THREAD is not None

        monkeypatch.undo()
        dummy = _DummyExec()
        executor_mod._atexit_shutdown_executor(weakref.ref(dummy), _DummyExec.shutdown)
        assert executor_mod._EXECUTOR_ATEXIT_RUNNING is True
        assert seen_reaper_started is False
        assert not atexit_resp_path.exists()
    finally:
        executor_mod._EXECUTOR_ATEXIT_RUNNING = orig_atexit_flag
        proxy_wire._DEFERRED_SHM_ATEXIT_RUNNING = False
        proxy_wire._DEFERRED_SHM_STOP_EVENT.clear()
        atexit_resp_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_deferred_shm_reaper_start_failure_preserves_other_session_unlink_and_recovers(
    monkeypatch,
):
    """Thread.start() failure does not drop another session's direct unlink and later calls restart reaper."""
    import subprocess
    import sys
    import threading
    import time
    import uuid

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor import worker_process_monitor as wpm
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    local_shm = f"{wc._SHM_DEFAULT_PREFIX}local_unlink_{uuid.uuid4().hex[:12]}"
    local_path = wc._shm_path_for_name(local_shm)
    local_path.write_bytes(b"l" * 64)
    resp_tok = f"rec{uuid.uuid4().hex[:8]}"
    resp_name = f"{wc._SHM_DEFAULT_PREFIX}{resp_tok}_0001"
    resp_path = wc._shm_path_for_name(resp_name)
    resp_path.write_bytes(b"r" * 64)
    try:
        worker_id = wpm.capture_worker_process_identity(0, pid=child.pid)
        monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.05)

        start_attempts = 0
        real_start = threading.Thread.start

        def _flaky_start(self):
            nonlocal start_attempts
            if self.name == "proxy-deferred-shm-reaper":
                start_attempts += 1
                if start_attempts <= 2:
                    raise RuntimeError("simulated thread exhaustion")
            return real_start(self)

        monkeypatch.setattr(threading.Thread, "start", _flaky_start)

        # 1st attempt: register deferred response token -> Thread.start() fails cleanly.
        assert proxy_wire.defer_remote_response_shm_sweep(resp_tok, worker_id) is True
        assert start_attempts == 1
        assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is None

        # 2nd attempt: unrelated session resets with unlink_pending_shm=True -> Thread.start()
        # fails again, yet local_path MUST still be unlinked (no leak).
        other_session = object()
        proxy_wire._track_pending_shm(
            proxy_wire._seq_state_key(0, session_key=other_session),
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=local_shm, offset=0, size=64)],
        )
        proxy_wire.reset_proxy_wire_state(0, session_key=other_session, unlink_pending_shm=True)
        assert start_attempts == 2
        assert not local_path.exists()
        assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is None

        # 3rd attempt: non-registering defer_remote_response_shm_sweep("", None) recovers reaper!
        assert proxy_wire.defer_remote_response_shm_sweep("", None) is False
        assert start_attempts == 3
        assert proxy_wire._DEFERRED_SHM_REAPER_THREAD is not None

        # Kill child -> recovered daemon reaper automatically sweeps resp_path.
        child.kill()
        child.wait(timeout=5)
        deadline = time.monotonic() + 3.0
        while resp_path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not resp_path.exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        proxy_wire.reap_deferred_pending_shm()
        local_path.unlink(missing_ok=True)
        resp_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_worker_process_monitor_rejects_unreadable_pid_namespace(monkeypatch):
    """Unreadable PID namespaces must not treat foreign-namespace PIDs as dead."""
    import socket

    from tensorrt_llm.executor import worker_process_monitor as wpm

    monkeypatch.setattr(wpm, "_read_pid_namespace", lambda _pid: None)
    monkeypatch.setattr(wpm, "_read_process_state", lambda _pid: None)
    identity = wpm.WorkerProcessIdentity(
        rank=0,
        pid=999999,
        start_time=12345,
        hostname=socket.gethostname(),
        pid_namespace=None,
    )
    assert wpm.is_worker_process_monitorable(identity) is False
    assert wpm.is_worker_process_dead(identity) is False


@pytest.mark.cpu_only
def test_proxy_shutdown_late_remote_death_supersedes_sentinel_timeout(monkeypatch):
    """Confirmed remote worker death discovered after sentinel timeout supersedes TimeoutError."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    death_ready = False
    queue_closed = False
    sentinel_attempts = 0

    class _AlwaysBusyRemoteQueue:
        def put_noblock(self, obj, retry=0):
            nonlocal sentinel_attempts
            del obj, retry
            sentinel_attempts += 1
            raise zmq.Again()

        def send_raw_interruptible(self, payload, should_stop):
            del payload, should_stop

        def send_raw_noblock(self, payload, timeout_ms=0, *, raise_on_transport_error=False):
            del payload, timeout_ms, raise_on_transport_error
            return False

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            nonlocal queue_closed
            queue_closed = True

    def fake_check_worker_error():
        if death_ready:
            return RuntimeError("remote worker died during cleanup")
        return None

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.abandon = lambda: None  # type: ignore[method-assign]
    remote_session.check_worker_error = fake_check_worker_error  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy.doing_shutdown = False
    proxy._shutdown_sentinel_pending = False
    proxy._engine_dead = False
    proxy._remote_worker_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _AlwaysBusyRemoteQueue()
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.02
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.02
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    orig_retry = proxy._retry_remote_shutdown_sentinel
    retry_results: list[BaseException | None] = []

    def _recording_retry():
        res = orig_retry()
        retry_results.append(res)
        return res

    proxy._retry_remote_shutdown_sentinel = _recording_retry  # type: ignore[method-assign]

    orig_close_aux = proxy._close_aux_ipc_queues

    def _trigger_death_during_aux_close():
        nonlocal death_ready
        # Verify sentinel retry genuinely timed out and gave up the quit sentinel.
        assert retry_results and isinstance(retry_results[-1], TimeoutError)
        assert proxy._shutdown_sentinel_pending is False
        assert sentinel_attempts >= 1
        death_ready = True
        return orig_close_aux()

    proxy._close_aux_ipc_queues = _trigger_death_during_aux_close  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="remote worker died during cleanup"):
        proxy.shutdown()
    assert proxy._remote_worker_dead is True
    assert queue_closed is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True
    assert not proxy._reported_shutdown_errors


@pytest.mark.cpu_only
def test_proxy_shutdown_retry_does_not_rethrow_already_reported_sender_sentinel_error(monkeypatch):
    """Retrying shutdown after another close failure must not re-raise a reported sentinel error."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    sentinel_err = OSError("permanent sender sentinel error")
    warmup_sent = threading.Event()

    class _FailingSentinelQueue:
        def put_interruptible(self, obj, should_stop):
            del should_stop
            if obj is None:
                raise sentinel_err
            warmup_sent.set()

        def put_noblock(self, obj, retry=0):
            del obj, retry
            raise sentinel_err

        def send_raw_interruptible(self, payload, should_stop):
            del payload, should_stop

        def send_raw_noblock(self, payload, timeout_ms=0, *, raise_on_transport_error=False):
            del payload, timeout_ms
            if raise_on_transport_error:
                raise sentinel_err
            return False

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    # Pre-existing background error ahead of the sender's sentinel error in _error_queue.
    proxy._error_queue.put_nowait(RuntimeError("earlier background error"))
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = _FailingSentinelQueue()
    proxy._request_sender = proxy_module._RequestSender(
        proxy.request_queue,
        proxy._error_queue,
        serve_engine_wire_mode="off",
        should_stop=lambda: False,
    )
    # Warm up the sender so its background thread is live and delivers the sentinel itself,
    # publishing sentinel_err to BOTH _sentinel_error and _error_queue.
    proxy._request_sender.send("warmup")
    assert warmup_sent.wait(5.0)
    assert proxy._request_sender._thread is not None and proxy._request_sender._thread.is_alive()

    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.5
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    profile_close_attempts = 0

    def _flaky_profile_close():
        nonlocal profile_close_attempts
        profile_close_attempts += 1
        # First shutdown leaves profile control unclosed without raising so
        # _shutdown_complete stays False and shutdown() can be retried.
        return profile_close_attempts >= 2

    proxy._close_profile_control = _flaky_profile_close  # type: ignore[method-assign]

    with pytest.raises(OSError, match="permanent sender sentinel error") as exc_info:
        proxy.shutdown()
    assert exc_info.value is sentinel_err
    assert proxy._shutdown_complete is False
    # Prove the duplicate sentinel_err is still sitting in _error_queue behind the drained
    # earlier background error before retry.
    assert proxy._error_queue.qsize() == 1
    assert proxy._error_queue.queue[0] is sentinel_err

    # Retry completes remaining teardown and must NOT re-raise the duplicate sentinel_err.
    proxy.shutdown()
    assert proxy._shutdown_complete is True
    assert proxy._error_queue.empty()
    assert not proxy._reported_shutdown_errors


@pytest.mark.cpu_only
def test_proxy_shutdown_remote_mpi_late_permanent_sentinel_error_supersedes_timeout(monkeypatch):
    """Late permanent sentinel error from _RequestSender supersedes remote retry TimeoutError."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    sender_exited = False
    permanent_err = zmq.ZMQError(zmq.ENOTSOCK, "late sender permanent ENOTSOCK")

    class _LateFailingSender:
        def __init__(self):
            self._closed = False
            self._err: BaseException | None = None

        def is_alive(self) -> bool:
            return not sender_exited

        def close(self, *, timeout=None, send_sentinel=False) -> bool:
            del timeout, send_sentinel
            self._closed = True
            return False

        def shutdown_sentinel_state(self):
            return (not sender_exited, False)

        def consume_sentinel_error(self):
            err = self._err
            self._err = None
            return err

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    sender = _LateFailingSender()
    closed = False
    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._remote_worker_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = SimpleNamespace(
        transfer_thread_ownership=lambda: None,
        abandon_on_del=lambda: None,
        close=lambda: None,
    )

    def mark_closed():
        nonlocal closed
        closed = True

    proxy.request_queue.close = mark_closed
    proxy._request_sender = sender  # type: ignore[assignment]
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.06
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    orig_retry = proxy._retry_remote_shutdown_sentinel

    def retry_then_sender_fails_permanently():
        nonlocal sender_exited
        err = orig_retry()
        assert isinstance(err, TimeoutError)
        # Sender encounters a permanent transport error and exits just before _close_request_lane().
        sender._err = permanent_err
        sender_exited = True
        return err

    proxy._retry_remote_shutdown_sentinel = (  # type: ignore[method-assign]
        retry_then_sender_fails_permanently
    )

    with pytest.raises(zmq.ZMQError, match="late sender permanent ENOTSOCK"):
        proxy.shutdown()
    assert closed is True
    assert proxy._shutdown_sentinel_pending is False
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_concurrent_close_request_sender_does_not_lose_sender_sentinel_error():
    """Atomic consume+record under admission_lock prevents concurrent shutdown from missing sender errors."""
    entered_consume = threading.Event()
    resume_consume = threading.Event()
    second_waiting_on_lock = threading.Event()
    second_thread_id: list[int] = []
    sync_results: list[bool] = []
    sentinel_err = RuntimeError("permanent sender sentinel failure")

    class _ObservableAdmissionLock:
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if (
                second_thread_id
                and threading.get_ident() == second_thread_id[0]
                and not second_waiting_on_lock.is_set()
            ):
                assert not self._lock.acquire(blocking=False)
                second_waiting_on_lock.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()
            return False

    class _PausingSender:
        def __init__(self):
            self._err: BaseException | None = sentinel_err

        def close(self, *, timeout=None, send_sentinel=False) -> bool:
            del timeout, send_sentinel
            return False

        def shutdown_sentinel_state(self):
            return False, False

        def consume_sentinel_error(self):
            err = self._err
            self._err = None
            if err is not None:
                entered_consume.set()
                sync_results.append(resume_consume.wait(timeout=2.0))
            return err

    proxy = _bare_proxy()
    proxy._admission_lock = _ObservableAdmissionLock()  # type: ignore[assignment]
    proxy._request_transport_closed = False
    proxy._shutdown_sentinel_dispatched = False
    proxy._request_queue_closed = False
    proxy._shutdown_sentinel_pending = True
    proxy._serve_engine_wire_mode = "strict"
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 1.0
    proxy.request_queue = object()
    proxy._request_sender = _PausingSender()  # type: ignore[assignment]

    t_pre = threading.Thread(target=proxy._close_request_sender, kwargs={"send_sentinel": True})
    t_pre.start()
    second_err: list[BaseException | None] = []

    def run_second():
        second_thread_id.append(threading.get_ident())
        proxy._close_request_sender(send_sentinel=True)
        second_err.append(proxy._consume_shutdown_sentinel_error())

    t_shut = threading.Thread(target=run_second)
    try:
        assert entered_consume.wait(timeout=2.0)
        t_shut.start()
        # Wait deterministically until Thread B is actively blocked acquiring admission_lock.
        assert second_waiting_on_lock.wait(timeout=2.0)
        resume_consume.set()
        t_pre.join(timeout=2.0)
        t_shut.join(timeout=2.0)
    finally:
        resume_consume.set()
        t_pre.join(timeout=2.0)
        t_shut.join(timeout=2.0)

    assert not t_pre.is_alive()
    assert not t_shut.is_alive()
    assert sync_results == [True]
    assert second_err == [sentinel_err]
    assert proxy._consume_shutdown_sentinel_error() is None


@pytest.mark.cpu_only
def test_concurrent_close_request_sender_does_not_send_duplicate_sentinel(monkeypatch):
    """Atomic dispatched/pending updates under admission_lock prevent duplicate sentinel delivery."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    sentinel_calls = 0
    paused_after_dispatched = threading.Event()
    resume_first = threading.Event()
    second_waiting_on_lock = threading.Event()
    second_thread_id: list[int] = []
    sync_results: list[bool] = []

    class _ObservableAdmissionLock:
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if (
                second_thread_id
                and threading.get_ident() == second_thread_id[0]
                and not second_waiting_on_lock.is_set()
            ):
                assert not self._lock.acquire(blocking=False)
                second_waiting_on_lock.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()
            return False

    def fake_send_sentinel(*args, **kwargs):
        del args, kwargs
        nonlocal sentinel_calls
        sentinel_calls += 1
        return True

    monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", fake_send_sentinel)

    class _PausingDispatchProxy(GenerationExecutorProxy):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if (
                name == "_shutdown_sentinel_dispatched"
                and value is True
                and threading.current_thread() is not threading.main_thread()
            ):
                paused_after_dispatched.set()
                sync_results.append(resume_first.wait(timeout=2.0))

    proxy = _PausingDispatchProxy.__new__(_PausingDispatchProxy)
    proxy._admission_lock = _ObservableAdmissionLock()  # type: ignore[assignment]
    proxy._request_transport_closed = False
    proxy._shutdown_sentinel_dispatched = False
    proxy._request_queue_closed = False
    proxy._shutdown_sentinel_pending = True
    proxy._shutdown_sentinel_warned = False
    proxy._serve_engine_wire_mode = "strict"
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 1.0
    proxy.request_queue = object()
    proxy._request_sender = None

    t_first = threading.Thread(target=proxy._close_request_sender, kwargs={"send_sentinel": True})
    t_first.start()
    second_done = threading.Event()

    def run_second():
        second_thread_id.append(threading.get_ident())
        proxy._close_request_sender(send_sentinel=True)
        second_done.set()

    t_second = threading.Thread(target=run_second)
    try:
        assert paused_after_dispatched.wait(timeout=2.0)
        t_second.start()
        # Wait deterministically until Thread B is actively blocked acquiring admission_lock.
        assert second_waiting_on_lock.wait(timeout=2.0)
        resume_first.set()
        assert second_done.wait(timeout=2.0)
        t_first.join(timeout=2.0)
        t_second.join(timeout=2.0)
    finally:
        resume_first.set()
        t_first.join(timeout=2.0)
        t_second.join(timeout=2.0)

    assert not t_first.is_alive()
    assert not t_second.is_alive()
    assert sync_results == [True]
    assert sentinel_calls == 1
    assert proxy._shutdown_sentinel_dispatched is True
    assert proxy._shutdown_sentinel_pending is False


@pytest.mark.cpu_only
def test_proxy_shutdown_background_error_does_not_recurse_or_mask_cleanup_error(monkeypatch):
    """Queued background error during incomplete teardown does not recurse into shutdown() or mask cleanup_err."""
    import zmq

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    attempts = 0
    admin_closes = 0

    class _RemoteQueue:
        def put_interruptible(self, payload, should_stop):
            del should_stop
            self.put_noblock(payload)

        def put_noblock(self, payload, retry=0):
            del retry
            nonlocal attempts
            if payload is None:
                attempts += 1
                if attempts == 1:
                    raise zmq.Again("HWM full")
                raise zmq.ZMQError(zmq.ENOTSOCK, "transport broken before bg error")

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    class _FlakyAdminClient:
        def close(self):
            nonlocal admin_closes
            admin_closes += 1
            if admin_closes == 1:
                raise RuntimeError("admin close failed")

    remote_session = object.__new__(RemoteMpiCommSessionClient)
    remote_session.shutdown = lambda wait=True: None  # type: ignore[method-assign]
    remote_session.check_worker_error = lambda: None  # type: ignore[method-assign]

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._error_queue = queue.Queue()
    proxy._error_queue.put_nowait(RuntimeError("queued worker failure"))
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = remote_session
    proxy._owns_mpi_session = True
    proxy.request_queue = _RemoteQueue()
    proxy._request_sender = None
    proxy._proto_admin_client = _FlakyAdminClient()
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    proxy._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.2
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    with pytest.raises(zmq.ZMQError, match="transport broken before bg error"):
        proxy.shutdown()
    # Must NOT have recursed into shutdown() to retry admin.close() early.
    assert admin_closes == 1
    assert isinstance(proxy._fatal_error, RuntimeError)
    assert "queued worker failure" in str(proxy._fatal_error)
    assert proxy._shutdown_complete is False

    # Explicit retry completes admin.close() cleanly.
    proxy.shutdown()
    assert admin_closes == 2
    assert proxy._shutdown_complete is True


@pytest.mark.cpu_only
def test_proxy_shutdown_retains_multi_frontend_ipc_dir_while_request_lane_open(
    monkeypatch, tmp_path
):
    """Multi-frontend ipc_dir stays on disk until request_queue actually closes."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    ipc_dir = tmp_path / "mf-ipc"
    ipc_dir.mkdir()
    (ipc_dir / "request.sock").write_text("sock", encoding="utf-8")

    sender_alive = True
    closed_calls = 0

    class _SlowSender:
        _closed = True

        def close(self, timeout=None, send_sentinel=False):
            del timeout, send_sentinel
            return not sender_alive

        def is_alive(self):
            return sender_alive

        def shutdown_sentinel_state(self):
            return sender_alive, not sender_alive

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy._multi_frontend_ipc_dir = str(ipc_dir)
    proxy._request_sender = _SlowSender()
    proxy.request_queue = SimpleNamespace(
        put_noblock=lambda *_a, **_kw: None,
        transfer_thread_ownership=lambda: None,
        abandon_on_del=lambda: None,
        close=lambda: nonlocal_close(),
    )
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.02
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    def nonlocal_close():
        nonlocal closed_calls
        closed_calls += 1

    # First shutdown (workers_started=True): sender still alive -> request lane stays open, ipc_dir kept.
    proxy.shutdown()
    assert closed_calls == 0
    assert ipc_dir.exists()
    assert proxy._multi_frontend_ipc_dir == str(ipc_dir)
    assert proxy._shutdown_complete is False

    # Retry while sender is still alive (workers_started=False): ipc_dir still kept.
    proxy.shutdown()
    assert closed_calls == 0
    assert ipc_dir.exists()
    assert proxy._multi_frontend_ipc_dir == str(ipc_dir)
    assert proxy._shutdown_complete is False

    # Once sender exits, retry closes request_queue and removes ipc_dir.
    sender_alive = False
    proxy.shutdown()
    assert closed_calls == 1
    assert not ipc_dir.exists()
    assert proxy._multi_frontend_ipc_dir is None
    assert proxy._shutdown_complete is True


@pytest.mark.parametrize("failing_attr", ["worker_init_status_queue", "_resource_governor_queue"])
def test_proxy_shutdown_retries_failed_aux_ipc_queue_close(monkeypatch, failing_attr: str):
    """Transient failure closing auxiliary IPC queues stays retriable on subsequent shutdown()."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    calls = {"worker_init_status_queue": 0, "_resource_governor_queue": 0}

    class _Queue:
        def __init__(self, name: str):
            self.name = name

        def close(self):
            calls[self.name] += 1
            if self.name == failing_attr and calls[self.name] == 1:
                raise RuntimeError(f"{self.name} close failed")

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = False
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = []
    proxy.mpi_session = None
    proxy._owns_mpi_session = False
    proxy.request_queue = SimpleNamespace(
        put_noblock=lambda *_a, **_kw: None,
        transfer_thread_ownership=lambda: None,
        abandon_on_del=lambda: None,
        close=lambda: None,
    )
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_init_status_queue = _Queue("worker_init_status_queue")
    proxy._resource_governor_queue = _Queue("_resource_governor_queue")
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    with pytest.raises(RuntimeError, match=f"{failing_attr} close failed"):
        proxy.shutdown()
    assert proxy._shutdown_complete is False
    assert calls["worker_init_status_queue"] == 1
    assert calls["_resource_governor_queue"] == 1

    # Retry closes only the previously failed queue without double-closing the healthy one.
    proxy.shutdown()
    assert proxy._shutdown_complete is True
    assert calls[failing_attr] == 2
    other_attr = (
        "_resource_governor_queue"
        if failing_attr == "worker_init_status_queue"
        else "worker_init_status_queue"
    )
    assert calls[other_attr] == 1


@pytest.mark.parametrize("engine_dead", [False, True])
def test_proxy_shutdown_retries_failed_owned_mpi_session_close(monkeypatch, engine_dead: bool):
    """Owned MPI session close failure stays retriable without re-waiting workers or re-closing transports."""
    import concurrent.futures

    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    session_calls = {"shutdown": 0, "abandon": 0}
    queue_closes = 0
    worker_result_calls = 0

    class _TrackedFuture(concurrent.futures.Future):
        def result(self, timeout=None):
            nonlocal worker_result_calls
            worker_result_calls += 1
            return super().result(timeout=timeout)

    worker_future = _TrackedFuture()
    worker_future.set_result(None)

    class _FlakySession:
        def shutdown(self):
            session_calls["shutdown"] += 1
            if session_calls["shutdown"] == 1:
                raise RuntimeError("owned mpi shutdown failed")

        def abandon(self):
            session_calls["abandon"] += 1
            if session_calls["abandon"] == 1:
                raise RuntimeError("owned mpi abandon failed")

    def close_queue():
        nonlocal queue_closes
        queue_closes += 1

    proxy = _bare_proxy()
    proxy.workers_started = True
    proxy._engine_dead = engine_dead
    proxy._serve_engine_wire_mode = "off"
    proxy._results = {}
    proxy._worker_process_monitor = SimpleNamespace(close=lambda: None)
    proxy.mpi_futures = [worker_future]
    proxy.mpi_session = _FlakySession()
    proxy._owns_mpi_session = True
    proxy.request_queue = SimpleNamespace(
        put_noblock=lambda *_a, **_kw: None,
        transfer_thread_ownership=lambda: None,
        abandon_on_del=lambda: None,
        close=close_queue,
    )
    proxy._request_sender = None
    proxy.result_queue = None
    proxy.worker_stats_queue = None
    proxy.kv_cache_events_queue = None
    proxy.dispatch_result_thread = None
    proxy.dispatch_stats_thread = None
    proxy.dispatch_kv_cache_events_thread = None
    proxy._frontend_postproc_pool = None
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    expected_method = "abandon" if engine_dead else "shutdown"
    with pytest.raises(RuntimeError, match=f"owned mpi {expected_method} failed"):
        proxy.shutdown()
    assert proxy.workers_started is False
    assert proxy._shutdown_complete is False
    assert proxy._mpi_session_closed is False
    assert queue_closes == 1
    assert session_calls[expected_method] == 1

    # Retry closes only the failed owned session; local queue and worker waits are not repeated.
    result_calls_after_first = worker_result_calls
    proxy.shutdown()
    assert proxy._shutdown_complete is True
    assert proxy._mpi_session_closed is True
    assert queue_closes == 1
    assert worker_result_calls == result_calls_after_first
    assert session_calls[expected_method] == 2


@pytest.mark.parametrize("failing_service", ["pool", "admin", "control"])
def test_attached_frontend_shutdown_continues_cleanup_when_service_close_fails(
    monkeypatch, failing_service: str
):
    """Attached frontend still notifies pending results and closes remaining services/lanes if one service fails."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy

    events: list[str] = []
    calls = {"pool": 0, "admin": 0, "control": 0, "request_queue": 0, "rpc": 0, "monitor": 0}

    class _Pool:
        def shutdown(self, timeout, error):
            del timeout, error
            calls["pool"] += 1
            events.append("pool")
            if failing_service == "pool" and calls["pool"] == 1:
                raise RuntimeError("pool close failed")

        def fail(self, result, error, retire):
            result.queue.put(error)
            retire(result.request_id, result)

    class _Client:
        def __init__(self, name: str):
            self.name = name

        def close(self):
            calls[self.name] += 1
            events.append(self.name)
            if failing_service == self.name and calls[self.name] == 1:
                raise RuntimeError(f"{self.name} close failed")

    pending_errors: list[object] = []
    frontend = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    frontend._init_lifecycle()
    frontend._engine_dead = False
    frontend._fatal_error = None
    frontend._serve_engine_wire_mode = "off"
    frontend._results = {
        1: SimpleNamespace(
            request_id=1,
            abort=lambda: None,
            queue=SimpleNamespace(put=lambda err: pending_errors.append(err)),
        )
    }
    frontend._frontend_postproc_pool = _Pool()
    frontend._proto_admin_client = _Client("admin")
    frontend._proto_control_client = _Client("control")
    frontend._request_sender = None
    frontend.request_queue = SimpleNamespace(
        put_noblock=lambda *_a, **_kw: None,
        transfer_thread_ownership=lambda: None,
        abandon_on_del=lambda: None,
        close=lambda: (
            calls.__setitem__("request_queue", calls["request_queue"] + 1),
            events.append("request_queue"),
        ),
    )
    frontend.rpc_client = SimpleNamespace(
        _closed=True,
        close=lambda: (calls.__setitem__("rpc", calls["rpc"] + 1), events.append("rpc")),
    )
    frontend._worker_process_monitor = SimpleNamespace(
        close=lambda: (
            calls.__setitem__("monitor", calls["monitor"] + 1),
            events.append("monitor"),
        ),
    )
    frontend._error_queue = None
    frontend._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.01)

    with pytest.raises(RuntimeError, match=f"{failing_service} close failed"):
        frontend.shutdown()
    assert frontend._shutdown_complete is False
    # All remaining services, pending-result notifications, request lane, RPC, and monitor ran.
    assert len(pending_errors) == 1
    assert calls["pool"] == 1
    assert calls["admin"] == 1
    assert calls["control"] == 1
    assert calls["request_queue"] == 1
    assert calls["rpc"] == 1
    assert calls["monitor"] == 1

    # Retry closes only the failed service without re-closing healthy ones or re-notifying results.
    frontend.shutdown()
    assert frontend._shutdown_complete is True
    assert len(pending_errors) == 1
    assert calls[failing_service] == 2
    for svc in ("pool", "admin", "control"):
        if svc != failing_service:
            assert calls[svc] == 1
    assert calls["request_queue"] == 1
    assert calls["monitor"] == 1
    assert calls["rpc"] == 1


@pytest.mark.cpu_only
def test_unmonitorable_remote_shutdown_reclaims_retained_shm_on_late_worker_death(monkeypatch):
    """Healthy unmonitorable remote shutdown marks _shutdown_complete=True and reclaims SHM non-consumingly."""
    import uuid

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor import worker_process_monitor as wpm
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient, RemoteWorkerDeath
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    self_id = wpm.capture_worker_process_identity(0)
    unmon_id = wpm.WorkerProcessIdentity(
        rank=0,
        pid=self_id.pid,
        start_time=self_id.start_time,
        hostname=self_id.hostname,
        pid_namespace=None,
    )

    class _FakeRemoteControlQueue:
        def __init__(self) -> None:
            self.msgs: list[object] = []
            self.poll_calls = 0
            self._zmq_thread_id: int | None = None

        def _check_thread_safety(self) -> None:
            tid = threading.get_ident()
            if self._zmq_thread_id is None:
                self._zmq_thread_id = tid
            elif self._zmq_thread_id != tid:
                raise RuntimeError(
                    f"ZMQ thread safety violation: created on {self._zmq_thread_id}, accessed on {tid}"
                )

        def transfer_thread_ownership(self) -> None:
            self._zmq_thread_id = None

        def poll(self, timeout: float = 0) -> bool:
            del timeout
            self._check_thread_safety()
            self.poll_calls += 1
            return bool(self.msgs)

        def get(self) -> object:
            self._check_thread_safety()
            return self.msgs.pop(0)

    def _make_remote_session() -> tuple[RemoteMpiCommSessionClient, _FakeRemoteControlQueue]:
        ctrl_q = _FakeRemoteControlQueue()
        sess = object.__new__(RemoteMpiCommSessionClient)
        sess._is_shutdown = False
        sess._pending_responses = []
        sess._worker_death = None
        sess._worker_death_unreported = False
        sess._io_lock = threading.Lock()
        sess.queue = ctrl_q  # type: ignore[assignment]
        sess.shutdown = lambda wait=True: None  # type: ignore[method-assign]
        sess.abandon = lambda: None  # type: ignore[method-assign]
        return sess, ctrl_q

    def _make_proxy(
        remote_session: RemoteMpiCommSessionClient,
        session_key: object,
        resp_token: str | None,
    ):
        p = _bare_proxy()
        p.workers_started = True
        p.doing_shutdown = False
        p._engine_dead = False
        p._remote_worker_dead = False
        p._rank0_process_dead = False
        p._rank0_process_identity = unmon_id
        p._fatal_error = None
        p._error_queue = queue.Queue()
        p._results = {}
        p._serve_engine_wire_mode = "strict"
        p._wire_session_key = session_key
        p._frontend_id = 0
        p._num_frontends = 1
        p._worker_response_shm_token = resp_token
        p._worker_process_monitor = SimpleNamespace(close=lambda: None)
        p.mpi_futures = []
        p.mpi_session = remote_session
        p._owns_mpi_session = True
        p.request_queue = SimpleNamespace(
            put_raw_bytes=lambda *a, **kw: True,
            close=lambda: None,
            abandon_on_del=lambda: None,
        )
        p._request_sender = None
        p.result_queue = None
        p.worker_stats_queue = None
        p.kv_cache_events_queue = None
        p.dispatch_result_thread = None
        p.dispatch_stats_thread = None
        p.dispatch_kv_cache_events_thread = None
        p._frontend_postproc_pool = None
        p._REQUEST_SHUTDOWN_TIMEOUT_S = 0.05
        p._REMOTE_SENTINEL_RETRY_TIMEOUT_S = 0.05
        return p

    monkeypatch.setattr(proxy_module, "_send_shutdown_sentinel", lambda *a, **kw: True)

    # Case A: Old closed proxy polls first -> reclaims SHM without stealing death from active sibling proxy.
    req_name_a = f"{wc._SHM_DEFAULT_PREFIX}late_unmon_req_a_{uuid.uuid4().hex[:10]}"
    req_path_a = wc._shm_path_for_name(req_name_a)
    req_path_a.write_bytes(b"q" * 64)
    resp_token_a = f"lateunmonra_{uuid.uuid4().hex[:10]}"
    resp_path_a = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_token_a}_0")
    resp_path_a.write_bytes(b"r" * 64)
    session_key_a = object()
    state_key_a = proxy_wire._seq_state_key(0, session_key=session_key_a)

    # Case B: Active sibling proxy consumes check_worker_error() first -> old closed proxy still reclaims.
    req_name_b = f"{wc._SHM_DEFAULT_PREFIX}late_unmon_req_b_{uuid.uuid4().hex[:10]}"
    req_path_b = wc._shm_path_for_name(req_name_b)
    req_path_b.write_bytes(b"q" * 64)
    resp_token_b = f"lateunmonrb_{uuid.uuid4().hex[:10]}"
    resp_path_b = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_token_b}_0")
    resp_path_b.write_bytes(b"r" * 64)
    session_key_b = object()
    state_key_b = proxy_wire._seq_state_key(0, session_key=session_key_b)

    # Case C: Old proxy completed worker-side teardown (sentinel sent, request queue & MPI session
    # closed) but local RPC cleanup failed (_shutdown_complete=False). When old proxy retries
    # shutdown() after RemoteWorkerDeath arrives, it must finish local cleanup & reclaim retained
    # SHM without stealing check_worker_error() from the active sibling proxy.
    req_name_c = f"{wc._SHM_DEFAULT_PREFIX}late_unmon_req_c_{uuid.uuid4().hex[:10]}"
    req_path_c = wc._shm_path_for_name(req_name_c)
    req_path_c.write_bytes(b"q" * 64)
    resp_token_c = f"lateunmonrc_{uuid.uuid4().hex[:10]}"
    resp_path_c = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_token_c}_0")
    resp_path_c.write_bytes(b"r" * 64)
    session_key_c = object()
    state_key_c = proxy_wire._seq_state_key(0, session_key=session_key_c)

    try:
        # --- Case A ---
        proxy_wire._track_pending_shm(
            state_key_a,
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=req_name_a, offset=0, size=64)],
        )
        sess_a, ctrl_q_a = _make_remote_session()
        old_a = _make_proxy(sess_a, session_key_a, resp_token_a)
        active_a = _make_proxy(sess_a, object(), None)

        # 1. Healthy shutdown delivers sentinel, unlinks unread request SHM immediately,
        #    and completes cleanly while retaining worker response SHM.
        old_a.shutdown()
        assert old_a._shutdown_complete is True
        assert not req_path_a.exists()
        assert resp_path_a.exists()
        assert old_a._worker_response_shm_token == resp_token_a

        # 2. Idempotent shutdown while worker is still alive keeps response SHM intact.
        old_a.shutdown()
        assert old_a._shutdown_complete is True
        assert resp_path_a.exists()

        # 3. Late RemoteWorkerDeath arrives on shared singleton client.
        #    Closed old proxy observes death via has_worker_death() and sweeps response SHM,
        #    while active sibling proxy STILL receives the death via check_worker_error().
        ctrl_q_a.msgs.append(RemoteWorkerDeath.from_exception(RuntimeError("second worker failed")))
        old_a.shutdown()
        assert old_a._shutdown_complete is True
        assert not resp_path_a.exists()
        assert old_a._worker_response_shm_token is None
        assert active_a._check_remote_worker_death() is True
        assert active_a._remote_worker_dead is True
        with pytest.raises(RuntimeError, match="second worker failed"):
            active_a.shutdown()

        # 4. Subsequent shutdown on old proxy after reclamation is a pure O(1) no-op.
        polls_after_reclaim = ctrl_q_a.poll_calls
        old_a.shutdown()
        assert ctrl_q_a.poll_calls == polls_after_reclaim

        # --- Case B ---
        proxy_wire._track_pending_shm(
            state_key_b,
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=req_name_b, offset=0, size=64)],
        )
        sess_b, ctrl_q_b = _make_remote_session()
        old_b = _make_proxy(sess_b, session_key_b, resp_token_b)
        active_b = _make_proxy(sess_b, object(), None)

        old_b.shutdown()
        assert old_b._shutdown_complete is True
        assert not req_path_b.exists()
        assert resp_path_b.exists()

        ctrl_q_b.msgs.append(RemoteWorkerDeath.from_exception(RuntimeError("worker crashed")))
        assert active_b._check_remote_worker_death() is True
        assert sess_b._worker_death_unreported is False
        with pytest.raises(RuntimeError, match="worker crashed"):
            active_b.shutdown()

        # Old closed proxy still observes death via has_worker_death() and reclaims retained response SHM.
        old_b.shutdown()
        assert not resp_path_b.exists()
        assert old_b._worker_response_shm_token is None

        # --- Case C ---
        class _FlakyRpcClient:
            def __init__(self) -> None:
                self.close_calls = 0

            def close(self) -> None:
                self.close_calls += 1
                if self.close_calls == 1:
                    raise RuntimeError("transient rpc close error")

        proxy_wire._track_pending_shm(
            state_key_c,
            1,
            [proxy_wire.pb.common_pb2.ShmLocation(name=req_name_c, offset=0, size=64)],
        )
        sess_c, ctrl_q_c = _make_remote_session()
        old_c = _make_proxy(sess_c, session_key_c, resp_token_c)
        flaky_rpc = _FlakyRpcClient()
        old_c.rpc_client = flaky_rpc
        active_c = _make_proxy(sess_c, object(), None)

        with pytest.raises(RuntimeError, match="transient rpc close error"):
            old_c.shutdown()
        assert old_c._shutdown_complete is False
        assert old_c._shutdown_sentinel_pending is False
        assert old_c._mpi_session_closed is True
        assert not req_path_c.exists()
        assert resp_path_c.exists()

        ctrl_q_c.msgs.append(
            RemoteWorkerDeath.from_exception(RuntimeError("sibling worker failed"))
        )
        # Retry finishes local RPC cleanup and reclaims retained response SHM via non-consuming check,
        # without raising the sibling's error or clearing _worker_death_unreported.
        old_c.shutdown()
        assert old_c._shutdown_complete is True
        assert flaky_rpc.close_calls == 2
        assert not resp_path_c.exists()
        assert old_c._worker_response_shm_token is None
        assert sess_c._worker_death_unreported is True

        # Active sibling proxy still observes and reports the shared RemoteWorkerDeath.
        assert active_c._check_remote_worker_death() is True
        assert active_c._remote_worker_dead is True
        with pytest.raises(RuntimeError, match="sibling worker failed"):
            active_c.shutdown()

        # --- Case D ---
        # Partially initialized proxy that obtained the shared singleton RemoteMpiCommSessionClient
        # but failed before starting workers (workers_started=False, _shutdown_sentinel_pending=False,
        # _mpi_session_closed=False). Its teardown must not steal check_worker_error() from an
        # active sibling proxy sharing the same client.
        sess_d, ctrl_q_d = _make_remote_session()
        partial_d = _make_proxy(sess_d, object(), None)
        partial_d.workers_started = False
        partial_d._owns_mpi_session = False
        partial_d._shutdown_sentinel_pending = False
        partial_d._mpi_session_closed = False
        active_d = _make_proxy(sess_d, object(), None)

        ctrl_q_d.msgs.append(RemoteWorkerDeath.from_exception(RuntimeError("active worker failed")))
        partial_d.shutdown()
        assert partial_d._shutdown_complete is True
        assert sess_d._worker_death_unreported is True

        assert active_d._check_remote_worker_death() is True
        assert active_d._remote_worker_dead is True
        with pytest.raises(RuntimeError, match="active worker failed"):
            active_d.shutdown()

        # --- Case E ---
        # Proxy is GC'd after healthy unmonitorable shutdown before worker death:
        # unread request SHM is unlinked at shutdown, and late RemoteWorkerDeath after
        # proxy GC reclaims retained response SHM via reap_deferred_pending_shm() while
        # preserving check_worker_error() for active sibling.
        import gc
        import weakref

        req_name_e2 = f"{wc._SHM_DEFAULT_PREFIX}late_unmon_req_e2_{uuid.uuid4().hex[:10]}"
        req_path_e2 = wc._shm_path_for_name(req_name_e2)
        req_path_e2.write_bytes(b"q" * 64)
        resp_token_e2 = f"lateunmonre2_{uuid.uuid4().hex[:10]}"
        resp_path_e2 = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_token_e2}_0")
        resp_path_e2.write_bytes(b"r" * 64)
        session_key_e2 = object()
        state_key_e2 = proxy_wire._seq_state_key(0, session_key=session_key_e2)

        def _join_reaper_if_idle() -> None:
            with proxy_wire._PROXY_SEQ_LOCK:
                reaper = proxy_wire._DEFERRED_SHM_REAPER_THREAD
                if not proxy_wire._has_deferred_remote_shm_locked():
                    proxy_wire._DEFERRED_SHM_WAKE_EVENT.set()
            if reaper is not None and reaper.is_alive():
                reaper.join(timeout=2.0)

        try:
            _join_reaper_if_idle()
            # E2: remote worker dies after proxy GC while response SHM exists on disk.
            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_ensure_deferred_shm_reaper_locked", lambda: True)
                proxy_wire._track_pending_shm(
                    state_key_e2,
                    1,
                    [proxy_wire.pb.common_pb2.ShmLocation(name=req_name_e2, offset=0, size=64)],
                )
                sess_e2, ctrl_q_e2 = _make_remote_session()
                old_e2 = _make_proxy(sess_e2, session_key_e2, resp_token_e2)
                active_e2 = _make_proxy(sess_e2, object(), None)
                old_e2.shutdown()
                assert old_e2._shutdown_complete is True
                assert not req_path_e2.exists()
                assert resp_path_e2.exists()
                assert resp_token_e2 in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                ref_e2 = weakref.ref(old_e2)
                del old_e2
                gc.collect()
                assert ref_e2() is None

                ctrl_q_e2.msgs.append(
                    RemoteWorkerDeath.from_exception(RuntimeError("post-gc worker failed"))
                )
                reaped_e2 = proxy_wire.reap_deferred_pending_shm()
                assert reaped_e2 >= 1
                assert not resp_path_e2.exists()
                assert state_key_e2 not in proxy_wire._PROXY_PENDING_SHM
                assert resp_token_e2 not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                # Active sibling still receives RemoteWorkerDeath via check_worker_error().
                assert sess_e2._worker_death_unreported is True
                assert active_e2._check_remote_worker_death() is True
                assert active_e2._remote_worker_dead is True
                with pytest.raises(RuntimeError, match="post-gc worker failed"):
                    active_e2.shutdown()
        finally:
            proxy_wire.reset_proxy_wire_state(
                0, session_key=session_key_e2, unlink_pending_shm=True
            )
            proxy_wire.clear_retained_undeferrable_response_shm_token(resp_token_e2)
            req_path_e2.unlink(missing_ok=True)
            resp_path_e2.unlink(missing_ok=True)
            _join_reaper_if_idle()

        # --- Case F ---
        # Shared singleton RemoteMpiCommSessionClient scalability & bounded retention:
        # (F1) Multiple GC'd proxies with unread request/response SHM on the same singleton
        #      session trigger at most 1 control-socket poll per reap pass (deduplicated per
        #      session), and reclaim all remaining SHM on late RemoteWorkerDeath without
        #      stealing check_worker_error() from active sibling.
        # (F2) Unmonitorable singleton bounded retention: EOF proxies sweep immediately with
        #      0 retained tokens; non-EOF clean proxies with 0 files are capped at
        #      _MAX_EMPTY_DEFERRED_RESPONSE_TOKENS (FIFO eviction) while never evicting tokens
        #      with files on disk, and incur 0 control-socket polls when no files exist.
        # (F3) Post-GC late response SHM file via background daemon reaper (NO manual reap call):
        #      proxy cleanly shuts down and is GC'd while 0 files exist; daemon reaper runs with
        #      0 control-socket polls while empty, then automatically reclaims a late response
        #      SHM file written AFTER proxy GC when worker death arrives, and exits cleanly.
        # (F4) Monitorable shared MPI worker bounded retention: alive monitorable worker caps
        #      empty deferred response tokens at _MAX_EMPTY_DEFERRED_RESPONSE_TOKENS while
        #      never evicting tokens with on-disk SHM files.
        # (F5) Shared-session TOCTOU race: if a late SHM file for an initially-empty token is
        #      created between the initial directory scan and a sibling token's death check
        #      returning True, the post-death re-scan still sweeps the late file in the same pass.
        sess_f1, ctrl_q_f1 = _make_remote_session()
        active_f1 = _make_proxy(sess_f1, object(), None)
        f1_session_keys: list[object] = []
        f1_tokens: list[str] = []
        f1_paths: list[Path] = []
        sess_f2, ctrl_q_f2 = _make_remote_session()
        f2_eof_tokens: list[str] = []
        f2_empty_tokens: list[str] = []
        f2_present_token = f"lateunmonrf2p_{uuid.uuid4().hex[:10]}"
        f2_present_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{f2_present_token}_0")
        f2_paths: list[Path] = [f2_present_path]
        sess_f3, ctrl_q_f3 = _make_remote_session()
        late_token_f3 = f"lateunmonrf3_{uuid.uuid4().hex[:10]}"
        late_path_f3 = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{late_token_f3}_0")
        f4_present_token = f"monsharedp_{uuid.uuid4().hex[:10]}"
        f4_present_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{f4_present_token}_0")
        f4_empty_tokens: list[str] = []
        sess_f5, ctrl_q_f5 = _make_remote_session()
        f5_empty_token = f"lateunmonrf5e_{uuid.uuid4().hex[:10]}"
        f5_empty_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{f5_empty_token}_0")
        f5_present_token = f"lateunmonrf5p_{uuid.uuid4().hex[:10]}"
        f5_present_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{f5_present_token}_0")
        try:
            # F1: 4 proxies sharing one singleton session (all 4 with response SHM;
            # request SHM on the first 2 is unlinked immediately on shutdown).
            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_ensure_deferred_shm_reaper_locked", lambda: True)
                f1_refs = []
                f1_req_paths: list[Path] = []
                for idx in range(4):
                    skey = object()
                    f1_session_keys.append(skey)
                    tok = f"lateunmonrf1_{idx}_{uuid.uuid4().hex[:8]}"
                    f1_tokens.append(tok)
                    rpath = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{tok}_0")
                    rpath.write_bytes(b"r" * 64)
                    f1_paths.append(rpath)
                    if idx < 2:
                        qname = f"{wc._SHM_DEFAULT_PREFIX}late_unmon_req_f1_{idx}_{uuid.uuid4().hex[:8]}"
                        qpath = wc._shm_path_for_name(qname)
                        qpath.write_bytes(b"q" * 64)
                        f1_req_paths.append(qpath)
                        proxy_wire._track_pending_shm(
                            proxy_wire._seq_state_key(0, session_key=skey),
                            1,
                            [proxy_wire.pb.common_pb2.ShmLocation(name=qname, offset=0, size=64)],
                        )
                    p = _make_proxy(sess_f1, skey, tok)
                    p.shutdown()
                    assert p._shutdown_complete is True
                    f1_refs.append(weakref.ref(p))
                    del p
                gc.collect()
                assert all(r() is None for r in f1_refs)
                assert all(not path.exists() for path in f1_req_paths)
                for tok in f1_tokens:
                    assert tok in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS

                # Healthy reap pass polls the shared singleton control socket ONCE across all 4 tokens.
                polls_before = ctrl_q_f1.poll_calls
                assert proxy_wire.reap_deferred_pending_shm() == 0
                assert ctrl_q_f1.poll_calls == polls_before + 1
                assert all(path.exists() for path in f1_paths)

                # Late RemoteWorkerDeath reclaims all response files in 1 poll without stealing sibling death.
                ctrl_q_f1.msgs.append(
                    RemoteWorkerDeath.from_exception(RuntimeError("singleton worker crashed"))
                )
                polls_before_death = ctrl_q_f1.poll_calls
                reaped_f1 = proxy_wire.reap_deferred_pending_shm()
                assert reaped_f1 >= 4
                assert ctrl_q_f1.poll_calls == polls_before_death + 1
                assert all(not path.exists() for path in f1_paths)
                for tok in f1_tokens:
                    assert tok not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                assert sess_f1._worker_death_unreported is True
                assert active_f1._check_remote_worker_death() is True
                with pytest.raises(RuntimeError, match="singleton worker crashed"):
                    active_f1.shutdown()

            # F2: Bounded retention on healthy unmonitorable singleton (cap = 4 empty tokens).
            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_ensure_deferred_shm_reaper_locked", lambda: True)
                mp.setattr(proxy_wire, "_MAX_EMPTY_DEFERRED_RESPONSE_TOKENS", 4)
                f2_present_path.write_bytes(b"p" * 64)
                p_present = _make_proxy(sess_f2, object(), f2_present_token)
                p_present.shutdown()
                assert p_present._shutdown_complete is True
                del p_present

                f2_refs = []
                for idx in range(4):
                    tok = f"lateunmonrf2e_{idx}_{uuid.uuid4().hex[:8]}"
                    f2_eof_tokens.append(tok)
                    p = _make_proxy(sess_f2, object(), tok)
                    p._result_stream_eof = True
                    if idx == 0:
                        eof_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{tok}_0")
                        eof_path.write_bytes(b"e" * 64)
                        f2_paths.append(eof_path)
                    p.shutdown()
                    assert p._shutdown_complete is True
                    assert p._worker_response_shm_token is None
                    f2_refs.append(weakref.ref(p))
                    del p
                for idx in range(10):
                    tok = f"lateunmonrf2n_{idx}_{uuid.uuid4().hex[:8]}"
                    f2_empty_tokens.append(tok)
                    p = _make_proxy(sess_f2, object(), tok)
                    p.shutdown()
                    assert p._shutdown_complete is True
                    f2_refs.append(weakref.ref(p))
                    del p
                gc.collect()
                assert all(r() is None for r in f2_refs)
                assert all(not path.exists() for path in f2_paths if path != f2_present_path)
                for tok in f2_eof_tokens:
                    assert tok not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                # Present token is never evicted; oldest 6 empty tokens evicted, newest 4 kept.
                assert f2_present_token in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                for tok in f2_empty_tokens[:6]:
                    assert tok not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                for tok in f2_empty_tokens[6:]:
                    assert tok in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS

                # Removing the only on-disk file drops control-socket polling to 0 even while
                # the 4 bounded empty tokens remain retained.
                f2_present_path.unlink()
                polls_f2 = ctrl_q_f2.poll_calls
                assert proxy_wire.reap_deferred_pending_shm() == 0
                assert ctrl_q_f2.poll_calls == polls_f2

            for tok in f2_empty_tokens + [f2_present_token]:
                proxy_wire.clear_retained_undeferrable_response_shm_token(tok)
            _join_reaper_if_idle()

            # F3: Background daemon reaper automatically reclaims a response SHM file written
            # AFTER clean shutdown AND proxy GC with ZERO manual reap_deferred_pending_shm() calls.
            import time

            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.02)
                orig_find_present = proxy_wire._find_present_shm_tokens
                empty_scans = 0
                counting_enabled = False
                three_empty_scans = threading.Event()

                def _counting_find_present(tokens):
                    nonlocal empty_scans
                    res = orig_find_present(tokens)
                    if (
                        counting_enabled
                        and late_token_f3 in tokens
                        and (res is None or late_token_f3 not in res[0])
                    ):
                        empty_scans += 1
                        if empty_scans >= 3:
                            three_empty_scans.set()
                    return res

                mp.setattr(proxy_wire, "_find_present_shm_tokens", _counting_find_present)
                late_p = _make_proxy(sess_f3, object(), late_token_f3)
                late_p.shutdown()
                assert late_p._shutdown_complete is True
                late_ref = weakref.ref(late_p)
                del late_p
                gc.collect()
                assert late_ref() is None
                assert late_token_f3 in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                with proxy_wire._PROXY_SEQ_LOCK:
                    reaper_f3 = proxy_wire._DEFERRED_SHM_REAPER_THREAD
                assert reaper_f3 is not None and reaper_f3.is_alive()
                # Daemon reaper polls >=3 post-GC ticks with 0 control-socket polls while empty.
                polls_f3_after_gc = ctrl_q_f3.poll_calls
                counting_enabled = True
                assert three_empty_scans.wait(timeout=3.0), (
                    f"expected >=3 daemon reaper scans, got {empty_scans}"
                )
                assert ctrl_q_f3.poll_calls == polls_f3_after_gc

                # Worker writes response SHM file AFTER proxy GC, then crashes.
                late_path_f3.write_bytes(b"l" * 64)
                ctrl_q_f3.msgs.append(
                    RemoteWorkerDeath.from_exception(
                        RuntimeError("post-gc late file worker crashed")
                    )
                )
                deadline_f3 = time.monotonic() + 3.0
                while time.monotonic() < deadline_f3:
                    with proxy_wire._PROXY_SEQ_LOCK:
                        token_gone = (
                            late_token_f3 not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                        )
                        reaper_done = (
                            proxy_wire._DEFERRED_SHM_REAPER_THREAD is None
                            or not proxy_wire._DEFERRED_SHM_REAPER_THREAD.is_alive()
                        )
                    if not late_path_f3.exists() and token_gone and reaper_done:
                        break
                    time.sleep(0.02)
                assert not late_path_f3.exists()
                assert late_token_f3 not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                with proxy_wire._PROXY_SEQ_LOCK:
                    assert (
                        proxy_wire._DEFERRED_SHM_REAPER_THREAD is None
                        or not proxy_wire._DEFERRED_SHM_REAPER_THREAD.is_alive()
                    )
                # Ownership migrated cleanly back to main thread and death stays unreported for sibling.
                err_f3 = sess_f3.check_worker_error()
                assert err_f3 is not None and "post-gc late file worker crashed" in str(err_f3)

            # F4: Alive monitorable shared MPI worker bounds empty deferred response tokens.
            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_MAX_EMPTY_DEFERRED_RESPONSE_TOKENS", 4)
                f4_present_path.write_bytes(b"m" * 64)
                assert proxy_wire.defer_remote_response_shm_sweep(f4_present_token, self_id) is True
                for idx in range(10):
                    tok = f"monsharede_{idx}_{uuid.uuid4().hex[:8]}"
                    f4_empty_tokens.append(tok)
                    assert proxy_wire.defer_remote_response_shm_sweep(tok, self_id) is True
                proxy_wire.reap_deferred_pending_shm()
                with proxy_wire._PROXY_SEQ_LOCK:
                    retained_mon = dict(
                        proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.get(self_id, {})
                    )
                assert f4_present_token in retained_mon
                for tok in f4_empty_tokens[:6]:
                    assert tok not in retained_mon
                for tok in f4_empty_tokens[6:]:
                    assert tok in retained_mon
            # Clean up F4 entries and join its daemon reaper before F5 runs synchronous assertions.
            with proxy_wire._PROXY_SEQ_LOCK:
                mon_tokens = proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.get(self_id)
                if mon_tokens is not None:
                    for tok in [f4_present_token] + f4_empty_tokens:
                        mon_tokens.pop(tok, None)
                    if not mon_tokens:
                        proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.pop(self_id, None)
            _join_reaper_if_idle()
            with proxy_wire._PROXY_SEQ_LOCK:
                assert (
                    proxy_wire._DEFERRED_SHM_REAPER_THREAD is None
                    or not proxy_wire._DEFERRED_SHM_REAPER_THREAD.is_alive()
                )

            # F5: Shared-session TOCTOU race — file for initially-empty token appears between
            # initial directory scan and sibling token's death check returning True.
            with monkeypatch.context() as mp:
                mp.setattr(proxy_wire, "_ensure_deferred_shm_reaper_locked", lambda: True)
                f5_present_path.write_bytes(b"b" * 64)
                p5_empty = _make_proxy(sess_f5, object(), f5_empty_token)
                p5_empty.shutdown()
                del p5_empty
                p5_present = _make_proxy(sess_f5, object(), f5_present_token)
                p5_present.shutdown()
                del p5_present
                gc.collect()
                assert f5_empty_token in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                assert f5_present_token in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS

                orig_poll_f5 = ctrl_q_f5.poll

                def _race_poll_f5(timeout: float = 0.0) -> bool:
                    # Simulate worker writing f5_empty_path after initial scandir, then dying.
                    if not f5_empty_path.exists():
                        f5_empty_path.write_bytes(b"a" * 64)
                        ctrl_q_f5.msgs.append(
                            RemoteWorkerDeath.from_exception(
                                RuntimeError("worker wrote late file right before death")
                            )
                        )
                    return orig_poll_f5(timeout)

                ctrl_q_f5.poll = _race_poll_f5  # type: ignore[method-assign]
                polls_f5_before = ctrl_q_f5.poll_calls
                reaped_f5 = proxy_wire.reap_deferred_pending_shm()
                assert reaped_f5 >= 2
                assert ctrl_q_f5.poll_calls == polls_f5_before + 1
                assert not f5_present_path.exists()
                assert not f5_empty_path.exists()
                assert f5_present_token not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS
                assert f5_empty_token not in proxy_wire._RETAINED_UNDEFERRABLE_RESPONSE_TOKENS

            # F6: Real ZeroMqQueue with ZMQ debug thread-safety enabled migrates cleanly
            # under RemoteMpiCommSessionClient._io_lock between main thread and daemon thread.
            import zmq

            from tensorrt_llm.executor.ipc import ZeroMqQueue

            srv_q = ZeroMqQueue(
                None,
                is_server=True,
                socket_type=zmq.PAIR,
                use_hmac_encryption=True,
            )
            cli_q = ZeroMqQueue(
                srv_q.address,
                is_server=False,
                socket_type=zmq.PAIR,
                use_hmac_encryption=True,
            )
            cli_q._zmq_debug_enabled = True
            try:
                sess_f6 = object.__new__(RemoteMpiCommSessionClient)
                sess_f6._is_shutdown = False
                sess_f6._pending_responses = []
                sess_f6._worker_death = None
                sess_f6._worker_death_unreported = False
                sess_f6._io_lock = threading.Lock()
                sess_f6.queue = cli_q
                # First poll on main thread pins _zmq_thread_id to main thread.
                assert sess_f6.has_worker_death() is False
                assert cli_q._zmq_thread_id == threading.get_ident()
                srv_q.put(RemoteWorkerDeath.from_exception(RuntimeError("zmq debug death")))
                bg_result: list[bool] = []

                def _bg_check() -> None:
                    deadline_bg = time.monotonic() + 3.0
                    while time.monotonic() < deadline_bg:
                        if sess_f6.has_worker_death():
                            bg_result.append(True)
                            return
                        time.sleep(0.01)
                    bg_result.append(False)

                t_bg = threading.Thread(target=_bg_check, daemon=True)
                t_bg.start()
                t_bg.join(timeout=3.0)
                assert bg_result == [True]
                # Main thread still consumes the error cleanly via check_worker_error().
                err_f6 = sess_f6.check_worker_error()
                assert err_f6 is not None and "zmq debug death" in str(err_f6)
            finally:
                cli_q._zmq_debug_enabled = False
                cli_q.close()
                srv_q.close()

            # F7: Concurrent has_worker_death() holding _io_lock during active proxy shutdown
            # does not cause _finalize_shutdown_tail() to miss the recorded RemoteWorkerDeath.
            sess_f7, ctrl_q_f7 = _make_remote_session()
            active_f7 = _make_proxy(sess_f7, object(), None)
            ctrl_q_f7.msgs.append(
                RemoteWorkerDeath.from_exception(RuntimeError("contended worker death"))
            )
            bg_holding_lock = threading.Event()
            orig_scan_f7 = sess_f7._scan_worker_death_locked

            def _slow_bg_scan() -> None:
                orig_scan_f7()
                if threading.current_thread() is not threading.main_thread():
                    bg_holding_lock.set()
                    time.sleep(0.05)

            sess_f7._scan_worker_death_locked = _slow_bg_scan  # type: ignore[method-assign]
            bg_has_death: list[bool] = []
            t_f7 = threading.Thread(
                target=lambda: bg_has_death.append(sess_f7.has_worker_death()),
                daemon=True,
            )
            t_f7.start()
            assert bg_holding_lock.wait(timeout=2.0)
            assert sess_f7._worker_death_unreported is True
            with pytest.raises(RuntimeError, match="contended worker death"):
                active_f7.shutdown()
            t_f7.join(timeout=2.0)
            assert bg_has_death == [True]
            assert sess_f7._worker_death_unreported is False
            assert sess_f7.check_worker_error() is None
        finally:
            for skey in f1_session_keys:
                proxy_wire.reset_proxy_wire_state(0, session_key=skey, unlink_pending_shm=True)
            for tok in (
                f1_tokens
                + f2_eof_tokens
                + f2_empty_tokens
                + [
                    f2_present_token,
                    late_token_f3,
                    f5_empty_token,
                    f5_present_token,
                ]
            ):
                proxy_wire.clear_retained_undeferrable_response_shm_token(tok)
            with proxy_wire._PROXY_SEQ_LOCK:
                mon_tokens = proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.get(self_id)
                if mon_tokens is not None:
                    for tok in [f4_present_token] + f4_empty_tokens:
                        mon_tokens.pop(tok, None)
                    if not mon_tokens:
                        proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.pop(self_id, None)
                reaper_f4 = proxy_wire._DEFERRED_SHM_REAPER_THREAD
                if not proxy_wire._has_deferred_remote_shm_locked():
                    proxy_wire._DEFERRED_SHM_WAKE_EVENT.set()
            if reaper_f4 is not None and reaper_f4.is_alive():
                reaper_f4.join(timeout=2.0)
            for path in (
                f1_paths
                + f2_paths
                + [
                    late_path_f3,
                    f4_present_path,
                    f5_empty_path,
                    f5_present_path,
                ]
            ):
                path.unlink(missing_ok=True)
    finally:
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key_a, unlink_pending_shm=True)
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key_b, unlink_pending_shm=True)
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key_c, unlink_pending_shm=True)
        proxy_wire.clear_retained_undeferrable_response_shm_token(resp_token_a)
        proxy_wire.clear_retained_undeferrable_response_shm_token(resp_token_b)
        proxy_wire.clear_retained_undeferrable_response_shm_token(resp_token_c)
        with proxy_wire._PROXY_SEQ_LOCK:
            reaper_end = proxy_wire._DEFERRED_SHM_REAPER_THREAD
            if not proxy_wire._has_deferred_remote_shm_locked():
                proxy_wire._DEFERRED_SHM_WAKE_EVENT.set()
        if reaper_end is not None and reaper_end.is_alive():
            reaper_end.join(timeout=2.0)
        req_path_a.unlink(missing_ok=True)
        resp_path_a.unlink(missing_ok=True)
        req_path_b.unlink(missing_ok=True)
        resp_path_b.unlink(missing_ok=True)
        req_path_c.unlink(missing_ok=True)
        resp_path_c.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_deferred_shm_reaper_drops_entries_when_pid_namespace_mismatch_revealed(
    monkeypatch,
):
    """Persistently unreadable /proc backs off exponentially; revealed PID ns mismatch drops entries cleanly."""
    import os
    import select
    import time
    import uuid

    if not hasattr(select, "poll"):
        pytest.skip("select.poll is required to exercise the pidfd reaper backoff loop")

    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
    from tensorrt_llm.executor import worker_process_monitor as wpm
    from tensorrt_llm.llmapi.engine_client import zmq_wire as proxy_wire

    resp_token = f"nsmismatch_{uuid.uuid4().hex[:10]}"
    resp_path = wc._shm_path_for_name(f"{wc._SHM_DEFAULT_PREFIX}{resp_token}_0")
    resp_path.write_bytes(b"m" * 64)
    session_key = object()

    self_id = wpm.capture_worker_process_identity(0)
    other_ns_id = wpm.WorkerProcessIdentity(
        rank=0,
        pid=self_id.pid,
        start_time=12345,
        hostname=self_id.hostname,
        pid_namespace=999_999_999,
    )
    local_ns_state: dict[str, int | None] = {"ns": None}
    pidfd_calls: list[int] = []
    warnings_logged: list[str] = []
    backoff_waits: list[float] = []
    three_waits_seen = threading.Event()

    def _fake_pidfd_open(pid: int) -> int:
        pidfd_calls.append(pid)
        raise OSError("unexpected pidfd_open on unverified namespace")

    orig_warning = proxy_wire.logger.warning

    def _record_warning(msg, *args, **kwargs):
        warnings_logged.append(str(msg) % args if args else str(msg))
        return orig_warning(msg, *args, **kwargs)

    orig_stop_event = proxy_wire._DEFERRED_SHM_STOP_EVENT

    class _RecordingStopEvent:
        def is_set(self) -> bool:
            return orig_stop_event.is_set()

        def set(self) -> None:
            orig_stop_event.set()

        def clear(self) -> None:
            orig_stop_event.clear()

        def wait(self, timeout: float | None = None) -> bool:
            if timeout is not None:
                backoff_waits.append(timeout)
                if len(backoff_waits) >= 3:
                    three_waits_seen.set()
            return orig_stop_event.wait(min(timeout, 0.01) if timeout is not None else None)

    monkeypatch.setattr(wpm, "_read_pid_namespace", lambda _pid: local_ns_state["ns"])
    monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_REAP_POLL_S", 0.02)
    monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_MAX_BACKOFF_S", 0.10)
    monkeypatch.setattr(proxy_wire, "_DEFERRED_SHM_STOP_EVENT", _RecordingStopEvent())
    monkeypatch.setattr(proxy_wire.logger, "warning", _record_warning)
    monkeypatch.setattr(os, "pidfd_open", _fake_pidfd_open, raising=False)

    try:
        # While /proc/self/ns/pid is transiently unreadable, identity is deferrable but not monitorable.
        assert wpm.is_worker_process_deferrable(other_ns_id) is True
        assert wpm.is_worker_process_monitorable(other_ns_id) is False
        assert proxy_wire.defer_remote_response_shm_sweep(resp_token, other_ns_id) is True
        assert three_waits_seen.wait(timeout=3.0), (
            f"expected >=3 backoff waits, got {backoff_waits}"
        )
        # Exponential backoff must strictly increase across consecutive unverified iterations.
        assert backoff_waits[0] == pytest.approx(0.02)
        assert backoff_waits[1] == pytest.approx(0.04)
        assert backoff_waits[2] == pytest.approx(0.08)
        # Must not call pidfd_open on an unverified PID namespace and must not unlink SHM.
        assert pidfd_calls == []
        assert resp_path.exists()

        # Once /proc/self/ns/pid becomes readable with a different namespace, reaper drops
        # tracking cleanly with a warning (without unlinking cross-namespace files) and exits.
        local_ns_state["ns"] = 111_111_111
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with proxy_wire._PROXY_SEQ_LOCK:
                remaining = other_ns_id in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
                reaper = proxy_wire._DEFERRED_SHM_REAPER_THREAD
            if not remaining and (reaper is None or not reaper.is_alive()):
                break
            time.sleep(0.02)

        with proxy_wire._PROXY_SEQ_LOCK:
            assert other_ns_id not in proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS
            reaper = proxy_wire._DEFERRED_SHM_REAPER_THREAD
            assert reaper is None or not reaper.is_alive()
        assert resp_path.exists()
        assert pidfd_calls == []
        assert any("non-deferrable worker" in msg for msg in warnings_logged)
    finally:
        proxy_wire._DEFERRED_SHM_STOP_EVENT.set()
        reaper = proxy_wire._DEFERRED_SHM_REAPER_THREAD
        if reaper is not None and reaper.is_alive():
            reaper.join(timeout=2.0)
        with proxy_wire._PROXY_SEQ_LOCK:
            proxy_wire._DEFERRED_REMOTE_RESPONSE_TOKENS.pop(other_ns_id, None)
        orig_stop_event.clear()
        proxy_wire._DEFERRED_SHM_WAKE_EVENT.clear()
        proxy_wire.reset_proxy_wire_state(0, session_key=session_key, unlink_pending_shm=True)
        resp_path.unlink(missing_ok=True)


@pytest.mark.cpu_only
def test_remote_mpi_comm_session_client_submit_sync_serializes_concurrent_calls():
    """Concurrent submit_sync() calls on the shared client must not swap FIFO responses."""
    from collections import deque

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient

    class _FifoPairQueue:
        def __init__(self) -> None:
            self._responses: deque[list[str]] = deque()

        def _prepare_data(self, obj):
            return obj

        def send_raw(self, frame) -> None:
            tag = frame.args[0]
            self._responses.append([tag])

        def poll(self, _timeout: float) -> bool:
            return bool(self._responses)

        def get(self):
            return self._responses.popleft()

    fake_queue = _FifoPairQueue()
    release_first_poll = threading.Event()
    first_poll_entered = threading.Event()
    b_contending = threading.Event()

    class _TrackingLock:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._entries = 0
            self._count_lock = threading.Lock()
            self.unexpected_uncontended = False

        def __enter__(self):
            with self._count_lock:
                self._entries += 1
                entry = self._entries
            if entry == 2:
                # Thread A is gated in poll(); if the lock does not cover both
                # submit() and poll(), thread B acquires immediately and fails.
                if self._lock.acquire(blocking=False):
                    self.unexpected_uncontended = True
                    b_contending.set()
                    return self
                b_contending.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()
            return False

    tracking_lock = _TrackingLock()
    client = object.__new__(RemoteMpiCommSessionClient)
    client.addr = "inproc://sync-serialization-test"
    client.queue = fake_queue
    client._is_shutdown = False
    client._pending_responses = []
    client._worker_death = None
    client._worker_death_unreported = False
    client._io_lock = threading.Lock()
    setattr(client, "_sync_request_lock", tracking_lock)

    orig_poll = RemoteMpiCommSessionClient.poll

    def _gated_poll(self):
        # Gate before acquiring _io_lock so an unserialized submit_sync() lets
        # thread B enter send_raw()+poll() ahead of thread A and swap FIFO replies.
        if not first_poll_entered.is_set():
            first_poll_entered.set()
            release_first_poll.wait(timeout=2.0)
        return orig_poll(self)

    setattr(client, "poll", _gated_poll.__get__(client, RemoteMpiCommSessionClient))

    results: dict[str, list[str]] = {}
    errors: list[BaseException] = []

    def _run_a() -> None:
        try:
            results["A"] = client.submit_sync(lambda x: x, "A")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_b() -> None:
        assert first_poll_entered.wait(timeout=2.0)
        try:
            results["B"] = client.submit_sync(lambda x: x, "B")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_a = threading.Thread(target=_run_a)
    t_b = threading.Thread(target=_run_b)
    t_a.start()
    t_b.start()
    assert first_poll_entered.wait(timeout=2.0)
    assert b_contending.wait(timeout=2.0)
    release_first_poll.set()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)

    assert not t_a.is_alive() and not t_b.is_alive()
    assert not tracking_lock.unexpected_uncontended
    assert not errors
    assert results == {"A": ["A"], "B": ["B"]}


@pytest.mark.cpu_only
def test_supervised_attached_frontend_shutdown_preserves_first_error_when_result_queue_close_fails():
    """Result queue close failure in supervised frontend shutdown must preserve first error and continue cleanup."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    events: list[str] = []
    result_close_calls = 0

    class _FlakyResultQueue:
        def close(self) -> None:
            nonlocal result_close_calls
            result_close_calls += 1
            events.append(f"result_queue.close:{result_close_calls}")
            if result_close_calls == 1:
                raise RuntimeError("result queue close failed")

    class _RequestQueue:
        def close(self) -> None:
            events.append("request_queue.close")

    class _RpcClient:
        def close(self) -> None:
            events.append("rpc_client.close")

    class _Monitor:
        def close(self) -> None:
            events.append("monitor.close")

    frontend = proxy_module.GenerationExecutorFrontendProxy.__new__(
        proxy_module.GenerationExecutorFrontendProxy
    )
    frontend._init_lifecycle()
    frontend._is_supervised = True
    frontend._serve_engine_wire_mode = "off"
    frontend._frontend_id = 0
    frontend._wire_session_key = None
    frontend._engine_dead = False
    frontend._worker_confirmed_dead = False
    frontend._fatal_error = None
    frontend._results = {}
    frontend._thinking_requests = {}
    frontend._thinking_lock = threading.Lock()
    frontend._request_sender = None
    frontend._frontend_postproc_pool = None
    frontend._error_queue = None
    frontend._result_queue_close_deferred = False
    frontend._result_queue_close_state = "none"
    frontend._dispatcher_exited = True
    frontend.dispatch_result_thread = None
    frontend.result_queue = _FlakyResultQueue()
    frontend.request_queue = _RequestQueue()
    frontend.rpc_client = _RpcClient()
    frontend._worker_process_monitor = _Monitor()

    pre_shutdown_calls = 0

    def _flaky_pre_shutdown() -> None:
        nonlocal pre_shutdown_calls
        pre_shutdown_calls += 1
        events.append(f"pre_shutdown:{pre_shutdown_calls}")
        if pre_shutdown_calls == 1:
            raise RuntimeError("pre_shutdown failed first")

    frontend.pre_shutdown = _flaky_pre_shutdown
    frontend._close_frontend_services = lambda _err: events.append("close_frontend_services")
    frontend._close_request_lane = lambda: (events.append("close_request_lane"), True)[1]
    frontend._abandon_request_queue_if_sender_alive = lambda: False
    frontend._close_rpc_client = lambda: (events.append("close_rpc_client"), True)[1]
    frontend._check_supervised_engine_dead_marker = lambda: events.append("check_dead_marker")
    frontend._reset_proxy_wire_state = lambda *, unlink_pending_shm: events.append(
        f"reset_wire:{unlink_pending_shm}"
    )

    # First shutdown: pre_shutdown fails AND result_queue.close fails; first error wins,
    # all remaining cleanup still runs, and _shutdown_complete stays False for retry.
    with pytest.raises(RuntimeError, match="pre_shutdown failed first"):
        frontend.shutdown()

    assert frontend._shutdown_complete is False
    assert frontend._result_queue_close_state == "pending"
    assert events == [
        "pre_shutdown:1",
        "result_queue.close:1",
        "close_frontend_services",
        "close_request_lane",
        "close_rpc_client",
        "monitor.close",
        "check_dead_marker",
        "reset_wire:False",
    ]

    # Retry succeeds and closes result_queue cleanly without leaving stale state.
    frontend.shutdown()
    assert frontend._shutdown_complete is True
    assert frontend._result_queue_close_state == "closed"
    assert result_close_calls == 2

    # Subsequent shutdown is an idempotent no-op.
    frontend.shutdown()
    assert result_close_calls == 2


@pytest.mark.cpu_only
def test_dispatch_result_task_thinking_cancel_send_cancelled_on_engine_death(monkeypatch):
    """Thinking-budget cancel raising RequestSendCancelled must not escape dispatch."""
    from tensorrt_llm.executor.ipc import RequestSendCancelled
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod

    released: list[object] = []
    monkeypatch.setattr(proxy_mod, "release_undelivered_response", released.append)

    proxy = _bare_proxy()
    proxy._request_sender = object()
    proxy._serve_engine_wire_mode = "off"
    proxy._frontend_postproc_pool = None
    proxy._wire_decode_logged_handles = set()
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy.doing_shutdown = False

    delivered: list[object] = []

    class _FakeQueue:
        def put(self, item):
            delivered.append(item)

    result1 = SimpleNamespace(request_id=1, queue=_FakeQueue())
    result2 = SimpleNamespace(request_id=2, queue=_FakeQueue())

    class _FakeRes:
        def __init__(self, client_id: int) -> None:
            self.client_id = client_id
            self.result = SimpleNamespace(is_final=False)

        def has_error(self) -> bool:
            return False

    res1 = _FakeRes(1)
    res2 = _FakeRes(2)

    class _FakeBudget:
        def consume(self, res):
            proxy._engine_dead = True
            return res, True, None

    budget = _FakeBudget()
    proxy._results = {1: result1, 2: result2}
    proxy._thinking_requests = {1: {1: budget}}
    proxy.result_queue = SimpleNamespace(get=lambda: [res1, res2])
    proxy._send_request = lambda _req: (_ for _ in ()).throw(
        RequestSendCancelled("cancelled during engine death")
    )

    assert proxy.dispatch_result_task() is True
    assert released == [res1]
    assert delivered == [res2]
    assert 1 in proxy._results
    assert 1 in proxy._thinking_requests[1]


@pytest.mark.cpu_only
def test_dispatch_result_task_thinking_continuation_send_cancelled_rolls_back(monkeypatch):
    """Thinking-budget continuation raising RequestSendCancelled must roll back next_id."""
    from tensorrt_llm.executor.ipc import RequestSendCancelled
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod

    released: list[object] = []
    monkeypatch.setattr(proxy_mod, "release_undelivered_response", released.append)

    proxy = _bare_proxy()
    proxy._request_sender = object()
    proxy._serve_engine_wire_mode = "off"
    proxy._frontend_postproc_pool = None
    proxy._wire_decode_logged_handles = set()
    proxy._engine_dead = False
    proxy._fatal_error = RuntimeError("worker died")
    proxy.doing_shutdown = False

    fatal_calls: list[tuple[BaseException, bool]] = []
    proxy._check_supervised_engine_dead_marker = lambda: None
    proxy._set_fatal_error = lambda exc, *, unlink_pending_shm=True: fatal_calls.append(
        (exc, unlink_pending_shm)
    )

    class _FakeContinuation:
        def __init__(self) -> None:
            self.id = None

        def set_id(self, next_id: int) -> None:
            self.id = next_id

    result1 = SimpleNamespace(request_id=1, queue=SimpleNamespace(put=lambda _x: None))
    res1 = SimpleNamespace(
        client_id=1,
        result=SimpleNamespace(is_final=False),
        has_error=lambda: False,
    )

    class _FakeBudget:
        def consume(self, res):
            return res, False, _FakeContinuation()

    budget = _FakeBudget()
    proxy._results = {1: result1}
    proxy._thinking_requests = {1: {1: budget}}
    proxy._get_next_client_id = lambda: 2
    proxy.result_queue = SimpleNamespace(get=lambda: res1)
    proxy._send_request = lambda _req: (_ for _ in ()).throw(
        RequestSendCancelled("continuation send cancelled")
    )

    assert proxy.dispatch_result_task() is True
    assert released == [res1]
    assert list(proxy._results.keys()) == [1]
    assert list(proxy._thinking_requests[1].keys()) == [1]
    assert len(fatal_calls) == 1
    assert fatal_calls[0][0] is proxy._fatal_error
    assert fatal_calls[0][1] is False
