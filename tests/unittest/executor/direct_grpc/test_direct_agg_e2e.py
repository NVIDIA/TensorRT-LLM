# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Agg tests against unmodified GenerationExecutorGrpcProxy plus Gates 1-3."""

from __future__ import annotations

import ast
import asyncio
import importlib
import queue
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import grpc
import pytest

import tensorrt_llm
from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import (
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    DirectRuntimeConfig,
    build_default_capabilities,
    make_direct_leader_runner,
)
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import ErrorResponse
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.tokenizer import TokenizerBase
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    async def done_writing(self) -> None: ...


def _proto_req(
    handle: int,
    tokens: Sequence[int],
    *,
    streaming: bool = False,
    end_id: int = 2,
    max_tokens: int = 2,
    accepts_external_tensor_results: bool = False,
) -> pb.request_pb2.Request:
    return pb.request_pb2.Request(
        handle=handle,
        prompt_tokens=list(tokens),
        streaming=streaming,
        stop=pb.request_pb2.StopParams(end_id=end_id, max_tokens=max_tokens),
        accepts_external_tensor_results=accepts_external_tensor_results,
    )


async def _open_async_stream(
    stub: grpc_stubs.SessionServiceStub, label: str, *, minor: int = 3
) -> tuple[_AsyncBidiStream, pb.session_pb2.SessionAccepted]:
    stream = cast(_AsyncBidiStream, stub.Stream())
    await stream.write(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=minor),
                frontend_label=label,
            )
        )
    )
    acc = await asyncio.wait_for(stream.read(), timeout=5.0)
    assert acc.WhichOneof("payload") == "accepted"
    return stream, acc.accepted


async def _read_done_row(stream: _AsyncBidiStream, handle: int) -> wire_codec.FrameRow:
    while True:
        msg = await asyncio.wait_for(stream.read(), timeout=5.0)
        if msg.WhichOneof("payload") == "frame" and msg.frame.n_rows > 0:
            for row in wire_codec.decode_frame(msg.frame):
                if row.handle == handle and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
                    return row


def _iter_result_with_timeout(
    gen: GenerationResult, timeout_s: float = 10.0
) -> Iterator[GenerationResult]:
    deadline = time.monotonic() + timeout_s
    while not gen._done:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            gen._result_step(remaining)
        except queue.Empty:
            raise TimeoutError(f"Streaming result did not complete within {timeout_s}s") from None
        yield gen


class _SimpleTokenizer(TokenizerBase):
    name_or_path = "direct-agg-mock-tok"

    def __init__(self, *, vocab_size: int = 128) -> None:
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return 2

    @property
    def bos_token_id(self) -> int:
        return 1

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def tokenizer(self) -> _SimpleTokenizer:
        return self

    def __len__(self) -> int:
        return self._vocab_size

    def encode(self, text: str, *args: object, **kwargs: object) -> list[int]:
        return [10 + (ord(ch) % 20) for ch in text] or [10]

    def decode(self, token_ids: Sequence[int], *args: object, **kwargs: object) -> str:
        return " ".join(f"t{int(t)}" for t in token_ids)


class _FakeDirectWorker(BaseWorker):
    """Minimal in-process BaseWorker producing deterministic step-batched responses."""

    def __init__(
        self,
        *,
        step_delay_s: float = 0.002,
        abort_delay_s: float = 0.0,
        client_io_during_gpu_wait: bool = False,
        kv_capacity: dict[str, int] | None = None,
        hold_by_first_token: dict[int, threading.Event] | None = None,
        started_by_first_token: dict[int, threading.Event] | None = None,
    ) -> None:
        self.result_queue = self.postproc_queues = self.frontend_result_queues = None
        self.doing_shutdown = False
        self._fatal_error: str | None = None
        self.intake_window_calls = 0
        self._kv_capacity = dict(kv_capacity) if kv_capacity is not None else {}
        self._hold_by_first_token = dict(hold_by_first_token) if hold_by_first_token else {}
        self._started_by_first_token = (
            dict(started_by_first_token) if started_by_first_token else {}
        )
        self.engine = SimpleNamespace(
            _event_loop_error=None,
            execution_error=None,
            shutdown_event=threading.Event(),
            client_io_during_gpu_wait=client_io_during_gpu_wait,
            wait_for_intake_window=self._on_intake_window,
        )
        self._lock = threading.Lock()
        self._next_cid = 100
        self._client_id_to_request_id: dict[int, int] = {}
        self._aborted: set[int] = set()
        self._step_delay_s = step_delay_s
        self._abort_delay_s = abort_delay_s
        self._threads: list[threading.Thread] = []
        self.submitted_requests: list[GenerationRequest] = []

    def _on_intake_window(self) -> None:
        with self._lock:
            self.intake_window_calls += 1

    def get_kv_cache_capacity(self) -> dict[str, int]:
        return dict(self._kv_capacity)

    def get_kv_cache_load(self) -> dict[str, object]:
        return {}

    def shutdown(self) -> None:
        self.doing_shutdown = True

    def set_result_queue(self, queue_obj: object) -> None:
        self.result_queue = queue_obj

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, client_id: int) -> None:
        with self._lock:
            self._client_id_to_request_id.pop(client_id, None)

    def abort_request(self, client_id: int) -> None:
        with self._lock:
            self._aborted.add(client_id)

    def submit(self, request: GenerationRequest) -> None:
        assert request.id is not None
        cid = int(request.id)
        with self._lock:
            self._client_id_to_request_id[cid] = cid
            self.submitted_requests.append(request)
        t = threading.Thread(target=self._run_request, args=(cid, request), daemon=True)
        self._threads.append(t)
        t.start()

    def _emit(self, responses: list[LlmResponse]) -> None:
        q = self.result_queue
        if q is not None:
            q.put(responses)

    def _make_llm_rsp(
        self,
        cid: int,
        token_ids: list[list[int]],
        *,
        is_final: bool,
        is_sequence_final: bool,
        sequence_index: int = 0,
        finish_reasons: list[tllm.FinishReason] | None = None,
        cum_log_probs: list[float] | None = None,
        decoding_iter: int = 1,
        cached_tokens: int = 0,
    ) -> LlmResponse:
        t_res = tllm.Result()
        t_res.is_final = is_final
        t_res.is_sequence_final = is_sequence_final
        t_res.output_token_ids = token_ids
        t_res.sequence_index = sequence_index
        t_res.decoding_iter = decoding_iter
        t_res.finish_reasons = (
            finish_reasons
            if finish_reasons is not None
            else (
                [tllm.FinishReason.END_ID] * len(token_ids)
                if is_sequence_final
                else [tllm.FinishReason.NOT_FINISHED] * len(token_ids)
            )
        )
        py_res = PyResult(
            prompt_len=2,
            max_new_tokens=16,
            return_log_probs=cum_log_probs is not None,
        )
        if cum_log_probs is not None:
            simple_lps: list[list[float]] = [[-0.25] * len(beam) for beam in token_ids]
            py_res.set_log_probs(simple_lps, cum_log_probs)
        llm_res = LlmResult(t_res, py_res, is_final=is_final)
        setattr(llm_res, "cached_tokens", cached_tokens)
        return LlmResponse(cid, result=llm_res, client_id=cid)

    def _run_request(self, cid: int, req: GenerationRequest) -> None:
        first_tok = int(req.prompt_token_ids[0]) if req.prompt_token_ids else -1
        started_ev = self._started_by_first_token.get(first_tok)
        if started_ev is not None:
            started_ev.set()
        hold_ev = self._hold_by_first_token.get(first_tok)
        if hold_ev is not None:
            while not hold_ev.wait(timeout=0.01):
                with self._lock:
                    aborted = cid in self._aborted
                if aborted:
                    if self._abort_delay_s > 0.0:
                        time.sleep(self._abort_delay_s)
                    self._emit(
                        [
                            self._make_llm_rsp(
                                cid,
                                [[]],
                                is_final=True,
                                is_sequence_final=True,
                                finish_reasons=[tllm.FinishReason.CANCELLED],
                                decoding_iter=0,
                            )
                        ]
                    )
                    return
        sp = req.sampling_params
        max_toks = int(sp.max_tokens) if sp.max_tokens is not None else 3
        max_toks = max(1, min(max_toks, 12))
        n_seq = int(getattr(sp, "n", 1) or 1)
        is_beam = bool(getattr(sp, "use_beam_search", False))

        if is_beam:
            bw = int(getattr(sp, "best_of", None) or n_seq)
            beams = [[20 + b] for b in range(bw)]
            for step in range(max_toks):
                time.sleep(self._step_delay_s)
                with self._lock:
                    if cid in self._aborted:
                        self._emit(
                            [
                                self._make_llm_rsp(
                                    cid,
                                    beams,
                                    is_final=True,
                                    is_sequence_final=True,
                                    finish_reasons=[tllm.FinishReason.CANCELLED] * bw,
                                    decoding_iter=step + 1,
                                )
                            ]
                        )
                        return
                if step > 0:
                    for b in range(bw):
                        beams[b].append(30 + step + b)
                is_last = step == max_toks - 1
                self._emit(
                    [
                        self._make_llm_rsp(
                            cid,
                            [list(beam) for beam in beams],
                            is_final=is_last,
                            is_sequence_final=is_last,
                            cum_log_probs=[-0.5 * (step + 1) - 0.1 * b for b in range(bw)],
                            decoding_iter=step + 1,
                            cached_tokens=2,
                        )
                    ]
                )
            return

        for step in range(max_toks):
            time.sleep(self._step_delay_s)
            with self._lock:
                if cid in self._aborted:
                    self._emit(
                        [
                            self._make_llm_rsp(
                                cid,
                                [[]],
                                is_final=True,
                                is_sequence_final=True,
                                finish_reasons=[tllm.FinishReason.CANCELLED],
                                decoding_iter=step + 1,
                            )
                        ]
                    )
                    return
            batch: list[LlmResponse] = []
            for seq_idx in range(n_seq):
                seq_limit = max(1, max_toks - seq_idx) if n_seq > 1 else max_toks
                if step >= seq_limit:
                    continue
                is_seq_done = step == seq_limit - 1
                is_req_done = (step == max_toks - 1) and (seq_idx == 0)
                batch.append(
                    self._make_llm_rsp(
                        cid,
                        [[40 + seq_idx * 10 + step]],
                        is_final=is_req_done,
                        is_sequence_final=is_seq_done,
                        sequence_index=seq_idx,
                        cum_log_probs=[-0.25 * (step + 1)],
                        decoding_iter=step + 1,
                        cached_tokens=1,
                    )
                )
            if batch:
                self._emit(batch)


def test_gate2_zero_zmq_imports_in_direct_server_stack() -> None:
    """Gate 2: direct rank-0 server/runtime/mapper modules must never import zmq or zmq_wire."""
    grpc_dir = Path(importlib.import_module("tensorrt_llm.executor.grpc").__file__).parent
    paths = [
        grpc_dir / "__init__.py",
        grpc_dir / "request_mapper.py",
        grpc_dir / "direct_runtime.py",
        grpc_dir / "server.py",
        grpc_dir.parent / "logprobs_csr.py",
        grpc_dir.parent / "tokenizer_fingerprint.py",
        grpc_dir.parent / "whisper_suppress.py",
        grpc_dir.parent / "worker_capabilities.py",
        grpc_dir.parent / "worker_metrics.py",
    ]
    for path in paths:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "zmq" not in alias.name, f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "zmq" not in mod, f"{path.name} imports from {mod}"


@pytest.mark.parametrize("use_uds", [False, True])
def test_gate1_unmodified_grpc_proxy_agg_e2e(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    use_uds: bool,
) -> None:
    """Gate 1 + E2E: unmodified GenerationExecutorGrpcProxy works over TCP & UDS with zero ZMQ."""
    ring_mod, svc_mod = native_mods
    try:
        import zmq

        def _forbid_zmq(*args: object, **kwargs: object) -> object:
            raise AssertionError("Gate 1 violation: ZMQ Context instantiated on 1-hop direct path")

        monkeypatch.setattr(zmq, "Context", _forbid_zmq)
    except ImportError:
        pass

    worker = _FakeDirectWorker(step_delay_s=0.002)
    caps = build_default_capabilities(
        model_name="direct-agg-test",
        vocab_size=128,
        max_seq_len=256,
        max_num_tokens=256,
        max_batch_size=32,
        max_num_sequences=4,
    )

    with tempfile.TemporaryDirectory(prefix="dg_e2e_") as tmpdir:
        endpoint_cfg = f"unix://{Path(tmpdir) / 'direct.sock'}" if use_uds else "127.0.0.1:0"
        cfg = DirectGrpcServerConfig(endpoint=endpoint_cfg)
        with DirectGrpcEngineServer(
            worker,
            cfg,
            capabilities=caps,
            ring_module=ring_mod,
            service_module=svc_mod,
        ) as srv:
            proxy = GenerationExecutorGrpcProxy(
                srv.bound_address,
                tokenizer=_SimpleTokenizer(),
                is_llm_executor=True,
                ready_timeout=10.0,
                control_timeout=5.0,
                check_tokenizer_fingerprint=False,
                start_health_watcher=False,
            )
            try:
                assert proxy.check_health() is True

                # 1. Streaming request
                r_stream = proxy.generate_async(
                    [10, 11, 12],
                    SamplingParams(max_tokens=4),
                    streaming=True,
                )
                stream_chunks: list[list[int]] = []
                for chunk in _iter_result_with_timeout(r_stream, timeout_s=10.0):
                    stream_chunks.append(list(chunk.outputs[0].token_ids))
                assert len(stream_chunks) >= 2
                assert stream_chunks[-1] == [40, 41, 42, 43]

                # 2. Non-streaming request
                r_nonstream = proxy.generate_async(
                    [15, 16],
                    SamplingParams(max_tokens=3),
                    streaming=False,
                )
                r_nonstream.result(timeout=10.0)
                assert list(r_nonstream.outputs[0].token_ids) == [40, 41, 42]

                # 3. n > 1 multi-sequence request (staggered completion)
                r_multi = proxy.generate_async(
                    [20, 21],
                    SamplingParams(max_tokens=3, n=2, temperature=0.8),
                    streaming=False,
                )
                r_multi.result(timeout=10.0)
                assert len(r_multi.outputs) == 2
                assert list(r_multi.outputs[0].token_ids) == [40, 41, 42]
                assert list(r_multi.outputs[1].token_ids) == [50, 51]
                # client_io_during_gpu_wait is False by default: intake window must not run.
                assert worker.intake_window_calls == 0
            finally:
                proxy.shutdown()


def test_make_direct_leader_runner_and_midstream_cancel(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify leader runner defaults from worker limits, load/capacity metrics, intake gate, and cancel."""
    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker(
        step_delay_s=0.04,
        client_io_during_gpu_wait=True,
        kv_capacity={"maxNumBlocks": 256, "tokensPerBlock": 32, "maxNumTokens": 8192},
    )
    worker.max_seq_len = 8192
    worker.llm_args = SimpleNamespace(max_num_tokens=4096, max_batch_size=32, max_beam_width=1)
    worker.engine._num_embeddings = 128256
    worker.engine.model_engine = SimpleNamespace(
        attn_runtime_features=SimpleNamespace(chunked_prefill=True)
    )
    worker.engine.active_requests = [object(), object()]
    worker.engine.waiting_queue = [object(), object(), object()]
    stop_event, ready_ev = threading.Event(), threading.Event()
    ready_endpoint: list[str] = []

    def _on_ready(srv: DirectGrpcEngineServer) -> None:
        ready_endpoint.append(srv.bound_address)
        ready_ev.set()

    runner = make_direct_leader_runner(
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        stop_event=stop_event,
        on_ready=_on_ready,
        ring_module=ring_mod,
        service_module=svc_mod,
    )
    t_leader = threading.Thread(target=runner, args=(worker,), daemon=True)
    t_leader.start()
    try:
        assert ready_ev.wait(timeout=10.0)
        with grpc.insecure_channel(ready_endpoint[0]) as ch:
            ctrl_stub = grpc_stubs.ControlServiceStub(ch)
            sess_stub = grpc_stubs.SessionServiceStub(ch)

            info = ctrl_stub.GetInfo(pb.control_pb2.GetInfoRequest(), timeout=5.0)
            assert info.server.host_build == tensorrt_llm.__version__
            m = info.capabilities.model
            assert (m.vocab_size, m.max_seq_len, m.max_num_tokens, m.max_batch_size) == (
                128256,
                8192,
                4096,
                32,
            )
            assert m.chunked_prefill is True

            load = ctrl_stub.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=5.0)
            assert (load.running_requests, load.queued_requests) == (2, 3)
            assert load.HasField("sampled_at_unix_nanos") and load.sampled_at_unix_nanos > 0

            req_q: queue.Queue[pb.session_pb2.ClientMessage | None] = queue.Queue()
            req_q.put(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                        frontend_label="default-caps-check",
                    )
                )
            )
            resp_iter = sess_stub.Stream(iter(req_q.get, None), timeout=10.0)
            try:
                acc = next(resp_iter)
                assert acc.WhichOneof("payload") == "accepted"
                assert (
                    acc.accepted.capabilities.model.vocab_size,
                    acc.accepted.capabilities.model.max_seq_len,
                ) == (128256, 8192)
                assert (
                    acc.accepted.limits.session_soft_unconsumed_bytes,
                    acc.accepted.limits.session_hard_unconsumed_bytes,
                ) == (16 * 1024 * 1024, 64 * 1024 * 1024)

                batch = pb.session_pb2.SubmitBatch(
                    requests=[
                        _proto_req(1, [128000], end_id=128009, max_tokens=1),
                        _proto_req(2, [10] * 4096, end_id=128009, max_tokens=1),
                        _proto_req(3, [128256], end_id=128009, max_tokens=1),
                        _proto_req(4, [10] * 8192, end_id=128009, max_tokens=1),
                    ]
                )
                req_q.put(pb.session_pb2.ClientMessage(submit_batch=batch))
                ack_pb: pb.common_pb2.SubmitAck | None = None
                while ack_pb is None:
                    srv_msg = next(resp_iter)
                    kind = srv_msg.WhichOneof("payload")
                    if kind == "submit_ack":
                        ack_pb = srv_msg.submit_ack
                    elif kind == "frame" and srv_msg.frame.acks:
                        ack_pb = srv_msg.frame.acks[0]
                rej_by_h = {r.handle: r.error.code for r in ack_pb.rejected}
                assert rej_by_h == {
                    3: pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    4: pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
                }
            finally:
                req_q.put(None)

        proxy = GenerationExecutorGrpcProxy(
            ready_endpoint[0],
            tokenizer=_SimpleTokenizer(vocab_size=128256),
            is_llm_executor=True,
            ready_timeout=10.0,
            control_timeout=5.0,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            assert proxy.get_kv_cache_capacity() == {
                "maxNumBlocks": 256,
                "tokensPerBlock": 32,
                "maxNumTokens": 8192,
            }
            gen = proxy.generate_async([10, 11], SamplingParams(max_tokens=10), streaming=True)
            # Consume first token with a protective timeout, then abort mid-stream.
            first = next(_iter_result_with_timeout(gen, timeout_s=10.0))
            assert len(first.outputs[0].token_ids) >= 1
            gen.abort()
            deadline = time.monotonic() + 5.0
            while not worker._aborted and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(worker._aborted) >= 1
            assert worker.intake_window_calls >= 1
        finally:
            proxy.shutdown()
    finally:
        stop_event.set()
        t_leader.join(timeout=10.0)
        assert not t_leader.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_minor", [1, 2, 3, 4, 5])
async def test_gate3_protocol_minor_version_negotiation_and_gating(
    native_mods: tuple[ModuleType, ModuleType],
    client_minor: int,
) -> None:
    """Gate 3: verify v1.1-v1.5 handshake, capability filtering, and minor-gated rejection."""
    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker(step_delay_s=0.001)
    caps = build_default_capabilities(model_name="gate3-model", vocab_size=128)
    caps.mm.model_input_names.add(
        path="tensor_v1", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR
    )
    caps.mm.model_input_names.add(
        path="ext_v13", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_EXTERNAL_TENSOR
    )

    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=caps,
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stream, accepted = await _open_async_stream(
                grpc_stubs.SessionServiceStub(ch), f"gate3-v1.{client_minor}", minor=client_minor
            )
            assert (accepted.version.major, accepted.version.minor) == (1, client_minor)
            mm_names = [s.path for s in accepted.capabilities.mm.model_input_names]
            assert mm_names == (["tensor_v1", "ext_v13"] if client_minor >= 3 else ["tensor_v1"])

            req = _proto_req(1, [10, 11], streaming=True, accepts_external_tensor_results=True)
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[req])
                )
            )
            resp = await asyncio.wait_for(stream.read(), timeout=5.0)
            if client_minor < 3:
                assert resp.WhichOneof("payload") == "submit_ack"
                assert len(resp.submit_ack.rejected) == 1
                assert (
                    resp.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
                )
            else:
                got_done = False
                cur = resp
                while not got_done:
                    kind = cur.WhichOneof("payload")
                    if kind == "submit_ack":
                        assert len(cur.submit_ack.rejected) == 0
                    elif kind == "frame" and cur.frame.n_rows > 0:
                        for row in wire_codec.decode_frame(cur.frame):
                            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                assert row.finish == pb.common_pb2.FINISH_REASON_END_ID
                                got_done = True
                    if not got_done:
                        cur = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert got_done

            # Verify v1.4 StopParams.suppress_token_ids gating end-to-end.
            req_v14 = _proto_req(2, [10, 11], streaming=True)
            req_v14.stop.suppress_token_ids.extend([3, 5])
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[req_v14])
                )
            )
            resp_v14 = await asyncio.wait_for(stream.read(), timeout=5.0)
            if client_minor < 4:
                assert resp_v14.WhichOneof("payload") == "submit_ack"
                assert len(resp_v14.submit_ack.rejected) == 1
                assert (
                    resp_v14.submit_ack.rejected[0].error.code
                    == pb.common_pb2.ERROR_CODE_UNSUPPORTED
                )
                assert resp_v14.submit_ack.rejected[0].error.field == "stop.suppress_token_ids"
            else:
                got_done = False
                cur = resp_v14
                while not got_done:
                    kind = cur.WhichOneof("payload")
                    if kind == "submit_ack":
                        assert len(cur.submit_ack.rejected) == 0
                    elif kind == "frame" and cur.frame.n_rows > 0:
                        for row in wire_codec.decode_frame(cur.frame):
                            if row.handle == 2 and (
                                row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
                            ):
                                assert row.finish == pb.common_pb2.FINISH_REASON_END_ID
                                got_done = True
                    if not got_done:
                        cur = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert got_done

            # Verify v1.5 Request.encoder_handoff gating end-to-end (minor-gated on < 5,
            # capability-gated on 5 for aggregated-only server).
            req_v15 = _proto_req(3, [10, 11], streaming=True)
            req_v15.encoder_handoff.handoff_bytes = b"enc"
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(requests=[req_v15])
                )
            )
            resp_v15 = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert resp_v15.WhichOneof("payload") == "submit_ack"
            assert len(resp_v15.submit_ack.rejected) == 1
            assert (
                resp_v15.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
            )
            assert resp_v15.submit_ack.rejected[0].error.field == "encoder_handoff"
            if client_minor < 5:
                assert "protocol minor >= 5" in resp_v15.submit_ack.rejected[0].error.message
            else:
                assert (
                    "not supported by this engine" in resp_v15.submit_ack.rejected[0].error.message
                )
            await stream.done_writing()


def test_out_of_topk_logprobs_rank_parity() -> None:
    """Verify out-of-top-k sampled token rank sorting matches PyTorch sampler ordering."""
    from tensorrt_llm.executor.logprobs_csr import extract_row_logprobs_csr

    class _Lp:
        def __init__(self, logprob: float, rank: int) -> None:
            self.logprob = logprob
            self.rank = rank

    # Real PyTorch sampler puts sampled token (rank 5, out of top-2) FIRST in the dict.
    entry = {
        99: _Lp(-5.5, 5),
        12: _Lp(-0.8, 2),
        11: _Lp(-0.2, 1),
    }
    lp_s, lp_r, lp_off, lp_ids, lp_vals = extract_row_logprobs_csr([entry], [99])
    assert lp_s == [-5.5]
    assert lp_r == [5]
    assert lp_off == [0, 2]
    # Top-k candidates sorted by rank 1..2 with out-of-top-k sampled token 99 excluded.
    assert lp_ids == [11, 12]
    assert lp_vals == [-0.2, -0.8]


@pytest.mark.parametrize("trigger", ["error_response", "execution_error", "worker_fatal_error"])
def test_engine_fatal_error_transitions_server_to_dead(
    native_mods: tuple[ModuleType, ModuleType],
    trigger: str,
) -> None:
    """Fatal engine errors must transition an idle server to DEAD even with no requests in flight."""
    from tensorrt_llm.executor.utils import ErrorResponse

    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker(step_delay_s=0.001)
    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="dead-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        assert srv.native_server.health_state == svc_mod.ServerHealthState.SERVING
        if trigger == "error_response":
            assert worker.result_queue is not None
            worker.result_queue.put(
                ErrorResponse(client_id=0, error_msg="CUDA OOM crash", request_id=0)
            )
            worker.result_queue.put(
                ErrorResponse(client_id=1, error_msg="CUDA OOM crash", request_id=1)
            )
        elif trigger == "execution_error":
            setattr(worker.engine, "execution_error", RuntimeError("error budget exhausted"))
        else:
            worker._fatal_error = "immediate fatal engine error"

        deadline = time.monotonic() + 5.0
        while (
            srv.native_server.health_state != svc_mod.ServerHealthState.DEAD
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert srv.native_server.health_state == svc_mod.ServerHealthState.DEAD


@pytest.mark.asyncio
async def test_negative_cancel_reason_normalizes_and_session_recovers(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """CancelBatch(reason=-1) yields CANCELLED(CLIENT_DISCONNECTED) and keeps the session healthy."""
    ring_mod, svc_mod = native_mods
    hold_ev = threading.Event()
    worker = _FakeDirectWorker(step_delay_s=0.002, hold_by_first_token={99: hold_ev})
    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="neg-cancel-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        try:
            async with grpc.aio.insecure_channel(srv.bound_address) as ch:
                stream, _ = await _open_async_stream(
                    grpc_stubs.SessionServiceStub(ch), "neg-cancel"
                )
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[_proto_req(1, [99, 10], streaming=True, max_tokens=4)]
                        )
                    )
                )
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        cancel_batch=pb.session_pb2.CancelBatch(
                            cancels=[pb.session_pb2.CancelItem(handle=1, reason=-1)]
                        )
                    )
                )
                h1_done = await _read_done_row(stream, 1)
                assert h1_done.finish == pb.common_pb2.FINISH_REASON_CANCELLED
                h1_extra = h1_done.parsed_extra()
                assert h1_extra is not None
                assert (
                    h1_extra.final_info.cancel_reason
                    == pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                )

                await stream.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[_proto_req(2, [10, 11])])
                    )
                )
                h2_done = await _read_done_row(stream, 2)
                assert h2_done.finish == pb.common_pb2.FINISH_REASON_END_ID
                assert srv.native_server.health_state == svc_mod.ServerHealthState.SERVING
                await stream.done_writing()
        finally:
            hold_ev.set()


@pytest.mark.asyncio
async def test_graceful_stop_drains_released_and_cancels_held_request(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """DirectGrpcEngineServer.stop drains released work and cancels held work before DRAINING notice."""
    ring_mod, svc_mod = native_mods
    ev_release, ev_held = threading.Event(), threading.Event()
    started_1, started_2 = threading.Event(), threading.Event()
    worker = _FakeDirectWorker(
        step_delay_s=0.002,
        hold_by_first_token={91: ev_release, 92: ev_held},
        started_by_first_token={91: started_1, 92: started_2},
    )
    srv = DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="graceful-stop-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    )
    srv.start()
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stream, _ = await _open_async_stream(grpc_stubs.SessionServiceStub(ch), "graceful-stop")
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[_proto_req(1, [91, 1]), _proto_req(2, [92, 2])]
                    )
                )
            )
            ack = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected
            assert await asyncio.to_thread(started_1.wait, 5.0)
            assert await asyncio.to_thread(started_2.wait, 5.0)

            srv.enter_draining("planned shutdown")
            drain_notice = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert drain_notice.WhichOneof("payload") == "notice"
            assert drain_notice.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING

            stop_task = asyncio.create_task(asyncio.to_thread(srv.stop, grace_ms=800))
            ev_release.set()

            done_rows: dict[int, tuple[int, wire_codec.FrameRow]] = {}
            closing_notices: list[tuple[int, int, str]] = []
            seq_idx = 0
            terminal_err: grpc.aio.AioRpcError | None = None
            grpc_aio_eof = getattr(grpc.aio, "EOF", None)
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                    if msg is grpc_aio_eof:
                        break
                    kind = msg.WhichOneof("payload")
                    if kind == "frame" and msg.frame.n_rows > 0:
                        for row in wire_codec.decode_frame(msg.frame):
                            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                seq_idx += 1
                                done_rows[row.handle] = (seq_idx, row)
                    elif kind == "notice":
                        seq_idx += 1
                        closing_notices.append((seq_idx, int(msg.notice.kind), msg.notice.message))
            except grpc.aio.AioRpcError as exc:
                terminal_err = exc
            await asyncio.wait_for(stop_task, timeout=10.0)

            assert terminal_err is not None
            assert terminal_err.code() == grpc.StatusCode.UNAVAILABLE
            assert set(done_rows) == {1, 2}
            h1_order, h1_row = done_rows[1]
            h2_order, h2_row = done_rows[2]
            assert h1_row.finish == pb.common_pb2.FINISH_REASON_END_ID
            assert h2_row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
            h2_extra = h2_row.parsed_extra()
            assert h2_extra is not None
            assert h2_extra.final_info.cancel_reason == pb.common_pb2.CANCEL_REASON_SHUTDOWN
            assert closing_notices
            notice_order, notice_kind, notice_msg = closing_notices[-1]
            assert notice_kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING and notice_msg
            assert notice_order > h1_order and notice_order > h2_order
    finally:
        ev_release.set()
        ev_held.set()
        srv.stop(grace_ms=500)


@pytest.mark.asyncio
async def test_graceful_shutdown_waits_for_slow_engine_abort(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Default stop(grace_ms=2000) gives slow engine aborts (400 ms) time to emit CANCELLED(SHUTDOWN)."""
    ring_mod, svc_mod = native_mods
    ev_held, ev_started = threading.Event(), threading.Event()
    worker = _FakeDirectWorker(
        step_delay_s=0.002,
        abort_delay_s=0.4,
        hold_by_first_token={84: ev_held},
        started_by_first_token={84: ev_started},
    )
    srv = DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="slow-abort-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    )
    srv.start(mark_serving=True)
    try:
        async with grpc.aio.insecure_channel(srv.bound_address) as ch:
            stream, _ = await _open_async_stream(
                grpc_stubs.SessionServiceStub(ch), "slow-abort-stop"
            )
            await stream.write(
                pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[_proto_req(1, [84, 1], streaming=True, max_tokens=4)]
                    )
                )
            )
            ack = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected
            assert await asyncio.to_thread(ev_started.wait, 5.0)

            stop_task = asyncio.create_task(asyncio.to_thread(srv.stop, grace_ms=2000))
            events: list[tuple[str, object]] = []
            grpc_aio_eof = getattr(grpc.aio, "EOF", None)
            terminal_err: grpc.aio.AioRpcError | None = None
            try:
                while True:
                    msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                    if msg is grpc_aio_eof:
                        break
                    kind = msg.WhichOneof("payload")
                    if kind == "frame" and msg.frame.n_rows > 0:
                        for row in wire_codec.decode_frame(msg.frame):
                            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                events.append(("done", row))
                    elif kind == "notice":
                        events.append(("notice", int(msg.notice.kind)))
            except grpc.aio.AioRpcError as exc:
                terminal_err = exc
            await asyncio.wait_for(stop_task, timeout=10.0)

            assert terminal_err is not None and terminal_err.code() == grpc.StatusCode.UNAVAILABLE
            done_indices = [i for i, (tag, _v) in enumerate(events) if tag == "done"]
            assert len(done_indices) == 1
            done_idx = done_indices[0]
            done_row = cast(wire_codec.FrameRow, events[done_idx][1])
            assert done_row.handle == 1 and done_row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
            extra = done_row.parsed_extra()
            assert extra is not None
            assert extra.final_info.cancel_reason == pb.common_pb2.CANCEL_REASON_SHUTDOWN
            closing_notice_indices = [
                i
                for i, (tag, val) in enumerate(events)
                if tag == "notice" and val == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING
            ]
            assert closing_notice_indices and closing_notice_indices[-1] > done_idx
    finally:
        ev_held.set()
        srv.stop(grace_ms=500)


@pytest.mark.parametrize("trigger", ["execution_error", "worker_fatal_error"])
@pytest.mark.asyncio
async def test_fatal_engine_error_with_live_request_fails_and_marks_dead(
    native_mods: tuple[ModuleType, ModuleType],
    trigger: str,
) -> None:
    """Fatal engine errors must fail active requests with ENGINE_DEAD and transition to DEAD."""
    ring_mod, svc_mod = native_mods
    hold_ev, started_ev = threading.Event(), threading.Event()
    worker = _FakeDirectWorker(
        step_delay_s=0.002,
        hold_by_first_token={88: hold_ev},
        started_by_first_token={88: started_ev},
    )
    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(
            endpoint="127.0.0.1:0",
            runtime_config=DirectRuntimeConfig(fatal_drain_timeout_s=0.05),
        ),
        capabilities=build_default_capabilities(model_name="live-dead-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        try:
            async with grpc.aio.insecure_channel(srv.bound_address) as ch:
                stream, _ = await _open_async_stream(
                    grpc_stubs.SessionServiceStub(ch), f"live-dead-{trigger}"
                )
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[_proto_req(1, [88, 1], streaming=True, max_tokens=4)]
                        )
                    )
                )
                ack = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected
                assert await asyncio.to_thread(started_ev.wait, 5.0)

                if trigger == "execution_error":
                    setattr(worker.engine, "execution_error", RuntimeError("sync execution crash"))
                else:
                    worker._fatal_error = "sync worker fatal crash"

                done_row = await _read_done_row(stream, 1)
                assert done_row.finish == pb.common_pb2.FINISH_REASON_ERROR
                extra = done_row.parsed_extra()
                assert extra is not None
                assert extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
                assert extra.error.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
                assert extra.error.engine_fatal is True

                deadline = time.monotonic() + 5.0
                while (
                    srv.native_server.health_state != svc_mod.ServerHealthState.DEAD
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.01)
                assert srv.native_server.health_state == svc_mod.ServerHealthState.DEAD
        finally:
            hold_ev.set()


@pytest.mark.asyncio
async def test_fatal_engine_error_drains_published_final_before_sweeping_dead(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Engine fatal error drains already-published finals and engine error rows before DEAD."""
    ring_mod, svc_mod = native_mods
    ev_h1, ev_h2 = threading.Event(), threading.Event()
    st_h1, st_h2 = threading.Event(), threading.Event()
    worker = _FakeDirectWorker(
        step_delay_s=0.002,
        hold_by_first_token={81: ev_h1, 82: ev_h2},
        started_by_first_token={81: st_h1, 82: st_h2},
    )
    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(
            endpoint="127.0.0.1:0",
            runtime_config=DirectRuntimeConfig(poll_interval_s=0.005, fatal_drain_timeout_s=2.0),
        ),
        capabilities=build_default_capabilities(model_name="drain-dead-test", vocab_size=128),
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        try:
            async with grpc.aio.insecure_channel(srv.bound_address) as ch:
                stream, _ = await _open_async_stream(
                    grpc_stubs.SessionServiceStub(ch), "drain-before-dead"
                )
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[
                                _proto_req(1, [81, 1], streaming=True, max_tokens=4),
                                _proto_req(2, [82, 1], streaming=True, max_tokens=4),
                            ]
                        )
                    )
                )
                ack = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert ack.WhichOneof("payload") == "submit_ack" and not ack.submit_ack.rejected
                assert await asyncio.to_thread(st_h1.wait, 5.0)
                assert await asyncio.to_thread(st_h2.wait, 5.0)

                cid_by_first = {
                    int(r.prompt_token_ids[0]): int(r.id)
                    for r in worker.submitted_requests
                    if r.id is not None
                }
                cid1, cid2 = cid_by_first[81], cid_by_first[82]

                setattr(worker.engine, "execution_error", RuntimeError("engine step crash"))
                drain_wait_deadline = time.monotonic() + 2.0
                while (
                    srv.native_server.health_state != svc_mod.ServerHealthState.NOT_SERVING
                    and time.monotonic() < drain_wait_deadline
                ):
                    await asyncio.sleep(0.005)
                assert srv.native_server.health_state == svc_mod.ServerHealthState.NOT_SERVING
                # Wait past several poll intervals to confirm live requests are not swept early.
                await asyncio.sleep(0.03)
                assert srv.native_server.health_state == svc_mod.ServerHealthState.NOT_SERVING

                assert worker.result_queue is not None
                worker.result_queue.put(
                    [worker._make_llm_rsp(cid1, [[77]], is_final=True, is_sequence_final=True)]
                )
                worker.result_queue.put([ErrorResponse(cid2, "engine step crash", cid2)])

                events: list[tuple[str, object]] = []
                grpc_aio_eof = getattr(grpc.aio, "EOF", None)
                try:
                    while True:
                        msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                        if msg is grpc_aio_eof:
                            break
                        kind = msg.WhichOneof("payload")
                        if kind == "frame" and msg.frame.n_rows > 0:
                            for row in wire_codec.decode_frame(msg.frame):
                                if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                    events.append(("done", row))
                        elif kind == "notice":
                            events.append(("notice", int(msg.notice.kind)))
                except grpc.aio.AioRpcError:
                    pass

                done_rows = {
                    cast(wire_codec.FrameRow, val).handle: (idx, cast(wire_codec.FrameRow, val))
                    for idx, (tag, val) in enumerate(events)
                    if tag == "done"
                }
                assert set(done_rows) == {1, 2}
                idx1, row1 = done_rows[1]
                idx2, row2 = done_rows[2]
                assert row1.finish == pb.common_pb2.FINISH_REASON_END_ID
                assert list(row1.tokens) == [77]
                assert row2.finish == pb.common_pb2.FINISH_REASON_ERROR
                extra2 = row2.parsed_extra()
                assert extra2 is not None
                assert extra2.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
                assert extra2.error.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
                assert extra2.error.engine_fatal is True
                dead_notices = [
                    idx
                    for idx, (tag, val) in enumerate(events)
                    if tag == "notice" and val == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                ]
                assert dead_notices and dead_notices[-1] > idx1 and dead_notices[-1] > idx2
                assert srv.native_server.health_state == svc_mod.ServerHealthState.DEAD
        finally:
            ev_h1.set()
            ev_h2.set()


def test_explicit_default_capabilities_inherits_worker_beam_width(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Explicit build_default_capabilities() must not clamp a worker with max_beam_width > 1."""
    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker()
    worker.llm_args = SimpleNamespace(max_num_tokens=4096, max_batch_size=16, max_beam_width=4)
    worker.engine._num_embeddings = 32000
    with DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="beam-model"),
        ring_module=ring_mod,
        service_module=svc_mod,
    ) as srv:
        with grpc.insecure_channel(srv.bound_address) as ch:
            caps = (
                grpc_stubs.ControlServiceStub(ch)
                .GetInfo(pb.control_pb2.GetInfoRequest(), timeout=5.0)
                .capabilities
            )
        assert caps.beam.max_beam_width == 4
        assert caps.beam.beam_width.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
        assert list(caps.beam.beam_width.values) == [4]


def test_metrics_refresh_not_starved_under_continuous_drain(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DirectRuntime.run must refresh metrics even when drain_once continuously returns > 0."""
    from tensorrt_llm.executor.grpc.direct_runtime import DirectRuntime, DirectRuntimeConfig

    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker()
    native_cfg = svc_mod.DirectServerConfig()
    native_cfg.bind_address = "127.0.0.1:0"
    native = svc_mod.DirectGrpcServer(native_cfg)
    native.update_capabilities_bytes(build_default_capabilities(vocab_size=128).SerializeToString())
    native.start()
    rt = DirectRuntime(
        worker,
        native,
        ring_mod,
        svc_mod,
        config=DirectRuntimeConfig(metrics_refresh_interval_s=0.01, poll_interval_s=0.05),
    )
    publishes = 0
    orig_publish = rt.publish_metrics_once

    def _counting_publish() -> None:
        nonlocal publishes
        publishes += 1
        orig_publish()
        if publishes >= 4:
            rt.request_stop()

    monkeypatch.setattr(rt, "publish_metrics_once", _counting_publish)
    monkeypatch.setattr(rt, "drain_once", lambda: 1)
    watchdog = threading.Timer(3.0, rt.request_stop)
    watchdog.start()
    try:
        asyncio.run(rt.run())
        assert publishes >= 4
    finally:
        watchdog.cancel()
        native.stop(200)


def test_chunked_try_push_batch_and_closed_outbox_semantics(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-chunk try_push_batch serializes against concurrent terminal pushes and respects CLOSED."""
    from tensorrt_llm.executor.grpc.direct_adapter import DirectResponseItem
    from tensorrt_llm.executor.grpc.direct_runtime import DirectSessionSink, _NativeServerProto

    ring_mod, _svc_mod = native_mods
    outbox = ring_mod.SessionOutbox(4, 1 << 16, 1 << 20)
    assert outbox.capacity == 4
    drain_lock = threading.Lock()
    drained_rows: list[tuple[int, int, int]] = []
    slow_closes: list[tuple[int, str]] = []
    interleave_acquiring = threading.Event()
    interleave_done = threading.Event()
    interleave_thread: list[threading.Thread] = []

    class _FakeNative:
        def notify_session_egress(self, sid: int) -> None:
            with drain_lock:
                for row in outbox.drain_egress(16):
                    drained_rows.append((int(row.handle), int(row.step_seq), int(row.row_flags)))
                    outbox.ack_bytes(int(row.accounted_bytes))
                should_spawn = not interleave_thread
                if should_spawn:
                    t = threading.Thread(target=_interleave_error)
                    interleave_thread.append(t)
                    t.start()
            if should_spawn:
                assert interleave_acquiring.wait(2.0)

        def close_session_slow_consumer(self, sid: int, reason: str) -> None:
            slow_closes.append((sid, reason))

    sink = DirectSessionSink(1, outbox, ring_mod, cast(_NativeServerProto, _FakeNative()))
    orig_lock = sink._lock

    class _SignalLock:
        def __enter__(self) -> None:
            if threading.current_thread() in interleave_thread:
                interleave_acquiring.set()
            orig_lock.acquire()

        def __exit__(self, *args: object) -> None:
            orig_lock.release()

    monkeypatch.setattr(sink, "_lock", _SignalLock())

    def _interleave_error() -> None:
        sink.push_direct_error(1, int(pb.common_pb2.ERROR_CODE_INTERNAL), "late error")
        interleave_done.set()

    items = [
        DirectResponseItem(
            stream_id="session-1",
            handle=h,
            client_id=h,
            is_final=False,
            token_ids=((h,),),
            finish_reasons=(tllm.FinishReason.NOT_FINISHED,),
        )
        for h in range(1, 6)
    ]
    assert sink.try_push_batch(items) is True
    assert interleave_done.wait(3.0)
    for t in interleave_thread:
        t.join(3.0)

    # All 5 rows from try_push_batch must land first with the same step_seq before the error row.
    assert [r[0] for r in drained_rows[:5]] == [1, 2, 3, 4, 5]
    assert len({r[1] for r in drained_rows[:5]}) == 1
    assert drained_rows[5][0] == 1 and (drained_rows[5][2] & ring_mod.ROW_FLAG_REQUEST_DONE) != 0

    # PushStatus.CLOSED must not invoke close_session_slow_consumer.
    outbox.close()
    assert sink.try_push_batch(items[:1]) is False
    sink.on_backpressure_disconnect("outbox closed")
    assert slow_closes == []


def test_extract_row_logprobs_out_of_topk_fallback() -> None:
    """Verify extract_row_logprobs_csr handles out-of-top-k fallback and non-builtin numeric logprobs."""
    import numpy as np

    from tensorrt_llm.executor.logprobs_csr import extract_row_logprobs_csr, split_logprob_entry

    class _Lp:
        def __init__(self, logprob: object, rank: int) -> None:
            self.logprob = logprob
            self.rank = rank

    # Target token 555 is absent; entry carries top-2 candidates plus an out-of-top-k rank-7 entry.
    entry = {
        11: _Lp(np.float32(-0.25), 1),
        12: _Lp(np.float32(-0.75), 2),
        88: _Lp(np.float32(-6.5), 7),
    }
    lp_s, lp_r, lp_off, lp_ids, lp_vals = extract_row_logprobs_csr([entry], [555])
    assert lp_s == [-6.5]
    assert lp_r == [7]
    assert lp_off == [0, 2]
    assert lp_ids == [11, 12]
    assert lp_vals == [-0.25, -0.75]

    # Simple scalar list and raw mapping with numpy scalar must not turn into NaN or drop rows.
    s_simple, r_simple, off_simple, ids_simple, vals_simple = extract_row_logprobs_csr(
        [np.float32(-1.25)], [42]
    )
    assert s_simple == [-1.25] and r_simple == [] and off_simple == []
    assert ids_simple == [] and vals_simple == []

    tid, chosen_lp, chosen_rank, cands = split_logprob_entry({42: np.float32(-2.5)}, 42)
    assert (tid, chosen_lp, chosen_rank, cands) == (42, -2.5, 0, [(42, -2.5)])

    with pytest.raises(TypeError):
        split_logprob_entry({42: True}, 42)
    with pytest.raises(TypeError):
        split_logprob_entry({42: None}, 42)


def test_apply_worker_capabilities_aligns_seed_scope_parallel_kv_and_spec_dec(
    tmp_path: Path,
) -> None:
    """Verify shared worker capability overlay populates seed_scope, parallel, KV, and spec-dec limits."""
    from types import SimpleNamespace

    from tensorrt_llm.executor.grpc.server import _apply_worker_capabilities

    (tmp_path / "config.json").write_text(
        '{"vocab_size": 32000, "bos_token_id": 1, "eos_token_id": [2, 3], "is_encoder_decoder": true}',
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text('{"bos_token": "<s>"}', encoding="utf-8")

    class _OneModelMode:
        def use_one_engine(self) -> bool:
            return True

    sampler_caps = SimpleNamespace(
        min_p=False, logit_edits=False, penalties=False, raw_logprobs=True
    )
    worker = SimpleNamespace(
        max_seq_len=4096,
        vocab_size=None,
        _hf_model_dir=str(tmp_path),
        mapping=SimpleNamespace(
            tp_size=4,
            pp_size=2,
            cp_size=1,
            moe_ep_size=4,
            enable_attention_dp=True,
        ),
        llm_args=SimpleNamespace(
            max_num_tokens=8192,
            max_batch_size=64,
            max_beam_width=1,
            stream_interval=2,
            speculative_config=SimpleNamespace(spec_dec_mode=_OneModelMode()),
        ),
        engine=SimpleNamespace(
            _num_embeddings=None,
            vocab_size=32000,
            max_num_active_requests=32,
            model_engine=SimpleNamespace(
                model=SimpleNamespace(vocab_size=32000),
                attn_runtime_features=SimpleNamespace(chunked_prefill=False),
            ),
            sampler=SimpleNamespace(sampling_capabilities=lambda: sampler_caps),
        ),
        get_kv_cache_capacity=lambda: {
            "tokensPerBlock": 64,
            "maxNumBlocks": 1024,
            "hostBlocks": 256,
        },
    )

    defaults = build_default_capabilities()
    assert defaults.sampling.seed_scope == pb.capabilities_pb2.SEED_SCOPE_BATCH_DEPENDENT

    merged = _apply_worker_capabilities(worker, defaults)
    assert merged.model.vocab_size == 32000
    assert merged.model.max_seq_len == 4096
    assert merged.model.chunked_prefill is False
    assert merged.model.is_encoder_decoder is True
    assert merged.model.stream_interval == 2
    assert merged.model.bos_token_id == 1
    assert list(merged.model.eos_token_ids) == [2, 3]
    # Direct overlay mode does not auto-populate caps.tokenizer (preserving caller-supplied fingerprints).
    assert not merged.HasField("tokenizer")
    assert merged.parallel.tp == 4
    assert merged.parallel.pp == 2
    assert merged.parallel.ep == 4
    assert merged.parallel.attention_dp_enabled is True
    assert merged.kv.tokens_per_block == 64
    assert merged.kv.total_blocks == 1024
    assert merged.kv.host_blocks == 256
    # One-model speculative decoding restrictions applied consistently with ZmqControlServer.
    assert merged.sampling.max_num_sequences == 1
    assert merged.sampling.logit_bias.supported is False
    assert merged.stop.bad_sequences is False
    assert merged.stop.min_tokens.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
    assert list(merged.stop.min_tokens.values) == [0]
    assert merged.logprobs.prompt.supported is False
    assert list(merged.logprobs.modes) == [pb.request_pb2.LOGPROBS_MODE_RAW]

    # Overlay mode must preserve caller is_encoder_decoder / attention_dp_enabled when worker
    # omits them, and honor explicit llm_args.enable_chunked_prefill=False and engine.enable_attention_dp.
    caller_caps = build_default_capabilities()
    caller_caps.model.is_encoder_decoder = True
    caller_caps.parallel.attention_dp_enabled = True
    minimal_worker = SimpleNamespace(
        llm_args=SimpleNamespace(enable_chunked_prefill=False),
        engine=SimpleNamespace(),
    )
    preserved = _apply_worker_capabilities(minimal_worker, caller_caps)
    assert preserved.model.chunked_prefill is False
    assert preserved.model.is_encoder_decoder is True
    assert preserved.parallel.attention_dp_enabled is True

    engine_adp_worker = SimpleNamespace(engine=SimpleNamespace(enable_attention_dp=True))
    merged_adp = _apply_worker_capabilities(engine_adp_worker, build_default_capabilities())
    assert merged_adp.parallel.attention_dp_enabled is True


def test_direct_server_syncs_runtime_vocab_size_from_capabilities_and_updates(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """DirectRuntime._vocab_size tracks merged capabilities and update_capabilities() refreshes."""
    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker(step_delay_s=0.001)
    srv = DirectGrpcEngineServer(
        worker,
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="vocab-sync", vocab_size=256),
        ring_module=ring_mod,
        service_module=svc_mod,
    )
    assert srv.runtime._vocab_size == 256
    srv.update_capabilities(build_default_capabilities(model_name="vocab-sync", vocab_size=512))
    assert srv.runtime._vocab_size == 512


def test_fatal_drain_window_emits_error_code_draining_for_new_ingress(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Ingress items drained during fatal_drain_timeout_s get ERROR_CODE_DRAINING without engine_fatal."""
    from types import SimpleNamespace

    from tensorrt_llm.executor.grpc.direct_adapter import DirectWorkerAdapter
    from tensorrt_llm.executor.grpc.direct_runtime import (
        DirectRuntime,
        DirectSessionSink,
        _NativeServerProto,
    )

    ring_mod, svc_mod = native_mods
    ring = ring_mod.RingBridge(64)
    outbox = ring_mod.SessionOutbox(64, 1 << 20, 4 << 20)
    draining_calls: list[str] = []
    dead_calls: list[str] = []

    class _FakeNative:
        def ring_bridge(self) -> object:
            return ring

        def get_session_outbox(self, sid: int) -> object:
            return outbox if sid == 1 else None

        def poll_session_events(self) -> list[object]:
            return []

        def poll_cancel_events(self) -> list[object]:
            return []

        def notify_session_egress(self, sid: int) -> None:
            pass

        def close_session_slow_consumer(self, sid: int, reason: str) -> None:
            pass

        def enter_draining(self, message: str = "") -> None:
            draining_calls.append(message)

        def enter_dead(self, message: str = "") -> None:
            dead_calls.append(message)

    class _FakeAdapter:
        def __init__(self) -> None:
            self.submitted: list[int] = []
            self.fatal_calls: list[str] = []

        @property
        def pending_fatal_message(self) -> str | None:
            return None

        def has_live_entries(self) -> bool:
            return True

        def has_inflight_push(self) -> bool:
            return False

        def submit_request(self, stream_id: str, handle: int, req: object) -> None:
            self.submitted.append(handle)

        def handle_fatal_error(self, message: str) -> None:
            self.fatal_calls.append(message)

        def notify_fatal_error(self, message: str) -> None:
            pass

    worker = SimpleNamespace(
        engine=SimpleNamespace(execution_error=RuntimeError("CUDA illegal memory access")),
        _fatal_error=None,
    )
    fake_native = _FakeNative()
    fake_adapter = _FakeAdapter()
    rt = DirectRuntime(
        cast(BaseWorker, worker),
        cast(_NativeServerProto, fake_native),
        ring_mod,
        svc_mod,
        adapter=cast(DirectWorkerAdapter, fake_adapter),
        config=DirectRuntimeConfig(fatal_drain_timeout_s=5.0),
    )
    rt._sinks[1] = DirectSessionSink(1, outbox, ring_mod, cast(_NativeServerProto, fake_native))

    req = _proto_req(42, [10, 11], streaming=True)
    assert (
        ring.push_ingress(ring_mod.IngressKind.SUBMIT, 1, 42, [10, 11], 16, req.SerializeToString())
        == ring_mod.PushStatus.OK
    )
    rt.drain_once()

    assert draining_calls == ["CUDA illegal memory access"]
    assert fake_adapter.submitted == []
    assert fake_adapter.fatal_calls == []
    assert dead_calls == []

    rows = outbox.drain_egress(16)
    assert len(rows) == 1
    assert rows[0].handle == 42
    assert rows[0].finish_reason == int(pb.common_pb2.FINISH_REASON_ERROR)
    extra = pb.output_pb2.RowExtra.FromString(rows[0].row_extra)
    assert extra.error.code == pb.common_pb2.ERROR_CODE_DRAINING
    assert extra.error.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
    assert extra.error.engine_fatal is False


def test_make_direct_leader_runner_forwards_stop_grace_ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """make_direct_leader_runner forwards stop_grace_ms to DirectGrpcEngineServer.stop()."""
    from types import SimpleNamespace

    from tensorrt_llm.executor.grpc import server as server_mod

    recorded_grace: list[int] = []
    stop_ev = threading.Event()
    stop_ev.set()

    class _StubServer:
        def __init__(self, **kwargs: object) -> None:
            self._service_mod = SimpleNamespace(ServerHealthState=SimpleNamespace(DEAD=4))
            self.native_server = SimpleNamespace(health_state=2)
            self.runtime = SimpleNamespace(is_alive=True, run_error=None)
            self.is_running = True

        def start(self, *, mark_serving: bool = True) -> str:
            return "127.0.0.1:12345"

        def enter_draining(self, message: str = "") -> None:
            pass

        def stop(self, *, grace_ms: int = 2000, runtime_timeout_s: float = 10.0) -> None:
            recorded_grace.append(grace_ms)

    monkeypatch.setattr(server_mod, "DirectGrpcEngineServer", _StubServer)
    runner = server_mod.make_direct_leader_runner(
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        stop_event=stop_ev,
        stop_grace_ms=4500,
    )
    runner(cast(BaseWorker, SimpleNamespace()))
    assert recorded_grace == [4500]


def test_one_model_spec_dec_restrictions_preserve_tighter_caller_caps() -> None:
    """apply_one_model_spec_dec_restrictions must clamp caps instead of loosening smaller ones."""
    from tensorrt_llm._torch.speculative import logit_edits
    from tensorrt_llm.executor.worker_capabilities import apply_one_model_spec_dec_restrictions

    sampler_caps = SimpleNamespace(
        min_p=True,
        logit_edits=True,
        penalties=True,
        raw_logprobs=True,
    )
    worker = SimpleNamespace(
        llm_args=SimpleNamespace(
            speculative_config=SimpleNamespace(
                spec_dec_mode=SimpleNamespace(use_one_engine=lambda: True),
            ),
        ),
        engine=SimpleNamespace(
            sampler=SimpleNamespace(sampling_capabilities=lambda: sampler_caps),
        ),
    )
    caps = build_default_capabilities(vocab_size=128)
    caps.sampling.logit_bias.max_entries = 16
    caps.stop.max_bad_sequences = 64
    caps.stop.max_bad_sequence_len = 64

    assert apply_one_model_spec_dec_restrictions(worker, caps) is True
    assert caps.sampling.logit_bias.max_entries == min(16, logit_edits.MAX_BIAS_TOKENS)
    assert caps.stop.max_bad_sequences == min(64, logit_edits.MAX_BAD_WORDS)
    assert caps.stop.max_bad_sequence_len == min(64, logit_edits.MAX_BAD_WORD_LEN)

    inherited_caps = pb.capabilities_pb2.Capabilities()
    inherited_caps.stop.max_sequences = 12
    inherited_caps.stop.max_sequence_len = 8
    assert apply_one_model_spec_dec_restrictions(worker, inherited_caps) is True
    assert inherited_caps.sampling.logit_bias.max_entries == logit_edits.MAX_BIAS_TOKENS
    assert inherited_caps.stop.max_bad_sequences == min(12, logit_edits.MAX_BAD_WORDS)
    assert inherited_caps.stop.max_bad_sequence_len == min(8, logit_edits.MAX_BAD_WORD_LEN)

    unset_caps = pb.capabilities_pb2.Capabilities()
    assert apply_one_model_spec_dec_restrictions(worker, unset_caps) is True
    assert unset_caps.sampling.logit_bias.max_entries == logit_edits.MAX_BIAS_TOKENS
    assert unset_caps.stop.max_bad_sequences == logit_edits.MAX_BAD_WORDS
    assert unset_caps.stop.max_bad_sequence_len == logit_edits.MAX_BAD_WORD_LEN

    # Direct overlay preserves caller opt-outs for logit_bias, bad_sequences, and logprobs.
    from tensorrt_llm.executor.grpc.server import _apply_worker_capabilities

    opted_out = build_default_capabilities(vocab_size=128, max_logprobs_top_k=None)
    opted_out.sampling.logit_bias.supported = False
    opted_out.stop.bad_sequences = False
    merged_out = _apply_worker_capabilities(worker, opted_out)
    assert merged_out.sampling.logit_bias.supported is False
    assert merged_out.sampling.logit_bias.max_entries == 0
    assert merged_out.stop.bad_sequences is False
    assert merged_out.stop.max_bad_sequences == 0
    assert merged_out.stop.max_bad_sequence_len == 0
    assert not merged_out.logprobs.HasField("max_top_k")
    assert list(merged_out.logprobs.modes) == []

    processed_only = build_default_capabilities(vocab_size=128, max_logprobs_top_k=5)
    del processed_only.logprobs.modes[:]
    processed_only.logprobs.modes.append(pb.request_pb2.LOGPROBS_MODE_PROCESSED)
    merged_proc = _apply_worker_capabilities(worker, processed_only)
    assert not merged_proc.logprobs.HasField("max_top_k")
    assert list(merged_proc.logprobs.modes) == []


def test_direct_overlay_skips_qwen_synthesized_fp_and_handles_transformers_tokenizer(
    tmp_path: Path,
) -> None:
    """Direct overlay skips file-synthesized Qwen BOS fingerprints and avoids bool() on TransformersTokenizer."""
    from tensorrt_llm.executor.grpc.server import _apply_worker_capabilities
    from tensorrt_llm.tokenizer.tokenizer import TransformersTokenizer

    (tmp_path / "config.json").write_text(
        '{"vocab_size": 151936, "bos_token_id": 151643, "eos_token_id": 151645}',
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token": null, "eos_token": "<|im_end|>"}',
        encoding="utf-8",
    )

    no_tok_worker = SimpleNamespace(
        _hf_model_dir=str(tmp_path),
        engine=SimpleNamespace(
            model_engine=SimpleNamespace(
                attn_runtime_features=SimpleNamespace(chunked_prefill=False)
            )
        ),
    )
    merged_qwen = _apply_worker_capabilities(no_tok_worker, build_default_capabilities())
    assert merged_qwen.model.chunked_prefill is False
    assert not merged_qwen.HasField("tokenizer")

    class _InnerHfTokenizer:
        eos_token_id = [151645]
        bos_token_id = None
        all_special_ids = [151645]

        def __len__(self) -> int:
            return 151936

    real_tok = TransformersTokenizer(_InnerHfTokenizer())
    with pytest.raises(NotImplementedError):
        bool(real_tok)

    tok_worker = SimpleNamespace(
        _hf_model_dir=str(tmp_path),
        _tokenizer=real_tok,
        engine=SimpleNamespace(
            model_engine=SimpleNamespace(
                attn_runtime_features=SimpleNamespace(chunked_prefill=False)
            )
        ),
    )
    merged_tok = _apply_worker_capabilities(tok_worker, build_default_capabilities())
    assert merged_tok.model.chunked_prefill is False
    assert not merged_tok.HasField("tokenizer")
    assert list(merged_tok.model.eos_token_ids) == [151645]

    caller_with_fp = build_default_capabilities()
    caller_with_fp.tokenizer.vocab_size = 151936
    preserved_fp = _apply_worker_capabilities(tok_worker, caller_with_fp)
    assert preserved_fp.HasField("tokenizer")
    assert preserved_fp.tokenizer.vocab_size == 151936


def test_tokenizer_fingerprint_not_implemented_len_fallback() -> None:
    """compute_local_tokenizer_fingerprint falls back to vocab_size when __len__ raises NotImplementedError."""
    from tensorrt_llm.executor.tokenizer_fingerprint import compute_local_tokenizer_fingerprint

    class _NoLenTokenizer:
        vocab_size = 128
        eos_token_id = 2
        bos_token_id = 1

        def __len__(self) -> int:
            raise NotImplementedError

    fp = compute_local_tokenizer_fingerprint(_NoLenTokenizer())
    assert fp.vocab_size == 128
    assert fp.eos_token_ids == (2,)
    assert fp.bos_token_id == 1


def test_check_fatal_error_reads_engine_error_once_per_tick(
    native_mods: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_check_fatal_error must read _engine_fatal_error once so a racing error does not skip draining."""
    from tensorrt_llm.executor.grpc import direct_runtime as rt_mod
    from tensorrt_llm.executor.grpc.direct_adapter import DirectWorkerAdapter
    from tensorrt_llm.executor.grpc.direct_runtime import (
        DirectRuntime,
        DirectRuntimeConfig,
        _NativeServerProto,
    )

    ring_mod, svc_mod = native_mods
    draining_calls: list[str] = []
    fatal_calls: list[str] = []

    class _FakeNative:
        def ring_bridge(self) -> object:
            return ring_mod.RingBridge(16)

        def pop_session_events(self) -> list[object]:
            return []

        def enter_draining(self, message: str) -> None:
            draining_calls.append(message)

        def enter_dead(self, message: str) -> None:
            pass

    class _FakeAdapter:
        pending_fatal_message: str | None = None

        def has_live_entries(self) -> bool:
            return True

        def has_inflight_push(self) -> bool:
            return False

        def handle_fatal_error(self, message: str) -> None:
            fatal_calls.append(message)

        def notify_fatal_error(self, message: str) -> None:
            pass

    probes = iter([None, RuntimeError("late fatal")])
    monkeypatch.setattr(rt_mod, "_engine_fatal_error", lambda _w: next(probes))
    rt = DirectRuntime(
        cast(BaseWorker, SimpleNamespace(_fatal_error=None)),
        cast(_NativeServerProto, _FakeNative()),
        ring_mod,
        svc_mod,
        adapter=cast(DirectWorkerAdapter, _FakeAdapter()),
        config=DirectRuntimeConfig(fatal_drain_timeout_s=5.0),
    )

    rt._check_fatal_error()
    assert draining_calls == []
    assert fatal_calls == []

    rt._check_fatal_error()
    assert draining_calls == ["late fatal"]
    assert fatal_calls == []
