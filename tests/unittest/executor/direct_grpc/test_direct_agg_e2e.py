# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Agg tests against unmodified GenerationExecutorGrpcProxy plus Gates 1-3."""

from __future__ import annotations

import ast
import asyncio
import importlib
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import grpc
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import (
    DirectGrpcEngineServer,
    DirectGrpcServerConfig,
    build_default_capabilities,
    make_direct_leader_runner,
)
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.tokenizer import TokenizerBase
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@pytest.fixture(scope="module")
def native_mods() -> tuple[ModuleType, ModuleType]:
    svc_mod: ModuleType | None = None
    for name in (
        "tensorrt_llm.bindings.internal._direct_engine_service",
        "direct_engine_service_standalone",
    ):
        try:
            svc_mod = importlib.import_module(name)
            break
        except ModuleNotFoundError:
            pass
    if svc_mod is None:
        pytest.skip("neither _direct_engine_service nor direct_engine_service_standalone imports")
        raise AssertionError("unreachable")
    ring_mod: ModuleType | None = svc_mod if hasattr(svc_mod, "StepRow") else None
    if ring_mod is None:
        for name in (
            "tensorrt_llm.bindings.internal._direct_ring",
            "direct_ring_standalone",
        ):
            try:
                ring_mod = importlib.import_module(name)
                break
            except ModuleNotFoundError:
                pass
    if ring_mod is None:
        pytest.skip("direct_ring module unavailable")
        raise AssertionError("unreachable")
    return ring_mod, svc_mod


class _SimpleTokenizer(TokenizerBase):
    name_or_path = "direct-agg-mock-tok"

    @property
    def vocab_size(self) -> int:
        return 128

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
        return 128

    def encode(self, text: str, *args: object, **kwargs: object) -> list[int]:
        return [10 + (ord(ch) % 20) for ch in text] or [10]

    def decode(self, token_ids: Sequence[int], *args: object, **kwargs: object) -> str:
        return " ".join(f"t{int(t)}" for t in token_ids)


class _FakeDirectWorker(BaseWorker):
    """Minimal in-process BaseWorker producing deterministic step-batched responses."""

    def __init__(self, *, step_delay_s: float = 0.002) -> None:
        self.result_queue = None
        self.postproc_queues = None
        self.frontend_result_queues = None
        self.doing_shutdown = False
        self.engine = SimpleNamespace(_event_loop_error=None, wait_for_intake_window=lambda: None)
        self._lock = threading.Lock()
        self._next_cid = 100
        self._client_id_to_request_id: dict[int, int] = {}
        self._aborted: set[int] = set()
        self._step_delay_s = step_delay_s
        self._threads: list[threading.Thread] = []
        self.submitted_requests: list[GenerationRequest] = []

    def shutdown(self) -> None:
        self.doing_shutdown = True

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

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
    for fname in ("__init__.py", "request_mapper.py", "direct_runtime.py", "server.py"):
        src = (grpc_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "zmq" not in alias.name, f"{fname} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "zmq" not in mod, f"{fname} imports from {mod}"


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
                for chunk in r_stream:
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
            finally:
                proxy.shutdown()


def test_make_direct_leader_runner_and_midstream_cancel(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify DR-06=C leader_runner factory and mid-stream cancel propagation to BaseWorker."""
    ring_mod, svc_mod = native_mods
    worker = _FakeDirectWorker(step_delay_s=0.04)
    stop_event = threading.Event()
    ready_endpoint: list[str] = []
    ready_ev = threading.Event()

    def _on_ready(srv: DirectGrpcEngineServer) -> None:
        ready_endpoint.append(srv.bound_address)
        ready_ev.set()

    runner = make_direct_leader_runner(
        DirectGrpcServerConfig(endpoint="127.0.0.1:0"),
        capabilities=build_default_capabilities(model_name="leader-test", vocab_size=128),
        stop_event=stop_event,
        on_ready=_on_ready,
        ring_module=ring_mod,
        service_module=svc_mod,
    )
    t_leader = threading.Thread(target=runner, args=(worker,), daemon=True)
    t_leader.start()
    assert ready_ev.wait(timeout=10.0)
    try:
        proxy = GenerationExecutorGrpcProxy(
            ready_endpoint[0],
            tokenizer=_SimpleTokenizer(),
            is_llm_executor=True,
            ready_timeout=10.0,
            control_timeout=5.0,
            check_tokenizer_fingerprint=False,
            start_health_watcher=False,
        )
        try:
            gen = proxy.generate_async([10, 11], SamplingParams(max_tokens=10), streaming=True)
            # Consume first token then abort mid-stream.
            first = next(iter(gen))
            assert len(first.outputs[0].token_ids) >= 1
            gen.abort()
            deadline = time.monotonic() + 5.0
            while not worker._aborted and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(worker._aborted) >= 1
        finally:
            proxy.shutdown()
    finally:
        stop_event.set()
        t_leader.join(timeout=10.0)
        assert not t_leader.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_minor", [1, 2, 3])
async def test_gate3_protocol_minor_version_negotiation_and_gating(
    native_mods: tuple[ModuleType, ModuleType],
    client_minor: int,
) -> None:
    """Gate 3: verify v1.1/v1.2/v1.3 handshake, capability filtering, and minor-gated rejection."""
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
            stub = grpc_stubs.SessionServiceStub(ch)
            stream = stub.Stream()
            await stream.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=client_minor),
                        frontend_label=f"gate3-v1.{client_minor}",
                    )
                )
            )
            acc = await asyncio.wait_for(stream.read(), timeout=5.0)
            assert acc.WhichOneof("payload") == "accepted"
            assert acc.accepted.version.major == 1
            assert acc.accepted.version.minor == client_minor
            mm_names = [s.path for s in acc.accepted.capabilities.mm.model_input_names]
            assert mm_names == (["tensor_v1", "ext_v13"] if client_minor >= 3 else ["tensor_v1"])

            # Submit a v1.3-only field (accepts_external_tensor_results): accepted only on minor=3.
            req = pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[10, 11],
                streaming=True,
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=2),
                accepts_external_tensor_results=True,
            )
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
                    elif kind == "frame":
                        if cur.frame.n_rows > 0:
                            from tensorrt_llm.contracts.engine.v1 import wire_codec

                            for row in wire_codec.decode_frame(cur.frame):
                                if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                    got_done = True
                    if not got_done:
                        cur = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert got_done
            await stream.done_writing()


def test_out_of_topk_logprobs_rank_parity_and_crash_sets_dead(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify out-of-top-k sampled token rank sorting and worker crash DEAD transition."""
    from tensorrt_llm.executor.grpc.direct_runtime import _extract_row_logprobs
    from tensorrt_llm.executor.utils import ErrorResponse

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
    lp_s, lp_r, lp_off, lp_ids, lp_vals, omit_first = _extract_row_logprobs([entry], [99])
    assert not omit_first
    assert lp_s == [-5.5]
    assert lp_r == [5]
    assert lp_off == [0, 2]
    # Top-k candidates sorted by rank 1..2 with out-of-top-k sampled token 99 excluded.
    assert lp_ids == [11, 12]
    assert lp_vals == [-0.2, -0.8]

    # Worker crash ErrorResponse must transition DirectGrpcEngineServer to DEAD (idempotently).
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
        assert worker.result_queue is not None
        worker.result_queue.put(
            ErrorResponse(client_id=0, error_msg="CUDA OOM crash", request_id=0)
        )
        worker.result_queue.put(
            ErrorResponse(client_id=1, error_msg="CUDA OOM crash", request_id=1)
        )
        assert srv.native_server.health_state == svc_mod.ServerHealthState.DEAD
