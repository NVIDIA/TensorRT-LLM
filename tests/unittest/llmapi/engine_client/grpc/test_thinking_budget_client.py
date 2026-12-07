# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Plan A client-side ThinkingBudgetController and B5 cached_tokens protection."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.grpc import EngineGrpcServer
from tensorrt_llm.llmapi.engine_client.grpc.blobs import BlobClient, TensorData
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import DecodedRow
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import MappedRequest
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.llmapi.engine_client.grpc.thinking_budget import (
    ThinkingBudgetController,
    ThinkingBudgetMonitor,
    ThinkingBudgetSpec,
    resolve_thinking_budget_spec,
)
from tensorrt_llm.metrics.enums import MetricNames
from tensorrt_llm.serve.grpc_frontend.facade import ServeEngineLLM, ServeEngineRequestOutput
from tensorrt_llm.serve.grpc_frontend.postproc_pool import (
    PPResult,
    StepJoiner,
    _WorkerResponseAssembler,
)


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_engine_grpc_client_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("conftest.py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_local_conftest = _load_local_conftest()
MockEngineGrpcServer = _local_conftest.MockEngineGrpcServer
MockTokenizer = _local_conftest.MockTokenizer
make_full_capabilities = _local_conftest.make_full_capabilities

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _load_engine_server_conftest() -> ModuleType:
    name = "_trtllm_executor_grpc_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[3] / "executor" / "grpc" / "conftest.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class _SP:
    max_tokens: int = 16
    thinking_token_budget: int | None = None
    _thinking_start_token_ids: list[int] | None = None
    _thinking_end_token_ids: list[int] | None = None
    detokenize: bool = False
    n: int = 1
    logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs: int | None = None
    return_generation_logits: bool = False
    return_context_logits: bool = False


class _InProcessPostprocSession:
    """In-process PostprocPool session double backed by _WorkerResponseAssembler + StepJoiner."""

    def __init__(
        self,
        request_id: str,
        *,
        sampling_params: object,
        tokenizer: object,
        streaming: bool,
        num_outputs: int,
        max_tokens: object,
    ) -> None:
        self._request_id = request_id
        self._streaming = bool(streaming)
        self._asm = _WorkerResponseAssembler(
            sampling_params=sampling_params,
            tokenizer=tokenizer,
            num_outputs=num_outputs,
        )
        self._steps = StepJoiner(self._asm, max_tokens or [None] * num_outputs)
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._final = False
        self.received_events: list[object] = []

    def _snapshot(self) -> dict[str, object]:
        out = self._asm.outputs[0]
        return {
            "token_ids": list(out.token_ids),
            "logprobs": list(out.logprobs),
            "finish_reason": out.finish_reason,
        }

    def send(self, event: object) -> None:
        self.received_events.append(event)
        if self._final:
            return
        changed = self._steps.apply(event)
        done = self._asm.finished
        if not done and self._streaming and not changed:
            return
        if not done and not self._streaming:
            return
        self._final = done
        self._queue.put_nowait(PPResult(self._request_id, self._snapshot(), done))
        if done:
            self._queue.put_nowait(None)

    def close(self, reason: str = "done") -> None:
        if self._final:
            return
        if not self._asm.finished and reason == "cancelled":
            self._asm.finish_cancelled()
        self._steps.release()
        self._final = True
        self._queue.put_nowait(PPResult(self._request_id, self._snapshot(), True))
        self._queue.put_nowait(None)

    async def __aiter__(self):
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item


class _InProcessPostprocPool:
    def __init__(self, tokenizer: object) -> None:
        self._tokenizer = tokenizer
        self.sessions: list[_InProcessPostprocSession] = []

    def open(
        self,
        request_id: str,
        postproc_params: object,
        sampling_params: object,
        *,
        streaming: bool,
        num_outputs: int,
        num_prompt_tokens: int,
        engine_stop_texts: bool = False,
        max_tokens: object = None,
        stop_token_sequences: object = (),
    ) -> _InProcessPostprocSession:
        del stop_token_sequences
        sess = _InProcessPostprocSession(
            request_id,
            sampling_params=sampling_params,
            tokenizer=self._tokenizer,
            streaming=streaming,
            num_outputs=num_outputs,
            max_tokens=max_tokens,
        )
        self.sessions.append(sess)
        return sess

    async def aclose(self) -> None:
        return None


def test_thinking_budget_controller_exact_cut_overshoot_and_partial_tags() -> None:
    assert ThinkingBudgetController is ThinkingBudgetMonitor
    assert resolve_thinking_budget_spec(_SP(thinking_token_budget=-1), MockTokenizer()) is None
    with pytest.raises(ValueError, match="non-negative int"):
        resolve_thinking_budget_spec(_SP(thinking_token_budget=-2), MockTokenizer())

    spec = ThinkingBudgetSpec(budget=3, start_tokens=(100,), end_tokens=(101, 102))
    ctrl = ThinkingBudgetController(spec, prompt_token_ids=[1, 2, 100])
    assert ctrl.check_step([10, 11]) is None
    trig = ctrl.check_step([12, 13, 14])
    assert trig is not None
    assert trig.keep_generated_len == 3
    assert trig.append_end_tokens == (101, 102)
    assert trig.overshoot_tokens == 2

    # Closed naturally before budget -> never triggers
    ctrl_closed = ThinkingBudgetController(
        ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(101, 102)),
        prompt_token_ids=[1, 100],
    )
    assert ctrl_closed.check_step([10, 101, 102, 20, 21, 22]) is None

    # 2-token end_tokens: natural-close fast path at reasoning_len == budget with partial_end == 1
    ctrl2 = ThinkingBudgetController(
        ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(201, 202)),
        prompt_token_ids=[1, 100],
    )
    assert ctrl2.check_step([10]) is None
    assert ctrl2.check_step([201]) is None
    assert ctrl2.check_step([202]) is None

    # 3-token end_tokens: partial prefix past budget triggers at reasoning_len == budget + 1
    ctrl3 = ThinkingBudgetController(
        ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(201, 202, 203)),
        prompt_token_ids=[1, 100],
    )
    assert ctrl3.check_step([10]) is None
    assert ctrl3.check_step([201]) is None
    trig3 = ctrl3.check_step([202])
    assert trig3 is not None
    assert trig3.keep_generated_len == 3
    assert trig3.append_end_tokens == (203,)
    assert trig3.overshoot_tokens == 0


def test_thinking_budget_cancel_and_continue_e2e_against_engine_grpc_server() -> None:
    """Verify Plan A cancels leg 1, injects </think>, and continues on leg 2 over trtllm.engine.v1."""
    gconf = _load_engine_server_conftest()
    FakeLLM = gconf.FakeLLM
    FakeOutput = gconf.FakeOutput
    FakeRequestHandle = gconf.FakeRequestHandle
    FakeResult = gconf.FakeResult

    async def _run() -> None:
        llm = FakeLLM()
        submitted_prompts: list[list[int]] = []
        submitted_max_tokens: list[int] = []

        def _handler(inputs: object, **kwargs: object) -> object:
            assert isinstance(inputs, dict)
            prompt = list(inputs["prompt_token_ids"])
            sp = kwargs["sampling_params"]
            submitted_prompts.append(prompt)
            submitted_max_tokens.append(int(sp.max_tokens))  # type: ignore[attr-defined]
            if len(submitted_prompts) == 1:
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10])],
                            iter=1,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10, 11])],
                            iter=2,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10, 11, 12])],
                            iter=3,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[
                                FakeOutput(
                                    index=0, token_ids=[10, 11, 12, 13, 14], finish_reason="length"
                                )
                            ],
                            finished=True,
                            iter=4,
                        ),
                    ],
                    step_delay_s=0.01,
                )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[FakeOutput(index=0, token_ids=[50])],
                        iter=5,
                    ),
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[FakeOutput(index=0, token_ids=[50, 51], finish_reason="stop")],
                        finished=True,
                        iter=6,
                    ),
                ]
            )

        llm.custom_handler = _handler
        server = EngineGrpcServer(
            "127.0.0.1", 0, llm, model="tb-model", server_impl="python", health_check_interval_s=0
        )
        await server.start()
        client = ServeEngineLLM(endpoint=server.address, tokenizer=llm.tokenizer)
        await client.start(start_health_watcher=False)
        try:
            sp = _SP(
                max_tokens=10,
                thinking_token_budget=3,
                _thinking_start_token_ids=[100],
                _thinking_end_token_ids=[101],
            )
            req_out = client.generate_async([1, 2, 100], sampling_params=sp, streaming=True)
            async for _step in req_out:
                pass
            assert req_out.outputs[0].token_ids == [10, 11, 12, 101, 50, 51]
            assert req_out.outputs[0].finish_reason == "stop"
            assert req_out._thinking_continuations == 1
            assert req_out.prompt_token_ids == [1, 2, 100]
            assert submitted_prompts == [[1, 2, 100], [1, 2, 100, 10, 11, 12, 101]]
            assert submitted_max_tokens == [10, 6]

            # Non-streaming caller internally streams leg 1 to enforce budget
            submitted_prompts.clear()
            submitted_max_tokens.clear()
            req_out2 = client.generate_async([1, 2, 100], sampling_params=sp, streaming=False)
            final_out = await req_out2.aresult()
            assert final_out.outputs[0].token_ids == [10, 11, 12, 101, 50, 51]
            assert final_out.prompt_token_ids == [1, 2, 100]
            assert len(submitted_prompts) == 2
        finally:
            await client.aclose()
            await server.stop(grace=1.0)

    asyncio.run(_run())


def test_thinking_budget_b5_cached_tokens_protection_logits_and_postproc_cap() -> None:
    """Verify B5 cached_tokens protection on leg-2, row-1 cap with PostprocPool, and logits continuity."""

    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=256, eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)
        received_reqs: list[ProtoMessage] = []

        # Case A: max_tokens cap with PostprocPool + aligned logprobs + row-1 cached_tokens preserved
        async def row1_cap_handler(req, ack, send_msg, frame_seq_ref):
            received_reqs.append(req)
            frame_seq_ref[0] += 1
            f1 = wc.encode_frame(
                [
                    wc.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[10, 11, 12],
                        cached_tokens=2,
                        finish=pb.common_pb2.FINISH_REASON_LENGTH,
                        row_flags=(
                            wc.ROW_FLAG_FIRST_ROW
                            | wc.ROW_FLAG_SEQ_FINAL
                            | wc.ROW_FLAG_REQUEST_DONE
                            | wc.ROW_FLAG_HAS_EXTRA
                            | wc.ROW_FLAG_HAS_LOGPROBS
                        ),
                        lp_sampled=[-0.1, -0.2, -0.3],
                        lp_rank=[1, 1, 1],
                        lp_topk=[[(10, -0.1)], [(11, -0.2)], [(12, -0.3)]],
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                expanded_prompt_tokens=[1, 2, 100],
                                prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                    start=0,
                                    count=3,
                                    ids=struct.pack("<3i", 1, 2, 100),
                                    sampled=struct.pack("<3f", -0.5, -0.6, -0.7),
                                ),
                            ),
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=3, completion_tokens=3, cached_tokens=2
                                ),
                            ),
                        ),
                    )
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f1))

        srv.custom_request_handler = row1_cap_handler
        endpoint = await srv.start()
        client = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        client.postproc_pool = _InProcessPostprocPool(tok)
        await client.start(start_health_watcher=False)
        try:
            sp_cap = _SP(
                max_tokens=3,
                thinking_token_budget=2,
                _thinking_start_token_ids=[100],
                _thinking_end_token_ids=[101, 102],
                logprobs=1,
                prompt_logprobs=1,
            )
            req_cap = client.generate_async(
                {"prompt_token_ids": [1, 2, 100]},
                sampling_params=sp_cap,
                streaming=True,
                _postproc_params=object(),
            )
            chunks = [s.outputs[0]._postprocess_result async for s in req_cap]
            assert chunks
            final = chunks[-1]
            assert final["token_ids"] == [10, 11, 101]
            assert final["logprobs"][0][10].logprob == pytest.approx(-0.1)
            assert final["logprobs"][1][11].logprob == pytest.approx(-0.2)
            assert final["logprobs"][2][101].logprob == pytest.approx(0.0)
            assert req_cap.cached_tokens == 2
            assert len(received_reqs) == 1

            # Case B: B5 cached_tokens protection — leg 2 reports cached_tokens=5 (extended prompt),
            # but caller must preserve leg 1's original prompt_tokens=3 and cached_tokens=1!
            client.postproc_pool = None
            received_reqs.clear()
            leg1_logits = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            leg2_logits = struct.pack("<4f", 50.0, 60.0, 70.0, 80.0)

            async def cont_logits_handler(req, ack, send_msg, frame_seq_ref):
                received_reqs.append(req)
                frame_seq_ref[0] += 1
                if len(received_reqs) == 1:
                    f1 = wc.encode_frame(
                        [
                            wc.FrameRow(
                                handle=req.handle,
                                seq=0,
                                tokens=[10, 11, 12],
                                cached_tokens=1,
                                row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_HAS_EXTRA,
                                extra=pb.output_pb2.RowExtra(
                                    prompt_info=pb.output_pb2.PromptInfo(
                                        expanded_prompt_tokens=[1, 2, 100],
                                    ),
                                    tensors=[
                                        pb.output_pb2.OutputTensor(
                                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                            token_range=pb.common_pb2.TokenRange(begin=0, end=3),
                                            ref=pb.common_pb2.TensorRef(
                                                dtype=pb.common_pb2.DTYPE_F32,
                                                shape=[3, 2],
                                                inline_bytes=leg1_logits
                                                + struct.pack("<2f", 99.0, 99.0),
                                            ),
                                        )
                                    ],
                                ),
                            )
                        ],
                        frame_seq=frame_seq_ref[0],
                        iter_first=1,
                        acks=[ack] if ack is not None else (),
                    )
                    await send_msg(pb.session_pb2.ServerMessage(frame=f1))
                    return
                f2 = wc.encode_frame(
                    [
                        wc.FrameRow(
                            handle=req.handle,
                            seq=0,
                            tokens=[50, 51],
                            cached_tokens=5,
                            finish=pb.common_pb2.FINISH_REASON_END_ID,
                            row_flags=(
                                wc.ROW_FLAG_FIRST_ROW
                                | wc.ROW_FLAG_SEQ_FINAL
                                | wc.ROW_FLAG_REQUEST_DONE
                                | wc.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=pb.output_pb2.RowExtra(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        token_range=pb.common_pb2.TokenRange(begin=0, end=2),
                                        ref=pb.common_pb2.TensorRef(
                                            dtype=pb.common_pb2.DTYPE_F32,
                                            shape=[2, 2],
                                            inline_bytes=leg2_logits,
                                        ),
                                    )
                                ],
                                final_info=pb.output_pb2.FinalInfo(
                                    usage=pb.output_pb2.Usage(
                                        prompt_tokens=6, completion_tokens=2, cached_tokens=5
                                    ),
                                    timing=pb.output_pb2.RequestTiming(
                                        host_accept_ns=1000,
                                        first_token_us=500,
                                        last_token_us=1000,
                                    ),
                                ),
                            ),
                        )
                    ],
                    frame_seq=frame_seq_ref[0],
                    iter_first=2,
                    acks=[ack] if ack is not None else (),
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=f2))

            srv.custom_request_handler = cont_logits_handler
            sp_logits = _SP(
                max_tokens=10,
                thinking_token_budget=2,
                _thinking_start_token_ids=[100],
                _thinking_end_token_ids=[101],
                return_generation_logits=True,
                return_context_logits=True,
                prompt_logprobs=1,
            )
            req_logits = client.generate_async(
                {"prompt_token_ids": [1, 2, 100]},
                sampling_params=sp_logits,
                streaming=True,
            )
            res = await req_logits.aresult()
            assert len(received_reqs) == 2
            assert not received_reqs[1].output.HasField("prompt_logprobs")
            assert received_reqs[1].output.tensors.context_logits is False
            assert res.outputs[0].token_ids == [10, 11, 101, 50, 51]
            # B5: cached_tokens must NOT be inflated by leg 2's re-prefilled continuation tokens!
            assert res.cached_tokens == 1
            assert res.metrics_dict[MetricNames.PROMPT_TOKENS] == 3
            assert res.metrics_dict[MetricNames.PROMPT_CACHE_CACHED_TOKENS] == 1

            gl = res.outputs[0].generation_logits
            assert gl is not None and tuple(gl.shape) == (4, 2)
            if isinstance(gl, TensorData):
                vals = list(struct.unpack("<8f", gl.raw))
            else:
                vals = [float(x) for r in gl.tolist() for x in r]
            assert vals == pytest.approx([1.0, 2.0, 3.0, 4.0, 50.0, 60.0, 70.0, 80.0])
        finally:
            await client.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_thinking_budget_terminal_row_defers_shm_cleanup_across_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deferred SHM cleanup preserves leg-1 SHM until continuation leg 2 finishes."""
    import types

    class _DummyChannel:
        def stream_stream(self, *_a: object, **_kw: object) -> object:
            return lambda *_args, **_kwargs: None

        def unary_unary(self, *_a: object, **_kw: object) -> object:
            return lambda *_args, **_kwargs: None

        def unary_stream(self, *_a: object, **_kw: object) -> object:
            return lambda *_args, **_kwargs: None

        def stream_unary(self, *_a: object, **_kw: object) -> object:
            return lambda *_args, **_kwargs: None

    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        blob_client = BlobClient(None)
        session = SessionClient(
            _DummyChannel(),  # type: ignore[arg-type]
            endpoint="127.0.0.1:0",
            capabilities=CapabilityCache(pb.capabilities_pb2.Capabilities()),
            blob_client=blob_client,
        )
        session._connected = True
        session._state = types.SimpleNamespace(
            session_id=1,
            engine_dead=False,
            draining=False,
            limits=pb.session_pb2.SessionLimits(max_submit_bytes=1024 * 1024),
        )  # type: ignore[assignment]

        submitted_reqs: list[ProtoMessage] = []

        def _capture_submit(req: ProtoMessage, **_kw: object) -> RequestStream:
            submitted_reqs.append(req)
            stream = RequestStream(session, int(req.handle), int(req.phase))
            session._inflight[int(req.handle)] = stream
            return stream

        monkeypatch.setattr(session, "submit", _capture_submit)

        facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
        facade._session = session
        facade._blob_client = blob_client

        leg1_handle = session.allocate_handle()
        shm_loc = wc.write_shm_bytes(b"preprocessed-vision-tensor")
        shm_path = wc._shm_path_for_name(shm_loc.name)
        assert shm_path.exists()
        blob_client.register_owned_shm(shm_loc, handle=leg1_handle)

        spec = ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(101,))
        req1 = pb.request_pb2.Request(
            handle=leg1_handle,
            prompt_tokens=[1, 2, 100],
            stop=pb.request_pb2.StopParams(max_tokens=10),
            mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED),
        )
        mapped1 = MappedRequest(
            request=req1,
            stop_sequence_entries=[],
            tensor_keepalives=[shm_loc],
            thinking_budget_spec=spec,
        )
        leg1_stream = _capture_submit(req1)
        out = ServeEngineRequestOutput(
            facade=facade,
            request_id="tb-terminal-shm",
            prompt_token_ids=[1, 2, 100],
            sampling_params=_SP(max_tokens=10, thinking_token_budget=2),
            mapped=mapped1,
            stream=leg1_stream,
            streaming=True,
        )
        assert leg1_handle in session._deferred_shm_handles

        frame_leg1 = wc.encode_frame(
            [
                wc.FrameRow(
                    handle=leg1_handle,
                    seq=0,
                    tokens=[10, 11, 12],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=wc.ROW_FLAG_REQUEST_DONE,
                )
            ],
            frame_seq=1,
            iter_first=1,
        )
        await session._apply_frame(frame_leg1)
        assert shm_path.exists()

        await out.__anext__()
        assert len(submitted_reqs) == 2
        leg2_handle = int(submitted_reqs[1].handle)
        assert leg2_handle != leg1_handle
        assert shm_path.exists()
        assert blob_client._owned_shm_by_handle.get(leg2_handle) == [shm_loc]

        frame_leg2 = wc.encode_frame(
            [
                wc.FrameRow(
                    handle=leg2_handle,
                    seq=0,
                    tokens=[20],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=wc.ROW_FLAG_REQUEST_DONE,
                )
            ],
            frame_seq=2,
            iter_first=2,
        )
        await session._apply_frame(frame_leg2)
        await out.__anext__()
        assert out.finished is True
        assert not shm_path.exists()
        assert leg2_handle not in session._deferred_shm_handles

        # _fail_single_inflight forces SHM cleanup for a pinned thinking-budget handle.
        pinned_fail_h = session.allocate_handle()
        fail_shm = wc.write_shm_bytes(b"pinned-local-reject-shm")
        fail_shm_path = wc._shm_path_for_name(fail_shm.name)
        assert fail_shm_path.exists()
        blob_client.register_owned_shm(fail_shm, handle=pinned_fail_h)
        session.defer_handle_shm_cleanup(pinned_fail_h)
        fail_stream = RequestStream(session, pinned_fail_h, int(pb.common_pb2.PHASE_AGGREGATED))
        session._inflight[pinned_fail_h] = fail_stream
        session._fail_single_inflight(
            pinned_fail_h,
            fail_stream,
            int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT),
            "exceeds max_submit_bytes",
        )
        assert not fail_shm_path.exists()
        assert pinned_fail_h not in session._deferred_shm_handles

        # Intermediate cancel() error during continuation must clean up transferred leg-2 SHM.
        gap_leg1_h = session.allocate_handle()
        gap_shm = wc.write_shm_bytes(b"continuation-gap-shm")
        gap_shm_path = wc._shm_path_for_name(gap_shm.name)
        assert gap_shm_path.exists()
        blob_client.register_owned_shm(gap_shm, handle=gap_leg1_h)

        class _ExplodingCancelStream:
            handle = gap_leg1_h

            def cancel(self, reason: int = 0) -> None:
                raise RuntimeError("cancel failed mid-continuation")

        req_gap = pb.request_pb2.Request(
            handle=gap_leg1_h,
            prompt_tokens=[1, 2, 100],
            stop=pb.request_pb2.StopParams(max_tokens=10),
            mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED),
        )
        mapped_gap = MappedRequest(
            request=req_gap,
            stop_sequence_entries=[],
            tensor_keepalives=[gap_shm],
            thinking_budget_spec=spec,
        )
        out_gap = ServeEngineRequestOutput(
            facade=facade,
            request_id="tb-gap-cleanup",
            prompt_token_ids=[1, 2, 100],
            sampling_params=_SP(max_tokens=10, thinking_token_budget=2),
            mapped=mapped_gap,
            stream=_ExplodingCancelStream(),  # type: ignore[arg-type]
            streaming=True,
        )
        gap_row = DecodedRow(
            frame_seq=3,
            iter_first=3,
            iter_last=3,
            handle=gap_leg1_h,
            seq=0,
            tokens=[10, 11, 12],
            replace_from=wc.NO_REPLACE_FROM,
            all_token_ids=[10, 11, 12],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=0,
            stop_index=-1,
            cum_logprob=None,
            decoding_iter=1,
            cached_tokens=0,
        )
        assert out_gap._thinking_monitor is not None
        gap_trig = out_gap._thinking_monitor.check_step(gap_row.tokens)
        assert gap_trig is not None
        with pytest.raises(RuntimeError, match="cancel failed mid-continuation"):
            out_gap._apply_thinking_budget_continuation(gap_row, gap_trig)
        assert not gap_shm_path.exists()
        assert gap_leg1_h not in session._deferred_shm_handles
        assert out_gap._pinned_shm_handle == 0

    asyncio.run(_run())


def test_thinking_budget_media_preserves_mm_and_unexpanded_prompt_and_shm_transfer() -> None:
    """MEDIA continuation keeps mm + raw prompt; PREPROCESSED moves SHM; cap records metrics."""
    submitted_reqs: list[ProtoMessage] = []
    cancelled_handles: list[int] = []

    class _FakeStream:
        def __init__(self, handle: int) -> None:
            self.handle = handle

        def cancel(self, reason: int = 0) -> None:
            cancelled_handles.append(self.handle)

    class _FakeSession:
        def __init__(self) -> None:
            self._next_h = 100
            self.limits: ProtoMessage | None = None

        def allocate_handle(self) -> int:
            self._next_h += 1
            return self._next_h

        def submit(self, req: ProtoMessage, validate: bool = False) -> _FakeStream:
            submitted_reqs.append(req)
            return _FakeStream(int(req.handle))

    facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
    facade._session = _FakeSession()  # type: ignore[assignment]
    facade._blob_client = BlobClient(None)
    spec = ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(101,))

    def _make_row(
        handle: int,
        tokens: list[int],
        *,
        prompt_info: ProtoMessage | None = None,
        final_info: ProtoMessage | None = None,
    ) -> DecodedRow:
        return DecodedRow(
            frame_seq=1,
            iter_first=1,
            iter_last=1,
            handle=handle,
            seq=0,
            tokens=tokens,
            replace_from=wc.NO_REPLACE_FROM,
            all_token_ids=list(tokens),
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=0,
            stop_index=-1,
            cum_logprob=None,
            decoding_iter=1,
            cached_tokens=0,
            prompt_info=prompt_info,
            final_info=final_info,
        )

    # 1) MEDIA mode: leg-1 expanded prompt differs from raw prompt; leg-2 keeps mm and raw prompt.
    req_media = pb.request_pb2.Request(
        handle=11,
        prompt_tokens=[1, 2, 100],
        stop=pb.request_pb2.StopParams(max_tokens=10),
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    url="https://example.com/a.png",
                )
            ],
        ),
    )
    mapped_media = MappedRequest(
        request=req_media,
        stop_sequence_entries=[],
        tensor_keepalives=[],
        thinking_budget_spec=spec,
    )
    out_media = ServeEngineRequestOutput(
        facade=facade,
        request_id="tb-media",
        prompt_token_ids=[1, 2, 100],
        sampling_params=_SP(max_tokens=10, thinking_token_budget=2),
        mapped=mapped_media,
        stream=_FakeStream(11),  # type: ignore[arg-type]
        streaming=True,
    )
    row_media = _make_row(
        11,
        [10, 11, 12],
        prompt_info=pb.output_pb2.PromptInfo(expanded_prompt_tokens=[1, 99, 99, 2, 100]),
    )
    assert out_media._thinking_monitor is not None
    trig = out_media._thinking_monitor.check_step(row_media.tokens)
    assert trig is not None
    _emitted, _kept, continued = out_media._apply_thinking_budget_continuation(row_media, trig)
    assert continued is True
    assert len(submitted_reqs) == 1
    assert submitted_reqs[0].HasField("mm")
    assert submitted_reqs[0].mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
    assert len(submitted_reqs[0].mm.media) == 1
    assert submitted_reqs[0].mm.media[0].url == "https://example.com/a.png"
    assert list(submitted_reqs[0].prompt_tokens) == [1, 2, 100, 10, 11, 101]
    assert out_media.prompt_token_ids == [1, 99, 99, 2, 100]
    assert 11 in cancelled_handles

    # 2) PREPROCESSED mode: client-owned SHM transferred to cont_req.handle before leg-1 cancel.
    shm_loc = pb.common_pb2.ShmLocation(name="trtllm_se_fake", offset=0, size=16)
    facade._blob_client.register_owned_shm(shm_loc, handle=22)
    req_prep = pb.request_pb2.Request(
        handle=22,
        prompt_tokens=[1, 2, 100],
        stop=pb.request_pb2.StopParams(max_tokens=10),
        mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED),
    )
    mapped_prep = MappedRequest(
        request=req_prep,
        stop_sequence_entries=[],
        tensor_keepalives=[shm_loc],
        thinking_budget_spec=spec,
    )
    out_prep = ServeEngineRequestOutput(
        facade=facade,
        request_id="tb-prep",
        prompt_token_ids=[1, 2, 100],
        sampling_params=_SP(max_tokens=10, thinking_token_budget=2),
        mapped=mapped_prep,
        stream=_FakeStream(22),  # type: ignore[arg-type]
        streaming=True,
    )
    row_prep = _make_row(22, [10, 11, 12])
    assert out_prep._thinking_monitor is not None
    trig2 = out_prep._thinking_monitor.check_step(row_prep.tokens)
    assert trig2 is not None
    _e2, _k2, cont2 = out_prep._apply_thinking_budget_continuation(row_prep, trig2)
    assert cont2 is True
    new_h = int(submitted_reqs[-1].handle)
    assert new_h != 22
    assert submitted_reqs[-1].HasField("mm")
    assert submitted_reqs[-1].mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    assert 22 not in facade._blob_client._owned_shm_by_handle
    assert facade._blob_client._owned_shm_by_handle.get(new_h) == [shm_loc]
    assert 22 in cancelled_handles

    # 3) Exhausting max_tokens on a non-final row (final_info=None) still populates metrics_dict.
    req_cap = pb.request_pb2.Request(
        handle=33,
        prompt_tokens=[1, 2, 100],
        stop=pb.request_pb2.StopParams(max_tokens=3),
    )
    mapped_cap = MappedRequest(
        request=req_cap,
        stop_sequence_entries=[],
        tensor_keepalives=[],
        thinking_budget_spec=spec,
    )
    out_cap = ServeEngineRequestOutput(
        facade=facade,
        request_id="tb-cap",
        prompt_token_ids=[1, 2, 100],
        sampling_params=_SP(max_tokens=3, thinking_token_budget=2),
        mapped=mapped_cap,
        stream=_FakeStream(33),  # type: ignore[arg-type]
        streaming=True,
    )
    row_cap = _make_row(33, [10, 11, 12], final_info=None)
    assert out_cap._thinking_monitor is not None
    trig3 = out_cap._thinking_monitor.check_step(row_cap.tokens)
    assert trig3 is not None
    _e3, _k3, cont3 = out_cap._apply_thinking_budget_continuation(row_cap, trig3)
    assert cont3 is False
    assert out_cap.metrics_dict
    assert out_cap.candidate_metrics
    assert 33 in cancelled_handles


def test_p10_thinking_budget_parser_support_and_inspect_prefix_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Parser with supports_thinking_budget=False must be rejected by resolve_thinking_budget_spec.
    from tensorrt_llm.llmapi import reasoning_parser as rp_mod

    class _UnsupportedParser:
        supports_thinking_budget = False
        reasoning_start = "<think>"
        reasoning_end = "</think>"

    monkeypatch.setattr(
        rp_mod.ReasoningParserFactory,
        "create_reasoning_parser",
        staticmethod(lambda name, kwargs=None: _UnsupportedParser()),
    )
    with pytest.raises(ValueError, match="not supported"):
        resolve_thinking_budget_spec(
            _SP(thinking_token_budget=4),
            MockTokenizer(),
            reasoning_parser="fake_unsupported",
        )

    # 2) Multi-token start_seq / end_seq overlap: end_seq overlapping start_seq must NOT close
    #    the reasoning block before reasoning_start.
    # start_seq=(10, 20), end_seq=(20, 30): [10, 20] alone contains 20 at index 1 (< reasoning_start=2).
    spec_overlap = ThinkingBudgetSpec(budget=2, start_tokens=(10, 20), end_tokens=(20, 30))
    mon_ov = ThinkingBudgetMonitor(spec_overlap, prompt_token_ids=[1, 10, 20])
    # Single token 30 right after start_seq=(10, 20): full tokens=[1, 10, 20, 30] has end_seq=(20, 30)
    # starting at index 2 (inside start_seq!), NOT at reasoning_start=3 -> block is STILL open!
    assert mon_ov.check_step([30]) is None
    trig_ov = mon_ov.check_step([40])
    assert trig_ov is not None
    assert trig_ov.keep_generated_len == 2
    assert trig_ov.append_end_tokens == (20, 30)

    # 3) partial_end must be checked on tokens[reasoning_start:] only (not bleeding into start_seq).
    # prompt ends with start_seq=(10, 20); end_seq=(20, 30); budget=0 -> must NOT treat 20 from
    # start_seq as partial_end!
    spec_zero = ThinkingBudgetSpec(budget=0, start_tokens=(10, 20), end_tokens=(20, 30))
    mon_zero = ThinkingBudgetMonitor(spec_zero, prompt_token_ids=[1, 10, 20])
    trig_zero = mon_zero.check_step([99])
    assert trig_zero is not None
    assert trig_zero.keep_generated_len == 0
    assert trig_zero.append_end_tokens == (20, 30)

    # 4) 3+ token end_seq natural completion on small budget (budget=1, end_seq=(200, 201, 202)).
    spec_3tok = ThinkingBudgetSpec(budget=1, start_tokens=(100,), end_tokens=(200, 201, 202))
    mon_3nat = ThinkingBudgetMonitor(spec_3tok, prompt_token_ids=[1, 100])
    assert mon_3nat.check_step([200]) is None
    assert mon_3nat.check_step([201]) is None
    assert mon_3nat.check_step([202]) is None  # closed naturally!
    assert mon_3nat.check_step([50, 51, 52]) is None

    # 5) Multi-token step / overshoot cutoff deduplicates suffix-prefix overlap at cut_len.
    # start_seq=(100,), end_seq=(200, 201, 202), budget=3;
    # batch=[50, 51, 200, 999] -> reasoning_tokens[:3] == [50, 51, 200] overlaps end_seq by 1 ->
    # must cut at keep_generated_len=3 and append ONLY (201, 202), not duplicate 200!
    spec_dedup = ThinkingBudgetSpec(budget=3, start_tokens=(100,), end_tokens=(200, 201, 202))
    mon_dedup = ThinkingBudgetMonitor(spec_dedup, prompt_token_ids=[1, 100])
    trig_dedup = mon_dedup.check_step([50, 51, 200, 999])
    assert trig_dedup is not None
    assert trig_dedup.keep_generated_len == 3
    assert trig_dedup.append_end_tokens == (201, 202)
    assert trig_dedup.overshoot_tokens == 1
