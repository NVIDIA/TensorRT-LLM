# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import os
import pickle
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from enum import Enum, IntEnum
from io import BytesIO
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import NamedTuple, cast

import pytest
import torch
from google.protobuf.message import Message

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.ipc import RawServeEngineFrame
from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
from tensorrt_llm.executor.utils import (
    EngineDeadError,
    ErrorResponse,
    PostprocWorkerConfig,
    RequestError,
)
from tensorrt_llm.executor.zmq_wire import control
from tensorrt_llm.executor.zmq_wire.codec import (
    ZmqStepResponse,
    ZmqStepResult,
    decode_submit_batch,
    encode_generation_requests,
    encode_step_responses,
)
from tensorrt_llm.executor.zmq_wire.transport import (
    ChannelTag,
    StrictProtoWireError,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
from tensorrt_llm.llmapi.engine_client import zmq_wire
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool
from tensorrt_llm.llmapi.engine_client.proxy import (
    GenerationExecutorFrontendProxy,
    GenerationExecutorProxy,
)
from tensorrt_llm.llmapi.llm import BaseLLM, _WhisperSuppressTokensLogitsProcessor
from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor
from tensorrt_llm.sampling_params import LogitsProcessor, SamplingParams

pytestmark = pytest.mark.cpu_only


class _Frames:
    def __init__(self) -> None:
        self.hmac_key = os.urandom(32)
        self.frames: list[bytes] = []

    def send_raw(self, frame: bytes) -> None:
        self.frames.append(frame)

    def decode(self, worker: object = None) -> list[object]:
        return worker_decode_raw_frame(self.frames[-1], self.hmac_key, worker=worker, strict=True)


@pytest.fixture
def live_control() -> Iterator[tuple[BaseWorker, control.ZmqControlClient]]:
    worker = cast(
        BaseWorker,
        SimpleNamespace(
            llm_args=SimpleNamespace(model="test"),
            engine=SimpleNamespace(),
            max_seq_len=128,
            doing_shutdown=False,
            _fatal_error=None,
            _error_queue=Queue(),
            get_kv_cache_capacity=dict,
        ),
    )
    addr = f"inproc://strict-control-{uuid.uuid4()}"
    key = os.urandom(32)
    server = control.ZmqControlServer(worker, addr, key)
    server.start()
    client = control.ZmqControlClient(addr, key, timeout=2)
    try:
        client.submit(control.ControlMethod.HEALTH, pb.control_pb2.HealthRequest()).result(
            timeout=2
        )
        yield worker, client
    finally:
        client.close()
        server.close()


@pytest.fixture
def proxy() -> Iterator[GenerationExecutorProxy]:
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy.workers_started = False
    GenerationExecutor.__init__(proxy, is_llm_executor=True)
    proxy._serve_engine_wire_mode = "strict"
    proxy.rpc_client = None
    proxy._num_frontends = 1
    proxy._results = {}
    proxy._thinking_requests = {}
    proxy._thinking_lock = threading.Lock()
    proxy._engine_dead = False
    proxy._start_dispatch_threads = lambda: None
    frames = _Frames()
    proxy.request_queue = frames
    result_queue = Queue()
    proxy.result_queue = SimpleNamespace(queue=frames, put=result_queue.put, get=result_queue.get)
    try:
        yield proxy
    finally:
        proxy.shutdown()


@pytest.mark.parametrize("legacy", [False, True], ids=["whisper_defaults", "legacy_callback"])
def test_whisper_suppression_round_trip(legacy: bool) -> None:
    original = _WhisperSuppressTokensLogitsProcessor(
        suppress_token_ids=[3, 5], begin_suppress_token_ids=[7]
    )
    sp = SamplingParams(end_id=2, bad_token_ids=[4], logprobs=2, logprobs_mode="raw")
    if legacy:
        sp.logits_processor = original
    else:
        llm = cast(
            BaseLLM,
            SimpleNamespace(
                args=SimpleNamespace(backend="pytorch"),
                _hf_model_config=SimpleNamespace(model_type="whisper"),
                _generation_config=SimpleNamespace(
                    suppress_tokens=[3, 5], begin_suppress_tokens=[7]
                ),
            ),
        )
        BaseLLM._apply_whisper_token_suppression(llm, sp)
        BaseLLM._apply_whisper_token_suppression(llm, sp)
        assert isinstance(sp.logits_processor, _WhisperSuppressTokensLogitsProcessor)

    frames = _Frames()
    request = GenerationRequest([0, 1], sp, encoder_input_token_ids=[9]).set_id(11)
    assert zmq_wire.proxy_send_request(frames, request, mode="strict")
    _, _, payload = unpack_raw_frame(frames.frames[-1], frames.hmac_key)
    (decoded,) = decode_submit_batch(pb.session_pb2.ClientMessage.FromString(payload))
    assert decoded.logits_processors == []
    assert decoded.stop["bad_sequences"] == [[4]]
    assert decoded.stop["suppress_token_ids"] == [3, 5]
    assert decoded.stop["begin_suppress_token_ids"] == [7]
    (rebuilt,) = frames.decode()
    assert isinstance(rebuilt, GenerationRequest)
    assert rebuilt.sampling_params.logprobs_mode == "raw"
    assert rebuilt.sampling_params._get_bad_words() == [[4]]

    callbacks = BaseWorker._request_logits_processors(
        cast(BaseWorker, SimpleNamespace()), rebuilt.sampling_params
    )
    history = [[0, 1]]
    native_request = SimpleNamespace(py_request_id=11)
    for req_id, first_step in ((11, True), (11, False), (12, True)):
        native_request.py_request_id = req_id
        logits = torch.arange(10, dtype=torch.float32).unsqueeze(0)
        DecoderRunner._apply_logits_processors(native_request, callbacks, logits, 1, history, 0)
        # The decoder calls these callbacks before the sampler snapshots raw logits.
        raw_logprobs = logits.log_softmax(dim=-1)
        expected = torch.arange(10, dtype=torch.float32).unsqueeze(0)
        expected[..., [3, 5, 7] if first_step else [3, 5]] = float("-inf")
        torch.testing.assert_close(raw_logprobs, expected.log_softmax(dim=-1))
        assert torch.isfinite(raw_logprobs[0, 4])


class _V13SamplingParams(NamedTuple):
    end_id: int
    logits_processor: list[LogitsProcessor] | None


class _V13RequestUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("tensorrt_llm.sampling_params", "_restore_sampling_params"):
            return self._restore_v13_sampling_params
        if name == "_WhisperSuppressTokensLogitsProcessor":
            assert module == "tensorrt_llm.llmapi.llm"
        return super().find_class(module, name)

    @staticmethod
    def _restore_v13_sampling_params(state: tuple) -> _V13SamplingParams:
        assert len(state) == 61
        assert state[0:3] == (2, 2, 8)
        return _V13SamplingParams(end_id=state[0], logits_processor=state[11])


def test_v13_whisper_pickle_fallback_preserves_positional_layout(
    proxy: GenerationExecutorProxy,
) -> None:
    sp = SamplingParams(end_id=2, max_tokens=8)
    sp._begin_suppress_token_ids = (7,)
    assert len(sp.__reduce_ex__(4)[1][0]) == 61
    assert pickle.loads(pickle.dumps(sp))._begin_suppress_token_ids == (7,)

    proxy._serve_engine_wire_mode = "auto"
    proxy.peer_protocol_minor = 3
    legacy_messages: list[bytes] = []
    proxy._request_sender = SimpleNamespace(send=legacy_messages.append, close=lambda **_: False)
    request = GenerationRequest([1, 2], sp).set_id(14)
    proxy._send_request(request)
    assert not proxy.request_queue.frames
    (payload,) = legacy_messages
    rebuilt = _V13RequestUnpickler(BytesIO(payload)).load()
    assert rebuilt.id == 14
    assert rebuilt.sampling_params.end_id == 2
    assert sp._begin_suppress_token_ids == (7,) and sp.logits_processor is None
    (callback,) = rebuilt.sampling_params.logits_processor
    assert callback.__getstate__()["_prompt_len_by_req"] == {}
    logits = torch.zeros(1, 10)
    callback(14, logits, [[1, 2]], None, None)
    assert logits[0, 7] == float("-inf")


def test_suppression_ids_validated_before_enqueue() -> None:
    frames = _Frames()
    reqs = []
    for handle, token in ((15, -1), (16, 10), (17, 9)):
        sp = SamplingParams(end_id=2)
        sp._begin_suppress_token_ids = (token,)
        reqs.append(GenerationRequest([1, 2], sp).set_id(handle))
    message = encode_generation_requests(reqs, strict=True)
    frames.send_raw(
        pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, message.SerializeToString(), frames.hmac_key)
    )
    lower, upper, good = frames.decode(SimpleNamespace(engine=SimpleNamespace(_num_embeddings=10)))
    for error, req, token in zip((lower, upper), reqs, (-1, 10)):
        assert isinstance(error, ErrorResponse)
        assert error.client_id == req.id
        assert f"begin_suppress_token_ids contains invalid token ID {token}" in error.error_msg
    assert isinstance(good, GenerationRequest) and good.id == 17


def test_v13_default_batched_request_decodes_on_v14_worker() -> None:
    frames = _Frames()
    request = GenerationRequest([1, 2], SamplingParams(end_id=2)).set_id(18)
    message = encode_generation_requests([request], strict=True)
    message.submit_batch.requests[0].logits_processors.append("default_batched")
    frames.send_raw(
        pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, message.SerializeToString(), frames.hmac_key)
    )
    (rebuilt,) = frames.decode()
    assert isinstance(rebuilt, GenerationRequest)
    assert rebuilt.sampling_params.apply_batched_logits_processor
    assert rebuilt.sampling_params.logits_processor is None


@pytest.mark.parametrize("begin_only", [True, False])
def test_whisper_suppression_requires_peer_v14(begin_only: bool) -> None:
    frames = _Frames()
    sampling = SamplingParams()
    if begin_only:
        sampling._begin_suppress_token_ids = (7,)
    else:
        sampling.logits_processor = _WhisperSuppressTokensLogitsProcessor(
            suppress_token_ids=(7,), begin_suppress_token_ids=()
        )
    request = GenerationRequest([1, 2], sampling).set_id(41)
    with pytest.raises(StrictProtoWireError, match="require protocol v1.4"):
        zmq_wire.proxy_send_request(frames, request, mode="strict", peer_protocol_minor=3)
    assert not frames.frames


def test_one_model_speculation_accepts_client_budget_but_rejects_whisper_callbacks() -> None:
    llm = cast(
        BaseLLM,
        SimpleNamespace(
            args=SimpleNamespace(
                speculative_config=SimpleNamespace(
                    spec_dec_mode=SimpleNamespace(
                        use_one_engine=lambda: True,
                        is_sa=lambda: False,
                        is_eagle3_one_model=lambda: False,
                    )
                )
            ),
            _executor=SimpleNamespace(_serve_engine_wire_mode="strict"),
        ),
    )
    budget = ThinkingBudgetLogitsProcessor(1, [28], [30, 31])
    sampling = SamplingParams(logits_processor=budget)
    BaseLLM._check_one_model_speculative_sampling(llm, sampling)
    assert sampling.logits_processor is budget

    best_of_sampling = SamplingParams(n=1, best_of=3, top_k=8, logits_processor=budget)
    BaseLLM._check_one_model_speculative_sampling(llm, best_of_sampling)
    assert best_of_sampling.logprobs is None and not best_of_sampling.logprobs_simple_format

    unsupported_llm = cast(
        BaseLLM,
        SimpleNamespace(
            args=SimpleNamespace(
                speculative_config=SimpleNamespace(
                    use_dynamic_tree=True,
                    spec_dec_mode=SimpleNamespace(
                        use_one_engine=lambda: True,
                        is_sa=lambda: False,
                        is_eagle3_one_model=lambda: False,
                    ),
                )
            ),
            _executor=SimpleNamespace(_serve_engine_wire_mode="strict"),
        ),
    )
    with pytest.raises(RequestError, match="logprobs"):
        BaseLLM._check_one_model_speculative_sampling(unsupported_llm, best_of_sampling)

    sampling._begin_suppress_token_ids = (7,)
    with pytest.raises(RequestError, match="logits_processor"):
        BaseLLM._check_one_model_speculative_sampling(llm, sampling)

    sampling._begin_suppress_token_ids = ()
    sampling.logits_processor = [
        budget,
        _WhisperSuppressTokensLogitsProcessor(suppress_token_ids=(7,), begin_suppress_token_ids=()),
    ]
    with pytest.raises(RequestError, match="logits_processor"):
        BaseLLM._check_one_model_speculative_sampling(llm, sampling)


class _MetadataMode(Enum):
    READY = ("ready", b"\x00")


class _MetadataRank(IntEnum):
    WORKER = 1


def test_runtime_metadata_over_live_control(
    live_control: tuple[BaseWorker, control.ZmqControlClient],
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, client = live_control
    rows = {
        "get_openengine_discovery": {"model": "测试", "port": 42},
        "get_disaggregated_params": {"ctx_dp_rank": None, "ctx_info_endpoint": ["host:9000"]},
        "get_startup_metrics": {"py_executor": {"warmup": 1.5}, "model_loader": {}},
        "get_engine_config": {
            "dtype": "float16",
            "kv_cache_dtype": None,
            "native": [
                b"\xff\x00",
                Path("/models/测试"),
                _MetadataMode.READY,
                _MetadataRank.WORKER,
            ],
            "literal_tag": {"$trtllm_type": "bytes", "value": "literal"},
            "worker_enum": control.RuntimeMetadataEnum("worker_only", "Mode", "ACTIVE", b"\x01"),
        },
    }
    for method, row in rows.items():
        monkeypatch.setattr(worker, method, lambda value=row: value, raising=False)
    proxy._proto_control_client = client
    assert proxy.rpc_client is None
    for method, row in rows.items():
        assert getattr(proxy, method)() == row
    config = proxy.get_engine_config()
    assert config["native"][2] is _MetadataMode.READY
    assert config["native"][3] is _MetadataRank.WORKER
    assert (
        "GetRuntimeMetadata"
        in pb.control_pb2.DESCRIPTOR.services_by_name["ControlService"].methods_by_name
    )
    monkeypatch.setattr(worker, "get_startup_metrics", lambda: None)
    assert proxy.get_startup_metrics() is None
    assert proxy.get_engine_config() == rows["get_engine_config"]


def test_metadata_unsupported_falls_back_only_in_auto(
    live_control: tuple[BaseWorker, control.ZmqControlClient],
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, client = live_control
    proxy._proto_control_client = client
    dispatch = control.ZmqControlServer._dispatch

    def old_dispatch(
        server: control.ZmqControlServer, method: control.ControlMethod, request: Message
    ) -> Message:
        if method == control.ControlMethod.GET_RUNTIME_METADATA:
            raise NotImplementedError(f"Unknown ControlService method {method}")
        return dispatch(server, method, request)

    monkeypatch.setattr(control.ZmqControlServer, "_dispatch", old_dispatch)
    legacy = {"dtype": "float16"}
    proxy.rpc_client = SimpleNamespace(
        get_engine_config=lambda: SimpleNamespace(remote=lambda **kwargs: legacy)
    )
    try:
        assert proxy.get_engine_config() == {}
        proxy._serve_engine_wire_mode = "auto"
        assert proxy.get_engine_config() == legacy
    finally:
        proxy.rpc_client = None


def test_control_service_has_no_pickle_imports() -> None:
    tree = ast.parse(Path(control.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            roots.update(name.name.split(".")[0] for name in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots.isdisjoint({"pickle", "cloudpickle"})


def _step(
    proxy: GenerationExecutorProxy,
    request_id: int,
    tokens: list[int],
    finish: FinishReason = FinishReason.NOT_FINISHED,
    *,
    score: float | None = None,
    prompt_scores: list[float] | None = None,
    prompt_ids: list[int] | None = None,
) -> None:
    final = finish != FinishReason.NOT_FINISHED
    ids = list(prompt_ids) if prompt_ids is not None else [28, tokens[0]] if tokens else [1, 28]
    response = ZmqStepResponse(
        client_id=request_id,
        request_id=request_id,
        result=ZmqStepResult(
            output_token_ids=[tokens],
            is_final=final,
            is_request_done=final,
            finish_reasons=[finish],
            cum_log_probs=[score] if score is not None else None,
            log_probs=[[{t: Logprob(logprob=score, rank=1)} for t in tokens]]
            if score is not None
            else None,
            prompt_logprobs={
                "entries": [{t: Logprob(logprob=lp, rank=1)} for t, lp in zip(ids, prompt_scores)],
                "ids": ids,
                "start": 0,
            }
            if prompt_scores is not None
            else None,
        ),
    )
    message = encode_step_responses([response], frame_seq=1)
    raw = pack_raw_frame(
        ChannelTag.SERVER_MESSAGE, 0, message.SerializeToString(), proxy.request_queue.hmac_key
    )
    proxy.result_queue.put(RawServeEngineFrame(raw))
    assert proxy.dispatch_result_task()


@pytest.mark.parametrize("explicit_aggregate", [False, True])
def test_multi_sequence_thinking_budget_continues_independently(
    proxy: GenerationExecutorProxy,
    explicit_aggregate: bool,
) -> None:
    budget = ThinkingBudgetLogitsProcessor(1, [28], [30, 31])
    whisper = _WhisperSuppressTokensLogitsProcessor(
        suppress_token_ids=[7], begin_suppress_token_ids=[8]
    )
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            seed=41,
            max_tokens=5,
            logits_processor=[budget, whisper],
        ),
        disaggregated_params=(
            DisaggregatedParams(request_type="context_and_generation")
            if explicit_aggregate
            else None
        ),
    )
    result = proxy.submit(request)
    frames = proxy.request_queue
    key = frames.hmac_key
    first, second = [worker_decode_raw_frame(raw, key, strict=True)[0] for raw in frames.frames]
    assert first.id == request.id and first.id != second.id
    assert [candidate.sampling_params.seed for candidate in (first, second)] == [41, 42]
    assert all(
        candidate.streaming and candidate.sampling_params.n == 1 for candidate in (first, second)
    )

    _step(proxy, first.id, [10, 12])
    (cancel,) = frames.decode()
    assert isinstance(cancel, CancellingRequest) and cancel.id == first.id
    _step(proxy, second.id, [30, 31, 21], FinishReason.END_ID)
    _step(proxy, first.id, [], FinishReason.CANCELLED)
    (continuation,) = frames.decode()
    assert continuation.prompt_token_ids == [1, 28, 10, 30, 31]
    assert continuation.sampling_params.max_tokens == 2
    (callback,) = continuation.sampling_params.logits_processor
    assert callback.suppress_token_ids == (7,)
    assert callback.begin_suppress_token_ids == ()
    _step(proxy, continuation.id, [20], FinishReason.END_ID)

    assert [output.token_ids for output in result.result(timeout=2).outputs] == [
        [10, 30, 31, 20],
        [30, 31, 21],
    ]
    assert not proxy._results and not proxy._thinking_requests


def test_thinking_budget_best_of_ranks_without_returning_internal_logprobs(
    proxy: GenerationExecutorProxy,
) -> None:
    sp = SamplingParams(
        end_id=2,
        n=1,
        best_of=3,
        top_k=8,
        prompt_logprobs=0,
        logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
    )
    result = proxy.submit(GenerationRequest([1, 28], sp))
    frames = proxy.request_queue
    candidates = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    assert all(
        candidate.sampling_params.logprobs == 0
        and candidate.sampling_params.logprobs_simple_format
        and candidate.sampling_params.prompt_logprobs == 0
        for candidate in candidates
    )
    assert sp.logprobs is None and not sp.logprobs_simple_format

    for index, (score, tail_lp) in enumerate(((-3.0, -0.5), (-4.0, -0.625), (-1.0, -0.75))):
        _step(
            proxy,
            candidates[index].id,
            [20 + index],
            FinishReason.END_ID,
            score=score,
            prompt_scores=[-0.25, tail_lp],
            prompt_ids=[28, 20 + index],
        )
    (winner,) = result.result(timeout=2).outputs
    assert winner.token_ids == [22]
    assert winner.cumulative_logprob == -1.0
    assert winner.logprobs == []
    assert winner.prompt_logprobs == [
        {28: Logprob(logprob=-0.25, rank=1)},
        {22: Logprob(logprob=-0.75, rank=1)},
    ]


@pytest.mark.parametrize("with_pool", [False, True], ids=["direct", "postproc_pool"])
def test_thinking_budget_preserves_sequence_and_per_candidate_prompt_logprobs(
    proxy: GenerationExecutorProxy,
    with_pool: bool,
) -> None:
    with ExitStack() as cleanup:
        if with_pool:
            pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
            cleanup.callback(pool.shutdown)
            proxy._frontend_postproc_pool = pool
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                prompt_logprobs=0,
                prompt_logprobs_simple_format=True,
                logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
            ),
            streaming=True,
        )
        result = proxy.submit(request)
        frames = proxy.request_queue
        first, second = [
            worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
        ]
        assert first.sampling_params.prompt_logprobs == 0
        assert second.sampling_params.prompt_logprobs == 0
        assert first.sampling_params.prompt_logprobs_simple_format is True
        assert second.sampling_params.prompt_logprobs_simple_format is True

        _step(proxy, second.id, [30], prompt_scores=[-0.25, -0.75], prompt_ids=[28, 30])
        _step(
            proxy,
            first.id,
            [19],
            FinishReason.END_ID,
            prompt_scores=[-0.25, -0.5],
            prompt_ids=[28, 19],
        )
        _step(proxy, second.id, [31, 20], FinishReason.END_ID)
        outputs = result.result(timeout=2).outputs
        assert [(out.index, out.token_ids, out.finish_reason) for out in outputs] == [
            (0, [19], "stop"),
            (1, [30, 31, 20], "stop"),
        ]
        assert [out.prompt_logprobs for out in outputs] == [[-0.25, -0.5], [-0.25, -0.75]]
        assert not proxy._results and not proxy._thinking_requests


@pytest.mark.parametrize("sent_candidates", [0, 1])
def test_attached_pre_shutdown_interrupts_thinking_fanout(
    proxy: GenerationExecutorProxy,
    sent_candidates: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=3,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
    )
    frames = proxy.request_queue
    reached = threading.Event()
    resume = threading.Event()
    lock = threading.Lock()

    class PauseAfterSend:
        def __enter__(self) -> None:
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()
            if not reached.is_set() and proxy._results and len(frames.frames) == sent_candidates:
                reached.set()
                assert resume.wait(timeout=5)

    monkeypatch.setattr(proxy, "_thinking_lock", PauseAfterSend())
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(proxy.submit, request)
        try:
            assert reached.wait(timeout=5)
            GenerationExecutorFrontendProxy.pre_shutdown(proxy)
        finally:
            resume.set()
        with pytest.raises(EngineDeadError, match="shutting down"):
            future.result(timeout=5)

    messages = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    if sent_candidates:
        candidate, cancel = messages
        assert isinstance(candidate, GenerationRequest)
        assert isinstance(cancel, CancellingRequest) and cancel.id == candidate.id
    else:
        assert not messages
    assert not proxy._results and not proxy._thinking_requests


def test_rejected_thinking_budget_candidate_cancels_submitted_sibling(
    proxy: GenerationExecutorProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = proxy._send_request
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
    )

    def reject_second(candidate: object) -> bool:
        if isinstance(candidate, GenerationRequest) and candidate.id != request.id:
            return False
        return send(candidate)

    monkeypatch.setattr(proxy, "_send_request", reject_second)
    with pytest.raises(RuntimeError, match="rejected submission during shutdown"):
        proxy.submit(request)

    frames = proxy.request_queue
    first, cancel = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    assert isinstance(first, GenerationRequest) and first.id == request.id
    assert isinstance(cancel, CancellingRequest) and cancel.id == first.id
    assert not proxy._results and not proxy._thinking_requests


def test_abort_cancels_each_thinking_budget_candidate(proxy: GenerationExecutorProxy) -> None:
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
        streaming=True,
    )
    result = proxy.submit(request)
    frames = proxy.request_queue
    candidates = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    result.abort()
    cancels = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames[2:]
    ]
    assert all(isinstance(cancel, CancellingRequest) for cancel in cancels)
    assert [cancel.id for cancel in cancels] == [candidate.id for candidate in candidates]
    _step(proxy, candidates[0].id, [], FinishReason.CANCELLED)
    _step(proxy, candidates[1].id, [], FinishReason.CANCELLED)
    assert [output.finish_reason for output in result.result(timeout=2).outputs] == [
        "cancelled",
        "cancelled",
    ]
    assert not proxy._results and not proxy._thinking_requests


@pytest.mark.parametrize(
    ("sampling", "request_kwargs", "message"),
    [
        ({"use_beam_search": True}, {}, "does not support beam search"),
        ({"top_p_decay": 0.9}, {}, "cannot continue top_p_decay state"),
        ({}, {"encoder_input_token_ids": [1]}, "requires a text decoder-only request"),
        (
            {},
            {"disaggregated_params": DisaggregatedParams(request_type="context_only")},
            "cannot continue a context_only disaggregated request",
        ),
        (
            {},
            {"disaggregated_params": DisaggregatedParams(request_type="generation_only")},
            "cannot continue a generation_only disaggregated request",
        ),
    ],
)
def test_unsupported_thinking_budget_combinations(
    proxy: GenerationExecutorProxy,
    sampling: dict[str, object],
    request_kwargs: dict[str, object],
    message: str,
) -> None:
    sp = SamplingParams(
        end_id=2, logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]), **sampling
    )
    with pytest.raises(StrictProtoWireError, match=message):
        proxy.submit(GenerationRequest([1, 28], sp, **request_kwargs))
    assert not proxy.request_queue.frames
    assert not proxy._results and not proxy._thinking_requests


@pytest.mark.parametrize("with_pool", [False, True], ids=["direct", "postproc_pool"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["seq0_then_seq1", "seq1_then_seq0"])
def test_multiseq_prompt_logprobs_preserved_per_candidate_and_tracing_tracks_active_seq(
    proxy: GenerationExecutorProxy,
    with_pool: bool,
    order: tuple[int, int],
) -> None:
    with ExitStack() as cleanup:
        if with_pool:
            pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
            cleanup.callback(pool.shutdown)
            proxy._frontend_postproc_pool = pool
        request = GenerationRequest(
            [1, 28],
            SamplingParams(end_id=2, n=2, top_k=8, prompt_logprobs=0),
            streaming=False,
        )
        result = proxy.submit(request)
        traced_indices: list[int] = []
        result.do_tracing = lambda output, _perf: traced_indices.append(output.index)
        first_tokens = {0: 20, 1: 21}
        for step_pos, seq_idx in enumerate(order):
            is_final = step_pos == len(order) - 1
            first_tok = first_tokens[seq_idx]
            response = ZmqStepResponse(
                client_id=request.id,
                request_id=request.id,
                result=ZmqStepResult(
                    output_token_ids=[[first_tok]],
                    finish_reasons=[FinishReason.END_ID],
                    sequence_index=seq_idx,
                    is_final=is_final,
                    is_request_done=is_final,
                    prompt_logprobs={
                        "entries": [
                            {1: Logprob(logprob=-0.25, rank=1)},
                            {first_tok: Logprob(logprob=-0.5 - seq_idx, rank=1)},
                        ],
                        "ids": [1, first_tok],
                        "start": 0,
                    },
                ),
            )
            message = encode_step_responses([response], frame_seq=step_pos + 1)
            raw = pack_raw_frame(
                ChannelTag.SERVER_MESSAGE,
                0,
                message.SerializeToString(),
                proxy.request_queue.hmac_key,
            )
            proxy.result_queue.put(RawServeEngineFrame(raw))
            assert proxy.dispatch_result_task()
        outputs = result.result(timeout=2).outputs
        assert [list(out.prompt_logprobs[-1].keys()) for out in outputs] == [[20], [21]]
        assert traced_indices == [order[-1]]


def test_whisper_processor_bounds_tracked_request_ids() -> None:
    proc = _WhisperSuppressTokensLogitsProcessor(
        suppress_token_ids=(), begin_suppress_token_ids=(7,)
    )
    proc._MAX_TRACKED_REQUESTS = 3
    for req_id in range(5):
        logits = torch.zeros(1, 10)
        proc(req_id, logits, [[1, 2]], None, None)
        assert logits[0, 7] == float("-inf")
    assert len(proc._begin_fired) == 3
    assert set(proc._begin_fired) == {2, 3, 4}


@pytest.mark.parametrize(
    "payload",
    [
        b'{"bad": {"$trtllm_type": "bytes", "value": 123}}',
        b'{"bad": {"$trtllm_type": "bytes"}}',
        b'{"bad": {"$trtllm_type": "path", "value": 123}}',
        b'{"bad": {"$trtllm_type": "mapping", "value": [1]}}',
        b'{"bad": {"$trtllm_type": "mapping", "value": [[[], 1]]}}',
        b'{"bad": {"$trtllm_type": "tuple", "value": 123}}',
        b'{"bad": {"$trtllm_type": "enum", "module": "m", "qualname": "Q"}}',
    ],
)
def test_malformed_runtime_metadata_raises_value_error_and_returns_none(
    proxy: GenerationExecutorProxy,
    payload: bytes,
) -> None:
    with pytest.raises(ValueError):
        control.decode_runtime_metadata(payload)
    proxy._proto_control_client = SimpleNamespace(
        call=lambda *_a, **_kw: pb.control_pb2.GetRuntimeMetadataResponse(json=payload),
        close=lambda: None,
    )
    assert proxy.get_startup_metrics() is None
