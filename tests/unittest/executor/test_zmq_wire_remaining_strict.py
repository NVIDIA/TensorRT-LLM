# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import asyncio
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
from typing import Any, NamedTuple, cast

import pytest
import torch
from google.protobuf.message import Message

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.sampler import sampler as sampler_mod
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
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
    FrameFormatError,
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


def _frames(proxy: GenerationExecutorProxy) -> _Frames:
    assert isinstance(proxy.request_queue, _Frames)
    return proxy.request_queue


def _decode_generation_requests(frames: _Frames, start: int = 0) -> list[GenerationRequest]:
    decoded = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0]
        for raw in frames.frames[start:]
    ]
    assert all(isinstance(item, GenerationRequest) for item in decoded)
    return [item for item in decoded if isinstance(item, GenerationRequest)]


def _decode_last_generation_request(frames: _Frames) -> GenerationRequest:
    (item,) = frames.decode()
    assert isinstance(item, GenerationRequest)
    return item


def _decode_cancels(frames: _Frames, start: int = 0) -> list[CancellingRequest]:
    decoded = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0]
        for raw in frames.frames[start:]
    ]
    assert all(isinstance(item, CancellingRequest) for item in decoded)
    return [item for item in decoded if isinstance(item, CancellingRequest)]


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
def test_whisper_suppression_round_trip(legacy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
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
    runner = object.__new__(DecoderRunner)
    runner._mapping = cast(Any, SimpleNamespace(is_last_pp_rank=lambda: True))

    # Exercise the real TorchSampler._sample_batched raw-logprobs snapshot and
    # restore path on CPU without needing a GPU device.
    orig_tensor_to = torch.Tensor.to

    def _cpu_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args and (
            args[0] == "cuda" or (isinstance(args[0], torch.device) and args[0].type == "cuda")
        ):
            args = (torch.device("cpu"), *args[1:])
        if kwargs.get("device") == "cuda" or (
            isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda"
        ):
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(sampler_mod, "prefer_pinned", lambda: False)
    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)

    for req_id, first_step in ((11, True), (11, False), (12, True)):
        native_request = SimpleNamespace(
            py_request_id=req_id,
            py_seq_slot=0,
            is_dummy=False,
            py_return_log_probs=True,
            max_beam_num_tokens=len(history[0]),
            py_logits_post_processors=callbacks,
            py_beam_width=1,
            py_draft_tokens=None,
            py_verify_len=None,
            py_embedding_bias=None,
            py_bad_words=rebuilt.sampling_params._get_bad_words(),
            py_no_repeat_ngram_size=None,
            py_min_length=0,
            py_frequency_penalty=0.0,
            py_presence_penalty=0.0,
            py_repetition_penalty=1.0,
            is_last_context_chunk=True,
            get_tokens=lambda _beam, h=history[0]: list(h),
            get_beam_width_by_iter=lambda **_kw: 1,
            context_chunk_size=len(history[0]),
            py_return_context_logits=False,
        )
        outputs = {"logits": torch.arange(10, dtype=torch.float32).unsqueeze(0)}
        scheduled = SimpleNamespace(
            context_requests=[native_request] if first_step else [],
            generation_requests=[] if first_step else [native_request],
            num_context_requests=1 if first_step else 0,
            all_requests=lambda r=native_request: [r],
        )
        # 1. DecoderRunner executes logits post-processors in place during forward().
        DecoderRunner._execute_logit_post_processors(runner, cast(object, scheduled), outputs)

        # 2. TorchSampler._process_requests snapshots raw logits ahead of bad-word
        #    rewrites, samples from the banned logits, and restores raw_rows_cuda
        #    before handing logits_cuda to _log_probs._process_logprobs.
        captured_sampling_logits: list[torch.Tensor] = []
        captured_logprobs_logits: list[torch.Tensor] = []

        def _apply_ban_list(logits: torch.Tensor, bans: list[list[int]], **_kw: object) -> None:
            for row_idx, banned_ids in enumerate(bans):
                for tok in banned_ids:
                    logits[row_idx, tok] = float("-inf")

        def _sample_by_strategy(logits: torch.Tensor, *_args: object, **_kw: object) -> object:
            captured_sampling_logits.append(logits.clone())
            return SimpleNamespace()

        def _process_logprobs(_res: object, *, logits_cuda: torch.Tensor, **_kw: object) -> None:
            captured_logprobs_logits.append(logits_cuda.clone())

        sampler = object.__new__(TorchSampler)
        sampler.max_beam_width = 1
        sampler.max_num_sequences = 1
        sampler._current_sample_type = sampler_mod.SampleType.FULL
        sampler._stable_greedy_request_ids = []
        sampler._stable_greedy_seq_slots = []
        sampler.store = cast(Any, SimpleNamespace(beam_search_store=None))
        sampler._slot_params = cast(Any, SimpleNamespace(need_raw_logprobs=[True]))
        sampler._embedding_bias_cache = None
        sampler._penalty_handler = cast(Any, SimpleNamespace(apply=lambda *_a, **_kw: None))
        sampler._token_ban_handler = cast(
            Any,
            SimpleNamespace(
                generate_ban_list=lambda reqs, *_a, **_kw: [
                    [seq[0] for seq in r.py_bad_words] for r in reqs
                ],
                apply_ban_list=_apply_ban_list,
            ),
        )
        sampler._log_probs = cast(
            Any,
            SimpleNamespace(
                _return_log_probs=lambda _reqs: True,
                _prepare_log_probs=lambda _reqs: None,
                _process_logprobs=_process_logprobs,
            ),
        )
        sampler._select_generated_logits = cast(  # type: ignore[method-assign]
            Any,
            lambda _sched, raw, **_kw: (
                [native_request],
                SimpleNamespace(
                    req_offsets=torch.tensor([0], dtype=torch.int64),
                    req_num_generated_tokens=torch.tensor([1], dtype=torch.int64),
                    req_num_generated_tokens_output=torch.tensor([1], dtype=torch.int64),
                    req_num_steps=torch.tensor([1], dtype=torch.int64),
                    req_num_beams=torch.tensor([1], dtype=torch.int64),
                ),
                raw,
            ),
        )
        sampler._compute_stale_by_one = cast(Any, lambda _reqs: [False])  # type: ignore[method-assign]
        sampler._can_use_fast_greedy_path = cast(Any, lambda _reqs: False)  # type: ignore[method-assign]
        sampler._copy_to_host = cast(Any, lambda tensor: tensor)  # type: ignore[method-assign]
        sampler._sample_batched_by_strategy = cast(Any, _sample_by_strategy)  # type: ignore[method-assign]
        sampler._unbatch_sampling_results = cast(  # type: ignore[method-assign]
            Any, lambda _res, *, new_tokens_cuda, **_kw: new_tokens_cuda
        )

        new_tokens = torch.zeros((1, 1, 1), dtype=torch.int32)
        TorchSampler._process_requests(
            sampler,
            cast(Any, scheduled),
            outputs,
            new_tokens,
            [0, 1],
        )
        assert len(captured_sampling_logits) == 1
        assert len(captured_logprobs_logits) == 1
        # During sampling, both Whisper suppressions and bad_words (token 4) are banned.
        for tok in ([3, 5, 7] if first_step else [3, 5]) + [4]:
            assert captured_sampling_logits[0][0, tok] == float("-inf")
        # In raw logprobs, Whisper suppressions remain -inf while bad token 4 is restored.
        raw_logprobs = captured_logprobs_logits[0].log_softmax(dim=-1)
        expected = torch.arange(10, dtype=torch.float32).unsqueeze(0)
        expected[..., [3, 5, 7] if first_step else [3, 5]] = float("-inf")
        torch.testing.assert_close(raw_logprobs, expected.log_softmax(dim=-1))
        for tok in [3, 5, 7] if first_step else [3, 5]:
            assert raw_logprobs[0, tok] == float("-inf")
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
    assert not _frames(proxy).frames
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

    for disabled_budget in (-1, None, True):
        non_active_budget = ThinkingBudgetLogitsProcessor(1, [28], [30, 31])
        non_active_budget.thinking_token_budget = cast(Any, disabled_budget)
        non_active_best_of = SamplingParams(
            n=1, best_of=3, top_k=8, logits_processor=non_active_budget
        )
        BaseLLM._check_one_model_speculative_sampling(unsupported_llm, non_active_best_of)
        assert non_active_best_of.logprobs is None and not non_active_best_of.logprobs_simple_format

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
    disagg = {"ctx_info_endpoint": ["host:9000"]}
    legacy_rpc = SimpleNamespace(
        get_engine_config=lambda: SimpleNamespace(remote=lambda **kwargs: legacy),
        get_disaggregated_params=lambda: SimpleNamespace(remote=lambda **kwargs: disagg),
    )
    proxy.rpc_client = legacy_rpc
    try:
        assert proxy.get_engine_config() == {}
        proxy._serve_engine_wire_mode = "auto"
        assert proxy.get_engine_config() == legacy

        def raise_timeout(*_args: object, **_kwargs: object) -> object:
            raise TimeoutError("control lane timed out")

        timeout_client = cast(
            control.ZmqControlClient, SimpleNamespace(call=raise_timeout, close=lambda: None)
        )
        proxy._proto_control_client = timeout_client
        proxy._serve_engine_wire_mode = "strict"
        assert proxy.get_disaggregated_params() == {}
        proxy._serve_engine_wire_mode = "auto"
        assert proxy.get_disaggregated_params() == disagg
    finally:
        proxy.rpc_client = None
        proxy._proto_control_client = None

    rpc_reads = 0

    class _OneShotRpcProxy(GenerationExecutorProxy):
        @property
        def rpc_client(self) -> Any:  # type: ignore[override]
            nonlocal rpc_reads
            rpc_reads += 1
            return legacy_rpc if rpc_reads == 1 else None

    racy_proxy = _OneShotRpcProxy.__new__(_OneShotRpcProxy)
    racy_proxy._proto_control_client = timeout_client
    racy_proxy._serve_engine_wire_mode = "strict"
    assert racy_proxy.get_disaggregated_params() == {}
    assert rpc_reads == 0
    racy_proxy._serve_engine_wire_mode = "auto"
    assert racy_proxy.get_disaggregated_params() == disagg
    assert rpc_reads == 1
    assert racy_proxy.get_disaggregated_params() == {}
    assert rpc_reads == 2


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
    token_scores: list[float] | None = None,
    simple_log_probs: bool = False,
    prompt_scores: list[float] | None = None,
    prompt_ids: list[int] | None = None,
) -> None:
    final = finish != FinishReason.NOT_FINISHED
    ids = list(prompt_ids) if prompt_ids is not None else [28, tokens[0]] if tokens else [1, 28]
    if token_scores is not None:
        if simple_log_probs:
            step_log_probs: list[list[float | dict[int, Logprob]]] | None = [list(token_scores)]
        else:
            step_log_probs = [
                [{t: Logprob(logprob=lp, rank=1)} for t, lp in zip(tokens, token_scores)]
            ]
    elif score is not None:
        if simple_log_probs:
            step_log_probs = [[score for _ in tokens]]
        else:
            step_log_probs = [[{t: Logprob(logprob=score, rank=1)} for t in tokens]]
    else:
        step_log_probs = None
    response = ZmqStepResponse(
        client_id=request_id,
        request_id=request_id,
        result=ZmqStepResult(
            output_token_ids=[tokens],
            is_final=final,
            is_request_done=final,
            finish_reasons=[finish],
            cum_log_probs=[score] if score is not None else None,
            log_probs=step_log_probs,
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
        ChannelTag.SERVER_MESSAGE, 0, message.SerializeToString(), _frames(proxy).hmac_key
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
    frames = _frames(proxy)
    first, second = _decode_generation_requests(frames)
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
    continuation = _decode_last_generation_request(frames)
    assert continuation.prompt_token_ids == [1, 28, 10, 30, 31]
    assert continuation.sampling_params.max_tokens == 2
    assert isinstance(continuation.sampling_params.logits_processor, list)
    (callback,) = continuation.sampling_params.logits_processor
    assert isinstance(callback, _WhisperSuppressTokensLogitsProcessor)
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
    frames = _frames(proxy)
    candidates = _decode_generation_requests(frames)
    assert all(
        candidate.sampling_params.logprobs == 0
        and candidate.sampling_params.logprobs_simple_format
        and candidate.sampling_params.prompt_logprobs == 0
        for candidate in candidates
    )
    assert sp.logprobs is None and not sp.logprobs_simple_format

    # Candidate 0 hits thinking cutoff with cumulative score -5.0 including a
    # discarded token scored -4.0 (kept score -1.0); its continuation adds -1.0
    # (final score -2.0), beating siblings at -3.0 and -4.0.
    _step(
        proxy,
        candidates[0].id,
        [10, 12],
        score=-5.0,
        token_scores=[-1.0, -4.0],
        simple_log_probs=True,
        prompt_scores=[-0.25, -0.5],
        prompt_ids=[28, 10],
    )
    (cancel,) = frames.decode()
    assert isinstance(cancel, CancellingRequest) and cancel.id == candidates[0].id
    _step(proxy, candidates[0].id, [], FinishReason.CANCELLED)
    continuation = _decode_last_generation_request(frames)
    _step(
        proxy,
        continuation.id,
        [25],
        FinishReason.END_ID,
        score=-1.0,
        token_scores=[-1.0],
        simple_log_probs=True,
    )
    for index, (score, tail_lp) in ((1, (-3.0, -0.625)), (2, (-4.0, -0.75))):
        _step(
            proxy,
            candidates[index].id,
            [20 + index],
            FinishReason.END_ID,
            score=score,
            simple_log_probs=True,
            prompt_scores=[-0.25, tail_lp],
            prompt_ids=[28, 20 + index],
        )
    (winner,) = result.result(timeout=2).outputs
    assert winner.token_ids == [10, 30, 31, 25]
    assert winner.cumulative_logprob == -2.0
    assert winner.logprobs == []
    assert winner.prompt_logprobs == [
        {28: Logprob(logprob=-0.25, rank=1)},
        {10: Logprob(logprob=-0.5, rank=1)},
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
        frames = _frames(proxy)
        first, second = _decode_generation_requests(frames)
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
    frames = _frames(proxy)
    reached = threading.Event()
    resume = threading.Event()
    lock = threading.Lock()

    class PauseBeforeSend:
        def __enter__(self) -> None:
            if not reached.is_set() and proxy._results and len(frames.frames) == sent_candidates:
                reached.set()
                assert resume.wait(timeout=5)
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()

    orig_wait = proxy._wait_inflight_submits

    def wait_and_resume() -> None:
        resume.set()
        orig_wait()

    monkeypatch.setattr(proxy, "_thinking_lock", PauseBeforeSend())
    monkeypatch.setattr(proxy, "_wait_inflight_submits", wait_and_resume)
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


def test_terminal_thinking_dispatch_retires_atomically_before_pre_shutdown(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
        ),
    )
    proxy.submit(request)
    frames = _frames(proxy)
    first, second = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    assert isinstance(first, GenerationRequest) and isinstance(second, GenerationRequest)
    _step(proxy, first.id, [2], FinishReason.END_ID)

    lock = threading.Lock()
    paused = threading.Event()
    resume = threading.Event()

    class PauseAfterTerminalUnlock:
        def __enter__(self) -> None:
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            should_pause = not paused.is_set() and not proxy._thinking_requests
            lock.release()
            if should_pause:
                paused.set()
                assert resume.wait(timeout=5)

    monkeypatch.setattr(proxy, "_thinking_lock", PauseAfterTerminalUnlock())
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_step, proxy, second.id, [2], FinishReason.END_ID)
        try:
            assert paused.wait(timeout=5)
            # Both _thinking_requests and _results must already be cleared before
            # _thinking_lock is released, so pre_shutdown() sends no cancel.
            assert not proxy._results and not proxy._thinking_requests
            GenerationExecutorFrontendProxy.pre_shutdown(proxy)
        finally:
            resume.set()
        future.result(timeout=5)

    messages = [
        worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames
    ]
    assert [type(msg) for msg in messages] == [GenerationRequest, GenerationRequest]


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

    frames = _frames(proxy)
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
    frames = _frames(proxy)
    candidates = _decode_generation_requests(frames)
    result.abort()
    cancels = _decode_cancels(frames, start=2)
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
    assert not _frames(proxy).frames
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
                _frames(proxy).hmac_key,
            )
            proxy.result_queue.put(RawServeEngineFrame(raw))
            assert proxy.dispatch_result_task()
        outputs = result.result(timeout=2).outputs
        tail_entries: list[dict[int, float]] = []
        for out in outputs:
            assert out.prompt_logprobs is not None
            last_entry = out.prompt_logprobs[-1]
            assert isinstance(last_entry, dict)
            tail_entries.append({tok: lp.logprob for tok, lp in last_entry.items()})
        assert tail_entries == [{20: -0.5}, {21: -1.5}]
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
        b'{"bad": {"$trtllm_type": "unknown_future_tag", "value": 1}}',
        b'{"bad": {"$trtllm_type": null, "value": 1}}',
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


def test_get_startup_metrics_handles_closed_proto_control_client(
    proxy: GenerationExecutorProxy,
) -> None:
    def raise_closed(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("Control client is closed")

    def raise_request_error(*_args: object, **_kwargs: object) -> object:
        raise RequestError("failed precondition")

    def raise_frame_format_error(*_args: object, **_kwargs: object) -> object:
        raise FrameFormatError("bad control frame")

    def raise_os_error(*_args: object, **_kwargs: object) -> object:
        raise OSError("control transport broken")

    def raise_other(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("unexpected control failure")

    for err_fn in (raise_closed, raise_request_error, raise_frame_format_error, raise_os_error):
        proxy._proto_control_client = cast(
            control.ZmqControlClient, SimpleNamespace(call=err_fn, close=lambda: None)
        )
        assert proxy.get_startup_metrics() is None

    proxy._proto_control_client = cast(
        control.ZmqControlClient, SimpleNamespace(call=raise_other, close=lambda: None)
    )
    with pytest.raises(RuntimeError, match="unexpected control failure"):
        proxy.get_startup_metrics()

    # Verify _get_runtime_metadata captures _proto_control_client once so a
    # concurrent close clearing the attribute between the None check and call()
    # cannot raise AttributeError.
    reads = 0
    one_shot_client = SimpleNamespace(
        call=lambda *_a, **_kw: pb.control_pb2.GetRuntimeMetadataResponse(json=b'{"ok": 1}'),
        close=lambda: None,
    )

    class _OneShotClientProxy(GenerationExecutorProxy):
        @property
        def _proto_control_client(self) -> control.ZmqControlClient | None:  # type: ignore[override]
            nonlocal reads
            reads += 1
            return cast(control.ZmqControlClient, one_shot_client) if reads == 1 else None

        @_proto_control_client.setter
        def _proto_control_client(self, _value: control.ZmqControlClient | None) -> None:
            pass

    racy_proxy = _OneShotClientProxy.__new__(_OneShotClientProxy)
    racy_proxy._serve_engine_wire_mode = "strict"
    racy_proxy.rpc_client = None
    assert racy_proxy.get_startup_metrics() == {"ok": 1}
    assert reads == 1


def test_thinking_budget_subclass_rejected_in_strict_mode(
    proxy: GenerationExecutorProxy,
) -> None:
    class _CustomThinkingBudget(ThinkingBudgetLogitsProcessor):
        def __call__(
            self,
            req_id: int,
            logits: torch.Tensor,
            token_ids: list[list[int]],
            stream_ptr: int | None,
            client_id: int | None,
        ) -> None:
            logits[..., 0] = float("-inf")

    custom = _CustomThinkingBudget(1, [28], [30, 31])
    with pytest.raises(StrictProtoWireError):
        proxy.submit(
            GenerationRequest(
                [1, 28],
                SamplingParams(end_id=2, top_k=8, logits_processor=[custom]),
            )
        )
    assert not _frames(proxy).frames
    assert not proxy._results and not proxy._thinking_requests


class _SimpleTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, **_kwargs: object) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], **_kwargs: object) -> str:
        return "".join(chr(token) for token in ids)


def _pause_after_first_candidate_send(
    monkeypatch: pytest.MonkeyPatch,
    proxy: GenerationExecutorProxy,
    frames: _Frames,
) -> tuple[threading.Event, threading.Event]:
    reached = threading.Event()
    resume = threading.Event()
    lock = threading.Lock()

    class _PauseAfterFirstSend:
        def __enter__(self) -> None:
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()
            if not reached.is_set() and len(frames.frames) == 1:
                reached.set()
                assert resume.wait(timeout=10)

    monkeypatch.setattr(proxy, "_thinking_lock", _PauseAfterFirstSend())
    return reached, resume


def _track_retire(
    monkeypatch: pytest.MonkeyPatch,
    proxy: GenerationExecutorProxy,
) -> threading.Event:
    retired = threading.Event()
    orig_retire = proxy._retire_postprocessed_result

    def _wrapped(client_id: int, result: object) -> None:
        orig_retire(client_id, cast(Any, result))
        retired.set()

    monkeypatch.setattr(proxy, "_retire_postprocessed_result", _wrapped)
    return retired


def _decode_all_messages(frames: _Frames) -> list[object]:
    return [worker_decode_raw_frame(raw, frames.hmac_key, strict=True)[0] for raw in frames.frames]


@pytest.mark.parametrize("rollback_stage", ["in_hook", "after_hook"])
def test_thinking_budget_rollback_clears_postproc_pool_and_hook_state(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    rollback_stage: str,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.engine_client.postprocessor_hook import emit

    hook_entered = threading.Event()
    release_hook = threading.Event()
    if rollback_stage == "after_hook":
        release_hook.set()
    ended: list[tuple[int, str]] = []
    ended_event = threading.Event()

    class _TrackingHook:
        def __call__(self, chunk: object) -> object:
            hook_entered.set()
            assert release_hook.wait(timeout=5)
            return emit(getattr(chunk, "text_diff", ""))

        def on_request_end(self, request_id: int, reason: str) -> None:
            ended.append((request_id, reason))
            ended_event.set()

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    monkeypatch.setattr(postproc_worker, "load_post_processor_hook", lambda _: _TrackingHook())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(
            num_postprocess_workers=1,
            postprocess_tokenizer_dir="tokenizer",
            post_processor_hook="tracking",
        )
    )
    proxy._frontend_postproc_pool = pool
    try:
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=True,
        )
        frames = _frames(proxy)
        send = proxy._send_request
        reached, resume = _pause_after_first_candidate_send(monkeypatch, proxy, frames)
        post_chunk_delivered = threading.Event()
        if rollback_stage == "after_hook":
            orig_put = pool._put_output

            def _notify_put(result: object, output: object, *, front: bool = False) -> None:
                orig_put(cast(Any, result), cast(Any, output), front=front)
                post_chunk_delivered.set()

            monkeypatch.setattr(pool, "_put_output", _notify_put)

        def fail_second(candidate: object) -> bool:
            if isinstance(candidate, GenerationRequest) and candidate.id != request.id:
                return False
            return send(candidate)

        monkeypatch.setattr(proxy, "_send_request", fail_second)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(proxy.submit, request)
            try:
                assert reached.wait(timeout=5)
                _step(proxy, request.id, [65], FinishReason.NOT_FINISHED)
                assert hook_entered.wait(timeout=5)
                if rollback_stage == "after_hook":
                    assert post_chunk_delivered.wait(timeout=5)
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="rejected submission during shutdown"):
                future.result(timeout=5)
            release_hook.set()

        assert ended_event.wait(timeout=5)
        assert ended == [(request.id, "rollback")]
        assert not pool._pending
        assert not pool._shards[0].processor._records
        assert not proxy._results and not proxy._thinking_requests
        sent_messages = _decode_all_messages(frames)
        cancels = [m for m in sent_messages if isinstance(m, CancellingRequest)]
        assert [c.id for c in cancels] == [request.id]
    finally:
        release_hook.set()
        pool.shutdown()


@pytest.mark.parametrize(
    "race",
    ["before_second_check", "during_second_send_ok", "during_second_send_rejected"],
)
def test_thinking_budget_hook_terminate_during_fanout_preserves_filtered_result(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    race: str,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.engine_client.postprocessor_hook import terminate

    hook_started = threading.Event()
    allow_terminate = threading.Event()
    if race == "before_second_check":
        allow_terminate.set()

    class _TerminateHook:
        def __call__(self, _chunk: object) -> object:
            hook_started.set()
            assert allow_terminate.wait(timeout=5)
            return terminate("policy_violation")

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    monkeypatch.setattr(postproc_worker, "load_post_processor_hook", lambda _: _TerminateHook())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(
            num_postprocess_workers=1,
            postprocess_tokenizer_dir="tokenizer",
            post_processor_hook="terminate",
        )
    )
    proxy._frontend_postproc_pool = pool
    try:
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=True,
        )
        frames = _frames(proxy)
        reached, resume = _pause_after_first_candidate_send(monkeypatch, proxy, frames)
        retired = _track_retire(monkeypatch, proxy)
        send = proxy._send_request
        second_candidate_id: list[int] = []

        if race != "before_second_check":
            claimed_final = threading.Event()
            orig_abort = pool._abort_result_best_effort

            def _notify_abort(res_obj: object) -> None:
                claimed_final.set()
                orig_abort(cast(Any, res_obj))

            monkeypatch.setattr(pool, "_abort_result_best_effort", _notify_abort)

            def _race_second_send(candidate: object) -> bool:
                if isinstance(candidate, GenerationRequest) and candidate.id != request.id:
                    second_candidate_id.append(candidate.id)
                    result_obj = proxy._results[request.id]
                    # Let the shard claim terminal state AFTER claim_unavailable()
                    # returned True and BEFORE this send finishes.
                    allow_terminate.set()
                    assert claimed_final.wait(timeout=5)
                    assert pool.is_finished(result_obj)
                    if race == "during_second_send_rejected":
                        return False
                return send(candidate)

            monkeypatch.setattr(proxy, "_send_request", _race_second_send)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(proxy.submit, request)
            try:
                assert reached.wait(timeout=5)
                _step(proxy, request.id, [65], FinishReason.NOT_FINISHED)
                assert hook_started.wait(timeout=5)
                if race == "before_second_check":
                    assert retired.wait(timeout=5)
            finally:
                resume.set()
            result = future.result(timeout=5)

        assert retired.wait(timeout=5)
        output = result.result(timeout=2)
        assert output.outputs[0].finish_reason == "stop"
        assert output.outputs[0].stop_reason == "policy_violation"
        sent_messages = _decode_all_messages(frames)
        gen_requests = [m for m in sent_messages if isinstance(m, GenerationRequest)]
        cancels = [m for m in sent_messages if isinstance(m, CancellingRequest)]
        if race == "before_second_check":
            assert [req.id for req in gen_requests] == [request.id]
            assert [c.id for c in cancels] == [request.id]
        elif race == "during_second_send_ok":
            assert [req.id for req in gen_requests] == [request.id, second_candidate_id[0]]
            assert set(c.id for c in cancels) == {request.id, second_candidate_id[0]}
        else:
            assert [req.id for req in gen_requests] == [request.id]
            assert [c.id for c in cancels] == [request.id]
        assert not proxy._results and not proxy._thinking_requests
        assert not pool._pending and not pool._shards[0].processor._records
    finally:
        allow_terminate.set()
        pool.shutdown()


@pytest.mark.parametrize(
    "scenario",
    ["in_pending", "before_first_response", "during_second_send"],
)
def test_thinking_budget_postproc_shard_exit_stops_unsent_candidates(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    proxy._frontend_postproc_pool = pool
    try:
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=True,
        )
        frames = _frames(proxy)
        reached, resume = _pause_after_first_candidate_send(monkeypatch, proxy, frames)
        retired = _track_retire(monkeypatch, proxy)
        send = proxy._send_request
        second_candidate_id: list[int] = []

        def _kill_shard_0() -> None:
            shard = pool._shards[0]
            shard.queue.put(None)
            shard.thread.join(timeout=5)
            assert shard.dead and not shard.thread.is_alive()

        if scenario == "during_second_send":

            def _race_second_send(candidate: object) -> bool:
                if isinstance(candidate, GenerationRequest) and candidate.id != request.id:
                    second_candidate_id.append(candidate.id)
                    ok = send(candidate)
                    # Kill shard 0 AFTER claim_unavailable() returned True and
                    # BEFORE the second candidate's post-send availability check,
                    # with no response ever enqueued to _pending.
                    _kill_shard_0()
                    return ok
                return send(candidate)

            monkeypatch.setattr(proxy, "_send_request", _race_second_send)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(proxy.submit, request)
            try:
                assert reached.wait(timeout=5)
                if scenario == "in_pending":
                    _step(proxy, request.id, [65], FinishReason.NOT_FINISHED)
                    _kill_shard_0()
                    assert retired.wait(timeout=5)
                elif scenario == "before_first_response":
                    _kill_shard_0()
            finally:
                resume.set()
            result = future.result(timeout=5)

        assert retired.wait(timeout=5)
        with pytest.raises(EngineDeadError, match="shard 0 exited"):
            result.result(timeout=2)
        sent_messages = _decode_all_messages(frames)
        gen_requests = [m for m in sent_messages if isinstance(m, GenerationRequest)]
        cancels = [m for m in sent_messages if isinstance(m, CancellingRequest)]
        if scenario == "during_second_send":
            assert [req.id for req in gen_requests] == [request.id, second_candidate_id[0]]
            assert {c.id for c in cancels} == {request.id, second_candidate_id[0]}
        else:
            assert [req.id for req in gen_requests] == [request.id]
            assert [c.id for c in cancels] == [request.id]
        assert not proxy._results and not proxy._thinking_requests
        assert not pool._pending and not pool._shards[0].processor._records
    finally:
        pool.shutdown()


def test_submit_engine_death_after_registration_preserves_engine_dead_error(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FrontendPostprocPool(PostprocWorkerConfig(num_postprocess_workers=1))
    proxy._frontend_postproc_pool = pool
    try:
        request = GenerationRequest([1, 2], SamplingParams(end_id=2), streaming=True)
        orig_lock = proxy._get_admission_lock()
        died = False

        class _DieOnAdmissionExit:
            def locked(self) -> bool:
                return orig_lock.locked()

            def acquire(self, *args: object, **kwargs: object) -> bool:
                return orig_lock.acquire(*args, **kwargs)

            def release(self) -> None:
                orig_lock.release()

            def __enter__(self) -> None:
                orig_lock.acquire()

            def __exit__(self, *exc: object) -> None:
                nonlocal died
                orig_lock.release()
                if died or request.id not in proxy._results:
                    return
                died = True
                # Simulate engine death immediately after _results registration
                # while pool.fail() has already claimed the terminal state.
                result_obj = proxy._results[request.id]
                err = EngineDeadError(RuntimeError("worker crashed after registration"))
                proxy._fatal_error = err
                proxy._engine_dead = True
                pool.fail(result_obj, err, proxy._retire_postprocessed_result)

        die_lock = _DieOnAdmissionExit()
        monkeypatch.setattr(proxy, "_get_admission_lock", lambda: die_lock)
        with pytest.raises(EngineDeadError, match="worker crashed after registration"):
            proxy.submit(request)
        assert not proxy._results
    finally:
        pool.shutdown()


def test_duplicate_thinking_budget_processors_rejected_before_send(
    proxy: GenerationExecutorProxy,
) -> None:
    sp = SamplingParams(
        end_id=2,
        n=2,
        top_k=8,
        logits_processor=[
            ThinkingBudgetLogitsProcessor(1, [28], [30, 31]),
            ThinkingBudgetLogitsProcessor(3, [28], [30, 31]),
        ],
    )
    with pytest.raises(ValueError, match="At most one ThinkingBudgetLogitsProcessor"):
        proxy.submit(GenerationRequest([1, 28], sp))
    assert not _frames(proxy).frames
    assert not proxy._results and not proxy._thinking_requests


class _CancelOnRollbackHook:
    def __init__(self) -> None:
        self.ended: list[tuple[int, str]] = []

    def __call__(self, chunk: Any) -> object:
        from tensorrt_llm.llmapi.engine_client.postprocessor_hook import emit

        return emit(chunk.text)

    def on_request_end(self, request_id: int, reason: str) -> None:
        self.ended.append((request_id, reason))
        if reason == "rollback":
            raise asyncio.CancelledError("hook cancelled during rollback")


def test_postproc_hook_on_request_end_cancelled_error_keeps_shard_alive(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    hook = _CancelOnRollbackHook()
    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    monkeypatch.setattr(postproc_worker, "load_post_processor_hook", lambda _: hook)
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(
            num_postprocess_workers=1,
            postprocess_tokenizer_dir="tokenizer",
            post_processor_hook="cancel_on_rollback",
        )
    )
    proxy._frontend_postproc_pool = pool
    try:
        req1 = GenerationRequest([1, 2], SamplingParams(end_id=2), streaming=True)
        res1 = proxy.submit(req1)
        _step(proxy, req1.id, [65], FinishReason.NOT_FINISHED)
        res1._result_step(timeout=2)
        assert pool.discard(res1, proxy._retire_postprocessed_result)

        req2 = GenerationRequest([1, 2], SamplingParams(end_id=2), streaming=False)
        res2 = proxy.submit(req2)
        _step(proxy, req2.id, [66], FinishReason.END_ID)
        final_out = res2.result(timeout=2)
        assert final_out.outputs[0].token_ids == [66]
        assert not pool._shards[0].dead and pool._shards[0].thread.is_alive()
        assert hook.ended == [(req1.id, "rollback")]
    finally:
        pool.shutdown()


def test_thinking_budget_hook_terminate_before_pre_shutdown_preserves_filtered_result(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.engine_client.postprocessor_hook import terminate

    class _ImmediateTerminateHook:
        def __call__(self, _chunk: object) -> object:
            return terminate("policy_violation")

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    monkeypatch.setattr(
        postproc_worker, "load_post_processor_hook", lambda _: _ImmediateTerminateHook()
    )
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(
            num_postprocess_workers=1,
            postprocess_tokenizer_dir="tokenizer",
            post_processor_hook="terminate",
        )
    )
    proxy._frontend_postproc_pool = pool
    try:
        frames = _frames(proxy)
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=True,
        )
        reached, resume = _pause_after_first_candidate_send(monkeypatch, proxy, frames)
        retired = _track_retire(monkeypatch, proxy)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(proxy.submit, request)
            try:
                assert reached.wait(timeout=5)
                _step(proxy, request.id, [65], FinishReason.NOT_FINISHED)
                assert retired.wait(timeout=5)
                GenerationExecutorFrontendProxy.pre_shutdown(cast(Any, proxy))
            finally:
                resume.set()
            result = future.result(timeout=5)

        final_out = result.result(timeout=2)
        assert final_out.outputs[0].finish_reason == "stop"
        assert final_out.outputs[0].stop_reason == "policy_violation"
        sent_messages = _decode_all_messages(frames)
        gen_requests = [m for m in sent_messages if isinstance(m, GenerationRequest)]
        cancels = [m for m in sent_messages if isinstance(m, CancellingRequest)]
        assert [req.id for req in gen_requests] == [request.id]
        assert [c.id for c in cancels] == [request.id]
        assert not proxy._results and not proxy._thinking_requests
    finally:
        pool.shutdown()


@pytest.mark.parametrize("claim_result", [True, False])
def test_thinking_budget_submit_resolves_pool_claim_before_shutdown_rejection(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    claim_result: bool,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    proxy._frontend_postproc_pool = pool
    after_is_finished = threading.Event()
    resume_submit = threading.Event()
    claimed_in_pool = threading.Event()
    captured_result: list[Any] = []
    orig_is_finished = pool.is_finished
    orig_claim_final = pool._claim_final_locked
    is_finished_calls = 0

    def _paused_is_finished(res_obj: Any) -> bool:
        nonlocal is_finished_calls
        finished = orig_is_finished(res_obj)
        is_finished_calls += 1
        if is_finished_calls == 2 and not finished:
            captured_result.append(res_obj)
            after_is_finished.set()
            assert resume_submit.wait(timeout=5)
        return finished

    def _observed_claim_final(
        res_obj: Any,
        retire: Any,
        *,
        reason: str = "error",
        pending_output: Any = None,
        pending_front: bool = False,
    ) -> Any:
        claimed = orig_claim_final(
            res_obj,
            retire,
            reason=reason,
            pending_output=pending_output,
            pending_front=pending_front,
        )
        if claimed is not None and captured_result and res_obj is captured_result[0]:
            claimed_in_pool.set()
        return claimed

    monkeypatch.setattr(pool, "is_finished", _paused_is_finished)
    monkeypatch.setattr(pool, "_claim_final_locked", _observed_claim_final)
    try:
        frames = _frames(proxy)
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=False,
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            submit_future = executor.submit(proxy.submit, request)
            claim_future = None
            try:
                assert after_is_finished.wait(timeout=5)
                if claim_result:
                    claim_future = executor.submit(
                        pool.fail,
                        captured_result[0],
                        EngineDeadError(RuntimeError("pool claimed terminal")),
                        proxy._retire_postprocessed_result,
                    )
                    assert claimed_in_pool.wait(timeout=5)
                proxy.doing_shutdown = True
            finally:
                resume_submit.set()
            if claim_future is not None:
                claim_future.result(timeout=5)
            if claim_result:
                result = submit_future.result(timeout=5)
                with pytest.raises(EngineDeadError, match="pool claimed terminal"):
                    result.result(timeout=2)
            else:
                with pytest.raises(EngineDeadError, match="Frontend is shutting down"):
                    submit_future.result(timeout=5)

        sent_messages = _decode_all_messages(frames)
        gen_requests = [m for m in sent_messages if isinstance(m, GenerationRequest)]
        cancels = [m for m in sent_messages if isinstance(m, CancellingRequest)]
        assert [req.id for req in gen_requests] == [request.id]
        assert [c.id for c in cancels] == [request.id]
        assert not proxy._results and not proxy._thinking_requests
    finally:
        resume_submit.set()
        pool.shutdown()


def test_postproc_pool_retires_proxy_mappings_before_publishing_terminal_output(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    active_pool: list[FrontendPostprocPool] = [pool]
    proxy._frontend_postproc_pool = pool
    try:
        events: list[tuple[str, bool, bool]] = []
        tracked_wire_ids: list[int] = []
        orig_retire = proxy._retire_postprocessed_result
        orig_put = pool._put_output

        def _lock_free() -> bool:
            lock = active_pool[0]._lock
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()
            return acquired

        def _observed_retire(req_id: int, res_obj: object) -> None:
            events.append(("retire", _lock_free(), True))
            orig_retire(req_id, cast(Any, res_obj))

        def _observed_put(res_obj: Any, output: object, *, front: bool = False) -> None:
            ids_to_check = tuple(tracked_wire_ids) if tracked_wire_ids else (res_obj.request_id,)
            mapped_clean = (
                all(wid not in proxy._results for wid in ids_to_check)
                and res_obj.request_id not in proxy._thinking_requests
                and all(wid not in proxy._thinking_requests for wid in ids_to_check)
            )
            events.append(("put", _lock_free(), mapped_clean))
            orig_put(res_obj, output, front=front)

        monkeypatch.setattr(proxy, "_retire_postprocessed_result", _observed_retire)
        monkeypatch.setattr(pool, "_put_output", _observed_put)

        # Final _process() path.
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=False,
        )
        result = proxy.submit(request)
        _step(proxy, request.id, [65], FinishReason.END_ID)
        final_out = result.result(timeout=2)
        assert final_out.outputs[0].token_ids == [65]
        assert not proxy._results and not proxy._thinking_requests
        assert events == [("retire", True, True), ("put", True, True)]

        # Explicit fail() path with two fan-out candidates.
        events.clear()
        request2 = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=False,
        )
        result2 = proxy.submit(request2)
        wire_ids = list(proxy._thinking_requests[request2.id])
        assert len(wire_ids) == 2
        assert all(wid in proxy._results for wid in wire_ids)
        tracked_wire_ids[:] = wire_ids
        try:
            pool.fail(
                result2,
                EngineDeadError(RuntimeError("injected fail")),
                proxy._retire_postprocessed_result,
            )
        finally:
            tracked_wire_ids.clear()
        with pytest.raises(EngineDeadError, match="injected fail"):
            result2.result(timeout=2)
        assert not proxy._results and not proxy._thinking_requests
        assert events == [("retire", True, True), ("put", True, True)]

        # _on_shard_exit() path.
        events.clear()
        request3 = GenerationRequest([1, 28], SamplingParams(end_id=2), streaming=True)
        result3 = proxy.submit(request3)
        _step(proxy, request3.id, [65], FinishReason.NOT_FINISHED)
        result3._result_step(timeout=2)
        events.clear()
        pool._on_shard_exit(pool._shards[0])
        with pytest.raises(EngineDeadError, match="shard 0 exited"):
            result3.result(timeout=2)
        assert not proxy._results
        assert events == [("retire", True, True), ("put", True, True)]

        # claim_unavailable() path after shard exit.
        events.clear()
        request4 = GenerationRequest([1, 28], SamplingParams(end_id=2), streaming=False)
        result4 = proxy.submit(request4)
        available, finalize = pool.claim_unavailable(result4, proxy._retire_postprocessed_result)
        assert not available and finalize is not None
        assert events == []
        finalize()
        with pytest.raises(EngineDeadError, match="shard 0 exited"):
            result4.result(timeout=2)
        assert not proxy._results
        assert events == [("retire", True, True), ("put", True, True)]

        # shutdown() path for pending in-flight result.
        pool.shutdown()
        pool2 = FrontendPostprocPool(
            PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
        )
        active_pool[0] = pool2
        proxy._frontend_postproc_pool = pool2
        events.clear()
        orig_put2 = pool2._put_output

        def _observed_put2(res_obj: Any, output: object, *, front: bool = False) -> None:
            mapped_clean = (
                res_obj.request_id not in proxy._results
                and res_obj.request_id not in proxy._thinking_requests
            )
            events.append(("put", _lock_free(), mapped_clean))
            orig_put2(res_obj, output, front=front)

        monkeypatch.setattr(pool2, "_put_output", _observed_put2)
        request5 = GenerationRequest([1, 28], SamplingParams(end_id=2), streaming=True)
        result5 = proxy.submit(request5)
        _step(proxy, request5.id, [65], FinishReason.NOT_FINISHED)
        result5._result_step(timeout=2)
        events.clear()
        pool2.shutdown()
        with pytest.raises(EngineDeadError, match="Frontend postprocessing shut down"):
            result5.result(timeout=2)
        assert not proxy._results
        assert events == [("retire", True, True), ("put", True, True)]
    finally:
        pool.shutdown()
        if active_pool[0] is not pool:
            active_pool[0].shutdown()


def test_attached_shutdown_preserves_claimed_claim_unavailable_error(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    proxy._frontend_postproc_pool = pool
    proxy.rpc_client = None
    proxy._worker_process_monitor = None
    monkeypatch.setattr(
        proxy, "_close_request_sender", lambda *, deadline_override=None, **kw: None
    )
    monkeypatch.setattr(proxy, "_abandon_request_queue_if_sender_alive", lambda: False)
    monkeypatch.setattr(proxy, "_reset_proxy_wire_state", lambda **kw: None)
    try:
        request = GenerationRequest([1, 28], SamplingParams(end_id=2), streaming=False)
        result = proxy.submit(request)
        pool._on_shard_exit(pool._shards[0])

        with proxy._thinking_lock:
            available, finalize = pool.claim_unavailable(result, proxy._retire_postprocessed_result)
        assert not available and finalize is not None

        # Simulate attached frontend shutdown completing BEFORE the submit
        # thread invokes its deferred finalize callback.
        GenerationExecutorFrontendProxy.shutdown(cast(Any, proxy))
        finalize()

        queued_items: list[object] = []
        while not result.queue.empty():
            queued_items.append(result.queue.get_nowait())
        assert len(queued_items) == 1
        assert isinstance(queued_items[0], EngineDeadError)
        assert "shard 0 exited" in str(queued_items[0])
        assert not proxy._results and not proxy._thinking_requests
    finally:
        pool.shutdown()


def test_attached_shutdown_late_dispatch_cannot_bypass_postproc_pool(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    proxy._frontend_postproc_pool = pool
    proxy.rpc_client = None
    proxy._worker_process_monitor = None
    monkeypatch.setattr(
        proxy, "_close_request_sender", lambda *, deadline_override=None, **kw: None
    )
    monkeypatch.setattr(proxy, "_abandon_request_queue_if_sender_alive", lambda: False)
    monkeypatch.setattr(proxy, "_reset_proxy_wire_state", lambda **kw: None)
    admin_close_entered = threading.Event()
    resume_admin_close = threading.Event()

    class _PauseAdminClient:
        def close(self) -> None:
            admin_close_entered.set()
            assert resume_admin_close.wait(timeout=5)

    proxy._proto_admin_client = cast(Any, _PauseAdminClient())
    try:
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=False,
        )
        result = proxy.submit(request)
        pool._on_shard_exit(pool._shards[0])

        with proxy._thinking_lock:
            available, finalize = pool.claim_unavailable(result, proxy._retire_postprocessed_result)
        assert not available and finalize is not None

        with ThreadPoolExecutor(max_workers=1) as executor:
            shutdown_future = executor.submit(
                GenerationExecutorFrontendProxy.shutdown, cast(Any, proxy)
            )
            assert admin_close_entered.wait(timeout=5)
            try:
                assert proxy._frontend_postproc_pool is None
                assert request.id not in proxy._results
                # Inject a late final engine response while attached shutdown is
                # mid-teardown after detaching the pool; dispatch must drop it.
                _step(proxy, request.id, [65], FinishReason.END_ID)
            finally:
                resume_admin_close.set()
            shutdown_future.result(timeout=5)

        finalize()

        queued_items: list[object] = []
        while not result.queue.empty():
            queued_items.append(result.queue.get_nowait())
        assert len(queued_items) == 1
        assert isinstance(queued_items[0], EngineDeadError)
        assert "shard 0 exited" in str(queued_items[0])
        assert not proxy._results and not proxy._thinking_requests
    finally:
        pool.shutdown()


@pytest.mark.parametrize("path", ["dispatch_exit", "mark_engine_dead"])
def test_shutdown_and_death_sweeps_preserve_claimed_unavailable_error(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    proxy._frontend_postproc_pool = pool
    monkeypatch.setattr(proxy, "_cleanup_proxy_pending_shm", lambda: None)
    try:
        request = GenerationRequest(
            [1, 28],
            SamplingParams(
                end_id=2,
                n=2,
                top_k=8,
                logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
            ),
            streaming=False,
        )
        result = proxy.submit(request)
        pool._on_shard_exit(pool._shards[0])

        with proxy._thinking_lock:
            available, finalize = pool.claim_unavailable(result, proxy._retire_postprocessed_result)
        assert not available and finalize is not None

        if path == "dispatch_exit":
            proxy.doing_shutdown = True
            proxy._on_dispatch_thread_exit()
            proxy._close_frontend_services()
        else:
            detached = False
            orig_fail_results_once = proxy._fail_results_once

            def _detach_pool_after_snapshot(*args: Any, **kwargs: Any) -> int:
                nonlocal detached
                if not detached:
                    detached = True
                    proxy._close_frontend_services()
                return orig_fail_results_once(*args, **kwargs)

            monkeypatch.setattr(proxy, "_fail_results_once", _detach_pool_after_snapshot)
            proxy._mark_engine_dead(RuntimeError("worker death"))
            assert detached
            assert proxy._frontend_postproc_pool is None

        finalize()

        queued_items: list[object] = []
        while not result.queue.empty():
            queued_items.append(result.queue.get_nowait())
        assert len(queued_items) == 1
        assert isinstance(queued_items[0], EngineDeadError)
        assert "shard 0 exited" in str(queued_items[0])
        assert not proxy._results and not proxy._thinking_requests
    finally:
        pool.shutdown()


@pytest.mark.parametrize("wrap_request_output", [False, True])
def test_wait_first_completed_waits_for_terminal_output_after_retire(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    wrap_request_output: bool,
) -> None:
    from tensorrt_llm.llmapi.engine_client import postproc_worker
    from tensorrt_llm.llmapi.llm import RequestOutput

    monkeypatch.setattr(postproc_worker, "load_hf_tokenizer", lambda _: _SimpleTokenizer())
    pool = FrontendPostprocPool(
        PostprocWorkerConfig(num_postprocess_workers=1, postprocess_tokenizer_dir="tokenizer")
    )
    proxy._frontend_postproc_pool = pool
    retire_done = threading.Event()
    allow_put = threading.Event()
    put_done = threading.Event()
    orig_retire = proxy._retire_postprocessed_result
    orig_put = pool._put_output

    def _paused_retire(req_id: int, res_obj: Any) -> None:
        orig_retire(req_id, res_obj)
        retire_done.set()

    def _paused_put(res_obj: Any, output: object, *, front: bool = False) -> None:
        assert allow_put.wait(timeout=5)
        orig_put(res_obj, output, front=front)
        put_done.set()

    monkeypatch.setattr(proxy, "_retire_postprocessed_result", _paused_retire)
    monkeypatch.setattr(pool, "_put_output", _paused_put)
    try:
        request = GenerationRequest([1, 28], SamplingParams(end_id=2), streaming=False)
        result = proxy.submit(request)
        assert result._postproc_terminal_published is not None
        unpublished_checks = 0
        returned_early = threading.Event()
        waiter_retried_or_returned = threading.Event()

        class _ObservedEvent(threading.Event):
            def is_set(self) -> bool:
                nonlocal unpublished_checks
                ready = super().is_set()
                if not ready and request.id not in proxy._results:
                    unpublished_checks += 1
                    if unpublished_checks >= 2:
                        waiter_retried_or_returned.set()
                return ready

        observed_event = _ObservedEvent()
        result._postproc_terminal_published = observed_event
        waited = RequestOutput._from_generation_result(result) if wrap_request_output else result

        def _wait_one() -> Any:
            item = next(proxy.wait_first_completed([waited]))
            if not put_done.is_set():
                returned_early.set()
                waiter_retried_or_returned.set()
            return item

        with ThreadPoolExecutor(max_workers=1) as executor:
            wait_future = executor.submit(_wait_one)
            try:
                _step(proxy, request.id, [65], FinishReason.END_ID)
                assert retire_done.wait(timeout=5)
                assert request.id not in proxy._results
                # Wait until wait_first_completed() re-checks the unset event
                # after retirement (or returns early).
                assert waiter_retried_or_returned.wait(timeout=5)
                assert not returned_early.is_set()
                assert unpublished_checks >= 2
                allow_put.set()
                completed = wait_future.result(timeout=5)
                assert not returned_early.is_set()
                assert completed is waited
                assert completed.result(timeout=0.5).outputs[0].token_ids == [65]
            finally:
                allow_put.set()
                proxy._results.pop(request.id, None)
                observed_event.set()
    finally:
        allow_put.set()
        pool.shutdown()


@pytest.mark.parametrize("wrap_request_output", [False, True])
def test_wait_first_completed_waits_for_all_fanout_candidates_without_postproc_pool(
    proxy: GenerationExecutorProxy,
    wrap_request_output: bool,
) -> None:
    from tensorrt_llm.llmapi.llm import RequestOutput

    assert proxy._frontend_postproc_pool is None
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
        ),
        streaming=False,
    )
    result = proxy.submit(request)
    wire_ids = list(proxy._thinking_requests[request.id])
    assert len(wire_ids) == 2
    cand0_id, cand1_id = wire_ids
    assert cand0_id == request.id
    assert result._postproc_terminal_published is not None

    unpublished_checks = 0
    returned_early = threading.Event()
    waiter_retried_or_returned = threading.Event()
    cand1_finished = threading.Event()

    class _ObservedEvent(threading.Event):
        def is_set(self) -> bool:
            nonlocal unpublished_checks
            ready = super().is_set()
            if not ready and cand0_id not in proxy._results:
                unpublished_checks += 1
                if unpublished_checks >= 2:
                    waiter_retried_or_returned.set()
            return ready

        def set(self) -> None:
            if cand1_id not in proxy._results:
                cand1_finished.set()
            super().set()

    observed_event = _ObservedEvent()
    result._postproc_terminal_published = observed_event
    waited = RequestOutput._from_generation_result(result) if wrap_request_output else result

    def _wait_one() -> Any:
        item = next(proxy.wait_first_completed([waited]))
        if not cand1_finished.is_set():
            returned_early.set()
            waiter_retried_or_returned.set()
        return item

    with ThreadPoolExecutor(max_workers=1) as executor:
        wait_future = executor.submit(_wait_one)
        try:
            _step(proxy, cand0_id, [65], FinishReason.END_ID)
            assert cand0_id not in proxy._results
            assert cand1_id in proxy._results
            assert waiter_retried_or_returned.wait(timeout=5)
            assert not returned_early.is_set()
            assert unpublished_checks >= 2
            assert not cand1_finished.is_set()
            _step(proxy, cand1_id, [66], FinishReason.END_ID)
            completed = wait_future.result(timeout=5)
            assert cand1_finished.is_set()
            assert not returned_early.is_set()
            assert completed is waited
            final_out = completed.result(timeout=0.5)
            assert [out.token_ids for out in final_out.outputs] == [[65], [66]]
            assert not proxy._results and not proxy._thinking_requests
        finally:
            proxy._results.pop(cand0_id, None)
            proxy._results.pop(cand1_id, None)
            threading.Event.set(observed_event)


@pytest.mark.parametrize("finish_first_candidate", [False, True])
def test_wait_first_completed_unblocks_direct_fanout_on_worker_death(
    proxy: GenerationExecutorProxy,
    finish_first_candidate: bool,
) -> None:
    assert proxy._frontend_postproc_pool is None
    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
        ),
        streaming=False,
    )
    result = proxy.submit(request)
    assert len(proxy._results) == 2
    if finish_first_candidate:
        cand0_id, cand1_id = list(proxy._thinking_requests[request.id])
        assert cand0_id == request.id
        _step(proxy, cand0_id, [65], FinishReason.END_ID)
        assert cand0_id not in proxy._results and cand1_id in proxy._results
        assert request.id in proxy._thinking_requests

    with ThreadPoolExecutor(max_workers=1) as executor:
        wait_future = executor.submit(lambda: next(proxy.wait_first_completed([result])))
        try:
            proxy._mark_engine_dead(RuntimeError("worker died"))
            completed = wait_future.result(timeout=5)
            assert completed is result
            with pytest.raises(EngineDeadError, match="worker died"):
                completed.result(timeout=0.5)
            assert not proxy._results and not proxy._thinking_requests
        finally:
            proxy._results.clear()
            if result._postproc_terminal_published is not None:
                result._postproc_terminal_published.set()


def test_finish_pending_requests_fails_direct_fanout_once(
    proxy: GenerationExecutorProxy,
) -> None:
    assert proxy._frontend_postproc_pool is None
    sampling = SamplingParams(
        end_id=2,
        n=2,
        top_k=8,
        logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
    )
    req1 = GenerationRequest([1, 28], sampling, streaming=False)
    res1 = proxy.submit(req1)
    assert len(proxy._results) == 2
    assert req1.id in proxy._thinking_requests

    proxy._finish_pending_requests()

    assert not proxy._results and not proxy._thinking_requests
    err1 = res1.queue.get_nowait()
    assert isinstance(err1, ErrorResponse)
    assert err1.client_id == req1.id and err1.request_id == req1.id
    assert res1.queue.empty()
    assert res1._postproc_terminal_published is not None
    assert res1._postproc_terminal_published.is_set()

    # Candidate 0 finishes first; shutdown must still report the public ID once.
    req2 = GenerationRequest([1, 28], sampling, streaming=False)
    res2 = proxy.submit(req2)
    cand0_id, cand1_id = list(proxy._thinking_requests[req2.id])
    _step(proxy, cand0_id, [65], FinishReason.END_ID)
    assert cand0_id not in proxy._results and cand1_id in proxy._results
    res2.queue.get_nowait()

    proxy._finish_pending_requests()

    assert not proxy._results and not proxy._thinking_requests
    err2 = res2.queue.get_nowait()
    assert isinstance(err2, ErrorResponse)
    assert err2.client_id == req2.id and err2.request_id == req2.id
    assert res2.queue.empty()


def test_attached_shutdown_drains_results_without_thinking_lock(
    proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert proxy._frontend_postproc_pool is None
    proxy.rpc_client = None
    proxy._worker_process_monitor = None
    monkeypatch.setattr(
        proxy, "_close_request_sender", lambda *, deadline_override=None, **kw: None
    )
    monkeypatch.setattr(proxy, "_abandon_request_queue_if_sender_alive", lambda: False)
    monkeypatch.setattr(proxy, "_reset_proxy_wire_state", lambda **kw: None)
    monkeypatch.setattr(
        proxy,
        "pre_shutdown",
        lambda: GenerationExecutorFrontendProxy.pre_shutdown(cast(Any, proxy)),
    )

    request = GenerationRequest(
        [1, 28],
        SamplingParams(
            end_id=2,
            n=2,
            top_k=8,
            logits_processor=ThinkingBudgetLogitsProcessor(2, [28], [30, 31]),
        ),
        streaming=False,
    )
    result = proxy.submit(request)
    assert request.id is not None
    candidate_ids = list(proxy._thinking_requests[request.id])
    assert len(candidate_ids) == 2 and len(proxy._results) == 2
    frames = _frames(proxy)
    before_cancel_count = len(frames.frames)

    del proxy._thinking_lock
    assert not hasattr(proxy, "_thinking_lock")

    GenerationExecutorFrontendProxy.shutdown(cast(Any, proxy))

    assert proxy.doing_shutdown
    cancels = _decode_cancels(frames, start=before_cancel_count)
    assert sorted(cancel.id for cancel in cancels) == sorted(candidate_ids)
    assert not proxy._results and not proxy._thinking_requests
    err = result.queue.get_nowait()
    assert isinstance(err, EngineDeadError)
    assert "Attached frontend shut down" in str(err)
    assert result.queue.empty()
