# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ServeEngineLLM facade, PostprocPool, PostprocDispatch, A3 metrics, and SigtermGuard."""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import importlib.util
import json
import os
import signal
import struct
import sys
import types
import warnings
from collections.abc import AsyncIterator, Mapping
from http import HTTPStatus
from pathlib import Path
from types import MappingProxyType

import grpc
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.executor.postprocessor_hook import (
    PostProcessorHookChunk,
    PostProcessorHookVerdict,
    emit,
    terminate,
)
from tensorrt_llm.llmapi.engine_client.grpc.blobs import BlobClient, TensorData
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineProtocolError,
    EngineRequestError,
    EngineUnavailableError,
    EngineUnsupportedError,
)
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ClientDisaggregatedParams,
    ClientScheduleStyle,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import MappedRequest, PendingBlobUpload
from tensorrt_llm.llmapi.engine_client.grpc.thinking_budget import ThinkingBudgetSpec
from tensorrt_llm.metrics.enums import MetricNames
from tensorrt_llm.serve.disagg_auth import (
    INTERNAL_DISAGG_AUTH_HEADER,
    validate_internal_disagg_request,
)
from tensorrt_llm.serve.grpc_frontend import facade as facade_mod
from tensorrt_llm.serve.grpc_frontend import postproc_pool as pp_mod
from tensorrt_llm.serve.grpc_frontend.facade import (
    _MAX_DISAGG_INSPECT_BYTES,
    SERVE_COUNTER_HTTP_RECEIVED_BUCKETS,
    ServeEngineLLM,
    ServeEngineRequestOutput,
    _concat_streaming_tensors,
    _CountGenerationRequests,
    _SeqDetokenizer,
    _slice_tensor_head,
    _trim_stop_sequence,
    adapt_server,
)
from tensorrt_llm.serve.grpc_frontend.media import chat_media_references
from tensorrt_llm.serve.grpc_frontend.multi_frontend import (
    _SigtermGuard,
    _stopped_by_sigterm,
    postproc_share,
)
from tensorrt_llm.serve.grpc_frontend.postproc_dispatch import (
    FacadePostprocDispatch,
    GenerateCounter,
    PostprocResultView,
    create_postproc_dispatch,
    read_generate_sent,
    read_serve_counters,
    takes_request_data,
)
from tensorrt_llm.serve.grpc_frontend.postproc_pool import (
    POSTPROC_PENDING_EVENT_LIMIT,
    DetokOptions,
    PostprocOverflowError,
    PostprocPool,
    PostprocResult,
    PostprocSession,
    PostprocWorkerError,
    PostprocWorkItem,
    PPClose,
    PPOpen,
    PPOutputFinished,
    PPPrefillReady,
    PPPromptInfo,
    PPResult,
    PPTokenDelta,
    PPTokenLogprob,
    PPUsage,
    StepJoiner,
    _ProtocolPostprocSession,
    _RequestRecord,
    _WorkerResponseAssembler,
    shard_for_handle,
)


def _load_grpc_client_conftest() -> types.ModuleType:
    name = "_trtllm_engine_grpc_client_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "llmapi" / "engine_client" / "grpc" / "conftest.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_client_conftest = _load_grpc_client_conftest()
MockEngineGrpcServer = _client_conftest.MockEngineGrpcServer
MockTokenizer = _client_conftest.MockTokenizer
make_full_capabilities = _client_conftest.make_full_capabilities

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@dataclasses.dataclass
class SimpleSP:
    end_id: int | None = 2
    pad_id: int | None = 0
    max_tokens: int | None = 16
    min_tokens: int | None = None
    stop: object = None
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs_simple_format: bool = False
    ignore_eos: bool = False
    detokenize: bool = True
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    return_perf_metrics: bool = False
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_routed_experts: bool = False


@dataclasses.dataclass
class BeamSP:
    end_id: int | None = 2
    pad_id: int | None = 0
    max_tokens: int | None = 16
    n: int = 2
    best_of: int | None = 2
    use_beam_search: bool = True
    logprobs: int | None = 1
    logprobs_simple_format: bool = False
    prompt_logprobs: int | None = None
    prompt_logprobs_simple_format: bool = False
    ignore_eos: bool = False
    detokenize: bool = True
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    return_perf_metrics: bool = True
    return_generation_logits: bool = False


def _always_fail_init_handler() -> object:
    raise RuntimeError("deterministic tokenizer init error")


def _slow_deterministic_init_fail_handler() -> object:
    import time

    time.sleep(0.6)
    raise RuntimeError("slow deterministic init failure")


def _cold_start_transient_once_handler() -> object:
    import os

    flag = Path(os.environ["TRTLLM_TEST_TRANSIENT_INIT_FLAG"])
    try:
        fd = os.open(str(flag), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return pp_mod._default_passthrough_handler
    raise RuntimeError("transient cold-start init error")


# ============================================================================
# 1. ServeEngineLLM facade: streaming, stop_index trim, best_of, disagg, abort
# ============================================================================


def test_facade_streaming_nonstreaming_stop_trim_best_of_and_disagg() -> None:
    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=True,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            assert facade.check_health() is True
            assert await facade.ahealth() is True
            assert facade.get_disaggregated_params()["ctx_info_endpoint"] == ["10.0.0.1:9001"]

            # 1) Streaming generation with incremental text_diff
            prom_stream = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(),
                streaming=True,
            )
            diffs = [step.outputs[0].text_diff async for step in prom_stream]
            assert "".join(diffs) == "Hello world"
            assert prom_stream.outputs[0].text == "Hello world"
            assert prom_stream.outputs[0].finish_reason == "stop"
            assert prom_stream.outputs[0].stop_reason is None

            # 2) Non-streaming with stop_index trimming
            prom_trim = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(stop=["STOP"], include_stop_str_in_output=False),
                streaming=False,
            )
            res_trim = await prom_trim.aresult()
            assert res_trim.outputs[0].finish_reason == "stop"
            assert res_trim.outputs[0].stop_reason == "STOP"
            assert res_trim.outputs[0].text == "Hello "
            assert res_trim.outputs[0].token_ids == [10, 11]

            prom_keep = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(stop=["STOP"], include_stop_str_in_output=True),
                streaming=False,
            )
            res_keep = await prom_keep.aresult()
            assert res_keep.outputs[0].stop_reason == "STOP"
            assert res_keep.outputs[0].text == "Hello STOP"
            assert res_keep.outputs[0].token_ids == [10, 11, 14]

            # 3) best_of > n selection by cumulative_logprob
            prom_bo = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(n=2, best_of=4),
                streaming=False,
            )
            res_bo = await prom_bo.aresult()
            assert len(res_bo.outputs) == 2
            assert res_bo.outputs[0].cumulative_logprob > res_bo.outputs[1].cumulative_logprob
            assert [o.index for o in res_bo.outputs] == [0, 1]

            # 4) Disagg context_only -> native DisaggregatedParams -> generation_only
            ctx_dp = ClientDisaggregatedParams(
                request_type="context_only",
                disagg_request_id=(1 << 41) + 42,
                schedule_style=ClientScheduleStyle.CONTEXT_FIRST,
            )
            prom_ctx = facade.generate_async(
                {"prompt_token_ids": [1, 10, 11]},
                sampling_params=SimpleSP(max_tokens=10),
                disaggregated_params=ctx_dp,
                streaming=False,
            )
            res_ctx = await prom_ctx.aresult()
            handoff_dp = res_ctx.outputs[0].disaggregated_params
            assert handoff_dp is not None
            assert handoff_dp.disagg_request_id == (1 << 41) + 42
            assert handoff_dp.ctx_info_endpoint == "10.0.0.1:9001"
            assert handoff_dp.opaque_state == b"opaque-bytes-123"
            assert handoff_dp.first_gen_tokens == [10]

            gen_dp = ClientDisaggregatedParams(
                request_type="generation_only",
                disagg_request_id=handoff_dp.disagg_request_id,
                ctx_request_id=handoff_dp.ctx_request_id,
                ctx_dp_rank=handoff_dp.ctx_dp_rank,
                ctx_info_endpoint=handoff_dp.ctx_info_endpoint,
                opaque_state=handoff_dp.opaque_state,
                first_gen_tokens=handoff_dp.first_gen_tokens,
                schedule_style=handoff_dp.schedule_style,
                ctx_usage=handoff_dp.ctx_usage,
            )
            prom_gen = facade.generate_async(
                {"prompt_token_ids": [1, 10, 11]},
                sampling_params=SimpleSP(max_tokens=10),
                disaggregated_params=gen_dp,
                streaming=False,
            )
            res_gen = await prom_gen.aresult()
            assert res_gen.outputs[0].text == "Hello world"

            # 5) Sync control wrappers reject same event loop and succeed in worker thread
            with pytest.raises(RuntimeError, match="cannot be called synchronously"):
                facade.get_data_transceiver_state()
            assert await asyncio.to_thread(facade.get_data_transceiver_state) == (
                b"mock-transceiver-state-v1"
            )
            cap = await asyncio.to_thread(facade.get_kv_cache_capacity)
            assert cap["tokensPerBlock"] == 32

            # 6) Disconnect abort -> CancelBatch
            async def hang_handler(_req, ack, send_msg, _frame_seq_ref):
                if ack is not None:
                    await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                await asyncio.sleep(5.0)

            srv.custom_request_handler = hang_handler
            prom_abort = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(),
                streaming=True,
            )
            await asyncio.sleep(0.05)
            prom_abort.abort()
            res_abort = await prom_abort.aresult()
            assert res_abort.outputs[0].finish_reason == "cancelled"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 2. A3 time_breakdown_metrics parity, beam overwrite, adapt_server & VisualGen
# ============================================================================


def test_facade_beam_overwrite_a3_time_breakdown_metrics_and_adapt_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)

        step1_logits = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        step2_logits = struct.pack("<6f", 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)

        async def beam_and_tb_handler(req, ack, send_msg, frame_seq_ref):
            tb = pb.output_pb2.TimeBreakdown(
                steps=[
                    pb.output_pb2.StepTiming(
                        iter=1,
                        forward_start_us=1000,
                        forward_end_us=2000,
                        sample_start_us=2000,
                        sample_end_us=2500,
                        gpu_forward_ms=0.8,
                        gpu_sample_ms=0.2,
                        token_us=2600,
                    )
                ],
                ctx_chunks=[
                    pb.output_pb2.StepTiming(
                        forward_start_us=100,
                        forward_end_us=400,
                        sample_start_us=0,
                        sample_end_us=0,
                        gpu_forward_ms=0.25,
                        token_us=450,
                    ),
                    pb.output_pb2.StepTiming(
                        forward_start_us=500,
                        forward_end_us=900,
                        sample_start_us=900,
                        sample_end_us=1000,
                        gpu_forward_ms=0.35,
                        gpu_sample_ms=0.05,
                        token_us=1000,
                    ),
                ],
                ctx_gpu_forward_ms=0.6,
                ctx_gpu_sample_ms=0.05,
            )
            frame_seq_ref[0] += 1
            f1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[10, 16],
                        replace_from=0,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=2),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[2, 2],
                                        inline_bytes=step1_logits,
                                    ),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f1))

            frame_seq_ref[0] += 1
            f2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[11, 12, 2],
                        replace_from=1,
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                            | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        ),
                        cum_logprob=-0.6,
                        extra=pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=2, completion_tokens=4, cached_tokens=1
                                ),
                                decoding=pb.output_pb2.DecodingStats(
                                    decoding_iter=2, avg_decoded_tokens_per_iter=2.0
                                ),
                                timing=pb.output_pb2.RequestTiming(
                                    host_accept_ns=1000,
                                    first_scheduled_us=500,
                                    first_token_us=2000,
                                    last_token_us=5000,
                                    kv_blocks=pb.output_pb2.KvBlockStats(
                                        allocated=4, new_blocks=2, reused=2, missed=0
                                    ),
                                    kv_cache_hit_rate=1.0,
                                    first_iter=1,
                                    last_iter=2,
                                ),
                                spec=pb.output_pb2.SpecDecodingStats(
                                    total_drafted=4, total_accepted=3
                                ),
                                time_breakdown=tb,
                            ),
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=1, end=4),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[3, 2],
                                        inline_bytes=step2_logits,
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=2,
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f2))

        srv.custom_request_handler = beam_and_tb_handler
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            sp = BeamSP(
                n=1, best_of=1, use_beam_search=True, logprobs=None, return_generation_logits=True
            )
            prom = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=sp,
                streaming=True,
                return_time_breakdown=True,
            )
            res = await prom.aresult()
            assert res.outputs[0].token_ids == [10, 11, 12, 2]
            assert res.outputs[0].text == "Hello world"

            # Beam replace_from rewrites generation_logits rows 1..3 cleanly
            gen_logits = res.outputs[0].generation_logits
            assert gen_logits is not None and tuple(gen_logits.shape) == (4, 2)
            if isinstance(gen_logits, TensorData):
                vals = list(struct.unpack("<8f", gen_logits.raw))
            else:
                vals = [float(x) for row_v in gen_logits.tolist() for x in row_v]
            assert vals == pytest.approx([1.0, 2.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])

            # A3 parity: keys match native serve/perf_metrics.py TimeBreakdownMetrics schema
            tbm = res.time_breakdown_metrics
            assert tbm is not None
            assert "step_metrics" in tbm and len(tbm["step_metrics"]) == 1
            step0 = tbm["step_metrics"][0]
            assert step0["iter"] == 1
            assert step0["gpu_forward_time"] == pytest.approx(0.8)
            assert step0["gpu_sample_time"] == pytest.approx(0.2)
            assert step0["forward_end_time"] - step0["forward_start_time"] == pytest.approx(0.001)
            assert "ctx_chunk_metrics" in tbm and len(tbm["ctx_chunk_metrics"]) == 2
            assert tbm["ctx_chunk_metrics"][0]["sample_start_time"] is None
            assert tbm["ctx_chunk_metrics"][1]["sample_start_time"] is not None
            assert tbm["ctx_gpu_forward_time"] == pytest.approx(0.6)
            assert tbm["ctx_gpu_sample_time"] == pytest.approx(0.05)

            assert res.outputs[0].request_perf_metrics is not None
            assert res.outputs[0].request_perf_metrics.speculative_decoding.acceptance_rate == (
                pytest.approx(0.75)
            )
            ttft_val = res.metrics_dict.get(MetricNames.TTFT, res.metrics_dict.get("ttft"))
            assert ttft_val == pytest.approx(0.002)

            # adapt_server enriches /server_info, maps EngineRequestError & Postproc errors,
            # and leaves VisualGen untouched
            class _FakeOpenAIServer:
                def __init__(self, is_visual_gen: bool = False) -> None:
                    self.app = FastAPI()
                    self._is_visual_gen = is_visual_gen
                    self._internal_disagg_auth_key = None
                    self.last_error: tuple[str, str, HTTPStatus] | None = None
                    self.app.add_api_route("/server_info", self.get_server_info, methods=["GET"])

                async def get_server_info(self) -> JSONResponse:
                    return JSONResponse({"disaggregated_params": facade.disaggregated_params})

                def create_error_response(
                    self,
                    message: str,
                    err_type: str = "BadRequestError",
                    status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
                ) -> JSONResponse:
                    self.last_error = (message, err_type, status_code)
                    return JSONResponse({"message": message}, status_code=status_code.value)

                def _create_not_supported_error(self, message: str) -> JSONResponse:
                    return JSONResponse({"message": message}, status_code=501)

            llm_server = _FakeOpenAIServer(is_visual_gen=False)
            adapt_server(llm_server, facade)
            route = [
                r for r in llm_server.app.router.routes if getattr(r, "path", "") == "/server_info"
            ][0]
            body = json.loads((await route.endpoint()).body)
            assert body["max_batch_size"] == 32
            assert body["tokens_per_block"] == 32
            assert body["kv_cache_hash_algo"] == "sha256"
            assert "engine" in body
            eng_default = body["engine"]
            assert eng_default["kind"] == "trtllm.engine.v1"
            assert eng_default["transport"] == "tcp"
            assert eng_default["connected"] is True
            assert "endpoint" not in eng_default
            assert "session_id" not in eng_default

            # Opt-in debug env exposes raw endpoint and session_id for local diagnostics.
            monkeypatch.setenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "1")
            debug_body = json.loads((await route.endpoint()).body)
            assert debug_body["engine"]["endpoint"] == facade.endpoint
            assert int(debug_body["engine"]["session_id"]) > 0
            monkeypatch.delenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", raising=False)

            # M3 (R1-C053): engine.connected reflects live session.connected, not stale session_id > 0.
            assert facade._session is not None
            saved_connected = facade._session._connected
            try:
                facade._session._connected = False
                assert facade._session.session_id > 0
                disc_body = json.loads((await route.endpoint()).body)
                assert disc_body["engine"]["connected"] is False
            finally:
                facade._session._connected = saved_connected

            for exc_obj, expected_code in (
                (EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "busy"), 503),
                (EngineUnavailableError("engine lost"), 503),
                (EngineProtocolError("bad wire frame"), 500),
                (EngineClientError("client internal error"), 500),
                (PostprocOverflowError("queue full"), 503),
                (PostprocWorkerError("worker dead"), 500),
            ):
                try:
                    raise exc_obj
                except Exception as exc:
                    assert llm_server.create_error_response(str(exc)).status_code == expected_code

            vg_server = _FakeOpenAIServer(is_visual_gen=True)
            adapt_server(vg_server, facade)
            vg_route = [
                r for r in vg_server.app.router.routes if getattr(r, "path", "") == "/server_info"
            ][0]
            assert "engine" not in json.loads((await vg_route.endpoint()).body)
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 3. PostprocPool ordering, respawn throttling, Lori 66c42f62 regressions,
#    PostprocDispatch, GenerateCounter, and SigtermGuard thread-safe cancel
# ============================================================================


def test_postproc_pool_ordering_respawn_overflow_ctrl_queue_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Multi-frontend postproc_share & handle sharding
    assert postproc_share(0, 4, 0) == 0
    assert [postproc_share(5, 3, i) for i in range(3)] == [2, 2, 1]
    assert [postproc_share(2, 4, i) for i in range(4)] == [1, 1, 1, 1]
    assert shard_for_handle(42, 4) == shard_for_handle(42, 4)

    # GenerateCounter & create_postproc_dispatch
    class _StubFacade:
        takes_request_data = True
        postproc_host = True

        def __init__(self, pool: object = None) -> None:
            self.postproc_pool = pool
            self.args = dataclasses.make_dataclass("Args", [("post_processor_hook", object)])(None)

    assert takes_request_data(_StubFacade()) is True
    assert takes_request_data(object()) is False
    assert create_postproc_dispatch(_StubFacade(pool=None), is_visual_gen=False).enabled is False
    assert create_postproc_dispatch(_StubFacade(pool=object()), is_visual_gen=False).enabled is True
    assert create_postproc_dispatch(_StubFacade(pool=object()), is_visual_gen=True).enabled is False
    assert callable(chat_media_references)

    counter = GenerateCounter(counter_dir=tmp_path)
    counter.start()
    try:
        counter.increment(2, bucket="context_only")
        counter.increment(1, bucket="generation_only")
        counter.add("prefill_ready_received", 2)
        assert read_generate_sent(tmp_path) == 3
        totals = read_serve_counters(tmp_path)
        assert totals["generate_sent.context_only"] == 2
        assert totals["prefill_ready_received"] == 2
    finally:
        counter.close()
    assert read_generate_sent(tmp_path) == 3

    # StepJoiner & _WorkerResponseAssembler (prompt_logprobs first token, stop trim, prefill ready)
    asm = _WorkerResponseAssembler(
        sampling_params=SimpleSP(max_tokens=2), tokenizer=MockTokenizer(), num_outputs=1
    )
    joiner = StepJoiner(asm, [2])
    assert joiner.apply(PPTokenDelta(output_index=0, token_ids=(10,))) is True
    assert joiner.apply(PPTokenDelta(output_index=0, token_ids=(12,))) is False
    assert (
        joiner.apply(
            PPOutputFinished(
                output_index=0,
                reason="length",
                usage=PPUsage(prompt_tokens=2, completion_tokens=2, cached_prompt_tokens=1),
            )
        )
        is True
    )
    assert asm.outputs[0].text == "Helloworld"
    assert asm.outputs[0].finish_reason == "length"
    assert asm.cached_tokens == 1

    asm_plp = _WorkerResponseAssembler(
        sampling_params=SimpleSP(prompt_logprobs=2, detokenize=False),
        tokenizer=None,
        num_outputs=1,
    )
    asm_plp.apply(
        PPPromptInfo(
            token_logprobs=(
                PPTokenLogprob(token_id=101, logprob=-0.1, rank=1, top=((101, -0.1),)),
                PPTokenLogprob(token_id=102, logprob=-0.2, rank=2, top=((102, -0.2),)),
            )
        )
    )
    assert asm_plp.outputs[0].prompt_logprobs is not None
    assert len(asm_plp.outputs[0].prompt_logprobs) == 2

    asm_ctx = _WorkerResponseAssembler(
        sampling_params=SimpleSP(max_tokens=1), tokenizer=MockTokenizer(), num_outputs=1
    )
    assert (
        asm_ctx.apply(
            PPPrefillReady(
                output_index=0,
                ctx_request_id=777,
                usage=PPUsage(prompt_tokens=4, completion_tokens=0, cached_prompt_tokens=2),
            )
        )
        is True
    )
    assert asm_ctx.outputs[0].disaggregated_params.ctx_request_id == 777

    # Non-streaming shares the bounded pending-event cap (replenished via worker ack_only
    # credits); exceeding the limit raises PostprocOverflowError and sends PPClose("cancelled").
    async def _run_pool_tests() -> None:
        enqueued: list[PostprocWorkItem] = []

        class _StubPool:
            def __init__(self) -> None:
                self._sessions: dict[object, object] = {}

            def _enqueue(self, item: PostprocWorkItem) -> None:
                enqueued.append(item)

        stub_pool = _StubPool()
        raw_non_stream = PostprocSession(pool=stub_pool, handle="req-ns")  # type: ignore[arg-type]
        ns_sess = _ProtocolPostprocSession(
            pool=stub_pool,
            request_id="req-ns",
            raw=raw_non_stream,
            streaming=False,  # type: ignore[arg-type]
        )
        for i in range(16):
            ns_sess.send(PPTokenDelta(output_index=0, token_ids=(10 + i,)))
        assert len(enqueued) == 16

        # Lori 66c42f62 regression: overflow sends PPClose("cancelled") & pops from _sessions
        enqueued.clear()
        raw_ovf = PostprocSession(pool=stub_pool, handle="req-ovf")  # type: ignore[arg-type]
        stub_pool._sessions["req-ovf"] = raw_ovf
        ovf_sess = _ProtocolPostprocSession(
            pool=stub_pool,
            request_id="req-ovf",
            raw=raw_ovf,
            streaming=True,  # type: ignore[arg-type]
        )
        ovf_sess._pending = POSTPROC_PENDING_EVENT_LIMIT
        with pytest.raises(PostprocOverflowError):
            ovf_sess.send(PPTokenDelta(output_index=0, token_ids=(11,)))
        assert any(
            it.kind == "close"
            and isinstance(it.payload, PPClose)
            and it.payload.reason == "cancelled"
            for it in enqueued
        )
        assert "req-ovf" not in stub_pool._sessions

        # Ordering + _ctrl_queue does not race _out_queue FIFO + dead worker respawn
        pool = PostprocPool(num_workers=2, start_method="fork")
        pool.start()
        try:
            sess = pool.open_session(handle=99)
            for i in range(5):
                sess.submit(f"tok-{i}")
            sess.close("final")
            outs = [res.output async for res in sess]
            assert outs == ["tok-0", "tok-1", "tok-2", "tok-3", "tok-4", "final"]

            s_fifo = pool.open_session(handle="fifo-req")
            pool._out_queue.put(PostprocResult(handle="fifo-req", output="chunk-1", is_final=False))
            pool._drain_pending_control_sentinels()
            assert s_fifo._queue.empty()
            got = await asyncio.wait_for(s_fifo.__anext__(), timeout=5.0)
            assert got.output == "chunk-1"
            s_fifo.close()

            # Dead worker detection respawns worker on fresh queue
            old_pid = pool._procs[0].pid
            old_q = pool._in_queues[0]
            s_dead = pool.open_session(handle=0)
            pool._procs[0].kill()
            await asyncio.to_thread(pool._procs[0].join, 2.0)
            pool._check_dead_workers()
            with pytest.raises(PostprocWorkerError, match="exited unexpectedly"):
                await s_dead.__anext__()
            assert pool._closed is False
            assert pool._procs[0].is_alive()
            assert pool._procs[0].pid != old_pid
            assert pool._in_queues[0] is not old_q
        finally:
            await pool.aclose()

        # Deterministic multi-worker init failure fails fast without respawn storm
        pp_fail = PostprocPool(
            num_workers=2,
            handler_factory=_always_fail_init_handler,
            start_method="fork",
        )
        pp_fail.start()
        try:
            sf = pp_fail.open_session(handle="req-init-fail")
            with pytest.raises(PostprocWorkerError, match="deterministic tokenizer init error"):
                await asyncio.wait_for(sf.__anext__(), timeout=5.0)
            assert pp_fail._closed is True
            assert all(len(ts) == 0 for ts in pp_fail._respawn_times)
        finally:
            await pp_fail.aclose()

        # Slow deterministic init failure beats exitcode=0 check
        pp_slow = PostprocPool(
            num_workers=1,
            handler_factory=_slow_deterministic_init_fail_handler,
            start_method="fork",
        )
        pp_slow.start()
        try:
            ss = pp_slow.open_session(handle="slow-init")
            with pytest.raises(PostprocWorkerError, match="slow deterministic init failure"):
                await asyncio.wait_for(ss.__anext__(), timeout=5.0)
            assert pp_slow._closed is True
        finally:
            await pp_slow.aclose()

        # Cold-start transient failure on one worker recovers cleanly
        flag_path = tmp_path / "transient_once.flag"
        monkeypatch.setenv("TRTLLM_TEST_TRANSIENT_INIT_FLAG", str(flag_path))
        pp_trans = PostprocPool(
            num_workers=2,
            handler_factory=_cold_start_transient_once_handler,
            start_method="fork",
        )
        pp_trans.start()
        try:
            for _ in range(40):
                if pp_trans._worker_ever_ready and not pp_trans._startup_init_failed:
                    break
                await asyncio.sleep(0.05)
            assert pp_trans._closed is False
            s0 = pp_trans.open_session(handle=0)
            s1 = pp_trans.open_session(handle=1)
            s0.submit("ok0")
            s1.submit("ok1")
            assert (await asyncio.wait_for(s0.__anext__(), timeout=5.0)).output == "ok0"
            assert (await asyncio.wait_for(s1.__anext__(), timeout=5.0)).output == "ok1"
            s0.close()
            s1.close()
        finally:
            await pp_trans.aclose()

    asyncio.run(_run_pool_tests())


def test_lori_66c42f62_agenerate_sigterm_guard_and_beam_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regressions from Lori 66c42f62: agenerate kwargs, SigtermGuard thread-safe cancel, beam fallback."""

    # 1) _SigtermGuard thread-safe cancel via call_soon_threadsafe without cross-thread task.cancel
    async def _check_sigterm_guard() -> None:
        loop = asyncio.get_running_loop()
        cancelled = asyncio.Event()

        async def _worker() -> None:
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        task = asyncio.create_task(_worker())
        guard = _SigtermGuard()
        try:
            guard.bind_loop(loop, task)
            # Simulate signal arriving from another thread / signal handler context
            guard._cancel_task()
            await asyncio.wait_for(cancelled.wait(), timeout=2.0)
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            guard.restore()

    asyncio.run(_check_sigterm_guard())

    # 2) agenerate() strips _postproc_params & maps engine_handoff_attributes -> extra_handoff_attributes
    async def _check_agenerate() -> None:
        captured: dict[str, object] = {}

        class _StubMapper:
            async def map_request(self, **kw: object) -> object:
                captured.update(kw)
                req = pb.request_pb2.Request(
                    handle=int(kw["handle"]),  # type: ignore[arg-type]
                    request_id=str(kw["request_id"]),
                    prompt_tokens=list(kw["prompt_token_ids"]),  # type: ignore[arg-type]
                    stop=pb.request_pb2.StopParams(end_id=2, max_tokens=4),
                )
                return types.SimpleNamespace(
                    request=req,
                    stop_sequence_entries=[],
                    thinking_budget_spec=None,
                    uploaded_blob_ids=[],
                    tensor_keepalives=[],
                )

        class _StubSess:
            limits = pb.session_pb2.SessionLimits(max_request_bytes=1024 * 1024)

            def allocate_handle(self) -> int:
                return 7

            def submit(self, _req: object, validate: bool = False) -> object:
                return types.SimpleNamespace(handle=7, cancel=lambda **_kw: None)

        facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
        facade._session = _StubSess()  # type: ignore[assignment]
        facade._mapper = _StubMapper()  # type: ignore[assignment]
        pp_sentinel = object()
        out = await facade.agenerate(
            {"prompt_token_ids": [1, 2, 3]},
            _postproc_params=pp_sentinel,
            engine_handoff_attributes='{"k":"v"}',
        )
        assert "_postproc_params" not in captured
        assert "engine_handoff_attributes" not in captured
        assert captured["extra_handoff_attributes"] == '{"k":"v"}'
        assert out._postproc_params is pp_sentinel

    asyncio.run(_check_agenerate())

    # 3) _concat_streaming_tensors / _slice_tensor_head / _trim_stop_sequence / media_references
    t1 = TensorData(pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    t2 = TensorData(pb.common_pb2.DTYPE_F32, (1, 2), struct.pack("<2f", 5.0, 6.0))
    merged = _concat_streaming_tensors(t1, t2)
    assert isinstance(merged, TensorData) and merged.shape == (3, 2)
    head = _slice_tensor_head(merged, 1)
    assert isinstance(head, TensorData) and head.shape == (1, 2)
    assert _slice_tensor_head(merged, 0) is None

    out_stub = dataclasses.make_dataclass(
        "OutStub",
        [
            "token_ids",
            "logprobs",
            "text",
            "stop_reason",
            "generation_logits",
            "additional_generation_outputs",
        ],
    )(
        token_ids=[10, 11, 12],
        logprobs=[-0.1, -0.2, -0.3],
        text="hello stop",
        stop_reason=None,
        generation_logits=merged,
        additional_generation_outputs={"custom_gen": merged},
    )
    detok = _SeqDetokenizer(
        MockTokenizer(),
        detokenize=True,
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        stop_strings=["stop"],
        include_stop_str_in_output=False,
    )
    _trim_stop_sequence(
        out_stub, detok, stop_index=0, stop_entries=[("stop", (12,))], include_stop=False
    )
    assert out_stub.token_ids == [10, 11]
    assert out_stub.generation_logits.shape == (2, 2)

    # 4) PostprocDispatch fallback when pool is enabled but beam_search/best_of>n bypasses pool
    async def _check_dispatch_fallback() -> None:
        tok = MockTokenizer()
        srv = MockEngineGrpcServer(
            capabilities=make_full_capabilities(
                vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1
            )
        )
        pool = PostprocPool(num_workers=1, start_method="fork")
        pool.start()
        ep = await srv.start()
        facade = ServeEngineLLM(endpoint=ep, tokenizer=tok, check_tokenizer_fingerprint=False)
        facade.postproc_pool = pool
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            dispatch = create_postproc_dispatch(facade, is_visual_gen=False)
            args_bo = types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None)
            pp_bo = types.SimpleNamespace(
                post_processor=lambda out, a: (out.outputs[0].text, a.num_prompt_tokens),
                postproc_args=args_bo,
            )
            prom_bo = facade.generate_async(
                {"prompt_token_ids": [1, 10, 11]},
                sampling_params=BeamSP(n=1, best_of=3, use_beam_search=False, logprobs=None),
                streaming=False,
                _postproc_params=dispatch.generate_params(pp_bo),
            )
            assert prom_bo.uses_postproc_pool is False
            dispatch.prepare(args_bo, prom_bo, tokenizer=tok)
            assert args_bo.tokenizer is tok and args_bo.num_prompt_tokens == 3
            res_bo = await prom_bo.aresult()
            assert dispatch.result(res_bo, pp_bo) == ("Hello world", 3)
        finally:
            await facade.aclose()
            await pool.aclose()
            await srv.stop()

    asyncio.run(_check_dispatch_fallback())


def test_text_level_stop_string_sets_finish_reason_stop_on_length() -> None:
    """When a stop string matches in decoded text under FINISH_REASON_LENGTH, report stop."""
    tok = MockTokenizer()
    # Use a stop string ("wor") that appears inside decoded "Hello world" even when the
    # engine finishes with FINISH_REASON_LENGTH (e.g., BPE leading-space merge prevented
    # engine token-ID stop matching).
    srv = MockEngineGrpcServer(
        capabilities=make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1),
    )

    async def _length_handler(req, ack, send_msg, frame_seq_ref) -> None:
        frame_seq_ref[0] += 1
        frame = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=req.handle,
                    seq=0,
                    tokens=[10, 11, 12],
                    finish=pb.common_pb2.FINISH_REASON_LENGTH,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    extra=pb.output_pb2.RowExtra(
                        prompt_info=pb.output_pb2.PromptInfo(
                            engine_request_id=req.handle + 1,
                            prompt_len=len(req.prompt_tokens),
                            max_tokens=8,
                        ),
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=len(req.prompt_tokens),
                                completion_tokens=2,
                                cached_tokens=0,
                            ),
                        ),
                    ),
                )
            ],
            frame_seq=frame_seq_ref[0],
            iter_first=1,
            acks=[ack] if ack is not None else (),
        )
        await send_msg(pb.session_pb2.ServerMessage(frame=frame))

    srv.custom_request_handler = _length_handler

    async def _run() -> None:
        ep = await srv.start()
        facade = ServeEngineLLM(endpoint=ep, tokenizer=tok, check_tokenizer_fingerprint=False)
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            sp = types.SimpleNamespace(
                n=1,
                best_of=1,
                use_beam_search=False,
                max_tokens=8,
                temperature=0.0,
                stop=["wor"],
                include_stop_str_in_output=False,
                detokenize=True,
                skip_special_tokens=True,
                spaces_between_special_tokens=True,
            )
            prom = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=sp,
                streaming=False,
            )
            res = await prom.aresult()
            out = res.outputs[0]
            assert out.text == "Hello "
            assert out.finish_reason == "stop"
            assert out.stop_reason == "wor"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 4. Regression tests for R1 self-review fixes (P4/P5/P7/P13/P14/P18/P24/P25/P40)
# ============================================================================


def test_start_stop_profile_and_unsupported_error_http_501() -> None:
    """ServeEngineLLM exposes start_profile/stop_profile and maps EngineUnsupportedError to 501."""

    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)

            # Sync wrappers reject calling on the facade event loop, and forward Admin RPCs from worker thread.
            with pytest.raises(RuntimeError, match="cannot be called synchronously"):
                facade.start_profile()
            with pytest.raises(RuntimeError, match="cannot be called synchronously"):
                facade.stop_profile()

            await asyncio.to_thread(
                facade.start_profile,
                output_dir="/tmp/prof",
                num_steps=3,
                start_step=1,
                activities=["CPU", "CUDA"],
            )
            await asyncio.to_thread(facade.stop_profile)
            cmds = [req.WhichOneof("command") for req in srv.received_admin]
            assert cmds == ["start_profile", "stop_profile"]
            start_cmd = srv.received_admin[0].start_profile
            assert start_cmd.output_dir == "/tmp/prof"
            assert start_cmd.num_steps == 3
            assert start_cmd.start_step == 1
            assert list(start_cmd.activities) == ["CPU", "CUDA"]

            # Capability-disabled profile raises EngineUnsupportedError.
            facade._capabilities.capabilities.admin.profile = False
            with pytest.raises(EngineUnsupportedError):
                await asyncio.to_thread(facade.start_profile)
            with pytest.raises(EngineUnsupportedError):
                await asyncio.to_thread(facade.stop_profile)

            # adapt_server maps EngineUnsupportedError to HTTP 501 inside create_error_response.
            class _FakeOpenAIServer:
                def __init__(self) -> None:
                    self.app = FastAPI()
                    self._is_visual_gen = False
                    self.app.add_api_route("/server_info", self.get_server_info, methods=["GET"])

                async def get_server_info(self) -> JSONResponse:
                    return JSONResponse({})

                def create_error_response(
                    self,
                    message: str,
                    err_type: str = "BadRequestError",
                    status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
                ) -> JSONResponse:
                    return JSONResponse(
                        {"message": message, "type": err_type},
                        status_code=status_code.value,
                    )

                def _create_not_supported_error(self, message: str) -> JSONResponse:
                    return JSONResponse({"message": message}, status_code=501)

            server = _FakeOpenAIServer()
            adapt_server(server, facade)
            try:
                raise EngineUnsupportedError("/memory_report is not supported by this engine")
            except Exception as exc:
                resp = server.create_error_response(str(exc))
                assert resp.status_code == 501
                assert json.loads(resp.body)["type"] == "NotImplementedError"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_count_generation_requests_caps_body_buffering() -> None:
    """_CountGenerationRequests stops buffering oversized bodies and falls back to aggregated."""

    async def _run() -> None:
        recorded: list[str] = []

        class _StubFacade:
            def _counts_disaggregated(self) -> bool:
                return True

            def _count(self, key: str, delta: int = 1) -> None:
                recorded.append(f"{key}:{delta}")

        seen_bodies: list[bytes] = []

        async def _downstream_app(
            scope: Mapping[str, object],
            receive: object,
            send: object,
        ) -> None:
            del scope
            recv_fn = receive  # type: ignore[assignment]
            send_fn = send  # type: ignore[assignment]
            parts: list[bytes] = []
            while True:
                msg = await recv_fn()  # type: ignore[operator]
                parts.append(bytes(msg.get("body", b"")))
                if not msg.get("more_body", False):
                    break
            seen_bodies.append(b"".join(parts))
            await send_fn(  # type: ignore[operator]
                {"type": "http.response.body", "body": b"{}", "more_body": False}
            )

        middleware = _CountGenerationRequests(_downstream_app, _StubFacade())  # type: ignore[arg-type]

        # Small context_only body is inspected and counted in the context_only bucket.
        small_payload = json.dumps(
            {"disaggregated_params": {"request_type": "context_only"}, "prompt": "hi"}
        ).encode("utf-8")
        small_messages = iter([{"type": "http.request", "body": small_payload, "more_body": False}])

        async def _recv_small() -> dict[str, object]:
            return next(small_messages)

        async def _send_noop(_msg: Mapping[str, object]) -> None:
            return None

        scope: dict[str, object] = {
            "type": "http",
            "method": "POST",
            "path": "/v1/completions",
            "headers": [],
        }
        await middleware(scope, _recv_small, _send_noop)
        assert SERVE_COUNTER_HTTP_RECEIVED_BUCKETS["context_only"] + ":1" in recorded

        # Oversized body exceeding _MAX_DISAGG_INSPECT_BYTES abandons inspection without
        # dropping bytes forwarded to the downstream app, and falls back to aggregated.
        recorded.clear()
        seen_bodies.clear()
        chunk_size = (_MAX_DISAGG_INSPECT_BYTES // 2) + 1024
        chunk_a = b'{"disaggregated_params":{"request_type":"context_only"},"pad":"' + (
            b"x" * chunk_size
        )
        chunk_b = (b"y" * chunk_size) + b'"}'
        assert len(chunk_a) + len(chunk_b) > _MAX_DISAGG_INSPECT_BYTES
        large_messages = iter(
            [
                {"type": "http.request", "body": chunk_a, "more_body": True},
                {"type": "http.request", "body": chunk_b, "more_body": False},
            ]
        )

        async def _recv_large() -> dict[str, object]:
            return next(large_messages)

        await middleware(scope, _recv_large, _send_noop)
        assert seen_bodies == [chunk_a + chunk_b]
        assert SERVE_COUNTER_HTTP_RECEIVED_BUCKETS["aggregated"] + ":1" in recorded

    asyncio.run(_run())


def test_chat_media_references_readonly_null_image_and_audio_format_validation() -> None:
    """chat_media_references handles read-only mappings, model objects, null image_url, and bad audio format."""

    class _UrlObj(BaseModel):
        url: str

    class _ImagePart(BaseModel):
        type: str = "image_url"
        image_url: _UrlObj | None = None

    class _MessageObj(BaseModel):
        role: str = "user"
        content: list[_ImagePart]

    # 1) Read-only MappingProxyType with single-pass generator content must not mutate in place.
    ro_parts = (
        p
        for p in (
            MappingProxyType({"type": "text", "text": "describe"}),
            MappingProxyType({"type": "image_url", "image_url": None}),
            MappingProxyType(
                {
                    "type": "image_url",
                    "image_url": MappingProxyType({"url": "https://example.com/a.png"}),
                }
            ),
            MappingProxyType(
                {
                    "type": "input_audio",
                    "input_audio": MappingProxyType({"data": "QUJD", "format": "wav"}),
                }
            ),
        )
    )
    ro_msg = MappingProxyType({"role": "user", "content": ro_parts})
    refs = chat_media_references([ro_msg])
    assert refs == {
        "image": ["https://example.com/a.png"],
        "audio": ["data:audio/wav;base64,QUJD"],
    }

    # 2) Pydantic message/part objects with both null and valid image_url.
    model_msg = _MessageObj(
        content=[
            _ImagePart(image_url=None),
            _ImagePart(image_url=_UrlObj(url="https://example.com/b.png")),
        ]
    )
    assert chat_media_references([model_msg]) == {"image": ["https://example.com/b.png"]}

    # 3) Injected MIME delimiter or control characters in input_audio.format must be rejected.
    for bad_fmt in ("wav;base64,AAAA", "mp3/evil", "wav\nfoo", "a" * 33):
        with pytest.raises(ValueError, match="format"):
            chat_media_references(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": "QUJD", "format": bad_fmt},
                            }
                        ],
                    }
                ]
            )


def test_postproc_pool_eos_omit_chat_eos_expanded_prompt_hook_detok_and_sampling_params() -> None:
    """Verify P4, P5, P24, and P25 regressions across PostprocPool, PostprocDispatch, and Facade."""
    tok = MockTokenizer()

    # 1) _WorkerResponseAssembler leaves stop_reason=None on natural EOS and omits EOS only from text.
    sp_eos = SimpleSP(end_id=2, skip_special_tokens=True)
    asm_eos = _WorkerResponseAssembler(sampling_params=sp_eos, tokenizer=tok, num_outputs=1)
    asm_eos.apply(PPTokenDelta(output_index=0, token_ids=(10, 11, 12, 2)))
    asm_eos.apply(
        PPOutputFinished(
            output_index=0,
            reason="stop",
            eos_token_id=2,
            usage=PPUsage(prompt_tokens=64, completion_tokens=4, cached_prompt_tokens=8),
        )
    )
    assert asm_eos.outputs[0].finish_reason == "stop"
    assert asm_eos.outputs[0].stop_reason is None
    assert asm_eos.prompt_tokens == 64

    sp_omit = types.SimpleNamespace(
        end_id=2,
        pad_id=0,
        max_tokens=16,
        stop=None,
        include_stop_str_in_output=False,
        detokenize=True,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
        ignore_eos=False,
        _omit_chat_eos=True,
    )
    asm_omit = _WorkerResponseAssembler(sampling_params=sp_omit, tokenizer=tok, num_outputs=1)
    asm_omit.apply(PPTokenDelta(output_index=0, token_ids=(10, 2)))
    assert asm_omit.outputs[0].text == "Hello<eos>"
    asm_omit.apply(
        PPOutputFinished(
            output_index=0,
            reason="stop",
            eos_token_id=2,
            usage=PPUsage(prompt_tokens=12, completion_tokens=2, cached_prompt_tokens=0),
        )
    )
    assert asm_omit.outputs[0].token_ids == [10, 2]
    assert asm_omit.outputs[0].text == "Hello"
    assert asm_omit.outputs[0].stop_reason is None

    # 2) P25: has_hook=True forces detokenize even when sampling_params.detokenize=False.
    sp_nodetok = SimpleSP(detokenize=False)
    asm_hook = _WorkerResponseAssembler(
        sampling_params=sp_nodetok, tokenizer=tok, num_outputs=1, has_hook=True
    )
    asm_hook.apply(PPTokenDelta(output_index=0, token_ids=(10, 11, 12)))
    assert asm_hook.outputs[0].text == "Hello world"

    # 3) P5 & P24: _RequestRecord updates postproc_args.num_prompt_tokens on expanded prompt_tokens
    #    and exposes sampling_params on PostprocResultView.
    captured_views: list[tuple[object, int | None]] = []

    def _capture_pp(result: object, args: object) -> str:
        captured_views.append(
            (getattr(result, "sampling_params", None), getattr(args, "num_prompt_tokens", None))
        )
        return "ok"

    pp_args = types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None)
    msg_open = PPOpen(
        request_id="req-p5-p24",
        streaming=False,
        n=1,
        post_processor="tensorrt_llm.serve.postprocess_handlers.completion_response_post_processor",
        postproc_args=pp_args,
        detok=DetokOptions(),
        num_prompt_tokens=15,
        sampling_params=sp_eos,
    )
    rec = _RequestRecord(msg_open, tok, hook=None)
    rec.post_processor = _capture_pp
    assert rec.result.sampling_params is sp_eos
    assert rec.args.num_prompt_tokens == 15
    rec.on_event(PPTokenDelta(output_index=0, token_ids=(10,)))
    rec.on_event(
        PPOutputFinished(
            output_index=0,
            reason="stop",
            eos_token_id=2,
            usage=PPUsage(prompt_tokens=576, completion_tokens=1, cached_prompt_tokens=0),
        )
    )
    assert rec.args.num_prompt_tokens == 576
    assert captured_views == [(sp_eos, 576)]

    # 4) P5 & P24 (in-process FacadePostprocDispatch): refreshes num_prompt_tokens after expansion
    #    and exposes sampling_params on ServeEngineRequestOutput & PostprocResultView.
    class _StubFacadeHost:
        takes_request_data = True
        postproc_host = True
        postproc_pool = None
        args = types.SimpleNamespace(post_processor_hook=None)

    dispatch = create_postproc_dispatch(_StubFacadeHost(), is_visual_gen=False)
    inproc_args = types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None)
    fake_promise = types.SimpleNamespace(
        id="req-inproc-p5",
        prompt_token_ids=[1, 2, 3],
        outputs=[types.SimpleNamespace(text="ok", _postprocess_result=None)],
        cached_tokens=0,
        _done=True,
        _aborted=False,
        sampling_params=sp_eos,
        abort=lambda: None,
    )
    dispatch.prepare(inproc_args, fake_promise, tokenizer=tok)
    assert inproc_args.num_prompt_tokens == 3
    # Simulate MULTIMODAL_MODE_MEDIA expanding prompt_token_ids after prepare().
    fake_promise.prompt_token_ids = list(range(128))
    seen_num_prompt: list[int] = []
    pp_params = types.SimpleNamespace(
        post_processor=lambda _out, a: seen_num_prompt.append(a.num_prompt_tokens) or "done",
        postproc_args=inproc_args,
    )
    assert dispatch.result(fake_promise, pp_params) == "done"
    assert inproc_args.num_prompt_tokens == 128
    assert seen_num_prompt == [128]
    view = PostprocResultView("req-view", [], sampling_params=sp_eos)
    assert view.sampling_params is sp_eos

    # 5) P24 & P25 on non-pooled ServeEngineRequestOutput: sampling_params exposed, hook forces detokenize.
    async def _run_facade_checks() -> None:
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            args=types.SimpleNamespace(post_processor_hook="dummy.module.Hook"),
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            sp_client = SimpleSP(detokenize=False)
            prom = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=sp_client,
                streaming=False,
            )
            assert prom.sampling_params is sp_client
            res = await prom.aresult()
            # Hook configured on facade.args forces detokenize even with detokenize=False.
            assert res.outputs[0].text == "Hello world"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run_facade_checks())


def test_stopped_by_sigterm_reraise_false_runs_outer_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_stopped_by_sigterm(reraise_sigterm=False) suppresses re-raise so outer finally runs."""
    reraised: list[int] = []
    monkeypatch.setattr(signal, "raise_signal", lambda sig: reraised.append(int(sig)))

    outer_finally_ran = False
    try:
        with _stopped_by_sigterm(reraise_sigterm=False) as guard:
            guard.received = True
            raise asyncio.CancelledError
    finally:
        outer_finally_ran = True

    assert outer_finally_ran is True
    assert reraised == []

    # Default reraise_sigterm=True still re-raises SIGTERM after restoring handler.
    with _stopped_by_sigterm() as guard_default:
        guard_default.received = True
        raise asyncio.CancelledError
    assert reraised == [int(signal.SIGTERM)]


# ============================================================================
# 5. Parity & hardening coverage (DA-2, deferred upload, ack_only, health,
#    pool drain/fork guards, pooled detok skip, media_references, kv buffer)
# ============================================================================


def _make_nonstreaming_ack_only_handler() -> object:
    """Worker handler factory exercising _RequestRecord ack_only credits in a real subprocess."""
    records: dict[str, _RequestRecord] = {}

    def _finish_pp(result: object, _args: object) -> dict[str, object]:
        out0 = getattr(result, "outputs")[0]
        return {"text": out0.text, "count": len(out0.token_ids)}

    def _handle(item: PostprocWorkItem) -> PostprocResult | None:
        msg = item.payload
        if isinstance(msg, PPOpen):
            rec = _RequestRecord(msg, MockTokenizer(), hook=None)
            rec.post_processor = _finish_pp
            records[msg.request_id] = rec
            return None
        if isinstance(msg, pp_mod.PPEvent):
            rec = records.get(msg.request_id)
            if rec is None:
                return None
            pp_res = rec.on_event(msg.event)
            if rec.final:
                records.pop(msg.request_id, None)
            if pp_res is None:
                return None
            return PostprocResult(handle=item.handle, output=pp_res, is_final=pp_res.is_final)
        if isinstance(msg, PPClose):
            rec = records.pop(msg.request_id, None)
            if rec is None:
                return None
            pp_res = rec.on_close(msg.reason)
            if pp_res is None:
                return None
            return PostprocResult(handle=item.handle, output=pp_res, is_final=pp_res.is_final)
        return None

    return _handle


def test_adapt_server_refuses_unverifiable_disagg_signature_without_key() -> None:
    """adapt_server() rejects signed protected disagg requests when no auth key is configured."""

    class _FakeOpenAIServer:
        def __init__(self, auth_key: str | None = None) -> None:
            self.app = FastAPI()
            self._is_visual_gen = False
            self._internal_disagg_auth_key = auth_key
            self.app.add_api_route("/server_info", self.get_server_info, methods=["GET"])

        async def get_server_info(self) -> JSONResponse:
            return JSONResponse({})

        def create_error_response(
            self,
            message: str,
            err_type: str = "BadRequestError",
            status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
        ) -> JSONResponse:
            return JSONResponse({"message": message, "type": err_type}, status_code=status_code)

        def _create_not_supported_error(self, message: str) -> JSONResponse:
            return JSONResponse({"message": message}, status_code=501)

        def _validate_internal_disagg_request(self, request: object, raw_request: object) -> None:
            headers = None if raw_request is None else getattr(raw_request, "headers", None)
            validate_internal_disagg_request(
                self._internal_disagg_auth_key,
                request,  # type: ignore[arg-type]
                headers,
            )

    facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
    server = _FakeOpenAIServer(auth_key=None)
    adapt_server(server, facade)

    protected_req = types.SimpleNamespace(
        disaggregated_params=types.SimpleNamespace(
            encoded_opaque_state="opaque-b64",
            ctx_info_endpoint="10.0.0.1:9001",
        )
    )
    unprotected_req = types.SimpleNamespace(
        disaggregated_params=types.SimpleNamespace(
            encoded_opaque_state=None,
            ctx_info_endpoint=None,
        )
    )
    non_disagg_req = types.SimpleNamespace(disaggregated_params=None)

    signed_raw = types.SimpleNamespace(headers={INTERNAL_DISAGG_AUTH_HEADER: "sha256=deadbeef"})
    mixed_case_signed_raw = types.SimpleNamespace(
        headers={"X-TRTLLM-Disagg-Auth": "sha256=deadbeef"}
    )
    unsigned_raw = types.SimpleNamespace(headers={})

    # M1 (R1-C052): Signed request with protected disagg field (exact or mixed-case header) is
    # refused before orig_validate without emitting a FutureWarning.
    for raw_req in (signed_raw, mixed_case_signed_raw):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="no internal_request_auth_key to verify it"):
                server._validate_internal_disagg_request(protected_req, raw_req)
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]

    # Unsigned protected disagg request preserves native FutureWarning pass-through behavior.
    with pytest.warns(FutureWarning):
        server._validate_internal_disagg_request(protected_req, unsigned_raw)

    # Signed non-disagg or unprotected disagg requests are allowed; unsigned raw_request=None
    # preserves native FutureWarning pass-through behavior.
    server._validate_internal_disagg_request(non_disagg_req, signed_raw)
    server._validate_internal_disagg_request(unprotected_req, signed_raw)
    with pytest.warns(FutureWarning):
        server._validate_internal_disagg_request(protected_req, None)


def test_facade_client_channel_options_include_keepalive_and_http2_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ServeEngineLLM.start() configures safe client keepalive and HTTP/2 flow-control options."""
    captured_options: list[tuple[str, object]] = []
    real_insecure_channel = grpc.aio.insecure_channel

    def _spy_channel(
        target: str,
        options: object = None,
        compression: object = None,
        interceptors: object = None,
    ) -> grpc.aio.Channel:
        if options is not None:
            captured_options.extend(options)  # type: ignore[arg-type]
        return real_insecure_channel(
            target,
            options=options,  # type: ignore[arg-type]
            compression=compression,  # type: ignore[arg-type]
            interceptors=interceptors,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(grpc.aio, "insecure_channel", _spy_channel)

    async def _run() -> None:
        tok = MockTokenizer()
        srv = MockEngineGrpcServer(
            capabilities=make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2])
        )
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            opt_map = dict(captured_options)
            assert opt_map["grpc.keepalive_time_ms"] == 30_000
            assert opt_map["grpc.keepalive_timeout_ms"] == 10_000
            assert opt_map["grpc.keepalive_permit_without_calls"] == 1
            assert opt_map["grpc.http2.max_pings_without_data"] == 0
            assert opt_map["grpc.http2.bdp_probe"] == 1
            assert opt_map["grpc.http2.lookahead_bytes"] == 4 * 1024 * 1024
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_facade_deferred_abort_keepalive_ctor_rollback_and_dispatch_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deferred abort/keepalive cleanup, ctor rollback, and deferred pool-closed tokenizer fallback."""
    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        destroyed_events: list[object] = []
        cancelled_streams: list[int] = []
        released_pins: list[tuple[int, bool]] = []

        class _FakeStream:
            def __init__(self, h: int) -> None:
                self.handle = h
                self.done = False

            def cancel(self, reason: int = 0) -> None:
                del reason
                cancelled_streams.append(self.handle)
                self.done = True

        class _FakeSession:
            def __init__(self) -> None:
                self._next = 50
                self.limits = pb.session_pb2.SessionLimits(max_request_bytes=1024 * 1024)
                self.deferred: set[int] = set()

            def allocate_handle(self) -> int:
                self._next += 1
                return self._next

            def defer_handle_shm_cleanup(self, h: int) -> None:
                self.deferred.add(h)

            def release_handle_shm_cleanup(self, h: int, *, cleanup: bool = True) -> None:
                self.deferred.discard(h)
                released_pins.append((h, cleanup))
                if cleanup:
                    blob_client.cleanup_handle_shm(h)

            def submit(self, req: pb.request_pb2.Request, **_kw: object) -> _FakeStream:
                return _FakeStream(int(req.handle))

        blob_client = BlobClient(None)  # type: ignore[arg-type]
        sess = _FakeSession()
        tok = MockTokenizer()
        facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=tok)
        facade._session = sess  # type: ignore[assignment]
        facade._blob_client = blob_client

        # 1) Deferred submit task completes BEFORE abort(): abort() harvests stream, cancels it,
        #    releases deferred SHM handle, unlinks SHM, and closes CUDA IPC keepalives.
        ka1 = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-done-task")
        shm1 = wire_codec.write_shm_bytes(b"deferred-done-shm")
        shm1_path = wire_codec._shm_path_for_name(shm1.name)
        blob_client.register_owned_shm(shm1, handle=51)
        req1 = pb.request_pb2.Request(handle=51, prompt_tokens=[1, 2])
        mapped1 = MappedRequest(
            request=req1,
            stop_sequence_entries=[],
            tensor_keepalives=[ka1],
            thinking_budget_spec=ThinkingBudgetSpec(budget=2, start_tokens=(1,), end_tokens=(2,)),
        )
        sess.defer_handle_shm_cleanup(51)

        async def _done_coro() -> tuple[MappedRequest, _FakeStream]:
            return mapped1, _FakeStream(51)

        out_done = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-deferred-done-abort",
            prompt_token_ids=[1, 2],
            sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
            mapped=None,
            stream=None,
            deferred_submit_coro=_done_coro(),  # type: ignore[arg-type]
            deferred_handle=51,
            deferred_keepalives=[ka1],
        )
        assert out_done._deferred_submit_task is not None
        await asyncio.wait_for(asyncio.shield(out_done._deferred_submit_task), timeout=2.0)
        out_done.abort()
        await asyncio.sleep(0.02)
        assert 51 in cancelled_streams
        assert 51 not in sess.deferred
        # R2-C004: live-stream abort unpins SHM with cleanup=False so SessionClient unlinks on
        # terminal frame/cancel while CUDA IPC keepalives close once stream.done becomes True.
        assert (51, False) in released_pins
        assert "ev-done-task" in destroyed_events
        blob_client.cleanup_handle_shm(51)
        assert not shm1_path.exists()

        # 2) Unstarted deferred_submit_coro aborted immediately still closes deferred keepalives.
        ka2 = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-unstarted-coro")

        async def _never_started_coro() -> tuple[MappedRequest, _FakeStream]:
            return mapped1, _FakeStream(52)

        coro = _never_started_coro()
        out_unstarted = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-unstarted-coro",
            prompt_token_ids=[1, 2],
            sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
            mapped=None,
            stream=None,
            deferred_submit_coro=None,
            deferred_handle=52,
            deferred_keepalives=[ka2],
        )
        out_unstarted._deferred_submit_coro = coro  # type: ignore[assignment]
        out_unstarted.abort()
        assert "ev-unstarted-coro" in destroyed_events

        # 3) Pooled __anext__() cancellation cleans up active resources; early is_final releases SHM & keepalives.
        ka_cancel = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-pooled-cancel")
        shm_cancel = wire_codec.write_shm_bytes(b"pooled-cancel-shm")
        shm_cancel_path = wire_codec._shm_path_for_name(shm_cancel.name)
        blob_client.register_owned_shm(shm_cancel, handle=60)
        req_cancel = pb.request_pb2.Request(handle=60, prompt_tokens=[1, 2])
        mapped_cancel = MappedRequest(
            request=req_cancel,
            stop_sequence_entries=[],
            tensor_keepalives=[ka_cancel],
            thinking_budget_spec=ThinkingBudgetSpec(budget=2, start_tokens=(1,), end_tokens=(2,)),
        )
        out_cancel = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-pooled-cancel",
            prompt_token_ids=[1, 2],
            sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
            mapped=mapped_cancel,
            stream=_FakeStream(60),  # type: ignore[arg-type]
            streaming=True,
        )
        pp_closed_calls: list[str] = []
        out_cancel._pp_session = types.SimpleNamespace(close=lambda r: pp_closed_calls.append(r))  # type: ignore[assignment]
        out_cancel._pp_results = asyncio.Queue()

        async def _wait_anext() -> None:
            await out_cancel.__anext__()

        t_wait = asyncio.create_task(_wait_anext())
        await asyncio.sleep(0.02)
        t_wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_wait
        await asyncio.sleep(0.02)
        assert out_cancel.finished is True
        assert 60 in cancelled_streams
        assert pp_closed_calls == ["cancelled"]
        assert (60, False) in released_pins
        assert "ev-pooled-cancel" in destroyed_events
        blob_client.cleanup_handle_shm(60)
        assert not shm_cancel_path.exists()

        ka_final = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-pooled-final")
        shm_final = wire_codec.write_shm_bytes(b"pooled-final-shm")
        shm_final_path = wire_codec._shm_path_for_name(shm_final.name)
        blob_client.register_owned_shm(shm_final, handle=61)
        req_final = pb.request_pb2.Request(handle=61, prompt_tokens=[1, 2])
        mapped_final = MappedRequest(
            request=req_final,
            stop_sequence_entries=[],
            tensor_keepalives=[ka_final],
            thinking_budget_spec=ThinkingBudgetSpec(budget=2, start_tokens=(1,), end_tokens=(2,)),
        )
        out_final = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-pooled-final",
            prompt_token_ids=[1, 2],
            sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
            mapped=mapped_final,
            stream=_FakeStream(61),  # type: ignore[arg-type]
            streaming=True,
        )
        out_final._pp_results = asyncio.Queue()
        out_final._pp_results.put_nowait(PPResult("req-pooled-final", "done-chunk", is_final=True))
        await out_final.__anext__()
        await asyncio.sleep(0.02)
        assert out_final.finished is True
        assert (61, False) in released_pins
        assert "ev-pooled-final" in destroyed_events
        blob_client.cleanup_handle_shm(61)
        assert not shm_final_path.exists()

        # 4) generate_async() immediate path rolls back stream, SHM, pin, and keepalive if pool.open() raises.
        ka_ctor = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-ctor-rollback")
        shm_ctor = wire_codec.write_shm_bytes(b"ctor-rollback-shm")
        shm_ctor_path = wire_codec._shm_path_for_name(shm_ctor.name)
        next_h = sess._next + 1
        blob_client.register_owned_shm(shm_ctor, handle=next_h)

        class _ExplodingPool:
            _closed = False

            def open(self, *_a: object, **_kw: object) -> object:
                raise PostprocWorkerError("pool open failed")

        class _StubMapper:
            def prepare_request(
                self, *, handle: int, **_kw: object
            ) -> tuple[MappedRequest, list[PendingBlobUpload]]:
                r = pb.request_pb2.Request(handle=handle, prompt_tokens=[1, 2])
                return (
                    MappedRequest(
                        request=r,
                        stop_sequence_entries=[],
                        tensor_keepalives=[ka_ctor],
                        thinking_budget_spec=ThinkingBudgetSpec(
                            budget=2, start_tokens=(1,), end_tokens=(2,)
                        ),
                    ),
                    [],
                )

        facade._mapper = _StubMapper()  # type: ignore[assignment]
        facade.postproc_pool = _ExplodingPool()  # type: ignore[assignment]
        with pytest.raises(PostprocWorkerError, match="pool open failed"):
            facade.generate_async(
                {"prompt_token_ids": [1, 2]},
                sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
                _postproc_params=object(),
            )
        assert next_h in cancelled_streams
        assert next_h not in sess.deferred
        assert not shm_ctor_path.exists()
        assert "ev-ctor-rollback" in destroyed_events

        # 5) Deferred-upload promise with healthy pool populates postproc_args eagerly in prepare(),
        #    and if the pool closes before submission completes, in-process fallback preserves tokenizer
        #    (and backfills from output._facade.tokenizer if prepare() was bypassed).
        class _ClosablePool:
            def __init__(self) -> None:
                self._closed = False

            def open(self, *_a: object, **_kw: object) -> object:
                return object()

        closable_pool = _ClosablePool()
        facade.postproc_pool = closable_pool  # type: ignore[assignment]
        deferred_prom = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-deferred-prepare",
            prompt_token_ids=[1, 2, 3],
            sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
            mapped=None,
            stream=None,
            _postproc_params=object(),
            streaming=False,
        )
        assert deferred_prom._pp_session is None
        dispatch = FacadePostprocDispatch(enabled=True)
        pp_args = types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None)
        dispatch.prepare(pp_args, deferred_prom, tokenizer=tok)
        assert pp_args.tokenizer is tok
        assert pp_args.num_prompt_tokens == 3
        assert dispatch.uses_pool_for_result(deferred_prom) is False

        # Pool closes before deferred submit completes -> falls back in-process with valid tokenizer.
        closable_pool._closed = True
        seen_tok: list[object] = []

        def _check_tok_pp(_out: object, a: object) -> str:
            seen_tok.append(getattr(a, "tokenizer", None))
            return "inproc-ok"

        pp_params = types.SimpleNamespace(post_processor=_check_tok_pp, postproc_args=pp_args)
        assert dispatch.result(deferred_prom, pp_params) == "inproc-ok"
        assert seen_tok == [tok]

        # Defense-in-depth: even if postproc_args.tokenizer was None, result() backfills from facade.
        seen_tok.clear()
        unprepared_args = types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None)
        unprepared_params = types.SimpleNamespace(
            post_processor=_check_tok_pp, postproc_args=unprepared_args
        )
        assert dispatch.result(deferred_prom, unprepared_params) == "inproc-ok"
        assert unprepared_args.tokenizer is tok
        assert unprepared_args.num_prompt_tokens == 3
        assert seen_tok == [tok]

    asyncio.run(_run())


def test_postproc_pool_nonstreaming_ack_only_credits_and_stalled_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-streaming >limit completes via ack_only credits; stalled worker raises PostprocOverflowError."""
    monkeypatch.setattr(pp_mod, "POSTPROC_PENDING_EVENT_LIMIT", 128)
    monkeypatch.setattr(pp_mod, "_ACK_ONLY_BATCH_SIZE", 32)

    async def _run() -> None:
        # 1) Active worker emits ack_only credits every 32 events -> 300 non-streaming steps pass.
        pool = PostprocPool(
            num_workers=1,
            handler_factory=_make_nonstreaming_ack_only_handler,  # type: ignore[arg-type]
            start_method="fork",
        )
        pool.start()
        try:
            open_msg = PPOpen(
                request_id="req-ns-300",
                streaming=False,
                n=1,
                post_processor="tensorrt_llm.serve.postprocess_handlers.completion_response_post_processor",
                postproc_args=types.SimpleNamespace(tokenizer=None, num_prompt_tokens=None),
                detok=DetokOptions(),
                num_prompt_tokens=4,
                sampling_params=SimpleSP(max_tokens=400),
            )
            raw_sess = pool.open_session("req-ns-300")
            pool._enqueue(PostprocWorkItem(handle="req-ns-300", kind="open", payload=open_msg))
            proto_sess = _ProtocolPostprocSession(pool, "req-ns-300", raw_sess, streaming=False)

            results: list[PPResult] = []

            async def _consume() -> None:
                async for item in proto_sess:
                    results.append(item)

            consumer = asyncio.create_task(_consume())
            for i in range(300):
                # Yield periodically so the drain loop + consumer process incoming ack_only credits.
                deadline = asyncio.get_running_loop().time() + 10.0
                while proto_sess._pending >= pp_mod.POSTPROC_PENDING_EVENT_LIMIT - 8:
                    assert asyncio.get_running_loop().time() < deadline, (
                        "timed out waiting for ack_only credits to drain pending count"
                    )
                    await asyncio.sleep(0.005)
                proto_sess.send(PPTokenDelta(output_index=0, token_ids=(10 if i % 2 == 0 else 11,)))
            proto_sess.send(
                PPOutputFinished(
                    output_index=0,
                    reason="length",
                    usage=PPUsage(prompt_tokens=4, completion_tokens=300, cached_prompt_tokens=0),
                )
            )
            proto_sess.close("done")
            await asyncio.wait_for(consumer, timeout=10.0)
            assert len(results) == 1
            assert results[0].is_final is True
            assert results[0].chunks["count"] == 300  # type: ignore[index]
            assert proto_sess._pending == 0
        finally:
            await pool.aclose()

        # 2) Stalled worker (never returning ack_only credits) hits PostprocOverflowError past limit.
        enqueued: list[PostprocWorkItem] = []

        class _StalledStubPool:
            def __init__(self) -> None:
                self._sessions: dict[object, object] = {}

            def _enqueue(self, item: PostprocWorkItem) -> None:
                enqueued.append(item)

        stub_pool = _StalledStubPool()
        raw_stalled = PostprocSession(pool=stub_pool, handle="req-ns-stalled")  # type: ignore[arg-type]
        stub_pool._sessions["req-ns-stalled"] = raw_stalled
        stalled_sess = _ProtocolPostprocSession(
            pool=stub_pool,  # type: ignore[arg-type]
            request_id="req-ns-stalled",
            raw=raw_stalled,
            streaming=False,
        )
        for i in range(pp_mod.POSTPROC_PENDING_EVENT_LIMIT):
            stalled_sess.send(PPTokenDelta(output_index=0, token_ids=(10 + (i % 3),)))
        with pytest.raises(PostprocOverflowError):
            stalled_sess.send(PPTokenDelta(output_index=0, token_ids=(12,)))
        assert "req-ns-stalled" not in stub_pool._sessions
        assert any(
            it.kind == "close"
            and isinstance(it.payload, PPClose)
            and it.payload.reason == "cancelled"
            for it in enqueued
        )

    asyncio.run(_run())


def test_facade_health_watcher_draining_grace_and_engine_lost_callback() -> None:
    """Health watcher spares draining sessions and invokes on_engine_lost after timeout or DEAD."""

    async def _run() -> None:
        tok = MockTokenizer()
        srv = MockEngineGrpcServer(
            capabilities=make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2])
        )
        endpoint = await srv.start()
        lost_calls: list[ServeEngineLLM] = []
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            health_poll_interval=0.04,
            engine_lost_timeout=0.12,
            on_engine_lost=lost_calls.append,
        )
        await facade.start(wait_ready=True, start_health_watcher=True)
        try:
            assert facade._health_task is not None
            assert facade.check_health() is True

            # Graceful draining does NOT trigger _mark_engine_lost even past engine_lost_timeout.
            facade.session._state.draining = True
            srv.health_state = pb.control_pb2.HEALTH_STATE_NOT_SERVING
            await asyncio.sleep(0.24)
            assert lost_calls == []
            assert facade._executor._fatal_error is None

            # Non-draining unhealthy state past engine_lost_timeout fires on_engine_lost.
            facade.session._state.draining = False
            for _ in range(30):
                if lost_calls:
                    break
                await asyncio.sleep(0.03)
            assert lost_calls == [facade]
            assert facade.check_health() is False
            assert facade._executor._fatal_error is not None
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_postproc_pool_drain_exit_marks_closed_and_rejects_new_submits() -> None:
    """Drain-loop exit (fatal sentinel or unexpected exception) closes the pool and rejects submits."""

    async def _run() -> None:
        # 1) Fatal worker init error sentinel without worker_id closes pool via drain loop.
        pool = PostprocPool(num_workers=1, start_method="fork")
        pool.start()
        try:
            sess = pool.open_session(handle=1)
            assert pool._out_queue is not None
            pool._out_queue.put(PostprocResult(handle=-1, is_final=True, error="worker init boom"))
            with pytest.raises(PostprocWorkerError, match="worker init boom"):
                await asyncio.wait_for(sess.__anext__(), timeout=5.0)
            if pool._drain_task is not None:
                await asyncio.wait_for(pool._drain_task, timeout=2.0)
            assert pool._closed is True
            with pytest.raises(PostprocWorkerError):
                pool.open_session(handle=2)
            with pytest.raises(PostprocWorkerError):
                pool._enqueue(PostprocWorkItem(handle=2, kind="step", payload="x"))
        finally:
            await pool.aclose()

        # 2) Unexpected exception raised out of _poll_out_queue exits _drain_loop and closes pool.
        pool_exc = PostprocPool(num_workers=1, start_method="fork")
        pool_exc.start()
        try:
            sess_exc = pool_exc.open_session(handle=10)
            pool_exc._poll_out_queue = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
                RuntimeError("simulated drain poll failure")
            )
            with pytest.raises(PostprocWorkerError, match="drain loop exited"):
                await asyncio.wait_for(sess_exc.__anext__(), timeout=5.0)
            if pool_exc._drain_task is not None:
                await asyncio.wait_for(pool_exc._drain_task, timeout=2.0)
            assert pool_exc._closed is True
            with pytest.raises(PostprocWorkerError):
                pool_exc.open_session(handle=11)
            with pytest.raises(PostprocWorkerError):
                pool_exc._enqueue(PostprocWorkItem(handle=11, kind="step", payload="x"))
        finally:
            await pool_exc.aclose()

    asyncio.run(_run())


def test_postproc_pool_pid_guards_stale_sentinel_and_post_fork_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale worker_pid sentinels are ignored and post-fork children cannot mutate parent pool."""

    async def _run() -> None:
        pp = PostprocPool(num_workers=2, start_method="fork")
        pp.start()
        try:
            assert pp._owner_pid == os.getpid()
            sess0 = pp.open_session(handle=0)
            sess1 = pp.open_session(handle=1)
            sess0.submit("ping0")
            sess1.submit("ping1")
            r0 = await asyncio.wait_for(sess0.__anext__(), timeout=5.0)
            r1 = await asyncio.wait_for(sess1.__anext__(), timeout=5.0)
            assert r0.output == "ping0" and r1.output == "ping1"

            # 1) Stale init-failure sentinel with mismatched worker_pid must NOT terminate worker 0.
            cur_pid0 = pp._procs[0].pid
            assert pp._out_queue is not None
            pp._out_queue.put(
                PostprocResult(
                    handle=-1,
                    is_final=True,
                    error="stale init failure",
                    worker_id=0,
                    worker_pid=(cur_pid0 or 0) + 999999,
                )
            )
            sess0.submit("after-stale")
            r0_after = await asyncio.wait_for(sess0.__anext__(), timeout=5.0)
            assert r0_after.output == "after-stale"
            assert pp._procs[0].pid == cur_pid0
            assert pp._procs[0].is_alive()

            # 2) Simulated post-fork child PID is blocked from open_session/open/_enqueue and
            #    aclose() detaches without terminating parent workers.
            real_pid = os.getpid()
            parent_procs = list(pp._procs)
            parent_in_queues = list(pp._in_queues)
            parent_out_queue = pp._out_queue
            parent_ctrl_queue = pp._ctrl_queue
            parent_drain_task = pp._drain_task
            monkeypatch.setattr(os, "getpid", lambda: real_pid + 12345)
            with pytest.raises(PostprocWorkerError, match="forked child"):
                pp.open_session(handle=2)
            with pytest.raises(PostprocWorkerError, match="forked child"):
                pp._enqueue(PostprocWorkItem(handle=0, kind="step", payload="from-child"))

            # Child aclose() must not kill parent-owned worker processes.
            await pp.aclose()
            assert pp._closed is True

            # Restore parent PID & handles BEFORE calling Process.is_alive() (multiprocessing
            # asserts self._parent_pid == os.getpid()), then confirm parent workers survived.
            monkeypatch.setattr(os, "getpid", lambda: real_pid)
            assert all(p.is_alive() for p in parent_procs)
            pp._closed = False
            pp._procs = parent_procs
            pp._in_queues = parent_in_queues
            pp._out_queue = parent_out_queue
            pp._ctrl_queue = parent_ctrl_queue
            pp._drain_task = parent_drain_task
            sess0.close()
            sess1.close()
        finally:
            await pp.aclose()

    asyncio.run(_run())


def test_pooled_pp_feed_skips_main_loop_detok_and_preserves_metrics_and_time_breakdown() -> None:
    """Pooled _pp_feed skips main event-loop _SeqDetokenizer while preserving metrics and breakdown."""

    class _StubPool:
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
        ) -> object:
            del postproc_params, num_prompt_tokens, stop_token_sequences
            q: asyncio.Queue[PPResult | None] = asyncio.Queue()
            asm = _WorkerResponseAssembler(
                sampling_params=sampling_params,
                tokenizer=MockTokenizer(),
                num_outputs=num_outputs,
                engine_stop_texts=engine_stop_texts,
            )
            mt = list(max_tokens) if isinstance(max_tokens, (list, tuple)) else [None] * num_outputs
            steps = StepJoiner(asm, mt)

            class _Sess:
                def send(self, ev: object) -> None:
                    changed = steps.apply(ev)  # type: ignore[arg-type]
                    done = asm.finished
                    if done or (streaming and changed):
                        q.put_nowait(
                            PPResult(
                                request_id,
                                {
                                    "text": asm.outputs[0].text,
                                    "ids": list(asm.outputs[0].token_ids),
                                },
                                done,
                            )
                        )
                        if done:
                            q.put_nowait(None)

                def close(self, reason: str = "done") -> None:
                    del reason
                    q.put_nowait(None)

                async def __aiter__(self) -> AsyncIterator[PPResult]:
                    while True:
                        item = await q.get()
                        if item is None:
                            return
                        yield item

            return _Sess()

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockEngineGrpcServer(capabilities=caps)
        cancels: list[tuple[object, object]] = []

        async def handler(
            req: pb.request_pb2.Request,
            ack: pb.session_pb2.SubmitAck | None,
            send_msg: object,
            frame_seq_ref: list[int],
        ) -> None:
            tb = pb.output_pb2.TimeBreakdown(
                steps=[
                    pb.output_pb2.StepTiming(
                        iter=1,
                        forward_start_us=1000,
                        forward_end_us=2000,
                        sample_start_us=2000,
                        sample_end_us=2500,
                        gpu_forward_ms=0.8,
                        gpu_sample_ms=0.2,
                        token_us=2600,
                    )
                ],
                ctx_chunks=[
                    pb.output_pb2.StepTiming(
                        forward_start_us=100,
                        forward_end_us=400,
                        sample_start_us=0,
                        sample_end_us=0,
                        gpu_forward_ms=0.25,
                        token_us=450,
                    ),
                    pb.output_pb2.StepTiming(
                        forward_start_us=500,
                        forward_end_us=900,
                        sample_start_us=900,
                        sample_end_us=1000,
                        gpu_forward_ms=0.35,
                        gpu_sample_ms=0.05,
                        token_us=1000,
                    ),
                ],
                ctx_gpu_forward_ms=0.6,
                ctx_gpu_sample_ms=0.05,
            )
            frame_seq_ref[0] += 1
            f1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[10, 11, 12, 2],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=2, completion_tokens=4, cached_tokens=1
                                ),
                                timing=pb.output_pb2.RequestTiming(
                                    host_accept_ns=1000,
                                    first_scheduled_us=200,
                                    first_token_us=1000,
                                    last_token_us=3000,
                                    first_iter=1,
                                    last_iter=2,
                                ),
                                time_breakdown=tb,
                            )
                        ),
                    )
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f1))  # type: ignore[operator]

        srv.custom_request_handler = handler  # type: ignore[assignment]
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        facade.postproc_pool = _StubPool()  # type: ignore[assignment]
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            prom = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
                streaming=True,
                return_time_breakdown=True,
                _postproc_params=object(),
            )
            assert prom._detoks == {}
            assert prom._stream is not None
            orig_cancel = prom._stream.cancel
            prom._stream.cancel = (  # type: ignore[method-assign]
                lambda *a, **kw: (cancels.append((a, kw)), orig_cancel(*a, **kw))
            )

            res = await prom.aresult()
            assert res._detoks == {}
            assert res._stream_finished is True
            assert res.outputs[0].finish_reason == "stop"
            assert res.outputs[0].request_perf_metrics is not None
            assert res.metrics_dict
            assert res.candidate_metrics
            assert res.outputs[0]._postprocess_result["text"] == "Hello world"  # type: ignore[index]

            tbm = res.time_breakdown_metrics
            assert tbm is not None
            assert "step_metrics" in tbm and len(tbm["step_metrics"]) == 1
            step0 = tbm["step_metrics"][0]
            assert step0["iter"] == 1
            assert step0["gpu_forward_time"] == pytest.approx(0.8)
            assert step0["gpu_sample_time"] == pytest.approx(0.2)
            assert step0["forward_end_time"] - step0["forward_start_time"] == pytest.approx(0.001)
            assert "ctx_chunk_metrics" in tbm and len(tbm["ctx_chunk_metrics"]) == 2
            assert tbm["ctx_chunk_metrics"][0]["sample_start_time"] is None
            assert tbm["ctx_chunk_metrics"][0]["sample_end_time"] is None
            assert tbm["ctx_chunk_metrics"][1]["sample_start_time"] is not None
            assert tbm["ctx_gpu_forward_time"] == pytest.approx(0.6)
            assert tbm["ctx_gpu_sample_time"] == pytest.approx(0.05)
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_facade_media_references_image_embeds_and_kv_events_buffer_maxlen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media_references returns None for image_embeds when preprocessed supported; kv buffer bounded."""
    # 1) media_references() returns None for image_embeds when PREPROCESSED + precomputed_embeddings
    caps = make_full_capabilities()
    facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
    facade._capabilities = CapabilityCache(caps)

    msgs_embeds = (
        m
        for m in [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_embeds", "image_embeds": {"data": "AAAA"}},
                ],
            }
        ]
    )
    assert facade.media_references(msgs_embeds) is None

    # Regular image_url still extracts media references from a single-pass generator.
    seen_messages: list[object] = []

    def _fake_chat_media_refs(msgs: object) -> dict[str, list[str]]:
        seen_messages.extend(msgs)  # type: ignore[arg-type]
        return {"image": ["https://example.com/a.jpg"]}

    monkeypatch.setattr(facade_mod, "chat_media_references", _fake_chat_media_refs)
    msgs_url = (
        m
        for m in [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}}
                ],
            }
        ]
    )
    assert facade.media_references(msgs_url) == {"image": ["https://example.com/a.jpg"]}
    assert len(seen_messages) == 1

    # When precomputed_embeddings is unsupported, chat_media_references rejects image_embeds.
    monkeypatch.setattr(facade_mod, "chat_media_references", chat_media_references)
    caps_media_only = make_full_capabilities()
    caps_media_only.mm.precomputed_embeddings = False
    facade._capabilities = CapabilityCache(caps_media_only)
    with pytest.raises(ValueError, match="image_embeds"):
        facade.media_references(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_embeds", "image_embeds": {"data": "AAAA"}},
                    ],
                }
            ]
        )

    # 2) _kv_events_buffer is bounded by _KV_EVENTS_BUFFER_MAXLEN.
    assert facade._kv_events_buffer.maxlen == facade_mod._KV_EVENTS_BUFFER_MAXLEN
    maxlen = facade._kv_events_buffer.maxlen
    assert maxlen is not None and maxlen > 0
    facade._kv_events_buffer.extend({"event_id": i} for i in range(maxlen + 10))
    assert len(facade._kv_events_buffer) == maxlen
    assert facade._kv_events_buffer[0]["event_id"] == 10
    assert facade._kv_events_buffer[-1]["event_id"] == maxlen + 9


# ============================================================================
# 6. Regression tests for R1 C4-facade, C5-postproc-detok & C7-openai-responses
# ============================================================================


def test_facade_deferred_same_turn_abort_ensure_submitted_and_blob_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-C044, R1-C045, R1-C054: same-turn abort cleanup, clean StopAsyncIteration, blob release."""
    monkeypatch.setattr(wire_codec, "_shm_root_dir", lambda: tmp_path)

    async def _run() -> None:
        destroyed_events: list[object] = []
        released_handles: list[int] = []
        released_shm: list[tuple[int, bool]] = []
        released_remote: list[int] = []
        released_blob_batches: list[list[int]] = []

        class _FakeBlobClient(BlobClient):
            def __init__(self) -> None:
                super().__init__(None)  # type: ignore[arg-type]

            async def release_blobs(
                self,
                *,
                blob_ids: list[int] | None = None,
                handles: list[int] | None = None,
                timeout: float | None = None,
            ) -> int:
                del handles, timeout
                if blob_ids:
                    released_blob_batches.append(list(blob_ids))
                return len(blob_ids or ())

        class _FakeStream:
            def __init__(self, handle: int) -> None:
                self.handle = handle
                self.cancelled = False
                self.done = False

            def cancel(self, reason: int = 0) -> None:
                del reason
                self.cancelled = True
                self.done = True

        class _FakeSession:
            connected = True
            limits = pb.session_pb2.SessionLimits(max_request_bytes=1024 * 1024)

            def release_allocated_handle(self, handle: int) -> None:
                released_handles.append(handle)

            def release_handle_shm_cleanup(self, handle: int, *, cleanup: bool = True) -> None:
                released_shm.append((handle, cleanup))
                if cleanup:
                    blob_client.cleanup_handle_shm(handle)

            def release_deferred_remote_blobs(self, handle: int) -> None:
                released_remote.append(handle)

        blob_client = _FakeBlobClient()
        sess = _FakeSession()
        facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=MockTokenizer())
        facade._session = sess  # type: ignore[assignment]
        facade._blob_client = blob_client

        # 1) R1-C044: same-turn abort() before deferred task steps releases handle, SHM, keepalives.
        ka_same = wire_codec._CudaIpcEventKeepalive(destroyed_events.append, "ev-same-turn")
        shm_same = wire_codec.write_shm_bytes(b"same-turn-shm")
        shm_same_path = wire_codec._shm_path_for_name(shm_same.name)
        blob_client.register_owned_shm(shm_same, handle=91)
        entered = False

        async def _never_steps() -> tuple[MappedRequest, _FakeStream]:
            nonlocal entered
            entered = True
            await asyncio.sleep(10.0)
            req = pb.request_pb2.Request(handle=91, prompt_tokens=[1, 2])
            return MappedRequest(request=req, stop_sequence_entries=[]), _FakeStream(91)

        out_same = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-same-turn-abort",
            prompt_token_ids=[1, 2],
            sampling_params=SimpleSP(),
            mapped=None,
            stream=None,
            deferred_submit_coro=_never_steps(),  # type: ignore[arg-type]
            deferred_handle=91,
            deferred_keepalives=[ka_same],
        )
        # Abort synchronously on the same event-loop turn before _never_steps enters.
        out_same.abort()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert entered is False
        assert 91 in released_handles
        assert (91, True) in released_shm
        assert 91 in released_remote
        assert not shm_same_path.exists()
        assert "ev-same-turn" in destroyed_events

        # 2) R1-C045: abort() while consumer awaits _ensure_submitted() yields StopAsyncIteration,
        #    not a spurious CancelledError into the uncancelled consumer task.
        upload_started = asyncio.Event()

        async def _slow_upload() -> tuple[MappedRequest, _FakeStream]:
            upload_started.set()
            await asyncio.sleep(10.0)
            req = pb.request_pb2.Request(handle=92, prompt_tokens=[1, 2])
            return MappedRequest(request=req, stop_sequence_entries=[]), _FakeStream(92)

        out_wait = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-abort-during-upload",
            prompt_token_ids=[1, 2],
            sampling_params=SimpleSP(),
            mapped=None,
            stream=None,
            deferred_submit_coro=_slow_upload(),  # type: ignore[arg-type]
            deferred_handle=92,
        )

        async def _consume() -> list[object]:
            items: list[object] = []
            async for chunk in out_wait:
                items.append(chunk)
            return items

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(upload_started.wait(), timeout=2.0)
        out_wait.abort()
        collected = await asyncio.wait_for(consumer, timeout=2.0)
        assert collected == []
        assert out_wait.finished is True
        assert out_wait.error is None
        assert 92 in released_handles

        # 3) R1-C054: uploaded_blob_ids are released on request completion and abort (idempotently).
        req_blob = pb.request_pb2.Request(handle=93, prompt_tokens=[1, 2])
        mapped_blob = MappedRequest(
            request=req_blob,
            stop_sequence_entries=[],
            uploaded_blob_ids=[501, 502],
        )
        out_blob = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-blob-finalize",
            prompt_token_ids=[1, 2],
            sampling_params=SimpleSP(),
            mapped=mapped_blob,
            stream=_FakeStream(93),  # type: ignore[arg-type]
        )
        out_blob._finalize_request()
        await asyncio.sleep(0.02)
        assert released_blob_batches == [[501, 502]]
        assert mapped_blob.uploaded_blob_ids == []

        req_blob_abort = pb.request_pb2.Request(handle=94, prompt_tokens=[1, 2])
        mapped_blob_abort = MappedRequest(
            request=req_blob_abort,
            stop_sequence_entries=[],
            uploaded_blob_ids=[601],
        )
        out_blob_abort = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-blob-abort",
            prompt_token_ids=[1, 2],
            sampling_params=SimpleSP(),
            mapped=mapped_blob_abort,
            stream=_FakeStream(94),  # type: ignore[arg-type]
        )
        out_blob_abort.abort()
        await asyncio.sleep(0.02)
        assert released_blob_batches == [[501, 502], [601]]
        assert mapped_blob_abort.uploaded_blob_ids == []

    asyncio.run(_run())


def test_facade_thinking_budget_exact_terminal_and_continuation_guards() -> None:
    """R1-C046 & R1-C048: ignore exact-budget terminal triggers; enforce disagg MM and seq bounds."""

    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(
            vocab_size=len(tok),
            eos_token_ids=[2],
            bos_token_id=1,
            max_seq_len=6,
        )
        caps.model.chunked_prefill = False
        caps.model.max_num_tokens = 6
        srv = MockEngineGrpcServer(capabilities=caps)
        submitted_reqs: list[pb.request_pb2.Request] = []

        async def _exact_terminal_handler(
            req: pb.request_pb2.Request,
            ack: pb.session_pb2.SubmitAck | None,
            send_msg: object,
            frame_seq_ref: list[int],
        ) -> None:
            submitted_reqs.append(req)
            frame_seq_ref[0] += 1
            # Prompt has [1, 18] (<think>); 2 reasoning tokens [10, 2] reach budget=2 with
            # overshoot_tokens=0 and terminal FINISH_REASON_END_ID -> must NOT continue.
            f = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[10, 2],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                engine_request_id=req.handle + 1,
                                prompt_len=len(req.prompt_tokens),
                                max_tokens=5,
                            ),
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=len(req.prompt_tokens),
                                    completion_tokens=2,
                                    cached_tokens=0,
                                )
                            ),
                        ),
                    )
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f))  # type: ignore[operator]

        srv.custom_request_handler = _exact_terminal_handler  # type: ignore[assignment]
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=False,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            assert facade._session is not None

            # 1) R1-C046: Exact-budget (overshoot=0) END_ID terminates without continuation.
            handle1 = facade._session.allocate_handle()
            req1 = pb.request_pb2.Request(
                handle=handle1,
                request_id="req-exact-eos",
                prompt_tokens=[1, 18],
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=5),
            )
            mapped1 = MappedRequest(
                request=req1,
                stop_sequence_entries=[],
                thinking_budget_spec=ThinkingBudgetSpec(
                    budget=2, start_tokens=(18,), end_tokens=(19,)
                ),
            )
            stream1 = facade._session.submit(req1, validate=False)
            out1 = ServeEngineRequestOutput(
                facade=facade,
                request_id="req-exact-eos",
                prompt_token_ids=[1, 18],
                sampling_params=SimpleSP(max_tokens=5),
                mapped=mapped1,
                stream=stream1,
                streaming=False,
            )
            res1 = await out1.aresult()
            assert len(submitted_reqs) == 1
            assert res1.outputs[0].finish_reason == "stop"
            assert res1.outputs[0].stop_reason is None
            assert res1.outputs[0].token_ids == [10, 2]

            # 2) R1-C048: Continuation whose prompt hits eff_prompt_len == max_seq_len finishes
            #    cleanly with finish_reason="length" instead of submitting a failing continuation.
            submitted_reqs.clear()

            async def _boundary_handler(
                req: pb.request_pb2.Request,
                ack: pb.session_pb2.SubmitAck | None,
                send_msg: object,
                frame_seq_ref: list[int],
            ) -> None:
                submitted_reqs.append(req)
                frame_seq_ref[0] += 1
                # prompt=[1, 10, 18] (len 3, ends with <think>) + 2 reasoning tokens [11, 12]
                # + end_token [19] -> continuation prompt len == 6 == max_seq_len.
                f = wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=req.handle,
                            seq=0,
                            tokens=[11, 12],
                            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                            row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                            extra=pb.output_pb2.RowExtra(
                                prompt_info=pb.output_pb2.PromptInfo(
                                    engine_request_id=req.handle + 1,
                                    prompt_len=len(req.prompt_tokens),
                                    max_tokens=10,
                                )
                            ),
                        )
                    ],
                    frame_seq=frame_seq_ref[0],
                    iter_first=1,
                    acks=[ack] if ack is not None else (),
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=f))  # type: ignore[operator]

            srv.custom_request_handler = _boundary_handler  # type: ignore[assignment]
            handle2 = facade._session.allocate_handle()
            req2 = pb.request_pb2.Request(
                handle=handle2,
                request_id="req-exact-max-seq",
                prompt_tokens=[1, 10, 18],
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=10),
            )
            mapped2 = MappedRequest(
                request=req2,
                stop_sequence_entries=[],
                thinking_budget_spec=ThinkingBudgetSpec(
                    budget=2, start_tokens=(18,), end_tokens=(19,)
                ),
            )
            stream2 = facade._session.submit(req2, validate=False)
            out2 = ServeEngineRequestOutput(
                facade=facade,
                request_id="req-exact-max-seq",
                prompt_token_ids=[1, 10, 18],
                sampling_params=SimpleSP(max_tokens=10),
                mapped=mapped2,
                stream=stream2,
                streaming=False,
            )
            res2 = await out2.aresult()
            assert len(submitted_reqs) == 1
            assert res2.outputs[0].finish_reason == "length"
            assert res2.outputs[0].token_ids == [11, 12, 19]

            # 3) R1-C048: eff_prompt_len > max_seq_len raises ValueError (CONTEXT_TOO_LONG).
            submitted_reqs.clear()
            handle3 = facade._session.allocate_handle()
            req3 = pb.request_pb2.Request(
                handle=handle3,
                request_id="req-over-max-seq",
                prompt_tokens=[1, 10, 10, 18],
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=10),
            )
            mapped3 = MappedRequest(
                request=req3,
                stop_sequence_entries=[],
                thinking_budget_spec=ThinkingBudgetSpec(
                    budget=2, start_tokens=(18,), end_tokens=(19,)
                ),
            )
            stream3 = facade._session.submit(req3, validate=False)
            out3 = ServeEngineRequestOutput(
                facade=facade,
                request_id="req-over-max-seq",
                prompt_token_ids=[1, 10, 10, 18],
                sampling_params=SimpleSP(max_tokens=10),
                mapped=mapped3,
                stream=stream3,
                streaming=False,
            )
            with pytest.raises(ValueError, match="max_seq_len"):
                await out3.aresult()
            assert len(submitted_reqs) == 1

            # 4) R1-C048: PHASE_GENERATION_ONLY with disaggregated MM state without local mm is
            #    rejected by _has_disagg_multimodal_without_local_mm.
            gen_req = pb.request_pb2.Request(
                handle=1,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                prompt_tokens=[1, 18, 10],
            )
            disagg_mm_dp = types.SimpleNamespace(
                request_type="generation_only",
                multimodal_positions=[1],
                multimodal_lengths=[2],
            )
            assert facade_mod._has_disagg_multimodal_without_local_mm(gen_req, disagg_mm_dp) is True
            assert facade_mod._has_disagg_multimodal_without_local_mm(gen_req, None) is False
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_facade_stop_precedence_context_logits_pool_bypass_and_pp_feed_cancel() -> None:
    """R1-C047, R1-C056, R1-C057: _pp_feed cancels stream on error; context_logits bypasses pool; stop parity."""

    async def _run() -> None:
        tok = MockTokenizer()
        facade = ServeEngineLLM(endpoint="127.0.0.1:0", tokenizer=tok)

        # 1) R1-C056: return_context_logits=True bypasses PostprocPool.
        class _DummyPool:
            _closed = False

            def open(self, *_a: object, **_kw: object) -> object:
                return object()

        facade.postproc_pool = _DummyPool()  # type: ignore[assignment]
        out_ctx = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-ctx-logits",
            prompt_token_ids=[1, 10],
            sampling_params=SimpleSP(return_context_logits=True),
            mapped=None,
            stream=None,
            _postproc_params=object(),
        )
        assert out_ctx.uses_postproc_pool is False

        # Non-streaming final pooled choice receives avg_decoded_tokens_per_iter fallback patch.
        out_avg = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-avg-patch",
            prompt_token_ids=[1, 10],
            sampling_params=SimpleSP(),
            mapped=None,
            stream=None,
            streaming=False,
        )
        out_avg.avg_decoded_tokens_per_iter = 2.5
        choice_obj = types.SimpleNamespace(avg_decoded_tokens_per_iter=None)
        chunks_obj = types.SimpleNamespace(choices=[choice_obj])
        out_avg._pp_results = asyncio.Queue()
        out_avg._pp_results.put_nowait(PPResult("req-avg-patch", chunks_obj, is_final=True))
        out_avg._stream = types.SimpleNamespace(handle=1, cancel=lambda **_kw: None)  # type: ignore[assignment]
        await out_avg.__anext__()
        assert choice_obj.avg_decoded_tokens_per_iter == pytest.approx(2.5)

        # 2) R1-C047: _pp_feed general exception cancels active stream and avoids masking _raw._failed.
        stream_cancels: list[int] = []

        class _SingleRowStream:
            handle = 77

            def __init__(self) -> None:
                self._sent = False

            def cancel(self, reason: int = 0) -> None:
                stream_cancels.append(reason)

            def __aiter__(self) -> _SingleRowStream:
                return self

            async def __anext__(self) -> object:
                if self._sent:
                    raise StopAsyncIteration
                self._sent = True
                return types.SimpleNamespace(
                    seq=0,
                    tokens=[10],
                    all_token_ids=[10],
                    replace_from=wire_codec.NO_REPLACE_FROM,
                    finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                    stop_index=-1,
                    is_seq_final=False,
                    is_request_done=False,
                    cached_tokens=0,
                    ctx_chunks=None,
                    prompt_info=None,
                    prompt_logprobs=None,
                    lp_sampled=None,
                    lp_rank=None,
                    lp_topk=None,
                    tensors=(),
                    handoff=None,
                    final_info=None,
                    time_breakdown=None,
                    cum_logprob=None,
                    decoding_iter=1,
                    avg_decoded_tokens_per_iter=None,
                )

        class _FailingPPSession:
            def __init__(self, *, raw_failed: bool) -> None:
                self._raw = types.SimpleNamespace(_failed=raw_failed)
                self.closed_reasons: list[str] = []

            def send(self, _ev: object) -> None:
                raise PostprocWorkerError("worker died")

            def close(self, reason: str = "done") -> None:
                self.closed_reasons.append(reason)

        out_feed = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-feed-err",
            prompt_token_ids=[1, 10],
            sampling_params=SimpleSP(),
            mapped=None,
            stream=_SingleRowStream(),  # type: ignore[arg-type]
            streaming=True,
        )
        out_feed._pp_session = _FailingPPSession(raw_failed=True)  # type: ignore[assignment]
        out_feed._pp_results = asyncio.Queue()
        await out_feed._pp_feed()
        assert stream_cancels == [pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED]
        assert out_feed._stream_finished is True
        # When raw_sess._failed is already True, _pp_feed does not mask the real worker error.
        assert out_feed._pp_results.empty()

        # 3) R1-C057: In-process _apply_decoded_row stop_reason precedence & text restoration parity.
        # (a) Text stop match takes precedence over FINISH_REASON_END_ID and skips _omit_chat_eos.
        req_eos_stop = pb.request_pb2.Request(
            handle=10,
            prompt_tokens=[1],
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
        )
        mapped_eos_stop = MappedRequest(
            request=req_eos_stop,
            stop_sequence_entries=[("wor", (12,))],
        )
        sp_omit = types.SimpleNamespace(
            end_id=2,
            pad_id=0,
            max_tokens=8,
            n=1,
            best_of=1,
            use_beam_search=False,
            stop=["wor"],
            include_stop_str_in_output=False,
            detokenize=True,
            skip_special_tokens=False,
            spaces_between_special_tokens=True,
            _omit_chat_eos=True,
        )
        out_eos_stop = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-stop-over-eos",
            prompt_token_ids=[1],
            sampling_params=sp_omit,
            mapped=mapped_eos_stop,
            stream=None,
            streaming=False,
        )
        row_eos_stop = types.SimpleNamespace(
            seq=0,
            tokens=[10, 11, 12, 2],
            all_token_ids=[10, 11, 12, 2],
            replace_from=wire_codec.NO_REPLACE_FROM,
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            stop_index=-1,
            is_seq_final=True,
            is_request_done=True,
            cached_tokens=0,
            ctx_chunks=None,
            prompt_info=None,
            prompt_logprobs=None,
            lp_sampled=None,
            lp_rank=None,
            lp_topk=None,
            tensors=(),
            handoff=None,
            final_info=None,
            time_breakdown=None,
            cum_logprob=None,
            decoding_iter=1,
            avg_decoded_tokens_per_iter=None,
        )
        out_eos_stop._apply_decoded_row(row_eos_stop)  # type: ignore[arg-type]
        assert out_eos_stop.outputs[0].text == "Hello "
        assert out_eos_stop.outputs[0].finish_reason == "stop"
        assert out_eos_stop.outputs[0].stop_reason == "wor"
        # _omit_chat_eos did not fire because stop-string match won over EOS.
        assert out_eos_stop.outputs[0].token_ids == [10, 11, 12, 2]

        # (b) FINISH_REASON_CANCELLED restores full decoded text even if detok.finish() hit a stop str.
        out_cancel_restore = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-cancel-restore",
            prompt_token_ids=[1],
            sampling_params=SimpleSP(stop=["wor"], include_stop_str_in_output=False),
            mapped=mapped_eos_stop,
            stream=None,
            streaming=False,
        )
        row_cancelled = types.SimpleNamespace(**vars(row_eos_stop))
        row_cancelled.finish = pb.common_pb2.FINISH_REASON_CANCELLED
        out_cancel_restore._apply_decoded_row(row_cancelled)  # type: ignore[arg-type]
        assert out_cancel_restore.outputs[0].finish_reason == "cancelled"
        assert out_cancel_restore.outputs[0].text == "Hello world"

        # (c) FINISH_REASON_STOP_SEQUENCE matching integer stop_token_id with include_stop=True
        #     restores full decoded text rather than leaving it cut at a stop string.
        mapped_int_stop = MappedRequest(
            request=req_eos_stop,
            stop_sequence_entries=[("wor", (12,)), (13, (13,))],
        )
        out_int_stop = ServeEngineRequestOutput(
            facade=facade,
            request_id="req-int-stop-restore",
            prompt_token_ids=[1],
            sampling_params=SimpleSP(
                stop=["wor"], stop_token_ids=[13], include_stop_str_in_output=True
            ),
            mapped=mapped_int_stop,
            stream=None,
            streaming=False,
        )
        row_int_stop = types.SimpleNamespace(**vars(row_eos_stop))
        row_int_stop.tokens = [10, 11, 12, 13]
        row_int_stop.all_token_ids = [10, 11, 12, 13]
        row_int_stop.finish = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
        row_int_stop.stop_index = 1
        out_int_stop._apply_decoded_row(row_int_stop)  # type: ignore[arg-type]
        assert out_int_stop.outputs[0].finish_reason == "stop"
        assert out_int_stop.outputs[0].stop_reason == 13
        assert out_int_stop.outputs[0].text == "Hello world!"

    asyncio.run(_run())


def test_facade_reconnect_mismatch_closes_session_kv_restart_and_extract_mm() -> None:
    """R1-C055, R1-C058, R1-C061: reconnect mismatch teardown + generate guard, kv restart, MM preprocess."""

    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        # Start with KV events mode PULL so initial _kv_event_subscriber_loop exits immediately.
        caps.kv.events.mode = pb.capabilities_pb2.KV_EVENTS_MODE_PULL
        srv = MockEngineGrpcServer(capabilities=caps)
        endpoint = await srv.start()
        lost_calls: list[ServeEngineLLM] = []
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=True,
            health_poll_interval=0.03,
            engine_lost_timeout=0.5,
            on_engine_lost=lost_calls.append,
        )
        try:
            await facade.start(
                wait_ready=True, start_health_watcher=False, subscribe_kv_events=True
            )
            assert facade._kv_events_task is not None
            await asyncio.wait_for(facade._kv_events_task, timeout=2.0)
            assert facade._kv_events_task.done()

            # 1) R1-C061: After reconnect to an engine now advertising PUSH KV events,
            #    _on_session_reconnected() creates a fresh running _kv_events_task.
            srv.capabilities.kv.events.mode = pb.capabilities_pb2.KV_EVENTS_MODE_PUSH
            old_task = facade._kv_events_task
            await facade._on_session_reconnected()
            assert facade._kv_events_task is not None
            assert facade._kv_events_task is not old_task

            # 2) R1-C058: Post-reconnect tokenizer mismatch closes the reconnected SessionClient,
            #    marks engine lost, and blocks subsequent generate_async / agenerate calls.
            assert facade._session is not None
            srv.capabilities.tokenizer.vocab_size = len(tok) + 100
            facade._session._connected = False
            watch_task = asyncio.create_task(facade._watch_health())
            await asyncio.wait_for(watch_task, timeout=3.0)
            assert lost_calls == [facade]
            assert facade._session.connected is False
            assert facade._executor._fatal_error is not None
            with pytest.raises(EngineUnavailableError):
                facade.generate_async({"prompt_token_ids": [1, 10]}, sampling_params=SimpleSP())
            with pytest.raises(EngineUnavailableError):
                await facade.agenerate({"prompt_token_ids": [1, 10]}, sampling_params=SimpleSP())
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())

    # 3) R1-C055: _extract_prompt_tokens routes prompt_token_ids+decoded MM and multi_modal_embeddings
    #    through input_processor (attach_multimodal_embeddings + hashing wrapper) and strips consumed keys.
    attach_calls: list[tuple[object, object]] = []
    call_inputs: list[object] = []

    class _FakeMMProcessor:
        multimodal_hashing_supported = False

        def get_vocab_size(self) -> int | None:
            return None

        def get_mm_token_ids(self) -> None:
            return None

        def get_mm_special_token_ids(self) -> None:
            return None

        def attach_multimodal_embeddings(
            self, inputs: object, mm_embed_info: object, sampling_params: object
        ) -> tuple[list[int], dict[str, object]]:
            del sampling_params
            attach_calls.append((inputs, mm_embed_info))
            return [1, 10, 99, 99], {"multimodal_data": {"image": {"embeddings": [[0.1, 0.2]]}}}

        def __call__(
            self, inputs: object, sampling_params: object
        ) -> tuple[list[int], dict[str, object]]:
            del sampling_params
            call_inputs.append(inputs)
            return [1, 10, 20, 21], {
                "multimodal_data": {"image": {"pixel_values": [1.0, 2.0]}},
                "multimodal_input": {"positions": [2], "lengths": [2]},
            }

    facade_mm = ServeEngineLLM(
        endpoint="127.0.0.1:0",
        tokenizer=MockTokenizer(),
        input_processor=_FakeMMProcessor(),
    )
    # prompt_token_ids + decoded (non-str/bytes) multi_modal_data must NOT take early return.
    fake_pil_image = object()
    ids_img, _enc, mm_img = facade_mm._extract_prompt_tokens(
        {"prompt_token_ids": [1, 10], "multi_modal_data": {"image": [fake_pil_image]}},
        SimpleSP(),
    )
    assert len(call_inputs) == 1
    assert ids_img == [1, 10, 20, 21]
    assert mm_img is not None
    assert "multi_modal_data" not in mm_img
    assert mm_img["mode"] == "preprocessed"
    assert mm_img["positions"] == [2]

    # prompt_token_ids + multi_modal_embeddings calls attach_multimodal_embeddings & drops raw key.
    embed_payload = {"image": [object()]}
    ids_emb, _enc_e, mm_emb = facade_mm._extract_prompt_tokens(
        {"prompt_token_ids": [1, 10], "multi_modal_embeddings": embed_payload},
        SimpleSP(),
    )
    assert len(attach_calls) == 1
    assert attach_calls[0][1] is embed_payload
    assert ids_emb == [1, 10, 99, 99]
    assert mm_emb is not None
    assert "multi_modal_embeddings" not in mm_emb
    assert mm_emb["mode"] == "preprocessed"
    assert "multimodal_data" in mm_emb

    # Raw URL media still takes the fast path without invoking local input_processor.
    call_inputs.clear()
    ids_url, _enc_u, mm_url = facade_mm._extract_prompt_tokens(
        {"prompt_token_ids": [1, 10], "multi_modal_data": {"image": ["https://example.com/a.jpg"]}},
        SimpleSP(),
    )
    assert call_inputs == []
    assert ids_url == [1, 10]
    assert mm_url is not None and mm_url["multi_modal_data"] == {
        "image": ["https://example.com/a.jpg"]
    }


def test_postproc_pool_r1_fixes_delivery_cancel_aclose_stepjoiner_metrics_and_start_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover PostprocPool delivery races, cancel PPClose, concurrent aclose, and metrics."""
    tok = MockTokenizer()

    # 1) R1-C067: StepJoiner.release() clamps watermarks after multi-token stop trimming.
    asm_sj = _WorkerResponseAssembler(
        sampling_params=SimpleSP(max_tokens=3, logprobs=1),
        tokenizer=tok,
        num_outputs=1,
    )
    joiner = StepJoiner(asm_sj, [3])
    assert (
        joiner.apply(
            PPTokenDelta(
                output_index=0,
                token_ids=(10, 11),
                logprobs=(
                    PPTokenLogprob(10, -0.1, 1, ()),
                    PPTokenLogprob(11, -0.2, 1, ()),
                ),
            )
        )
        is True
    )
    assert (
        joiner.apply(
            PPTokenDelta(
                output_index=0,
                token_ids=(14,),
                logprobs=(PPTokenLogprob(14, -0.3, 1, ()),),
            )
        )
        is False
    )
    assert joiner.has_held is True
    assert (
        joiner.apply(
            PPOutputFinished(
                output_index=0,
                reason="stop",
                stop_text=" Hello STOP",
                stop_token_ids=(10, 11, 14),
            )
        )
        is True
    )
    out0 = asm_sj.outputs[0]
    assert out0.token_ids == []
    assert out0._last_text_len <= len(out0.text)
    assert out0._last_token_ids_len <= len(out0.token_ids)
    assert out0._last_logprobs_len <= len(out0.logprobs)

    # 2) R1-C070: intermediate cached_tokens and avg_decoded_tokens_per_iter propagate through
    #    PPPromptInfo, PPTokenDelta, PPOutputFinished into PostprocResultView.
    seen_metrics: list[tuple[int, float | None]] = []

    def _capture_metrics(result: object, _args: object) -> str:
        seen_metrics.append(
            (
                int(getattr(result, "cached_tokens", 0)),
                getattr(result, "avg_decoded_tokens_per_iter", None),
            )
        )
        return "chunk"

    open_metrics = PPOpen(
        request_id="req-r1-c070",
        streaming=True,
        n=1,
        post_processor="tensorrt_llm.serve.postprocess_handlers.completion_stream_post_processor",
        postproc_args=types.SimpleNamespace(tokenizer=None, num_prompt_tokens=4),
        detok=DetokOptions(),
        num_prompt_tokens=4,
        sampling_params=SimpleSP(max_tokens=8),
    )
    rec = _RequestRecord(open_metrics, tok, hook=None)
    rec.post_processor = _capture_metrics
    rec.on_event(PPPromptInfo(cached_tokens=6))
    assert rec.result.cached_tokens == 6
    res_step = rec.on_event(
        PPTokenDelta(
            output_index=0,
            token_ids=(10,),
            cached_tokens=6,
            avg_decoded_tokens_per_iter=1.75,
        )
    )
    assert res_step is not None and res_step.is_final is False
    assert seen_metrics[-1] == (6, pytest.approx(1.75))
    res_fin = rec.on_event(
        PPOutputFinished(
            output_index=0,
            reason="stop",
            eos_token_id=2,
            usage=PPUsage(prompt_tokens=10, completion_tokens=1, cached_prompt_tokens=None),
            avg_decoded_tokens_per_iter=2.25,
        )
    )
    assert res_fin is not None and res_fin.is_final is True
    # Preserves earlier cached_tokens when PPUsage.cached_prompt_tokens is None and updates avg.
    assert seen_metrics[-1] == (6, pytest.approx(2.25))

    async def _run_async() -> None:
        # 3) R1-C064: Early final or error delivery on PostprocSession makes late
        #    _ProtocolPostprocSession.send() a silent no-op instead of raising spurious error.
        enqueued: list[PostprocWorkItem] = []

        class _StubPool:
            def __init__(self) -> None:
                self._sessions: dict[object, PostprocSession] = {}

            def _enqueue(self, item: PostprocWorkItem) -> None:
                if item.handle not in self._sessions:
                    raise PostprocWorkerError(f"session {item.handle!r} missing")
                enqueued.append(item)

        pool_stub = _StubPool()
        raw_ok = PostprocSession(pool=pool_stub, handle="req-early-final")  # type: ignore[arg-type]
        pool_stub._sessions["req-early-final"] = raw_ok
        proto_ok = _ProtocolPostprocSession(pool_stub, "req-early-final", raw_ok, streaming=True)  # type: ignore[arg-type]
        raw_ok._deliver(
            PostprocResult(
                handle="req-early-final",
                output=PPResult("req-early-final", "final-chunk", is_final=True),
                is_final=True,
            )
        )
        pool_stub._sessions.pop("req-early-final", None)
        assert raw_ok._closed is True and raw_ok._final_delivered is True
        # Producer sending after early final must NOT hit _enqueue() / raise PostprocWorkerError.
        proto_ok.send(PPTokenDelta(output_index=0, token_ids=(11,)))
        items_ok = [it async for it in proto_ok]
        assert len(items_ok) == 1 and items_ok[0].chunks == "final-chunk"

        raw_err = PostprocSession(pool=pool_stub, handle="req-early-err")  # type: ignore[arg-type]
        pool_stub._sessions["req-early-err"] = raw_err
        proto_err = _ProtocolPostprocSession(pool_stub, "req-early-err", raw_err, streaming=True)  # type: ignore[arg-type]
        raw_err._deliver(
            PostprocResult(
                handle="req-early-err",
                is_final=True,
                error="genuine worker failure",
            )
        )
        pool_stub._sessions.pop("req-early-err", None)
        assert raw_err._failed is True and raw_err._closed is True
        # Late producer send drops cleanly so consumer receives the genuine worker error.
        proto_err.send(PPTokenDelta(output_index=0, token_ids=(12,)))
        with pytest.raises(PostprocWorkerError, match="genuine worker failure"):
            async for _ in proto_err:
                pass

        # 4) R1-C065: Cancelling / breaking _ProtocolPostprocSession.__aiter__ leaves _ended=False
        #    so close("cancelled") still sends PPClose("cancelled") to the worker.
        enqueued.clear()
        raw_cancel = PostprocSession(pool=pool_stub, handle="req-cancel-aiter")  # type: ignore[arg-type]
        pool_stub._sessions["req-cancel-aiter"] = raw_cancel
        proto_cancel = _ProtocolPostprocSession(
            pool_stub,
            "req-cancel-aiter",
            raw_cancel,
            streaming=True,  # type: ignore[arg-type]
        )
        raw_cancel._deliver(
            PostprocResult(
                handle="req-cancel-aiter",
                output=PPResult("req-cancel-aiter", "c1", is_final=False),
                is_final=False,
            )
        )
        async for it in proto_cancel:
            assert it.chunks == "c1"
            break
        assert proto_cancel._ended is False
        proto_cancel.close("cancelled")
        assert any(
            it.kind == "close"
            and isinstance(it.payload, PPClose)
            and it.payload.reason == "cancelled"
            for it in enqueued
        )

        # 5) R1-C066 & R1-C068: Concurrent aclose() is idempotent and safe with active poll thread;
        #    _drain_loop uses async off-loop worker shutdown on init failure.
        pool_conc = PostprocPool(num_workers=2, start_method="fork")
        pool_conc.start()
        await asyncio.sleep(0.03)
        await asyncio.gather(pool_conc.aclose(), pool_conc.aclose(), pool_conc.aclose())
        assert pool_conc._closed is True
        assert pool_conc._procs == []
        assert pool_conc._out_queue is None

        # Verify _drain_loop offloads _shutdown_detached_workers via asyncio.to_thread (R1-C068).
        to_thread_calls: list[object] = []
        orig_to_thread = asyncio.to_thread

        async def _spy_to_thread(func: object, *args: object, **kwargs: object) -> object:
            to_thread_calls.append(func)
            return await orig_to_thread(func, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)
        pp_offloop = PostprocPool(
            num_workers=1,
            handler_factory=_always_fail_init_handler,
            start_method="fork",
        )
        pp_offloop.start()
        try:
            s_off = pp_offloop.open_session(handle="offloop-init")
            with pytest.raises(PostprocWorkerError, match="deterministic tokenizer init error"):
                await asyncio.wait_for(s_off.__anext__(), timeout=5.0)
            if pp_offloop._drain_task is not None:
                await asyncio.wait_for(pp_offloop._drain_task, timeout=2.0)
            assert pp_mod._shutdown_detached_workers in to_thread_calls
        finally:
            await pp_offloop.aclose()
        monkeypatch.setattr(asyncio, "to_thread", orig_to_thread)

        # 6) R1-C069: PostprocPool.start() mid-loop failure reaps already-spawned workers and
        #    leaves pool lists clean so no orphan workers leak.
        pool_half = PostprocPool(num_workers=3, start_method="fork")
        real_spawn = pool_half._spawn_worker
        spawned_procs: list[object] = []

        def _fail_on_second(wid: int) -> tuple[object, object]:
            if wid == 1:
                raise OSError("simulated fork failure")
            inq, proc = real_spawn(wid)
            spawned_procs.append(proc)
            return inq, proc

        monkeypatch.setattr(pool_half, "_spawn_worker", _fail_on_second)
        with pytest.raises(OSError, match="simulated fork failure"):
            pool_half.start()
        assert pool_half._started is False
        assert pool_half._procs == []
        assert pool_half._in_queues == []
        assert pool_half._out_queue is None
        assert pool_half._ctrl_queue is None
        assert len(spawned_procs) == 1
        assert spawned_procs[0].is_alive() is False  # type: ignore[attr-defined]

    asyncio.run(_run_async())


def test_facade_postproc_dispatch_hook_terminate_siblings_sticky_error_and_end_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-C083 & R1-C084: sibling finalization on TERMINATE, sticky hook error, and end_post_processor_hook."""
    from tensorrt_llm.serve.grpc_frontend import postproc_dispatch as pd_mod

    monkeypatch.setattr(pd_mod, "_streaming_of", lambda _fn: True)

    class _DummyOutput:
        def __init__(self, index: int, text: str = "hello") -> None:
            self.index = index
            self.text = text
            self.token_ids: list[int] = [10]
            self.logprobs: list[object] = []
            self.finish_reason: str | None = None
            self.stop_reason: object = None
            self._last_text_len = 0
            self._last_token_ids_len = 0
            self._last_logprobs_len = 0
            self._postprocess_result: object = None

        @property
        def text_diff(self) -> str:
            return self.text[self._last_text_len :]

        @property
        def token_ids_diff(self) -> list[int]:
            return self.token_ids[self._last_token_ids_len :]

    class _DummyRequestOutput:
        def __init__(self, req_id: int, num_outputs: int = 2) -> None:
            self.id = req_id
            self.outputs = [_DummyOutput(i) for i in range(num_outputs)]
            self.prompt_token_ids = [1, 2]
            self.cached_tokens = 0
            self._done = False
            self._aborted = False
            self._pp_session = None
            self.abort_called = False
            self._callbacks: list[object] = []

        def abort(self) -> None:
            self.abort_called = True
            self._aborted = True
            for cb in list(self._callbacks):
                cb("cancelled")  # type: ignore[operator]
            self._callbacks.clear()

        def add_end_callback(self, cb: object) -> None:
            self._callbacks.append(cb)

    # 1) R1-C083: TERMINATE on output 0 finalizes unfinished sibling output 1 as "cancelled".
    class _TerminateFirstHook:
        def __call__(self, chunk: PostProcessorHookChunk) -> PostProcessorHookVerdict:
            if chunk.output_index == 0:
                return terminate("blocked")
            return emit(chunk.text_diff)

    dispatch_term = FacadePostprocDispatch(enabled=False, hook=_TerminateFirstHook())
    req_out = _DummyRequestOutput(req_id=101, num_outputs=2)
    observed_finishes: list[list[str | None]] = []

    def _stream_pp(view: object, _args: object) -> list[str]:
        outs = getattr(view, "outputs")
        observed_finishes.append([o.finish_reason for o in outs])
        return ["done"]

    pp_params = types.SimpleNamespace(
        post_processor=_stream_pp,
        postproc_args=types.SimpleNamespace(tokenizer=MockTokenizer(), num_prompt_tokens=2),
    )
    assert dispatch_term.result(req_out, pp_params) == ["done"]  # type: ignore[arg-type]
    assert observed_finishes == [["stop", "cancelled"]]
    assert req_out.outputs[0].stop_reason == "blocked"
    # Subsequent streaming step on terminated request returns [] cleanly.
    assert dispatch_term.result(req_out, pp_params) == []  # type: ignore[arg-type]

    # 2) R1-C083: Hook exception is sticky on output and fails closed on retry.
    end_events: list[tuple[int, str]] = []

    class _BoomHook:
        def __call__(self, chunk: PostProcessorHookChunk) -> PostProcessorHookVerdict:
            del chunk
            raise ValueError("hook rejected chunk")

        def on_request_end(self, request_id: int, reason: str) -> None:
            end_events.append((request_id, reason))

    dispatch_err = FacadePostprocDispatch(enabled=False, hook=_BoomHook())
    req_err = _DummyRequestOutput(req_id=102, num_outputs=1)
    with pytest.raises(ValueError, match="hook rejected chunk"):
        dispatch_err.result(req_err, pp_params)  # type: ignore[arg-type]
    assert end_events == [(102, "postprocessing_error")]
    # Retrying result() must re-raise the sticky error rather than returning [] or None.
    with pytest.raises(ValueError, match="hook rejected chunk"):
        dispatch_err.result(req_err, pp_params)  # type: ignore[arg-type]

    # 3) R1-C084: Mid-stream abort/error triggers on_request_end via callback or GC fallback.
    lifecycle_events: list[tuple[int, str]] = []

    class _TrackingHook:
        def __call__(self, chunk: PostProcessorHookChunk) -> PostProcessorHookVerdict:
            return emit(chunk.text_diff)

        def on_request_end(self, request_id: int, reason: str) -> None:
            lifecycle_events.append((request_id, reason))

    dispatch_life = FacadePostprocDispatch(enabled=False, hook=_TrackingHook())
    req_abort = _DummyRequestOutput(req_id=103, num_outputs=1)
    dispatch_life.result(req_abort, pp_params)  # type: ignore[arg-type]
    req_abort.abort()
    # Callback fires once with "cancelled"; second explicit notification is idempotent no-op.
    dispatch_life.notify_request_end(103, "error")
    assert lifecycle_events == [(103, "cancelled")]

    # Dropped non-final request without callback triggers weakref finalizer with "error".
    class _NoCbRequestOutput(_DummyRequestOutput):
        add_end_callback = None  # type: ignore[assignment]

    req_gc: _NoCbRequestOutput | None = _NoCbRequestOutput(req_id=104, num_outputs=1)
    dispatch_life.result(req_gc, pp_params)  # type: ignore[arg-type]
    req_gc = None
    gc.collect()
    assert (104, "error") in lifecycle_events


def test_openai_responses_r1_fixes_kwargs_harmony_usage_early_abort_and_mistral_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover Responses kwargs hygiene, expanded prompt usage, early abort, and Mistral media."""
    from test_common.serve.app_factory import AggConfig, isolated_serve_env

    from tensorrt_llm.sampling_params import SamplingParams
    from tensorrt_llm.serve import openai_server as server_mod
    from tensorrt_llm.serve import responses_utils as ru_mod
    from tensorrt_llm.serve.openai_protocol import ResponsesRequest

    # 1) R1-C091: _create_input_tokens skips media_references when renders_from_loaded_media is True.
    async def _check_mistral_media_gating() -> None:
        media_ref_calls: list[object] = []
        seen_resolve_media: list[object] = []

        def _fake_media_refs(msgs: object) -> dict[str, list[str]]:
            media_ref_calls.append(msgs)
            return {"image": ["https://example.com/a.png"]}

        def _fake_parse_coros(
            messages: object,
            model_config: object,
            mm_cfg: object,
            **kwargs: object,
        ) -> tuple[list[dict[str, object]], list[object], dict[str, int], list[object]]:
            del messages, model_config, mm_cfg
            seen_resolve_media.append(kwargs.get("resolve_media", True))
            raise RuntimeError("sentinel-stop-after-parse")

        monkeypatch.setattr(ru_mod, "parse_chat_messages_coroutines", _fake_parse_coros)
        monkeypatch.setattr(
            ru_mod,
            "_render_developer_as_system",
            lambda msgs, *_a, **_kw: msgs,
        )
        monkeypatch.setattr(
            ru_mod.RenderResources,
            "from_parts",
            staticmethod(
                lambda **_kw: types.SimpleNamespace(
                    extension=types.SimpleNamespace(serialize_tool=lambda t: t)
                )
            ),
        )
        req_mm = types.SimpleNamespace(
            instructions=None,
            input="hi",
            previous_response_id=None,
            tools=None,
        )
        mistral_cfg = types.SimpleNamespace(model_type="mistral_large_4")
        with pytest.raises(RuntimeError, match="sentinel-stop-after-parse"):
            await ru_mod._create_input_tokens(
                request=req_mm,  # type: ignore[arg-type]
                prev_response=None,
                prev_msgs=[],
                conversation_store=None,  # type: ignore[arg-type]
                enable_store=False,
                tokenizer=MockTokenizer(),  # type: ignore[arg-type]
                model_config=mistral_cfg,
                processor=None,
                multimodal_server_config=None,
                media_references=_fake_media_refs,
            )
        assert media_ref_calls == []
        assert seen_resolve_media == [True]

    asyncio.run(_check_mistral_media_gating())

    # 2) R1-C076, R1-C077, R1-C078 on real OpenAIServer instances built via isolated_serve_env.
    class _FakePromise:
        def __init__(
            self,
            *,
            aborted: bool = False,
            pooled: bool = False,
            expanded_len: int = 12,
            error: str | None = None,
        ) -> None:
            self.id = "resp-prom"
            self.request_id = "resp-prom"
            self.prompt_token_ids = [1, 2, 3]
            self._expanded_len = expanded_len
            self.outputs = [types.SimpleNamespace(text="ok", _postprocess_result=None)]
            self.error: str | None = error
            self._aborted = aborted
            self._pp_session = object() if pooled else None
            self.finished = False
            self._done = False
            self.cached_tokens = 0

        async def aresult(self) -> _FakePromise:
            self.prompt_token_ids = list(range(self._expanded_len))
            self.finished = True
            self._done = True
            return self

        def abort(self) -> None:
            self._aborted = True

        def __aiter__(self) -> _FakePromise:
            return self

        async def __anext__(self) -> _FakePromise:
            raise StopAsyncIteration

    raw_req = types.SimpleNamespace(
        headers={},
        state=types.SimpleNamespace(no_client_connection=True),
        is_disconnected=lambda: asyncio.sleep(0, result=False),
    )

    # Extra unknown fields accepted by ResponsesRequest (extra="allow") must never leak into kwargs.
    req_with_extra = ResponsesRequest(
        model="fake-model",
        input="hi",
        stream=False,
        store=False,
        logit_bias={"10": 5.0},  # type: ignore[call-arg]
        chat_template_kwargs="not-a-mapping",  # type: ignore[call-arg]
    )

    # (a) Standard OpenAIServer: kwargs hygiene (R1-C077) + expanded prompt usage & error check (R1-C076).
    with isolated_serve_env(tmp_path / "std") as env_std:
        srv_std = env_std.build_openai_server(AggConfig(reasoning_parser="deepseek_r1"))
        srv_std._takes_request_data = lambda: True  # type: ignore[method-assign]
        assert srv_std._responses_request_data_kwargs(req_with_extra) == {
            "logit_bias": None,
            "reasoning_parser": "deepseek_r1",
            "tokenizer": srv_std.tokenizer,
            "chat_template_kwargs": None,
        }

        recorded_num_prompts: list[int | None] = []

        class _FakeRespModel:
            prompt_token_ids: list[int] | None = None

            def model_dump(self, *, by_alias: bool = False) -> dict[str, object]:
                del by_alias
                return {"ok": True}

        async def _fake_create_response(**kwargs: object) -> _FakeRespModel:
            recorded_num_prompts.append(kwargs.get("num_prompt_tokens"))  # type: ignore[arg-type]
            return _FakeRespModel()

        sp_std = SamplingParams(max_tokens=16)
        monkeypatch.setattr(server_mod, "responses_api_create_response", _fake_create_response)
        monkeypatch.setattr(
            server_mod,
            "responses_api_request_preprocess",
            lambda **_kw: asyncio.sleep(0, result=([1, 2, 3], sp_std)),
        )

        prom_exp = _FakePromise(aborted=False, pooled=False, expanded_len=99)
        srv_std.generator.generate_async = lambda *_a, **_kw: prom_exp  # type: ignore[method-assign]
        srv_std.__dict__["_postproc_dispatch_for"] = (
            srv_std.generator,
            FacadePostprocDispatch(enabled=False),
        )
        resp_ok = asyncio.run(srv_std.openai_responses(req_with_extra, raw_req))  # type: ignore[arg-type]
        assert isinstance(resp_ok, JSONResponse) and resp_ok.status_code == HTTPStatus.OK
        assert recorded_num_prompts == [99]

        # R1-C076: promise.error after await promise.aresult() fails request instead of formatting.
        prom_err = _FakePromise(aborted=False, pooled=False, error="engine boom")
        srv_std.generator.generate_async = lambda *_a, **_kw: prom_err  # type: ignore[method-assign]
        resp_err = asyncio.run(srv_std.openai_responses(req_with_extra, raw_req))  # type: ignore[arg-type]
        assert isinstance(resp_err, JSONResponse) and resp_err.status_code == HTTPStatus.BAD_REQUEST
        assert "engine boom" in json.loads(resp_err.body)["message"]

    # (b) Harmony OpenAIServer: retains tokenizer in kwargs & rejects thinking_token_budget (R1-C077).
    with isolated_serve_env(tmp_path / "harmony") as env_h:
        srv_h = env_h.build_openai_server(AggConfig(model_type="gpt_oss"))
        assert srv_h.use_harmony is True
        srv_h._takes_request_data = lambda: True  # type: ignore[method-assign]
        assert srv_h._responses_request_data_kwargs(req_with_extra) == {
            "logit_bias": None,
            "reasoning_parser": "gpt_oss",
            "tokenizer": srv_h.tokenizer,
            "chat_template_kwargs": None,
        }
        sp_harmony = SamplingParams(max_tokens=16, thinking_token_budget=16)
        monkeypatch.setattr(
            server_mod,
            "responses_api_request_preprocess",
            lambda **_kw: asyncio.sleep(0, result=([1, 2, 3], sp_harmony)),
        )
        resp_h = asyncio.run(srv_h.openai_responses(req_with_extra, raw_req))  # type: ignore[arg-type]
        assert isinstance(resp_h, JSONResponse) and resp_h.status_code == HTTPStatus.BAD_REQUEST
        assert "thinking_token_budget" in json.loads(resp_h.body)["message"]

    # (c) Pooled streaming OpenAIServer: early-aborted promise before first chunk exits cleanly
    #     without TypeError / response.failed (R1-C078).
    with isolated_serve_env(tmp_path / "pooled") as env_p:
        srv_p = env_p.build_openai_server(AggConfig(num_postprocess_workers=1))
        srv_p._takes_request_data = lambda: True  # type: ignore[method-assign]
        sp_stream = SamplingParams(max_tokens=16, temperature=1.0, top_p=1.0)
        monkeypatch.setattr(
            server_mod,
            "responses_api_request_preprocess",
            lambda **_kw: asyncio.sleep(0, result=([1, 2, 3], sp_stream)),
        )
        prom_aborted = _FakePromise(aborted=True, pooled=True)
        srv_p.generator.generate_async = lambda *_a, **_kw: prom_aborted  # type: ignore[method-assign]
        srv_p.__dict__["_postproc_dispatch_for"] = (
            srv_p.generator,
            FacadePostprocDispatch(enabled=True),
        )
        req_stream = ResponsesRequest(model="fake-model", input="hi", stream=True, store=False)

        async def _drain_stream() -> list[str]:
            streaming_resp = await srv_p.openai_responses(req_stream, raw_req)  # type: ignore[arg-type]
            return [str(ev) async for ev in streaming_resp.body_iterator]

        emitted = asyncio.run(_drain_stream())
        assert not any("response.failed" in ev or '"type": "error"' in ev for ev in emitted)
