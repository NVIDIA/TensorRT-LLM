# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ServeEngineLLM facade, PostprocPool, PostprocDispatch, A3 metrics, and SigtermGuard."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import signal
import struct
import sys
import types
from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path
from types import MappingProxyType

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.llmapi.engine_client.grpc.blobs import TensorData
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineRequestError, EngineUnsupportedError
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ClientDisaggregatedParams,
    ClientScheduleStyle,
)
from tensorrt_llm.metrics.enums import MetricNames
from tensorrt_llm.serve.grpc_frontend import postproc_pool as pp_mod
from tensorrt_llm.serve.grpc_frontend.facade import (
    _MAX_DISAGG_INSPECT_BYTES,
    SERVE_COUNTER_HTTP_RECEIVED_BUCKETS,
    ServeEngineLLM,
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
            assert prom_stream.outputs[0].stop_reason == 2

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

            for exc_obj, expected_code in (
                (EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "busy"), 503),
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

    # Non-streaming skips overflow cap; streaming raises PostprocOverflowError and sends PPClose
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

    # 1) P4: _WorkerResponseAssembler sets stop_reason from eos_token_id and honors _omit_chat_eos.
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
    assert asm_eos.outputs[0].stop_reason == 2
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
    assert asm_omit.outputs[0].token_ids == [10]
    assert asm_omit.outputs[0].text == "Hello"
    assert asm_omit.outputs[0].stop_reason == 2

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
