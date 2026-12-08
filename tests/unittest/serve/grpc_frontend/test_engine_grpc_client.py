# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the core trtllm.engine.v1 gRPC client package."""

from __future__ import annotations

import asyncio
import json
import struct
import sys
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    check_param_domain,
    compare_tokenizer_fingerprint,
    compute_local_tokenizer_fingerprint,
    describe_param_domain,
)
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    HEALTH_SERVICE_LIVENESS,
    HEALTH_SERVICE_READINESS,
    ControlClient,
    iteration_stats_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineProtocolError,
    EngineRequestError,
    EngineStartupError,
    error_code_to_http_status,
    error_info_to_exception,
    is_client_fault_error_code,
    redact_addresses,
)
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import FrameDecoder, finish_reason_to_str
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    RequestMapper,
    apply_prompt_truncation,
    tokenize_stop_sequences,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import SessionClient

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _DummyTokenizer:
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0
    vocab_size = 100

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(ch) % 20) for ch in text]


def _make_caps(*, allow_logit_bias: bool = False) -> pb.capabilities_pb2.Capabilities:
    return pb.capabilities_pb2.Capabilities(
        model=pb.capabilities_pb2.ModelCapabilities(
            engine_name="test-custom-engine",
            engine_build="0.1",
            vocab_size=100,
            max_seq_len=64,
            max_num_tokens=32,
            max_batch_size=8,
            chunked_prefill=False,
            eos_token_ids=[2],
            bos_token_id=1,
            pad_token_id=0,
        ),
        sampling=pb.capabilities_pb2.SamplingCapabilities(
            max_num_sequences=4,
            temperature=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=2.0,
            ),
            top_p=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
            ),
            top_k=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0,
                max_value=64,
            ),
            presence_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY,
                values=[0.0],
            ),
            seed=pb.capabilities_pb2.Uint64ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(
                supported=allow_logit_bias, max_entries=8
            ),
        ),
        stop=pb.capabilities_pb2.StopCapabilities(
            min_tokens=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            max_sequences=4,
            max_sequence_len=4,
            bad_sequences=False,
        ),
        logprobs=pb.capabilities_pb2.LogprobsCapabilities(
            max_top_k=5,
            rank=False,
            modes=[pb.request_pb2.LOGPROBS_MODE_RAW],
            prompt=pb.capabilities_pb2.PromptLogprobsCapability(supported=True, max_top_k=2),
        ),
        guided=pb.capabilities_pb2.GuidedDecodingCapabilities(
            kinds=[pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA]
        ),
        metrics=pb.capabilities_pb2.MetricsCapabilities(
            perf=True, time_breakdown=True, iteration_stats=True
        ),
        sched=pb.capabilities_pb2.SchedulingCapabilities(
            priority=pb.capabilities_pb2.PriorityCapability(supported=True),
            queue_age=False,
        ),
        kv=pb.capabilities_pb2.KvCapabilities(cache_salt=True),
    )


def test_package_lazy_exports_and_error_mappings() -> None:
    import tensorrt_llm.llmapi.engine_client.grpc as pkg

    assert "SessionClient" in dir(pkg)
    assert pkg.SessionClient is SessionClient
    assert (
        "tensorrt_llm.serve" not in sys.modules
        or pkg.__name__ == "tensorrt_llm.llmapi.engine_client.grpc"
    )

    assert error_code_to_http_status(pb.common_pb2.ERROR_CODE_UNSUPPORTED) == HTTPStatus.BAD_REQUEST
    assert (
        error_code_to_http_status(pb.common_pb2.ERROR_CODE_OVERLOADED)
        == HTTPStatus.SERVICE_UNAVAILABLE
    )
    assert is_client_fault_error_code(pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG)
    assert not is_client_fault_error_code(pb.common_pb2.ERROR_CODE_ENGINE_DEAD)
    assert (
        redact_addresses("failed connecting ipv4:10.0.0.1:9000 at 10.0.0.1:9000", "10.0.0.1:9000")
        == "failed connecting <engine> at <engine>"
    )

    err = error_info_to_exception(
        pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="bad field at 127.0.0.1:9999",
            field="sampling.temperature",
        ),
        target="127.0.0.1:9999",
    )
    assert err.http_status == HTTPStatus.BAD_REQUEST
    assert err.field == "sampling.temperature"
    assert "127.0.0.1:9999" not in str(err)


def test_tokenizer_fingerprint_and_param_domains(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 9]}), encoding="utf-8"
    )
    tok = _DummyTokenizer()

    local_fp = compute_local_tokenizer_fingerprint(tok, tmp_path)
    assert local_fp.vocab_size == 100
    assert local_fp.eos_token_ids == (2, 9)
    assert local_fp.bos_token_id == 1
    assert len(local_fp.files_sha256) == 32

    proto_fp = local_fp.to_proto()
    assert compare_tokenizer_fingerprint(local_fp, proto_fp) == []

    caps = _make_caps()
    caps.tokenizer.CopyFrom(proto_fp)
    cache = CapabilityCache(caps)
    assert cache.check_tokenizer_fingerprint(tok, tmp_path, strict=True) == []

    bad_proto = pb.capabilities_pb2.TokenizerFingerprint(
        vocab_size=99, eos_token_ids=[2], files_sha256=b"\x00" * 32
    )
    caps_bad = _make_caps()
    caps_bad.tokenizer.CopyFrom(bad_proto)
    with pytest.raises(EngineStartupError, match="vocab_size"):
        CapabilityCache(caps_bad).check_tokenizer_fingerprint(tok, tmp_path, strict=True)

    rng = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    assert describe_param_domain(rng) == "(0.0, 1.0]"
    check_param_domain("top_p", 0.5, rng, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("top_p", 0.0, rng, is_float=True)

    no_eff = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, values=[0.0]
    )
    check_param_domain("presence_penalty", 0.0, no_eff, is_float=True)
    with pytest.raises(ValueError, match="no-effect"):
        check_param_domain("presence_penalty", 0.5, no_eff, is_float=True)


def test_request_mapper_and_capability_validation() -> None:
    tok = _DummyTokenizer()
    cache = CapabilityCache(_make_caps(allow_logit_bias=False))
    mapper = RequestMapper(cache, tokenizer=tok, extra_eos_token_ids=[2, 5])

    assert apply_prompt_truncation([1, 2, 3, 4], SimpleNamespace(truncate_prompt_tokens=2)) == [
        3,
        4,
    ]
    stops = tokenize_stop_sequences(tok, stop_token_ids=[3], stop_strings=["ab"], extra_eos_ids=[5])
    assert [lbl for lbl, _ in stops] == [3, "ab", 5]

    sp = SimpleNamespace(
        n=1,
        best_of=1,
        temperature=0.7,
        top_p=0.9,
        top_k=16,
        presence_penalty=0.0,
        max_tokens=16,
        min_tokens=1,
        stop=["ab"],
        logprobs=2,
        prompt_logprobs=1,
        logprobs_simple_format=False,
        prompt_logprobs_simple_format=False,
        return_perf_metrics=True,
        _request_provided_fields=frozenset({"temperature", "top_p", "top_k", "presence_penalty"}),
    )
    mapped = mapper.prepare_request(
        handle=7,
        request_id="req-1",
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        streaming=True,
        priority=0.5,
        cache_salt="salt-1",
        trace_headers={"traceparent": "00-abc-def-01"},
        validate=True,
    )
    req = mapped.request
    assert req.handle == 7
    assert req.phase == pb.common_pb2.PHASE_AGGREGATED
    assert req.sampling.temperature == pytest.approx(0.7)
    assert req.stop.end_id == 2
    assert req.stop.max_tokens == 16
    assert req.output.logprobs == 2
    assert req.output.logprob_rank is False  # engine caps.logprobs.rank == False
    assert req.output.metrics.perf is True
    assert req.kv.cache_salt == "salt-1"
    assert req.trace.traceparent == "00-abc-def-01"

    # Unsupported logit_bias fails fast before wire submit.
    with pytest.raises(ValueError, match="sampling.logit_bias is not supported"):
        mapper.prepare_request(
            handle=8,
            prompt_token_ids=[1, 2],
            sampling_params=sp,
            logit_bias={"1": 1.0},
            validate=True,
        )

    # Out-of-range temperature fails fast.
    sp_bad_temp = SimpleNamespace(temperature=5.0, max_tokens=4)
    with pytest.raises(ValueError, match="sampling.temperature"):
        mapper.prepare_request(handle=9, prompt_token_ids=[1, 2], sampling_params=sp_bad_temp)

    # Disagg / LoRA / Beam / ThinkingBudget / MM are rejected cleanly on the aggregated client.
    with pytest.raises(ValueError, match="disaggregated_params"):
        mapper.prepare_request(handle=10, prompt_token_ids=[1, 2], disaggregated_params=object())
    with pytest.raises(ValueError, match="lora_request"):
        mapper.prepare_request(handle=11, prompt_token_ids=[1, 2], lora_request=object())
    with pytest.raises(ValueError, match="beam search"):
        mapper.prepare_request(
            handle=12,
            prompt_token_ids=[1, 2],
            sampling_params=SimpleNamespace(use_beam_search=True),
        )
    with pytest.raises(ValueError, match="thinking_token_budget"):
        mapper.prepare_request(
            handle=13,
            prompt_token_ids=[1, 2],
            sampling_params=SimpleNamespace(thinking_token_budget=16),
        )


def test_frame_decoder_tokens_logprobs_and_prompt_logprobs() -> None:
    assert finish_reason_to_str(pb.common_pb2.FINISH_REASON_END_ID) == "stop"
    assert finish_reason_to_str(pb.common_pb2.FINISH_REASON_LENGTH) == "length"

    decoder = FrameDecoder()
    plp1 = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        ids=struct.pack("<i", 10),
        sampled=struct.pack("<f", -0.5),
        has_more=True,
    )
    plp2 = pb.output_pb2.PromptLogprobs(
        start=1,
        count=1,
        ids=struct.pack("<i", 11),
        sampled=struct.pack("<f", -0.25),
        has_more=False,
    )
    f1 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=1,
                seq=0,
                tokens=[20, 21],
                lp_sampled=[0.0, -0.3],
                lp_rank=[0, 1],
                lp_topk=[[], [(21, -0.3)]],
                cum_logprob=-0.3,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                    | wire_codec.ROW_FLAG_HAS_LOGPROBS
                    | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
                    | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                ),
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp1)
                ),
            )
        ],
        frame_seq=1,
    )
    rows1 = decoder.decode(f1)
    assert len(rows1) == 1
    assert rows1[0].tokens == [20, 21]
    assert rows1[0].omit_first_logprob is True
    assert rows1[0].lp_sampled == pytest.approx([-0.3])
    assert rows1[0].prompt_logprobs is None

    f2 = wire_codec.encode_frame(
        [
            wire_codec.FrameRow(
                handle=1,
                seq=0,
                tokens=[22],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=(
                    wire_codec.ROW_FLAG_HAS_EXTRA
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                ),
                extra=pb.output_pb2.RowExtra(
                    prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp2)
                ),
            )
        ],
        frame_seq=2,
    )
    rows2 = decoder.decode(f2)
    assert rows2[0].all_token_ids == [20, 21, 22]
    assert rows2[0].prompt_logprobs is not None
    assert rows2[0].prompt_logprobs.ids == [10, 11]
    assert decoder.get_state(1, 0) is None

    # Beam replace_from is rejected on the non-beam aggregated decoder.
    f_beam = wire_codec.encode_frame(
        [wire_codec.FrameRow(handle=2, seq=0, tokens=[30], replace_from=0)], frame_seq=3
    )
    with pytest.raises(EngineProtocolError, match="replace_from"):
        decoder.decode(f_beam)


def test_session_and_control_client_roundtrip_batching_cancel_and_stats() -> None:
    async def _run() -> None:
        caps = _make_caps()
        received_batches: list[list[int]] = []
        cancelled: list[int] = []
        seen_progress: list[int] = []

        class _HealthSvc(health_pb2_grpc.HealthServicer):
            async def Check(self, request, context):
                del request, context
                return health_pb2.HealthCheckResponse(status=health_pb2.HealthCheckResponse.SERVING)

        class _ControlSvc(grpc_stubs.ControlServiceServicer):
            async def GetInfo(self, request, context):
                del request, context
                return pb.control_pb2.GetInfoResponse(capabilities=caps)

            async def Health(self, request, context):
                del request, context
                return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

            async def GetLoad(self, request, context):
                del request, context
                return pb.control_pb2.LoadInfo(
                    running_requests=2, queued_requests=1, kv_blocks_used=10, kv_blocks_total=100
                )

            async def GetKvCapacity(self, request, context):
                del request, context
                return pb.control_pb2.KvCapacityResponse(
                    max_blocks=100, tokens_per_block=32, max_tokens=3200, host_blocks=0
                )

            async def GetIterationStats(self, request, context):
                del request, context
                return pb.control_pb2.GetIterationStatsResponse(
                    stats=[pb.stats_pb2.IterationStats(iter=7, num_active_requests=1)]
                )

        class _SessionSvc(grpc_stubs.SessionServiceServicer):
            async def Stream(self, request_iterator, context):
                first = await request_iterator.__anext__()
                assert first.WhichOneof("payload") == "open"
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=pb.common_pb2.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=42,
                            capabilities=caps,
                            limits=pb.session_pb2.SessionLimits(
                                max_submit_batch=16,
                                max_submit_bytes=1 << 20,
                                max_request_bytes=1 << 20,
                                progress_interval_frames=1,
                                progress_interval_ms=50,
                                session_stall_timeout_ms=1000,
                            ),
                        )
                    )
                )
                fseq = 0
                bseq = 0
                async for msg in request_iterator:
                    which = msg.WhichOneof("payload")
                    if which == "submit_batch":
                        bseq += 1
                        handles = [int(r.handle) for r in msg.submit_batch.requests]
                        received_batches.append(handles)
                        ack = pb.common_pb2.SubmitAck(batch_seq=bseq)
                        rows = []
                        for r in msg.submit_batch.requests:
                            if list(r.prompt_tokens) == [99]:
                                ack.rejected.append(
                                    pb.common_pb2.RejectedRequest(
                                        handle=r.handle,
                                        error=pb.common_pb2.ErrorInfo(
                                            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                                            message="busy",
                                        ),
                                    )
                                )
                            else:
                                rows.append(
                                    wire_codec.FrameRow(
                                        handle=int(r.handle),
                                        seq=0,
                                        tokens=[10, 11],
                                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                                        row_flags=(
                                            wire_codec.ROW_FLAG_FIRST_ROW
                                            | wire_codec.ROW_FLAG_SEQ_FINAL
                                            | wire_codec.ROW_FLAG_REQUEST_DONE
                                        ),
                                    )
                                )
                        fseq += 1
                        frame = wire_codec.encode_frame(rows, frame_seq=fseq, acks=[ack])
                        await context.write(pb.session_pb2.ServerMessage(frame=frame))
                    elif which == "cancel_batch":
                        if msg.cancel_batch.consumed_frame_seq:
                            seen_progress.append(int(msg.cancel_batch.consumed_frame_seq))
                        for item in msg.cancel_batch.cancels:
                            cancelled.append(int(item.handle))
                    elif which == "progress":
                        seen_progress.append(int(msg.progress.consumed_frame_seq))

        server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(_SessionSvc(), server)
        grpc_stubs.add_ControlServiceServicer_to_server(_ControlSvc(), server)
        health_pb2_grpc.add_HealthServicer_to_server(_HealthSvc(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            ctrl = ControlClient(channel, timeout=5.0)
            assert await ctrl.is_grpc_ready()
            assert await ctrl.is_grpc_live()
            assert (
                await ctrl.grpc_health_check(HEALTH_SERVICE_READINESS)
            ) == health_pb2.HealthCheckResponse.SERVING
            assert (
                await ctrl.grpc_health_check(HEALTH_SERVICE_LIVENESS)
            ) == health_pb2.HealthCheckResponse.SERVING
            load = await ctrl.get_load()
            assert load_info_proto_to_iteration_stat(load)["numActiveRequests"] == 2
            stats_resp = await ctrl.get_iteration_stats()
            assert iteration_stats_proto_to_native(stats_resp.stats[0])["iter"] == 7
            cap_resp = await ctrl.get_kv_capacity()
            assert cap_resp.tokens_per_block == 32

            sess = SessionClient(channel, endpoint=f"127.0.0.1:{port}")
            st = await sess.open(timeout=5.0)
            assert st.session_id == 42

            # Submit two requests in the same event-loop turn -> coalesced into one SubmitBatch.
            r1 = pb.request_pb2.Request(
                prompt_tokens=[1, 2],
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            r2 = pb.request_pb2.Request(
                prompt_tokens=[99],
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
            )
            s1 = sess.submit(r1)
            s2 = sess.submit(r2)

            rows1 = [row async for row in s1]
            assert len(rows1) == 1
            assert rows1[0].all_token_ids == [10, 11]
            with pytest.raises(EngineRequestError) as exc_info:
                await s2.wait_accepted()
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert len(received_batches) == 1
            assert len(received_batches[0]) == 2

            sess.cancel(999)
            await asyncio.sleep(0.15)
            assert 999 in cancelled
            assert seen_progress and seen_progress[-1] >= 1

            # Submit one more request with no subsequent cancel -> standalone Progress timer fires.
            s3 = sess.submit(
                pb.request_pb2.Request(
                    prompt_tokens=[1, 2],
                    phase=pb.common_pb2.PHASE_AGGREGATED,
                    stop=pb.request_pb2.StopParams(end_id=2, pad_id=0, max_tokens=4),
                )
            )
            rows3 = [row async for row in s3]
            assert len(rows3) == 1
            await asyncio.sleep(0.15)
            assert seen_progress[-1] >= 2

            await sess.close(cancel_inflight=True)
        finally:
            await channel.close()
            await server.stop(grace=0.5)

    asyncio.run(_run())
