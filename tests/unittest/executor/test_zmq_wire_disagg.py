# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for disaggregated serving over the trtllm.engine.v1 ZeroMQ wire.

Covers Request.phase / Request.disagg (context_only, generation_only, context-first and
generation-first schedule styles), the unsigned KvHandoff (integrity scheme NONE), the
FINISH_REASON_CONTEXT_DONE row with RowExtra.handoff, prefill usage, and the executor
integration: auto mode carries disaggregated requests and results instead of pickling them, and
only state with no serve_engine.v1 field falls back.
"""

from __future__ import annotations

import dataclasses
import enum
import os
import struct
import types
from typing import Optional

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.zmq_wire import (
    RawTensor,
    StrictProtoWireError,
    ZmqLogprob,
    ZmqStepResponse,
    ZmqStepResult,
    decode_step_frame,
    decode_submit_batch,
    encode_generation_requests,
    encode_step_responses,
)
from tensorrt_llm.executor.zmq_wire.disagg_codec import (
    NATIVE_SCHEDULE_STYLE_TO_PROTO,
    DisaggNotSupportedError,
    ZmqContextPhaseParams,
    schedule_style_from_proto,
    schedule_style_to_proto,
    unsupported_request_reason,
    unsupported_result_reason,
)

pytestmark = pytest.mark.cpu_only


class _ScheduleStyle(enum.IntEnum):
    """Mirrors tensorrt_llm.disaggregated_params.DisaggScheduleStyle."""

    CONTEXT_FIRST = 0
    GENERATION_FIRST = 1


@dataclasses.dataclass
class _MockSamplingParams:
    end_id: Optional[int] = 2
    pad_id: Optional[int] = 0
    max_tokens: Optional[int] = 64
    min_tokens: Optional[int] = None
    ignore_eos: bool = False
    stop_token_ids: Optional[list[int]] = None
    _stop_word_ids: Optional[list[list[int]]] = None
    bad_token_ids: Optional[list[int]] = None
    _bad_word_ids: Optional[list[list[int]]] = None
    n: int = 1
    best_of: Optional[int] = None
    use_beam_search: bool = False
    num_return_beams: Optional[int] = None
    beam_width_array: Optional[list[int]] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    top_p_decay: Optional[float] = None
    top_p_min: Optional[float] = None
    top_p_reset_ids: Optional[int] = None
    min_p: Optional[float] = None
    seed: Optional[int] = None
    repetition_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    prompt_ignore_length: Optional[int] = None
    no_repeat_ngram_size: Optional[int] = None
    length_penalty: Optional[float] = None
    early_stopping: Optional[int] = None
    beam_search_diversity_rate: Optional[float] = None
    embedding_bias: object = None
    logit_bias: object = None
    logprobs_mode: str = "raw"
    logprobs: Optional[int] = None
    logprob_rank: Optional[bool] = None
    prompt_logprobs: Optional[int] = None
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_routed_experts: bool = False
    additional_context_outputs: Optional[list[str]] = None
    additional_generation_outputs: Optional[list[str]] = None
    additional_model_outputs: Optional[list[str]] = None
    return_perf_metrics: bool = False
    return_time_breakdown: bool = False
    return_decoding_stats: bool = False
    return_expanded_prompt: bool = False
    guided_decoding: object = None
    logits_processor: object = None
    logits_processors: Optional[list[object]] = None
    apply_batched_logits_processor: bool = False
    thinking_budget: object = None
    _decoder_output_token_prefix: tuple[int, ...] = ()


@dataclasses.dataclass
class _MockGenerationRequest:
    prompt_token_ids: list[int]
    sampling_params: _MockSamplingParams
    id: int = 1
    request_id: str = "req-1"
    encoder_input_token_ids: Optional[list[int]] = None
    streaming: bool = False
    priority: float = 0.5
    queue_age_us: Optional[int] = None
    lora_request: object = None
    scheduling_params: object = None
    conversation_params: object = None
    cache_salt: Optional[str] = None
    kv_cache_retention_config: object = None
    kv_hints: object = None
    trace_headers: Optional[dict[str, str]] = None
    disaggregated_params: object = None
    multimodal_params: object = None
    thinking_budget: object = None
    logits_processors: Optional[list[object]] = None
    _prompt_tail_tokens: int = 0


def _request(
    prompt_token_ids: list[int], disaggregated_params: object = None, id: int = 1
) -> _MockGenerationRequest:
    return _MockGenerationRequest(
        prompt_token_ids=prompt_token_ids,
        sampling_params=_MockSamplingParams(max_tokens=16),
        id=id,
        disaggregated_params=disaggregated_params,
    )


def _f32(shape: tuple[int, ...], vals: list[float]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_F32, shape=shape, data=struct.pack(f"<{len(vals)}f", *vals)
    )


def _i64(shape: tuple[int, ...], vals: list[int]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_I64, shape=shape, data=struct.pack(f"<{len(vals)}q", *vals)
    )


def _flat(t: object) -> list[int | float | bool]:
    return t.reshape(-1).tolist()


def _decode_one(req: object) -> object:
    return decode_submit_batch(encode_generation_requests([req]), prefer_torch=False)[0]


# ============================================================================
# Enum mapping
# ============================================================================


def test_schedule_style_mapping_is_explicit() -> None:
    assert NATIVE_SCHEDULE_STYLE_TO_PROTO == {
        0: pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        1: pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
    }
    assert pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST == 1
    assert pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST == 2
    for native in _ScheduleStyle:
        proto = schedule_style_to_proto(native)
        assert proto == int(native) + 1
        assert schedule_style_from_proto(proto) == int(native)
        assert schedule_style_to_proto(native.name.lower()) == proto
    assert schedule_style_to_proto(None) == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    assert schedule_style_from_proto(pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED) is None
    with pytest.raises(ValueError):
        schedule_style_to_proto(2)
    with pytest.raises(ValueError):
        schedule_style_to_proto("round_robin")
    with pytest.raises(ValueError):
        schedule_style_from_proto(9)


# ============================================================================
# Requests
# ============================================================================


@pytest.mark.parametrize("style", list(_ScheduleStyle))
def test_context_only_request_roundtrip(style: _ScheduleStyle) -> None:
    req = _request(
        [1, 11, 22, 33],
        types.SimpleNamespace(
            request_type="context_only", disagg_request_id=1 << 42, schedule_style=style
        ),
        id=301,
    )
    pb_req = encode_generation_requests([req]).submit_batch.requests[0]
    assert pb_req.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert pb_req.disagg.request_id == 1 << 42
    assert pb_req.disagg.schedule_style == int(style) + 1
    assert not pb_req.disagg.HasField("handoff")
    assert not pb_req.HasField("queue_age_us")

    dec = _decode_one(req)
    assert dec.disagg == {
        "request_type": "context_only",
        "disagg_request_id": 1 << 42,
        "schedule_style": int(style),
        "ctx_usage": None,
    }


def test_aggregated_request_without_params_carries_no_disagg() -> None:
    req = _request([1, 2, 3])
    pb_req = encode_generation_requests([req]).submit_batch.requests[0]
    assert pb_req.phase == pb.common_pb2.PHASE_AGGREGATED
    assert not pb_req.HasField("disagg")
    assert _decode_one(req).disagg is None
    # context_and_generation with nothing else set is the same as no parameters.
    req.disaggregated_params = types.SimpleNamespace(request_type="context_and_generation")
    assert not encode_generation_requests([req]).submit_batch.requests[0].HasField("disagg")


@pytest.mark.parametrize("ctx_dp_rank", [0, None])
@pytest.mark.parametrize("style", list(_ScheduleStyle))
def test_generation_only_request_handoff_roundtrip(
    ctx_dp_rank: Optional[int], style: _ScheduleStyle
) -> None:
    dp = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=(1 << 42) + 5,
        ctx_request_id=9001,
        ctx_dp_rank=ctx_dp_rank,
        ctx_info_endpoint="tcp://10.0.0.1:19000",
        schedule_style=style,
        opaque_state=b"nixl-state-blob",
        first_gen_tokens=[44],
        first_gen_log_probs=[{44: ZmqLogprob(-0.25, 1), 45: ZmqLogprob(-1.5, 2)}],
        first_gen_logits=[_f32((1, 4), [0.1, 0.2, 0.3, 0.4])],
        draft_tokens=[45, 46],
        remote_tail_start=3,
        multimodal_positions=[1],
        multimodal_lengths=[2],
        ctx_usage={"prompt_tokens": 4, "prompt_tokens_details": {"cached_tokens": 2}},
        orig_elapsed_s=0.015,
    )
    req = _request([1, 11, 22, 33], dp, id=302)
    pb_req = encode_generation_requests([req]).submit_batch.requests[0]
    assert pb_req.phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert pb_req.queue_age_us == 15000
    signed = pb_req.disagg.handoff
    # Integrity scheme NONE: the handoff is not signed.
    assert signed.mac == b"" and signed.key_id == ""
    handoff = pb.disagg_pb2.KvHandoff.FromString(signed.handoff_bytes)
    assert handoff.HasField("ctx_dp_rank") == (ctx_dp_rank is not None)
    assert handoff.schedule_style == int(style) + 1

    d = _decode_one(req).disagg
    assert d["request_type"] == "generation_only"
    assert d["disagg_request_id"] == (1 << 42) + 5
    assert d["ctx_request_id"] == 9001
    assert d["ctx_dp_rank"] == ctx_dp_rank
    assert d["ctx_info_endpoint"] == "tcp://10.0.0.1:19000"
    assert d["schedule_style"] == int(style)
    assert d["opaque_state"] == b"nixl-state-blob"
    assert d["first_gen_tokens"] == [44]
    assert d["draft_tokens"] == [45, 46]
    assert d["remote_tail_start"] == 3
    assert d["multimodal_positions"] == [1] and d["multimodal_lengths"] == [2]
    assert d["ctx_usage"]["prompt_tokens"] == 4
    assert d["ctx_usage"]["prompt_tokens_details"]["cached_tokens"] == 2
    assert d["orig_elapsed_s"] == pytest.approx(0.015)
    (lp,) = d["first_gen_log_probs"]
    assert list(lp) == [44, 45]
    assert lp[44].logprob == pytest.approx(-0.25) and lp[44].rank == 1
    assert lp[45].logprob == pytest.approx(-1.5) and lp[45].rank == 2
    assert _flat(d["first_gen_logits"][0]) == pytest.approx([0.1, 0.2, 0.3, 0.4])


def test_generation_first_request_without_context_response() -> None:
    dp = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=77,
        ctx_request_id=77,
        schedule_style=_ScheduleStyle.GENERATION_FIRST,
    )
    d = _decode_one(_request([5, 6], dp, id=303)).disagg
    assert d["disagg_request_id"] == 77 and d["ctx_request_id"] == 77
    assert d["schedule_style"] == int(_ScheduleStyle.GENERATION_FIRST)
    for name in ("first_gen_tokens", "opaque_state", "ctx_dp_rank", "remote_tail_start"):
        assert d[name] is None


def test_simple_format_first_gen_logprobs_roundtrip() -> None:
    dp = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=1,
        first_gen_tokens=[44],
        first_gen_log_probs=[-0.5],
    )
    d = _decode_one(_request([5], dp)).disagg
    assert d["first_gen_log_probs"] == [pytest.approx(-0.5)]


def test_generation_only_rejects_signed_or_missing_handoff() -> None:
    handoff = pb.disagg_pb2.KvHandoff(disagg_request_id=1)
    signed = wc.sign_handoff(handoff, key=b"K" * 32, key_id="k1")
    req = pb.request_pb2.Request(
        handle=1,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(handoff=signed),
    )
    with pytest.raises(DisaggNotSupportedError):
        decode_submit_batch(pb.session_pb2.SubmitBatch(requests=[req]))
    bare = pb.request_pb2.Request(handle=2, phase=pb.common_pb2.PHASE_GENERATION_ONLY)
    with pytest.raises(ValueError):
        decode_submit_batch(pb.session_pb2.SubmitBatch(requests=[bare]))
    unknown = pb.request_pb2.Request(handle=3, phase=7)
    with pytest.raises(ValueError):
        decode_submit_batch(pb.session_pb2.SubmitBatch(requests=[unknown]))


# ============================================================================
# Results
# ============================================================================


def _context_result(**overrides: object) -> ZmqStepResult:
    fields: dict[str, object] = dict(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[44]],
        log_probs=[[{44: ZmqLogprob(-0.25, 1), 45: ZmqLogprob(-1.5, 2)}]],
        finish_reasons=[0],
        row_flags=wc.ROW_FLAG_FIRST_ROW,
        prompt_len=4,
        ctx_usage={"prompt_tokens": 4, "prompt_tokens_details": {"cached_tokens": 2}},
        context_phase_params=ZmqContextPhaseParams(
            first_gen_tokens=[44],
            req_id=1 << 42,
            opaque_state=b"nixl-state-blob",
            draft_tokens=[45, 46],
            ctx_dp_rank=0,
            disagg_info_endpoint="tcp://10.0.0.1:19000",
        ),
        remote_tail_start=3,
        mrope_position_ids=_i64((3, 2), [0, 1, 0, 1, 0, 1]),
        mrope_position_deltas=_i64((1, 1), [-2]),
    )
    fields.update(overrides)
    return ZmqStepResult(**fields)


def test_context_done_row_carries_unsigned_handoff() -> None:
    rsp = ZmqStepResponse(client_id=301, request_id=9001, result=_context_result())
    smsg = encode_step_responses([rsp], frame_seq=1, iter_first=10, iter_last=10)
    (row,) = wc.decode_frame(smsg.frame)
    assert row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
    assert list(row.tokens) == []
    assert row.extra is not None
    assert row.extra.handoff.mac == b"" and row.extra.handoff.key_id == ""
    assert row.extra.final_info.usage.completion_tokens == 0
    assert row.extra.final_info.prefill_usage.prompt_tokens == 4
    assert row.extra.final_info.prefill_usage.cached_tokens == 2

    (out,) = decode_step_frame(smsg, prefer_torch=False)
    r = out.result
    assert r.is_final and r.finish_reasons[0].name == "NOT_FINISHED"
    # The first generated token comes back as the output token, as on the pickle path.
    assert r.output_token_ids == [[44]]
    cpp = r.context_phase_params
    assert cpp.req_id == 1 << 42
    assert cpp.first_gen_tokens == [44]
    assert cpp.draft_tokens == [45, 46]
    assert cpp.ctx_dp_rank == 0
    assert cpp.disagg_info_endpoint == "tcp://10.0.0.1:19000"
    assert cpp.opaque_state == b"nixl-state-blob"
    assert r.remote_tail_start == 3
    assert r.ctx_usage["prompt_tokens"] == 4
    assert r.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 2
    # Without first_gen_log_probs on the result the row's first logprob entry is carried.
    (lp,) = r.first_gen_log_probs
    assert lp[44].logprob == pytest.approx(-0.25) and lp[44].rank == 1
    assert _flat(r.mrope_position_ids) == [0, 1, 0, 1, 0, 1]
    assert _flat(r.mrope_position_deltas) == [-2]
    assert isinstance(r.signed_handoff, pb.disagg_pb2.SignedHandoff)

    # A decoded result re-encodes to the same handoff bytes.
    again = encode_step_responses(
        [ZmqStepResponse(client_id=301, request_id=9001, result=r)], frame_seq=2
    )
    (row2,) = wc.decode_frame(again.frame)
    assert row2.extra is not None
    assert row2.extra.handoff == row.extra.handoff


def test_context_done_ctx_dp_rank_none_and_explicit_logits() -> None:
    cpp = ZmqContextPhaseParams(first_gen_tokens=[7], req_id=5, ctx_dp_rank=None)
    res = _context_result(
        context_phase_params=cpp,
        log_probs=None,
        first_gen_log_probs=[-0.75],
        first_gen_logits=[_f32((1, 2), [1.0, 2.0])],
        remote_tail_start=None,
        mrope_position_ids=None,
        mrope_position_deltas=None,
        ctx_usage=None,
    )
    smsg = encode_step_responses([ZmqStepResponse(1, 1, result=res)], frame_seq=1)
    (row,) = wc.decode_frame(smsg.frame)
    assert row.extra is not None
    handoff = pb.disagg_pb2.KvHandoff.FromString(row.extra.handoff.handoff_bytes)
    assert not handoff.HasField("ctx_dp_rank")
    assert not handoff.HasField("remote_tail_start")
    assert not handoff.HasField("multimodal")
    assert not row.extra.final_info.HasField("prefill_usage")
    (out,) = decode_step_frame(smsg, prefer_torch=False)
    r = out.result
    assert r.context_phase_params.ctx_dp_rank is None
    assert r.remote_tail_start is None
    assert r.first_gen_log_probs == [pytest.approx(-0.75)]
    assert _flat(r.first_gen_logits[0]) == pytest.approx([1.0, 2.0])
    assert r.ctx_usage is None


def test_context_phase_finished_by_end_id_keeps_tokens() -> None:
    res = _context_result(finish_reasons=[1])
    smsg = encode_step_responses([ZmqStepResponse(1, 1, result=res)], frame_seq=1)
    (row,) = wc.decode_frame(smsg.frame)
    assert row.finish == pb.common_pb2.FINISH_REASON_END_ID
    assert list(row.tokens) == [44]
    assert row.extra is not None
    assert row.extra.HasField("handoff")
    (out,) = decode_step_frame(smsg, prefer_torch=False)
    assert out.result.output_token_ids == [[44]]


def test_prefill_usage_on_generation_side_rows() -> None:
    usage = {"prompt_tokens": 9, "prompt_tokens_details": {"cached_tokens": 4}}
    first = ZmqStepResult(
        is_final=False,
        output_token_ids=[[5]],
        row_flags=wc.ROW_FLAG_FIRST_ROW,
        prompt_len=9,
        ctx_usage=usage,
    )
    last = ZmqStepResult(
        is_final=True, output_token_ids=[[6]], finish_reasons=[1], prompt_len=9, ctx_usage=usage
    )
    smsg = encode_step_responses(
        [ZmqStepResponse(1, 1, result=first), ZmqStepResponse(2, 2, result=last)], frame_seq=1
    )
    rows = wc.decode_frame(smsg.frame)
    assert rows[0].extra is not None and rows[1].extra is not None
    assert rows[0].extra.prompt_info.prefill_usage.cached_tokens == 4
    assert not rows[0].extra.HasField("final_info")
    assert rows[1].extra.final_info.prefill_usage.prompt_tokens == 9
    assert not rows[1].extra.HasField("handoff")
    outs = decode_step_frame(smsg, prefer_torch=False)
    for out in outs:
        assert out.result.ctx_usage["prompt_tokens"] == 9
        assert out.result.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 4
        assert out.result.context_phase_params is None


# ============================================================================
# State with no serve_engine.v1 field
# ============================================================================


def test_unsupported_disagg_state_is_reported() -> None:
    plain = _request([1, 2])
    assert unsupported_request_reason(plain) is None
    ctx = _request([1, 2], types.SimpleNamespace(request_type="context_only"))
    assert unsupported_request_reason(ctx) is None

    handles = _request(
        [1, 2],
        types.SimpleNamespace(request_type="context_only", mrope_position_ids_handle={"h": 1}),
    )
    unknown = _request([1], types.SimpleNamespace(request_type="encode_only"))
    assert unsupported_request_reason(unknown) is not None
    with pytest.raises(DisaggNotSupportedError):
        encode_generation_requests([unknown])
    assert unsupported_request_reason(handles) is None
    with pytest.raises(TypeError, match="external tensor handle"):
        encode_generation_requests([handles])

    assert unsupported_result_reason(ZmqStepResult()) is None
    assert unsupported_result_reason(ZmqStepResult(mm_embedding_handles=[])) is None
    assert unsupported_result_reason(_context_result()) is None
    res = ZmqStepResult(output_token_ids=[[5]], mm_embedding_handles=[{"handle": 1}])
    assert unsupported_result_reason(res) is not None
    with pytest.raises(TypeError, match="external tensor handle"):
        encode_step_responses([ZmqStepResponse(1, 1, result=res)], frame_seq=1)


# ============================================================================
# Executor integration
# ============================================================================


class _CapQueue:
    """Records the frames sent on a queue."""

    def __init__(self, hmac_key: bytes) -> None:
        self.hmac_key = hmac_key
        self.sent: list[bytes] = []

    def send_raw(self, raw: bytes) -> None:
        self.sent.append(raw)


@dataclasses.dataclass
class _EngineResponse:
    client_id: int
    request_id: int
    result: object
    error_msg: Optional[str] = None

    def has_error(self) -> bool:
        return self.error_msg is not None


def _fake_worker(**kwargs: object) -> types.SimpleNamespace:
    popped: list[int] = []
    attrs: dict[str, object] = dict(
        result_queue=None,
        frontend_result_queues=None,
        _refused_client_ids=set(),
        _results={},
        _has_background_error=lambda: False,
        _pop_result=popped.append,
        popped=popped,
    )
    attrs.update(kwargs)
    return types.SimpleNamespace(**attrs)


def _native_request(client_id: int, **disagg: object) -> object:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    req = GenerationRequest(
        [5, 6, 7, 8],
        sampling_params=SamplingParams(max_tokens=8),
        disaggregated_params=DisaggregatedParams(**disagg),
    )
    req.set_id(client_id)
    return req


def _send_and_decode(req: object, mode: str) -> object:
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    key = os.urandom(32)
    q = _CapQueue(key)
    assert proxy_send_request(q, req, mode=mode) is True
    (decoded,) = worker_decode_raw_frame(q.sent[0], key)
    return decoded


def test_strict_proxy_trims_prompt_tail_and_worker_restores_length() -> None:
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )

    req = _native_request(
        30,
        request_type="generation_only",
        disagg_request_id=1 << 40,
        ctx_request_id=777,
        first_gen_tokens=[44],
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
    )
    req._prompt_tail_tokens = 2
    proto = encode_generation_requests([req]).submit_batch.requests[0]
    assert list(proto.prompt_tokens) == [7, 8]
    assert proto.disagg.prompt_tail_omitted_tokens == 2

    reset_global_wire_stats()
    rebuilt = _send_and_decode(req, "strict")
    assert list(rebuilt.prompt_token_ids) == [0, 0, 7, 8]
    assert rebuilt.prompt_len == req.prompt_len == 4
    assert list(req.prompt_token_ids) == [5, 6, 7, 8]
    assert get_global_wire_stats()["pickle_fallbacks"] == 0
    reset_global_wire_stats()


@pytest.mark.parametrize(
    "phase,tokens,omitted,engine_limit,error",
    [
        (pb.common_pb2.PHASE_AGGREGATED, [4], 1, None, "requires generation_only"),
        (pb.common_pb2.PHASE_CONTEXT_ONLY, [4], 1, None, "requires generation_only"),
        (pb.common_pb2.PHASE_GENERATION_ONLY, [], 1, None, "non-empty tail"),
        (pb.common_pb2.PHASE_GENERATION_ONLY, [4], 1 << 20, None, "exceeds max_seq_len"),
        (pb.common_pb2.PHASE_GENERATION_ONLY, [4], 4, 4, "exceeds max_seq_len"),
        (pb.common_pb2.PHASE_CONTEXT_ONLY, [1, 2, 3, 4], 0, 2, None),
    ],
)
def test_worker_restores_only_valid_bounded_generation_tails(
    phase: int,
    tokens: list[int],
    omitted: int,
    engine_limit: int | None,
    error: str | None,
) -> None:
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import _decode_and_reconstruct_or_error

    request = pb.request_pb2.Request(
        handle=31,
        phase=phase,
        prompt_tokens=tokens,
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=1),
    )
    request.disagg.prompt_tail_omitted_tokens = omitted
    worker = types.SimpleNamespace(
        max_seq_len=engine_limit,
        engine=types.SimpleNamespace(max_seq_len=engine_limit),
    )
    decoded = _decode_and_reconstruct_or_error(request, worker)
    if error is not None:
        assert isinstance(decoded, ErrorResponse)
        assert error in decoded.error_msg
    else:
        assert decoded.prompt_token_ids == tokens


@pytest.mark.parametrize("mode", ["auto", "strict"])
def test_proxy_carries_disaggregated_requests(mode: str) -> None:
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )

    reset_global_wire_stats()
    ctx = _send_and_decode(
        _native_request(
            31,
            request_type="context_only",
            disagg_request_id=1 << 40,
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        mode,
    )
    dp = ctx.disaggregated_params
    assert dp.request_type == "context_only"
    assert dp.disagg_request_id == 1 << 40
    assert dp.schedule_style is DisaggScheduleStyle.GENERATION_FIRST

    gen = _send_and_decode(
        _native_request(
            32,
            request_type="generation_only",
            disagg_request_id=1 << 40,
            ctx_request_id=777,
            ctx_dp_rank=0,
            ctx_info_endpoint="tcp://10.0.0.1:19000",
            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
            opaque_state=b"state",
            first_gen_tokens=[44],
            first_gen_log_probs=[{44: Logprob(-0.25, 1)}],
            draft_tokens=[45],
            ctx_usage={"prompt_tokens": 4, "prompt_tokens_details": {"cached_tokens": 1}},
            orig_elapsed_s=0.25,
        ),
        mode,
    )
    dp = gen.disaggregated_params
    assert dp.request_type == "generation_only"
    assert dp.schedule_style is DisaggScheduleStyle.CONTEXT_FIRST
    assert (dp.disagg_request_id, dp.ctx_request_id, dp.ctx_dp_rank) == (1 << 40, 777, 0)
    assert dp.ctx_info_endpoint == "tcp://10.0.0.1:19000"
    assert dp.opaque_state == b"state"
    assert dp.first_gen_tokens == [44] and dp.draft_tokens == [45]
    assert dp.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 1
    assert dp.orig_elapsed_s == pytest.approx(0.25)
    (lp,) = dp.first_gen_log_probs
    assert isinstance(lp[44], Logprob) and lp[44].logprob == pytest.approx(-0.25)
    cpp = dp.get_context_phase_params()
    assert cpp.req_id == 1 << 40 and list(cpp.first_gen_tokens) == [44]
    assert get_global_wire_stats()["pickle_fallbacks"] == 0
    reset_global_wire_stats()


def test_proxy_rejects_an_invalid_external_tensor_in_strict_mode() -> None:
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    reset_global_wire_stats()
    q = _CapQueue(os.urandom(32))
    req = _native_request(
        33, request_type="generation_only", mrope_position_ids_handle={"handle": 1}
    )
    assert proxy_send_request(q, req, mode="auto") is False
    assert q.sent == [] and get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(StrictProtoWireError, match="external tensor handle"):
        proxy_send_request(q, req, mode="strict")
    assert q.sent == []
    reset_global_wire_stats()


def test_worker_publishes_context_done_and_frontend_adopts_handoff() -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    worker = _fake_worker(result_queue=lane)
    ctx_result = _context_result(log_probs=None)
    assert worker_publish_responses(worker, [_EngineResponse(41, 41, ctx_result)], mode="auto")
    assert len(lane.sent) == 1 and worker.popped == [41]
    assert get_global_wire_stats()["pickle_fallbacks"] == 0

    (rsp,) = proxy_decode_raw_frame(lane.sent[0], key)
    gen_result = GenerationResultBase(41, SamplingParams(max_tokens=1))
    gen_result._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=1 << 42
    )
    gen_result._handle_response(rsp)
    dp = gen_result.disaggregated_params
    assert dp is not None
    assert dp.request_type == "context_only"
    assert dp.ctx_request_id == 1 << 42
    assert dp.opaque_state == b"nixl-state-blob"
    assert dp.ctx_info_endpoint == "tcp://10.0.0.1:19000"
    assert dp.ctx_dp_rank == 0
    assert dp.remote_tail_start == 3
    assert dp.ctx_usage is not None
    assert dp.ctx_usage["prompt_tokens"] == 4
    assert gen_result._outputs[0].token_ids == [44]
    reset_global_wire_stats()


def test_auto_worker_falls_back_for_malformed_results() -> None:
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_global_wire_stats,
        worker_publish_responses,
    )

    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    worker = _fake_worker(result_queue=lane)
    batch = [
        _EngineResponse(1, 1, _context_result()),
        _EngineResponse(
            2, 2, ZmqStepResult(output_token_ids=[[3]], mm_embedding_handles=[{"h": 1}])
        ),
    ]
    # auto: the whole batch takes the pickle path before any state changes.
    assert worker_publish_responses(worker, batch, mode="auto") is False
    assert lane.sent == [] and worker.popped == []
    reset_global_wire_stats()


def test_strict_worker_fails_only_the_request_with_a_malformed_result() -> None:
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_global_wire_stats,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    aborted: list[int] = []
    worker = _fake_worker(
        result_queue=lane, abort_request=aborted.append, _wire_external_tensor_result_clients={2}
    )
    batch = [
        _EngineResponse(1, 1, _context_result()),
        _EngineResponse(
            2, 2, ZmqStepResult(output_token_ids=[[3]], mm_embedding_handles=[{"h": 1}])
        ),
    ]
    # strict: the batch is still published, request 2 gets an error and is aborted.
    assert worker_publish_responses(worker, batch, mode="strict") is True
    assert aborted == [2] and 2 in worker._refused_client_ids and 2 in worker.popped
    (frame,) = lane.sent
    decoded = proxy_decode_raw_frame(frame, key)
    errors = [r for r in decoded if isinstance(r, ErrorResponse)]
    assert [e.client_id for e in errors] == [2]
    assert "mm_embedding_handles" in str(errors[0].error_msg)
    assert any(getattr(r, "client_id", None) == 1 for r in decoded if r not in errors)
    reset_global_wire_stats()


@pytest.mark.parametrize("mode", ["auto", "strict"])
def test_worker_skips_descriptor_validation_for_responses_it_will_not_publish(mode: str) -> None:
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_global_wire_stats,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    aborted: list[int] = []
    worker = _fake_worker(
        result_queue=lane,
        abort_request=aborted.append,
        _refused_client_ids={3},
        _has_background_error=lambda: True,
        _create_error_response=lambda rsp: ErrorResponse(
            rsp.client_id, "background error", rsp.request_id
        ),
    )
    mm_result = ZmqStepResult(output_token_ids=[[3]], mm_embedding_handles=[{"h": 1}])
    batch = [_EngineResponse(2, 2, mm_result), _EngineResponse(3, 3, mm_result)]
    # Request 3 is dropped and request 2 is replaced by the background error, so neither result
    # is published and neither falls back or is refused for its invalid descriptor.
    assert worker_publish_responses(worker, batch, mode=mode) is True
    assert aborted == []
    (frame,) = lane.sent
    decoded = proxy_decode_raw_frame(frame, key)
    assert [(r.client_id, r.error_msg) for r in decoded] == [(2, "background error")]
    reset_global_wire_stats()


def test_multi_beam_context_done_distributes_first_gen_tokens_per_beam() -> None:
    """Multi-beam CONTEXT_DONE distributes first_gen_tokens[i] to beam i instead of [[t0, t1], []]."""
    from tensorrt_llm.executor.zmq_wire import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[11, 22],
        req_id=12345,
        opaque_state=b"nixl-beam",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    res = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[0, 0],
        log_probs=None,
        first_gen_log_probs=[-0.2, -0.5],
        replace_from=0,
    )
    smsg = encode_step_responses([ZmqStepResponse(701, 701, result=res)], frame_seq=1)
    decoded_rows = decode_step_frame(smsg, prefer_torch=False)
    assert len(decoded_rows) == 2
    assert decoded_rows[0].result.output_token_ids == [[11]]
    assert decoded_rows[1].result.output_token_ids == [[22]]

    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    results_map = {
        701: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=4, use_beam_search=True, best_of=2)
        )
    }
    (coalesced,) = proxy_decode_raw_frame(raw, key, results_map=results_map)
    assert coalesced.result.output_token_ids == [[11], [22]]
    assert coalesced.result.context_phase_params.first_gen_tokens == [11, 22]
    assert coalesced.result.is_final is True


def test_first_token_logprobs_sentinel_and_out_of_topk_ranks() -> None:
    """Empty first_gen_tokens must not misidentify token 0 as chosen; out-of-top-k ranks stay intact."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        decode_first_token_logprobs,
        encode_first_token_logprobs,
    )

    # Empty first_gen_tokens with token 0 present at rank 10 must pick rank-1 token 42, not token 0.
    encoded = encode_first_token_logprobs(
        [{0: Logprob(-5.0, rank=10), 42: Logprob(-0.1, rank=1)}],
        [],
    )
    assert len(encoded) == 1
    assert encoded[0].token_id == 42 and encoded[0].rank == 1

    # Out-of-top-k sampled token 999 preserves top-k ranks 1..2 and its own rank 15 without shifting.
    encoded2 = encode_first_token_logprobs(
        [{999: Logprob(-8.5, rank=15), 10: Logprob(-0.2, rank=1), 20: Logprob(-0.5, rank=2)}],
        [999],
    )
    (decoded2,) = decode_first_token_logprobs(encoded2)
    assert set(decoded2.keys()) == {10, 20, 999}
    assert decoded2[10].rank == 1 and decoded2[20].rank == 2 and decoded2[999].rank == 15
    assert decoded2[999].logprob == pytest.approx(-8.5)

    # k=0 with explicit rank > 0 decodes to a dict preserving token_id and rank.
    encoded_k0 = encode_first_token_logprobs([{77: Logprob(-3.0, rank=12)}], [77])
    (decoded_k0,) = decode_first_token_logprobs(encoded_k0)
    assert isinstance(decoded_k0, dict) and decoded_k0[77].rank == 12
    assert decoded_k0[77].logprob == pytest.approx(-3.0)


def test_context_done_distributes_when_beam_width_exceeds_num_return_beams_and_ignores_non_ctx_rows() -> (
    None
):
    """Distribute first_gen_tokens when beam_width > num_return_beams and ignore non-CONTEXT_DONE rows."""
    from tensorrt_llm.executor.zmq_wire import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    # Case 1: beam_width=4, num_return_beams=2 -> 2 CONTEXT_DONE rows, 4 first_gen_tokens.
    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[11, 22, 33, 44],
        req_id=54321,
        opaque_state=b"nixl-beam4",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    res = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[0, 0],
        log_probs=None,
        first_gen_log_probs=[-0.1, -0.2],
        replace_from=0,
    )
    smsg = encode_step_responses([ZmqStepResponse(702, 702, result=res)], frame_seq=2)
    decoded_rows = decode_step_frame(smsg, prefer_torch=False)
    assert len(decoded_rows) == 2
    assert decoded_rows[0].result.output_token_ids == [[11]]
    assert decoded_rows[1].result.output_token_ids == [[22]]

    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    results_map = {
        702: types.SimpleNamespace(
            sampling_params=SamplingParams(max_tokens=4, use_beam_search=True, best_of=4, n=2)
        )
    }
    (coalesced,) = proxy_decode_raw_frame(raw, key, results_map=results_map)
    assert coalesced.result.output_token_ids == [[11], [22]]

    # Case 2: beam_width=4, num_return_beams=1 -> 1 CONTEXT_DONE row, 4 first_gen_tokens.
    res_single = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11]],
        finish_reasons=[0],
        log_probs=None,
        first_gen_log_probs=[-0.1],
        replace_from=0,
    )
    smsg_single = encode_step_responses([ZmqStepResponse(703, 703, result=res_single)], frame_seq=3)
    (dec_single,) = decode_step_frame(smsg_single, prefer_torch=False)
    assert dec_single.result.output_token_ids == [[11]]

    # Case 3: A non-CONTEXT_DONE empty-token row sharing the same handle in the same frame must not
    # be swept into the CONTEXT_DONE distribution group or have its tokens overwritten.
    ctx_rows = list(wc.decode_frame(smsg.frame))
    extra_empty_row = wc.FrameRow(
        handle=702,
        tokens=[],
        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
        row_flags=0,
        seq=2,
        replace_from=wc.NO_REPLACE_FROM,
        cum_logprob=None,
        extra=None,
    )
    mixed_frame = wc.encode_frame(
        ctx_rows + [extra_empty_row], frame_seq=4, iter_first=1, iter_last=1
    )
    mixed_smsg = pb.session_pb2.ServerMessage(frame=mixed_frame)
    mixed_decoded = decode_step_frame(mixed_smsg, prefer_torch=False)
    assert len(mixed_decoded) == 3
    assert mixed_decoded[0].result.output_token_ids == [[11]]
    assert mixed_decoded[1].result.output_token_ids == [[22]]
    assert mixed_decoded[2].result.output_token_ids == [[]]


def test_disagg_generation_only_omitted_first_token_and_cumulative_logprobs() -> None:
    """len(lp) == len(tokens) - 1 omits token 0 cleanly; len(lp) > len(tokens) truncates to tokens."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    # Case 1: generation_only without first_gen_log_probs -> 3 tokens, 2 dict logprobs.
    res_omit = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10, 20, 30]],
        log_probs=[
            [
                {20: Logprob(-0.2, rank=1), 21: Logprob(-1.1, rank=2)},
                {30: Logprob(-0.4, rank=1), 31: Logprob(-2.0, rank=2)},
            ]
        ],
        finish_reasons=[1],
    )
    smsg_omit = encode_step_responses([ZmqStepResponse(801, 801, result=res_omit)], frame_seq=1)
    (dec_omit,) = decode_step_frame(smsg_omit, prefer_torch=False)
    assert dec_omit.result.output_token_ids == [[10, 20, 30]]
    assert dec_omit.result.log_probs is not None
    assert len(dec_omit.result.log_probs[0]) == 2
    assert dec_omit.result.log_probs[0][0][20].logprob == pytest.approx(-0.2)
    assert dec_omit.result.log_probs[0][1][30].logprob == pytest.approx(-0.4)

    gen_res = GenerationResultBase(801, SamplingParams(max_tokens=4, logprobs=2))
    gen_res._disaggregated_params = DisaggregatedParams(request_type="generation_only")
    gen_res._handle_response(dec_omit)
    assert gen_res._outputs[0].token_ids == [10, 20, 30]
    assert len(gen_res._outputs[0].logprobs) == 2

    # Case 2: generation_only with 1 token and 0 logprobs -> decodes without error.
    res_single_empty = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10]],
        log_probs=[[]],
        finish_reasons=[1],
    )
    smsg_se = encode_step_responses(
        [ZmqStepResponse(802, 802, result=res_single_empty)], frame_seq=2
    )
    (dec_se,) = decode_step_frame(smsg_se, prefer_torch=False)
    assert dec_se.result.output_token_ids == [[10]]
    assert dec_se.result.log_probs in (None, [[]])

    # Case 3: cumulative LogProbStorage with len(lp) > len(tokens) truncates cleanly to len(tokens).
    res_over = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[10, 20]],
        log_probs=[[-0.1, -0.2, -0.3, -0.4]],
        finish_reasons=[0],
    )
    smsg_over = encode_step_responses([ZmqStepResponse(803, 803, result=res_over)], frame_seq=3)
    (dec_over,) = decode_step_frame(smsg_over, prefer_torch=False)
    assert dec_over.result.log_probs is not None
    assert dec_over.result.log_probs[0] == pytest.approx([-0.1, -0.2])

    # Case 4: len(lp) < len(tokens) - 1 still raises ValueError.
    res_short = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[10, 20, 30]],
        log_probs=[[-0.1]],
        finish_reasons=[0],
    )
    with pytest.raises(ValueError):
        encode_step_responses([ZmqStepResponse(804, 804, result=res_short)], frame_seq=4)


def test_context_done_populates_log_probs_and_preserves_empty_and_none_rank() -> None:
    """CONTEXT_DONE populates res.log_probs (single & multi-beam), preserves {} and rank=None."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import ChannelTag, pack_raw_frame
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        decode_first_token_logprobs,
        encode_first_token_logprobs,
    )
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    # Empty dict {} roundtrips as {} (not scalar NaN float).
    enc_empty = encode_first_token_logprobs([{}], [44])
    (dec_empty,) = decode_first_token_logprobs(enc_empty)
    assert isinstance(dec_empty, dict) and dec_empty == {}

    # 1-entry dict with rank=None roundtrips as dict with rank=None (not scalar float or rank=1).
    enc_none_rk = encode_first_token_logprobs([{44: Logprob(-0.7, rank=None)}], [44])
    (dec_none_rk,) = decode_first_token_logprobs(enc_none_rk)
    assert isinstance(dec_none_rk, dict)
    assert set(dec_none_rk.keys()) == {44}
    assert dec_none_rk[44].logprob == pytest.approx(-0.7)
    assert dec_none_rk[44].rank is None

    # Multi-entry dict where sampled token has rank=None does not promote rank=None to position.
    enc_multi_none = encode_first_token_logprobs(
        [{44: Logprob(-0.7, rank=None), 45: Logprob(-1.2, rank=None)}], [44]
    )
    (dec_multi_none,) = decode_first_token_logprobs(enc_multi_none)
    assert isinstance(dec_multi_none, dict)
    assert dec_multi_none[44].rank is None
    assert dec_multi_none[44].logprob == pytest.approx(-0.7)
    assert dec_multi_none[45].logprob == pytest.approx(-1.2)

    # Single-beam CONTEXT_DONE populates res.log_probs and GenerationResult.outputs[0].logprobs.
    ctx_rsp = ZmqStepResponse(client_id=810, request_id=810, result=_context_result())
    smsg_ctx = encode_step_responses([ctx_rsp], frame_seq=1)
    (dec_ctx,) = decode_step_frame(smsg_ctx, prefer_torch=False)
    assert dec_ctx.result.log_probs is not None
    assert len(dec_ctx.result.log_probs) == 1 and len(dec_ctx.result.log_probs[0]) == 1
    assert dec_ctx.result.log_probs[0][0][44].logprob == pytest.approx(-0.25)

    gen_res = GenerationResultBase(810, SamplingParams(max_tokens=1, logprobs=2))
    gen_res._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=1 << 42
    )
    gen_res._handle_response(dec_ctx)
    assert gen_res._outputs[0].token_ids == [44]
    assert len(gen_res._outputs[0].logprobs) == 1
    assert gen_res._outputs[0].logprobs[0][44].logprob == pytest.approx(-0.25)

    # Multi-beam CONTEXT_DONE distributes first_gen_log_probs across beam rows so coalescing matches.
    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[11, 22],
        req_id=22222,
        opaque_state=b"nixl-beam-lp",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    res_mb = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[0, 0],
        log_probs=[
            [{11: ZmqLogprob(-0.2, 1)}],
            [{22: ZmqLogprob(-0.6, 1)}],
        ],
        replace_from=0,
    )
    smsg_mb = encode_step_responses([ZmqStepResponse(811, 811, result=res_mb)], frame_seq=2)
    dec_mb_rows = decode_step_frame(smsg_mb, prefer_torch=False)
    assert len(dec_mb_rows) == 2
    assert dec_mb_rows[0].result.log_probs is not None
    assert dec_mb_rows[1].result.log_probs is not None
    assert dec_mb_rows[0].result.log_probs[0][0][11].logprob == pytest.approx(-0.2)
    assert dec_mb_rows[1].result.log_probs[0][0][22].logprob == pytest.approx(-0.6)

    key = os.urandom(32)
    raw_mb = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg_mb.SerializeToString(), key)
    results_map = {
        811: types.SimpleNamespace(
            sampling_params=SamplingParams(
                max_tokens=4, use_beam_search=True, best_of=2, logprobs=1
            )
        )
    }
    (coalesced_mb,) = proxy_decode_raw_frame(raw_mb, key, results_map=results_map)
    assert coalesced_mb.result.output_token_ids == [[11], [22]]
    assert coalesced_mb.result.log_probs is not None
    assert len(coalesced_mb.result.log_probs) == 2
    assert coalesced_mb.result.log_probs[0][0][11].logprob == pytest.approx(-0.2)
    assert coalesced_mb.result.log_probs[1][0][22].logprob == pytest.approx(-0.6)


def test_ctx_chunk_stats_and_request_edge_cases() -> None:
    """Check beam flags, context chunk stats, and optional DP scheduling."""
    from tensorrt_llm.executor.zmq_wire.codec import uncarried_field_reason
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    # The explicit beam flag distinguishes single-beam requests.
    req_beam1 = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(use_beam_search=True, n=1, best_of=1),
        id=901,
    )
    assert uncarried_field_reason(req_beam1) is None
    assert encode_generation_requests([req_beam1]).submit_batch.requests[0].sampling.use_beam_search
    # A variable beam-width array remains supported alongside the flag.
    req_bwa = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(
            use_beam_search=True, n=1, best_of=1, beam_width_array=[2, 4]
        ),
        id=902,
    )
    assert uncarried_field_reason(req_bwa) is None

    # R2 #14: unset attention_dp_relax decodes to None (not True).
    req_dp = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        scheduling_params=types.SimpleNamespace(attention_dp_rank=1, attention_dp_relax=None),
        id=903,
    )
    dec_dp = _decode_one(req_dp)
    assert dec_dp.sched is not None
    assert dec_dp.sched["attention_dp_rank"] == 1
    assert dec_dp.sched["attention_dp_relax"] is None

    # R2 #11: ctx_chunks survives PromptInfo/FinalInfo roundtrip and is not clobbered by decode steps.
    step1 = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[10]],
        row_flags=wc.ROW_FLAG_FIRST_ROW,
        ctx_computed_tokens=128,
        ctx_first_begin=0,
        ctx_num_chunks=2,
    )
    step2 = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[20]],
    )
    step3 = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[30]],
        finish_reasons=[1],
        ctx_computed_tokens=128,
        ctx_first_begin=0,
        ctx_num_chunks=2,
    )
    smsg1 = encode_step_responses([ZmqStepResponse(904, 904, result=step1)], frame_seq=1)
    smsg2 = encode_step_responses([ZmqStepResponse(904, 904, result=step2)], frame_seq=2)
    smsg3 = encode_step_responses([ZmqStepResponse(904, 904, result=step3)], frame_seq=3)
    (dec1,) = decode_step_frame(smsg1, prefer_torch=False)
    (dec2,) = decode_step_frame(smsg2, prefer_torch=False)
    (dec3,) = decode_step_frame(smsg3, prefer_torch=False)
    assert (
        dec1.result.ctx_computed_tokens,
        dec1.result.ctx_first_begin,
        dec1.result.ctx_num_chunks,
    ) == (128, 0, 2)
    assert (
        dec2.result.ctx_computed_tokens,
        dec2.result.ctx_first_begin,
        dec2.result.ctx_num_chunks,
    ) == (0, -1, 0)
    assert (
        dec3.result.ctx_computed_tokens,
        dec3.result.ctx_first_begin,
        dec3.result.ctx_num_chunks,
    ) == (128, 0, 2)

    gen_res = GenerationResultBase(904, SamplingParams(max_tokens=4))
    gen_res._handle_response(dec1)
    assert (gen_res.ctx_computed_tokens, gen_res.ctx_first_begin, gen_res.ctx_num_chunks) == (
        128,
        0,
        2,
    )
    # Intermediate streaming step with default ctx_* does NOT clobber recorded metadata.
    gen_res._handle_response(dec2)
    assert (gen_res.ctx_computed_tokens, gen_res.ctx_first_begin, gen_res.ctx_num_chunks) == (
        128,
        0,
        2,
    )
    gen_res._handle_response(dec3)
    assert (gen_res.ctx_computed_tokens, gen_res.ctx_first_begin, gen_res.ctx_num_chunks) == (
        128,
        0,
        2,
    )
