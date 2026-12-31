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
import sys
import types
from pathlib import Path
from typing import Optional

import pytest

__extra_import_path__ = ["."]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _zmq_wire_test_helpers import (  # noqa: E402
    LocalBlobStore,
    require_row_extra,
    require_step_result,
)

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.disaggregated_params import DisaggregatedParams as _BaseDisaggregatedParams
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
    logprobs_simple_format: bool = False
    logprob_rank: Optional[bool] = None
    prompt_logprobs: Optional[int] = None
    prompt_logprobs_simple_format: bool = False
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


def test_generation_only_pairing_id_fallback_and_authority() -> None:
    """Context-first fallback leaves msg.request_id unset while populating handoff; explicit wins."""
    # Fallback: disagg_request_id unset, ctx_request_id=42 -> msg.request_id remains unset,
    # handoff carries effective_pairing_id=42 and ctx_engine_request_id=42, and decode preserves
    # disagg_request_id=None so ExecutorRequestQueue allocates distinct local engine IDs.
    dp_fallback = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=None,
        ctx_request_id=42,
        schedule_style=_ScheduleStyle.CONTEXT_FIRST,
    )
    pb_fallback = encode_generation_requests(
        [_request([5, 6], dp_fallback, id=304)]
    ).submit_batch.requests[0]
    assert not pb_fallback.disagg.HasField("request_id")
    ho_fallback = pb.disagg_pb2.KvHandoff.FromString(pb_fallback.disagg.handoff.handoff_bytes)
    assert ho_fallback.disagg_request_id == 42
    assert ho_fallback.ctx_engine_request_id == 42
    d_fallback = _decode_one(_request([5, 6], dp_fallback, id=304)).disagg
    assert d_fallback["disagg_request_id"] is None
    assert d_fallback["ctx_request_id"] == 42

    # Authority: explicit disagg_request_id=99 wins over ctx_request_id=42 in both wire fields.
    dp_explicit = types.SimpleNamespace(
        request_type="generation_only",
        disagg_request_id=99,
        ctx_request_id=42,
        schedule_style=_ScheduleStyle.CONTEXT_FIRST,
    )
    pb_explicit = encode_generation_requests(
        [_request([5, 6], dp_explicit, id=305)]
    ).submit_batch.requests[0]
    assert pb_explicit.disagg.HasField("request_id")
    assert pb_explicit.disagg.request_id == 99
    ho_explicit = pb.disagg_pb2.KvHandoff.FromString(pb_explicit.disagg.handoff.handoff_bytes)
    assert ho_explicit.disagg_request_id == 99
    assert ho_explicit.ctx_engine_request_id == 42
    d_explicit = _decode_one(_request([5, 6], dp_explicit, id=305)).disagg
    assert d_explicit["disagg_request_id"] == 99
    assert d_explicit["ctx_request_id"] == 42

    # Two independent context servers both issuing ctx_request_id=1 with disagg_request_id=None
    # keep disagg_request_id=None after round-trip so the generation engine does not collide on id=1.
    ctx_a = _request(
        [5, 6],
        types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=None,
            ctx_request_id=1,
            ctx_info_endpoint="tcp://10.0.0.1:19000",
            schedule_style=_ScheduleStyle.CONTEXT_FIRST,
        ),
        id=306,
    )
    ctx_b = _request(
        [7, 8],
        types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=None,
            ctx_request_id=1,
            ctx_info_endpoint="tcp://10.0.0.2:19000",
            schedule_style=_ScheduleStyle.CONTEXT_FIRST,
        ),
        id=307,
    )
    batch = encode_generation_requests([ctx_a, ctx_b])
    for pb_req in batch.submit_batch.requests:
        assert not pb_req.disagg.HasField("request_id")
        ho = pb.disagg_pb2.KvHandoff.FromString(pb_req.disagg.handoff.handoff_bytes)
        assert ho.disagg_request_id == 1
        assert ho.ctx_engine_request_id == 1
    decoded_batch = decode_submit_batch(batch, prefer_torch=False)
    for dec, expected_ep in zip(decoded_batch, ("tcp://10.0.0.1:19000", "tcp://10.0.0.2:19000")):
        assert dec.disagg["disagg_request_id"] is None
        assert dec.disagg["ctx_request_id"] == 1
        assert dec.disagg["ctx_info_endpoint"] == expected_ep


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
    assert require_row_extra(row).handoff.mac == b"" and require_row_extra(row).handoff.key_id == ""
    assert require_row_extra(row).final_info.usage.completion_tokens == 0
    assert require_row_extra(row).final_info.prefill_usage.prompt_tokens == 4
    assert require_row_extra(row).final_info.prefill_usage.cached_tokens == 2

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
    assert require_row_extra(row2).handoff == require_row_extra(row).handoff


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
    handoff = pb.disagg_pb2.KvHandoff.FromString(require_row_extra(row).handoff.handoff_bytes)
    assert not handoff.HasField("ctx_dp_rank")
    assert not handoff.HasField("remote_tail_start")
    assert not handoff.HasField("multimodal")
    assert not require_row_extra(row).final_info.HasField("prefill_usage")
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
    assert require_row_extra(row).HasField("handoff")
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
    assert require_row_extra(rows[0]).prompt_info.prefill_usage.cached_tokens == 4
    assert not require_row_extra(rows[0]).HasField("final_info")
    assert require_row_extra(rows[1]).final_info.prefill_usage.prompt_tokens == 9
    assert not require_row_extra(rows[1]).HasField("handoff")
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

    tail = _request([1, 2, 3])
    tail._prompt_tail_tokens = 2
    handles = _request(
        [1, 2],
        types.SimpleNamespace(request_type="context_only", mrope_position_ids_handle={"h": 1}),
    )
    unknown = _request([1], types.SimpleNamespace(request_type="encode_only"))
    embeds = _request(
        [1, 2], types.SimpleNamespace(request_type="context_only", prompt_embeds=object())
    )
    for req in (tail, unknown, embeds):
        assert unsupported_request_reason(req) is not None
        with pytest.raises(DisaggNotSupportedError):
            encode_generation_requests([req])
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
    assert rebuilt._prompt_trimmed_prefix == 2
    assert rebuilt._prompt_token_ids_i32 is not None
    assert rebuilt._prompt_token_ids_i32.tolist() == [7, 8]
    assert rebuilt.prompt_len == req.prompt_len == 4
    assert rebuilt.num_prompt_tokens == 4
    with pytest.raises(RuntimeError, match="gen_prompt_tail_tokens"):
        _ = rebuilt.prompt_token_ids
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
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_publish_responses,
    )

    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    worker = _fake_worker(result_queue=lane)
    worker._wire_external_tensor_result_clients = {2}
    batch = [
        _EngineResponse(1, 1, _context_result()),
        _EngineResponse(
            2, 2, ZmqStepResult(output_token_ids=[[3]], mm_embedding_handles=[{"h": 1}])
        ),
    ]
    # auto: the whole batch takes the pickle path before any state changes.
    assert worker_publish_responses(worker, batch, mode="auto") is False
    assert lane.sent == [] and worker.popped == []
    assert get_global_wire_stats()["pickle_fallbacks"] == 1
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
    non_errors = [r for r in decoded if not isinstance(r, ErrorResponse)]
    assert [r.client_id for r in non_errors] == [1]
    ok_res = non_errors[0].result
    assert ok_res.is_final is True
    assert ok_res.output_token_ids == [[44]]
    assert ok_res.context_phase_params is not None
    assert ok_res.context_phase_params.req_id == 1 << 42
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
    assert require_step_result(coalesced).output_token_ids == [[11], [22]]
    assert require_step_result(coalesced).context_phase_params.first_gen_tokens == [11, 22]
    assert require_step_result(coalesced).is_final is True


def test_first_token_logprobs_sentinel_and_out_of_topk_ranks() -> None:
    """Empty first_gen_tokens must not misidentify token 0 as chosen; out-of-top-k ranks stay intact."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        decode_first_token_logprobs,
        encode_first_token_logprobs,
    )

    # Empty first_gen_tokens with top-1 token 42 (rank 1) and out-of-topk token 0 (rank 10):
    # token 0 is identified as the out-of-topk sampled token while rank-1 token 42 stays in topk,
    # round-tripping both ranks losslessly (whereas with ranks {1, 2}, rank-1 token 42 is chosen).
    encoded = encode_first_token_logprobs(
        [{0: Logprob(-5.0, rank=10), 42: Logprob(-0.1, rank=1)}],
        [],
    )
    assert len(encoded) == 1
    assert encoded[0].token_id == 0 and encoded[0].rank == 10
    (decoded_ootk,) = decode_first_token_logprobs(encoded)
    assert decoded_ootk[42].rank == 1 and decoded_ootk[0].rank == 10

    # Empty first_gen_tokens with contiguous top-2 ranks {0: rank=2, 42: rank=1} picks rank-1 token 42.
    encoded_contig = encode_first_token_logprobs(
        [{0: Logprob(-5.0, rank=2), 42: Logprob(-0.1, rank=1)}],
        [],
    )
    assert len(encoded_contig) == 1
    assert encoded_contig[0].token_id == 42 and encoded_contig[0].rank == 1
    (decoded_contig,) = decode_first_token_logprobs(encoded_contig)
    assert decoded_contig[42].rank == 1 and decoded_contig[0].rank == 2

    # Out-of-top-k sampled token 999 preserves top-k ranks 1..2 and its own rank 15 without shifting.
    encoded2 = encode_first_token_logprobs(
        [{999: Logprob(-8.5, rank=15), 10: Logprob(-0.2, rank=1), 20: Logprob(-0.5, rank=2)}],
        [999],
    )
    (decoded2,) = decode_first_token_logprobs(encoded2)
    assert isinstance(decoded2, dict)
    assert set(decoded2) == {10, 20, 999}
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
    assert require_step_result(coalesced).output_token_ids == [[11], [22]]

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

    # Case 2: generation_only with 1 token and 0 logprobs -> preserves log_probs=[[]] (not None).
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
    assert dec_se.result.log_probs == [[]]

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

    # Multi-entry dict with ranked non-target candidate preserves sampled rank=None and candidate rank.
    enc_multi_ranked = encode_first_token_logprobs(
        [{44: Logprob(-0.7, rank=None), 45: Logprob(-1.2, rank=1)}], [44]
    )
    (dec_multi_ranked,) = decode_first_token_logprobs(enc_multi_ranked)
    assert isinstance(dec_multi_ranked, dict)
    assert dec_multi_ranked[44].rank is None
    assert dec_multi_ranked[44].logprob == pytest.approx(-0.7)
    assert dec_multi_ranked[45].rank == 1
    assert dec_multi_ranked[45].logprob == pytest.approx(-1.2)

    # Multi-entry dict with an unranked non-target candidate cannot be encoded without fabricating
    # a rank: direct encode raises DisaggNotSupportedError, and unsupported_*_reason reports it
    # so auto mode falls back cleanly to pickle and strict mode rejects cleanly.
    unranked_lps = [{44: Logprob(-0.7, rank=None), 45: Logprob(-1.2, rank=None)}]
    with pytest.raises(DisaggNotSupportedError):
        encode_first_token_logprobs(unranked_lps, [44])

    req_unranked = _request(
        [1, 2],
        types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=7,
            first_gen_tokens=[44],
            first_gen_log_probs=unranked_lps,
        ),
        id=812,
    )
    assert unsupported_request_reason(req_unranked) is not None
    with pytest.raises(DisaggNotSupportedError):
        encode_generation_requests([req_unranked])

    res_unranked = _context_result(log_probs=None, first_gen_log_probs=unranked_lps)
    assert unsupported_result_reason(res_unranked) is not None
    with pytest.raises(DisaggNotSupportedError):
        encode_step_responses([ZmqStepResponse(813, 813, result=res_unranked)], frame_seq=3)

    res_unranked_row_lp = _context_result(log_probs=[unranked_lps])
    assert unsupported_result_reason(res_unranked_row_lp) is not None
    with pytest.raises(DisaggNotSupportedError):
        encode_step_responses([ZmqStepResponse(814, 814, result=res_unranked_row_lp)], frame_seq=4)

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
    assert require_step_result(coalesced_mb).output_token_ids == [[11], [22]]
    assert require_step_result(coalesced_mb).log_probs is not None
    assert len(require_step_result(coalesced_mb).log_probs) == 2
    assert require_step_result(coalesced_mb).log_probs[0][0][11].logprob == pytest.approx(-0.2)
    assert require_step_result(coalesced_mb).log_probs[1][0][22].logprob == pytest.approx(-0.6)


def test_ctx_chunk_stats_and_request_edge_cases() -> None:
    """Verify beam search width validation, ctx_chunks preservation, and unset dp_relax."""
    from tensorrt_llm.executor.zmq_wire.codec import uncarried_field_reason
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    # Explicit use_beam_search=True with best_of<=1 and no beam_width_array is now carried
    # directly via SamplingParams.use_beam_search=True.
    req_beam1 = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(use_beam_search=True, n=1, best_of=1),
        id=901,
    )
    assert uncarried_field_reason(req_beam1) is None
    dec_beam1 = _decode_one(req_beam1)
    assert dec_beam1.sampling.get("use_beam_search") is True
    # With beam_width_array or best_of > 1 it also remains carryable.
    req_bwa = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(
            use_beam_search=True, n=1, best_of=1, beam_width_array=[2, 4]
        ),
        id=902,
    )
    assert uncarried_field_reason(req_bwa) is None

    # Unset attention_dp_relax decodes to None (not True).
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

    # ctx_chunks survives PromptInfo/FinalInfo roundtrip and is not clobbered by decode steps.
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


def test_nested_first_gen_logprobs_rejected_and_falls_back_in_auto_mode() -> None:
    """Nested per-beam list/tuple entries in first_gen_log_probs fall back cleanly instead of flattening."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        decode_first_token_logprobs,
        encode_first_token_logprobs,
    )
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    nested_list_lps = [[{10: Logprob(-0.2, rank=1)}]]
    nested_tuple_lps = [({10: Logprob(-0.2, rank=1)},)]

    for nested_lps in (nested_list_lps, nested_tuple_lps):
        with pytest.raises(DisaggNotSupportedError, match="nested per-beam"):
            encode_first_token_logprobs(nested_lps, [10])

        req_nested = _request(
            [1, 2],
            types.SimpleNamespace(
                request_type="generation_only",
                disagg_request_id=71,
                first_gen_tokens=[10],
                first_gen_log_probs=nested_lps,
            ),
            id=911,
        )
        req_reason = unsupported_request_reason(req_nested)
        assert req_reason is not None and "nested" in req_reason
        with pytest.raises(DisaggNotSupportedError):
            encode_generation_requests([req_nested])

        res_nested = _context_result(
            context_phase_params=ZmqContextPhaseParams(first_gen_tokens=[10], req_id=71),
            log_probs=None,
            first_gen_log_probs=nested_lps,
        )
        res_reason = unsupported_result_reason(res_nested)
        assert res_reason is not None and "nested" in res_reason
        with pytest.raises(DisaggNotSupportedError):
            encode_step_responses([ZmqStepResponse(912, 912, result=res_nested)], frame_seq=1)

    # Auto mode falls back to pickle (preserving exact nested shape) and strict mode raises.
    reset_global_wire_stats()
    q = _CapQueue(os.urandom(32))
    native_nested = _native_request(
        913,
        request_type="generation_only",
        disagg_request_id=72,
        first_gen_tokens=[10],
        first_gen_log_probs=nested_list_lps,
    )
    assert proxy_send_request(q, native_nested, mode="auto") is False
    assert q.sent == [] and get_global_wire_stats()["pickle_fallbacks"] == 1
    with pytest.raises(DisaggNotSupportedError):
        proxy_send_request(q, native_nested, mode="strict")
    assert q.sent == []

    lane = _CapQueue(os.urandom(32))
    worker = _fake_worker(result_queue=lane)
    res_nested_pub = _context_result(
        context_phase_params=ZmqContextPhaseParams(first_gen_tokens=[10], req_id=72),
        log_probs=None,
        first_gen_log_probs=nested_list_lps,
    )
    assert (
        worker_publish_responses(worker, [_EngineResponse(914, 914, res_nested_pub)], mode="auto")
        is False
    )
    assert lane.sent == [] and worker.popped == []
    reset_global_wire_stats()

    # Flat list continues to round-trip without error.
    flat_lps = [{10: Logprob(-0.2, rank=1)}]
    encoded_flat = encode_first_token_logprobs(flat_lps, [10])
    (decoded_flat,) = decode_first_token_logprobs(encoded_flat)
    assert isinstance(decoded_flat, dict)
    assert decoded_flat[10].logprob == pytest.approx(-0.2) and decoded_flat[10].rank == 1

    req_flat = _request(
        [1, 2],
        types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=73,
            first_gen_tokens=[10],
            first_gen_log_probs=flat_lps,
        ),
        id=915,
    )
    assert unsupported_request_reason(req_flat) is None
    dec_flat = _decode_one(req_flat).disagg
    assert len(dec_flat["first_gen_log_probs"]) == 1
    assert dec_flat["first_gen_log_probs"][0][10].logprob == pytest.approx(-0.2)
    assert dec_flat["first_gen_log_probs"][0][10].rank == 1

    res_flat = _context_result(
        context_phase_params=ZmqContextPhaseParams(first_gen_tokens=[10], req_id=73),
        log_probs=None,
        first_gen_log_probs=flat_lps,
    )
    assert unsupported_result_reason(res_flat) is None
    smsg_flat = encode_step_responses([ZmqStepResponse(916, 916, result=res_flat)], frame_seq=2)
    (out_flat,) = decode_step_frame(smsg_flat, prefer_torch=False)
    assert out_flat.result.first_gen_log_probs is not None
    assert out_flat.result.first_gen_log_probs[0][10].logprob == pytest.approx(-0.2)
    assert out_flat.result.first_gen_log_probs[0][10].rank == 1


def test_streaming_prompt_logprobs_nonzero_seq_does_not_use_sibling_token_fallback() -> None:
    """When seq_num != 0 and first_gen_token_by_client lacks handle, infer last target from entry."""
    from tensorrt_llm.executor.logprobs import Logprob, LogProbsResult
    from tensorrt_llm.executor.utils import ResponseWrapper

    # Prompt tokens [1, 50]; seq 0 sampled token 100 (rank 3, out-of-top-2 in last prompt LP entry),
    # while seq 1 sampled token 10 (which happens to be in top-2 of the last prompt LP entry).
    plp_entries = [
        {50: Logprob(-0.2, 1), 60: Logprob(-1.0, 2)},
        {10: Logprob(-0.3, 1), 20: Logprob(-0.8, 2), 100: Logprob(-2.5, 3)},
    ]
    seq1_rsp = ResponseWrapper(
        ZmqStepResponse(
            client_id=920,
            request_id=920,
            result=ZmqStepResult(
                is_final=False,
                is_request_done=False,
                sequence_index=1,
                output_token_ids=[[10]],
                finish_reasons=[0],
            ),
        ),
        LogProbsResult(prompt=plp_entries),
        None,
    )
    smsg = encode_step_responses(
        [seq1_rsp],
        frame_seq=1,
        prompt_token_ids_by_client={920: [1, 50]},
    )
    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    dec_plp = dec.result.prompt_logprobs
    assert dec_plp is not None
    assert dec_plp["ids"] == [50, 100]
    last_dec = dec_plp["entries"][1]
    assert set(last_dec.keys()) == {10, 20, 100}
    assert last_dec[10].rank == 1 and last_dec[20].rank == 2 and last_dec[100].rank == 3


def test_serialized_llm_result_unsupported_handoff_logprobs_no_mutation() -> None:
    """Serialized LlmResult handoff + unsupported _py_result logprobs detected without mutating _result."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.utils import ErrorResponse
    from tensorrt_llm.executor.zmq_wire.disagg_codec import result_has_handoff
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        reset_global_wire_stats,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    class _SerializedLlmResultStub:
        py_result_properties = frozenset(
            (
                "log_probs",
                "first_gen_log_probs",
                "mm_embedding_handles",
                "mrope_position_ids_handle",
                "mrope_position_deltas_handle",
            )
        )

        def __init__(
            self,
            *,
            is_final: bool,
            cpp: object,
            log_probs: object = None,
            first_gen_log_probs: object = None,
        ) -> None:
            self._result: object = b"serialized-cpp-result"
            self._py_result = types.SimpleNamespace(
                log_probs=log_probs,
                first_gen_log_probs=first_gen_log_probs,
                mm_embedding_handles=None,
                mrope_position_ids_handle=None,
                mrope_position_deltas_handle=None,
            )
            self.is_final = is_final
            self._cpp = cpp
            self.get_result_calls = 0
            self.deserialize_calls = 0

        def __getattr__(self, item: str) -> object:
            if item in self.py_result_properties:
                return getattr(self._py_result, item)
            return getattr(self._result, item)

        def get_result(self) -> object:
            self.get_result_calls += 1
            return types.SimpleNamespace(
                context_phase_params=self._cpp,
                output_token_ids=[[44]],
                finish_reasons=[0],
            )

        def deserialize(self) -> None:
            self.deserialize_calls += 1
            self._result = self.get_result()

    unranked_lps = [{44: Logprob(-0.7, rank=None), 45: Logprob(-1.2, rank=None)}]
    nested_lps = [[{44: Logprob(-0.2, rank=1)}]]
    cpp = ZmqContextPhaseParams(first_gen_tokens=[44], req_id=901)

    # Non-final serialized chunk skips get_result() entirely.
    non_final = _SerializedLlmResultStub(is_final=False, cpp=cpp, log_probs=[unranked_lps])
    assert result_has_handoff(non_final) is False
    assert unsupported_result_reason(non_final) is None
    assert non_final.get_result_calls == 0
    assert non_final.deserialize_calls == 0
    assert isinstance(non_final._result, bytes)

    # Final serialized chunk with unranked _py_result.log_probs is detected without mutating _result.
    final_unranked = _SerializedLlmResultStub(is_final=True, cpp=cpp, log_probs=[unranked_lps])
    reason = unsupported_result_reason(final_unranked)
    assert reason is not None and "unranked candidate" in reason
    assert final_unranked.get_result_calls == 1
    assert final_unranked.deserialize_calls == 0
    assert isinstance(final_unranked._result, bytes)
    assert result_has_handoff(final_unranked) is True
    assert isinstance(final_unranked._result, bytes)

    # Final serialized chunk with nested _py_result.first_gen_log_probs is also detected.
    final_nested = _SerializedLlmResultStub(is_final=True, cpp=cpp, first_gen_log_probs=nested_lps)
    reason_nested = unsupported_result_reason(final_nested)
    assert reason_nested is not None and "nested per-beam" in reason_nested
    assert final_nested.deserialize_calls == 0
    assert isinstance(final_nested._result, bytes)

    # End-to-end worker_publish_responses: auto falls back cleanly without mutating _result;
    # strict rejects only the unsupported request.
    key = os.urandom(32)
    reset_global_wire_stats()
    lane = _CapQueue(key)
    worker = _fake_worker(result_queue=lane)
    auto_res = _SerializedLlmResultStub(is_final=True, cpp=cpp, log_probs=[unranked_lps])
    assert (
        worker_publish_responses(worker, [_EngineResponse(930, 930, auto_res)], mode="auto")
        is False
    )
    assert lane.sent == [] and worker.popped == []
    assert auto_res.deserialize_calls == 0
    assert isinstance(auto_res._result, bytes)

    aborted: list[int] = []
    strict_worker = _fake_worker(result_queue=lane, abort_request=aborted.append)
    strict_bad = _SerializedLlmResultStub(is_final=True, cpp=cpp, log_probs=[unranked_lps])
    strict_batch = [
        _EngineResponse(931, 931, _context_result()),
        _EngineResponse(932, 932, strict_bad),
    ]
    assert worker_publish_responses(strict_worker, strict_batch, mode="strict") is True
    assert strict_bad.deserialize_calls == 0
    assert isinstance(strict_bad._result, bytes)
    (frame,) = lane.sent
    decoded = proxy_decode_raw_frame(frame, key)
    errors = [r for r in decoded if isinstance(r, ErrorResponse)]
    non_errors = [r for r in decoded if not isinstance(r, ErrorResponse)]
    assert [e.client_id for e in errors] == [932]
    assert "unranked candidate" in str(errors[0].error_msg)
    assert [r.client_id for r in non_errors] == [931]
    reset_global_wire_stats()


@pytest.mark.parametrize(
    ("field_name", "direct_value", "expected_substr"),
    [
        (
            "generation_logits",
            types.SimpleNamespace(dtype="torch.complex64"),
            "generation_logits",
        ),
        (
            "context_logits",
            types.SimpleNamespace(dtype="torch.complex64"),
            "context_logits",
        ),
        (
            "encoder_output",
            types.SimpleNamespace(dtype="torch.complex64"),
            "encoder_output",
        ),
        (
            "additional_context_outputs",
            {"hidden": types.SimpleNamespace(dtype="torch.complex64")},
            "additional_context_outputs",
        ),
        (
            "additional_generation_outputs",
            {"hidden": types.SimpleNamespace(dtype="torch.complex64")},
            "additional_generation_outputs",
        ),
    ],
)
def test_serialized_llm_result_direct_dict_tensors_checked_without_deserialize(
    field_name: str, direct_value: object, expected_substr: str
) -> None:
    """Direct __dict__ tensor overrides on serialized LlmResult are checked before _py_result."""
    from tensorrt_llm.executor.zmq_wire.codec import unsupported_result_tensor_reason

    class _SerializedTensorStub:
        generation_logits: RawTensor | None

        def __init__(self) -> None:
            self._result: object = b"serialized-cpp-result"
            self._py_result = types.SimpleNamespace(
                _context_logits=None,
                _generation_logits=None,
                _encoder_output=None,
                _additional_context_outputs=None,
                _additional_generation_outputs=None,
            )
            self.deserialize_calls = 0

        def deserialize(self) -> None:
            self.deserialize_calls += 1
            raise AssertionError("unsupported_result_tensor_reason must not call deserialize()")

    stub = _SerializedTensorStub()
    setattr(stub, field_name, direct_value)
    reason = unsupported_result_tensor_reason(stub)
    assert reason is not None
    assert expected_substr in reason
    assert "complex64" in reason
    assert stub.deserialize_calls == 0
    assert isinstance(stub._result, bytes)

    # When res.__dict__ explicitly shadows an unsupported _py_result slot with a supported tensor
    # (or None), Python attribute resolution wins and the shadowed _py_result slot is not reported.
    stub_shadow = _SerializedTensorStub()
    stub_shadow._py_result._generation_logits = types.SimpleNamespace(dtype="torch.complex64")
    stub_shadow.generation_logits = _f32((1, 2), [0.5, 1.5])
    assert unsupported_result_tensor_reason(stub_shadow) is None
    stub_shadow.generation_logits = None
    assert unsupported_result_tensor_reason(stub_shadow) is None
    assert stub_shadow.deserialize_calls == 0


def test_encode_step_responses_per_handle_seq_first_gen_token_lookup() -> None:
    """(handle, seq_num) takes precedence over handle in first_gen_token_by_client."""
    from tensorrt_llm.executor.logprobs import Logprob, LogProbsResult
    from tensorrt_llm.executor.utils import ResponseWrapper

    # Prompt tokens [1, 50]; seq 0 sampled token 100, seq 1 sampled token 200 (out-of-top-2
    # while token 100 happens to be in top-2 of seq 1's last prompt logprob entry).
    plp_seq0 = [
        {50: Logprob(-0.2, 1), 60: Logprob(-1.0, 2)},
        {100: Logprob(-0.3, 1), 20: Logprob(-0.8, 2)},
    ]
    plp_seq1 = [
        {50: Logprob(-0.2, 1), 60: Logprob(-1.0, 2)},
        {100: Logprob(-0.3, 1), 20: Logprob(-0.8, 2), 200: Logprob(-3.5, 5)},
    ]
    rsp_seq0 = ResponseWrapper(
        ZmqStepResponse(
            client_id=940,
            request_id=940,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=False,
                sequence_index=0,
                output_token_ids=[[100]],
                finish_reasons=[1],
            ),
        ),
        LogProbsResult(prompt=plp_seq0),
        None,
    )
    rsp_seq1 = ResponseWrapper(
        ZmqStepResponse(
            client_id=940,
            request_id=940,
            result=ZmqStepResult(
                is_final=True,
                is_request_done=True,
                sequence_index=1,
                output_token_ids=[[200]],
                finish_reasons=[1],
            ),
        ),
        LogProbsResult(prompt=plp_seq1),
        None,
    )
    smsg = encode_step_responses(
        [rsp_seq0, rsp_seq1],
        frame_seq=1,
        prompt_token_ids_by_client={940: [1, 50]},
        first_gen_token_by_client={940: 100, (940, 0): 100, (940, 1): 200},
    )
    dec0, dec1 = decode_step_frame(smsg, prefer_torch=False)
    assert dec0.result.prompt_logprobs is not None
    assert dec1.result.prompt_logprobs is not None
    assert dec0.result.prompt_logprobs["ids"] == [50, 100]
    assert dec1.result.prompt_logprobs["ids"] == [50, 200]
    last1 = dec1.result.prompt_logprobs["entries"][1]
    assert set(last1.keys()) == {100, 20, 200}
    assert last1[100].rank == 1 and last1[20].rank == 2 and last1[200].rank == 5
    assert last1[200].logprob == pytest.approx(-3.5)

    # Also verify fallback to bare handle key when (handle, seq_num) is absent.
    smsg_fallback = encode_step_responses(
        [rsp_seq1],
        frame_seq=2,
        prompt_token_ids_by_client={940: [1, 50]},
        first_gen_token_by_client={940: 200},
    )
    (dec_fb,) = decode_step_frame(smsg_fallback, prefer_torch=False)
    assert dec_fb.result.prompt_logprobs is not None
    assert dec_fb.result.prompt_logprobs["ids"] == [50, 200]


def test_single_sequence_multi_token_context_only_preserves_tokens_and_logprobs() -> None:
    """Single non-beam context_only result preserves multi-token output and log_probs."""
    from tensorrt_llm.executor.logprobs import Logprob

    lp0 = {10: Logprob(-0.25, rank=1), 12: Logprob(-1.5, rank=2)}
    lp1 = {11: Logprob(-0.4, rank=1), 13: Logprob(-2.1, rank=2)}
    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[10, 11],
        req_id=9501,
        opaque_state=b"nixl-multi-tok",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )

    # Case 1: explicit first_gen_log_probs with log_probs=None.
    res_explicit = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[10, 11]],
        finish_reasons=[0],
        log_probs=None,
        first_gen_log_probs=[lp0, lp1],
        replace_from=wc.NO_REPLACE_FROM,
    )
    smsg_explicit = encode_step_responses(
        [ZmqStepResponse(950, 950, result=res_explicit)], frame_seq=1
    )
    (dec_explicit,) = decode_step_frame(smsg_explicit, prefer_torch=False)
    assert dec_explicit.result is not None
    assert dec_explicit.result.output_token_ids == [[10, 11]]
    assert dec_explicit.result.log_probs is not None
    assert len(dec_explicit.result.log_probs) == 1
    assert len(dec_explicit.result.log_probs[0]) == 2
    assert dec_explicit.result.log_probs[0][0][10].logprob == pytest.approx(-0.25)
    assert dec_explicit.result.log_probs[0][0][10].rank == 1
    assert dec_explicit.result.log_probs[0][1][11].logprob == pytest.approx(-0.4)
    assert dec_explicit.result.log_probs[0][1][11].rank == 1

    # Case 2: row log_probs=[[lp0, lp1]] with first_gen_log_probs=None.
    res_from_row = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[10, 11]],
        finish_reasons=[0],
        log_probs=[[lp0, lp1]],
        first_gen_log_probs=None,
        replace_from=wc.NO_REPLACE_FROM,
    )
    smsg_from_row = encode_step_responses(
        [ZmqStepResponse(951, 951, result=res_from_row)], frame_seq=2
    )
    (dec_from_row,) = decode_step_frame(smsg_from_row, prefer_torch=False)
    assert dec_from_row.result is not None
    assert dec_from_row.result.output_token_ids == [[10, 11]]
    assert dec_from_row.result.log_probs is not None
    assert len(dec_from_row.result.log_probs) == 1
    assert len(dec_from_row.result.log_probs[0]) == 2
    assert dec_from_row.result.log_probs[0][0][10].logprob == pytest.approx(-0.25)
    assert dec_from_row.result.log_probs[0][1][11].logprob == pytest.approx(-0.4)
    assert dec_from_row.result.first_gen_log_probs is not None
    assert len(dec_from_row.result.first_gen_log_probs) == 2

    # Case 3: scalar float logprobs also preserve single-row shape [[lp0, lp1]].
    res_scalar = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[10, 11]],
        finish_reasons=[0],
        log_probs=None,
        first_gen_log_probs=[-0.25, -0.4],
        replace_from=wc.NO_REPLACE_FROM,
    )
    smsg_scalar = encode_step_responses([ZmqStepResponse(952, 952, result=res_scalar)], frame_seq=3)
    (dec_scalar,) = decode_step_frame(smsg_scalar, prefer_torch=False)
    assert dec_scalar.result is not None
    assert dec_scalar.result.output_token_ids == [[10, 11]]
    assert dec_scalar.result.log_probs == [[pytest.approx(-0.25), pytest.approx(-0.4)]]


def test_unsupported_result_reason_checks_non_empty_beams_even_when_another_beam_is_empty() -> None:
    """Multi-beam log_probs with an empty beam still validates unranked/nested sibling beams."""
    from tensorrt_llm.executor.logprobs import Logprob

    cpp = ZmqContextPhaseParams(first_gen_tokens=[11, 22, 33], req_id=9601)
    ranked_beam0 = [{11: Logprob(-0.2, rank=1), 12: Logprob(-1.0, rank=2)}]
    unranked_beam1 = [{22: Logprob(-0.5, rank=None), 23: Logprob(-1.3, rank=None)}]
    nested_beam1 = [[{22: Logprob(-0.5, rank=1)}]]

    res_unranked = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22], [33]],
        finish_reasons=[0, 0, 0],
        log_probs=[ranked_beam0, unranked_beam1, []],
        first_gen_log_probs=None,
    )
    reason_unranked = unsupported_result_reason(res_unranked)
    assert reason_unranked is not None
    assert "unranked candidate" in reason_unranked

    res_nested = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22], [33]],
        finish_reasons=[0, 0, 0],
        log_probs=[ranked_beam0, nested_beam1, []],
        first_gen_log_probs=None,
    )
    reason_nested = unsupported_result_reason(res_nested)
    assert reason_nested is not None
    assert "nested per-beam" in reason_nested

    # Valid ranked entries across non-empty beams with an empty third beam are rejected as partial.
    ranked_beam1 = [{22: Logprob(-0.5, rank=1), 23: Logprob(-1.3, rank=2)}]
    res_partial = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22], [33]],
        finish_reasons=[0, 0, 0],
        log_probs=[ranked_beam0, ranked_beam1, []],
        first_gen_log_probs=None,
    )
    reason_partial = unsupported_result_reason(res_partial)
    assert reason_partial is not None
    assert "partial per-beam log_probs" in reason_partial

    # All-populated valid ranked beams are accepted.
    ranked_beam2 = [{33: Logprob(-0.8, rank=1), 34: Logprob(-1.6, rank=2)}]
    res_valid = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22], [33]],
        finish_reasons=[0, 0, 0],
        log_probs=[ranked_beam0, ranked_beam1, ranked_beam2],
        first_gen_log_probs=None,
    )
    assert unsupported_result_reason(res_valid) is None


def test_encode_output_options_prompt_logprobs_simple_format_logprob_rank() -> None:
    """prompt_logprobs_simple_format sets independent prompt_logprob_rank=False without conflict."""
    from tensorrt_llm.executor.zmq_wire.codec import _encode_output_options, uncarried_field_reason

    sp_prompt_only = _MockSamplingParams(prompt_logprobs=0, prompt_logprobs_simple_format=True)
    pb_req = encode_generation_requests(
        [_MockGenerationRequest([1, 2], sp_prompt_only, id=970)]
    ).submit_batch.requests[0]
    assert not pb_req.output.HasField("logprob_rank")
    assert pb_req.output.HasField("prompt_logprob_rank")
    assert pb_req.output.prompt_logprob_rank is False

    # Independent prompt_logprob_rank allows simple_format on one side and top-k > 0 on the other.
    sp_gen_topk = _MockSamplingParams(
        logprobs=2,
        logprobs_simple_format=False,
        prompt_logprobs=0,
        prompt_logprobs_simple_format=True,
    )
    req_gen_topk = _MockGenerationRequest([1, 2], sp_gen_topk, id=971)
    assert uncarried_field_reason(req_gen_topk) is None
    out_gen_topk = _encode_output_options(sp_gen_topk, req_gen_topk)
    assert isinstance(out_gen_topk, pb.request_pb2.OutputOptions)
    assert not out_gen_topk.HasField("logprob_rank")
    assert out_gen_topk.HasField("prompt_logprob_rank")
    assert out_gen_topk.prompt_logprob_rank is False
    pb_gen_topk = encode_generation_requests([req_gen_topk]).submit_batch.requests[0]
    assert pb_gen_topk.output.prompt_logprob_rank is False

    sp_prompt_topk = _MockSamplingParams(
        logprobs=0,
        logprobs_simple_format=True,
        prompt_logprobs=2,
        prompt_logprobs_simple_format=False,
    )
    req_prompt_topk = _MockGenerationRequest([1, 2], sp_prompt_topk, id=973)
    assert uncarried_field_reason(req_prompt_topk) is None
    out_prompt_topk = _encode_output_options(sp_prompt_topk, req_prompt_topk)
    assert isinstance(out_prompt_topk, pb.request_pb2.OutputOptions)
    assert out_prompt_topk.HasField("logprob_rank") and out_prompt_topk.logprob_rank is False
    assert (
        out_prompt_topk.HasField("prompt_logprob_rank")
        and out_prompt_topk.prompt_logprob_rank is True
    )
    pb_prompt_topk = encode_generation_requests([req_prompt_topk]).submit_batch.requests[0]
    assert pb_prompt_topk.output.logprob_rank is False
    assert pb_prompt_topk.output.prompt_logprob_rank is True

    # Beam search with prompt_logprobs_simple_format=True works with or without gen top-k logprobs.
    sp_beam_ok = _MockSamplingParams(
        use_beam_search=True,
        best_of=2,
        prompt_logprobs=0,
        prompt_logprobs_simple_format=True,
        logprobs=None,
    )
    req_beam_ok = _MockGenerationRequest([1, 2], sp_beam_ok, id=974)
    assert uncarried_field_reason(req_beam_ok) is None
    pb_beam_ok = encode_generation_requests([req_beam_ok]).submit_batch.requests[0]
    assert not pb_beam_ok.output.HasField("logprob_rank")
    assert pb_beam_ok.output.HasField("prompt_logprob_rank")
    assert pb_beam_ok.output.prompt_logprob_rank is False

    sp_beam_mixed = _MockSamplingParams(
        use_beam_search=True,
        best_of=2,
        logprobs=2,
        logprobs_simple_format=False,
        prompt_logprobs=0,
        prompt_logprobs_simple_format=True,
    )
    req_beam_mixed = _MockGenerationRequest([1, 2], sp_beam_mixed, id=975)
    assert uncarried_field_reason(req_beam_mixed) is None
    pb_beam_mixed = encode_generation_requests([req_beam_mixed]).submit_batch.requests[0]
    assert not pb_beam_mixed.output.HasField("logprob_rank")
    assert pb_beam_mixed.output.prompt_logprob_rank is False

    # Both simple_format with top-k=0 sets both logprob_rank=False and prompt_logprob_rank=False.
    sp_both = _MockSamplingParams(
        logprobs=0,
        logprobs_simple_format=True,
        prompt_logprobs=0,
        prompt_logprobs_simple_format=True,
    )
    pb_both = encode_generation_requests(
        [_MockGenerationRequest([1, 2], sp_both, id=972)]
    ).submit_batch.requests[0]
    assert pb_both.output.HasField("logprob_rank") and pb_both.output.logprob_rank is False
    assert (
        pb_both.output.HasField("prompt_logprob_rank")
        and pb_both.output.prompt_logprob_rank is False
    )


def test_mixed_logprobs_simple_format_roundtrips_via_independent_prompt_logprob_rank() -> None:
    """Mixed logprobs_simple_format / prompt_logprobs_simple_format at top-k=0 roundtrip cleanly."""
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire.codec import uncarried_field_reason
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        worker_decode_raw_frame,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
    from tensorrt_llm.sampling_params import SamplingParams

    mixed_pairs = (
        (True, False),
        (False, True),
    )
    for idx, (lp_simple, prompt_lp_simple) in enumerate(mixed_pairs, start=980):
        mock_sp = _MockSamplingParams(
            logprobs=0,
            logprobs_simple_format=lp_simple,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=prompt_lp_simple,
        )
        mock_req = _MockGenerationRequest([1, 2], mock_sp, id=idx)
        assert uncarried_field_reason(mock_req) is None

        native_req = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(
                max_tokens=4,
                logprobs=0,
                logprobs_simple_format=lp_simple,
                prompt_logprobs=0,
                prompt_logprobs_simple_format=prompt_lp_simple,
            ),
        )
        native_req.set_id(idx)
        reset_global_wire_stats()
        key = os.urandom(32)
        q = _CapQueue(key)
        assert proxy_send_request(q, native_req, mode="strict") is True
        assert len(q.sent) == 1 and get_global_wire_stats()["pickle_fallbacks"] == 0
        (rebuilt,) = worker_decode_raw_frame(q.sent[0], key, strict=True)
        assert isinstance(rebuilt, GenerationRequest)
        assert rebuilt.sampling_params.logprobs == 0
        assert rebuilt.sampling_params.prompt_logprobs == 0
        assert rebuilt.sampling_params.logprobs_simple_format is lp_simple
        assert rebuilt.sampling_params.prompt_logprobs_simple_format is prompt_lp_simple
        reset_global_wire_stats()

    # Matching pairs (both True, both False, or single-sided) also pass proto encoding.
    valid_specs = (
        _MockSamplingParams(
            logprobs=0,
            logprobs_simple_format=True,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=True,
        ),
        _MockSamplingParams(
            logprobs=0,
            logprobs_simple_format=False,
            prompt_logprobs=0,
            prompt_logprobs_simple_format=False,
        ),
        _MockSamplingParams(logprobs=0, logprobs_simple_format=True),
        _MockSamplingParams(prompt_logprobs=0, prompt_logprobs_simple_format=True),
    )
    for idx, sp in enumerate(valid_specs, start=990):
        req = _MockGenerationRequest([1, 2], sp, id=idx)
        assert uncarried_field_reason(req) is None
        batch = encode_generation_requests([req]).submit_batch
        assert len(batch.requests) == 1


def test_local_kv_transfer_perf_metrics_roundtrip_and_parity() -> None:
    """kv_cache_transfer_local_* round-trips in strict mode with pickle-path perf parity."""
    import datetime

    from tensorrt_llm.executor.utils import _build_perf_metrics_dict
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        get_global_wire_stats,
        reset_global_wire_stats,
        reset_worker_wire_state,
        worker_publish_responses,
    )
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.metrics.enums import MetricNames, RequestEventTiming
    from tensorrt_llm.metrics.perf_utils import process_req_perf_metrics
    from tensorrt_llm.sampling_params import SamplingParams

    # 1. unsupported_result_reason returns None for nonzero and present-0 local KV transfer metrics,
    #    including across timing_metrics objects, Mapping keys, and serialized C++ LlmResults.
    for perf_obj in (
        types.SimpleNamespace(
            timing_metrics=types.SimpleNamespace(
                kv_cache_transfer_local_size=4096,
                kv_cache_transfer_local_duration=0.0,
            )
        ),
        types.SimpleNamespace(
            timing_metrics=types.SimpleNamespace(
                kv_cache_transfer_local_size=0,
                kv_cache_transfer_local_duration=0.0025,
            )
        ),
        types.SimpleNamespace(
            timing_metrics=types.SimpleNamespace(
                kv_cache_transfer_local_size=0,
                kv_cache_transfer_local_duration=0.0,
            )
        ),
        {RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE: 1024},
        {RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_DURATION: 0.01},
        {RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE: 0},
        {RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_DURATION: 0.0},
        {"kv_cache_transfer_local_size": 2048},
        {"kv_cache_transfer_local_duration": 0.02},
    ):
        assert (
            unsupported_result_reason(
                ZmqStepResult(output_token_ids=[[1]], request_perf_metrics=perf_obj)
            )
            is None
        )

    # 2. Strict worker_publish_responses -> proxy_decode_raw_frame round-trip and parity with
    #    pickle path (_build_perf_metrics_dict -> process_req_perf_metrics) for both fractional
    #    nonzero local duration and present-0 local duration / size.
    cases = (
        # (cid, local_size, local_duration_s, expect_transfer_time_present, expect_bytes_present)
        (2061, 8192, 0.0025, True, True),
        (2062, 0, 0.0, False, False),
    )

    reset_worker_wire_state()
    reset_global_wire_stats()
    try:
        for cid, local_size, local_dur, expect_time, expect_bytes in cases:
            key = os.urandom(32)
            lane = _CapQueue(key)
            worker = _fake_worker(result_queue=lane)
            native_perf = types.SimpleNamespace(
                timing_metrics=types.SimpleNamespace(
                    arrival_time=datetime.timedelta(seconds=10.0),
                    first_scheduled_time=datetime.timedelta(seconds=10.01),
                    first_token_time=datetime.timedelta(seconds=10.05),
                    last_token_time=datetime.timedelta(seconds=10.09),
                    kv_cache_transfer_start=datetime.timedelta(seconds=10.015),
                    kv_cache_transfer_end=datetime.timedelta(seconds=10.045),
                    kv_cache_size=65536,
                    kv_cache_transfer_local_size=local_size,
                    kv_cache_transfer_local_duration=local_dur,
                ),
                kv_cache_metrics=None,
                first_iter=1,
                last_iter=2,
            )
            gen_res_obj = ZmqStepResult(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[44, 45]],
                finish_reasons=[1],
                request_perf_metrics=native_perf,
            )
            published = worker_publish_responses(
                worker, [_EngineResponse(cid, cid, gen_res_obj)], mode="strict"
            )
            assert published is True
            assert len(lane.sent) == 1
            assert get_global_wire_stats()["pickle_fallbacks"] == 0

            results_map = {
                cid: types.SimpleNamespace(
                    sampling_params=SamplingParams(max_tokens=4, return_perf_metrics=True)
                )
            }
            (decoded,) = proxy_decode_raw_frame(lane.sent[0], key, results_map=results_map)
            wire_perf_dict = getattr(decoded, "request_perf_metrics", None)
            assert isinstance(wire_perf_dict, dict)
            assert wire_perf_dict[RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE] == local_size
            assert wire_perf_dict[RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_DURATION] == (
                pytest.approx(local_dur)
            )

            pickle_perf_dict = _build_perf_metrics_dict(native_perf)
            wire_metrics = process_req_perf_metrics(wire_perf_dict, output_length=2)
            pickle_metrics = process_req_perf_metrics(pickle_perf_dict, output_length=2)
            assert set(wire_metrics.keys()) == set(pickle_metrics.keys())
            for metric_key, expected_val in pickle_metrics.items():
                assert wire_metrics[metric_key] == pytest.approx(expected_val, rel=1e-6, abs=1e-6)

            if expect_time:
                assert wire_metrics[MetricNames.KV_CACHE_TRANSFER_TIME] == pytest.approx(local_dur)
            else:
                # Present-0 local duration suppresses fallback to transfer_end - transfer_start.
                assert MetricNames.KV_CACHE_TRANSFER_TIME not in wire_metrics
            if expect_bytes:
                assert wire_metrics[MetricNames.KV_CACHE_TRANSFER_BYTES] == local_size
            else:
                # Present-0 local size suppresses fallback to kv_cache_size.
                assert MetricNames.KV_CACHE_TRANSFER_BYTES not in wire_metrics
    finally:
        reset_worker_wire_state()
        reset_global_wire_stats()


def test_apply_result_handoff_prefers_ctx_engine_request_id() -> None:
    """apply_result_handoff uses ctx_engine_request_id when present, else disagg_request_id."""
    from tensorrt_llm.executor.zmq_wire.disagg_codec import apply_result_handoff

    ho_distinct = pb.disagg_pb2.KvHandoff(
        disagg_request_id=100,
        ctx_engine_request_id=42,
        first_gen_tokens=[7],
    )
    res_distinct = ZmqStepResult(output_token_ids=[[]])
    apply_result_handoff(res_distinct, wc.sign_handoff(ho_distinct), prefer_torch=False)
    assert res_distinct.context_phase_params is not None
    assert res_distinct.context_phase_params.req_id == 42

    ho_fallback = pb.disagg_pb2.KvHandoff(
        disagg_request_id=100,
        first_gen_tokens=[7],
    )
    res_fallback = ZmqStepResult(output_token_ids=[[]])
    apply_result_handoff(res_fallback, wc.sign_handoff(ho_fallback), prefer_torch=False)
    assert res_fallback.context_phase_params is not None
    assert res_fallback.context_phase_params.req_id == 100


def test_genuine_leading_nan_logprob_preserved_vs_disagg_omitted_first_token() -> None:
    """Genuine leading math.nan logprob is preserved while disagg omitted-first-token sentinel is stripped."""
    import math

    # Genuine canonical math.nan on token 0 of a normal response keeps length == len(tokens).
    res_nan = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10, 20]],
        log_probs=[[math.nan, -0.5]],
        finish_reasons=[1],
    )
    smsg_nan = encode_step_responses([ZmqStepResponse(960, 960, result=res_nan)], frame_seq=1)
    (dec_nan,) = decode_step_frame(smsg_nan, prefer_torch=False)
    assert dec_nan.result is not None
    assert dec_nan.result.log_probs is not None
    assert len(dec_nan.result.log_probs[0]) == 2
    assert isinstance(dec_nan.result.log_probs[0][0], float)
    assert math.isnan(dec_nan.result.log_probs[0][0])
    assert dec_nan.result.log_probs[0][1] == pytest.approx(-0.5)

    # Disaggregated omitted-first-token (len(lp_seq) == len(tokens) - 1) strips its dedicated sentinel.
    res_omit = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10, 20]],
        log_probs=[[-0.5]],
        finish_reasons=[1],
    )
    smsg_omit = encode_step_responses([ZmqStepResponse(961, 961, result=res_omit)], frame_seq=2)
    (dec_omit,) = decode_step_frame(smsg_omit, prefer_torch=False)
    assert dec_omit.result is not None
    assert dec_omit.result.log_probs is not None
    assert len(dec_omit.result.log_probs[0]) == 1
    assert dec_omit.result.log_probs[0][0] == pytest.approx(-0.5)


def test_additional_generation_routed_experts_uses_dedicated_wire_kind() -> None:
    """Native additional_generation_outputs['routed_experts'] uses OUTPUT_TENSOR_KIND_ROUTED_EXPERTS."""
    rexp_tensor = _i64((1, 2), [3, 7])
    other_tensor = _f32((1, 2), [0.25, 0.75])

    # Final response: routed_experts=None, routed_experts carried inside additional_generation_outputs.
    res_final = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10]],
        finish_reasons=[1],
        routed_experts=None,
        additional_generation_outputs={"routed_experts": rexp_tensor, "other": other_tensor},
    )
    smsg_final = encode_step_responses([ZmqStepResponse(962, 962, result=res_final)], frame_seq=1)
    (row_final,) = wc.decode_frame(smsg_final.frame)
    assert row_final.extra is not None
    final_tensors = list(require_row_extra(row_final).final_info.tensors)
    rexp_final_entries = [
        t for t in final_tensors if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS
    ]
    add_final_entries = [
        t for t in final_tensors if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION
    ]
    assert len(rexp_final_entries) == 1
    assert [t.name for t in add_final_entries] == ["other"]

    (dec_final,) = decode_step_frame(smsg_final, prefer_torch=False)
    assert dec_final.result is not None
    assert dec_final.result.routed_experts is not None
    assert _flat(dec_final.result.routed_experts) == [3, 7]
    assert dec_final.result.additional_generation_outputs is not None
    assert set(dec_final.result.additional_generation_outputs.keys()) == {
        "routed_experts",
        "other",
    }
    assert _flat(dec_final.result.additional_generation_outputs["routed_experts"]) == [3, 7]
    assert _flat(dec_final.result.additional_generation_outputs["other"]) == pytest.approx(
        [0.25, 0.75]
    )

    # Non-final streaming response: emits OUTPUT_TENSOR_KIND_ROUTED_EXPERTS once on RowExtra.tensors
    # and restores both res.routed_experts and res.additional_generation_outputs["routed_experts"].
    res_stream = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[10]],
        finish_reasons=[0],
        routed_experts=None,
        additional_generation_outputs={"routed_experts": rexp_tensor, "other": other_tensor},
    )
    smsg_stream = encode_step_responses([ZmqStepResponse(963, 963, result=res_stream)], frame_seq=2)
    (row_stream,) = wc.decode_frame(smsg_stream.frame)
    assert row_stream.extra is not None
    stream_tensors = list(require_row_extra(row_stream).tensors)
    rexp_stream_entries = [
        t for t in stream_tensors if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS
    ]
    add_stream_entries = [
        t
        for t in stream_tensors
        if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION
    ]
    assert len(rexp_stream_entries) == 1
    assert [t.name for t in add_stream_entries] == ["other"]

    (dec_stream,) = decode_step_frame(smsg_stream, prefer_torch=False)
    assert dec_stream.result is not None
    assert dec_stream.result.routed_experts is not None
    assert _flat(dec_stream.result.routed_experts) == [3, 7]
    assert dec_stream.result.additional_generation_outputs is not None
    assert set(dec_stream.result.additional_generation_outputs.keys()) == {
        "routed_experts",
        "other",
    }
    assert _flat(dec_stream.result.additional_generation_outputs["routed_experts"]) == [3, 7]
    assert _flat(dec_stream.result.additional_generation_outputs["other"]) == pytest.approx(
        [0.25, 0.75]
    )


def test_first_gen_logprobs_non_positional_candidate_ranks_rejected() -> None:
    """Non-positional non-target candidate ranks in first_gen_log_probs are reported unsupported."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.disagg_codec import encode_first_token_logprobs

    non_pos_lps = [{10: Logprob(-0.5, rank=2), 20: Logprob(-1.0, rank=5)}]

    with pytest.raises(DisaggNotSupportedError, match="positionally"):
        encode_first_token_logprobs(non_pos_lps, [10])

    req_non_pos = _request(
        [1, 2],
        types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=964,
            first_gen_tokens=[10],
            first_gen_log_probs=non_pos_lps,
        ),
        id=964,
    )
    req_reason = unsupported_request_reason(req_non_pos)
    assert req_reason is not None and "positionally" in req_reason
    with pytest.raises(DisaggNotSupportedError, match="positionally"):
        encode_generation_requests([req_non_pos])

    res_non_pos = _context_result(
        context_phase_params=ZmqContextPhaseParams(first_gen_tokens=[10], req_id=964),
        log_probs=None,
        first_gen_log_probs=non_pos_lps,
    )
    res_reason = unsupported_result_reason(res_non_pos)
    assert res_reason is not None and "positionally" in res_reason
    with pytest.raises(DisaggNotSupportedError, match="positionally"):
        encode_step_responses([ZmqStepResponse(965, 965, result=res_non_pos)], frame_seq=1)


def test_local_blob_store_release_continues_on_unlink_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalBlobStore.release() unlinks subsequent SHM segments if the first raises OSError."""
    store = LocalBlobStore()
    loc1 = pb.common_pb2.ShmLocation(name="/shm-first", size=64)
    loc2 = pb.common_pb2.ShmLocation(name="/shm-second", size=64)
    store.track_shm(1, 10, loc1)
    store.track_shm(1, 10, loc2)

    attempted: list[str] = []

    def _flaky_unlink(loc: object) -> None:
        name = str(getattr(loc, "name", ""))
        attempted.append(name)
        if name == "/shm-first":
            raise OSError("simulated unlink failure")

    monkeypatch.setattr(wc, "unlink_shm", _flaky_unlink)
    store.release(session_id=1, handles=(10,))
    assert attempted == ["/shm-first", "/shm-second"]


def test_non_final_ctx_usage_emits_prompt_info_without_first_row_flag() -> None:
    """Non-final generation_only row carrying ctx_usage emits PromptInfo.prefill_usage."""
    usage = {"prompt_tokens": 12, "prompt_tokens_details": {"cached_tokens": 5}}
    res = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[42]],
        finish_reasons=[0],
        row_flags=0,
        ctx_num_chunks=0,
        ctx_first_begin=-1,
        ctx_computed_tokens=0,
        ctx_usage=usage,
    )
    smsg = encode_step_responses([ZmqStepResponse(1010, 1010, result=res)], frame_seq=1)
    (row,) = wc.decode_frame(smsg.frame)
    assert row.extra is not None
    assert require_row_extra(row).HasField("prompt_info")
    assert require_row_extra(row).prompt_info.HasField("prefill_usage")
    assert require_row_extra(row).prompt_info.prefill_usage.prompt_tokens == 12
    assert require_row_extra(row).prompt_info.prefill_usage.cached_tokens == 5
    assert not require_row_extra(row).HasField("final_info")

    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec.result.ctx_usage == {
        "prompt_tokens": 12,
        "completion_tokens": 0,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 5},
    }

    # is_sequence_final=True without is_final=True emits prefill_usage only in FinalInfo.
    seq_final_res = types.SimpleNamespace(
        is_final=False,
        is_sequence_final=True,
        is_request_done=False,
        output_token_ids=[[43]],
        finish_reasons=[0],
        row_flags=wc.ROW_FLAG_FIRST_ROW,
        ctx_usage=usage,
    )
    smsg_sf = encode_step_responses(
        [types.SimpleNamespace(client_id=1011, request_id=1011, result=seq_final_res)],
        frame_seq=2,
    )
    (row_sf,) = wc.decode_frame(smsg_sf.frame)
    assert row_sf.extra is not None
    assert require_row_extra(row_sf).HasField("prompt_info")
    assert not require_row_extra(row_sf).prompt_info.HasField("prefill_usage")
    assert require_row_extra(row_sf).HasField("final_info")
    assert require_row_extra(row_sf).final_info.prefill_usage.prompt_tokens == 12
    assert require_row_extra(row_sf).final_info.prefill_usage.cached_tokens == 5


def test_decode_request_disagg_ctx_request_id_fallback_for_external_handoff() -> None:
    """External GENERATION_ONLY SignedHandoff falls back ctx_request_id to disagg_request_id."""
    from tensorrt_llm.executor.zmq_wire.disagg_codec import decode_request_disagg

    # Case 1: d.request_id unset and ctx_engine_request_id unset -> falls back to KvHandoff.disagg_request_id.
    ho_fallback = pb.disagg_pb2.KvHandoff(
        disagg_request_id=777,
        ctx_endpoint="tcp://10.0.0.1:19000",
        first_gen_tokens=[44],
    )
    req_fallback = pb.request_pb2.Request(
        handle=1,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(handoff=wc.sign_handoff(ho_fallback)),
    )
    dec_fallback = decode_request_disagg(req_fallback, prefer_torch=False)
    assert dec_fallback is not None
    assert dec_fallback["disagg_request_id"] is None
    assert dec_fallback["ctx_request_id"] == 777

    # Case 2: explicit ctx_engine_request_id takes precedence over disagg_request_id.
    ho_explicit_ctx = pb.disagg_pb2.KvHandoff(
        disagg_request_id=777,
        ctx_engine_request_id=42,
        first_gen_tokens=[44],
    )
    req_explicit_ctx = pb.request_pb2.Request(
        handle=2,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(handoff=wc.sign_handoff(ho_explicit_ctx)),
    )
    dec_explicit_ctx = decode_request_disagg(req_explicit_ctx, prefer_torch=False)
    assert dec_explicit_ctx is not None
    assert dec_explicit_ctx["disagg_request_id"] is None
    assert dec_explicit_ctx["ctx_request_id"] == 42

    # Case 3: explicit d.request_id preserves ctx_request_id=None when ctx_engine_request_id is unset.
    req_explicit_disagg = pb.request_pb2.Request(
        handle=3,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=888,
            handoff=wc.sign_handoff(ho_fallback),
        ),
    )
    dec_explicit_disagg = decode_request_disagg(req_explicit_disagg, prefer_torch=False)
    assert dec_explicit_disagg is not None
    assert dec_explicit_disagg["disagg_request_id"] == 888
    assert dec_explicit_disagg["ctx_request_id"] is None

    # Case 4: zero KvHandoff.disagg_request_id (default unset) leaves ctx_request_id as None.
    ho_zero = pb.disagg_pb2.KvHandoff(disagg_request_id=0, first_gen_tokens=[44])
    req_zero = pb.request_pb2.Request(
        handle=4,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(handoff=wc.sign_handoff(ho_zero)),
    )
    dec_zero = decode_request_disagg(req_zero, prefer_torch=False)
    assert dec_zero is not None
    assert dec_zero["disagg_request_id"] is None
    assert dec_zero["ctx_request_id"] is None


def test_suppress_ctx_chunks_cids_skips_non_final_prompt_info_but_keeps_final() -> None:
    """suppress_ctx_chunks_cids suppresses PromptInfo on non-final rows while keeping FinalInfo.ctx_chunks."""
    from tensorrt_llm.executor.zmq_wire.codec import _build_frame_rows, encode_step_responses_bytes

    non_final = ZmqStepResponse(
        client_id=1020,
        request_id=1020,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[15]],
            finish_reasons=[0],
            ctx_computed_tokens=256,
            ctx_first_begin=0,
            ctx_num_chunks=2,
        ),
    )
    final = ZmqStepResponse(
        client_id=1020,
        request_id=1020,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[16]],
            finish_reasons=[1],
            ctx_computed_tokens=256,
            ctx_first_begin=0,
            ctx_num_chunks=2,
        ),
    )

    # Without suppression, non-final row emits PromptInfo.ctx_chunks.
    (row_unsuppressed,) = _build_frame_rows([non_final])
    assert row_unsuppressed.extra is not None
    assert require_row_extra(row_unsuppressed).HasField("prompt_info")
    assert require_row_extra(row_unsuppressed).prompt_info.ctx_chunks.computed_tokens == 256

    # With suppression, non-final row omits RowExtra / PromptInfo entirely.
    (row_suppressed,) = _build_frame_rows([non_final], suppress_ctx_chunks_cids={1020})
    assert row_suppressed.extra is None

    # encode_step_responses_bytes honors suppress_ctx_chunks_cids on non-final step.
    raw_nf = encode_step_responses_bytes(
        [non_final],
        frame_seq=1,
        suppress_ctx_chunks_cids={1020},
        backend="python",
    )
    smsg_nf = pb.session_pb2.ServerMessage()
    smsg_nf.ParseFromString(raw_nf)
    (wire_row_nf,) = wc.decode_frame(smsg_nf.frame)
    assert wire_row_nf.extra is None

    # Final step still populates FinalInfo.ctx_chunks even when cid is in suppress_ctx_chunks_cids.
    raw_final = encode_step_responses_bytes(
        [final],
        frame_seq=2,
        suppress_ctx_chunks_cids={1020},
        backend="python",
    )
    smsg_final = pb.session_pb2.ServerMessage()
    smsg_final.ParseFromString(raw_final)
    (wire_row_final,) = wc.decode_frame(smsg_final.frame)
    assert wire_row_final.extra is not None
    assert require_row_extra(wire_row_final).HasField("final_info")
    assert require_row_extra(wire_row_final).final_info.HasField("ctx_chunks")
    assert require_row_extra(wire_row_final).final_info.ctx_chunks.computed_tokens == 256
    assert require_row_extra(wire_row_final).final_info.ctx_chunks.num_chunks == 2


def test_same_frame_non_final_ctx_chunks_deduplication() -> None:
    """Identical non-final ctx_chunks for the same client_id in one frame emit PromptInfo once; updates re-emit."""
    from tensorrt_llm.executor.zmq_wire.codec import _build_frame_rows

    step1 = ZmqStepResponse(
        client_id=1021,
        request_id=1021,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[21]],
            finish_reasons=[0],
            ctx_computed_tokens=256,
            ctx_first_begin=0,
            ctx_num_chunks=2,
        ),
    )
    step2_same = ZmqStepResponse(
        client_id=1021,
        request_id=1021,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[22]],
            finish_reasons=[0],
            ctx_computed_tokens=256,
            ctx_first_begin=0,
            ctx_num_chunks=2,
        ),
    )
    step2_updated = ZmqStepResponse(
        client_id=1021,
        request_id=1021,
        result=ZmqStepResult(
            is_final=False,
            is_request_done=False,
            output_token_ids=[[23]],
            finish_reasons=[0],
            ctx_computed_tokens=512,
            ctx_first_begin=0,
            ctx_num_chunks=4,
        ),
    )

    # Identical ctx chunk stats on two non-final rows in the same batch: only the first emits PromptInfo.
    row_first, row_dup = _build_frame_rows([step1, step2_same])
    assert row_first.extra is not None
    assert require_row_extra(row_first).HasField("prompt_info")
    assert require_row_extra(row_first).prompt_info.ctx_chunks.computed_tokens == 256
    assert require_row_extra(row_first).prompt_info.ctx_chunks.num_chunks == 2
    assert row_dup.extra is None

    # Updated ctx chunk stats on the second non-final row in the same batch: both emit PromptInfo.ctx_chunks.
    row_a, row_b = _build_frame_rows([step1, step2_updated])
    assert row_a.extra is not None
    assert require_row_extra(row_a).HasField("prompt_info")
    assert require_row_extra(row_a).prompt_info.ctx_chunks.computed_tokens == 256
    assert require_row_extra(row_a).prompt_info.ctx_chunks.num_chunks == 2
    assert row_b.extra is not None
    assert require_row_extra(row_b).HasField("prompt_info")
    assert require_row_extra(row_b).prompt_info.ctx_chunks.computed_tokens == 512
    assert require_row_extra(row_b).prompt_info.ctx_chunks.num_chunks == 4


def test_encode_multimodal_preserves_local_shared_tensor_handles_and_wraps_cuda_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed multimodal encoding preserves REBUILD_LOCAL tokens and wraps CUDA IPC errors."""
    import sys
    import threading

    from tensorrt_llm.executor.zmq_wire.transport import StrictProtoWireError

    # Ensure tests work both with full torch installed and in pure-Python CPU environments.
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
                raise RuntimeError("CUDA IPC handle cannot be opened in producing process")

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

    # Case 1: Structural failure (dotted key and empty nested dict) after a REBUILD_LOCAL handle
    # must fail without consuming the stashed token so a subsequent pickle fallback still succeeds.
    for req_id, bad_mm_field in ((1101, {"bad.key": 1}), (1102, {"empty_dict": {}})):
        tensor_val = _f32((2,), [1.5, 2.5])
        token = _LocalTensorStore.stash(tensor_val)
        local_handle = {
            "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL,
            "local_token": token,
            "producer_pid": os.getpid(),
        }
        mm_data: dict[str, object] = {"image": {"pixel_values": local_handle}}
        mm_data.update(bad_mm_field)
        req = _MockGenerationRequest(
            prompt_token_ids=[1, 2, 3],
            sampling_params=_MockSamplingParams(max_tokens=4),
            id=req_id,
            multimodal_params={"multimodal_data": mm_data},
        )
        with pytest.raises(TypeError):
            encode_generation_requests([req], legacy_multimodal=True)
        rebuilt = SharedTensorContainer.from_dict(local_handle).get_local_view()
        assert rebuilt is tensor_val

    # Case 2: Runtime failure after popping a REBUILD_LOCAL handle (a later request in the batch
    # fails) restores the popped token via the encode rollback journal.
    tensor_batch = _f32((2,), [3.0, 4.0])
    token_batch = _LocalTensorStore.stash(tensor_batch)
    batch_handle = {
        "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL,
        "local_token": token_batch,
        "producer_pid": os.getpid(),
    }
    req_ok = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=1103,
        multimodal_params={"multimodal_data": {"image": {"pixel_values": batch_handle}}},
    )
    req_fail = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=1104,
        multimodal_params={"multimodal_data": {"bad.key": 1}},
    )
    with pytest.raises(TypeError):
        encode_generation_requests([req_ok, req_fail], legacy_multimodal=True)
    rebuilt_batch = SharedTensorContainer.from_dict(batch_handle).get_local_view()
    assert rebuilt_batch is tensor_batch

    # Case 3: REBUILD_CUDA is rejected up front during read-only pre-validation before consuming
    # any sibling REBUILD_LOCAL or REBUILD_CPU handle, and without invoking get_local_view() on
    # the CUDA handle (which would fail with CUDA_ERROR_INVALID_CONTEXT in the exporting process).
    tensor_mid = _f32((2,), [5.0, 6.0])
    token_mid = _LocalTensorStore.stash(tensor_mid)
    mid_local_handle = {
        "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_LOCAL,
        "local_token": token_mid,
        "producer_pid": os.getpid(),
    }
    cuda_handle = {
        "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
        "tensor_size": [2],
        "storage_handle": "fake-handle",
    }

    cuda_from_dict_calls: list[dict[str, object]] = []

    def _spy_from_dict(cls: type, tensor_info: dict[str, object]) -> object:
        if tensor_info.get("method_key") == _SharedTensorRebuildMethodRegistry.REBUILD_CUDA:
            cuda_from_dict_calls.append(dict(tensor_info))
            raise AssertionError(
                "REBUILD_CUDA handle must not call SharedTensorContainer.from_dict"
            )
        return orig_from_dict(tensor_info)

    orig_from_dict = SharedTensorContainer.from_dict
    monkeypatch.setattr(
        SharedTensorContainer,
        "from_dict",
        classmethod(_spy_from_dict),
    )

    req_cuda = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=1105,
        multimodal_params={
            "multimodal_data": {
                "first_local": mid_local_handle,
                "second_cuda": cuda_handle,
            }
        },
    )
    with pytest.raises(StrictProtoWireError, match="REBUILD_CUDA"):
        encode_generation_requests([req_cuda], legacy_multimodal=True)
    assert cuda_from_dict_calls == []
    rebuilt_mid = SharedTensorContainer.from_dict(mid_local_handle).get_local_view()
    assert rebuilt_mid is tensor_mid

    # Case 4: Real CPU SharedTensorContainer (REBUILD_CPU) survives both pre-validation failure
    # (e.g., an unsupported sibling object) and post-encode
    # failure via proxy_send_request auto-mode fallback without ENOENT on later restoration.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and hasattr(SharedTensorContainer, "from_tensor"):
        from tensorrt_llm.executor.request import GenerationRequest
        from tensorrt_llm.inputs.multimodal import MultimodalParams
        from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
        from tensorrt_llm.sampling_params import SamplingParams

        # 4a. An unsupported sibling triggers TypeError without consuming the REBUILD_CPU handle.
        src_cpu = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        mm_bad = MultimodalParams(
            multimodal_data={"image": {"pixel_values": src_cpu.clone(), "bad_object": object()}}
        )
        mm_bad.to_handle("multimodal_data")
        req_bad = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=mm_bad,
        ).set_id(1106)
        q_dummy = types.SimpleNamespace(hmac_key=b"k" * 32, send_raw=lambda _raw: None)
        assert proxy_send_request(q_dummy, req_bad, mode="auto") is False
        # Worker-side pickle fallback must still restore the CPU tensor without ENOENT.
        mm_bad.to_tensor("multimodal_data")
        assert torch.equal(mm_bad.multimodal_data["image"]["pixel_values"], src_cpu)

        # 4b. Sibling REBUILD_CUDA handle triggers StrictProtoWireError before touching REBUILD_CPU.
        src_cpu2 = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        mm_mix = MultimodalParams(
            multimodal_data={
                "image": {
                    "pixel_values": src_cpu2.clone(),
                    "cuda_embed": dict(cuda_handle),
                }
            }
        )
        mm_mix.to_handle("multimodal_data")
        req_mix = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=mm_mix,
        ).set_id(1107)
        assert proxy_send_request(q_dummy, req_mix, mode="auto") is False
        assert cuda_from_dict_calls == []
        # Remove synthetic cuda_handle before calling to_tensor on the CPU handle.
        mm_mix.multimodal_data["image"].pop("cuda_embed")
        mm_mix.to_tensor("multimodal_data")
        assert torch.equal(mm_mix.multimodal_data["image"]["pixel_values"], src_cpu2)

        # 4c. A legacy encode materializes REBUILD_CPU. Rolling back through proxy_send_request
        # when request_sender declines the frame re-exports the tensor back to a usable handle.
        class _DecliningSender:
            def __init__(self) -> None:
                self.received: list[object] = []

            def send(self, frame: object, **_kwargs: object) -> bool:
                self.received.append(frame)
                return False

        src_cpu3 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        mm_closed = MultimodalParams(multimodal_data={"image": {"pixel_values": src_cpu3.clone()}})
        mm_closed.to_handle("multimodal_data")
        req_closed = GenerationRequest(
            [1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            multimodal_params=mm_closed,
        ).set_id(1108)
        declining_sender = _DecliningSender()
        assert (
            proxy_send_request(
                q_dummy,
                req_closed,
                mode="auto",
                request_sender=declining_sender,
                peer_protocol_minor=2,
            )
            is False
        )
        assert len(declining_sender.received) == 1
        mm_closed.to_tensor("multimodal_data")
        assert torch.equal(mm_closed.multimodal_data["image"]["pixel_values"], src_cpu3)


def test_signed_handoff_mac_or_key_id_rejected_by_unsupported_reason() -> None:
    """SignedHandoff with non-empty mac or key_id is rejected while unsigned handoff is accepted."""
    handoff = pb.disagg_pb2.KvHandoff(disagg_request_id=42, first_gen_tokens=[10])
    unsigned = wc.sign_handoff(handoff)
    with_mac = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=unsigned.handoff_bytes,
        mac=b"\x01\x02\x03\x04",
    )
    with_key_id = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=unsigned.handoff_bytes,
        key_id="k-primary",
    )

    def _gen_req(signed: pb.disagg_pb2.SignedHandoff) -> _MockGenerationRequest:
        dp = types.SimpleNamespace(
            request_type="generation_only",
            signed_handoff=signed,
        )
        return _request([1, 2, 3], disaggregated_params=dp, id=1110)

    assert unsupported_request_reason(_gen_req(unsigned)) is None
    mac_req_reason = unsupported_request_reason(_gen_req(with_mac))
    assert mac_req_reason is not None and "NONE" in mac_req_reason
    key_req_reason = unsupported_request_reason(_gen_req(with_key_id))
    assert key_req_reason is not None and "NONE" in key_req_reason
    with pytest.raises(DisaggNotSupportedError):
        encode_generation_requests([_gen_req(with_mac)])

    res_unsigned = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10]],
        finish_reasons=[0],
        signed_handoff=unsigned,
    )
    res_mac = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10]],
        finish_reasons=[0],
        signed_handoff=with_mac,
    )
    res_key = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10]],
        finish_reasons=[0],
        signed_handoff=with_key_id,
    )
    assert unsupported_result_reason(res_unsigned) is None
    mac_res_reason = unsupported_result_reason(res_mac)
    assert mac_res_reason is not None and "NONE" in mac_res_reason
    key_res_reason = unsupported_result_reason(res_key)
    assert key_res_reason is not None and "NONE" in key_res_reason
    with pytest.raises(DisaggNotSupportedError):
        encode_step_responses([ZmqStepResponse(1111, 1111, result=res_mac)], frame_seq=1)


def test_decode_prompt_logprobs_rejects_nested_indirection() -> None:
    """decode_prompt_logprobs raises ValueError on self-referential blob or nested shm payloads."""
    from tensorrt_llm.executor.zmq_wire.codec import decode_prompt_logprobs

    # Self-referential / nested blob indirection.
    store = LocalBlobStore()
    inner_blob_msg = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        blob=pb.common_pb2.BlobLocation(blob_id=1, size=1),
    )
    outer_loc = store.put_blob(inner_blob_msg.SerializeToString(), session_id=7, handle=1)
    outer_blob_msg = pb.output_pb2.PromptLogprobs(start=0, count=1, blob=outer_loc)
    with pytest.raises(ValueError, match="Nested PromptLogprobs.blob indirection"):
        decode_prompt_logprobs(outer_blob_msg, blob_store=store, session_id=7)

    # Nested shm indirection (outer shm payload points to another shm payload).
    nested_shm_inner = pb.output_pb2.PromptLogprobs(
        start=0,
        count=1,
        shm=pb.common_pb2.ShmLocation(name="/nonexistent-nested-shm", size=8),
    )
    outer_shm_loc = wc.write_shm_bytes(nested_shm_inner.SerializeToString())
    outer_shm_msg = pb.output_pb2.PromptLogprobs(start=0, count=1, shm=outer_shm_loc)
    try:
        with pytest.raises(ValueError, match="Nested PromptLogprobs.shm indirection"):
            decode_prompt_logprobs(outer_shm_msg, unlink_shm=True)
    finally:
        try:
            wc.unlink_shm(outer_shm_loc)
        except (OSError, ValueError):
            pass

    # Malformed protobuf bytes inside an indirect blob raise ValueError (not DecodeError).
    bad_loc = store.put_blob(
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff", session_id=7, handle=2
    )
    bad_blob_msg = pb.output_pb2.PromptLogprobs(start=0, count=1, blob=bad_loc)
    with pytest.raises(ValueError, match="Malformed indirect PromptLogprobs.blob"):
        decode_prompt_logprobs(bad_blob_msg, blob_store=store, session_id=7)


def test_encode_tensor_ref_skips_cuda_ipc_and_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """encode_tensor_ref ignores TENSOR_DELIVERY_CUDA_IPC so decode_tensor_ref roundtrips cleanly."""
    from tensorrt_llm.executor.zmq_wire.codec import decode_tensor_ref, encode_tensor_ref

    def _forbid_cuda_ipc(_tensor: object) -> None:
        raise AssertionError("make_cuda_ipc_ref should not be called by encode_tensor_ref")

    monkeypatch.setattr(wc, "make_cuda_ipc_ref", _forbid_cuda_ipc)

    store = LocalBlobStore()
    raw = _f32((2, 2), [1.0, 2.5, -3.0, 4.25])

    ref_inline = encode_tensor_ref(
        raw,
        delivery_pref=(
            pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
        ),
        blob_store=store,
        session_id=1,
        handle=10,
    )
    assert ref_inline.WhichOneof("location") == "inline_bytes"
    decoded_inline = decode_tensor_ref(
        ref_inline, blob_store=store, session_id=1, prefer_torch=False
    )
    assert _flat(decoded_inline) == pytest.approx([1.0, 2.5, -3.0, 4.25])

    ref_shm = encode_tensor_ref(
        raw,
        delivery_pref=(
            pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
            pb.common_pb2.TENSOR_DELIVERY_SHM,
        ),
        blob_store=store,
        session_id=1,
        handle=11,
    )
    assert ref_shm.WhichOneof("location") == "shm"
    decoded_shm = decode_tensor_ref(
        ref_shm, blob_store=store, session_id=1, unlink_shm=True, prefer_torch=False
    )
    assert _flat(decoded_shm) == pytest.approx([1.0, 2.5, -3.0, 4.25])


def test_raw_bytes_to_tensor_missing_torch_dtype_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """raw_bytes_to_tensor raises ValueError when the installed torch module lacks the dtype."""
    import sys

    fake_torch = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(
        ValueError, match="Installed PyTorch does not support dtype 'float8_e4m3fn'"
    ):
        wc.raw_bytes_to_tensor(
            pb.common_pb2.DTYPE_FP8_E4M3,
            [2],
            b"\x01\x02",
            prefer_torch=True,
        )


def test_tensor_to_raw_view_big_endian_multibyte_raises_not_implemented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tensor_to_raw_view rejects multi-byte dtypes on big-endian hosts instead of emitting wrong bytes."""

    class _FakeF32Tensor:
        dtype = "float32"
        shape = (2,)

    monkeypatch.setattr(wc, "_IS_LITTLE_ENDIAN", False)
    with pytest.raises(NotImplementedError, match="little-endian host"):
        wc.tensor_to_raw_view(_FakeF32Tensor())


def test_routed_experts_not_encoded_twice_when_also_in_additional_generation_outputs() -> None:
    """When routed_experts is on both res.routed_experts and additional_generation_outputs, emit once."""
    routed = _i64((2, 2), [0, 3, -1, 1])
    other_add = _f32((2,), [0.25, 0.75])
    res = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[42]],
        finish_reasons=[1],
        routed_experts=routed,
        additional_generation_outputs={"routed_experts": routed, "custom_head": other_add},
    )

    smsg = encode_step_responses([ZmqStepResponse(801, 801, result=res)], frame_seq=1)
    row_extras = smsg.frame.extras
    assert len(row_extras) == 1
    final_tensors = list(row_extras[0].final_info.tensors)
    routed_entries = [
        t for t in final_tensors if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS
    ]
    add_gen_entries = [
        t for t in final_tensors if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION
    ]
    assert len(routed_entries) == 1
    assert [t.name for t in add_gen_entries] == ["custom_head"]

    (decoded,) = decode_step_frame(smsg, prefer_torch=False)
    assert _flat(decoded.result.routed_experts) == [0, 3, -1, 1]
    assert decoded.result.additional_generation_outputs is not None
    assert set(decoded.result.additional_generation_outputs.keys()) == {
        "routed_experts",
        "custom_head",
    }
    assert _flat(decoded.result.additional_generation_outputs["routed_experts"]) == [0, 3, -1, 1]
    assert _flat(decoded.result.additional_generation_outputs["custom_head"]) == pytest.approx(
        [0.25, 0.75]
    )


def test_encode_kv_params_tolerates_missing_action_keys_and_rejects_non_mapping() -> None:
    """_encode_kv_params defaults omitted KvHintAction string fields and rejects non-mapping actions."""
    req_partial = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=901,
        kv_hints={
            "protocol_version": "0.1",
            "actions": [
                {"payload": {"block_hashes": [7]}},
                {"action_id": "a1", "action_type": "pin", "action_version": "1"},
            ],
        },
    )
    batch = encode_generation_requests([req_partial])
    actions = batch.submit_batch.requests[0].kv.hints.actions
    assert len(actions) == 2
    assert actions[0].action_id == ""
    assert actions[0].action_type == ""
    assert actions[0].action_version == ""
    assert actions[0].payload == b'{"block_hashes":[7]}'
    assert actions[1].action_id == "a1"
    assert actions[1].action_type == "pin"
    assert actions[1].action_version == "1"

    req_bad = _MockGenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(max_tokens=4),
        id=902,
        kv_hints={"protocol_version": "0.1", "actions": ["not-a-mapping"]},
    )
    with pytest.raises(TypeError, match="Expected mapping for kv_hints action"):
        encode_generation_requests([req_bad])


def test_single_token_disagg_generation_only_preserves_empty_logprobs() -> None:
    """Single-token generation_only response with log_probs=[[]] roundtrips as [[]] (not None)."""
    import math

    res = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[42]],
        log_probs=[[]],
        finish_reasons=[1],
    )
    smsg = encode_step_responses([ZmqStepResponse(1030, 1030, result=res)], frame_seq=1)
    # Verify Python wire_codec sets ROW_FLAG_HAS_LOGPROBS | ROW_FLAG_OMIT_FIRST_LOGPROB on the
    # single-token row while a sibling row with log_probs=None leaves ROW_FLAG_HAS_LOGPROBS unset.
    (wire_row,) = wc.decode_frame(smsg.frame, backend="python")
    assert wire_row.lp_sampled is not None
    assert len(wire_row.lp_sampled) == 1
    assert math.isnan(wire_row.lp_sampled[0])
    assert (wire_row.row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
    assert (wire_row.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0

    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec.result is not None
    assert dec.result.output_token_ids == [[42]]
    assert dec.result.log_probs == [[]]

    # Mixed batch: a sibling row without log_probs (padded with NaN, HAS_LOGPROBS unset) decodes None.
    res_no_lp = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[43]],
        log_probs=None,
        finish_reasons=[1],
    )
    smsg_mixed = encode_step_responses(
        [
            ZmqStepResponse(1031, 1031, result=res),
            ZmqStepResponse(1032, 1032, result=res_no_lp),
        ],
        frame_seq=2,
    )
    row_sent, row_pad = wc.decode_frame(smsg_mixed.frame, backend="python")
    assert row_sent.lp_sampled is not None
    assert (row_sent.row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
    assert (row_sent.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0
    assert row_pad.lp_sampled is None
    assert (row_pad.row_flags & wc.ROW_FLAG_HAS_LOGPROBS) == 0
    dec_sent, dec_pad = decode_step_frame(smsg_mixed, prefer_torch=False)
    assert dec_sent.result is not None and dec_sent.result.log_probs == [[]]
    assert dec_pad.result is not None and dec_pad.result.log_probs is None


def test_multi_beam_context_only_partial_vs_all_empty_logprobs() -> None:
    """Partial multi-beam context_only log_probs are rejected; all-empty beams encode cleanly."""
    from tensorrt_llm.executor.logprobs import Logprob

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[11, 22],
        req_id=10401,
        opaque_state=b"nixl-beam-partial",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    lp0_a = {11: Logprob(-0.2, rank=1)}
    lp0_b = {22: Logprob(-0.9, rank=1)}

    # Partial multi-beam log_probs (beam 0 populated with 2 entries, beam 1 empty) must be
    # rejected rather than falling back to row 0 and copying lp0_b into beam 1.
    res_partial = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[0, 0],
        log_probs=[[lp0_a, lp0_b], []],
        first_gen_log_probs=None,
        replace_from=0,
    )
    reason = unsupported_result_reason(res_partial)
    assert reason is not None
    assert "partial per-beam log_probs" in reason
    with pytest.raises(DisaggNotSupportedError, match="partial per-beam log_probs"):
        encode_step_responses([ZmqStepResponse(1040, 1040, result=res_partial)], frame_seq=1)

    # All-empty multi-beam log_probs=[[], []] encodes cleanly with no first_gen_log_probs.
    res_all_empty = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[0, 0],
        log_probs=[[], []],
        first_gen_log_probs=None,
        replace_from=0,
    )
    assert unsupported_result_reason(res_all_empty) is None
    smsg_empty = encode_step_responses(
        [ZmqStepResponse(1041, 1041, result=res_all_empty)], frame_seq=2
    )
    dec_rows = decode_step_frame(smsg_empty, prefer_torch=False)
    assert len(dec_rows) == 2
    assert dec_rows[0].result is not None
    assert dec_rows[1].result is not None
    assert dec_rows[0].result.first_gen_log_probs is None
    assert dec_rows[0].result.log_probs is None
    assert dec_rows[1].result.log_probs is None
    assert dec_rows[0].result.output_token_ids == [[11]]
    assert dec_rows[1].result.output_token_ids == [[22]]


def test_disagg_omitted_first_lp_flag_stripped_when_remaining_logprob_is_nan() -> None:
    """Disaggregated generation_only with log_probs=[[nan]] strips slot 0 via ROW_FLAG_OMIT_FIRST_LOGPROB."""
    import math

    res = ZmqStepResult(
        is_final=True,
        is_request_done=True,
        output_token_ids=[[10, 20]],
        log_probs=[[float("nan")]],
        finish_reasons=[1],
    )
    smsg = encode_step_responses([ZmqStepResponse(1050, 1050, result=res)], frame_seq=1)
    (wire_row,) = wc.decode_frame(smsg.frame, backend="python")
    assert wire_row.lp_sampled is not None
    assert len(wire_row.lp_sampled) == 2
    assert (wire_row.row_flags & wc.ROW_FLAG_HAS_LOGPROBS) != 0
    assert (wire_row.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB) != 0
    assert math.isnan(wire_row.lp_sampled[0])
    assert math.isnan(wire_row.lp_sampled[1])

    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec.result is not None
    assert dec.result.output_token_ids == [[10, 20]]
    assert dec.result.log_probs is not None
    assert len(dec.result.log_probs) == 1
    assert len(dec.result.log_probs[0]) == 1
    assert isinstance(dec.result.log_probs[0][0], float)
    assert math.isnan(dec.result.log_probs[0][0])


def test_context_only_handoff_first_gen_logits_populated_in_handle_response() -> None:
    """context_only RowExtra.handoff first_gen_logits is adopted by GenerationResultBase._handle_response."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[44],
        req_id=10501,
        opaque_state=b"nixl-logits-state",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    first_logits = _f32((1, 4), [0.25, -0.5, 1.25, 2.0])
    ctx_res = _context_result(
        context_phase_params=cpp,
        log_probs=None,
        first_gen_log_probs=None,
        first_gen_logits=[first_logits],
        generation_logits=None,
        remote_tail_start=None,
        mrope_position_ids=None,
        mrope_position_deltas=None,
        ctx_usage=None,
    )
    smsg = encode_step_responses([ZmqStepResponse(1051, 1051, result=ctx_res)], frame_seq=1)
    (wire_row,) = wc.decode_frame(smsg.frame)
    assert wire_row.extra is not None
    assert require_row_extra(wire_row).HasField("handoff")
    assert not any(
        t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS
        for t in require_row_extra(wire_row).final_info.tensors
    )

    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec.result is not None
    assert dec.result.generation_logits is None
    assert dec.result.first_gen_logits is not None
    assert len(dec.result.first_gen_logits) == 1

    gen_res = GenerationResultBase(1051, SamplingParams(max_tokens=1))
    gen_res._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=10501
    )
    gen_res._handle_response(dec)
    dp = gen_res.disaggregated_params
    assert dp is not None
    assert dp.first_gen_logits is not None
    assert len(dp.first_gen_logits) == 1
    assert _flat(dp.first_gen_logits[0]) == pytest.approx([0.25, -0.5, 1.25, 2.0])


def test_context_result_takes_prompt_embeds_identity_from_the_request() -> None:
    """A context-only result decoded from a frame gets its prompt_embeds identity client-side."""
    import torch

    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.sampling_params import SamplingParams

    _, embeds = build_prompt_embeds([1, 0, 2], torch.ones(1, 4), [False, True, False])
    identity = embeds.identity_only()
    smsg = encode_step_responses(
        [ZmqStepResponse(1061, 1061, result=_context_result())], frame_seq=1
    )
    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    request = GenerationRequest([1, 0, 2], SamplingParams(max_tokens=1), prompt_embeds=identity)
    request.set_id(1061)
    gen_res = GenerationResult(
        request, disaggregated_params=DisaggregatedParams(request_type="context_only")
    )
    gen_res._handle_response(dec)
    assert gen_res.disaggregated_params.prompt_embeds is identity


def test_unranked_single_entry_logprob_dict_preserves_none_rank() -> None:
    """Single-entry {tok: Logprob(lp, rank=None)} preserves rank=None in step and prompt codecs."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire import decode_prompt_logprobs, encode_prompt_logprobs

    unranked_entry = {42: Logprob(-0.5, rank=None)}

    # Step response path: encode_step_responses -> decode_step_frame.
    res = ZmqStepResult(
        is_final=False,
        is_request_done=False,
        output_token_ids=[[42]],
        finish_reasons=[0],
        log_probs=[[unranked_entry]],
    )
    smsg = encode_step_responses([ZmqStepResponse(1061, 1061, result=res)], frame_seq=1)
    (dec,) = decode_step_frame(smsg, prefer_torch=False)
    assert dec.result is not None
    assert dec.result.log_probs is not None
    decoded_step_entry = dec.result.log_probs[0][0]
    assert isinstance(decoded_step_entry, dict)
    assert set(decoded_step_entry.keys()) == {42}
    assert decoded_step_entry[42].logprob == pytest.approx(-0.5)
    assert decoded_step_entry[42].rank is None

    # Prompt logprobs path: encode_prompt_logprobs -> decode_prompt_logprobs.
    enc_plp = encode_prompt_logprobs([unranked_entry], [42])
    dec_plp = decode_prompt_logprobs(enc_plp)
    decoded_prompt_entry = dec_plp["entries"][0]
    assert isinstance(decoded_prompt_entry, dict)
    assert set(decoded_prompt_entry.keys()) == {42}
    assert decoded_prompt_entry[42].logprob == pytest.approx(-0.5)
    assert decoded_prompt_entry[42].rank is None


def test_unsupported_result_reason_allow_non_final_serialized_cpp() -> None:
    """Non-final serialized LlmResult handoff inspection is gated by allow_non_final_serialized_cpp."""
    from tensorrt_llm.executor.logprobs import Logprob

    class _SerializedNonFinalResultStub:
        py_result_properties = frozenset(
            (
                "log_probs",
                "first_gen_log_probs",
                "mm_embedding_handles",
                "mrope_position_ids_handle",
                "mrope_position_deltas_handle",
            )
        )

        def __init__(self, cpp: object, first_gen_log_probs: object) -> None:
            self._result: object = b"serialized-cpp-result"
            self._py_result = types.SimpleNamespace(
                log_probs=None,
                first_gen_log_probs=first_gen_log_probs,
                mm_embedding_handles=None,
                mrope_position_ids_handle=None,
                mrope_position_deltas_handle=None,
            )
            self.is_final = False
            self._cpp = cpp
            self.get_result_calls = 0

        def __getattr__(self, item: str) -> object:
            if item in self.py_result_properties:
                return getattr(self._py_result, item)
            return getattr(self._result, item)

        def get_result(self) -> object:
            self.get_result_calls += 1
            return types.SimpleNamespace(
                context_phase_params=self._cpp,
                output_token_ids=[[44]],
                finish_reasons=[0],
            )

    cpp = ZmqContextPhaseParams(first_gen_tokens=[44], req_id=1062)
    unranked_first_gen_lps = [{44: Logprob(-0.7, rank=None), 45: Logprob(-1.2, rank=None)}]
    stub = _SerializedNonFinalResultStub(cpp=cpp, first_gen_log_probs=unranked_first_gen_lps)

    assert unsupported_result_reason(stub, allow_non_final_serialized_cpp=False) is None
    assert stub.get_result_calls == 0
    assert isinstance(stub._result, bytes)

    reason = unsupported_result_reason(stub, allow_non_final_serialized_cpp=True)
    assert reason is not None and "unranked candidate" in reason
    assert stub.get_result_calls == 1
    assert isinstance(stub._result, bytes)


def test_handle_response_empty_first_gen_logits_falls_back_to_output_generation_logits() -> None:
    """Empty response_result.first_gen_logits list falls back to output.generation_logits."""
    import torch

    from tensorrt_llm.bindings import executor as tllm_exec
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.sampling_params import SamplingParams

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[44],
        req_id=1063,
        opaque_state=b"nixl-empty-logits-fallback",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    gen_logits = torch.tensor([[[0.5, -1.0, 2.5, 3.0]]], dtype=torch.float32)
    ctx_res = _context_result(
        context_phase_params=cpp,
        finish_reasons=[tllm_exec.FinishReason.NOT_FINISHED],
        log_probs=None,
        first_gen_log_probs=None,
        first_gen_logits=[],
        generation_logits=gen_logits,
        remote_tail_start=None,
        mrope_position_ids=None,
        mrope_position_deltas=None,
        ctx_usage=None,
    )
    rsp = ZmqStepResponse(1063, 1063, result=ctx_res)

    gen_res = GenerationResultBase(1063, SamplingParams(max_tokens=1))
    gen_res._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=1063
    )
    gen_res._handle_response(rsp)

    dp = gen_res.disaggregated_params
    assert dp is not None
    assert dp.first_gen_logits is not None
    assert len(dp.first_gen_logits) == 1
    assert dp.first_gen_logits[0].flatten().tolist() == pytest.approx([0.5, -1.0, 2.5, 3.0])


def test_encode_kv_params_rejects_invalid_transfer_mode_and_multimodal_length_mismatch() -> None:
    """_encode_kv_params rejects unknown int/bool transfer_mode and _encode_multimodal checks lengths."""
    from tensorrt_llm.executor.zmq_wire.codec import _encode_kv_params, _encode_multimodal

    for bad_mode in (99, -1, True):
        req = types.SimpleNamespace(
            cache_salt=None,
            kv_cache_retention_config=types.SimpleNamespace(
                token_range_retention_configs=[],
                decode_retention_priority=35,
                decode_duration_ms=None,
                transfer_mode=bad_mode,
                directory=None,
            ),
            kv_hints=None,
        )
        with pytest.raises(ValueError, match="Unsupported KvCacheTransferMode"):
            _encode_kv_params(req)

    # Enum-like wrapper whose .value is an invalid integer is also rejected.
    bad_enum_req = types.SimpleNamespace(
        cache_salt=None,
        kv_cache_retention_config=types.SimpleNamespace(
            token_range_retention_configs=[],
            decode_retention_priority=35,
            decode_duration_ms=None,
            transfer_mode=types.SimpleNamespace(value=99),
            directory=None,
        ),
        kv_hints=None,
    )
    with pytest.raises(ValueError, match="Unsupported KvCacheTransferMode"):
        _encode_kv_params(bad_enum_req)

    # Valid integer transfer_mode values continue to encode cleanly.
    valid_req = types.SimpleNamespace(
        cache_salt=None,
        kv_cache_retention_config=types.SimpleNamespace(
            token_range_retention_configs=[],
            decode_retention_priority=35,
            decode_duration_ms=None,
            transfer_mode=int(pb.request_pb2.KV_TRANSFER_MODE_GDS),
            directory=None,
        ),
        kv_hints=None,
    )
    kv_msg = _encode_kv_params(valid_req)
    assert kv_msg is not None
    assert kv_msg.retention.transfer_mode == pb.request_pb2.KV_TRANSFER_MODE_GDS

    # Mismatched multimodal item metadata lengths raise ValueError instead of IndexError.
    mm_bad_pos = types.SimpleNamespace(
        multimodal_input=types.SimpleNamespace(
            multimodal_hashes=[b"\x01" * 8, b"\x02" * 8],
            multimodal_positions=[0],
            multimodal_lengths=[4, 4],
        ),
        multimodal_data=None,
    )
    with pytest.raises(ValueError, match="Mismatched multimodal item metadata lengths"):
        _encode_multimodal(
            mm_bad_pos,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            max_inline_bytes=256 * 1024,
            blob_store=None,
            session_id=0,
            handle=1064,
        )

    mm_bad_len = types.SimpleNamespace(
        multimodal_input=types.SimpleNamespace(
            multimodal_hashes=[b"\x01" * 8],
            multimodal_positions=[0],
            multimodal_lengths=[4, 8],
        ),
        multimodal_data=None,
    )
    with pytest.raises(ValueError, match="Mismatched multimodal item metadata lengths"):
        _encode_multimodal(
            mm_bad_len,
            delivery_pref=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            max_inline_bytes=256 * 1024,
            blob_store=None,
            session_id=0,
            handle=1065,
        )


def test_disagg_handoff_beam_width_3_num_return_beams_2_preserves_both_beam_scores() -> None:
    """beam_width=3, num_return_beams=2 keeps scores for both returned beams in RowExtra.handoff."""
    from tensorrt_llm.executor.logprobs import Logprob

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[101, 202, 303],
        req_id=10801,
        opaque_state=b"nixl-beam3-ret2",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    lp_b0 = {101: Logprob(-0.15, rank=1), 900: Logprob(-1.2, rank=2)}
    lp_b1 = {202: Logprob(-0.45, rank=1), 901: Logprob(-1.8, rank=2)}

    # Engine emits 2 returned beam logprob entries on row 0 while context_phase_params holds all 3
    # beam first_gen_tokens (beam_width=3, num_return_beams=2).
    res = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[101], [202]],
        finish_reasons=[0, 0],
        log_probs=[[lp_b0, lp_b1]],
        first_gen_log_probs=None,
        replace_from=0,
    )
    assert unsupported_result_reason(res) is None
    smsg = encode_step_responses([ZmqStepResponse(1080, 1080, result=res)], frame_seq=1)
    dec_rows = decode_step_frame(smsg, prefer_torch=False)
    assert len(dec_rows) == 2
    fg_lps = dec_rows[0].result.first_gen_log_probs
    assert fg_lps is not None
    assert len(fg_lps) == 2
    assert 101 in fg_lps[0] and fg_lps[0][101].logprob == pytest.approx(-0.15)
    assert 900 in fg_lps[0] and fg_lps[0][900].logprob == pytest.approx(-1.2)
    assert 202 in fg_lps[1] and fg_lps[1][202].logprob == pytest.approx(-0.45)
    assert 901 in fg_lps[1] and fg_lps[1][901].logprob == pytest.approx(-1.8)


def test_decode_first_token_logprobs_out_of_topk_sampled_token_is_first_key() -> None:
    """decode_first_token_logprobs places an out-of-top-k sampled token as the first dict key."""
    from tensorrt_llm.executor.logprobs import Logprob
    from tensorrt_llm.executor.zmq_wire.disagg_codec import (
        decode_first_token_logprobs,
        encode_first_token_logprobs,
    )

    # Sampled token 500 is outside top-2 candidates (10, 20); rank=7.
    entry = {
        10: Logprob(-0.2, rank=1),
        20: Logprob(-0.6, rank=2),
        500: Logprob(-3.5, rank=7),
    }
    encoded = encode_first_token_logprobs([entry], [500])
    decoded = decode_first_token_logprobs(encoded)
    assert len(decoded) == 1
    d = decoded[0]
    assert isinstance(d, dict)
    keys = list(d.keys())
    assert keys[0] == 500
    assert set(keys) == {500, 10, 20}
    assert d[500].logprob == pytest.approx(-3.5) and d[500].rank == 7
    assert d[10].logprob == pytest.approx(-0.2) and d[10].rank == 1
    assert d[20].logprob == pytest.approx(-0.6) and d[20].rank == 2


def test_length_finished_multibeam_context_preserves_first_gen_logprobs_without_synthesizing_logprobs() -> (
    None
):
    """LENGTH-finished multi-beam context result keeps first_gen_log_probs and leaves log_probs None."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.zmq_wire import ChannelTag, ZmqFinishReason, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.result import GenerationResultBase
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[11, 22],
        req_id=31001,
        opaque_state=b"nixl-length-beam",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    first_lps = [
        {11: ZmqLogprob(-0.2, 1), 12: ZmqLogprob(-1.1, 2)},
        {22: ZmqLogprob(-0.5, 1), 23: ZmqLogprob(-1.4, 2)},
    ]
    res = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[11], [22]],
        finish_reasons=[ZmqFinishReason.LENGTH, ZmqFinishReason.LENGTH],
        log_probs=None,
        first_gen_log_probs=first_lps,
        replace_from=0,
        remote_tail_start=None,
    )
    smsg = encode_step_responses([ZmqStepResponse(1120, 1120, result=res)], frame_seq=1)
    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)
    sp = SamplingParams(max_tokens=1, use_beam_search=True, n=2, best_of=2, logprobs=None)
    results_map = {1120: types.SimpleNamespace(sampling_params=sp)}
    (decoded,) = proxy_decode_raw_frame(raw, key, results_map=results_map)
    result = require_step_result(decoded)
    assert result.output_token_ids == [[11], [22]]
    assert result.log_probs is None
    assert result.first_gen_log_probs is not None
    assert len(result.first_gen_log_probs) == 2
    assert result.first_gen_log_probs[0][11].logprob == pytest.approx(-0.2)
    assert result.first_gen_log_probs[1][22].logprob == pytest.approx(-0.5)

    # Feeding into GenerationResultBase._handle_response must not raise IndexError.
    gen_res = GenerationResultBase(1120, sp)
    gen_res._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=31001
    )
    gen_res._handle_response(decoded)
    assert [out.token_ids for out in gen_res._outputs] == [[11], [22]]
    assert [out.logprobs for out in gen_res._outputs] == [[], []]
    assert gen_res.disaggregated_params is not None
    assert gen_res.disaggregated_params.first_gen_log_probs is not None
    assert len(gen_res.disaggregated_params.first_gen_log_probs) == 2


def test_single_row_context_done_beam_slices_tokens_and_gates_logprobs_on_sampling_params() -> None:
    """Single-row CONTEXT_DONE beam result slices to sp.n and drops log_probs when sp.logprobs is None."""
    from tensorrt_llm.executor.zmq_wire import ChannelTag, pack_raw_frame
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    cpp = ZmqContextPhaseParams(
        first_gen_tokens=[101, 102, 103, 104],
        req_id=31002,
        opaque_state=b"nixl-single-row-beam",
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://10.0.0.1:19000",
    )
    first_lps = [
        {101: ZmqLogprob(-0.1, 1)},
        {102: ZmqLogprob(-0.2, 1)},
        {103: ZmqLogprob(-0.3, 1)},
        {104: ZmqLogprob(-0.4, 1)},
    ]
    # Single-row CONTEXT_DONE without replace_from: row 0 carries handoff with all 4
    # first_gen_tokens and 4 first_gen_log_probs.
    res = _context_result(
        context_phase_params=cpp,
        output_token_ids=[[101]],
        finish_reasons=[0],
        log_probs=None,
        first_gen_log_probs=first_lps,
        replace_from=wc.NO_REPLACE_FROM,
    )
    smsg = encode_step_responses([ZmqStepResponse(1121, 1121, result=res)], frame_seq=1)
    key = os.urandom(32)
    raw = pack_raw_frame(ChannelTag.SERVER_MESSAGE, 0, smsg.SerializeToString(), key)

    # 1. sp.logprobs=None: slices output_token_ids to [[101]] and drops synthesized log_probs.
    sp_no_lp = SamplingParams(max_tokens=4, use_beam_search=True, n=1, best_of=4, logprobs=None)
    (dec_no_lp,) = proxy_decode_raw_frame(
        raw, key, results_map={1121: types.SimpleNamespace(sampling_params=sp_no_lp)}
    )
    no_lp_result = require_step_result(dec_no_lp)
    assert no_lp_result.output_token_ids == [[101]]
    assert no_lp_result.log_probs is None
    assert no_lp_result.first_gen_log_probs is not None
    assert len(no_lp_result.first_gen_log_probs) == 4

    # 2. sp.logprobs=1: slices both output_token_ids to [[101]] and log_probs to [[lp0]].
    sp_with_lp = SamplingParams(max_tokens=4, use_beam_search=True, n=1, best_of=4, logprobs=1)
    (dec_with_lp,) = proxy_decode_raw_frame(
        raw, key, results_map={1121: types.SimpleNamespace(sampling_params=sp_with_lp)}
    )
    with_lp_result = require_step_result(dec_with_lp)
    assert with_lp_result.output_token_ids == [[101]]
    assert with_lp_result.log_probs is not None
    assert len(with_lp_result.log_probs) == 1
    assert len(with_lp_result.log_probs[0]) == 1
    assert with_lp_result.log_probs[0][0][101].logprob == pytest.approx(-0.1)

    # 3. sp.logprobs=0: also slices both output_token_ids to [[101]] and log_probs to [[lp0]].
    sp_lp0 = SamplingParams(max_tokens=4, use_beam_search=True, n=1, best_of=4, logprobs=0)
    (dec_lp0,) = proxy_decode_raw_frame(
        raw, key, results_map={1121: types.SimpleNamespace(sampling_params=sp_lp0)}
    )
    lp0_result = require_step_result(dec_lp0)
    assert lp0_result.output_token_ids == [[101]]
    assert lp0_result.log_probs is not None
    assert len(lp0_result.log_probs) == 1
    assert len(lp0_result.log_probs[0]) == 1
    assert lp0_result.log_probs[0][0][101].logprob == pytest.approx(-0.1)

    # 4. sp.n=2 (< best_of=4) with logprobs=1: splits into per-beam shape [[101], [102]]
    #    with matching finish_reasons and per-beam log_probs while preserving all 4
    #    first_gen_tokens / first_gen_log_probs for the downstream generation leg.
    sp_n2 = SamplingParams(max_tokens=4, use_beam_search=True, n=2, best_of=4, logprobs=1)
    (dec_n2,) = proxy_decode_raw_frame(
        raw, key, results_map={1121: types.SimpleNamespace(sampling_params=sp_n2)}
    )
    n2_result = require_step_result(dec_n2)
    assert n2_result.output_token_ids == [[101], [102]]
    assert len(n2_result.finish_reasons) == 2
    assert n2_result.log_probs is not None
    assert len(n2_result.log_probs) == 2
    assert n2_result.log_probs[0][0][101].logprob == pytest.approx(-0.1)
    assert n2_result.log_probs[1][0][102].logprob == pytest.approx(-0.2)
    assert isinstance(n2_result.context_phase_params, ZmqContextPhaseParams)
    assert n2_result.context_phase_params.first_gen_tokens == [101, 102, 103, 104]
    assert n2_result.first_gen_log_probs is not None
    assert len(n2_result.first_gen_log_probs) == 4


class _SignedHandoffDisaggParams(_BaseDisaggregatedParams):
    """Picklable DisaggregatedParams carrying a pre-built SignedHandoff for fallback tests."""

    def __init__(self, *, signed_handoff: object, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.signed_handoff = signed_handoff


def test_disagg_prompt_embeds_context_handoff_and_generation_roundtrip() -> None:
    """Disaggregated context_only -> handoff -> generation_only preserves prompt_embeds cleanly."""
    import torch

    from tensorrt_llm.disaggregated_params import DisaggregatedParams
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.zmq_wire import disagg_codec
    from tensorrt_llm.executor.zmq_wire.codec import (
        decode_request_proto,
        encode_generation_requests,
    )
    from tensorrt_llm.executor.zmq_wire.prompt_embeds_codec import encode_prompt_embeds_identity
    from tensorrt_llm.executor.zmq_wire.worker_bridge import (
        _reconstruct_generation_request,
        reset_worker_wire_state,
        worker_publish_responses,
    )
    from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds, build_prompt_embeds
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame
    from tensorrt_llm.sampling_params import SamplingParams

    rows = torch.tensor([[0.25, -0.5, 1.5, 0.75], [2.0, -1.0, 0.5, 0.25]], dtype=torch.bfloat16)
    token_ids, embeds = build_prompt_embeds([10, 0, 20, 0], rows, [False, True, False, True])
    identity = embeds.identity_only()
    _, other_embeds = build_prompt_embeds([10, 0, 20, 0], rows + 1.0, [False, True, False, True])
    other_identity = other_embeds.identity_only()

    # 1. context_only request carries rows in Request.prompt_embeds, NOT in KvHandoff.
    ctx_dp = DisaggregatedParams(request_type="context_only")
    ctx_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=1),
        disaggregated_params=ctx_dp,
        prompt_embeds=embeds,
    ).set_id(1201)
    ctx_cmsg = encode_generation_requests([ctx_req])
    ctx_proto = ctx_cmsg.submit_batch.requests[0]
    assert ctx_proto.HasField("prompt_embeds")
    assert ctx_proto.prompt_embeds.HasField("embeds")
    assert not ctx_proto.disagg.HasField("handoff")

    class _Lane:
        def __init__(self, key: bytes) -> None:
            self.hmac_key = key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    key = os.urandom(32)
    lane = _Lane(key)
    worker = _fake_worker(result_queue=lane)
    reset_worker_wire_state(worker)
    rebuilt_ctx = _reconstruct_generation_request(decode_request_proto(ctx_proto), worker=worker)
    assert rebuilt_ctx.prompt_embeds is not None
    assert torch.equal(rebuilt_ctx.prompt_embeds.embeds, embeds.embeds)

    # 2. Worker publishes CONTEXT_DONE; KvHandoff carries identity (field 23) without rows.
    assert (
        worker_publish_responses(
            worker,
            [ZmqStepResponse(1201, 1201, result=_context_result())],
            mode="strict",
        )
        is True
    )
    (dec_ctx,) = proxy_decode_raw_frame(lane.sent[0], key)
    dec_res = require_step_result(dec_ctx)
    assert isinstance(dec_res.context_phase_params, ZmqContextPhaseParams)
    assert dec_res.context_phase_params.prompt_embeds is not None
    assert dec_res.context_phase_params.prompt_embeds.embeds is None
    assert dec_res.context_phase_params.prompt_embeds.digest == identity.digest

    # GenerationResult without local request prompt_embeds recovers wire identity.
    gen_res_wire_only = GenerationResult(
        GenerationRequest(token_ids, SamplingParams(max_tokens=1)).set_id(1201),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )
    gen_res_wire_only._handle_response(dec_ctx)
    assert gen_res_wire_only.disaggregated_params.prompt_embeds is not None
    assert gen_res_wire_only.disaggregated_params.prompt_embeds.digest == identity.digest

    # GenerationResult with matching local request prompt_embeds succeeds via result().
    gen_res_match = GenerationResult(
        GenerationRequest(token_ids, SamplingParams(max_tokens=1), prompt_embeds=identity).set_id(
            1201
        ),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )
    gen_res_match.queue.put(dec_ctx)
    matched = gen_res_match.result(timeout=1.0)
    assert matched.disaggregated_params is not None
    assert matched.disaggregated_params.prompt_embeds is not None
    assert matched.disaggregated_params.prompt_embeds.digest == identity.digest

    # GenerationResult with conflicting local request prompt_embeds records a sticky terminal error
    # so repeated result() calls also fail after is_final sets _done=True.
    gen_res_conflict = GenerationResult(
        GenerationRequest(
            token_ids, SamplingParams(max_tokens=1), prompt_embeds=other_identity
        ).set_id(1201),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )
    gen_res_conflict.queue.put(dec_ctx)
    with pytest.raises(ValueError, match="does not match"):
        gen_res_conflict.result(timeout=1.0)
    with pytest.raises(ValueError, match="does not match"):
        gen_res_conflict.result(timeout=1.0)

    # 3. Context-first generation_only with both req.prompt_embeds and dp.prompt_embeds sends
    #    identity ONCE in KvHandoff.prompt_embeds (omitting Request.prompt_embeds).
    gen_dp = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1201,
        opaque_state=b"opaque-state",
        prompt_embeds=identity,
    )
    gen_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=gen_dp,
        prompt_embeds=identity,
    ).set_id(1202)
    gen_cmsg = encode_generation_requests([gen_req])
    gen_proto = gen_cmsg.submit_batch.requests[0]
    assert not gen_proto.HasField("prompt_embeds")
    assert gen_proto.disagg.HasField("handoff")
    ho = disagg_codec.decode_handoff(gen_proto.disagg.handoff)
    assert ho["prompt_embeds"] is not None
    assert ho["prompt_embeds"].digest == identity.digest

    rebuilt_gen = _reconstruct_generation_request(decode_request_proto(gen_proto))
    assert rebuilt_gen.prompt_embeds is not None
    assert rebuilt_gen.disaggregated_params.prompt_embeds is rebuilt_gen.prompt_embeds
    assert rebuilt_gen.prompt_embeds.digest == identity.digest
    assert rebuilt_gen.prompt_embeds.embeds is None
    assert rebuilt_gen.prompt_embeds.prefillable is False

    # 4. dp-only (req.prompt_embeds is None) still restores req.prompt_embeds on the worker.
    gen_dp_only = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=gen_dp
    ).set_id(1203)
    rebuilt_dp_only = _reconstruct_generation_request(
        decode_request_proto(encode_generation_requests([gen_dp_only]).submit_batch.requests[0])
    )
    assert rebuilt_dp_only.prompt_embeds is rebuilt_dp_only.disaggregated_params.prompt_embeds
    assert rebuilt_dp_only.prompt_embeds.digest == identity.digest

    # 5. req-only identity (dp.prompt_embeds is None) rides in Request.prompt_embeds.
    gen_req_only_dp = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1201,
        opaque_state=b"opaque-state",
    )
    gen_req_only = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=gen_req_only_dp,
        prompt_embeds=identity,
    ).set_id(1204)
    gen_req_only_proto = encode_generation_requests([gen_req_only]).submit_batch.requests[0]
    assert gen_req_only_proto.HasField("prompt_embeds")
    assert not gen_req_only_proto.prompt_embeds.HasField("embeds")
    rebuilt_req_only = _reconstruct_generation_request(decode_request_proto(gen_req_only_proto))
    assert rebuilt_req_only.prompt_embeds is not None
    assert rebuilt_req_only.prompt_embeds.digest == identity.digest

    # 6. Conflicting req.prompt_embeds vs dp.prompt_embeds is rejected.
    conflict_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=gen_dp,
        prompt_embeds=other_identity,
    ).set_id(1205)
    with pytest.raises(ValueError, match="do not match"):
        encode_generation_requests([conflict_req])

    # 7. Generation-first keeps rows in Request.prompt_embeds and NEVER puts field 23 in KvHandoff.
    gf_dp = DisaggregatedParams(
        request_type="generation_only",
        schedule_style="generation_first",
        ctx_request_id=1206,
        opaque_state=b"gf-opaque",
    )
    gf_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=4),
        disaggregated_params=gf_dp,
        prompt_embeds=embeds,
    ).set_id(1206)
    gf_proto = encode_generation_requests([gf_req]).submit_batch.requests[0]
    assert gf_proto.HasField("prompt_embeds") and gf_proto.prompt_embeds.HasField("embeds")
    assert disagg_codec.decode_handoff(gf_proto.disagg.handoff)["prompt_embeds"] is None
    rebuilt_gf = _reconstruct_generation_request(decode_request_proto(gf_proto))
    assert rebuilt_gf.prompt_embeds is not None and rebuilt_gf.prompt_embeds.embeds is not None
    assert torch.equal(rebuilt_gf.prompt_embeds.embeds, embeds.embeds)

    # Generation-first handoff with field 23 is rejected on decode.
    bad_gf_kv = pb.disagg_pb2.KvHandoff(
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        opaque_state=b"gf-opaque",
        prompt_embeds=encode_prompt_embeds_identity(identity),
    )
    bad_gf_signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=bad_gf_kv.SerializeToString())
    with pytest.raises(ValueError, match="GENERATION_FIRST"):
        disagg_codec.decode_handoff(bad_gf_signed)

    # 8. Pre-existing SignedHandoff is forwarded byte-identically (request_digest preserved),
    #    MAC/key_id remains rejected, missing field 23 is supplemented via Request.prompt_embeds.
    base_kv = pb.disagg_pb2.KvHandoff(
        ctx_engine_request_id=1207,
        first_gen_tokens=[42],
        opaque_state=b"opaque-1207",
        request_digest=b"\xab" * 32,
        digest_version=1,
    )
    orig_signed = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=base_kv.SerializeToString(),
    )
    dp_signed = types.SimpleNamespace(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1207,
        opaque_state=b"opaque-1207",
        prompt_embeds=identity,
        signed_handoff=orig_signed,
    )
    req_signed = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_signed
    ).set_id(1207)
    signed_proto = encode_generation_requests([req_signed]).submit_batch.requests[0]
    assert signed_proto.disagg.handoff.SerializeToString() == orig_signed.SerializeToString()
    assert signed_proto.HasField("prompt_embeds")
    assert not signed_proto.prompt_embeds.HasField("embeds")
    rebuilt_signed = _reconstruct_generation_request(decode_request_proto(signed_proto))
    assert rebuilt_signed.prompt_embeds is not None
    assert rebuilt_signed.prompt_embeds.digest == identity.digest

    # SignedHandoff with mac set remains rejected.
    mac_signed = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=base_kv.SerializeToString(),
        mac=b"\x01" * 32,
    )
    with pytest.raises(disagg_codec.DisaggNotSupportedError, match="MAC"):
        disagg_codec.decode_handoff(mac_signed)

    # SignedHandoff containing mismatched prompt_embeds is rejected.
    kv_with_other = pb.disagg_pb2.KvHandoff(
        ctx_engine_request_id=1208,
        first_gen_tokens=[42],
        opaque_state=b"opaque-1208",
        prompt_embeds=encode_prompt_embeds_identity(other_identity),
    )
    dp_signed_conflict = types.SimpleNamespace(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1208,
        opaque_state=b"opaque-1208",
        prompt_embeds=identity,
        signed_handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_with_other.SerializeToString()),
    )
    with pytest.raises(ValueError, match="SignedHandoff"):
        encode_generation_requests(
            [
                GenerationRequest(
                    token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_signed_conflict
                ).set_id(1208)
            ]
        )
    assert isinstance(rebuilt_signed.prompt_embeds, PromptEmbeds)

    # 9. SignedHandoff-only generation request (no Request.prompt_embeds, no dp.prompt_embeds):
    #    - Rejected against v1.4 peer in strict mode and falls back to pickle in auto mode;
    #    - Enforces prompt-tail omission and position bounds checks on encode.
    kv_only = pb.disagg_pb2.KvHandoff(
        ctx_engine_request_id=1209,
        first_gen_tokens=[42],
        opaque_state=b"opaque-1209",
        prompt_embeds=encode_prompt_embeds_identity(identity),
    )
    signed_only = pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_only.SerializeToString())
    dp_signed_only = types.SimpleNamespace(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1209,
        opaque_state=b"opaque-1209",
        signed_handoff=signed_only,
    )
    req_signed_only = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_signed_only
    ).set_id(1209)

    from tensorrt_llm.executor.zmq_wire.transport import StrictProtoWireError
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request

    class _SendQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.sent: list[bytes] = []

        def send_raw(self, raw: bytes) -> None:
            self.sent.append(raw)

    v14_q = _SendQueue(key)
    with pytest.raises(StrictProtoWireError, match="v1.5"):
        proxy_send_request(v14_q, req_signed_only, mode="strict", peer_protocol_minor=4)
    assert v14_q.sent == []
    assert proxy_send_request(v14_q, req_signed_only, mode="auto", peer_protocol_minor=4) is False
    assert v14_q.sent == []

    # Real proxy._send_request() auto fallback populates prompt_embeds on the legacy pickled copy.
    import pickle

    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

    class _FallbackQueue:
        def __init__(self, hmac_key: bytes) -> None:
            self.hmac_key = hmac_key
            self.put_items: list[object] = []

        def send_raw(self, raw: bytes) -> None:
            raise AssertionError("v1.4 peer should not receive v1.5 wire frame")

        def put(self, item: object) -> None:
            self.put_items.append(pickle.loads(pickle.dumps(item, pickle.HIGHEST_PROTOCOL)))

    dp_sub = _SignedHandoffDisaggParams(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1209,
        opaque_state=b"opaque-1209",
        signed_handoff=signed_only,
    )
    req_fallback = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_sub
    ).set_id(1209)
    fb_proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    fb_queue = _FallbackQueue(key)
    fb_proxy.request_queue = fb_queue  # type: ignore[assignment]
    fb_proxy._request_sender = None
    fb_proxy._frontend_id = 0
    fb_proxy._wire_session_key = key
    fb_proxy.peer_protocol_minor = 4
    fb_proxy._frontend_postproc_pool = None
    fb_proxy._serve_engine_wire_mode = "strict"
    with pytest.raises(StrictProtoWireError, match="v1.5"):
        fb_proxy._send_request(req_fallback)
    assert fb_queue.put_items == []

    fb_proxy._serve_engine_wire_mode = "auto"
    assert fb_proxy._send_request(req_fallback) is True
    assert len(fb_queue.put_items) == 1
    sent_legacy = fb_queue.put_items[0]
    assert sent_legacy.prompt_embeds is not None
    assert sent_legacy.prompt_embeds.digest == identity.digest
    assert sent_legacy.disaggregated_params.prompt_embeds is not None
    assert sent_legacy.disaggregated_params.prompt_embeds.digest == identity.digest
    # Original caller request is not mutated.
    assert req_fallback.prompt_embeds is None
    assert dp_sub.prompt_embeds is None

    # DP-only generation_only request (no Request.prompt_embeds, no signed_handoff) also populates
    # request.prompt_embeds on auto fallback to v1.4 pickle peer.
    dp_only_fb = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[42],
        ctx_request_id=1214,
        opaque_state=b"opaque-1214",
        prompt_embeds=identity,
    )
    req_dp_only_fb = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_only_fb
    ).set_id(1214)
    fb_proxy._serve_engine_wire_mode = "strict"
    with pytest.raises(StrictProtoWireError, match="v1.5"):
        fb_proxy._send_request(req_dp_only_fb)
    assert len(fb_queue.put_items) == 1
    fb_proxy._serve_engine_wire_mode = "auto"
    assert fb_proxy._send_request(req_dp_only_fb) is True
    assert len(fb_queue.put_items) == 2
    sent_dp_legacy = fb_queue.put_items[1]
    assert sent_dp_legacy.prompt_embeds is not None
    assert sent_dp_legacy.prompt_embeds.digest == identity.digest
    assert req_dp_only_fb.prompt_embeds is None

    # Prompt-tail omission on SignedHandoff-only request rejected on encode.
    req_signed_tail = GenerationRequest(
        token_ids, SamplingParams(max_tokens=4), disaggregated_params=dp_signed_only
    ).set_id(1210)
    req_signed_tail._prompt_tail_tokens = 1
    with pytest.raises(ValueError, match="Prompt-tail"):
        encode_generation_requests([req_signed_tail])

    # Out-of-bounds positions inside SignedHandoff-only request rejected on encode.
    req_signed_oob = GenerationRequest(
        [10, 11], SamplingParams(max_tokens=4), disaggregated_params=dp_signed_only
    ).set_id(1211)
    with pytest.raises(ValueError, match="positions exceed prompt length"):
        encode_generation_requests([req_signed_oob])

    # 10. encode_result_handoff with pre-existing res.signed_handoff attaches missing identity,
    #     rejects conflicting identity, and rejects MAC-signed handoffs.
    res_with_unsigned = types.SimpleNamespace(signed_handoff=orig_signed)
    attached = disagg_codec.encode_result_handoff(
        res_with_unsigned, handle=1212, prompt_embeds=identity
    )
    decoded_attached = disagg_codec.decode_handoff(attached)
    assert decoded_attached["prompt_embeds"] is not None
    assert decoded_attached["prompt_embeds"].digest == identity.digest
    assert decoded_attached["opaque_state"] == b"opaque-1207"
    attached_kv = pb.disagg_pb2.KvHandoff()
    attached_kv.ParseFromString(attached.handoff_bytes)
    attached_kv.ClearField("prompt_embeds")
    assert attached_kv == base_kv

    # Matching existing identity is preserved without error.
    same_attached = disagg_codec.encode_result_handoff(
        types.SimpleNamespace(signed_handoff=attached), handle=1212, prompt_embeds=identity
    )
    assert same_attached.SerializeToString() == attached.SerializeToString()

    # Conflicting identity on existing SignedHandoff raises ValueError.
    with pytest.raises(ValueError, match="does not match"):
        disagg_codec.encode_result_handoff(
            types.SimpleNamespace(signed_handoff=attached),
            handle=1212,
            prompt_embeds=other_identity,
        )

    # MAC-signed handoff refuses prompt_embeds attachment.
    with pytest.raises(disagg_codec.DisaggNotSupportedError, match="MAC"):
        disagg_codec.encode_result_handoff(
            types.SimpleNamespace(signed_handoff=mac_signed),
            handle=1212,
            prompt_embeds=identity,
        )

    # GENERATION_FIRST SignedHandoff refuses prompt_embeds attachment (matches decode_handoff).
    gf_kv = pb.disagg_pb2.KvHandoff(
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        opaque_state=b"gf-1213",
    )
    gf_signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=gf_kv.SerializeToString())
    with pytest.raises(ValueError, match="GENERATION_FIRST"):
        disagg_codec.encode_result_handoff(
            types.SimpleNamespace(signed_handoff=gf_signed),
            handle=1213,
            prompt_embeds=identity,
        )

    # 11. Originating generation-first context_only requests omit KvHandoff.prompt_embeds
    #     (field 23) on context responses even when the response handoff's own schedule_style is
    #     UNSPECIFIED, both via encode_result_handoff / step encoders and end-to-end through
    #     worker_decode_raw_frame + worker_publish_responses (and lazy stream-state fallback).
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.executor.zmq_wire.codec import (
        encode_step_responses,
        encode_step_responses_bytes,
    )
    from tensorrt_llm.executor.zmq_wire.transport import (
        ChannelTag,
        pack_raw_frame,
        unpack_raw_frame,
    )
    from tensorrt_llm.executor.zmq_wire.worker_bridge import worker_decode_raw_frame

    gf_ctx_res = _context_result()
    gf_ctx_res.context_phase_params.prompt_embeds = identity
    gf_encoded = disagg_codec.encode_result_handoff(
        gf_ctx_res,
        handle=1215,
        prompt_embeds=identity,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    gf_encoded_kv = pb.disagg_pb2.KvHandoff()
    gf_encoded_kv.ParseFromString(gf_encoded.handoff_bytes)
    assert gf_encoded_kv.schedule_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    assert not gf_encoded_kv.HasField("prompt_embeds")
    assert disagg_codec.decode_handoff(gf_encoded)["prompt_embeds"] is None

    # Pre-existing unsigned SignedHandoff with UNSPECIFIED schedule_style skips field 23 when
    # originating context request is generation-first, and rejects one that already carries it.
    gf_preexisting_out = disagg_codec.encode_result_handoff(
        types.SimpleNamespace(signed_handoff=orig_signed),
        handle=1215,
        prompt_embeds=identity,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    assert gf_preexisting_out.SerializeToString() == orig_signed.SerializeToString()
    with pytest.raises(ValueError, match="GENERATION_FIRST"):
        disagg_codec.encode_result_handoff(
            types.SimpleNamespace(signed_handoff=attached),
            handle=1215,
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        )

    # Direct step encoders skip field 23 when schedule_style_by_client is generation-first.
    gf_smsg = encode_step_responses(
        [ZmqStepResponse(1215, 1215, result=gf_ctx_res)],
        frame_seq=1,
        prompt_embeds_by_client={1215: identity},
        schedule_style_by_client={1215: DisaggScheduleStyle.GENERATION_FIRST},
    )
    gf_step_kv = pb.disagg_pb2.KvHandoff()
    gf_step_kv.ParseFromString(gf_smsg.frame.extras[0].handoff.handoff_bytes)
    assert not gf_step_kv.HasField("prompt_embeds")

    gf_smsg_bytes = encode_step_responses_bytes(
        [ZmqStepResponse(1215, 1215, result=gf_ctx_res)],
        frame_seq=2,
        prompt_embeds_by_client={1215: identity},
        schedule_style_by_client={1215: "generation_first"},
    )
    gf_smsg_parsed = pb.session_pb2.ServerMessage()
    gf_smsg_parsed.ParseFromString(gf_smsg_bytes)
    gf_step_bytes_kv = pb.disagg_pb2.KvHandoff()
    gf_step_bytes_kv.ParseFromString(gf_smsg_parsed.frame.extras[0].handoff.handoff_bytes)
    assert not gf_step_bytes_kv.HasField("prompt_embeds")

    # End-to-end strict ZeroMQ context_only + generation_first request -> worker publish.
    gf_ctx_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only",
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        prompt_embeds=embeds,
    ).set_id(1216)
    gf_ctx_cmsg = encode_generation_requests([gf_ctx_req])
    gf_ctx_raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, gf_ctx_cmsg.SerializeToString(), key)
    (rebuilt_gf_ctx,) = worker_decode_raw_frame(gf_ctx_raw, key, worker=worker)
    assert rebuilt_gf_ctx.disaggregated_params is not None
    assert (
        rebuilt_gf_ctx.disaggregated_params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
    )
    assert rebuilt_gf_ctx.prompt_embeds is not None
    assert torch.equal(rebuilt_gf_ctx.prompt_embeds.embeds, embeds.embeds)

    lane.sent.clear()
    gf_pub_res = _context_result()
    gf_pub_res.context_phase_params.prompt_embeds = identity
    assert (
        worker_publish_responses(
            worker,
            [ZmqStepResponse(1216, 1216, result=gf_pub_res)],
            mode="strict",
        )
        is True
    )
    raw_tag, _raw_sub, raw_smsg_payload = unpack_raw_frame(lane.sent[0], key)
    assert raw_tag == ChannelTag.SERVER_MESSAGE
    raw_smsg = pb.session_pb2.ServerMessage()
    raw_smsg.ParseFromString(raw_smsg_payload)
    raw_kv = pb.disagg_pb2.KvHandoff()
    raw_kv.ParseFromString(raw_smsg.frame.extras[0].handoff.handoff_bytes)
    assert raw_kv.schedule_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    assert not raw_kv.HasField("prompt_embeds")
    (dec_gf_ctx,) = proxy_decode_raw_frame(lane.sent[0], key)
    dec_gf_res = require_step_result(dec_gf_ctx)
    assert isinstance(dec_gf_res.context_phase_params, ZmqContextPhaseParams)
    assert dec_gf_res.context_phase_params.prompt_embeds is None

    # Lazy _get_or_init_stream_state fallback (e.g. non-proto request submission) also omits field 23.
    gf_lazy_req = GenerationRequest(
        token_ids,
        SamplingParams(max_tokens=1),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only",
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        prompt_embeds=embeds,
    ).set_id(1217)
    worker._results[1217] = GenerationResult(
        gf_lazy_req, disaggregated_params=gf_lazy_req.disaggregated_params
    )
    lane.sent.clear()
    gf_lazy_res = _context_result()
    gf_lazy_res.context_phase_params.prompt_embeds = identity
    assert (
        worker_publish_responses(
            worker,
            [ZmqStepResponse(1217, 1217, result=gf_lazy_res)],
            mode="strict",
        )
        is True
    )
    lazy_tag, _lazy_sub, lazy_smsg_payload = unpack_raw_frame(lane.sent[0], key)
    assert lazy_tag == ChannelTag.SERVER_MESSAGE
    lazy_smsg = pb.session_pb2.ServerMessage()
    lazy_smsg.ParseFromString(lazy_smsg_payload)
    lazy_kv = pb.disagg_pb2.KvHandoff()
    lazy_kv.ParseFromString(lazy_smsg.frame.extras[0].handoff.handoff_bytes)
    assert lazy_kv.schedule_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    assert not lazy_kv.HasField("prompt_embeds")
    (dec_gf_lazy,) = proxy_decode_raw_frame(lane.sent[0], key)
    assert require_step_result(dec_gf_lazy).context_phase_params.prompt_embeds is None

    # Explicit CONTEXT_FIRST control keeps field 23 intact.
    cf_encoded = disagg_codec.encode_result_handoff(
        gf_ctx_res,
        handle=1218,
        prompt_embeds=identity,
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
    )
    cf_encoded_kv = pb.disagg_pb2.KvHandoff()
    cf_encoded_kv.ParseFromString(cf_encoded.handoff_bytes)
    assert cf_encoded_kv.HasField("prompt_embeds")

    # Pre-existing GENERATION_FIRST SignedHandoff carrying field 23 is rejected even when
    # prompt_embeds and schedule_style are omitted.
    with pytest.raises(ValueError, match="GENERATION_FIRST"):
        disagg_codec.encode_result_handoff(
            types.SimpleNamespace(signed_handoff=bad_gf_signed),
            handle=1218,
        )

    # Pre-built FrameRow with field 23 in RowExtra.handoff is rejected for generation-first.
    from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

    prebuilt_gf_row = wc.FrameRow(
        handle=1218,
        tokens=[],
        finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
        row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE | wc.ROW_FLAG_HAS_EXTRA,
        extra=pb.output_pb2.RowExtra(handoff=attached),
    )
    prebuilt_self_gf_row = wc.FrameRow(
        handle=1218,
        tokens=[],
        finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
        row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE | wc.ROW_FLAG_HAS_EXTRA,
        extra=pb.output_pb2.RowExtra(handoff=bad_gf_signed),
    )
    for bad_row, style_map in (
        (prebuilt_gf_row, {1218: DisaggScheduleStyle.GENERATION_FIRST}),
        (prebuilt_self_gf_row, None),
        (prebuilt_self_gf_row, {1218: DisaggScheduleStyle.CONTEXT_FIRST}),
    ):
        with pytest.raises(ValueError, match="GENERATION_FIRST"):
            encode_step_responses([bad_row], frame_seq=3, schedule_style_by_client=style_map)
        with pytest.raises(ValueError, match="GENERATION_FIRST"):
            encode_step_responses_bytes([bad_row], frame_seq=4, schedule_style_by_client=style_map)

    # Mixed strict-mode batch isolates corrupt SignedHandoff (DecodeError) and invalid
    # schedule_style (ValueError / OverflowError) without aborting healthy sibling responses.
    from tensorrt_llm.executor.utils import ErrorResponse

    for bad_cid, bad_dp, bad_res in (
        (
            1219,
            DisaggregatedParams(
                request_type="context_only",
                schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
            ),
            types.SimpleNamespace(
                is_final=True,
                is_request_done=True,
                output_token_ids=[[]],
                finish_reasons=[0],
                signed_handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=b"\xff\xff\xff\xff"),
            ),
        ),
        (
            1220,
            types.SimpleNamespace(request_type="context_only", schedule_style="bogus_style"),
            _context_result(),
        ),
        (
            1221,
            types.SimpleNamespace(request_type="context_only", schedule_style=float("inf")),
            _context_result(),
        ),
    ):
        ok_cid = bad_cid + 100
        bad_req = GenerationRequest(
            token_ids,
            SamplingParams(max_tokens=1),
            disaggregated_params=bad_dp,
            prompt_embeds=embeds,
        ).set_id(bad_cid)
        ok_req = GenerationRequest(
            token_ids,
            SamplingParams(max_tokens=1),
            disaggregated_params=DisaggregatedParams(
                request_type="context_only",
                schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
            ),
            prompt_embeds=embeds,
        ).set_id(ok_cid)
        worker._results[bad_cid] = GenerationResult(bad_req, disaggregated_params=bad_dp)
        worker._results[ok_cid] = GenerationResult(
            ok_req, disaggregated_params=ok_req.disaggregated_params
        )
        ok_res = _context_result()
        ok_res.context_phase_params.prompt_embeds = identity
        lane.sent.clear()
        assert (
            worker_publish_responses(
                worker,
                [
                    ZmqStepResponse(bad_cid, bad_cid, result=bad_res),
                    ZmqStepResponse(ok_cid, ok_cid, result=ok_res),
                ],
                mode="strict",
            )
            is True
        )
        assert len(lane.sent) == 1
        dec_mixed = proxy_decode_raw_frame(lane.sent[0], key)
        by_cid = {r.client_id: r for r in dec_mixed}
        assert isinstance(by_cid[bad_cid], ErrorResponse)
        assert not isinstance(by_cid[ok_cid], ErrorResponse)
        assert require_step_result(by_cid[ok_cid]).context_phase_params.prompt_embeds is None
