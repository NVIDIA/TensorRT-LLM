# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for C++ Layer 1 FrameCoalescer (columnar wire parity, acks, splitting, dedup, stall)."""

from __future__ import annotations

import time
from types import ModuleType
from typing import Literal

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.executor.grpc.direct_adapter import DirectResponseItem
from tensorrt_llm.executor.grpc.direct_runtime import DirectSessionSink
from tensorrt_llm.executor.grpc.request_mapper import map_request_proto
from tensorrt_llm.executor.utils import context_length_exceeded_message

pytestmark = pytest.mark.cpu_only


def test_columnar_frame_wire_parity_and_sidecar_roundtrip(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    rm, sm = native_mods
    ob = rm.SessionOutbox(64, 1 << 16, 1 << 18)
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 8
    cfg.max_frame_bytes = 1 << 20
    coal = sm.FrameCoalescer(cfg)

    ack = pb.common_pb2.SubmitAck(
        batch_seq=5,
        rejected=[
            pb.common_pb2.RejectedRequest(
                handle=99,
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    message="bad request",
                ),
            )
        ],
    )
    coal.enqueue_ack_bytes(ack.SerializeToString())

    extra = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(engine_request_id=777, prompt_len=4, max_tokens=16),
        final_info=pb.output_pb2.FinalInfo(
            usage=pb.output_pb2.Usage(prompt_tokens=4, completion_tokens=2, cached_tokens=3),
            decoding=pb.output_pb2.DecodingStats(decoding_iter=2),
        ),
    )
    row = rm.StepRow(
        handle=1,
        tokens=[10, 20],
        finish_reason=int(pb.common_pb2.FINISH_REASON_END_ID),
        seq=0,
        row_flags=(
            rm.ROW_FLAG_FIRST_ROW
            | rm.ROW_FLAG_SEQ_FINAL
            | rm.ROW_FLAG_REQUEST_DONE
            | rm.ROW_FLAG_HAS_EXTRA
        ),
        row_extra=extra.SerializeToString(),
        cum_logprob=-0.75,
        decoding_iter=2,
        cached_tokens=3,
        avg_decoded_tokens_per_iter=1.25,
        lp_sampled=[-0.25, -0.5],
        lp_rank=[1, 3],
        lp_topk_offsets=[0, 1, 2],
        lp_topk_ids=[10, 20],
        lp_topk_logprobs=[-0.25, -0.5],
    )
    assert ob.push_step_rows([row], step_seq=12) == (1, rm.PushStatus.OK)

    msg = coal.build_next_message(ob)
    assert msg.status == sm.CoalesceStatus.MESSAGE_READY
    assert msg.is_frame
    assert msg.frame_seq == 1
    assert msg.row_count == 1
    assert list(msg.done_handles) == [1]

    srv_msg = pb.session_pb2.ServerMessage.FromString(msg.wire_bytes)
    assert srv_msg.WhichOneof("payload") == "frame"
    assert len(srv_msg.frame.acks) == 1
    assert srv_msg.frame.acks[0].batch_seq == 5
    assert srv_msg.frame.acks[0].rejected[0].handle == 99

    decoded_rows = wire_codec.decode_frame(srv_msg.frame)
    assert len(decoded_rows) == 1
    dr = decoded_rows[0]
    assert dr.handle == 1
    assert dr.tokens == [10, 20]
    assert dr.finish == pb.common_pb2.FINISH_REASON_END_ID
    assert dr.cum_logprob == pytest.approx(-0.75)
    assert dr.decoding_iter == 2
    assert dr.cached_tokens == 3
    assert dr.avg_decoded_tokens_per_iter == pytest.approx(1.25)
    assert dr.lp_sampled == pytest.approx([-0.25, -0.5])
    assert dr.lp_rank == [1, 3]
    assert dr.lp_topk == [[(10, pytest.approx(-0.25))], [(20, pytest.approx(-0.5))]]
    parsed_extra = dr.parsed_extra()
    assert parsed_extra is not None
    assert parsed_extra.prompt_info.engine_request_id == 777
    assert parsed_extra.final_info.usage.completion_tokens == 2

    # Progress advances consumed_frame_seq and releases SessionOutbox pending_bytes.
    assert ob.stats().pending_bytes == msg.accounted_bytes
    acked = coal.on_progress(1, ob)
    assert acked == msg.accounted_bytes
    assert ob.stats().pending_bytes == 0


def test_frame_splitting_standalone_ack_and_duplicate_final_dedup(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    rm, sm = native_mods
    ob = rm.SessionOutbox(64, 1 << 16, 1 << 18)
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 2
    cfg.max_frame_bytes = 1 << 20
    coal = sm.FrameCoalescer(cfg)

    # Standalone SubmitAck when outbox is empty.
    ack = pb.common_pb2.SubmitAck(batch_seq=99)
    coal.enqueue_ack_bytes(ack.SerializeToString())
    ack_msg = coal.build_next_message(ob)
    assert ack_msg.status == sm.CoalesceStatus.MESSAGE_READY
    assert not ack_msg.is_frame
    parsed_ack = pb.session_pb2.ServerMessage.FromString(ack_msg.wire_bytes)
    assert parsed_ack.WhichOneof("payload") == "submit_ack"
    assert parsed_ack.submit_ack.batch_seq == 99

    # Push 3 live rows + 1 duplicate post-SEQ_FINAL row for handle=1.
    rows = [
        rm.StepRow(
            1, [1], finish_reason=1, row_flags=rm.ROW_FLAG_SEQ_FINAL | rm.ROW_FLAG_REQUEST_DONE
        ),
        rm.StepRow(
            1, [2], finish_reason=1, row_flags=rm.ROW_FLAG_SEQ_FINAL | rm.ROW_FLAG_REQUEST_DONE
        ),
        rm.StepRow(2, [3], finish_reason=0, row_flags=rm.ROW_FLAG_FIRST_ROW),
        rm.StepRow(3, [4], finish_reason=0, row_flags=rm.ROW_FLAG_FIRST_ROW),
    ]
    assert ob.push_step_rows(rows, step_seq=1) == (4, rm.PushStatus.OK)

    m1 = coal.build_next_message(ob)
    m2 = coal.build_next_message(ob)
    assert m1.status == sm.CoalesceStatus.MESSAGE_READY and m1.row_count == 2
    assert m2.status == sm.CoalesceStatus.MESSAGE_READY and m2.row_count == 1
    assert list(m1.done_handles) == [1]
    assert list(m2.done_handles) == []
    assert coal.stats(ob).dropped_duplicate_seq_final == 1

    decoded_pairs: list[tuple[int, list[int]]] = []
    for raw_msg in (m1.wire_bytes, m2.wire_bytes):
        parsed = pb.session_pb2.ServerMessage.FromString(raw_msg)
        assert parsed.WhichOneof("payload") == "frame"
        for row in wire_codec.decode_frame(parsed.frame):
            decoded_pairs.append((row.handle, list(row.tokens)))
    assert decoded_pairs == [(1, [1]), (2, [3]), (3, [4])]

    # Acking frames 1..2 must clear all pending bytes (dropped duplicate was already acked!).
    coal.on_progress(2, ob)
    assert ob.stats().pending_bytes == 0


def test_coalescer_stall_timeout_detection(native_mods: tuple[ModuleType, ModuleType]) -> None:
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 64, 4096)
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 1
    cfg.soft_unconsumed_bytes = 64
    cfg.hard_unconsumed_bytes = 4096
    cfg.stall_timeout_ms = 40
    coal = sm.FrameCoalescer(cfg)

    # First verify empty-outbox exemption: emitting the only queued row does NOT arm stall.
    assert ob.push_step_rows([rm.StepRow(1, [1, 2, 3, 4])], step_seq=1) == (1, rm.PushStatus.OK)
    first = coal.build_next_message(ob)
    assert first.status == sm.CoalesceStatus.MESSAGE_READY
    time.sleep(0.06)
    assert not coal.is_stalled(ob)

    # Now queue two more rows: emitting Frame 2 leaves row 3 backlogged in outbox -> stall timer arms.
    assert ob.push_step_rows([rm.StepRow(2, [5, 6]), rm.StepRow(3, [7, 8])], step_seq=2) == (
        2,
        rm.PushStatus.OK,
    )
    second = coal.build_next_message(ob)
    assert second.status == sm.CoalesceStatus.MESSAGE_READY

    deadline = time.monotonic() + 2.0
    while not coal.is_stalled(ob) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert coal.is_stalled(ob)
    stalled = coal.build_next_message(ob)
    assert stalled.status == sm.CoalesceStatus.SLOW_CONSUMER_STALL
    assert "slow consumer" in stalled.error_details.lower()


def test_coalescer_ack_ordering_and_absent_sidecar_flag_sanitization(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify SubmitAck-before-rows ordering and absent-sidecar logprob flag sanitization."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 20, 4 << 20)
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 4
    cfg.max_frame_bytes = 1024
    coal = sm.FrameCoalescer(cfg)

    # Queue an oversized SubmitAck (> half max_frame_bytes) alongside a row with stray logprob flags.
    big_ack = pb.common_pb2.SubmitAck(batch_seq=1)
    big_ack.rejected.add(
        index=0,
        handle=99,
        error=pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="m" * 700,
        ),
    )
    coal.enqueue_ack_bytes(big_ack.SerializeToString())
    row = rm.StepRow(
        1,
        [42],
        finish_reason=1,
        row_flags=(
            rm.ROW_FLAG_FIRST_ROW
            | rm.ROW_FLAG_SEQ_FINAL
            | rm.ROW_FLAG_REQUEST_DONE
            | rm.ROW_FLAG_HAS_LOGPROBS
            | rm.ROW_FLAG_HAS_CUM_LOGPROB
        ),
    )
    assert ob.push_step_rows([row], step_seq=1) == (1, rm.PushStatus.OK)

    # SubmitAck MUST flush standalone BEFORE the row so rows never overtake their ack.
    first = coal.build_next_message(ob)
    assert first.status == sm.CoalesceStatus.MESSAGE_READY and not first.is_frame
    msg1 = pb.session_pb2.ServerMessage.FromString(first.wire_bytes)
    assert msg1.WhichOneof("payload") == "submit_ack"
    assert msg1.submit_ack.batch_seq == 1

    second = coal.build_next_message(ob)
    assert second.status == sm.CoalesceStatus.MESSAGE_READY and second.is_frame
    msg2 = pb.session_pb2.ServerMessage.FromString(second.wire_bytes)
    decoded = wire_codec.decode_frame(msg2.frame)
    assert len(decoded) == 1
    assert (decoded[0].row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS) == 0
    assert (decoded[0].row_flags & wire_codec.ROW_FLAG_HAS_CUM_LOGPROB) == 0


def test_mixed_logged_and_unlogged_frame_size_respects_max_frame_bytes(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Frame size estimation must account for frame-wide logprob columns across all tokens."""
    rm, sm = native_mods
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 8
    cfg.max_frame_bytes = 1024

    # Logged row followed by 180-token unlogged row exceeds 1024B once lp_sampled pads all tokens.
    ob_a = rm.SessionOutbox(16, 1 << 20, 4 << 20)
    coal_a = sm.FrameCoalescer(cfg)
    assert ob_a.push_step_rows(
        [rm.StepRow(1, [10], lp_sampled=[-0.5]), rm.StepRow(2, list(range(180)))],
        step_seq=1,
    ) == (2, rm.PushStatus.OK)
    m_a1 = coal_a.build_next_message(ob_a)
    m_a2 = coal_a.build_next_message(ob_a)
    assert (m_a1.row_count, m_a2.row_count) == (1, 1)
    assert len(m_a1.wire_bytes) <= 1024 and len(m_a2.wire_bytes) <= 1024

    # Unlogged row followed by a logged row with rank and top-k also splits cleanly.
    ob_b = rm.SessionOutbox(16, 1 << 20, 4 << 20)
    coal_b = sm.FrameCoalescer(cfg)
    logged_row = rm.StepRow(
        4,
        [10],
        lp_sampled=[-0.5],
        lp_rank=[1],
        lp_topk_offsets=[0, 1],
        lp_topk_ids=[10],
        lp_topk_logprobs=[-0.5],
    )
    assert ob_b.push_step_rows([rm.StepRow(3, list(range(180))), logged_row], step_seq=2) == (
        2,
        rm.PushStatus.OK,
    )
    m_b1 = coal_b.build_next_message(ob_b)
    m_b2 = coal_b.build_next_message(ob_b)
    assert (m_b1.row_count, m_b2.row_count) == (1, 1)
    assert len(m_b1.wire_bytes) <= 1024 and len(m_b2.wire_bytes) <= 1024

    # Equivalent batch without logprobs fits within 1024B and coalesces into a single frame.
    ob_c = rm.SessionOutbox(16, 1 << 20, 4 << 20)
    coal_c = sm.FrameCoalescer(cfg)
    assert ob_c.push_step_rows(
        [rm.StepRow(5, [10]), rm.StepRow(6, list(range(180)))], step_seq=3
    ) == (
        2,
        rm.PushStatus.OK,
    )
    m_c = coal_c.build_next_message(ob_c)
    assert m_c.row_count == 2 and len(m_c.wire_bytes) <= 1024


def test_multisequence_error_after_seq0_final_emits_on_open_seq(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """When n>1 seq 0 finishes before an error arrives, the sink delivers ERROR on an open seq."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    coal = sm.FrameCoalescer(sm.CoalescerConfig())
    native_srv = sm.DirectGrpcServer()
    sink = DirectSessionSink(session_id=1, outbox=ob, ring_mod=rm, native_server=native_srv)

    req_proto = pb.request_pb2.Request(
        handle=7,
        prompt_tokens=[1, 2],
        streaming=True,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2, temperature=0.8),
        stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
    )
    mapped = map_request_proto(req_proto)
    sink.register_request(mapped.meta)

    t_res = tllm.Result()
    t_res.is_final = False
    t_res.is_sequence_final = True
    t_res.output_token_ids = [[40]]
    t_res.sequence_index = 0
    t_res.finish_reasons = [tllm.FinishReason.END_ID]
    seq0_rsp = LlmResponse(
        101,
        result=LlmResult(t_res, PyResult(prompt_len=2, max_new_tokens=8), is_final=False),
        client_id=101,
    )
    seq0_item = DirectResponseItem(
        stream_id=sink.stream_id,
        handle=7,
        client_id=101,
        is_final=False,
        token_ids=((40,),),
        finish_reasons=(tllm.FinishReason.END_ID,),
        raw_response=seq0_rsp,
        sequence_index=0,
    )
    assert sink.try_push_batch([seq0_item]) is True
    m1 = coal.build_next_message(ob)
    assert m1.status == sm.CoalesceStatus.MESSAGE_READY
    assert list(m1.done_handles) == []

    err_item = DirectResponseItem(
        stream_id=sink.stream_id,
        handle=7,
        client_id=101,
        is_final=True,
        is_error=True,
        error_message="engine died mid-generation",
        sequence_index=0,
        error_cause="engine_dead",
    )
    assert sink.try_push_batch([err_item]) is True
    m2 = coal.build_next_message(ob)
    assert m2.status == sm.CoalesceStatus.MESSAGE_READY and m2.is_frame and m2.row_count == 1
    assert list(m2.done_handles) == [7]

    frame = pb.session_pb2.ServerMessage.FromString(m2.wire_bytes).frame
    rows = wire_codec.decode_frame(frame)
    assert len(rows) == 1
    row = rows[0]
    assert row.handle == 7 and row.seq == 1
    assert row.finish == pb.common_pb2.FINISH_REASON_ERROR
    assert (row.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL) != 0
    assert (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE) != 0
    extra = row.parsed_extra()
    assert extra is not None
    assert extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
    assert extra.error.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
    assert extra.error.engine_fatal is True


def test_step_seq_wraparound_across_uint32_boundary(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Per-sink step_seq wraps uint32 cleanly and FrameCoalescer expands iter_first across 2**32."""
    rm, sm = native_mods
    native_srv = sm.DirectGrpcServer()

    ob_drain = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    sink_drain = DirectSessionSink(
        session_id=1, outbox=ob_drain, ring_mod=rm, native_server=native_srv
    )
    sink_drain._step_seq = (1 << 32) - 2
    for idx in range(3):
        item = DirectResponseItem(
            stream_id=sink_drain.stream_id,
            handle=idx + 1,
            client_id=idx + 1,
            is_final=True,
            token_ids=((10 + idx,),),
            finish_reasons=(tllm.FinishReason.END_ID,),
        )
        assert sink_drain.try_push_batch([item]) is True
    drained = ob_drain.drain_egress(8)
    assert [row.step_seq for row in drained] == [0xFFFFFFFF, 0, 1]

    ob_coal = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    sink_coal = DirectSessionSink(
        session_id=2, outbox=ob_coal, ring_mod=rm, native_server=native_srv
    )
    sink_coal._step_seq = (1 << 32) - 2
    cfg = sm.CoalescerConfig()
    cfg.max_rows_per_frame = 1
    coal = sm.FrameCoalescer(cfg)
    iters: list[int] = []
    for idx in range(3):
        item = DirectResponseItem(
            stream_id=sink_coal.stream_id,
            handle=idx + 10,
            client_id=idx + 10,
            is_final=True,
            token_ids=((20 + idx,),),
            finish_reasons=(tllm.FinishReason.END_ID,),
        )
        assert sink_coal.try_push_batch([item]) is True
        msg = coal.build_next_message(ob_coal)
        assert msg.status == sm.CoalesceStatus.MESSAGE_READY and msg.is_frame
        iters.append(pb.session_pb2.ServerMessage.FromString(msg.wire_bytes).frame.iter_first)
    assert iters == [0xFFFFFFFF, 1 << 32, (1 << 32) + 1]


def test_sink_error_cause_wire_mapping(native_mods: tuple[ModuleType, ModuleType]) -> None:
    """Verify DirectSessionSink maps DirectResponseItem.error_cause onto wire ErrorInfo fields."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    coal = sm.FrameCoalescer(sm.CoalescerConfig())
    native_srv = sm.DirectGrpcServer()
    sink = DirectSessionSink(session_id=3, outbox=ob, ring_mod=rm, native_server=native_srv)

    cases: list[tuple[int, Literal["generic", "engine_dead", "rejected"], str, int, int, bool]] = [
        (
            1,
            "engine_dead",
            "CUDA OOM",
            pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
            pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            True,
        ),
        (
            2,
            "rejected",
            context_length_exceeded_message(max_context_length=4096, num_prompt_tokens=5000),
            pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
            pb.common_pb2.RETRY_SCOPE_NONE,
            False,
        ),
        (
            3,
            "rejected",
            "invalid sampling parameter",
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            pb.common_pb2.RETRY_SCOPE_NONE,
            False,
        ),
        (
            4,
            "generic",
            "unexpected failure",
            pb.common_pb2.ERROR_CODE_INTERNAL,
            pb.common_pb2.RETRY_SCOPE_NONE,
            False,
        ),
    ]
    items = [
        DirectResponseItem(
            stream_id=sink.stream_id,
            handle=h,
            client_id=h,
            is_final=True,
            is_error=True,
            error_message=msg,
            error_cause=cause,
        )
        for h, cause, msg, _code, _scope, _fatal in cases
    ]
    assert sink.try_push_batch(items) is True
    out = coal.build_next_message(ob)
    assert out.status == sm.CoalesceStatus.MESSAGE_READY and out.row_count == len(cases)
    rows = wire_codec.decode_frame(pb.session_pb2.ServerMessage.FromString(out.wire_bytes).frame)
    by_h = {row.handle: row for row in rows}
    for h, _cause, _msg, exp_code, exp_scope, exp_fatal in cases:
        extra = by_h[h].parsed_extra()
        assert extra is not None
        assert extra.error.code == exp_code
        assert extra.error.retry_scope == exp_scope
        assert extra.error.engine_fatal is exp_fatal


def test_sink_prompt_info_effective_max_tokens_and_clamped(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """First-row PromptInfo must report effective max_tokens (admitted or wire) and clamped flag."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    coal = sm.FrameCoalescer(sm.CoalescerConfig())
    sink = DirectSessionSink(
        session_id=4, outbox=ob, ring_mod=rm, native_server=sm.DirectGrpcServer()
    )

    def _emit(
        handle: int, req_max: int, wire_eff: int | None, admitted: int | None
    ) -> pb.output_pb2.PromptInfo:
        req_pb = pb.request_pb2.Request(
            handle=handle,
            prompt_tokens=[10, 11],
            streaming=False,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=req_max),
        )
        mapped = map_request_proto(req_pb)
        if wire_eff is not None:
            mapped.generation_request._wire_effective_max_tokens = wire_eff
        sink.register_request(mapped.meta, mapped.generation_request)
        t_res = tllm.Result()
        t_res.is_final = t_res.is_sequence_final = True
        t_res.output_token_ids = [[42]]
        t_res.finish_reasons = [tllm.FinishReason.END_ID]
        llm_res = LlmResult(t_res, PyResult(prompt_len=2, max_new_tokens=req_max), is_final=True)
        if admitted is not None:
            setattr(llm_res, "admitted_max_tokens", admitted)
        item = DirectResponseItem(
            stream_id=sink.stream_id,
            handle=handle,
            client_id=handle,
            is_final=True,
            token_ids=((42,),),
            finish_reasons=(tllm.FinishReason.END_ID,),
            raw_response=LlmResponse(handle, result=llm_res, client_id=handle),
        )
        assert sink.try_push_batch([item]) is True
        msg = coal.build_next_message(ob)
        assert msg.status == sm.CoalesceStatus.MESSAGE_READY and msg.is_frame
        extra = wire_codec.decode_frame(
            pb.session_pb2.ServerMessage.FromString(msg.wire_bytes).frame
        )[0].parsed_extra()
        assert extra is not None
        return extra.prompt_info

    p_clamped = _emit(1, req_max=100, wire_eff=16, admitted=None)
    assert (p_clamped.max_tokens, p_clamped.max_tokens_clamped) == (16, True)
    p_unclamped = _emit(2, req_max=4, wire_eff=16, admitted=None)
    assert (p_unclamped.max_tokens, p_unclamped.max_tokens_clamped) == (16, False)
    p_admitted = _emit(3, req_max=12, wire_eff=16, admitted=8)
    assert (p_admitted.max_tokens, p_admitted.max_tokens_clamped) == (8, True)
    p_none = _emit(4, req_max=9, wire_eff=None, admitted=None)
    assert (p_none.max_tokens, p_none.max_tokens_clamped) == (9, False)


def _streaming_step_item(
    stream_id: str,
    handle: int,
    token_id: int,
    *,
    cached_tokens: int = 0,
    decoding_iter: int = 0,
) -> DirectResponseItem:
    t_res = tllm.Result()
    t_res.is_final = False
    t_res.is_sequence_final = False
    t_res.output_token_ids = [[token_id]]
    t_res.decoding_iter = decoding_iter
    t_res.finish_reasons = [tllm.FinishReason.NOT_FINISHED]
    llm_res = LlmResult(t_res, PyResult(prompt_len=2, max_new_tokens=8), is_final=False)
    setattr(llm_res, "cached_tokens", cached_tokens)
    return DirectResponseItem(
        stream_id=stream_id,
        handle=handle,
        client_id=handle,
        is_final=False,
        token_ids=((token_id,),),
        finish_reasons=(tllm.FinishReason.NOT_FINISHED,),
        raw_response=LlmResponse(handle, result=llm_res, client_id=handle),
    )


def test_sink_streaming_intermediate_cached_tokens_decoding_iter_and_row_size(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Streaming rows carry cached_tokens and decoding_iter without allocating RowSidecar."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    coal = sm.FrameCoalescer(sm.CoalescerConfig())
    sink = DirectSessionSink(
        session_id=5, outbox=ob, ring_mod=rm, native_server=sm.DirectGrpcServer()
    )

    def _next_frame_and_bytes() -> tuple[wire_codec.FrameRow, int]:
        msg = coal.build_next_message(ob)
        assert msg.status == sm.CoalesceStatus.MESSAGE_READY and msg.is_frame
        rows = wire_codec.decode_frame(
            pb.session_pb2.ServerMessage.FromString(msg.wire_bytes).frame
        )
        assert len(rows) == 1
        assert ob.ack_bytes(msg.accounted_bytes)
        return rows[0], int(msg.accounted_bytes)

    # 1. Non-final streaming rows with prefix-cache hit report cached_tokens=2 and 64B cost.
    m_cache = map_request_proto(
        pb.request_pb2.Request(
            handle=1,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
        )
    )
    sink.register_request(m_cache.meta, m_cache.generation_request)
    assert sink.try_push_batch(
        [_streaming_step_item(sink.stream_id, 1, 50, cached_tokens=2, decoding_iter=3)]
    )
    row1, _bytes1 = _next_frame_and_bytes()
    assert row1.cached_tokens == 2 and row1.decoding_iter == 0
    assert sink.try_push_batch(
        [_streaming_step_item(sink.stream_id, 1, 51, cached_tokens=2, decoding_iter=4)]
    )
    row2, bytes2 = _next_frame_and_bytes()
    assert row2.cached_tokens == 2 and row2.decoding_iter == 0
    assert bytes2 == rm.FRAME_ROW_SIZE

    # 2. Request with output.metrics.decoding_stats carries decoding_iter on intermediate rows at 64B.
    m_stats = map_request_proto(
        pb.request_pb2.Request(
            handle=2,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
            output=pb.request_pb2.OutputOptions(
                metrics=pb.request_pb2.MetricsRequest(decoding_stats=True)
            ),
        )
    )
    sink.register_request(m_stats.meta, m_stats.generation_request)
    assert sink.try_push_batch(
        [_streaming_step_item(sink.stream_id, 2, 60, cached_tokens=0, decoding_iter=1)]
    )
    srow1, _sbytes1 = _next_frame_and_bytes()
    assert srow1.decoding_iter == 1 and srow1.cached_tokens == 0
    assert sink.try_push_batch(
        [_streaming_step_item(sink.stream_id, 2, 61, cached_tokens=2, decoding_iter=3)]
    )
    srow2, sbytes2 = _next_frame_and_bytes()
    assert srow2.decoding_iter == 3 and srow2.cached_tokens == 2
    assert sbytes2 == rm.FRAME_ROW_SIZE

    t_fin = tllm.Result()
    t_fin.is_final = t_fin.is_sequence_final = True
    t_fin.output_token_ids = [[62]]
    t_fin.decoding_iter = 4
    t_fin.finish_reasons = [tllm.FinishReason.END_ID]
    llm_fin = LlmResult(t_fin, PyResult(prompt_len=2, max_new_tokens=8), is_final=True)
    setattr(llm_fin, "cached_tokens", 2)
    assert sink.try_push_batch(
        [
            DirectResponseItem(
                stream_id=sink.stream_id,
                handle=2,
                client_id=2,
                is_final=True,
                token_ids=((62,),),
                finish_reasons=(tllm.FinishReason.END_ID,),
                raw_response=LlmResponse(2, result=llm_fin, client_id=2),
            )
        ]
    )
    srow_fin, _sbytes_fin = _next_frame_and_bytes()
    assert (srow_fin.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE) != 0
    assert srow_fin.decoding_iter == 4 and srow_fin.cached_tokens == 2

    # 3. Plain streaming row with neither cached_tokens nor decoding_stats stays at 64 accounted bytes.
    m_plain = map_request_proto(
        pb.request_pb2.Request(
            handle=3,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
        )
    )
    sink.register_request(m_plain.meta, m_plain.generation_request)
    assert sink.try_push_batch([_streaming_step_item(sink.stream_id, 3, 70)])
    _prow1, _pbytes1 = _next_frame_and_bytes()
    assert sink.try_push_batch([_streaming_step_item(sink.stream_id, 3, 71)])
    prow2, pbytes2 = _next_frame_and_bytes()
    assert prow2.cached_tokens == 0 and prow2.decoding_iter == 0
    assert pbytes2 == rm.FRAME_ROW_SIZE


def test_sink_stop_index_and_non_streaming_buffered_logprobs(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Verify stop_index propagation/suffix fallback and multi-step non-streaming logprob buffering."""
    rm, sm = native_mods
    ob = rm.SessionOutbox(16, 1 << 16, 1 << 18)
    coal = sm.FrameCoalescer(sm.CoalescerConfig())
    sink = DirectSessionSink(
        session_id=6, outbox=ob, ring_mod=rm, native_server=sm.DirectGrpcServer()
    )

    def _next_row() -> wire_codec.FrameRow:
        msg = coal.build_next_message(ob)
        assert msg.status == sm.CoalesceStatus.MESSAGE_READY and msg.is_frame
        rows = wire_codec.decode_frame(
            pb.session_pb2.ServerMessage.FromString(msg.wire_bytes).frame
        )
        assert len(rows) == 1
        assert ob.ack_bytes(msg.accounted_bytes)
        return rows[0]

    def _make_item(
        handle: int,
        toks: list[int],
        *,
        final: bool,
        reason: tllm.FinishReason,
        lps: list[float] | None = None,
        stop_index: int | None = None,
    ) -> DirectResponseItem:
        t_res = tllm.Result()
        t_res.is_final = t_res.is_sequence_final = final
        t_res.output_token_ids = [toks]
        t_res.finish_reasons = [reason]
        py_res = PyResult(prompt_len=2, max_new_tokens=8, return_log_probs=(lps is not None))
        if lps is not None:
            py_res.set_log_probs([lps], [sum(lps)])
        llm_res = LlmResult(t_res, py_res, is_final=final)
        if stop_index is not None:
            setattr(llm_res, "stop_index", stop_index)
        return DirectResponseItem(
            stream_id=sink.stream_id,
            handle=handle,
            client_id=handle,
            is_final=final,
            token_ids=(tuple(toks),),
            finish_reasons=(reason,),
            raw_response=LlmResponse(handle, result=llm_res, client_id=handle),
        )

    # 1. Explicit res.stop_index is preserved on STOP_SEQUENCE rows.
    m_exp = map_request_proto(
        pb.request_pb2.Request(
            handle=1,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(
                end_id=2,
                max_tokens=8,
                sequences=[
                    pb.common_pb2.TokenSeq(tokens=[90]),
                    pb.common_pb2.TokenSeq(tokens=[91]),
                ],
            ),
        )
    )
    sink.register_request(m_exp.meta, m_exp.generation_request)
    assert sink.try_push_batch(
        [_make_item(1, [91], final=True, reason=tllm.FinishReason.STOP_WORDS, stop_index=1)]
    )
    r_exp = _next_row()
    assert r_exp.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE and r_exp.stop_index == 1

    # 2. Missing res.stop_index falls back to smallest matching suffix across streaming steps.
    m_fb = map_request_proto(
        pb.request_pb2.Request(
            handle=2,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(
                end_id=2,
                max_tokens=8,
                sequences=[
                    pb.common_pb2.TokenSeq(tokens=[99]),
                    pb.common_pb2.TokenSeq(tokens=[20, 21]),
                    pb.common_pb2.TokenSeq(tokens=[21]),
                ],
            ),
        )
    )
    sink.register_request(m_fb.meta, m_fb.generation_request)
    assert sink.try_push_batch(
        [_make_item(2, [20], final=False, reason=tllm.FinishReason.NOT_FINISHED)]
    )
    r_fb1 = _next_row()
    assert r_fb1.stop_index == wire_codec.NO_STOP_INDEX
    assert sink.try_push_batch(
        [_make_item(2, [21], final=True, reason=tllm.FinishReason.STOP_WORDS)]
    )
    r_fb2 = _next_row()
    assert r_fb2.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE and r_fb2.stop_index == 1

    # 3. Non-streaming multi-step responses buffer per-step log_probs alongside tokens without OMIT_FIRST.
    m_ns = map_request_proto(
        pb.request_pb2.Request(
            handle=3,
            prompt_tokens=[10, 11],
            streaming=False,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
            output=pb.request_pb2.OutputOptions(logprobs=0),
        )
    )
    sink.register_request(m_ns.meta, m_ns.generation_request)
    assert sink.try_push_batch(
        [_make_item(3, [30], final=False, reason=tllm.FinishReason.NOT_FINISHED, lps=[-0.1])]
    )
    assert sink.try_push_batch(
        [_make_item(3, [31], final=False, reason=tllm.FinishReason.NOT_FINISHED, lps=[-0.2])]
    )
    assert sink.try_push_batch(
        [_make_item(3, [32], final=True, reason=tllm.FinishReason.END_ID, lps=[-0.3])]
    )
    r_ns = _next_row()
    assert list(r_ns.tokens) == [30, 31, 32]
    assert (r_ns.row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS) != 0
    assert (r_ns.row_flags & wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB) == 0
    assert r_ns.lp_sampled == pytest.approx([-0.1, -0.2, -0.3])

    # 4. Aggregated request with len(lp_seq) == len(tokens) - 1 must NOT set OMIT_FIRST_LOGPROB.
    m_mis = map_request_proto(
        pb.request_pb2.Request(
            handle=4,
            prompt_tokens=[10, 11],
            streaming=True,
            stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
            output=pb.request_pb2.OutputOptions(logprobs=0),
        )
    )
    sink.register_request(m_mis.meta, m_mis.generation_request)
    assert sink.try_push_batch(
        [_make_item(4, [40, 41], final=True, reason=tllm.FinishReason.END_ID, lps=[-0.5])]
    )
    r_mis = _next_row()
    assert (r_mis.row_flags & wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB) == 0
    assert (r_mis.row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS) == 0
