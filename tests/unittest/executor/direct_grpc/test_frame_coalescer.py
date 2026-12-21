# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for C++ Layer 1 FrameCoalescer (columnar wire parity, acks, splitting, dedup, stall)."""

from __future__ import annotations

import importlib
import time
from types import ModuleType

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def native_mods() -> tuple[ModuleType, ModuleType]:
    ring_mod: ModuleType | None = None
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
    if hasattr(svc_mod, "SessionOutbox") and hasattr(svc_mod, "StepRow"):
        ring_mod = svc_mod
    else:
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
    assert coal.stats(ob).dropped_duplicate_seq_final == 1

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
    assert not coal.is_stalled(ob)

    time.sleep(0.06)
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
