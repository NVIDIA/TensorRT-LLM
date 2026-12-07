# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for SessionService.Stream covering protocol request/output families."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import math
import struct
import sys
import types
from collections.abc import AsyncIterator, Sequence
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_executor_grpc_conftest"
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
DyingRequestHandle = _local_conftest.DyingRequestHandle
EngineDeadError = _local_conftest.EngineDeadError
FakeAsyncLLM = _local_conftest.FakeAsyncLLM
FakeLLM = _local_conftest.FakeLLM
FakeOutput = _local_conftest.FakeOutput
FakeRequestHandle = _local_conftest.FakeRequestHandle
FakeResult = _local_conftest.FakeResult
make_basic_request = _local_conftest.make_basic_request
make_raw_tensor_dict = _local_conftest.make_raw_tensor_dict
run_async = _local_conftest.run_async
running_server_channel = _local_conftest.running_server_channel

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec  # noqa: E402
from tensorrt_llm.executor.grpc import EngineGrpcServer  # noqa: E402

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class _DummyServicerContext:
    """Minimal servicer context stub for direct SessionServiceServicer stream calls."""

    def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
        return ()

    def cancelled(self) -> bool:
        return False

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        raise RuntimeError(f"aborted: {code} {details}")


_SESSION_RPC_TIMEOUT_SECONDS = 30.0


async def _open_session(
    stub: grpc_stubs.SessionServiceStub,
    *,
    major: int = 1,
    minor: int = 1,
    deliveries: list[int] | None = None,
    want_iteration_stats: bool = False,
    max_inline_tensor_bytes: int = 0,
    rpc_timeout: float = _SESSION_RPC_TIMEOUT_SECONDS,
) -> tuple[grpc.aio.StreamStreamCall, ProtoMessage]:
    call = stub.Stream(timeout=rpc_timeout)
    pref = pb.session_pb2.SessionPreferences(
        tensor_delivery=deliveries or [],
        max_inline_tensor_bytes=max_inline_tensor_bytes,
        want_iteration_stats=want_iteration_stats,
    )
    await call.write(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=major, minor=minor),
                frontend_label="pytest-client",
                want=pref,
            )
        )
    )
    first = await call.read()
    return call, first


async def _submit_requests(
    call: grpc.aio.StreamStreamCall,
    requests: Sequence[ProtoMessage],
) -> None:
    """Write a SubmitBatch message onto an open SessionService.Stream call."""
    await call.write(
        pb.session_pb2.ClientMessage(
            submit_batch=pb.session_pb2.SubmitBatch(requests=list(requests))
        )
    )


async def _collect_rows_until_done(
    call: grpc.aio.StreamStreamCall,
    *,
    expected_handles: int = 1,
    timeout: float | None = 3.0,
) -> tuple[list[wire_codec.FrameRow], list[ProtoMessage]]:
    """Read stream messages until ``expected_handles`` distinct handles emit REQUEST_DONE."""
    rows: list[wire_codec.FrameRow] = []
    rejected: list[ProtoMessage] = []
    done_handles: set[int] = set()
    while len(done_handles) < expected_handles:
        msg = (
            await asyncio.wait_for(call.read(), timeout=timeout)
            if timeout is not None
            else await call.read()
        )
        kind = msg.WhichOneof("payload")
        if kind == "submit_ack":
            rejected.extend(msg.submit_ack.rejected)
        elif kind == "frame":
            for ack in msg.frame.acks:
                rejected.extend(ack.rejected)
            for row in wire_codec.decode_frame(msg.frame):
                rows.append(row)
                if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                    done_handles.add(row.handle)
    return rows, rejected


async def _close_session_and_expect_eof(
    call: grpc.aio.StreamStreamCall,
    *,
    timeout: float | None = None,
) -> None:
    """Half-close a SessionService.Stream call and assert the server responds with EOF."""
    await call.done_writing()
    eof = (
        await asyncio.wait_for(call.read(), timeout=timeout)
        if timeout is not None
        else await call.read()
    )
    assert eof == grpc.aio.EOF


def test_handshake_version_negotiation_and_major_mismatch() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "m1") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)

            # Major != 1 -> FAILED_PRECONDITION
            call = stub.Stream(timeout=_SESSION_RPC_TIMEOUT_SECONDS)
            await call.write(
                pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=2, minor=0)
                    )
                )
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await call.read()
            assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION

            # First message not SessionOpen -> INVALID_ARGUMENT
            call2 = stub.Stream(timeout=_SESSION_RPC_TIMEOUT_SECONDS)
            await call2.write(
                pb.session_pb2.ClientMessage(progress=pb.session_pb2.Progress(consumed_frame_seq=0))
            )
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await call2.read()
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            # Valid v1.0 client negotiates effective_minor=0 and strips v1.1-only capabilities.
            call3, first3 = await _open_session(stub, major=1, minor=0)
            assert first3.WhichOneof("payload") == "accepted"
            assert first3.accepted.version.major == 1
            assert first3.accepted.version.minor == 0
            assert first3.accepted.capabilities.mm.image_routing_version == 0
            assert first3.accepted.session_id >= 1
            assert first3.accepted.limits.max_rows_per_frame > 0
            assert first3.accepted.limits.progress_interval_ms > 0
            assert first3.accepted.host_clock_ns > 0
            await _close_session_and_expect_eof(call3)

            # Valid v1.5 client negotiates effective_minor=1 (min(5, 1)).
            call4, first4 = await _open_session(stub, major=1, minor=5)
            assert first4.accepted.version.minor == 1
            assert first4.accepted.capabilities.mm.image_routing_version == 1
            await _close_session_and_expect_eof(call4)

    run_async(_run())


def test_explicit_request_handle_presence_zero_and_no_reuse() -> None:
    """Explicit Request.handle: unset handle rejected, handle=0 accepted, handle reuse rejected."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "m-handles") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, first = await _open_session(stub)
            assert first.WhichOneof("payload") == "accepted"

            # 1) Unset handle is rejected while handle=0 is accepted in the same batch.
            req_unset = make_basic_request(handle=None, max_tokens=1, streaming=False)
            req_zero = make_basic_request(handle=0, max_tokens=1, streaming=False)
            await _submit_requests(call, [req_unset, req_zero])

            rows_1, rejected_1 = await _collect_rows_until_done(call, expected_handles=1)
            assert any(
                row.handle == 0 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
                for row in rows_1
            )
            assert len(rejected_1) == 1
            assert rejected_1[0].error.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            assert rejected_1[0].error.field == "handle"

            # 2) Reusing handle=0 after REQUEST_DONE must be rejected with DUPLICATE_HANDLE.
            req_reuse = make_basic_request(handle=0, max_tokens=1, streaming=False)
            await _submit_requests(call, [req_reuse])
            ack_msg = await asyncio.wait_for(call.read(), timeout=3.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 1
            assert ack_msg.submit_ack.rejected[0].handle == 0
            assert (
                ack_msg.submit_ack.rejected[0].error.code
                == pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE
            )

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_submit_ack_ordering_and_mixed_batch_with_rejections() -> None:
    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        async with running_server_channel(llm, "m-mix") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, first = await _open_session(stub)
            assert first.WhichOneof("payload") == "accepted"

            # Mixed batch: AGGREGATED + CONTEXT_ONLY + invalid (missing end_id) + duplicate handle
            req_agg = make_basic_request(handle=1, streaming=True, max_tokens=2)
            req_ctx = make_basic_request(
                handle=2,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=(1 << 41) + 7,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
            )
            req_bad = pb.request_pb2.Request(
                handle=3, prompt_tokens=[1, 2], stop=pb.request_pb2.StopParams()
            )
            req_dup = make_basic_request(handle=1, max_tokens=2)

            await _submit_requests(call, [req_agg, req_ctx, req_bad, req_dup])

            ack_seen = False
            seen_rows_before_ack = False
            rows_by_handle: dict[int, list[wire_codec.FrameRow]] = {1: [], 2: []}
            done_handles: set[int] = set()

            while len(done_handles) < 2:
                msg = await call.read()
                assert msg != grpc.aio.EOF
                kind = msg.WhichOneof("payload")
                if kind == "submit_ack":
                    ack = msg.submit_ack
                    assert ack.batch_seq == 1
                    assert {r.handle: r.error.code for r in ack.rejected} == {
                        3: pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        1: pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                    }
                    ack_seen = True
                elif kind == "frame":
                    fr = msg.frame
                    if fr.acks:
                        ack_seen = True
                        ack = fr.acks[0]
                        assert ack.batch_seq == 1
                    if not ack_seen:
                        seen_rows_before_ack = True
                    for r in wire_codec.decode_frame(fr):
                        assert r.handle in (1, 2)
                        rows_by_handle[r.handle].append(r)
                        if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            done_handles.add(r.handle)

            assert ack_seen is True
            assert seen_rows_before_ack is False  # Strict SubmitAck-before-rows ordering invariant.

            # Handle 2 (CONTEXT_ONLY) ended with CONTEXT_DONE + unsigned SignedHandoff.
            ctx_rows = rows_by_handle[2]
            assert len(ctx_rows) == 1
            assert ctx_rows[0].finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
            assert ctx_rows[0].tokens == []
            assert ctx_rows[0].extra is not None
            assert ctx_rows[0].extra.HasField("handoff")
            assert ctx_rows[0].extra.handoff.mac == b""
            ho = wire_codec.verify_and_unpack_handoff(ctx_rows[0].extra.handoff)
            assert ho.disagg_request_id == (1 << 41) + 7
            assert ho.ctx_endpoint == "tcp://127.0.0.1:9500"
            assert list(ho.first_gen_tokens) == [42]

            # Now send GENERATION_ONLY using that exact SignedHandoff.
            req_gen = make_basic_request(
                handle=20,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                streaming=False,
                max_tokens=2,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=ho.disagg_request_id,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    handoff=ctx_rows[0].extra.handoff,
                    prefill_usage=ctx_rows[0].extra.final_info.prefill_usage,
                ),
            )
            await _submit_requests(call, [req_gen])

            all_gen_rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)
            gen_rows = [r for r in all_gen_rows if r.handle == 20]
            assert len(gen_rows) == 1
            assert gen_rows[0].tokens == [10, 11]
            # Verify FakeLLM received mapped DisaggregatedParams on gen leg.
            gen_call = llm.submitted_calls[-1]
            assert gen_call["disaggregated_params"].request_type == "generation_only"
            assert gen_call["disaggregated_params"].ctx_info_endpoint == "tcp://127.0.0.1:9500"
            assert gen_call["disaggregated_params"].first_gen_tokens == [42]

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_columnar_frame_stop_index_beam_replace_from_and_n_gt_1() -> None:
    async def _run() -> None:
        llm = FakeLLM(max_beam_width=2)

        def _handler(inputs: dict[str, list[int]], **kwargs: object) -> FakeRequestHandle:
            sp = kwargs["sampling_params"]
            if getattr(sp, "use_beam_search", False):
                # Step 1: 2 beams [100], [200]; Step 2: beam 0 replaces from index 0 with [200, 201].
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=1,
                            decoding_iter=1,
                            avg_decoded_tokens_per_iter=1.0,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[100],
                                    replace_from=0,
                                    cumulative_logprob=-0.5,
                                    logprobs=[{100: {"logprob": -0.5, "rank": 1}}],
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[200],
                                    replace_from=0,
                                    cumulative_logprob=-0.6,
                                    logprobs=[{200: {"logprob": -0.6, "rank": 2}}],
                                ),
                            ],
                        ),
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=2,
                            decoding_iter=2,
                            avg_decoded_tokens_per_iter=1.5,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[200, 201],
                                    replace_from=0,
                                    finish_reason="length",
                                    cumulative_logprob=-0.9,
                                    logprobs=[
                                        {200: {"logprob": -0.4, "rank": 1}},
                                        {201: {"logprob": -0.5, "rank": 1}},
                                    ],
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[100, 102],
                                    replace_from=0,
                                    finish_reason="length",
                                    cumulative_logprob=-1.2,
                                    logprobs=[
                                        {100: {"logprob": -0.5, "rank": 1}},
                                        {102: {"logprob": -0.7, "rank": 3}},
                                    ],
                                ),
                            ],
                        ),
                    ]
                )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[11, 50, 51],
                                finish_reason="stop",
                                cumulative_logprob=-0.3,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-beam") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _ = await _open_session(stub)

            # 1) Beam request (beam_width=2).
            req_beam = make_basic_request(
                handle=10,
                streaming=True,
                max_tokens=2,
                sampling=pb.request_pb2.SamplingParams(beam_width=2),
                output=pb.request_pb2.OutputOptions(logprobs=0, logprob_rank=True),
            )
            await _submit_requests(call, [req_beam])
            beam_rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)

            assert len(beam_rows) == 4
            assert all(r.replace_from == 0 for r in beam_rows)
            assert {r.seq for r in beam_rows} == {0, 1}
            final_b0 = [
                r for r in beam_rows if r.seq == 0 and (r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
            ][0]
            assert final_b0.tokens == [200, 201]
            assert final_b0.lp_rank == [1, 1]
            assert final_b0.row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS
            assert final_b0.row_flags & wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
            assert final_b0.cum_logprob == pytest.approx(-0.9)
            assert final_b0.avg_decoded_tokens_per_iter is not None
            assert math.isclose(final_b0.avg_decoded_tokens_per_iter, 1.5, rel_tol=1e-6)

            await _close_session_and_expect_eof(call)

        # Stop sequence + n>1 test on max_beam_width=1 engine.
        llm2 = FakeLLM(max_beam_width=1)

        def _handler2(inputs: dict[str, list[int]], **kwargs: object) -> FakeRequestHandle:
            sp = kwargs["sampling_params"]
            if int(getattr(sp, "n", 1) or 1) > 1:
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=1,
                            decoding_iter=1,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[11, 12],
                                    finish_reason="length",
                                    cumulative_logprob=-0.4,
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[21, 22],
                                    finish_reason="length",
                                    cumulative_logprob=-0.2,
                                ),
                            ],
                        )
                    ]
                )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[11, 50, 51], finish_reason="stop")],
                    )
                ]
            )

        llm2.custom_handler = _handler2
        async with running_server_channel(llm2, "m-stop") as (_s2, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _ = await _open_session(stub)

            req_stop = make_basic_request(
                handle=1,
                streaming=False,
                max_tokens=5,
                stop=pb.request_pb2.StopParams(
                    end_id=2,
                    max_tokens=5,
                    sequences=[
                        pb.common_pb2.TokenSeq(tokens=[99]),
                        pb.common_pb2.TokenSeq(tokens=[50, 51]),  # index 1
                        pb.common_pb2.TokenSeq(tokens=[51]),  # index 2 (also matches)
                    ],
                ),
            )
            req_n2 = make_basic_request(
                handle=2,
                streaming=False,
                max_tokens=2,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2, temperature=0.8),
            )
            await _submit_requests(call, [req_stop, req_n2])
            all_rows, _ = await _collect_rows_until_done(call, expected_handles=2, timeout=None)
            rows_1 = [r for r in all_rows if r.handle == 1]
            rows_2 = [r for r in all_rows if r.handle == 2]

            assert len(rows_1) == 1
            assert rows_1[0].tokens == [11, 50, 51]  # NOT stripped!
            assert rows_1[0].finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
            assert rows_1[0].stop_index == 1  # minimum matching index among {1, 2}
            assert rows_1[0].extra is not None
            assert rows_1[0].extra.final_info.usage.completion_tokens == 3

            assert len(rows_2) == 2
            assert {r.seq for r in rows_2} == {0, 1}
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_prompt_logprobs_chunking_tensors_timing_and_spec_stats() -> None:
    async def _run() -> None:
        llm = FakeLLM(vocab_size=64, max_seq_len=256)
        llm.args.return_perf_metrics = True

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            ptoks = inputs["prompt_token_ids"]
            # Large prompt_logprobs list (top-4 per token) to trigger chunking under small max_frame_bytes.
            plp = [
                {
                    t: {"logprob": -0.2, "rank": 1},
                    (t + 1) % 64: {"logprob": -1.1, "rank": 2},
                    (t + 2) % 64: {"logprob": -2.2, "rank": 3},
                    (t + 3) % 64: {"logprob": -3.3, "rank": 4},
                }
                for t in ptoks
            ]
            ctx_logits = make_raw_tensor_dict(
                pb.common_pb2.DTYPE_F32, [len(ptoks), 4], [0.1] * (len(ptoks) * 4)
            )
            gen_step_1 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [1.0, 2.0, 3.0, 4.0])
            gen_step_2 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [5.0, 6.0, 7.0, 8.0])
            routed = make_raw_tensor_dict(
                pb.common_pb2.DTYPE_I16, [4, 2], [0, 1, 2, 3, -1, -1, 1, 0]
            )
            tb = {
                "steps": [
                    {
                        "iter": 1,
                        "forward_start_us": 10,
                        "forward_end_us": 50,
                        "sample_start_us": 50,
                        "sample_end_us": 60,
                        "token_us": 60,
                        "gpu_forward_ms": 0.04,
                    }
                ],
                "ctx_gpu_forward_ms": 0.12,
            }
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        cached_tokens=2,
                        avg_decoded_tokens_per_iter=1.0,
                        context_logits=ctx_logits,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10],
                                prompt_logprobs=plp,
                                logprobs=[
                                    {
                                        10: {"logprob": -0.1, "rank": 1},
                                        11: {"logprob": -0.9, "rank": 2},
                                    }
                                ],
                                generation_logits_diff=gen_step_1,
                                cached_tokens=2,
                                decoding_iter=1,
                            )
                        ],
                    ),
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=2,
                        decoding_iter=2,
                        cached_tokens=2,
                        avg_decoded_tokens_per_iter=1.25,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11],
                                finish_reason="length",
                                logprobs=[
                                    {
                                        10: {"logprob": -0.1, "rank": 1},
                                        11: {"logprob": -0.9, "rank": 2},
                                    },
                                    {
                                        11: {"logprob": -0.3, "rank": 1},
                                        12: {"logprob": -1.2, "rank": 2},
                                    },
                                ],
                                generation_logits_diff=gen_step_2,
                                routed_experts=routed,
                                time_breakdown=tb,
                                _spec_dec_counters={
                                    "drafted_per_pos": [2, 1],
                                    "accepted_per_pos": [2, 0],
                                    "total_drafted": 3,
                                    "total_accepted": 2,
                                },
                                cached_tokens=2,
                                decoding_iter=2,
                                diag={"note": "ok"},
                            )
                        ],
                    ),
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-rich",
            limits_overrides={"max_frame_bytes": 1200, "max_inline_tensor_bytes": 128},
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            blob_stub = grpc_stubs.BlobServiceStub(ch)
            call, acc = await _open_session(
                stub,
                deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            session_id = acc.accepted.session_id

            prompt_toks = [i % 60 for i in range(40)]
            req = make_basic_request(
                handle=5,
                prompt_tokens=prompt_toks,
                streaming=True,
                max_tokens=2,
                output=pb.request_pb2.OutputOptions(
                    logprobs=2,
                    logprob_rank=True,
                    prompt_logprobs=4,
                    tensors=pb.request_pb2.TensorOutputRequest(
                        context_logits=True,
                        generation_logits=True,
                        routed_experts=True,
                    ),
                    metrics=pb.request_pb2.MetricsRequest(
                        perf=True, time_breakdown=True, decoding_stats=True
                    ),
                ),
            )
            await _submit_requests(call, [req])

            rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)

            # Verify PromptLogprobs was chunked across > 1 chunks and covers all 40 positions.
            plp_chunks = [
                r.extra.prompt_info.prompt_logprobs
                for r in rows
                if r.extra is not None
                and r.extra.HasField("prompt_info")
                and r.extra.prompt_info.HasField("prompt_logprobs")
            ]
            assert len(plp_chunks) >= 2
            assert sum(c.count for c in plp_chunks) == 40
            assert all(c.has_more is True for c in plp_chunks[:-1])
            assert plp_chunks[-1].has_more is False
            expected_start = 0
            for c in plp_chunks:
                assert c.start == expected_start
                expected_start += c.count

            # Verify streaming generation_logits append-only segment on RowExtra.tensors[].
            gen_tensors = [
                out_tensor
                for r in rows
                if r.extra is not None
                for out_tensor in r.extra.tensors
                if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS
            ]
            assert len(gen_tensors) == 2
            assert gen_tensors[0].HasField("ref")
            assert gen_tensors[0].token_range.begin == 0 and gen_tensors[0].token_range.end == 1
            assert not gen_tensors[1].HasField("ref")
            assert gen_tensors[1].token_range.begin == 1 and gen_tensors[1].token_range.end == 2

            # Fetch the accumulated append-only generation_logits blob via BlobService.
            seg_blob_id = gen_tensors[0].ref.blob.blob_id
            fetched = bytearray()
            async for c in blob_stub.FetchBlob(
                pb.control_pb2.FetchBlobRequest(session_id=session_id, blob_id=seg_blob_id)
            ):
                fetched.extend(c.data)
            vals = list(struct.unpack("<8f", bytes(fetched)))
            assert vals == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

            # Verify FinalInfo: usage, timing (no queue_us), time_breakdown, spec, routed_experts, diag.
            final_row = [r for r in rows if r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL][0]
            assert final_row.row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS
            assert final_row.avg_decoded_tokens_per_iter is not None
            assert math.isclose(final_row.avg_decoded_tokens_per_iter, 1.25, rel_tol=1e-6)
            assert final_row.extra is not None
            fi = final_row.extra.final_info
            assert fi.usage.prompt_tokens == 40
            assert fi.usage.completion_tokens == 2
            assert fi.usage.cached_tokens == 2
            assert fi.decoding.decoding_iter == 2
            assert fi.spec.total_drafted == 3 and fi.spec.total_accepted == 2
            assert fi.HasField("timing") and fi.timing.host_accept_ns > 0
            assert "queue_us" not in fi.timing.DESCRIPTOR.fields_by_name
            assert fi.HasField("time_breakdown") and len(fi.time_breakdown.steps) == 1
            assert any(
                t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS for t in fi.tensors
            )
            assert fi.diag.ext_namespace == "diag"

            await _close_session_and_expect_eof(call)
            # Session close automatically releases all session blobs!
            assert server.blob_store.session_used_bytes(session_id) == 0

    run_async(_run())


def test_cancel_batch_single_and_all() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        gate = asyncio.Event()
        handles_created: list[FakeRequestHandle] = []

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            h = FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        outputs=[FakeOutput(index=0, token_ids=[10])],
                    ),
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=2,
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[10, 11], finish_reason="length")],
                    ),
                ],
                gate=gate,
            )
            handles_created.append(h)
            return h

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-cancel") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _ = await _open_session(stub)

            await _submit_requests(
                call,
                [
                    make_basic_request(handle=1),
                    make_basic_request(handle=2),
                    make_basic_request(handle=3),
                ],
            )
            ack_msg = await call.read()
            assert ack_msg.WhichOneof("payload") == "submit_ack"

            # Cancel handle 1 specifically (plus an unknown handle 999 -> idempotent no-op).
            await call.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(
                        cancels=[
                            pb.session_pb2.CancelItem(
                                handle=1,
                                reason=pb.common_pb2.CANCEL_REASON_STOP_STRING,
                            ),
                            pb.session_pb2.CancelItem(
                                handle=999,
                                reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                            ),
                        ]
                    )
                )
            )

            # Cancel remaining with all=True.
            await call.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(
                        all=True,
                        all_reason=pb.common_pb2.CANCEL_REASON_DEADLINE,
                    )
                )
            )

            all_rows, _ = await _collect_rows_until_done(call, expected_handles=3, timeout=None)
            cancelled_rows = {
                r.handle: r for r in all_rows if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            }

            assert cancelled_rows[1].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert cancelled_rows[1].extra is not None
            assert (
                cancelled_rows[1].extra.final_info.cancel_reason
                == pb.common_pb2.CANCEL_REASON_STOP_STRING
            )
            assert cancelled_rows[2].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert cancelled_rows[2].extra is not None
            assert (
                cancelled_rows[2].extra.final_info.cancel_reason
                == pb.common_pb2.CANCEL_REASON_DEADLINE
            )
            assert cancelled_rows[3].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert all(h.aborted for h in handles_created)

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_progress_coalescing_soft_overload_hard_cutoff_and_notice_barrier() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "m-bp",
            limits_overrides={
                "merge_unconsumed_frames": 2,
                "merge_unconsumed_bytes": 200,
                "session_soft_unconsumed_bytes": 400,
                "session_hard_unconsumed_bytes": 1200,
                "session_stall_timeout_ms": 60_000,
            },
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub, want_iteration_stats=True)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            # Trigger backlog coalescing state artificially (unconsumed_frames > 2).
            sess.emitted_frame_seq = 5
            sess.consumed_frame_seq = 0
            r1 = wire_codec.FrameRow(handle=1, tokens=[1], avg_decoded_tokens_per_iter=1.5)
            r2 = wire_codec.FrameRow(handle=2, tokens=[2], avg_decoded_tokens_per_iter=None)
            r3 = wire_codec.FrameRow(handle=3, tokens=[3], avg_decoded_tokens_per_iter=2.0)
            sess.enqueue_rows([r1], iter_no=10)
            sess.enqueue_rows([r2], iter_no=11)
            sess.enqueue_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                    message="barrier",
                )
            )
            sess.enqueue_rows([r3], iter_no=12)

            # First message: coalesced Frame covering iter 10..11 (rows 1 & 2), stopping BEFORE notice.
            m1 = await call.read()
            assert m1.WhichOneof("payload") == "frame"
            assert m1.frame.iter_first == 10 and m1.frame.iter_last == 11
            dec1 = wire_codec.decode_frame(m1.frame)
            assert [r.handle for r in dec1] == [1, 2]
            assert dec1[0].avg_decoded_tokens_per_iter == pytest.approx(1.5)
            assert dec1[1].avg_decoded_tokens_per_iter is None

            # Second message: the SessionNotice barrier itself.
            m2 = await call.read()
            assert m2.WhichOneof("payload") == "notice"
            assert m2.notice.message == "barrier"

            # Third message: Frame after barrier containing row 3.
            m3 = await call.read()
            assert m3.WhichOneof("payload") == "frame"
            dec3 = wire_codec.decode_frame(m3.frame)
            assert [r.handle for r in dec3] == [3]
            assert dec3[0].avg_decoded_tokens_per_iter == pytest.approx(2.0)

            # Soft watermark test.
            sess.unacked_frames.append((sess.emitted_frame_seq, 600))
            sess.unacked_bytes += 600
            await _submit_requests(call, [make_basic_request(handle=50)])
            ack_msg = await call.read()
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 1
            assert ack_msg.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_OVERLOADED

            # Send Progress -> clears unacked_bytes and lets IterationStats + LoraSetChanged flow.
            await call.write(
                pb.session_pb2.ClientMessage(
                    progress=pb.session_pb2.Progress(consumed_frame_seq=sess.emitted_frame_seq)
                )
            )
            await asyncio.sleep(0.05)
            assert sess.unacked_bytes == 0

            server.control_servicer.record_iteration_stat({"iter": 99, "numActiveRequests": 1})
            server.session_servicer.broadcast_lora_set_changed(
                pb.common_pb2.LoraSetChanged(removed=[7])
            )
            seen_kinds: set[str] = set()
            for _ in range(2):
                m = await call.read()
                seen_kinds.add(m.WhichOneof("payload"))
            assert seen_kinds == {"iteration_stats", "lora_set_changed"}

            # Hard watermark test: push unacked_bytes > hard (1200) -> stream aborts UNAVAILABLE.
            sess.unacked_bytes = 2000
            sess.outbox_event.set()
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await call.read()
            assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE

    run_async(_run())


def test_session_disconnect_cancels_inflight_and_releases_blobs() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        gate = asyncio.Event()
        created: list[FakeRequestHandle] = []

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            h = FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[1], finish_reason="length")],
                    )
                ],
                gate=gate,
            )
            created.append(h)
            return h

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-disc") as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            server.blob_store.put_blob(sid, b"session-owned-blob")
            assert server.blob_store.session_used_bytes(sid) > 0

            await _submit_requests(call, [make_basic_request(handle=1)])
            ack_msg = await call.read()
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(created) == 1

            # Abruptly cancel the gRPC stream.
            call.cancel()
            await asyncio.sleep(0.1)

            assert created[0].aborted is True
            assert server.blob_store.session_used_bytes(sid) == 0
            assert server.session_servicer.total_inflight_handles() == 0

    run_async(_run())


def test_guided_all_6_kinds_logits_proc_and_lora_ondemand_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        captured: list[tuple[dict[str, object], dict[str, object]]] = []

        def _handler(inputs: dict[str, list[int]], **kwargs: object) -> FakeRequestHandle:
            captured.append((dict(inputs), dict(kwargs)))
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[7], finish_reason="length")],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-guided",
            logits_processor_registry={"custom_bias": lambda *_a, **_kw: None},
        ) as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            guided_cases = [
                pb.request_pb2.GuidedDecoding(json_schema='{"type":"object"}'),
                pb.request_pb2.GuidedDecoding(json_object=True),
                pb.request_pb2.GuidedDecoding(regex="[a-z]+"),
                pb.request_pb2.GuidedDecoding(ebnf_grammar="root ::= 'ok'"),
                pb.request_pb2.GuidedDecoding(structural_tag='{"type":"tag"}'),
                pb.request_pb2.GuidedDecoding(
                    choice=pb.request_pb2.ChoiceList(choices=["alpha", "beta"])
                ),
            ]
            reqs = []
            for idx, g in enumerate(guided_cases, start=1):
                reqs.append(
                    make_basic_request(
                        handle=idx,
                        guided=g,
                        logits_processors=["custom_bias"],
                        lora=(
                            pb.request_pb2.LoraRef(
                                adapter_id=501,
                                name="ondemand-lora",
                                path="/models/lora501",
                                format=pb.common_pb2.LORA_FORMAT_HF,
                            )
                            if idx == 1
                            else None
                        ),
                    )
                )
            await _submit_requests(call, reqs)

            done_handles: set[int] = set()
            saw_lora_added = False
            saw_ack = False
            while len(done_handles) < len(guided_cases):
                msg = await call.read()
                kind = msg.WhichOneof("payload")
                if kind == "submit_ack":
                    saw_ack = True
                    assert len(msg.submit_ack.rejected) == 0
                elif kind == "lora_set_changed":
                    if any(a.adapter_id == 501 for a in msg.lora_set_changed.added):
                        saw_lora_added = True
                elif kind == "frame":
                    if msg.frame.acks:
                        saw_ack = True
                        assert len(msg.frame.acks[0].rejected) == 0
                    for delta in msg.frame.lora_set_changed:
                        if any(a.adapter_id == 501 for a in delta.added):
                            saw_lora_added = True
                    for r in wire_codec.decode_frame(msg.frame):
                        if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            done_handles.add(r.handle)

            assert saw_ack is True
            assert saw_lora_added is True
            assert len(captured) == 6
            gparams = [getattr(kw["sampling_params"], "guided_decoding") for _, kw in captured]
            assert gparams[0].json == '{"type":"object"}'
            assert gparams[1].json_object is True
            assert gparams[2].regex == "[a-z]+"
            assert gparams[3].grammar == "root ::= 'ok'"
            assert gparams[4].structural_tag == '{"type":"tag"}'
            assert gparams[5].regex == "^(alpha|beta)$"
            assert getattr(captured[0][1]["lora_request"], "lora_path") == "/models/lora501"
            await call.done_writing()

    run_async(_run())


def test_preprocessed_multimodal_blob_and_shm_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        captured_inputs: list[dict[str, object]] = []

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            captured_inputs.append(dict(inputs))
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[12], finish_reason="length")],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-mm-pre", enable_shm=True) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            blob_stub = grpc_stubs.BlobServiceStub(ch)
            call, acc = await _open_session(
                stub,
                deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            sid = acc.accepted.session_id

            pixel_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)

            async def _up() -> AsyncIterator[ProtoMessage]:
                yield pb.control_pb2.UploadBlobRequest(
                    header=pb.control_pb2.UploadBlobHeader(
                        session_id=sid, total_size=len(pixel_bytes)
                    )
                )
                yield pb.control_pb2.UploadBlobRequest(chunk=pixel_bytes)

            up_resp = await blob_stub.UploadBlob(_up())

            emb_bytes = struct.pack("<2f", 5.5, 6.5)
            shm_loc = wire_codec.write_shm_bytes(emb_bytes)
            shm_path = wire_codec._shm_path_for_name(shm_loc.name)
            server.blob_store.register_shm(sid, shm_loc, handle=1)

            mm = pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
                items=[
                    pb.request_pb2.MultimodalItem(
                        hash=b"\x01" * 32,
                        uuid="mm-item-0",
                        position=1,
                        length=2,
                    )
                ],
                model_inputs=[
                    pb.request_pb2.ModelInput(
                        path="image.pixel_values",
                        tensor=pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_F32,
                            shape=[2, 2],
                            blob=up_resp.blob,
                        ),
                    ),
                    pb.request_pb2.ModelInput(
                        path="image.grid_thw",
                        i64_list=pb.common_pb2.I64List(values=[1, 2, 2]),
                    ),
                    pb.request_pb2.ModelInput(
                        path="image.is_cropped",
                        bool_value=True,
                    ),
                ],
                embeddings=[
                    pb.request_pb2.PrecomputedEmbedding(
                        item_index=0,
                        tensor=pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_F32,
                            shape=[1, 2],
                            shm=shm_loc,
                        ),
                    )
                ],
                item_metadata=pb.request_pb2.MultimodalItemMetadata(
                    item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                    encoder_token_lengths=pb.common_pb2.U32List(values=[2]),
                ),
            )
            req = make_basic_request(handle=1, prompt_tokens=[1, 2, 3, 4], mm=mm)
            await _submit_requests(call, [req])
            await _collect_rows_until_done(call, expected_handles=1, timeout=None)

            assert len(captured_inputs) == 1
            mm_data = captured_inputs[0]["multi_modal_data"]
            assert isinstance(mm_data, dict)
            model_inputs = mm_data["model_inputs"]
            assert isinstance(model_inputs, dict)
            pv = model_inputs["image.pixel_values"]
            if isinstance(pv, dict):
                assert pv["raw_bytes"] == pixel_bytes
            else:
                assert wire_codec.tensor_to_raw_bytes(pv)[2] == pixel_bytes
            assert model_inputs["image.grid_thw"] == [1, 2, 2]
            assert model_inputs["image.is_cropped"] is True
            embeddings = mm_data["embeddings"]
            assert isinstance(embeddings, dict)
            emb0 = embeddings[0]
            if isinstance(emb0, dict):
                assert emb0["raw_bytes"] == emb_bytes
            else:
                assert wire_codec.tensor_to_raw_bytes(emb0)[2] == emb_bytes
            item_meta = mm_data["item_metadata"]
            assert isinstance(item_meta, dict)
            assert item_meta["item_refs"] == [("image", 0)]

            await call.done_writing()
            await asyncio.sleep(0.05)
            assert not shm_path.exists()
            assert server.blob_store.session_used_bytes(sid) == 0

    run_async(_run())


def test_session_stall_timeout_and_mark_engine_dead() -> None:
    async def _run() -> None:
        llm1 = FakeLLM()
        async with running_server_channel(
            llm1,
            "m-stall",
            limits_overrides={
                "merge_unconsumed_bytes": 100,
                "session_soft_unconsumed_bytes": 500,
                "session_hard_unconsumed_bytes": 10_000,
                "session_stall_timeout_ms": 80,
            },
        ) as (server1, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sess = server1.session_servicer._sessions[acc.accepted.session_id]
            sess.emitted_frame_seq = 1
            sess.unacked_bytes = 250  # > merge (100), < hard (10000)
            sess.outbox_event.set()
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await call.read()
            assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE

        llm2 = FakeLLM()
        gate = asyncio.Event()
        llm2.custom_handler = lambda inputs, **_kw: FakeRequestHandle(
            [
                FakeResult(
                    prompt_token_ids=inputs["prompt_token_ids"],
                    finished=True,
                    outputs=[FakeOutput(index=0, token_ids=[1], finish_reason="length")],
                )
            ],
            gate=gate,
        )
        async with running_server_channel(llm2, "m-dead") as (server2, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            ctrl = grpc_stubs.ControlServiceStub(ch)
            call, _acc = await _open_session(stub)
            await _submit_requests(call, [make_basic_request(handle=42)])
            ack = await call.read()
            assert ack.WhichOneof("payload") == "submit_ack"

            server2.mark_engine_dead("simulated GPU Xid fatal")

            m1 = await call.read()
            assert m1.WhichOneof("payload") == "frame"
            rows = wire_codec.decode_frame(m1.frame)
            assert len(rows) == 1
            assert rows[0].handle == 42
            assert rows[0].finish == pb.common_pb2.FINISH_REASON_ERROR
            assert rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            assert rows[0].extra is not None
            assert rows[0].extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
            assert rows[0].extra.error.engine_fatal is True

            m2 = await call.read()
            assert m2.WhichOneof("payload") == "notice"
            assert m2.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD

            h = await ctrl.Health(pb.control_pb2.HealthRequest())
            assert h.state == pb.control_pb2.HEALTH_STATE_DEAD

    run_async(_run())


def test_disagg_generation_first_and_n_gt_1_rejection_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        captured_disagg: list[object] = []

        def _handler(inputs: dict[str, list[int]], **kwargs: object) -> FakeRequestHandle:
            dp = kwargs.get("disaggregated_params")
            captured_disagg.append(dp)
            ptoks = inputs["prompt_token_ids"]
            if dp is not None and getattr(dp, "request_type", None) == "context_only":
                out_dp = types.SimpleNamespace(
                    request_type="context_only",
                    disagg_request_id=getattr(dp, "disagg_request_id"),
                    ctx_request_id=9001,
                    ctx_dp_rank=0,
                    ctx_info_endpoint="tcp://10.0.0.2:7001",
                    opaque_state=b"gen-first-opaque",
                    first_gen_tokens=[],
                    draft_tokens=[],
                    schedule_style=1,  # GENERATION_FIRST
                )
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=ptoks,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[],
                                    finish_reason=None,
                                    disaggregated_params=out_dp,
                                )
                            ],
                        )
                    ]
                )
            out_dp = types.SimpleNamespace(
                ctx_usage={"prompt_tokens": len(ptoks), "cached_tokens": 2}
            )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[88, 89],
                                finish_reason="length",
                                disaggregated_params=out_dp,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-genfirst") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            req_ctx = make_basic_request(
                handle=1,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=777001,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
                ),
            )
            req_bad_n2 = make_basic_request(
                handle=2,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2),
                disagg=pb.request_pb2.DisaggParams(
                    request_id=777002,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
            )
            await _submit_requests(call, [req_ctx, req_bad_n2])

            handoff = None
            rejected: list[ProtoMessage] | None = None
            while handoff is None or rejected is None:
                msg = await call.read()
                kind = msg.WhichOneof("payload")
                if kind == "submit_ack":
                    rejected = list(msg.submit_ack.rejected)
                elif kind == "frame":
                    if msg.frame.acks:
                        rejected = list(msg.frame.acks[0].rejected)
                    for r in wire_codec.decode_frame(msg.frame):
                        if r.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE:
                            assert r.extra is not None
                            handoff = r.extra.handoff

            assert len(rejected) == 1
            assert rejected[0].handle == 2
            assert rejected[0].error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG

            parsed_ho = pb.disagg_pb2.KvHandoff()
            parsed_ho.ParseFromString(handoff.handoff_bytes)
            assert parsed_ho.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST

            req_gen = make_basic_request(
                handle=3,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                disagg=pb.request_pb2.DisaggParams(handoff=handoff),
            )
            await _submit_requests(call, [req_gen])
            gen_rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)
            assert gen_rows[0].extra is not None
            assert gen_rows[0].extra.prompt_info.HasField("prefill_usage")
            assert gen_rows[0].extra.prompt_info.prefill_usage.cached_tokens == 2
            assert gen_rows[0].tokens == [88, 89]
            await call.done_writing()

    run_async(_run())


def test_lora_ondemand_overflow_and_ack_ordering_and_subagent_trusted_channel() -> None:
    """Verify SubmitAck-before-LoraSetChanged ordering, LoRA overflow rejection, and trusted subagent_affinity_id."""

    async def _run() -> None:
        llm = FakeLLM(lora_max=1, disagg_backend="nixl", enable_attention_dp=True)
        llm.args.attention_dp_config = types.SimpleNamespace(
            kv_cache_routing_conversation_affinity=True
        )
        async with running_server_channel(llm, "m-lora-auth") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            req1 = make_basic_request(
                handle=1,
                lora=pb.request_pb2.LoraRef(adapter_id=101, name="l1", path="/tmp/l1"),
            )
            req2 = make_basic_request(
                handle=2,
                lora=pb.request_pb2.LoraRef(adapter_id=102, name="l2", path="/tmp/l2"),
            )
            await _submit_requests(call, [req1, req2])

            seen_kinds: list[str] = []
            rejected_handles: list[tuple[int, int]] = []
            done = False
            while not done:
                msg = await asyncio.wait_for(call.read(), timeout=3.0)
                kind = msg.WhichOneof("payload")
                seen_kinds.append(kind)
                if kind == "submit_ack":
                    for r in msg.submit_ack.rejected:
                        rejected_handles.append((r.handle, r.error.code))
                elif kind == "frame":
                    for a in msg.frame.acks:
                        for r in a.rejected:
                            rejected_handles.append((r.handle, r.error.code))
                    for row in wire_codec.decode_frame(msg.frame):
                        if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            done = True

            assert (2, pb.common_pb2.ERROR_CODE_OVERLOADED) in rejected_handles
            if "lora_set_changed" in seen_kinds:
                first_ack_or_frame = min(
                    i for i, k in enumerate(seen_kinds) if k in ("submit_ack", "frame")
                )
                assert seen_kinds.index("lora_set_changed") > first_ack_or_frame

            req_bad_phase = make_basic_request(
                handle=3,
                phase=pb.common_pb2.PHASE_AGGREGATED,
                sched=pb.request_pb2.SchedulingParams(
                    conversation_id="child-1",
                    subagent_affinity_id="parent-1",
                ),
            )
            await _submit_requests(call, [req_bad_phase])
            msg_rej = await asyncio.wait_for(call.read(), timeout=3.0)
            assert msg_rej.WhichOneof("payload") == "submit_ack"
            assert len(msg_rej.submit_ack.rejected) == 1
            assert (
                msg_rej.submit_ack.rejected[0].error.code
                == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )

            req_ok_1 = make_basic_request(
                handle=4,
                request_id="req-aff-1",
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=502,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
                sched=pb.request_pb2.SchedulingParams(
                    conversation_id="child-1",
                    subagent_affinity_id="parent-1",
                ),
            )
            req_ok_2 = make_basic_request(
                handle=5,
                request_id="req-aff-2",
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=503,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
                sched=pb.request_pb2.SchedulingParams(
                    conversation_id="child-2",
                    subagent_affinity_id="parent-2",
                ),
            )
            await _submit_requests(call, [req_ok_1, req_ok_2])
            _rows_aff, rejected_aff = await _collect_rows_until_done(call, expected_handles=2)
            assert len(rejected_aff) == 0
            await call.done_writing()

    run_async(_run())


def test_empty_tensor_delivery_negotiates_inline_and_blob_only() -> None:
    """Empty SessionPreferences.tensor_delivery negotiates [INLINE, BLOB_FETCH] only."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "m-deliv", enable_shm=True) as (server, ch):
            assert pb.common_pb2.TENSOR_DELIVERY_SHM in server.capabilities.tensor.deliveries
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub, deliveries=[])
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]
            assert sess.preferred_deliveries == (
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            )
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_disconnect_releases_undelivered_context_done_handoffs_and_updates_load() -> None:
    """Stream disconnect drains unsent CONTEXT_DONE handoffs in outbox and increments GetLoad counter."""

    async def _run() -> None:
        released_calls: list[list[tuple[str, int]]] = []

        def _release_handoffs(keys: list[tuple[str, int]]) -> list[str]:
            released_calls.append(list(keys))
            return ["released"] * len(keys)

        llm = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release_handoffs)
        async with running_server_channel(
            llm,
            "m-disagg-cleanup",
            instance_id="ctx-inst-9",
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            ctl = grpc_stubs.ControlServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            kv_h = pb.disagg_pb2.KvHandoff(
                ctx_instance_id="ctx-inst-9",
                disagg_request_id=777001,
                ctx_endpoint="tcp://127.0.0.1:9001",
            )
            signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_h.SerializeToString())
            row = wire_codec.FrameRow(
                handle=9,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                row_flags=(
                    wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=pb.output_pb2.RowExtra(handoff=signed),
            )
            sess.outbox.append(
                types.SimpleNamespace(kind="rows", payload=[row], iter_no=1, approx_bytes=64)
            )
            call.cancel()
            for _ in range(50):
                if sid not in server.session_servicer._sessions:
                    break
                await asyncio.sleep(0.02)

            assert released_calls == [[("ctx-inst-9", 777001)]]
            assert server.session_servicer.disagg_counters.released_undelivered_handoffs == 1
            load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
            assert load.disagg.released_undelivered_handoffs == 1

    run_async(_run())


def test_native_pyexecutor_time_breakdown_metrics_from_result() -> None:
    """build_time_breakdown reads result.time_breakdown_metrics in native PyExecutor schema."""

    async def _run() -> None:
        llm = FakeLLM()
        llm.args.return_perf_metrics = True

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            ptoks = inputs["prompt_token_ids"]
            t0 = 1000.0
            rpm = types.SimpleNamespace(
                timing_metrics=types.SimpleNamespace(
                    arrival_time=timedelta(seconds=t0),
                    first_scheduled_time=timedelta(seconds=t0 + 0.002),
                    first_token_time=timedelta(seconds=t0 + 0.015),
                    last_token_time=timedelta(seconds=t0 + 0.025),
                )
            )
            res = FakeResult(
                prompt_token_ids=ptoks,
                iter=2,
                decoding_iter=2,
                finished=True,
                outputs=[
                    FakeOutput(
                        index=0,
                        token_ids=[10, 11],
                        finish_reason="length",
                        request_perf_metrics=rpm,
                    )
                ],
                time_breakdown_metrics={
                    "ctx_chunk_metrics": [
                        {
                            "forward_start_time": t0 + 0.002,
                            "forward_end_time": t0 + 0.006,
                            "sample_start_time": None,
                            "sample_end_time": None,
                            "token_time": t0 + 0.0065,
                            "gpu_forward_time": 3.5,
                            "gpu_sample_time": 0.0,
                        },
                        {
                            "forward_start_time": t0 + 0.007,
                            "forward_end_time": t0 + 0.012,
                            "sample_start_time": t0 + 0.012,
                            "sample_end_time": t0 + 0.014,
                            "token_time": t0 + 0.015,
                            "gpu_forward_time": 4.2,
                            "gpu_sample_time": 1.1,
                        },
                    ],
                    "step_metrics": [
                        {
                            "iter": 2,
                            "forward_start_time": t0 + 0.016,
                            "forward_end_time": t0 + 0.021,
                            "sample_start_time": t0 + 0.021,
                            "sample_end_time": t0 + 0.024,
                            "token_time": t0 + 0.025,
                            "gpu_forward_time": 4.8,
                            "gpu_sample_time": 2.3,
                        }
                    ],
                    "ctx_gpu_forward_time": 7.7,
                    "ctx_gpu_sample_time": 1.1,
                },
            )
            return FakeRequestHandle([res])

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-tb") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)
            req = make_basic_request(
                handle=1,
                max_tokens=2,
                output=pb.request_pb2.OutputOptions(
                    metrics=pb.request_pb2.MetricsRequest(perf=True, time_breakdown=True)
                ),
            )
            await _submit_requests(call, [req])
            rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)

            final_row = [r for r in rows if r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL][0]
            assert final_row.extra is not None
            fi = final_row.extra.final_info
            assert fi.HasField("time_breakdown")
            tb = fi.time_breakdown
            assert len(tb.ctx_chunks) == 2
            assert tb.ctx_chunks[0].forward_start_us == 2000
            assert tb.ctx_chunks[0].forward_end_us == 6000
            assert tb.ctx_chunks[0].sample_start_us == 0
            assert tb.ctx_chunks[0].sample_end_us == 0
            assert tb.ctx_chunks[0].token_us == 6500
            assert tb.ctx_chunks[0].gpu_forward_ms == pytest.approx(3.5)
            assert tb.ctx_chunks[0].gpu_sample_ms == pytest.approx(0.0)
            assert tb.ctx_chunks[1].sample_start_us == 12000
            assert tb.ctx_chunks[1].sample_end_us == 14000
            assert tb.ctx_chunks[1].gpu_sample_ms == pytest.approx(1.1)
            assert len(tb.steps) == 1
            assert tb.steps[0].iter == 2
            assert tb.steps[0].forward_start_us == 16000
            assert tb.steps[0].forward_end_us == 21000
            assert tb.steps[0].sample_start_us == 21000
            assert tb.steps[0].sample_end_us == 24000
            assert tb.steps[0].token_us == 25000
            assert tb.steps[0].gpu_forward_ms == pytest.approx(4.8)
            assert tb.steps[0].gpu_sample_ms == pytest.approx(2.3)
            assert tb.ctx_gpu_forward_ms == pytest.approx(7.7)
            assert tb.ctx_gpu_sample_ms == pytest.approx(1.1)
            await call.done_writing()

    run_async(_run())


def test_release_handoff_keys_retry_on_error_and_in_transfer_suppresses_after_released() -> None:
    """_release_handoff_keys retries after exception or IN_TRANSFER, and suppresses duplicate after RELEASED."""

    async def _run() -> None:
        calls: list[list[tuple[str, int]]] = []
        outcomes: list[BaseException | list[int]] = [
            RuntimeError("transient failure"),
            [pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER],
            [pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED],
            [pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED],
        ]

        def _release_handoffs(keys: list[tuple[str, int]]) -> list[int]:
            calls.append(list(keys))
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        llm = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release_handoffs)
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-handoff-retry",
            instance_id="ctx-retry",
            health_check_interval_s=0,
        )
        servicer = server.session_servicer
        key = ("ctx-retry", 4242)

        # 1) Exception must NOT mark key as released; retry must invoke release_handoffs again.
        assert await servicer._release_handoff_keys([key]) == 0
        assert calls == [[key]]
        assert servicer.disagg_counters.released_undelivered_handoffs == 0

        # 2) IN_TRANSFER must NOT suppress subsequent retry.
        assert await servicer._release_handoff_keys([key]) == 0
        assert calls == [[key], [key]]
        assert servicer.disagg_counters.released_undelivered_handoffs == 0

        # 3) RELEASED increments counter and marks key as terminally handled.
        assert await servicer._release_handoff_keys([key]) == 1
        assert calls == [[key], [key], [key]]
        assert servicer.disagg_counters.released_undelivered_handoffs == 1

        # 4) Subsequent call for the already-RELEASED key is suppressed (no extra backend call).
        assert await servicer._release_handoff_keys([key]) == 0
        assert calls == [[key], [key], [key]]
        assert servicer.disagg_counters.released_undelivered_handoffs == 1

    run_async(_run())


def test_monotonic_handle_tracking_bounded_memory_and_duplicate_rejection() -> None:
    """Monotonic handles advance O(1) watermark while still rejecting <= watermark and > watermark duplicates."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(
            llm,
            "m-handle-watermark",
            limits_overrides={"max_submit_batch": 512, "max_inflight_requests": 512},
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            # Claim a large monotonic run of handles (1..1000) directly via claim_handle and
            # verify sparse above-watermark set stays empty (O(1) memory).
            for h in range(1, 1001):
                assert sess.claim_handle(h) is True
            assert sess._contiguous_used_max == 1000
            assert len(sess._used_handles_above) == 0

            # Out-of-order handle > watermark is tracked in sparse set, then compacted when gap closes.
            assert sess.claim_handle(1002) is True
            assert sess._contiguous_used_max == 1000
            assert sess._used_handles_above == {1002}
            # Duplicate out-of-order > watermark rejected.
            assert sess.claim_handle(1002) is False

            # Fill gap 1001 -> watermark compacts through 1002, sparse set empties.
            assert sess.claim_handle(1001) is True
            assert sess._contiguous_used_max == 1002
            assert len(sess._used_handles_above) == 0

            # Verify end-to-end gRPC SubmitBatch rejects duplicates both <= watermark (e.g. 500)
            # and out-of-order > watermark (e.g. 1050 submitted twice).
            reqs = [
                make_basic_request(handle=500, max_tokens=1, streaming=False),
                make_basic_request(handle=1050, max_tokens=1, streaming=False),
                make_basic_request(handle=1050, max_tokens=1, streaming=False),
            ]
            await _submit_requests(call, reqs)

            rows, rejected = await _collect_rows_until_done(call, expected_handles=1)
            assert any(
                row.handle == 1050 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
                for row in rows
            )
            assert [(r.index, r.handle, r.error.code) for r in rejected] == [
                (0, 500, pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE),
                (2, 1050, pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE),
            ]
            assert sess._contiguous_used_max == 1002
            assert sess._used_handles_above == {1050}

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_malformed_ipv6_media_url_rejects_request_without_killing_session() -> None:
    """Malformed IPv6 media URL returns per-request INVALID_ARGUMENT in SubmitAck and keeps session alive."""

    async def _run() -> None:
        llm = FakeLLM(modalities=("image", "video"))
        async with running_server_channel(llm, "m-mm-malformed-url") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            bad_req = make_basic_request(
                handle=1,
                mm=pb.request_pb2.MultimodalInput(
                    mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                    media=[
                        pb.request_pb2.MediaItem(
                            modality=pb.common_pb2.MODALITY_IMAGE,
                            url="http://[invalid",
                        )
                    ],
                ),
            )
            good_req = make_basic_request(handle=2, max_tokens=2, streaming=False)
            await _submit_requests(call, [bad_req, good_req])

            rows, rejected = await _collect_rows_until_done(call, expected_handles=1)
            assert any(
                row.handle == 2 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
                for row in rows
            )
            assert [(r.index, r.handle, r.error.code) for r in rejected] == [
                (0, 1, pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT),
            ]
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_media_decode_ssrf_rejection_maps_to_invalid_argument_without_ip_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media_io SSRF RuntimeError maps to ERROR_CODE_INVALID_ARGUMENT without echoing internal IP."""

    async def _run() -> None:
        from tensorrt_llm.executor.grpc.session_servicer import (
            _decode_media_items_for_llm,
            _MediaDecodeClientError,
        )
        from tensorrt_llm.inputs import media_io

        async def _fake_async_load(self: object, _url: str) -> object:
            raise RuntimeError("URL resolves to a non-public address (169.254.169.254)")

        monkeypatch.setattr(media_io.ImageMediaIO, "async_load", _fake_async_load)
        mm = types.SimpleNamespace(
            media_items=[
                {
                    "modality": "image",
                    "source_kind": "url",
                    "source": "http://internal.example/meta.png",
                    "uuid": None,
                }
            ],
            io_options={},
        )
        with pytest.raises(_MediaDecodeClientError) as exc_info:
            await _decode_media_items_for_llm(mm, FakeLLM())
        assert "169.254.169.254" not in str(exc_info.value)

    run_async(_run())


def test_opened_sessions_receive_unpredictable_non_sequential_session_ids() -> None:
    """Opened sessions receive non-zero, non-sequential, high-entropy 64-bit session_ids."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "m-sid-rand") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call1, acc1 = await _open_session(stub)
            call2, acc2 = await _open_session(stub)
            try:
                sid1 = int(acc1.accepted.session_id)
                sid2 = int(acc2.accepted.session_id)
                assert sid1 > 0
                assert sid2 > 0
                assert sid1 != sid2
                assert abs(sid2 - sid1) != 1
                assert sid1 < (1 << 64)
                assert sid2 < (1 << 64)
                # Reject trivial sequential allocation (1, 2) by requiring high-bit entropy.
                assert max(sid1, sid2) > (1 << 32)
            finally:
                await _close_session_and_expect_eof(call1)
                await _close_session_and_expect_eof(call2)

    run_async(_run())


def test_build_engine_inputs_enc_dec_and_preprocessed_mm_for_real_base_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real BaseLLM receives PreprocessedInputs for encoder-decoder and PREPROCESSED MM requests."""
    import dataclasses as _dc
    import sys

    from tensorrt_llm.executor.grpc.request_mapper import MappedMultimodalInput, MappedRequest
    from tensorrt_llm.executor.grpc.session_servicer import _build_engine_inputs

    @_dc.dataclass
    class _StubPreprocessedInputs:
        prompt_token_ids: list[int]
        multimodal_params: object = None
        encoder_input_token_ids: list[int] | None = None

    class _StubBaseLLM:
        input_processor: object

        def _preprocess(self, *_a: object, **_kw: object) -> object:
            return None

    class _StubMultimodalInput:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

        @classmethod
        def from_components(cls, **kwargs: object) -> _StubMultimodalInput:
            return cls(**kwargs)

    class _StubMultimodalItemPartition:
        def __init__(self, kind: str, **kwargs: object) -> None:
            self.kind = kind
            self.kwargs = kwargs

        @classmethod
        def shared(cls) -> _StubMultimodalItemPartition:
            return cls("shared")

        @classmethod
        def packed(cls, item_lengths: list[int], axis: int = 0) -> _StubMultimodalItemPartition:
            return cls("packed", item_lengths=list(item_lengths), axis=axis)

        @classmethod
        def batched(cls, axis: int = 0) -> _StubMultimodalItemPartition:
            return cls("batched", axis=axis)

    class _StubMultimodalItemMetadata:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)
            self.validated = False

        def validate(self) -> None:
            self.validated = True

    class _StubMultimodalParams:
        def __init__(
            self,
            multimodal_input: object = None,
            multimodal_data: dict[str, object] | None = None,
        ) -> None:
            self.multimodal_input = multimodal_input
            self.multimodal_data = multimodal_data
            self.to_handle_keys: list[str] = []

        def has_content(self) -> bool:
            return bool(self.multimodal_input is not None or self.multimodal_data)

        def to_handle(self, key: str) -> None:
            self.to_handle_keys.append(key)

    class _StubBaseMMProc:
        pass

    cumsum_calls: list[tuple[list[int], dict[str, object]]] = []

    def _stub_cumsum(
        prompt_ids: list[int],
        payload: dict[str, object],
        _proc: object,
    ) -> None:
        cumsum_calls.append((list(prompt_ids), dict(payload)))

    stub_llm_mod = types.ModuleType("tensorrt_llm.llmapi.llm")
    _StubBaseLLM.__module__ = "tensorrt_llm.llmapi.llm"
    setattr(stub_llm_mod, "BaseLLM", _StubBaseLLM)
    setattr(stub_llm_mod, "PreprocessedInputs", _StubPreprocessedInputs)
    stub_mm_mod = types.ModuleType("tensorrt_llm.inputs.multimodal")
    setattr(stub_mm_mod, "MULTIMODAL_ENCODER_ITEM_METADATA_KEY", "multimodal_encoder_item_metadata")
    setattr(stub_mm_mod, "MultimodalInput", _StubMultimodalInput)
    setattr(stub_mm_mod, "MultimodalItemMetadata", _StubMultimodalItemMetadata)
    setattr(stub_mm_mod, "MultimodalItemPartition", _StubMultimodalItemPartition)
    setattr(stub_mm_mod, "MultimodalParams", _StubMultimodalParams)
    stub_reg_mod = types.ModuleType("tensorrt_llm.inputs.registry")
    setattr(stub_reg_mod, "BaseMultimodalInputProcessor", _StubBaseMMProc)
    setattr(stub_reg_mod, "maybe_compute_mm_embed_cumsum", _stub_cumsum)

    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.llm", stub_llm_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.multimodal", stub_mm_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.registry", stub_reg_mod)

    real_llm = _StubBaseLLM()
    real_llm.input_processor = _StubBaseMMProc()

    # 1) Encoder-decoder request on real BaseLLM -> PreprocessedInputs with encoder_input_token_ids.
    mapped_enc = MappedRequest(
        handle=1,
        request_id="enc-1",
        prompt_tokens=[1, 2],
        encoder_input_tokens=[10, 20, 30],
        phase=pb.common_pb2.PHASE_AGGREGATED,
        streaming=True,
        queue_age_us=None,
        sampling_params=None,
        effective_max_tokens=4,
        max_tokens_clamped=False,
        stop_sequences=[],
        bad_sequences=[],
        end_id=2,
        pad_id=0,
        ignore_eos=False,
    )
    out_enc = _build_engine_inputs(mapped_enc, llm=real_llm)
    assert isinstance(out_enc, _StubPreprocessedInputs)
    assert out_enc.prompt_token_ids == [1, 2]
    assert out_enc.encoder_input_token_ids == [10, 20, 30]
    assert out_enc.multimodal_params is None

    # FakeLLM (not BaseLLM, no _preprocess) keeps TokensPrompt dict compatibility.
    out_fake = _build_engine_inputs(mapped_enc, llm=FakeLLM())
    assert isinstance(out_fake, dict)
    assert out_fake["encoder_input_token_ids"] == [10, 20, 30]

    # 2) PREPROCESSED multimodal request on real BaseLLM -> PreprocessedInputs + MultimodalParams.
    raw_hash = bytes(range(32))
    mapped_mm = MappedRequest(
        handle=2,
        request_id="mm-pre-1",
        prompt_tokens=[1, 5, 6, 2],
        encoder_input_tokens=None,
        phase=pb.common_pb2.PHASE_AGGREGATED,
        streaming=True,
        queue_age_us=None,
        sampling_params=None,
        effective_max_tokens=4,
        max_tokens_clamped=False,
        stop_sequences=[],
        bad_sequences=[],
        end_id=2,
        pad_id=0,
        ignore_eos=False,
        multimodal_input=MappedMultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[
                {
                    "hash": raw_hash,
                    "uuid": "img-0",
                    "position": 1,
                    "length": 2,
                    "run_positions": [1, 2],
                    "run_lengths": [1, 1],
                }
            ],
            model_inputs={
                "image.pixel_values": make_raw_tensor_dict(
                    pb.common_pb2.DTYPE_F32, [1, 2], [1.0, 2.0]
                ),
                "image.grid_thw": [1, 1, 2],
            },
            embeddings={
                1: "emb-1",
                0: "emb-0",
            },
            item_metadata={
                "item_refs": [("image", 0)],
                "encoder_token_lengths": [2],
                "output_embedding_lengths": [2],
                "partitions": [
                    {
                        "modality": "image",
                        "field": "pixel_values",
                        "item_axis": 0,
                        "item_lengths": [2],
                    },
                    {
                        "modality": "image",
                        "field": "shared_flag",
                        "item_axis": None,
                        "item_lengths": [],
                    },
                ],
            },
        ),
    )
    out_mm = _build_engine_inputs(mapped_mm, llm=real_llm)
    assert isinstance(out_mm, _StubPreprocessedInputs)
    assert out_mm.prompt_token_ids == [1, 5, 6, 2]
    assert out_mm.encoder_input_token_ids is None
    mm_params = out_mm.multimodal_params
    assert isinstance(mm_params, _StubMultimodalParams)
    assert mm_params.to_handle_keys == ["multimodal_data"]
    assert isinstance(mm_params.multimodal_data, dict)
    assert "image" in mm_params.multimodal_data
    img_nested = mm_params.multimodal_data["image"]
    assert isinstance(img_nested, dict)
    assert img_nested["grid_thw"] == [1, 1, 2]
    assert mm_params.multimodal_data["multimodal_embedding"] == ["emb-0", "emb-1"]
    meta_obj = mm_params.multimodal_data["multimodal_encoder_item_metadata"]
    assert isinstance(meta_obj, _StubMultimodalItemMetadata)
    assert meta_obj.validated is True
    assert isinstance(mm_params.multimodal_input, _StubMultimodalInput)
    assert mm_params.multimodal_input.mm_hashes == [list(struct.unpack(">8i", raw_hash))]
    assert mm_params.multimodal_input.mm_uuids == ["img-0"]
    assert mm_params.multimodal_input.mm_run_positions == [1, 2]
    assert mm_params.multimodal_input.mm_run_lengths == [1, 1]
    assert len(cumsum_calls) == 1
    assert cumsum_calls[0][0] == [1, 5, 6, 2]


def test_context_only_no_bogus_context_done_on_early_stop_cancel_or_missing_handoff() -> None:
    """CONTEXT_ONLY ignores input-copied disagg_request_id when checking has_handoff."""

    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        cancel_gate = asyncio.Event()

        def _handler(inputs: dict[str, list[int]], **kwargs: object) -> FakeRequestHandle:
            dp = kwargs["disaggregated_params"]
            ptoks = inputs["prompt_token_ids"]
            did = int(getattr(dp, "disagg_request_id", 0))
            # Simulate TRT-LLM unconditionally copying disagg_request_id onto output.disaggregated_params
            # WITHOUT populating ctx_request_id / ctx_info_endpoint / opaque_state.
            copied_dp = types.SimpleNamespace(
                request_type="context_only",
                disagg_request_id=did,
                ctx_request_id=None,
                ctx_info_endpoint="",
                opaque_state=b"",
            )
            if did == 880001:
                # Single-beam early stop on first token (no KV handoff) -> normal END_ID row, NOT CONTEXT_DONE.
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=ptoks,
                            iter=1,
                            decoding_iter=1,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[2],
                                    finish_reason="stop",
                                    disaggregated_params=copied_dp,
                                )
                            ],
                        )
                    ]
                )
            if did == 880002:
                # Finished without handoff and without early-stop/cancel -> ERROR(INTERNAL), NOT CONTEXT_DONE.
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=ptoks,
                            iter=1,
                            decoding_iter=1,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[],
                                    finish_reason="not_finished",
                                    disaggregated_params=copied_dp,
                                )
                            ],
                        )
                    ]
                )
            # did == 880003: Cancelled while gated -> FINISH_REASON_CANCELLED, NOT CONTEXT_DONE.
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[42],
                                finish_reason="stop",
                                disaggregated_params=copied_dp,
                            )
                        ],
                    )
                ],
                gate=cancel_gate,
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-ctx-no-handoff") as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            reqs = [
                make_basic_request(
                    handle=1,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=880001,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                ),
                make_basic_request(
                    handle=2,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=880002,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                ),
                make_basic_request(
                    handle=3,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=880003,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                ),
            ]
            await _submit_requests(call, reqs)
            await asyncio.sleep(0.05)
            await call.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(
                        cancels=[
                            pb.session_pb2.CancelItem(
                                handle=3,
                                reason=pb.common_pb2.CANCEL_REASON_DEADLINE,
                            )
                        ]
                    )
                )
            )

            all_rows, _ = await _collect_rows_until_done(call, expected_handles=3)
            terminal_by_handle = {
                row.handle: row
                for row in all_rows
                if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            }

            assert terminal_by_handle[1].finish == pb.common_pb2.FINISH_REASON_END_ID
            assert terminal_by_handle[1].tokens == [2]
            assert terminal_by_handle[1].extra is not None
            assert not terminal_by_handle[1].extra.HasField("handoff")

            assert terminal_by_handle[2].finish == pb.common_pb2.FINISH_REASON_ERROR
            assert terminal_by_handle[2].extra is not None
            assert terminal_by_handle[2].extra.error.code == pb.common_pb2.ERROR_CODE_INTERNAL
            assert not terminal_by_handle[2].extra.HasField("handoff")

            assert terminal_by_handle[3].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert terminal_by_handle[3].extra is not None
            assert (
                terminal_by_handle[3].extra.final_info.cancel_reason
                == pb.common_pb2.CANCEL_REASON_DEADLINE
            )
            assert not terminal_by_handle[3].extra.HasField("handoff")
            assert server.session_servicer.disagg_counters.context_done_emitted == 0

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_submit_to_engine_unwraps_async_llm_mro_filters_arrival_time_and_does_not_retry_typeerror() -> (
    None
):
    """Explicit runtime adapter omits allowlisted arrival_time once at init and fails loudly on core gaps."""
    from tensorrt_llm.executor.grpc import session_servicer as ss

    async def _run() -> None:
        llm = FakeAsyncLLM()
        async with running_server_channel(llm, "m-async-mro") as (server, ch):
            assert server.session_servicer.runtime_adapter.omitted_optional_args == frozenset(
                {"arrival_time"}
            )
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            # arrival_time_ns populates mapped.arrival_time_ns, which the resolved
            # TrtllmRuntimeAdapter explicitly omits for BaseLLM-shaped runtimes without
            # per-request signature reflection.
            req = make_basic_request(
                handle=1,
                max_tokens=1,
                streaming=False,
                arrival_time_ns=1_700_000_000_000_000_000,
            )
            await _submit_requests(call, [req])
            rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            assert len(rows) == 1
            assert rows[0].finish == pb.common_pb2.FINISH_REASON_LENGTH
            assert len(llm.submitted_calls) == 1
            assert "arrival_time" not in llm.submitted_calls[0]

            # Internal TypeError inside generate_async must NOT be silently caught and retried.
            call_count = 0

            def _raising_handler(
                _inputs: dict[str, list[int]], **_kwargs: object
            ) -> FakeRequestHandle:
                nonlocal call_count
                call_count += 1
                raise TypeError("internal engine TypeError bug")

            llm.custom_handler = _raising_handler
            req2 = make_basic_request(handle=2, max_tokens=1, streaming=False)
            await _submit_requests(call, [req2])
            err_rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            err_row = [
                row
                for row in err_rows
                if row.handle == 2 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
            ][0]
            assert call_count == 1
            assert err_row.finish == pb.common_pb2.FINISH_REASON_ERROR
            assert err_row.extra is not None
            assert err_row.extra.error.code == pb.common_pb2.ERROR_CODE_INTERNAL

            await _close_session_and_expect_eof(call)

        # Missing a core generate_async parameter (e.g. kv_hints) must fail loudly instead of
        # being silently dropped by reflection.
        class _IncompleteLLM(FakeLLM):
            def generate_async(  # type: ignore[override]
                self,
                inputs: object,
                sampling_params: object = None,
                streaming: bool = False,
            ) -> FakeRequestHandle:
                del inputs, sampling_params, streaming
                return FakeRequestHandle([])

        incomplete = _IncompleteLLM()
        adapter = ss.resolve_runtime_adapter(incomplete)
        assert adapter.omitted_optional_args == frozenset({"arrival_time"})
        with pytest.raises(TypeError):
            adapter.submit(
                {"prompt_token_ids": [1, 2]},
                sampling_params=None,
                streaming=False,
                lora_request=None,
                kv_cache_retention_config=None,
                disaggregated_params=None,
                trace_headers=None,
                scheduling_params=None,
                conversation_params=None,
                cache_salt=None,
                priority=0.5,
                kv_hints=None,
                arrival_time=12.5,
            )

        # TrtllmRuntimeAdapter rejects unknown non-allowlisted omitted_optional_args.
        with pytest.raises(ValueError, match="omitted_optional_args"):
            ss.TrtllmRuntimeAdapter(llm=llm, omitted_optional_args=frozenset({"kv_hints"}))

        # Custom EngineRuntimeAdapter injection bypasses default generate_async directly.
        custom_calls: list[dict[str, object]] = []

        class _CustomAdapter:
            omitted_optional_args = frozenset()

            def submit(
                self,
                inputs: object,
                *,
                sampling_params: object,
                streaming: bool,
                lora_request: object,
                kv_cache_retention_config: object,
                disaggregated_params: object,
                trace_headers: dict[str, str] | None,
                scheduling_params: object,
                conversation_params: object,
                cache_salt: str | None,
                priority: float,
                kv_hints: object,
                arrival_time: float | None = None,
            ) -> FakeRequestHandle:
                del (
                    sampling_params,
                    lora_request,
                    kv_cache_retention_config,
                    disaggregated_params,
                    trace_headers,
                    scheduling_params,
                    conversation_params,
                    cache_salt,
                    priority,
                    kv_hints,
                )
                custom_calls.append(
                    {"inputs": inputs, "streaming": streaming, "arrival_time": arrival_time}
                )
                ptoks = inputs["prompt_token_ids"] if isinstance(inputs, dict) else [1]
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=list(ptoks),  # type: ignore[arg-type]
                            finished=True,
                            outputs=[FakeOutput(index=0, token_ids=[55], finish_reason="length")],
                        )
                    ]
                )

        llm_custom = FakeLLM()
        async with running_server_channel(
            llm_custom, "m-custom-adapter", runtime_adapter=_CustomAdapter()
        ) as (_srv_c, ch_c):
            stub_c = grpc_stubs.SessionServiceStub(ch_c)
            call_c, _ = await _open_session(stub_c)
            await _submit_requests(
                call_c,
                [
                    make_basic_request(
                        handle=1,
                        max_tokens=1,
                        streaming=False,
                        arrival_time_ns=2_500_000_000,
                    )
                ],
            )
            c_rows, _ = await _collect_rows_until_done(call_c, expected_handles=1)
            assert [r.tokens for r in c_rows] == [[55]]
            assert len(custom_calls) == 1
            assert custom_calls[0]["streaming"] is False
            assert custom_calls[0]["arrival_time"] == pytest.approx(2.5)
            assert len(llm_custom.submitted_calls) == 0
            await _close_session_and_expect_eof(call_c)

    run_async(_run())


def test_n_gt_1_streaming_skips_untouched_seq0_until_first_token() -> None:
    """When seq 1 emits before seq 0 in n>1 streaming, untouched seq 0 emits no empty FIRST_ROW."""

    async def _run() -> None:
        llm = FakeLLM()

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            ptoks = inputs["prompt_token_ids"]
            plp = [{t: {"logprob": -0.25, "rank": 1}} for t in ptoks]
            return FakeRequestHandle(
                [
                    # Step 1: seq 1 has a token, seq 0 is still empty and not finished.
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        outputs=[
                            FakeOutput(index=0, token_ids=[], finish_reason=None),
                            FakeOutput(index=1, token_ids=[21], finish_reason=None),
                        ],
                    ),
                    # Step 2: seq 0 produces its first token (with prompt_logprobs); both finish.
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=2,
                        decoding_iter=2,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[11],
                                finish_reason="length",
                                prompt_logprobs=plp,
                            ),
                            FakeOutput(index=1, token_ids=[21, 22], finish_reason="length"),
                        ],
                    ),
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-n2-order") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            req = make_basic_request(
                handle=1,
                prompt_tokens=[10, 20, 30],
                streaming=True,
                max_tokens=2,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2, temperature=0.8),
                output=pb.request_pb2.OutputOptions(prompt_logprobs=1),
            )
            await _submit_requests(call, [req])
            rows, _ = await _collect_rows_until_done(call, expected_handles=1)

            seq0_rows = [r for r in rows if r.seq == 0]
            seq1_rows = [r for r in rows if r.seq == 1]
            # seq 0 was never emitted prematurely with empty tokens on step 1.
            assert len(seq0_rows) == 1
            assert seq0_rows[0].tokens == [11]
            assert seq0_rows[0].row_flags & wire_codec.ROW_FLAG_FIRST_ROW
            assert seq0_rows[0].extra is not None
            assert seq0_rows[0].extra.HasField("prompt_info")
            assert seq0_rows[0].extra.prompt_info.HasField("prompt_logprobs")
            assert seq0_rows[0].extra.prompt_info.prompt_logprobs.count == 3

            # seq 1 emitted step 1 token [21] first, then step 2 token [22].
            assert [r.tokens for r in seq1_rows] == [[21], [22]]
            assert rows[0].seq == 1 and rows[0].tokens == [21]

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_disagg_gen_first_nested_prompt_tokens_details_cached_tokens() -> None:
    """GENERATION_ONLY gen-first parses nested ctx_usage.prompt_tokens_details.cached_tokens."""

    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            ptoks = inputs["prompt_token_ids"]
            out_dp = types.SimpleNamespace(
                ctx_usage={
                    "prompt_tokens": len(ptoks),
                    "completion_tokens": 0,
                    "total_tokens": len(ptoks),
                    "prompt_tokens_details": {"cached_tokens": 3},
                }
            )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[77],
                                finish_reason="length",
                                disaggregated_params=out_dp,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-ctx-usage") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)

            # Handoff leaves schedule_style UNSPECIFIED while Request.disagg sets GENERATION_FIRST.
            ho = pb.disagg_pb2.KvHandoff(
                disagg_request_id=99001,
                ctx_instance_id="ctx-1",
                ctx_endpoint="tcp://127.0.0.1:9501",
                transfer_backend="nixl",
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED,
            )
            signed = wire_codec.sign_handoff(ho, key=None)
            req = make_basic_request(
                handle=1,
                prompt_tokens=[10, 20, 30, 40],
                max_tokens=1,
                streaming=False,
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
                    handoff=signed,
                ),
            )
            await _submit_requests(call, [req])
            rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            assert len(rows) == 1
            assert rows[0].extra is not None
            assert rows[0].extra.prompt_info.HasField("prefill_usage")
            assert rows[0].extra.prompt_info.prefill_usage.prompt_tokens == 4
            assert rows[0].extra.prompt_info.prefill_usage.cached_tokens == 3
            assert rows[0].extra.final_info.HasField("prefill_usage")
            assert rows[0].extra.final_info.prefill_usage.prompt_tokens == 4
            assert rows[0].extra.final_info.prefill_usage.cached_tokens == 3

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_engine_dead_error_in_run_request_marks_engine_dead_and_bypasses_hard_backpressure() -> (
    None
):
    """EngineDeadError triggers mark_engine_dead, preserves progress, and flushes even past hard limit."""
    assert issubclass(EngineDeadError, RuntimeError)

    async def _run() -> None:
        llm = FakeLLM()
        die_gate = asyncio.Event()
        llm.custom_handler = lambda inputs, **_kw: DyingRequestHandle(
            list(inputs["prompt_token_ids"]), die_gate
        )
        async with running_server_channel(
            llm,
            "m-dead-err",
            limits_overrides={
                "session_soft_unconsumed_bytes": 2048,
                "session_hard_unconsumed_bytes": 4096,
            },
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            ctrl = grpc_stubs.ControlServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            await _submit_requests(
                call, [make_basic_request(handle=7, streaming=True, max_tokens=4)]
            )
            # Read step 1 token before simulating near-hard backpressure and fatal crash.
            saw_step1 = False
            while not saw_step1:
                m = await asyncio.wait_for(call.read(), timeout=3.0)
                if m.WhichOneof("payload") == "frame":
                    for r in wire_codec.decode_frame(m.frame):
                        if r.handle == 7 and r.tokens == [10]:
                            saw_step1 = True

            # Push unacked_bytes right below hard limit so non-bypassed terminal rows would abort.
            sess.unacked_bytes = 4086
            die_gate.set()

            term_row: wire_codec.FrameRow | None = None
            saw_dead_notice = False
            while not saw_dead_notice:
                m = await asyncio.wait_for(call.read(), timeout=3.0)
                kind = m.WhichOneof("payload")
                if kind == "frame":
                    for r in wire_codec.decode_frame(m.frame):
                        if r.handle == 7 and (r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
                            term_row = r
                elif kind == "notice":
                    assert m.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    saw_dead_notice = True

            assert not sess.slow_consumer_tripped
            assert term_row is not None
            assert term_row.finish == pb.common_pb2.FINISH_REASON_ERROR
            assert term_row.extra is not None
            assert term_row.extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
            assert term_row.extra.error.engine_fatal is True
            assert term_row.extra.final_info.usage.completion_tokens == 1
            assert term_row.extra.final_info.usage.cached_tokens == 2
            assert term_row.extra.final_info.decoding.decoding_iter == 1

            h = await ctrl.Health(pb.control_pb2.HealthRequest())
            assert h.state == pb.control_pb2.HEALTH_STATE_DEAD

            # Verify pop_next_server_message_bytes raw-bytes fast path also bypasses hard
            # backpressure once is_engine_dead is True.
            from tensorrt_llm.executor.grpc import session_servicer as ss

            raw_sess = ss._SessionState(
                server.session_servicer,
                session_id=999_001,
                frontend_label="dead-raw-fastpath",
                effective_minor=1,
                capabilities=server.capabilities,
                limits=pb.session_pb2.SessionLimits(
                    max_rows_per_frame=64,
                    max_frame_bytes=65536,
                    session_soft_unconsumed_bytes=200,
                    session_hard_unconsumed_bytes=400,
                ),
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
                want_iteration_stats=False,
            )
            raw_sess.unacked_bytes = 395
            raw_sess.enqueue_rows(
                [
                    wire_codec.FrameRow(
                        handle=88,
                        tokens=[],
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            error=pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                                engine_fatal=True,
                                message="dead",
                            )
                        ),
                    )
                ],
                iter_no=1,
                bypass_backpressure=True,
            )
            raw_sess.enqueue_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
                    message="dead",
                ),
                bypass_backpressure=True,
            )
            popped_frame = raw_sess.pop_next_server_message_bytes()
            assert popped_frame is not None
            raw_bytes, is_frame, is_notice, is_dead = popped_frame
            assert is_frame is True and is_notice is False and is_dead is False
            assert len(raw_bytes) > 0
            assert raw_sess.unacked_bytes > 400
            assert raw_sess.slow_consumer_tripped is False
            popped_notice = raw_sess.pop_next_server_message_bytes()
            assert popped_notice is not None
            _, n_frame, n_notice, n_dead = popped_notice
            assert n_frame is False and n_notice is True and n_dead is True
            assert raw_sess.slow_consumer_tripped is False

    run_async(_run())


def test_corrupt_media_decode_errors_map_to_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt image/audio payloads and URL client errors map to _MediaDecodeClientError."""

    async def _run() -> None:
        from tensorrt_llm.executor.grpc.session_servicer import (
            _decode_media_items_for_llm,
            _MediaDecodeClientError,
        )
        from tensorrt_llm.inputs import media_io

        # 1) Corrupt image bytes raising OSError (e.g. PIL.UnidentifiedImageError).
        async def _bad_img_bytes(self: object, _data: bytes) -> object:
            raise OSError("cannot identify image file")

        monkeypatch.setattr(media_io.ImageMediaIO, "async_load_bytes", _bad_img_bytes)
        mm_img = types.SimpleNamespace(
            media_items=[
                {
                    "modality": "image",
                    "source_kind": "data",
                    "source": b"not-a-valid-png",
                    "uuid": None,
                }
            ],
            io_options={},
        )
        with pytest.raises(_MediaDecodeClientError):
            await _decode_media_items_for_llm(mm_img, FakeLLM())

        # 2) Corrupt audio bytes raising RuntimeError (e.g. soundfile.LibsndfileError).
        async def _bad_audio_bytes(self: object, _data: bytes) -> object:
            raise RuntimeError("Error opening audio: format not recognised")

        monkeypatch.setattr(media_io.AudioMediaIO, "async_load_bytes", _bad_audio_bytes)
        mm_audio = types.SimpleNamespace(
            media_items=[
                {
                    "modality": "audio",
                    "source_kind": "data",
                    "source": b"not-a-valid-wav",
                    "uuid": None,
                }
            ],
            io_options={},
        )
        with pytest.raises(_MediaDecodeClientError):
            await _decode_media_items_for_llm(mm_audio, FakeLLM())

        # 3) Corrupt remote URL raising OSError maps cleanly without leaking internal URL detail.
        async def _bad_img_url(self: object, _url: str) -> object:
            raise OSError("truncated stream from 10.20.30.40")

        monkeypatch.setattr(media_io.ImageMediaIO, "async_load", _bad_img_url)
        mm_url = types.SimpleNamespace(
            media_items=[
                {
                    "modality": "image",
                    "source_kind": "url",
                    "source": "https://example.com/corrupt.png",
                    "uuid": None,
                }
            ],
            io_options={},
        )
        with pytest.raises(_MediaDecodeClientError) as exc_info:
            await _decode_media_items_for_llm(mm_url, FakeLLM())
        assert "10.20.30.40" not in str(exc_info.value)

    run_async(_run())


def test_session_handle_tracker_coalescing_intervals_and_overflow_rejection() -> None:
    """Coalescing interval tracker bounds non-1/gapped handles and rejects overflow as OVERLOADED."""

    async def _run() -> None:
        llm = FakeLLM()
        async with running_server_channel(llm, "m-handle-intervals") as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            # Monotonic run starting at a high non-1 offset coalesces into a single interval.
            for h in range(10_000, 10_500):
                assert sess.claim_handle(h) is True
            assert sess.handle_interval_count == 1
            assert sess.is_handle_used(10_250) is True
            assert sess.claim_handle(10_250) is False

            # Permanent gap followed by another contiguous run creates only 2 intervals,
            # then bridging merges them back to 1.
            for h in range(10_501, 10_600):
                assert sess.claim_handle(h) is True
            assert sess.handle_interval_count == 2
            assert sess.claim_handle(10_500) is True
            assert sess.handle_interval_count == 1

            # Disjoint fragmentation exceeding _max_handle_intervals rejects with OVERLOADED.
            sess._max_handle_intervals = 2
            assert sess.claim_handle(20_000) is True
            assert sess.handle_interval_count == 2
            await _submit_requests(
                call, [make_basic_request(handle=30_000, max_tokens=1, streaming=False)]
            )
            ack_msg = await asyncio.wait_for(call.read(), timeout=3.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 1
            assert ack_msg.submit_ack.rejected[0].handle == 30_000
            assert ack_msg.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert ack_msg.submit_ack.rejected[0].error.field == "handle"

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_session_accepted_overlays_live_loras_and_mapper_failure_does_not_mutate_lora_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New sessions receive live LoraRegistry adapters in SessionAccepted; mapper errors don't leak LoRAs."""

    async def _run() -> None:
        llm = FakeLLM(lora_max=4)
        async with running_server_channel(llm, "m-lora-live") as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            ctl = grpc_stubs.ControlServiceStub(ch)

            # Preload LoRA via ControlService.LoraLoad AFTER server startup.
            await ctl.LoraLoad(
                pb.control_pb2.LoraLoadRequest(
                    adapter=pb.common_pb2.LoraAdapterInfo(
                        adapter_id=701,
                        name="live-lora-701",
                        path="/models/lora701",
                        format=pb.common_pb2.LORA_FORMAT_HF,
                    )
                )
            )

            # New session's SessionAccepted must include live adapter 701.
            call, acc = await _open_session(stub)
            loaded_ids = [int(a.adapter_id) for a in acc.accepted.capabilities.lora.loaded]
            assert 701 in loaded_ids

            # Force RequestMapper.map() to fail for a request carrying an on-demand LoRA path:
            # LoraRegistry must NOT be mutated and no LoraSetChanged may be emitted.
            from tensorrt_llm.executor.grpc.request_mapper import RequestMapper

            orig_map = RequestMapper.map

            def _fail_on_702(
                self: RequestMapper, req: ProtoMessage, *, session_id: int = 0
            ) -> object:
                if req.HasField("lora") and int(req.lora.adapter_id) == 702:
                    raise ValueError("simulated mapper failure before LoRA registration")
                return orig_map(self, req, session_id=session_id)

            monkeypatch.setattr(RequestMapper, "map", _fail_on_702)

            req_fail = make_basic_request(
                handle=1,
                max_tokens=1,
                streaming=False,
                lora=pb.request_pb2.LoraRef(
                    adapter_id=702,
                    name="should-not-register",
                    path="/models/lora702",
                    format=pb.common_pb2.LORA_FORMAT_HF,
                ),
            )
            await _submit_requests(call, [req_fail])
            ack_msg = await asyncio.wait_for(call.read(), timeout=3.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 1
            assert (
                ack_msg.submit_ack.rejected[0].error.code
                == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            )
            assert server._lora_registry is not None
            assert server._lora_registry.has_adapter(702) is False
            assert [int(a.adapter_id) for a in server._lora_registry.list_adapters()] == [701]

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_output_builder_spec_stats_timing_and_signed_handoff_regressions() -> None:
    """Cover all-zero spec stats fallback, zero-arrival timing fallback, and handoff max_tokens/topk."""
    from tensorrt_llm.executor.grpc._output_builder import (
        build_request_timing,
        build_signed_handoff,
        build_spec_stats,
    )

    # 1) PyExecutor all-zero [0]*16 placeholders return None; empty _SpecDecCounters falls back.
    zero_counters = types.SimpleNamespace(
        per_pos_drafted=[0] * 16,
        per_pos_accepted=[0] * 16,
        spec_dec_totals=(0, 0),
    )
    assert build_spec_stats(FakeResult(), FakeOutput(_spec_dec_counters=zero_counters)) is None

    empty_counters = types.SimpleNamespace(
        per_pos_drafted=None,
        per_pos_accepted=None,
        spec_dec_totals=None,
    )
    res_fallback = FakeResult(
        per_pos_drafted=[4, 2],
        per_pos_accepted=[3, 1],
        spec_dec_totals=(4, 6),
    )
    spec_pb = build_spec_stats(res_fallback, FakeOutput(_spec_dec_counters=empty_counters))
    assert spec_pb is not None
    assert list(spec_pb.drafted_per_pos) == [4, 2]
    assert list(spec_pb.accepted_per_pos) == [3, 1]
    assert spec_pb.total_drafted == 6
    assert spec_pb.total_accepted == 4

    # 2) arrival_time == timedelta(0) falls back to Python host_accept_ns; positive arrival_us
    # does NOT fall back to Python first_token_ns when engine ft_us == 0; prefers rpm first_iter/last_iter.
    rpm_zero_arrival = types.SimpleNamespace(
        timing_metrics=types.SimpleNamespace(
            arrival_time=timedelta(0),
            first_scheduled_time=timedelta(0),
            first_token_time=timedelta(0),
            last_token_time=timedelta(0),
        ),
        first_iter=12,
        last_iter=19,
        iter=15,
    )
    t_zero = build_request_timing(
        FakeOutput(request_perf_metrics=rpm_zero_arrival),
        host_accept_ns=5_000_000_000,
        first_token_ns=5_010_000_000,
        last_token_ns=5_025_000_000,
        first_iter=1,
        last_iter=2,
    )
    assert t_zero.host_accept_ns == 5_000_000_000
    assert t_zero.first_token_us == 10_000
    assert t_zero.last_token_us == 25_000
    assert t_zero.first_iter == 12
    assert t_zero.last_iter == 19

    rpm_active_arrival = types.SimpleNamespace(
        timing_metrics=types.SimpleNamespace(
            arrival_time=timedelta(seconds=200.0),
            first_scheduled_time=timedelta(seconds=200.003),
            first_token_time=timedelta(0),
            last_token_time=timedelta(0),
        )
    )
    t_active = build_request_timing(
        FakeOutput(request_perf_metrics=rpm_active_arrival),
        host_accept_ns=1_000_000,
        first_token_ns=9_000_000,
        last_token_ns=12_000_000,
        first_iter=1,
        last_iter=2,
    )
    assert t_active.host_accept_ns == 200_000_000_000
    assert t_active.first_scheduled_us == 3_000
    assert not t_active.HasField("first_token_us")
    assert not t_active.HasField("last_token_us")

    # 3) build_signed_handoff populates effective_max_tokens (context-first only),
    # sorts first_gen_logprobs[].topk descending (NaN last), and encodes mRoPE handles.
    mrope_ids = make_raw_tensor_dict(pb.common_pb2.DTYPE_I64, [3, 1, 2], [0, 1, 0, 1, 0, 1])
    mrope_deltas = make_raw_tensor_dict(pb.common_pb2.DTYPE_I64, [1, 1], [2])
    out_dp = types.SimpleNamespace(
        disagg_request_id=55501,
        ctx_request_id=77,
        ctx_info_endpoint="tcp://127.0.0.1:9600",
        schedule_style=0,
        first_gen_tokens=[42],
        first_gen_log_probs=[
            {
                10: {"logprob": float("nan"), "rank": 3},
                42: {"logprob": -0.8, "rank": 2},
                99: {"logprob": -0.2, "rank": 1},
            }
        ],
        mrope_position_ids_handle=mrope_ids,
        mrope_position_deltas_handle=mrope_deltas,
    )
    signed = build_signed_handoff(
        out_dp,
        ctx_instance_id="ctx-0",
        transfer_backend="nixl",
        effective_max_tokens=128,
        max_tokens_clamped=True,
    )
    ho = wire_codec.verify_and_unpack_handoff(signed)
    assert ho.HasField("effective_max_tokens")
    assert ho.effective_max_tokens.value == 128
    assert ho.effective_max_tokens.clamped is True
    assert len(ho.first_gen_logprobs) == 1
    flp0 = ho.first_gen_logprobs[0]
    assert flp0.token_id == 42
    assert flp0.logprob == pytest.approx(-0.8)
    assert [c.token_id for c in flp0.topk] == [99, 42, 10]
    assert math.isnan(flp0.topk[2].logprob)
    assert ho.HasField("multimodal")
    assert ho.multimodal.HasField("mrope_position_ids")
    assert list(ho.multimodal.mrope_position_ids.shape) == [3, 1, 2]
    assert ho.multimodal.HasField("mrope_position_deltas")
    assert list(ho.multimodal.mrope_position_deltas.shape) == [1, 1]

    # Generation-first handoff must NOT populate effective_max_tokens.
    out_dp_gf = types.SimpleNamespace(
        disagg_request_id=55502,
        ctx_request_id=78,
        ctx_info_endpoint="tcp://127.0.0.1:9600",
        schedule_style=1,
    )
    signed_gf = build_signed_handoff(
        out_dp_gf,
        ctx_instance_id="ctx-0",
        transfer_backend="nixl",
        effective_max_tokens=64,
        max_tokens_clamped=False,
    )
    ho_gf = wire_codec.verify_and_unpack_handoff(signed_gf)
    assert not ho_gf.HasField("effective_max_tokens")


def test_streaming_delta_avoids_full_token_copy_and_stop_prefilter() -> None:
    """Verify streaming only slices delta tokens and stop_sequence matching prefilters by tail."""
    from tensorrt_llm.executor.grpc._output_builder import match_stop_sequence_index

    # 1) Direct stop-sequence matcher tests (tail prefilter, multi-token, numpy-like ints, min index).
    class _IntLike:
        def __init__(self, val: int) -> None:
            self._val = val

        def __int__(self) -> int:
            return self._val

    class _CountingSeq(Sequence[object]):
        """Sequence that counts how many elements are indexed or sliced."""

        def __init__(self, data: list[int]) -> None:
            self._data = data
            self.item_reads = 0
            self.slice_reads: list[slice] = []

        def __len__(self) -> int:
            return len(self._data)

        def __getitem__(self, key: int | slice) -> object:
            if isinstance(key, slice):
                self.slice_reads.append(key)
                return self._data[key]
            self.item_reads += 1
            return _IntLike(self._data[key])

    # Non-matching tail touches ONLY the last token (O(1) tail prefilter, zero slices).
    long_seq = _CountingSeq(list(range(1000)))
    assert match_stop_sequence_index(long_seq, [[1, 2, 3], [997, 998, 998], [42]]) == -1  # type: ignore[arg-type]
    assert long_seq.item_reads == 1
    assert long_seq.slice_reads == []

    # Matching multi-token suffix returns minimum matching index and handles int-like elements.
    match_seq = _CountingSeq([10, 20, 30, 50, 51])
    assert (
        match_stop_sequence_index(
            match_seq,  # type: ignore[arg-type]
            [[99], [40, 51], [50, 51], [51]],
        )
        == 2
    )
    # Single-token stop sequence matches directly via last_tok without extra reads.
    single_seq = _CountingSeq([1, 2, 3, 77])
    assert match_stop_sequence_index(single_seq, [[10, 76], [77]]) == 1  # type: ignore[arg-type]
    assert single_seq.item_reads == 1

    # 2) End-to-end streaming test verifying _run_request slices only [prev_sent:] per step
    #    rather than converting the entire cumulative token_ids prefix on every decode step.
    async def _run() -> None:
        llm = FakeLLM()
        step_seqs: list[_CountingSeq] = []

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            # 4 streaming steps producing cumulative sequences of length 50, 51, 52, 53 (ending in [50, 51]).
            base = list(range(100, 150))
            step_data = [
                base,
                base + [199],
                base + [199, 50],
                base + [199, 50, 51],
            ]
            steps: list[FakeResult] = []
            for idx, data in enumerate(step_data, start=1):
                cseq = _CountingSeq(data)
                step_seqs.append(cseq)
                is_last = idx == len(step_data)
                steps.append(
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=idx,
                        decoding_iter=idx,
                        finished=is_last,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=cseq,  # type: ignore[arg-type]
                                finish_reason="stop" if is_last else None,
                            )
                        ],
                    )
                )
            return FakeRequestHandle(steps)

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-delta-slice") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)
            req = make_basic_request(
                handle=1,
                streaming=True,
                max_tokens=100,
                stop=pb.request_pb2.StopParams(
                    end_id=2,
                    max_tokens=100,
                    sequences=[
                        pb.common_pb2.TokenSeq(tokens=[999]),
                        pb.common_pb2.TokenSeq(tokens=[50, 51]),
                    ],
                ),
            )
            await _submit_requests(call, [req])
            rows, _ = await _collect_rows_until_done(call, expected_handles=1, timeout=None)

            emitted_tokens = [tok for r in rows for tok in r.tokens]
            assert emitted_tokens == list(range(100, 150)) + [199, 50, 51]
            assert rows[-1].finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
            assert rows[-1].stop_index == 1
            assert rows[-1].extra is not None
            assert rows[-1].extra.final_info.usage.completion_tokens == 53

            # Steps 2, 3, 4 must only slice from prev_sent (50, 51, 52), never from index 0.
            assert step_seqs[1].slice_reads == [slice(50, None, None)]
            assert step_seqs[2].slice_reads == [slice(51, None, None)]
            assert step_seqs[3].slice_reads == [slice(52, None, None)]
            assert step_seqs[1].item_reads == 0
            assert step_seqs[2].item_reads == 0
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_outbox_o1_row_count_slots_and_fast_path_batch_pop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify slots=True, O(1) outbox row/notice counters, and non-backlog direct batch pop."""
    from tensorrt_llm.executor.grpc import session_servicer as ss

    # 1) _InflightRequest and _OutboxItem use __slots__ (no __dict__).
    assert not hasattr(ss._OutboxItem(kind="rows", payload=[]), "__dict__")
    assert "__slots__" in ss._InflightRequest.__dict__
    assert "__slots__" in ss._OutboxItem.__dict__

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-outbox", health_check_interval_s=0)
        servicer = server.session_servicer
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=65536,
            merge_unconsumed_frames=4,
            merge_unconsumed_bytes=65536,
        )
        sess = ss._SessionState(
            servicer,
            session_id=1,
            frontend_label="outbox-unit",
            effective_minor=1,
            capabilities=server.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )

        # Standalone control item with _outbox_rows_count == 0 pops cleanly as standalone.
        sess.enqueue_ack(pb.common_pb2.SubmitAck(batch_seq=1))
        assert sess._outbox_rows_count == 0
        assert sess._outbox_notice_count == 0
        m_ack = sess.pop_next_server_message()
        assert m_ack is not None and m_ack.WhichOneof("payload") == "submit_ack"

        # Enqueue a batch of rows + a notice barrier + another batch of rows.
        r1 = wire_codec.FrameRow(handle=1, tokens=[10, 11])
        r2 = wire_codec.FrameRow(handle=2, tokens=[20, 21])
        r3 = wire_codec.FrameRow(handle=3, tokens=[30])
        sess.enqueue_rows([r1, r2], iter_no=5)
        sess.enqueue_notice(
            pb.session_pb2.SessionNotice(
                kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING, message="stop"
            )
        )
        sess.enqueue_rows([r3], iter_no=6)
        assert sess._outbox_rows_count == 2
        assert sess._outbox_notice_count == 1

        # Patch _estimate_row_bytes to count calls during pop_next_server_message:
        # fast path must pop the entire fitting non-coalesced batch with 0 per-row estimates.
        orig_estimate = ss._estimate_row_bytes
        est_calls = 0

        def _counting_estimate(row: wire_codec.FrameRow) -> int:
            nonlocal est_calls
            est_calls += 1
            return orig_estimate(row)

        monkeypatch.setattr(ss, "_estimate_row_bytes", _counting_estimate)

        m1 = sess.pop_next_server_message()
        assert m1 is not None and m1.WhichOneof("payload") == "frame"
        assert est_calls == 0
        assert sess._outbox_rows_count == 1
        assert sess._outbox_notice_count == 1
        assert [r.handle for r in wire_codec.decode_frame(m1.frame)] == [1, 2]

        # Next is the barrier notice.
        m2 = sess.pop_next_server_message()
        assert m2 is not None and m2.WhichOneof("payload") == "notice"
        assert sess._outbox_rows_count == 1
        assert sess._outbox_notice_count == 0

        # Control item before notice with rows only AFTER notice still emits standalone.
        sess.enqueue_notice(
            pb.session_pb2.SessionNotice(
                kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING, message="b2"
            )
        )
        # Pop remaining row first, then verify ack -> notice -> rows ordering.
        m3 = sess.pop_next_server_message()
        assert m3 is not None and m3.WhichOneof("payload") == "frame"
        assert est_calls == 0
        assert sess._outbox_rows_count == 0
        assert sess._outbox_notice_count == 1
        assert [r.handle for r in wire_codec.decode_frame(m3.frame)] == [3]

        m4 = sess.pop_next_server_message()
        assert m4 is not None and m4.WhichOneof("payload") == "notice"
        assert sess._outbox_rows_count == 0
        assert sess._outbox_notice_count == 0

        # Ack before notice before rows: ack must emit standalone (not cross notice barrier).
        sess.enqueue_ack(pb.common_pb2.SubmitAck(batch_seq=2))
        sess.enqueue_notice(
            pb.session_pb2.SessionNotice(
                kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING, message="b3"
            )
        )
        monkeypatch.setattr(ss, "_estimate_row_bytes", orig_estimate)
        sess.enqueue_rows([r3], iter_no=7)
        assert sess._outbox_rows_count == 1
        assert sess._outbox_notice_count == 1
        m5 = sess.pop_next_server_message()
        assert m5 is not None and m5.WhichOneof("payload") == "submit_ack"
        m6 = sess.pop_next_server_message()
        assert m6 is not None and m6.WhichOneof("payload") == "notice"
        m7 = sess.pop_next_server_message()
        assert m7 is not None and m7.WhichOneof("payload") == "frame"
        assert sess._outbox_rows_count == 0
        assert sess._outbox_notice_count == 0

    run_async(_run())


def test_raw_bytes_fast_path_parity_and_raw_stub_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify raw-bytes ServerMessage encoding avoids Frame.FromString and works with raw stub."""
    import time as time_mod

    from tensorrt_llm.executor.grpc import session_servicer as ss

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer("127.0.0.1", 0, llm, "m-raw-bytes", health_check_interval_s=0)
        servicer = server.session_servicer
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=65536,
            merge_unconsumed_frames=4,
            merge_unconsumed_bytes=65536,
        )

        # 1) Byte-identical parity between pop_next_server_message_bytes() and
        #    pop_next_server_message().SerializeToString() across ack, frame, and notice.
        sess_proto = ss._SessionState(
            servicer,
            session_id=10,
            frontend_label="raw-parity-proto",
            effective_minor=1,
            capabilities=server.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )
        sess_raw = ss._SessionState(
            servicer,
            session_id=11,
            frontend_label="raw-parity-bytes",
            effective_minor=1,
            capabilities=server.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )
        ack1 = pb.common_pb2.SubmitAck(batch_seq=1)
        row1 = wire_codec.FrameRow(
            handle=7,
            tokens=[101, 102],
            row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
            decoding_iter=1,
            avg_decoded_tokens_per_iter=1.25,
        )
        notice_dead = pb.session_pb2.SessionNotice(
            kind=pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
            message="fatal",
        )
        for st in (sess_proto, sess_raw):
            st.enqueue_ack(ack1)
            st.enqueue_rows([row1], iter_no=3)
            st.enqueue_notice(notice_dead)

        # Freeze monotonic_ns so emit_time_ns is identical on both sessions.
        monkeypatch.setattr(time_mod, "monotonic_ns", lambda: 123_456_789)

        proto_frame_msg = sess_proto.pop_next_server_message()
        assert proto_frame_msg is not None

        # Verify raw fast path calls encode_frame_bytes(..., server_message=True) and never Frame.FromString.
        encode_bytes_calls: list[bool] = []
        orig_encode_frame_bytes = wire_codec.encode_frame_bytes

        def _spy_encode_frame_bytes(
            rows: Sequence[wire_codec.FrameRow],
            *,
            frame_seq: int,
            iter_first: int = 0,
            iter_last: int = 0,
            emit_time_ns: int = 0,
            acks: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
            iteration_stats: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
            lora_set_changed: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
            server_message: bool = False,
            backend: str | None = None,
        ) -> bytes:
            encode_bytes_calls.append(bool(server_message))
            return orig_encode_frame_bytes(
                rows,
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                emit_time_ns=emit_time_ns,
                acks=acks,
                iteration_stats=iteration_stats,
                lora_set_changed=lora_set_changed,
                server_message=server_message,
                backend=backend,
            )

        def _forbid_from_string(_data: bytes) -> ProtoMessage:
            raise AssertionError("Frame.FromString must not be called on raw-bytes hot path")

        monkeypatch.setattr(wire_codec, "encode_frame_bytes", _spy_encode_frame_bytes)
        monkeypatch.setattr(pb.output_pb2.Frame, "FromString", staticmethod(_forbid_from_string))

        raw_frame_tuple = sess_raw.pop_next_server_message_bytes()
        assert raw_frame_tuple is not None
        raw_frame_bytes, is_frame, is_notice, is_dead = raw_frame_tuple
        assert is_frame is True
        assert is_notice is False
        assert is_dead is False
        assert encode_bytes_calls == [True]
        assert raw_frame_bytes == proto_frame_msg.SerializeToString()

        proto_notice_msg = sess_proto.pop_next_server_message()
        raw_notice_tuple = sess_raw.pop_next_server_message_bytes()
        assert proto_notice_msg is not None and raw_notice_tuple is not None
        raw_notice_bytes, n_is_frame, n_is_notice, n_is_dead = raw_notice_tuple
        assert n_is_frame is False
        assert n_is_notice is True
        assert n_is_dead is True
        assert raw_notice_bytes == proto_notice_msg.SerializeToString()

        # Undo FromString monkeypatch before end-to-end gRPC test (which may decode frames in tests).
        monkeypatch.undo()

        # 2) Direct StreamRaw() vs Stream() parity on servicer and raw pending handoff release.
        async def _single_req_iter() -> AsyncIterator[ProtoMessage]:
            yield pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                    frontend_label="raw-direct",
                )
            )
            yield pb.session_pb2.ClientMessage(
                submit_batch=pb.session_pb2.SubmitBatch(
                    requests=[make_basic_request(handle=1, max_tokens=2, streaming=False)]
                )
            )

        raw_out = [
            chunk
            async for chunk in servicer.StreamRaw(_single_req_iter(), _DummyServicerContext())  # type: ignore[arg-type]
        ]
        assert len(raw_out) >= 2
        assert all(isinstance(chunk, bytes) for chunk in raw_out)
        assert wire_codec.parse_server_message(raw_out[0])[0] == "accepted"
        frame_rows_direct: list[wire_codec.FrameRow] = []
        for chunk in raw_out[1:]:
            k, p = wire_codec.parse_server_message(chunk)
            if k == "frame":
                assert isinstance(p, wire_codec.DecodedFrame)
                frame_rows_direct.extend(p.rows)
        assert len(frame_rows_direct) == 1
        assert frame_rows_direct[0].handle == 1
        assert len(frame_rows_direct[0].tokens) == 2

        # Direct Stream() still yields ProtoMessage objects for existing direct callers.
        proto_out = [
            msg
            async for msg in servicer.Stream(_single_req_iter(), _DummyServicerContext())  # type: ignore[arg-type]
        ]
        assert all(isinstance(msg, ProtoMessage) for msg in proto_out)
        assert proto_out[0].WhichOneof("payload") == "accepted"

        # 3) _release_undelivered_handoffs handles raw pre-serialized Frame bytes (pending_out_msg).
        released_keys: list[list[tuple[str, int]]] = []
        llm_ho = FakeLLM(
            disagg_backend="nixl",
            release_handoffs_fn=lambda ks: (
                released_keys.append(list(ks)) or ["released"] * len(ks)
            ),
        )
        srv_ho = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm_ho,
            "m-raw-ho",
            instance_id="ctx-raw-ho",
            health_check_interval_s=0,
        )
        sess_ho = ss._SessionState(
            srv_ho.session_servicer,
            session_id=99,
            frontend_label="raw-ho",
            effective_minor=1,
            capabilities=srv_ho.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )
        kv_h = pb.disagg_pb2.KvHandoff(
            ctx_instance_id="ctx-raw-ho",
            disagg_request_id=888001,
            ctx_endpoint="tcp://127.0.0.1:9009",
        )
        raw_ho_frame = wire_codec.encode_frame_bytes(
            [
                wire_codec.FrameRow(
                    handle=12,
                    seq=0,
                    tokens=[],
                    finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                    row_flags=(
                        wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    extra=pb.output_pb2.RowExtra(
                        handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_h.SerializeToString())
                    ),
                )
            ],
            frame_seq=1,
            iter_first=1,
            server_message=True,
        )
        released_cnt = await srv_ho.session_servicer._release_undelivered_handoffs(
            sess_ho, pending_out_msg=raw_ho_frame
        )
        assert released_cnt == 1
        assert released_keys == [[("ctx-raw-ho", 888001)]]

        # 4) End-to-end gRPC stream using SessionServiceStub(..., raw_stream_responses=True)
        #    decoded directly with wire_codec.parse_server_message (zero ServerMessage.FromString).
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                raw_stub = grpc_stubs.SessionServiceStub(ch, raw_stream_responses=True)
                call = raw_stub.Stream(timeout=_SESSION_RPC_TIMEOUT_SECONDS)
                await call.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                            frontend_label="raw-client",
                        )
                    )
                )
                first_raw = await asyncio.wait_for(call.read(), timeout=3.0)
                assert isinstance(first_raw, bytes)
                first_kind, first_payload = wire_codec.parse_server_message(first_raw)
                assert first_kind == "accepted"
                assert isinstance(first_payload, ProtoMessage)
                assert first_payload.session_id >= 1

                req = make_basic_request(handle=42, max_tokens=2, streaming=True)
                await _submit_requests(call, [req])

                collected_tokens: list[int] = []
                saw_ack = False
                done = False
                while not done:
                    item_raw = await asyncio.wait_for(call.read(), timeout=3.0)
                    assert isinstance(item_raw, bytes)
                    kind, payload = wire_codec.parse_server_message(item_raw)
                    if kind == "submit_ack":
                        saw_ack = True
                    elif kind == "frame":
                        assert isinstance(payload, wire_codec.DecodedFrame)
                        if payload.acks:
                            saw_ack = True
                        for r in payload.rows:
                            assert r.handle == 42
                            collected_tokens.extend(r.tokens)
                            if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done = True

                assert saw_ack is True
                assert len(collected_tokens) == 2
                await _close_session_and_expect_eof(call, timeout=3.0)
        finally:
            await server.stop()

    run_async(_run())


def test_same_turn_row_aggregation_coalesces_concurrent_requests() -> None:
    """Verify concurrent inflight tasks resolving on the same turn coalesce into fewer frames."""

    async def _run() -> None:
        num_reqs = 8
        gate = asyncio.Event()
        ready_count = 0
        all_waiting = asyncio.Event()

        class _SynchronizedHandle:
            def __init__(self, tok: int) -> None:
                self._tok = tok
                self.aborted = False

            def abort(self) -> None:
                self.aborted = True

            async def __aiter__(self) -> AsyncIterator[FakeResult]:
                nonlocal ready_count
                ready_count += 1
                if ready_count == num_reqs:
                    all_waiting.set()
                await gate.wait()
                yield FakeResult(
                    prompt_token_ids=[1, 2],
                    finished=True,
                    outputs=[
                        FakeOutput(
                            index=0,
                            token_ids=[self._tok],
                            finish_reason="length",
                        )
                    ],
                )

        llm = FakeLLM()
        counter = 0

        def _handler(_inputs: dict[str, list[int]], **_kwargs: object) -> _SynchronizedHandle:
            nonlocal counter
            counter += 1
            return _SynchronizedHandle(100 + counter)

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-same-turn-batch",
            limits_overrides={
                "max_rows_per_frame": 64,
                "merge_unconsumed_frames": 1000,
                "merge_unconsumed_bytes": 64 * 1024 * 1024,
            },
        ) as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            assert acc.WhichOneof("payload") == "accepted"

            reqs = [make_basic_request(handle=i + 1, max_tokens=1) for i in range(num_reqs)]
            await _submit_requests(call, reqs)

            # Wait for SubmitAck first (strict ordering: ack precedes all output rows).
            ack_msg = await asyncio.wait_for(call.read(), timeout=3.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 0

            # Wait until all N request tasks are parked on gate, then release them together
            # so they all wake up and enqueue rows on the same event-loop turn.
            await asyncio.wait_for(all_waiting.wait(), timeout=3.0)
            gate.set()

            frame_row_counts: list[int] = []
            done_handles: set[int] = set()
            received_tokens: dict[int, list[int]] = {}
            while len(done_handles) < num_reqs:
                msg = await asyncio.wait_for(call.read(), timeout=3.0)
                assert msg.WhichOneof("payload") == "frame"
                rows = wire_codec.decode_frame(msg.frame)
                frame_row_counts.append(len(rows))
                for r in rows:
                    received_tokens.setdefault(r.handle, []).extend(r.tokens)
                    if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                        done_handles.add(r.handle)

            assert done_handles == set(range(1, num_reqs + 1))
            assert len(received_tokens) == num_reqs
            # Same-turn aggregation must pack multiple rows into combined frame(s)
            # rather than emitting 1 row per frame for all 8 concurrent requests.
            assert len(frame_row_counts) < num_reqs
            assert max(frame_row_counts) > 1
            assert sum(frame_row_counts) == num_reqs

            await _close_session_and_expect_eof(call, timeout=3.0)

    run_async(_run())


def test_stream_wrappers_aclose_runs_stream_impl_cleanup() -> None:
    """Closing any stream wrapper via aclose() executes _stream_impl finally cleanup."""

    async def _run() -> None:
        for method_name in (
            "Stream",
            "StreamRaw",
            "_stream_raw_for_grpc",
            "_stream_raw_envelopes",
        ):
            llm = FakeLLM()
            server = EngineGrpcServer(
                "127.0.0.1", 0, llm, f"m-aclose-{method_name}", health_check_interval_s=0
            )
            servicer = server.session_servicer
            release_gate = asyncio.Event()
            req_started = asyncio.Event()
            aborted_handles: list[FakeRequestHandle] = []

            def _handler(
                inputs: dict[str, list[int]],
                **_kw: object,
            ) -> FakeRequestHandle:
                req_started.set()
                h = FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=list(inputs["prompt_token_ids"]),
                            finished=True,
                            outputs=[FakeOutput(index=0, token_ids=[10], finish_reason="length")],
                        )
                    ],
                    gate=release_gate,
                )
                aborted_handles.append(h)
                return h

            llm.custom_handler = _handler
            keep_open = asyncio.Event()

            async def _req_iter() -> AsyncIterator[ProtoMessage]:
                yield pb.session_pb2.ClientMessage(
                    open=pb.session_pb2.SessionOpen(
                        version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                        frontend_label=f"aclose-{method_name}",
                        want=pb.session_pb2.SessionPreferences(want_iteration_stats=True),
                    )
                )
                yield pb.session_pb2.ClientMessage(
                    submit_batch=pb.session_pb2.SubmitBatch(
                        requests=[make_basic_request(handle=1, max_tokens=2, streaming=True)]
                    )
                )
                await keep_open.wait()

            wrapper = getattr(servicer, method_name)(_req_iter(), _DummyServicerContext())
            try:
                first = await asyncio.wait_for(wrapper.__anext__(), timeout=3.0)
                assert first is not None
                assert len(servicer._sessions) == 1
                sid = next(iter(servicer._sessions))
                sess = servicer._sessions[sid]
                assert servicer._iter_stats_session_id == sid
                blob_loc = servicer.blob_store.put_blob(sid, b"session-owned-blob")

                # Wait until SubmitAck is emitted and the inflight task reaches engine submission.
                second = await asyncio.wait_for(wrapper.__anext__(), timeout=3.0)
                assert second is not None
                await asyncio.wait_for(req_started.wait(), timeout=3.0)
                assert len(sess.inflight) == 1
            finally:
                await wrapper.aclose()

            assert sess.closed is True
            assert sid not in servicer._sessions
            assert servicer._iter_stats_session_id is None
            assert len(sess.inflight) == 0
            assert len(aborted_handles) == 1 and aborted_handles[0].aborted is True
            with pytest.raises(KeyError):
                servicer.blob_store.get_bytes(int(blob_loc.blob_id), session_id=sid)

    run_async(_run())


def test_preprocessed_mm_handles_released_on_generate_async_or_build_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exported MultimodalParams handles are released without double-releasing mRoPE handles."""
    import dataclasses as _dc
    import sys

    from tensorrt_llm.executor.grpc import session_servicer as ss
    from tensorrt_llm.executor.grpc.request_mapper import MappedMultimodalInput, MappedRequest

    @_dc.dataclass
    class _StubPreprocessedInputs:
        prompt_token_ids: list[int]
        multimodal_params: object = None
        encoder_input_token_ids: list[int] | None = None

    class _StubBaseLLM:
        def __init__(self, *, fail_generate: bool = True) -> None:
            self._fail_generate = fail_generate
            self.generate_calls = 0

        def _preprocess(self, *_a: object, **_kw: object) -> object:
            return None

        def generate_async(self, inputs: object, **_kw: object) -> object:
            self.generate_calls += 1
            if self._fail_generate:
                raise RuntimeError("engine submission rejected")
            return FakeRequestHandle([])

    class _StubMultimodalInput:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

        @classmethod
        def from_components(cls, **kwargs: object) -> _StubMultimodalInput:
            return cls(**kwargs)

    class _StubMultimodalItemPartition:
        @classmethod
        def shared(cls) -> object:
            return ("shared",)

        @classmethod
        def packed(cls, item_lengths: list[int], axis: int = 0) -> object:
            return ("packed", list(item_lengths), axis)

        @classmethod
        def batched(cls, axis: int = 0) -> object:
            return ("batched", axis)

    class _StubMultimodalItemMetadata:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

        def validate(self) -> None:
            return None

    created_mm_params: list[_StubMultimodalParams] = []

    class _StubMultimodalParams:
        def __init__(
            self,
            multimodal_input: object = None,
            multimodal_data: dict[str, object] | None = None,
        ) -> None:
            self.multimodal_input = multimodal_input
            self.multimodal_data = multimodal_data
            self.to_handle_keys: list[str] = []
            self.release_calls = 0
            created_mm_params.append(self)

        def has_content(self) -> bool:
            return bool(self.multimodal_input is not None or self.multimodal_data)

        def to_handle(self, key: str) -> None:
            self.to_handle_keys.append(key)

        def release_handles(self) -> None:
            self.release_calls += 1

    class _StubBaseMMProc:
        pass

    stub_llm_mod = types.ModuleType("tensorrt_llm.llmapi.llm")
    _StubBaseLLM.__module__ = "tensorrt_llm.llmapi.llm"
    setattr(stub_llm_mod, "BaseLLM", _StubBaseLLM)
    setattr(stub_llm_mod, "PreprocessedInputs", _StubPreprocessedInputs)
    stub_mm_mod = types.ModuleType("tensorrt_llm.inputs.multimodal")
    setattr(stub_mm_mod, "MULTIMODAL_ENCODER_ITEM_METADATA_KEY", "multimodal_encoder_item_metadata")
    setattr(stub_mm_mod, "MultimodalInput", _StubMultimodalInput)
    setattr(stub_mm_mod, "MultimodalItemMetadata", _StubMultimodalItemMetadata)
    setattr(stub_mm_mod, "MultimodalItemPartition", _StubMultimodalItemPartition)
    setattr(stub_mm_mod, "MultimodalParams", _StubMultimodalParams)
    stub_reg_mod = types.ModuleType("tensorrt_llm.inputs.registry")
    setattr(stub_reg_mod, "BaseMultimodalInputProcessor", _StubBaseMMProc)
    setattr(stub_reg_mod, "maybe_compute_mm_embed_cumsum", lambda *_a: None)

    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.llm", stub_llm_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.multimodal", stub_mm_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.registry", stub_reg_mod)

    mrope_ids_handle = {"handle": "mrope-ids-1"}
    mrope_deltas_handle = {"handle": "mrope-deltas-1"}
    mrope_releases: list[object] = []
    monkeypatch.setattr(
        ss,
        "_release_shared_handle_if_needed",
        lambda h: mrope_releases.append(h),
    )

    real_llm = _StubBaseLLM(fail_generate=True)
    servicer = ss.SessionServiceServicer(
        real_llm,
        capabilities=pb.capabilities_pb2.Capabilities(),
        blob_store=ss.BlobStore(),
    )
    disagg_dp = types.SimpleNamespace(
        mrope_position_ids_handle=mrope_ids_handle,
        mrope_position_deltas_handle=mrope_deltas_handle,
    )
    mapped_mm = MappedRequest(
        handle=1,
        request_id="mm-fail-1",
        prompt_tokens=[1, 5, 6, 2],
        encoder_input_tokens=None,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        streaming=True,
        queue_age_us=None,
        sampling_params=None,
        effective_max_tokens=4,
        max_tokens_clamped=False,
        stop_sequences=[],
        bad_sequences=[],
        end_id=2,
        pad_id=0,
        ignore_eos=False,
        disaggregated_params=disagg_dp,
        multimodal_input=MappedMultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs={
                "image.pixel_values": make_raw_tensor_dict(
                    pb.common_pb2.DTYPE_F32, [1, 2], [1.0, 2.0]
                )
            },
        ),
    )

    with pytest.raises(RuntimeError, match="engine submission rejected"):
        servicer._submit_to_engine(mapped_mm)

    assert real_llm.generate_calls == 1
    assert len(created_mm_params) == 1
    mm_p = created_mm_params[0]
    assert mm_p.to_handle_keys == ["multimodal_data"]
    assert mm_p.release_calls == 1
    assert isinstance(mm_p.multimodal_data, dict)
    assert mm_p.multimodal_data["mrope_config"] == {
        "mrope_position_ids": mrope_ids_handle,
        "mrope_position_deltas": mrope_deltas_handle,
    }
    # Matching mRoPE handle refs were cleared on disaggregated_params before release_handles()
    # so a subsequent _release_mapped_mrope_handles() in finally does not double-release them.
    assert disagg_dp.mrope_position_ids_handle is None
    assert disagg_dp.mrope_position_deltas_handle is None
    ss._release_mapped_mrope_handles(mapped_mm)
    assert mrope_releases == []

    # 2) PreprocessedInputs construction failure also releases MultimodalParams handles.
    def _failing_preprocessed_inputs(**_kw: object) -> object:
        raise ValueError("PreprocessedInputs validation failed")

    setattr(stub_llm_mod, "PreprocessedInputs", _failing_preprocessed_inputs)
    created_mm_params.clear()
    with pytest.raises(ValueError, match="PreprocessedInputs validation failed"):
        ss._build_engine_inputs(mapped_mm, llm=real_llm)
    assert len(created_mm_params) == 1
    assert created_mm_params[0].release_calls == 1


def test_cancel_unstarted_run_request_task_emits_terminal_and_cleans_up_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a newly spawned _run_request before its first step emits CANCELLED and cleans up."""
    from tensorrt_llm.executor.grpc import session_servicer as ss

    async def _run() -> None:
        mrope_releases: list[object] = []
        monkeypatch.setattr(
            ss,
            "_release_shared_handle_if_needed",
            lambda h: mrope_releases.append(h),
        )

        # 1) Same-turn SubmitBatch + CancelBatch before _run_request's first loop step:
        #    req_state.started is still False, so _cancel_request_state must NOT cancel the raw
        #    Task before _run_request enters try/finally. The task runs its first step, emits
        #    FINISH_REASON_CANCELLED with the cancel reason, skips generate_async, and cleans up.
        llm = FakeLLM(disagg_backend="nixl")
        server = EngineGrpcServer(
            "127.0.0.1", 0, llm, "m-unstarted-cancel", health_check_interval_s=0
        )
        servicer = server.session_servicer
        limits = pb.session_pb2.SessionLimits(max_rows_per_frame=64, max_frame_bytes=65536)
        sess = ss._SessionState(
            servicer,
            session_id=7001,
            frontend_label="unstarted-cancel",
            effective_minor=1,
            capabilities=server.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )
        servicer._sessions[sess.session_id] = sess

        disagg_id = (1 << 41) + 91
        req_ctx = make_basic_request(
            handle=11,
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            disagg=pb.request_pb2.DisaggParams(
                request_id=disagg_id,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            ),
        )
        await servicer._handle_submit_batch(sess, pb.session_pb2.SubmitBatch(requests=[req_ctx]))

        # Immediately cancel before yielding to the event loop: task has not started yet.
        req_state = sess.inflight[11]
        assert req_state.started is False
        assert req_state.task is not None
        assert disagg_id in servicer._active_disagg_ids
        fake_mrope_id = {"handle": "unstarted-mrope-id"}
        if req_state.mapped.disaggregated_params is not None:
            setattr(
                req_state.mapped.disaggregated_params,
                "mrope_position_ids_handle",
                fake_mrope_id,
            )

        servicer._handle_cancel_batch(
            sess,
            pb.session_pb2.CancelBatch(
                cancels=[
                    pb.session_pb2.CancelItem(
                        handle=11,
                        reason=pb.common_pb2.CANCEL_REASON_DEADLINE,
                    )
                ]
            ),
        )
        assert req_state.task.cancelling() == 0
        await asyncio.wait_for(req_state.task, timeout=3.0)

        assert req_state.started is True
        assert 11 not in sess.inflight
        assert disagg_id not in servicer._active_disagg_ids
        assert len(llm.submitted_calls) == 0
        assert fake_mrope_id in mrope_releases

        terminal_rows: list[wire_codec.FrameRow] = []
        while True:
            msg = sess.pop_next_server_message()
            if msg is None:
                break
            if msg.WhichOneof("payload") == "frame":
                terminal_rows.extend(wire_codec.decode_frame(msg.frame))
        assert len(terminal_rows) == 1
        assert terminal_rows[0].handle == 11
        assert terminal_rows[0].finish == pb.common_pb2.FINISH_REASON_CANCELLED
        assert terminal_rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
        assert terminal_rows[0].extra is not None
        assert (
            terminal_rows[0].extra.final_info.cancel_reason == pb.common_pb2.CANCEL_REASON_DEADLINE
        )

        # 2) External direct task.cancel() on an unstarted task still invokes _cleanup_unstarted_task
        #    done callback to release inflight, _active_disagg_ids, and mRoPE handles.
        mrope_releases.clear()
        disagg_id2 = (1 << 41) + 92
        req_ctx2 = make_basic_request(
            handle=12,
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            disagg=pb.request_pb2.DisaggParams(
                request_id=disagg_id2,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            ),
        )
        await servicer._handle_submit_batch(sess, pb.session_pb2.SubmitBatch(requests=[req_ctx2]))
        req_state2 = sess.inflight[12]
        assert req_state2.started is False
        assert req_state2.task is not None
        fake_mrope_id2 = {"handle": "unstarted-mrope-id-2"}
        if req_state2.mapped.disaggregated_params is not None:
            setattr(
                req_state2.mapped.disaggregated_params,
                "mrope_position_ids_handle",
                fake_mrope_id2,
            )

        req_state2.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await req_state2.task
        await asyncio.sleep(0)

        assert req_state2.started is False
        assert 12 not in sess.inflight
        assert disagg_id2 not in servicer._active_disagg_ids
        assert fake_mrope_id2 in mrope_releases

    run_async(_run())


def test_context_only_releases_handoff_on_cancel_and_disconnect_race() -> None:
    """CONTEXT_ONLY releases live KV handoffs when prefill completes racing with cancel/disconnect."""

    async def _run() -> None:
        released_calls: list[list[tuple[str, int]]] = []

        def _release_handoffs(keys: list[tuple[str, int]]) -> list[str]:
            released_calls.append(list(keys))
            return ["released"] * len(keys)

        class _RaceContextHandle:
            """Yields a live CONTEXT_ONLY KV handoff after gate opens even if abort() was called."""

            def __init__(self, prompt_ids: list[int], did: int, gate: asyncio.Event) -> None:
                self._prompt_ids = prompt_ids
                self._did = did
                self._gate = gate
                self.aborted = False

            def abort(self) -> None:
                self.aborted = True

            async def __aiter__(self) -> AsyncIterator[FakeResult]:
                await self._gate.wait()
                out_dp = types.SimpleNamespace(
                    request_type="context_only",
                    ctx_request_id=self._did,
                    disagg_request_id=self._did,
                    ctx_info_endpoint="tcp://127.0.0.1:9500",
                    opaque_state=b"kv-live-handoff",
                    first_gen_tokens=[42],
                )
                yield FakeResult(
                    prompt_token_ids=self._prompt_ids,
                    finished=True,
                    iter=1,
                    decoding_iter=1,
                    outputs=[
                        FakeOutput(
                            index=0,
                            token_ids=[42],
                            finish_reason="stop",
                            disaggregated_params=out_dp,
                        )
                    ],
                )

        # 1) Race with CancelBatch: prefill allocates a live KV handoff while cancelled_reason
        #    is already set (engine abort races with prefill completion). Server suppresses
        #    CONTEXT_DONE, emits CANCELLED, and releases the live handoff immediately.
        llm = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release_handoffs)
        cancel_gate = asyncio.Event()
        disconnect_gate = asyncio.Event()
        req1_submitted = asyncio.Event()
        req2_submitted = asyncio.Event()
        did_cancel = (1 << 41) + 301
        did_disconnect = (1 << 41) + 302

        def _handler(inputs: dict[str, list[int]], **kwargs: object) -> _RaceContextHandle:
            dp = kwargs["disaggregated_params"]
            did = int(getattr(dp, "disagg_request_id", 0))
            if did == did_cancel:
                req1_submitted.set()
                return _RaceContextHandle(list(inputs["prompt_token_ids"]), did, cancel_gate)
            req2_submitted.set()
            return _RaceContextHandle(list(inputs["prompt_token_ids"]), did, disconnect_gate)

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-ctx-race",
            instance_id="ctx-race-inst",
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            await _submit_requests(
                call,
                [
                    make_basic_request(
                        handle=1,
                        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                        disagg=pb.request_pb2.DisaggParams(
                            request_id=did_cancel,
                            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                        ),
                    )
                ],
            )
            await asyncio.wait_for(req1_submitted.wait(), timeout=3.0)
            req_state = sess.inflight[1]
            # Simulate CancelBatch setting cancelled_reason concurrently with prefill finishing
            # and yielding a result containing a live KV handoff before task cancellation.
            req_state.cancelled_reason = pb.common_pb2.CANCEL_REASON_DEADLINE
            cancel_gate.set()

            term_rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            term_row = [
                r
                for r in term_rows
                if r.handle == 1 and (r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
            ][0]

            assert term_row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert term_row.extra is not None
            assert not term_row.extra.HasField("handoff")
            assert server.session_servicer.disagg_counters.context_done_emitted == 0
            assert released_calls == [[("ctx-race-inst", did_cancel)]]
            assert server.session_servicer.disagg_counters.released_undelivered_handoffs == 1

            # 2) Race with session disconnect (sess.closed becomes True before prefill yields):
            #    suppressed handoff in _run_request must be released on the backend.
            released_calls.clear()
            await _submit_requests(
                call,
                [
                    make_basic_request(
                        handle=2,
                        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                        disagg=pb.request_pb2.DisaggParams(
                            request_id=did_disconnect,
                            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                        ),
                    )
                ],
            )
            await asyncio.wait_for(req2_submitted.wait(), timeout=3.0)
            req_state2 = sess.inflight[2]
            assert req_state2.task is not None
            sess.closed = True
            disconnect_gate.set()
            await asyncio.wait_for(req_state2.task, timeout=3.0)

            assert released_calls == [[("ctx-race-inst", did_disconnect)]]
            assert server.session_servicer.disagg_counters.released_undelivered_handoffs == 2
            assert server.session_servicer.disagg_counters.context_done_emitted == 0

    run_async(_run())


def test_context_only_finally_releases_handoff_on_suspended_cancel_and_post_handoff_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CONTEXT_ONLY releases fallback or observed KV handoffs in finally on cancel and encode error."""
    import tensorrt_llm.executor.grpc.session_servicer as ss

    async def _run() -> None:
        released_calls: list[list[tuple[str, int]]] = []

        def _release_handoffs(keys: list[tuple[str, int]]) -> list[str]:
            released_calls.append(list(keys))
            return ["released"] * len(keys)

        class _SuspendedContextHandle:
            """Suspends at __aiter__ until cancelled without yielding a result."""

            def __init__(self, entered: asyncio.Event) -> None:
                self._entered = entered
                self._never = asyncio.Event()
                self.aborted = False

            def abort(self) -> None:
                self.aborted = True

            async def __aiter__(self) -> AsyncIterator[FakeResult]:
                self._entered.set()
                await self._never.wait()
                if False:
                    yield FakeResult()

        class _ObservedHandoffHandle:
            """Yields a completed CONTEXT_ONLY result carrying a live KV handoff."""

            def __init__(self, prompt_ids: list[int], ctx_inst: str, did: int) -> None:
                self._prompt_ids = prompt_ids
                self._ctx_inst = ctx_inst
                self._did = did

            async def __aiter__(self) -> AsyncIterator[FakeResult]:
                out_dp = types.SimpleNamespace(
                    request_type="context_only",
                    ctx_instance_id=self._ctx_inst,
                    ctx_request_id=self._did,
                    disagg_request_id=self._did,
                    ctx_info_endpoint="tcp://127.0.0.1:9500",
                    opaque_state=b"kv-live-handoff",
                    first_gen_tokens=[42],
                )
                yield FakeResult(
                    prompt_token_ids=self._prompt_ids,
                    finished=True,
                    iter=1,
                    decoding_iter=1,
                    outputs=[
                        FakeOutput(
                            index=0,
                            token_ids=[42],
                            finish_reason="stop",
                            disaggregated_params=out_dp,
                        )
                    ],
                )

        did_cancel = (1 << 41) + 401
        did_encode_err = (1 << 41) + 402
        suspended_entered = asyncio.Event()
        suspended_handles: list[_SuspendedContextHandle] = []

        def _handler(
            inputs: dict[str, list[int]], **kwargs: object
        ) -> _SuspendedContextHandle | _ObservedHandoffHandle:
            dp = kwargs["disaggregated_params"]
            did = int(getattr(dp, "disagg_request_id", 0))
            if did == did_cancel:
                hdl = _SuspendedContextHandle(suspended_entered)
                suspended_handles.append(hdl)
                return hdl
            return _ObservedHandoffHandle(list(inputs["prompt_token_ids"]), "ctx-observed", did)

        llm = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_release_handoffs)
        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-ctx-finally-release",
            instance_id="ctx-fallback-inst",
        ) as (server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            sid = acc.accepted.session_id
            sess = server.session_servicer._sessions[sid]

            # (a) PHASE_CONTEXT_ONLY cancelled while suspended at `async for result in engine_handle`
            #     releases the fallback (default_inst, disagg_request_id) KV handoff in finally.
            await _submit_requests(
                call,
                [
                    make_basic_request(
                        handle=1,
                        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                        disagg=pb.request_pb2.DisaggParams(
                            request_id=did_cancel,
                            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                        ),
                    )
                ],
            )
            await asyncio.wait_for(suspended_entered.wait(), timeout=3.0)
            await call.write(
                pb.session_pb2.ClientMessage(
                    cancel_batch=pb.session_pb2.CancelBatch(
                        cancels=[
                            pb.session_pb2.CancelItem(
                                handle=1,
                                reason=pb.common_pb2.CANCEL_REASON_DEADLINE,
                            )
                        ]
                    )
                )
            )

            cancel_rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            cancel_row = [
                row
                for row in cancel_rows
                if row.handle == 1 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
            ][0]

            assert cancel_row.finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert cancel_row.extra is not None
            assert not cancel_row.extra.HasField("handoff")
            assert len(suspended_handles) == 1 and suspended_handles[0].aborted is True
            assert 1 not in sess.inflight
            assert released_calls == [[("ctx-fallback-inst", did_cancel)]]
            assert server.session_servicer.disagg_counters.released_undelivered_handoffs == 1
            assert server.session_servicer.disagg_counters.context_done_emitted == 0

            # (b) PHASE_CONTEXT_ONLY post-handoff encoding error (build_signed_handoff raises)
            #     releases the observed KV handoff in finally and emits FINISH_REASON_ERROR.
            released_calls.clear()

            def _boom_signed_handoff(*_args: object, **_kwargs: object) -> ProtoMessage:
                raise RuntimeError("simulated handoff encoding failure")

            monkeypatch.setattr(ss, "build_signed_handoff", _boom_signed_handoff)

            await _submit_requests(
                call,
                [
                    make_basic_request(
                        handle=2,
                        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                        disagg=pb.request_pb2.DisaggParams(
                            request_id=did_encode_err,
                            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                        ),
                    )
                ],
            )

            err_rows, _ = await _collect_rows_until_done(call, expected_handles=1)
            err_row = [
                row
                for row in err_rows
                if row.handle == 2 and (row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
            ][0]

            assert err_row.finish == pb.common_pb2.FINISH_REASON_ERROR
            assert err_row.extra is not None
            assert not err_row.extra.HasField("handoff")
            assert err_row.extra.error.code == pb.common_pb2.ERROR_CODE_INTERNAL
            assert "simulated handoff encoding failure" in err_row.extra.error.message
            assert 2 not in sess.inflight
            assert len(released_calls) == 1
            assert set(released_calls[0]) == {
                ("ctx-observed", did_encode_err),
                ("ctx-fallback-inst", did_encode_err),
            }
            assert server.session_servicer.disagg_counters.context_done_emitted == 0
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_base_llm_detection_delegation_magicmock_and_factory_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _is_real_base_llm and _resolve_preprocessed_inputs_factory edge cases."""
    from unittest import mock

    from tensorrt_llm.executor.grpc import session_servicer as ss
    from tensorrt_llm.executor.grpc.request_mapper import MappedRequest

    class _StubPreprocessedInputs:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _StubBaseLLM:
        def _preprocess(self, *_a: object, **_kw: object) -> object:
            return None

    class _DelegatingProxy:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    # Module with a throwing __getattr__ (like ray/stub.py) must not crash MRO resolution.
    throwing_mod = types.ModuleType("_test_throwing_getattr_mod")

    def _boom(name: str) -> object:
        raise RuntimeError(f"unexpected dynamic attribute access: {name}")

    setattr(throwing_mod, "__getattr__", _boom)
    monkeypatch.setitem(sys.modules, throwing_mod.__name__, throwing_mod)

    stub_llm_mod = types.ModuleType("tensorrt_llm.llmapi.llm")
    _StubBaseLLM.__module__ = "tensorrt_llm.llmapi.llm"
    setattr(stub_llm_mod, "BaseLLM", _StubBaseLLM)
    setattr(stub_llm_mod, "PreprocessedInputs", _StubPreprocessedInputs)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.llm", stub_llm_mod)

    class _SubInThrowingMod(_StubBaseLLM):
        pass

    _SubInThrowingMod.__module__ = throwing_mod.__name__

    # 1) MagicMock must NOT be misclassified as a real BaseLLM.
    assert ss._is_real_base_llm(mock.MagicMock()) is False

    # 2) Delegating wrapper around BaseLLM is detected and resolves PreprocessedInputs.
    proxy = _DelegatingProxy(_StubBaseLLM())
    assert ss._is_real_base_llm(proxy) is True
    assert ss._resolve_preprocessed_inputs_factory(proxy) is _StubPreprocessedInputs

    # 3) Subclass in a module with throwing __getattr__ safely resolves base-class factory.
    sub_llm = _SubInThrowingMod()
    assert ss._is_real_base_llm(sub_llm) is True
    assert ss._resolve_preprocessed_inputs_factory(sub_llm) is _StubPreprocessedInputs

    # 4) Missing PreprocessedInputs raises clear RuntimeError when BaseLLM lacks a factory.
    delattr(stub_llm_mod, "PreprocessedInputs")
    mapped_enc = MappedRequest(
        handle=1,
        request_id="enc-missing-factory",
        prompt_tokens=[1, 2],
        encoder_input_tokens=[10, 20],
        phase=pb.common_pb2.PHASE_AGGREGATED,
        streaming=True,
        queue_age_us=None,
        sampling_params=None,
        effective_max_tokens=4,
        max_tokens_clamped=False,
        stop_sequences=[],
        bad_sequences=[],
        end_id=2,
        pad_id=0,
        ignore_eos=False,
    )
    with pytest.raises(RuntimeError, match="PreprocessedInputs factory is required"):
        ss._build_engine_inputs(mapped_enc, llm=_StubBaseLLM())
    # Explicit factory still works even if module lacks PreprocessedInputs.
    out = ss._build_engine_inputs(
        mapped_enc,
        llm=_StubBaseLLM(),
        preprocessed_inputs_factory=_StubPreprocessedInputs,
    )
    assert isinstance(out, _StubPreprocessedInputs)


def test_non_streaming_generation_logits_passes_streaming_false_and_accumulates_step_chunks() -> (
    None
):
    """Non-streaming generation_logits requests pass streaming=False and preserve all token rows."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=64)

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            ptoks = list(inputs["prompt_token_ids"])
            # Emit 3 one-token engine chunks where each output carries only that step's [1, 4]
            # generation_logits slice. Final non-streaming tensor must have 3 rows ([3, 4]).
            step1 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [1.0, 2.0, 3.0, 4.0])
            step2 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [5.0, 6.0, 7.0, 8.0])
            step3 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [9.0, 10.0, 11.0, 12.0])
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        outputs=[
                            FakeOutput(index=0, token_ids=[10], generation_logits=step1),
                        ],
                    ),
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=2,
                        decoding_iter=2,
                        outputs=[
                            FakeOutput(index=0, token_ids=[10, 11], generation_logits=step2),
                        ],
                    ),
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=3,
                        decoding_iter=3,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11, 12],
                                finish_reason="length",
                                generation_logits=step3,
                            ),
                        ],
                    ),
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-nonstream-logits") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _acc = await _open_session(stub)
            req = make_basic_request(
                handle=1,
                streaming=False,
                max_tokens=3,
                output=pb.request_pb2.OutputOptions(
                    tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
                ),
            )
            await _submit_requests(call, [req])
            rows, rejected = await _collect_rows_until_done(call, expected_handles=1)
            assert rejected == []
            assert len(llm.submitted_calls) == 1
            assert llm.submitted_calls[0]["streaming"] is False

            final_rows = [r for r in rows if r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL]
            assert len(final_rows) == 1
            assert final_rows[0].tokens == [10, 11, 12]
            assert final_rows[0].extra is not None
            gen_tensors = [
                t
                for t in final_rows[0].extra.final_info.tensors
                if t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS
            ]
            assert len(gen_tensors) == 1
            gt = gen_tensors[0]
            assert gt.token_range.begin == 0 and gt.token_range.end == 3
            assert list(gt.ref.shape) == [3, 4]
            vals = list(struct.unpack("<12f", bytes(gt.ref.inline_bytes)))
            assert vals == [float(i) for i in range(1, 13)]
            await _close_session_and_expect_eof(call, timeout=3.0)

    run_async(_run())


def test_preprocessed_mrope_releases_superseded_handoff_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When preprocessed inputs supply mRoPE config, superseded handoff handles are released."""
    from tensorrt_llm.executor.grpc import session_servicer as ss
    from tensorrt_llm.executor.grpc.request_mapper import MappedMultimodalInput, MappedRequest

    class _StubMultimodalParams:
        def __init__(
            self,
            multimodal_input: object = None,
            multimodal_data: dict[str, object] | None = None,
        ) -> None:
            self.multimodal_input = multimodal_input
            self.multimodal_data = multimodal_data

        def has_content(self) -> bool:
            return bool(self.multimodal_input is not None or self.multimodal_data)

        def to_handle(self, _key: str) -> None:
            assert isinstance(self.multimodal_data, dict)
            mrope = self.multimodal_data.get("mrope_config")
            if isinstance(mrope, dict):
                mrope["mrope_position_ids"] = {"handle": "preprocessed-ids"}
                mrope["mrope_position_deltas"] = {"handle": "preprocessed-deltas"}

    class _StubBaseMMProc:
        pass

    stub_mm_mod = types.ModuleType("tensorrt_llm.inputs.multimodal")
    setattr(stub_mm_mod, "MULTIMODAL_ENCODER_ITEM_METADATA_KEY", "multimodal_encoder_item_metadata")
    setattr(stub_mm_mod, "MultimodalInput", object)
    setattr(stub_mm_mod, "MultimodalItemMetadata", object)
    setattr(stub_mm_mod, "MultimodalItemPartition", object)
    setattr(stub_mm_mod, "MultimodalParams", _StubMultimodalParams)
    stub_reg_mod = types.ModuleType("tensorrt_llm.inputs.registry")
    setattr(stub_reg_mod, "BaseMultimodalInputProcessor", _StubBaseMMProc)
    setattr(stub_reg_mod, "maybe_compute_mm_embed_cumsum", lambda *_a: None)

    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.multimodal", stub_mm_mod)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.inputs.registry", stub_reg_mod)

    released: list[object] = []
    monkeypatch.setattr(ss, "_release_shared_handle_if_needed", lambda h: released.append(h))

    handoff_ids = {"handle": "handoff-ids"}
    handoff_deltas = {"handle": "handoff-deltas"}
    dp = types.SimpleNamespace(
        mrope_position_ids_handle=handoff_ids,
        mrope_position_deltas_handle=handoff_deltas,
    )
    mapped = MappedRequest(
        handle=1,
        request_id="mrope-replace",
        prompt_tokens=[1, 2, 3],
        encoder_input_tokens=None,
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        streaming=True,
        queue_age_us=None,
        sampling_params=None,
        effective_max_tokens=4,
        max_tokens_clamped=False,
        stop_sequences=[],
        bad_sequences=[],
        end_id=2,
        pad_id=0,
        ignore_eos=False,
        disaggregated_params=dp,
        multimodal_input=MappedMultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs={
                "mrope_config.mrope_position_ids": "raw-ids",
                "mrope_config.mrope_position_deltas": "raw-deltas",
            },
        ),
    )

    mm_params = ss._build_preprocessed_multimodal_params(mapped, FakeLLM())
    assert mm_params is not None
    # Superseded handoff pair was released; replacement pair remains live on dp.
    assert released == [handoff_ids, handoff_deltas]
    assert dp.mrope_position_ids_handle == {"handle": "preprocessed-ids"}
    assert dp.mrope_position_deltas_handle == {"handle": "preprocessed-deltas"}

    # Identical replacement must NOT release the live handle.
    released.clear()

    class _IdentityMMParams(_StubMultimodalParams):
        def to_handle(self, _key: str) -> None:
            return None

    setattr(stub_mm_mod, "MultimodalParams", _IdentityMMParams)
    same_ids = dp.mrope_position_ids_handle
    same_deltas = dp.mrope_position_deltas_handle
    mapped_same = dataclasses.replace(
        mapped,
        multimodal_input=MappedMultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs={
                "mrope_config.mrope_position_ids": same_ids,
                "mrope_config.mrope_position_deltas": same_deltas,
            },
        ),
    )
    ss._build_preprocessed_multimodal_params(mapped_same, FakeLLM())
    assert released == []
    assert dp.mrope_position_ids_handle is same_ids
    assert dp.mrope_position_deltas_handle is same_deltas


def test_disagg_id_remains_claimed_during_disconnect_cleanup() -> None:
    """Another stream cannot claim an active disagg_request_id until old request cleanup completes."""

    async def _run() -> None:
        release_entered = asyncio.Event()
        release_gate = asyncio.Event()
        req_entered = asyncio.Event()

        async def _slow_release_handoffs(keys: list[tuple[str, int]]) -> list[str]:
            release_entered.set()
            await release_gate.wait()
            return ["released"] * len(keys)

        class _WaitingCtxHandle:
            def __init__(self) -> None:
                self._never = asyncio.Event()

            def abort(self) -> None:
                return None

            async def __aiter__(self) -> AsyncIterator[FakeResult]:
                req_entered.set()
                await self._never.wait()
                if False:
                    yield FakeResult()

        llm = FakeLLM(disagg_backend="nixl", release_handoffs_fn=_slow_release_handoffs)  # type: ignore[arg-type]
        llm.custom_handler = lambda _inputs, **_kw: _WaitingCtxHandle()  # type: ignore[assignment]
        disagg_id = (1 << 41) + 701

        async with running_server_channel(llm, "m-disagg-claim", instance_id="ctx-claim") as (
            server,
            ch,
        ):
            stub = grpc_stubs.SessionServiceStub(ch)
            call1, _ = await _open_session(stub)
            call2, _ = await _open_session(stub)

            req_ctx = make_basic_request(
                handle=1,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=disagg_id,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
            )
            await _submit_requests(call1, [req_ctx])
            await asyncio.wait_for(req_entered.wait(), timeout=3.0)

            # Disconnect stream 1; its _run_request finally pauses inside _slow_release_handoffs.
            call1.cancel()
            await asyncio.wait_for(release_entered.wait(), timeout=3.0)

            try:
                # While cleanup is suspended, stream 2 must NOT be able to claim the same disagg ID.
                req_dup = make_basic_request(
                    handle=2,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=disagg_id,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                )
                await _submit_requests(call2, [req_dup])
                ack_msg = await asyncio.wait_for(call2.read(), timeout=3.0)
                assert ack_msg.WhichOneof("payload") == "submit_ack"
                assert len(ack_msg.submit_ack.rejected) == 1
                assert (
                    ack_msg.submit_ack.rejected[0].error.code
                    == pb.common_pb2.ERROR_CODE_ALREADY_EXISTS
                )
            finally:
                release_gate.set()

            # Wait until stream 1 cleanup finishes and releases the disagg ID claim.
            for _ in range(100):
                if disagg_id not in server.session_servicer._active_disagg_ids:
                    break
                await asyncio.sleep(0.02)
            assert disagg_id not in server.session_servicer._active_disagg_ids

            # Now stream 2 can cleanly claim the same disagg ID on a new request.
            llm.custom_handler = None
            req_ok = make_basic_request(
                handle=3,
                phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                disagg=pb.request_pb2.DisaggParams(
                    request_id=disagg_id,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                ),
            )
            await _submit_requests(call2, [req_ok])
            rows, rejected = await _collect_rows_until_done(call2, expected_handles=1)
            assert rejected == []
            assert any(r.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE for r in rows)
            await _close_session_and_expect_eof(call2, timeout=3.0)

    run_async(_run())


def test_final_output_encoding_failure_emits_terminal_error_and_request_done() -> None:
    """TensorDeliveryError in _make_final_info leaves seq unfinished so error path emits REQUEST_DONE."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=32)

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            # Oversized generation_logits (256 bytes > 64-byte inline limit) under INLINE-only.
            big_logits = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [2, 32], [0.25] * (2 * 32))
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=list(inputs["prompt_token_ids"]),
                        iter=1,
                        decoding_iter=2,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11],
                                finish_reason="length",
                                generation_logits=big_logits,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-final-enc-err",
            limits_overrides={"max_inline_tensor_bytes": 64},
        ) as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _ = await _open_session(
                stub,
                deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
                max_inline_tensor_bytes=64,
            )
            req = make_basic_request(
                handle=1,
                streaming=False,
                max_tokens=2,
                output=pb.request_pb2.OutputOptions(
                    tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
                ),
            )
            await _submit_requests(call, [req])
            rows, rejected = await _collect_rows_until_done(call, expected_handles=1, timeout=3.0)
            assert rejected == []
            assert len(rows) == 1
            assert rows[0].handle == 1
            assert rows[0].finish == pb.common_pb2.FINISH_REASON_ERROR
            assert rows[0].row_flags & wire_codec.ROW_FLAG_SEQ_FINAL
            assert rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            assert rows[0].extra is not None
            assert rows[0].extra.error.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
            assert rows[0].extra.error.field == "output.tensors"
            await _close_session_and_expect_eof(call, timeout=3.0)

    run_async(_run())


def test_single_oversized_row_respects_max_frame_bytes_both_serializers() -> None:
    """Single rows exceeding max_frame_bytes are split or replaced so frames never exceed the limit."""
    from tensorrt_llm.executor.grpc import session_servicer as ss

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-oversized-row",
            health_check_interval_s=0,
            limits_overrides={"max_frame_bytes": 1024},
        )
        servicer = server.session_servicer
        limits = pb.session_pb2.SessionLimits(max_rows_per_frame=64, max_frame_bytes=1024)

        # 1) Non-streaming final row with 300 tokens (1,200 bytes of token data alone > 1,024):
        #    both protobuf and raw-bytes serializers split tokens across frames <= 1,024 bytes.
        big_tokens = list(range(100, 400))
        final_extra = pb.output_pb2.RowExtra(
            final_info=pb.output_pb2.FinalInfo(
                usage=pb.output_pb2.Usage(prompt_tokens=3, completion_tokens=300),
                decoding=pb.output_pb2.DecodingStats(decoding_iter=300),
            )
        )
        for use_raw in (False, True):
            sess = ss._SessionState(
                servicer,
                session_id=100 + int(use_raw),
                frontend_label="oversized-split",
                effective_minor=1,
                capabilities=server.capabilities,
                limits=limits,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
                want_iteration_stats=False,
            )
            big_row = wire_codec.FrameRow(
                handle=7,
                seq=0,
                tokens=list(big_tokens),
                finish=pb.common_pb2.FINISH_REASON_LENGTH,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=final_extra,
            )
            sess.enqueue_rows([big_row], iter_no=1)

            decoded_rows: list[wire_codec.FrameRow] = []
            frame_count = 0
            while True:
                if use_raw:
                    popped = sess.pop_next_server_message_bytes()
                    if popped is None:
                        break
                    raw, is_frame, _, _ = popped
                    assert is_frame is True
                    assert len(raw) <= 1024
                    kind, parsed = wire_codec.parse_server_message(raw)
                    assert kind == "frame" and isinstance(parsed, wire_codec.DecodedFrame)
                    decoded_rows.extend(parsed.rows)
                else:
                    msg = sess.pop_next_server_message()
                    if msg is None:
                        break
                    assert msg.WhichOneof("payload") == "frame"
                    assert msg.frame.ByteSize() <= 1024
                    decoded_rows.extend(wire_codec.decode_frame(msg.frame))
                frame_count += 1

            assert frame_count >= 2
            assert [tok for r in decoded_rows for tok in r.tokens] == big_tokens
            assert decoded_rows[0].row_flags & wire_codec.ROW_FLAG_FIRST_ROW
            assert decoded_rows[-1].row_flags & wire_codec.ROW_FLAG_SEQ_FINAL
            assert decoded_rows[-1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            assert decoded_rows[-1].finish == pb.common_pb2.FINISH_REASON_LENGTH
            assert all(
                not (
                    r.row_flags & (wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE)
                )
                for r in decoded_rows[:-1]
            )

        # 2) Unsplittable oversized row (0 tokens, huge RowExtra) -> bounded terminal ERROR <= 1024 B.
        for use_raw in (False, True):
            sess2 = ss._SessionState(
                servicer,
                session_id=200 + int(use_raw),
                frontend_label="oversized-err",
                effective_minor=1,
                capabilities=server.capabilities,
                limits=limits,
                preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
                want_iteration_stats=False,
            )
            huge_extra = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_INTERNAL,
                    message="x" * 2048,
                )
            )
            unsplittable_row = wire_codec.FrameRow(
                handle=9,
                seq=0,
                tokens=[],
                finish=pb.common_pb2.FINISH_REASON_ERROR,
                row_flags=(
                    wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=huge_extra,
            )
            sess2.enqueue_rows([unsplittable_row], iter_no=1)
            if use_raw:
                popped = sess2.pop_next_server_message_bytes()
                assert popped is not None
                raw, is_frame, _, _ = popped
                assert is_frame is True
                assert len(raw) <= 1024
                kind, parsed = wire_codec.parse_server_message(raw)
                assert kind == "frame" and isinstance(parsed, wire_codec.DecodedFrame)
                out_rows = parsed.rows
            else:
                msg = sess2.pop_next_server_message()
                assert msg is not None and msg.WhichOneof("payload") == "frame"
                assert msg.frame.ByteSize() <= 1024
                out_rows = wire_codec.decode_frame(msg.frame)
            assert len(out_rows) == 1
            assert out_rows[0].finish == pb.common_pb2.FINISH_REASON_ERROR
            assert out_rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            assert out_rows[0].extra is not None
            assert out_rows[0].extra.error.code == pb.common_pb2.ERROR_CODE_INTERNAL
            assert "max_frame_bytes" in out_rows[0].extra.error.message

    run_async(_run())


def test_inline_only_session_rejects_streaming_generation_logits_before_engine_call() -> None:
    """INLINE-only session rejects streaming generation_logits at SubmitAck without calling engine."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=32)
        async with running_server_channel(llm, "m-inline-stream-reject") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, _ = await _open_session(
                stub,
                deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
            )
            req = make_basic_request(
                handle=1,
                streaming=True,
                max_tokens=2,
                output=pb.request_pb2.OutputOptions(
                    tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
                ),
            )
            await _submit_requests(call, [req])
            ack_msg = await asyncio.wait_for(call.read(), timeout=3.0)
            assert ack_msg.WhichOneof("payload") == "submit_ack"
            assert len(ack_msg.submit_ack.rejected) == 1
            rej = ack_msg.submit_ack.rejected[0]
            assert rej.handle == 1
            assert rej.error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
            assert rej.error.field == "output.tensors.generation_logits"
            assert len(llm.submitted_calls) == 0
            await _close_session_and_expect_eof(call, timeout=3.0)

    run_async(_run())


def test_server_stop_shielded_from_first_caller_cancellation_and_separate_native_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling first stop() waiter keeps shutdown running; native message limits stay separate."""
    from tensorrt_llm.executor.grpc.server import _resolve_native_message_limits

    # 1) _resolve_native_message_limits preserves distinct receive vs send limits.
    recv_lim, send_lim = _resolve_native_message_limits(
        [
            ("grpc.max_receive_message_length", 1 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ]
    )
    assert recv_lim == 1 * 1024 * 1024
    assert send_lim == 64 * 1024 * 1024

    # 2) Cancelling the first stop() caller does not abandon shutdown; a second stop() completes it.
    async def _run() -> None:
        llm = FakeLLM()
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-stop-shield",
            health_check_interval_s=0,
            server_impl="python",
        )
        await srv.start()
        assert srv._server is not None

        drain_entered = asyncio.Event()
        drain_release = asyncio.Event()
        orig_stop = srv._server.stop
        stop_finished = False

        async def _slow_stop(grace: float | None = None) -> None:
            nonlocal stop_finished
            drain_entered.set()
            await drain_release.wait()
            await orig_stop(grace=grace)
            stop_finished = True

        monkeypatch.setattr(srv._server, "stop", _slow_stop)

        first_stop = asyncio.create_task(srv.stop(grace=2.0))
        try:
            await asyncio.wait_for(drain_entered.wait(), timeout=3.0)
            first_stop.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first_stop

            # Underlying shutdown task must still be running, not cancelled.
            assert srv._stop_task is not None
            assert not srv._stop_task.cancelled()

            second_stop = asyncio.create_task(srv.stop(grace=2.0))
            drain_release.set()
            await asyncio.wait_for(second_stop, timeout=3.0)
            assert stop_finished is True
            assert srv._server_started is False
        finally:
            drain_release.set()
            if srv._stop_task is not None and not srv._stop_task.done():
                await asyncio.gather(srv._stop_task, return_exceptions=True)

    run_async(_run())


def test_time_breakdown_continuations_preceded_by_first_row_prompt_info() -> None:
    """When cont_tb_rows is emitted without cont_plp_rows, FIRST_ROW+PromptInfo precedes it."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=64, max_seq_len=256)
        llm.args.return_perf_metrics = True

        # Build enough StepTiming entries so TimeBreakdown splits inline under max_frame_bytes=1024.
        tb = {
            "steps": [
                {
                    "iter": idx + 1,
                    "forward_start_us": idx * 100 + 10,
                    "forward_end_us": idx * 100 + 50,
                    "sample_start_us": idx * 100 + 50,
                    "sample_end_us": idx * 100 + 60,
                    "token_us": idx * 100 + 60,
                    "gpu_forward_ms": 0.04,
                }
                for idx in range(40)
            ],
            "ctx_gpu_forward_ms": 0.12,
        }

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            # Single-step final result with no prompt_logprobs -> batch_rows holds FIRST_ROW + SEQ_FINAL,
            # while _make_final_info produces cont_tb_rows (has_more=True).
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        decoding_iter=40,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11],
                                finish_reason="length",
                                time_breakdown=tb,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(
            llm,
            "m-tb-order",
            limits_overrides={"max_frame_bytes": 1024},
            enable_shm=False,
        ) as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            # Restrict deliveries to INLINE only so _split_time_breakdown_pieces emits continuation rows.
            call, acc = await _open_session(
                stub,
                deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
            )
            assert acc.WhichOneof("payload") == "accepted"

            req = make_basic_request(
                handle=1,
                prompt_tokens=[1, 2, 3],
                max_tokens=2,
                streaming=False,
                output=pb.request_pb2.OutputOptions(
                    metrics=pb.request_pb2.MetricsRequest(perf=True, time_breakdown=True)
                ),
            )
            await _submit_requests(call, [req])
            rows, rejected = await _collect_rows_until_done(call, expected_handles=1)
            assert not rejected
            assert len(rows) >= 3

            # Row 0 MUST be FIRST_ROW carrying PromptInfo (0 tokens, non-terminal).
            r0 = rows[0]
            assert r0.row_flags & wire_codec.ROW_FLAG_FIRST_ROW
            assert not (r0.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
            assert r0.tokens == []
            assert r0.extra is not None and r0.extra.HasField("prompt_info")

            # Intermediate rows MUST be TimeBreakdown continuation pieces (has_more=True),
            # strictly after FIRST_ROW and strictly before SEQ_FINAL.
            cont_rows = rows[1:-1]
            assert len(cont_rows) >= 1
            collected_steps: list[int] = []
            for cr in cont_rows:
                assert not (cr.row_flags & wire_codec.ROW_FLAG_FIRST_ROW)
                assert not (cr.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
                assert cr.extra is not None and cr.extra.HasField("final_info")
                assert cr.extra.final_info.time_breakdown.has_more is True
                collected_steps.extend(
                    int(s.iter) for s in cr.extra.final_info.time_breakdown.steps
                )

            # Final row carries tokens, SEQ_FINAL + REQUEST_DONE, and the last TimeBreakdown piece.
            rlast = rows[-1]
            assert not (rlast.row_flags & wire_codec.ROW_FLAG_FIRST_ROW)
            assert rlast.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL
            assert rlast.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
            assert rlast.tokens == [10, 11]
            assert rlast.extra is not None and not rlast.extra.HasField("prompt_info")
            assert rlast.extra.final_info.time_breakdown.has_more is False
            collected_steps.extend(int(s.iter) for s in rlast.extra.final_info.time_breakdown.steps)
            assert collected_steps == list(range(1, 41))
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_result_finished_with_missing_seqs_synthesizes_seq_final_rows() -> None:
    """result.finished=True with len(finished_seqs) < expected_seqs synthesizes missing SEQ_FINALs."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=64, max_seq_len=256)
        call_idx = 0

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            nonlocal call_idx
            call_idx += 1
            ptoks = inputs["prompt_token_ids"]
            if call_idx == 1:
                # Case 1 (batch_rows non-empty): n=2, engine marks finished=True with only seq 0.
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=ptoks,
                            iter=1,
                            finished=True,
                            outputs=[FakeOutput(index=0, token_ids=[10, 11], finish_reason="stop")],
                        )
                    ]
                )
            # Case 2 (batch_rows empty on terminal step): n=2, step 1 finishes seq 0,
            # step 2 sets finished=True with no new outputs (seq 1 never produced a row).
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=2,
                        finished=False,
                        outputs=[FakeOutput(index=0, token_ids=[20], finish_reason="stop")],
                    ),
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=3,
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[20], finish_reason="stop")],
                    ),
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-missing-seqs") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            assert acc.WhichOneof("payload") == "accepted"

            req1 = make_basic_request(
                handle=1,
                prompt_tokens=[1, 2],
                max_tokens=4,
                streaming=True,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2),
            )
            req2 = make_basic_request(
                handle=2,
                prompt_tokens=[3, 4],
                max_tokens=4,
                streaming=True,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2),
            )
            await _submit_requests(call, [req1, req2])
            rows, rejected = await _collect_rows_until_done(call, expected_handles=2)
            assert not rejected

            for h in (1, 2):
                h_rows = [r for r in rows if r.handle == h]
                final_rows = [r for r in h_rows if r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL]
                assert sorted(r.seq for r in final_rows) == [0, 1]

                req_done_rows = [
                    r for r in h_rows if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
                ]
                assert len(req_done_rows) == 1
                assert req_done_rows[0] is h_rows[-1]
                assert req_done_rows[0].seq == 1
                assert req_done_rows[0].finish == pb.common_pb2.FINISH_REASON_LENGTH
                assert req_done_rows[0].extra is not None
                assert req_done_rows[0].extra.HasField("final_info")

            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_cum_logprob_nan_preserved_with_has_cum_logprob_flag() -> None:
    """Genuine engine NaN cumulative_logprob preserves NaN with ROW_FLAG_HAS_CUM_LOGPROB set."""

    async def _run() -> None:
        llm = FakeLLM(vocab_size=64, max_seq_len=256)

        def _handler(inputs: dict[str, list[int]], **_kwargs: object) -> FakeRequestHandle:
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10],
                                finish_reason="length",
                                cumulative_logprob=float("nan"),
                            ),
                            FakeOutput(
                                index=1,
                                token_ids=[11],
                                finish_reason="length",
                                cumulative_logprob=None,
                            ),
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        async with running_server_channel(llm, "m-nan-cumlp") as (_server, ch):
            stub = grpc_stubs.SessionServiceStub(ch)
            call, acc = await _open_session(stub)
            assert acc.WhichOneof("payload") == "accepted"

            req = make_basic_request(
                handle=1,
                prompt_tokens=[1, 2],
                max_tokens=2,
                streaming=False,
                sampling=pb.request_pb2.SamplingParams(num_sequences=2),
            )
            await _submit_requests(call, [req])
            rows, rejected = await _collect_rows_until_done(call, expected_handles=1)
            assert not rejected
            by_seq = {r.seq: r for r in rows}
            assert set(by_seq.keys()) == {0, 1}

            # seq 0 carried a genuine NaN cumulative_logprob -> flag MUST be set and value NaN.
            r0 = by_seq[0]
            assert r0.row_flags & wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
            assert r0.cum_logprob is not None and math.isnan(r0.cum_logprob)

            # seq 1 had cumulative_logprob=None -> flag MUST be clear and decoded value None.
            r1 = by_seq[1]
            assert not (r1.row_flags & wire_codec.ROW_FLAG_HAS_CUM_LOGPROB)
            assert r1.cum_logprob is None
            await _close_session_and_expect_eof(call)

    run_async(_run())


def test_should_coalesce_uses_strict_gt_on_unconsumed_frames() -> None:
    """should_coalesce triggers only when unconsumed_frames > merge_unconsumed_frames."""
    from tensorrt_llm.executor.grpc import session_servicer as ss

    async def _run() -> None:
        llm = FakeLLM()
        server = EngineGrpcServer(
            "127.0.0.1", 0, llm, "m-coalesce-gt", health_check_interval_s=0, server_impl="python"
        )
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=65536,
            merge_unconsumed_frames=2,
            merge_unconsumed_bytes=65536,
        )
        sess = ss._SessionState(
            server.session_servicer,
            session_id=1,
            frontend_label="coalesce-gt",
            effective_minor=1,
            capabilities=server.capabilities,
            limits=limits,
            preferred_deliveries=(pb.common_pb2.TENSOR_DELIVERY_INLINE,),
            want_iteration_stats=False,
        )
        sess.consumed_frame_seq = 0
        sess.emitted_frame_seq = 2  # unconsumed_frames == merge_unconsumed_frames (2)
        assert sess.unconsumed_frames == 2
        assert sess.should_coalesce() is False

        sess.emitted_frame_seq = 3  # unconsumed_frames > merge_unconsumed_frames (3 > 2)
        assert sess.unconsumed_frames == 3
        assert sess.should_coalesce() is True

    run_async(_run())


def test_sync_native_health_state_passes_explicit_executor_ok_and_dead_callback_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_sync_native_health_state always passes explicit executor_ok; failing dead callback logs."""
    recorded: list[tuple[int, str, str, int, bool | None]] = []

    class _RecordingTransport:
        def set_health_state(
            self,
            health_state: int,
            message: str = "",
            transfer_backend: str = "",
            active_handoffs: int = 0,
            executor_ok: bool | None = None,
        ) -> None:
            recorded.append((health_state, message, transfer_backend, active_handoffs, executor_ok))

    async def _run() -> None:
        llm = FakeLLM()
        srv = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            "m-health-sync",
            health_check_interval_s=0,
            server_impl="python",
        )
        monkeypatch.setattr(srv, "_native_transport", _RecordingTransport())

        # Healthy SERVING -> executor_ok=True
        srv._last_engine_ok = True
        srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_SERVING)
        assert recorded[-1][0] == pb.control_pb2.HEALTH_STATE_SERVING
        assert recorded[-1][4] is True

        # Healthy draining NOT_SERVING -> executor_ok=True
        srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
        assert recorded[-1][0] == pb.control_pb2.HEALTH_STATE_NOT_SERVING
        assert recorded[-1][1] == ""
        assert recorded[-1][4] is True

        # Unhealthy NOT_SERVING -> executor_ok=False
        srv._last_engine_ok = False
        srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_NOT_SERVING)
        assert recorded[-1][0] == pb.control_pb2.HEALTH_STATE_NOT_SERVING
        assert recorded[-1][1] == "executor unhealthy"
        assert recorded[-1][4] is False

        # DEAD -> executor_ok=False even if _last_engine_ok had not flipped yet
        srv._last_engine_ok = True
        srv._sync_native_health_state(pb.control_pb2.HEALTH_STATE_DEAD)
        assert recorded[-1][0] == pb.control_pb2.HEALTH_STATE_DEAD
        assert recorded[-1][4] is False

        # mark_engine_dead logs callback failures instead of silently swallowing them.
        def _boom(_reason: str) -> None:
            raise RuntimeError("dead-callback-boom")

        srv.session_servicer._on_engine_dead = _boom
        with caplog.at_level("WARNING", logger="tensorrt_llm.executor.grpc.session_servicer"):
            srv.session_servicer.mark_engine_dead("fatal test")
        assert srv.session_servicer.is_engine_dead is True
        assert any("dead-callback-boom" in rec.getMessage() for rec in caplog.records)

    run_async(_run())
