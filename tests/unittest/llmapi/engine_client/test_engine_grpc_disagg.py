# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for disaggregated serving over GenerationExecutorGrpcProxy."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import queue as stdlib_queue
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from typing import cast

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.disaggregated_params import SIGNED_HANDOFF_OPAQUE_MAGIC as DISAGG_PARAMS_MAGIC
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.executor.request import ConversationParams, GenerationRequest, SchedulingParams
from tensorrt_llm.executor.utils import EngineDeadError
from tensorrt_llm.executor.zmq_wire import disagg_codec as zmq_disagg_codec
from tensorrt_llm.llmapi.engine_client.grpc import capabilities as cap_m
from tensorrt_llm.llmapi.engine_client.grpc import frame_decoder as fd_m
from tensorrt_llm.llmapi.engine_client.grpc import handoff as handoff_m
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineRequestError,
    EngineStartupError,
    EngineUnsupportedError,
    EngineValidationError,
)
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.llmapi.tokenizer import TokenizerBase
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve import disagg_auth
from tensorrt_llm.serve.openai_protocol.disagg import (
    to_disaggregated_params,
    to_llm_disaggregated_params,
)
from tensorrt_llm.serve.router import KvCacheAwareServerState

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

_C = pb.common_pb2
_CAP = pb.capabilities_pb2
_KEY = b"\x11" * 32
_DRAFT_12B = b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
_UNK_FWD = b"\x9a\x06\x04fwd1"
_ServicerCtx = grpc.aio.ServicerContext[object, object]


class _SimpleTokenizer(TokenizerBase):
    name_or_path = "mock-disagg-tok"

    @property
    def vocab_size(self) -> int:
        return 64

    @property
    def eos_token_id(self) -> int:
        return 2

    @property
    def bos_token_id(self) -> int:
        return 1

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def tokenizer(self) -> _SimpleTokenizer:
        return self

    def __len__(self) -> int:
        return 64

    def encode(self, text: str, add_special_tokens: bool = False, **_kwargs: object) -> list[int]:
        del add_special_tokens
        return [10, 11] if text else [10]

    def decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = True,
        **_kwargs: object,
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        return "".join(f"t{t}" for t in ids if not (skip_special_tokens and t in (0, 1, 2)))

    def batch_encode_plus(
        self, texts: list[str], add_special_tokens: bool = False, **_kwargs: object
    ) -> dict[str, list[list[int]]]:
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}


def _make_caps(
    *,
    phases: tuple[int, ...] = (_C.PHASE_CONTEXT_ONLY,),
    instance_id: str = "ctx-0",
    transfer_backend: str = "nixl",
    schedule_styles: tuple[int, ...] = (_C.SCHEDULE_STYLE_CONTEXT_FIRST,),
    integrity_scheme: int = _CAP.INTEGRITY_SCHEME_HMAC_SHA256,
    key_ids: tuple[str, ...] = ("k1",),
    supports_release: bool = True,
    max_handoff_bytes: int = 1 << 20,
    queue_age: bool = True,
    subagent_affinity: bool = True,
    kv_events_mode: int = _CAP.KV_EVENTS_MODE_NONE,
    rendezvous: tuple[pb.disagg_pb2.RendezvousTicket, ...] = (),
    digest_versions: tuple[int, ...] = (),
    layout_fp: bytes = b"layout-v1",
) -> pb.capabilities_pb2.Capabilities:
    caps = _CAP.Capabilities()
    caps.model.engine_name = f"mock-{instance_id}"
    caps.model.engine_build = "1.0"
    caps.model.name = "mock-model"
    caps.model.architecture = "MockForCausalLM"
    caps.model.vocab_size = 64
    caps.model.max_seq_len = 2048
    caps.model.max_num_tokens = 2048
    caps.model.max_batch_size = 16
    caps.model.eos_token_ids.append(2)
    caps.model.bos_token_id = 1
    caps.model.pad_token_id = 0
    caps.tokenizer.vocab_size = 64
    caps.tokenizer.eos_token_ids.append(2)
    caps.tokenizer.bos_token_id = 1
    caps.sampling.max_num_sequences = 4
    caps.stop.min_tokens.kind = _CAP.PARAM_DOMAIN_KIND_ANY
    caps.logprobs.max_top_k = 5
    caps.logprobs.rank = True
    caps.logprobs.modes.append(pb.request_pb2.LOGPROBS_MODE_RAW)
    caps.sched.conversation_id = True
    caps.sched.queue_age = queue_age
    caps.sched.subagent_affinity = subagent_affinity
    caps.kv.tokens_per_block = 16
    caps.kv.hash_algo = "sha256"
    caps.kv.events.mode = kv_events_mode
    caps.kv.events.buffer_max = 1024 if kv_events_mode != _CAP.KV_EVENTS_MODE_NONE else 0
    if phases != (_C.PHASE_AGGREGATED,) or transfer_backend:
        d = caps.disagg
        d.instance_id = instance_id
        d.phases.extend(phases)
        d.schedule_styles.extend(schedule_styles)
        d.transfer_backend = transfer_backend
        d.kv_layout.dtype = _C.DTYPE_BF16
        d.kv_layout.layout_fingerprint = layout_fp
        d.supports_release = supports_release
        d.max_beam_width = 1
        d.max_num_sequences = 1
        d.ctx_forces_single_token = True
        d.queue_age = queue_age
        d.max_handoff_bytes = max_handoff_bytes
        d.uses_engine_state = True
        d.digest_versions.extend(digest_versions)
        d.integrity.scheme = integrity_scheme
        if integrity_scheme == _CAP.INTEGRITY_SCHEME_HMAC_SHA256:
            d.integrity.key_ids.extend(key_ids)
        for ticket in rendezvous:
            d.rendezvous.add().CopyFrom(ticket)
    return caps


def _make_rendezvous_ticket(
    *,
    ctx_instance_id: str = "ctx-0",
    transfer_backend: str = "nixl",
    endpoint: str = "10.0.0.1:9001",
    dp_rank: int | None = None,
    signed: bool = True,
) -> pb.disagg_pb2.RendezvousTicket:
    ticket = pb.disagg_pb2.RendezvousTicket(
        ctx_instance_id=ctx_instance_id,
        transfer_backend=transfer_backend,
        endpoint=endpoint,
        issued_at_unix_ms=1700000000000,
        ttl_ms=60_000,
    )
    if dp_rank is not None:
        ticket.attention_dp_rank = dp_rank
    if signed:
        ticket.key_id = "k1"
        ticket.mac = b"\x33" * 32
    return ticket


@dataclasses.dataclass
class _MockDisaggState:
    caps: pb.capabilities_pb2.Capabilities
    max_request_bytes: int = 8 << 20
    max_frame_bytes: int = 16 << 20
    sign_key: bytes | None = _KEY
    sign_key_id: str = "k1"
    transceiver_state: bytes = b"mock-transceiver-state-bytes"
    transceiver_unimplemented: bool = False
    disagg_load: pb.control_pb2.DisaggLoadInfo = dataclasses.field(
        default_factory=pb.control_pb2.DisaggLoadInfo
    )
    context_mode: str = "context_done"
    context_engine_state: bytes = _DRAFT_12B
    context_unknown_tail: bytes = _UNK_FWD
    context_dp_rank: int | None = 0
    context_digest_version: int = 0
    context_request_digest: bytes = b""
    context_remote_tail_start: int | None = None
    context_first_tokens: list[int] = dataclasses.field(default_factory=lambda: [21])
    context_draft_tokens: list[int] = dataclasses.field(default_factory=lambda: [22, 23])
    gen_tokens: list[int] = dataclasses.field(default_factory=lambda: [21, 22, 2])
    slow_delay_s: float = 0.0
    reject_submit_code: int | None = None
    submitted: list[pb.request_pb2.Request] = dataclasses.field(default_factory=list)
    cancelled: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    released: list[tuple[str, int]] = dataclasses.field(default_factory=list)
    kv_pull_batches: list[pb.stats_pb2.KvEventBatch] = dataclasses.field(default_factory=list)
    kv_push_streams: list[list[pb.stats_pb2.KvEventBatch | Exception]] = dataclasses.field(
        default_factory=list
    )
    kv_subscribe_cursors: list[int | None] = dataclasses.field(default_factory=list)
    kv_pull_count: int = 0
    active_contexts: list[object] = dataclasses.field(default_factory=list)
    notice_queue: list[pb.session_pb2.SessionNotice] = dataclasses.field(default_factory=list)
    notice_event: asyncio.Event | None = None
    drop_session_event: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None


class _MockDisaggEngine:
    """In-process trtllm.engine.v1 server on a background asyncio loop thread."""

    def __init__(self, state: _MockDisaggState) -> None:
        self.state = state
        self.endpoint = ""
        self._thread: threading.Thread | None = None
        self._stop_evt: asyncio.Event | None = None
        self._ready_q: stdlib_queue.Queue[str | BaseException] = stdlib_queue.Queue()

    def _build_signed_handoff(self, req: pb.request_pb2.Request) -> pb.disagg_pb2.SignedHandoff:
        st = self.state
        did = int(req.disagg.request_id) if req.disagg.HasField("request_id") else int(req.handle)
        kv = pb.disagg_pb2.KvHandoff(
            disagg_request_id=did,
            ctx_instance_id=st.caps.disagg.instance_id or "ctx-0",
            ctx_engine_request_id=did + 1000,
            ctx_endpoint="10.0.0.1:9001",
            transfer_backend=st.caps.disagg.transfer_backend or "nixl",
            schedule_style=int(req.disagg.schedule_style) or _C.SCHEDULE_STYLE_CONTEXT_FIRST,
            engine_state=st.context_engine_state,
            expires_after_ms=30_000,
            digest_version=st.context_digest_version,
            request_digest=st.context_request_digest,
        )
        if st.context_dp_rank is not None:
            kv.ctx_dp_rank = st.context_dp_rank
        if st.context_remote_tail_start is not None:
            kv.remote_tail_start = st.context_remote_tail_start
        else:
            kv.first_gen_tokens.extend(st.context_first_tokens)
            kv.draft_tokens.extend(st.context_draft_tokens)
        kv_bytes = kv.SerializeToString() + st.context_unknown_tail
        kv_with_unk = pb.disagg_pb2.KvHandoff.FromString(kv_bytes)
        if st.caps.disagg.integrity.scheme == _CAP.INTEGRITY_SCHEME_HMAC_SHA256 and st.sign_key:
            signed = wire_codec.sign_handoff(kv_with_unk, key=st.sign_key, key_id=st.sign_key_id)
        else:
            signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_bytes)
        if st.context_unknown_tail:
            signed = pb.disagg_pb2.SignedHandoff.FromString(
                signed.SerializeToString() + st.context_unknown_tail
            )
        return signed

    def push_notice(self, notice: pb.session_pb2.SessionNotice) -> None:
        loop = self.state.loop
        assert loop is not None

        def _enqueue() -> None:
            self.state.notice_queue.append(notice)
            if self.state.notice_event is not None:
                self.state.notice_event.set()

        loop.call_soon_threadsafe(_enqueue)

    def drop_active_session(self) -> None:
        loop = self.state.loop
        assert loop is not None

        def _drop() -> None:
            if self.state.drop_session_event is not None:
                self.state.drop_session_event.set()

        loop.call_soon_threadsafe(_drop)

    def start(self) -> str:
        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.state.loop = loop
            try:
                loop.run_until_complete(self._serve())
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        res = self._ready_q.get(timeout=15.0)
        if isinstance(res, BaseException):
            raise res
        self.endpoint = res
        return res

    def stop(self) -> None:
        loop = self.state.loop
        stop_evt = self._stop_evt
        if loop is not None and stop_evt is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop_evt.set)
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    async def _serve(self) -> None:
        st = self.state
        engine = self
        stop_evt = asyncio.Event()
        self._stop_evt = stop_evt

        class _Ctrl(grpc_stubs.ControlServiceServicer):
            async def GetInfo(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                return pb.control_pb2.GetInfoResponse(
                    capabilities=st.caps,
                    server=pb.control_pb2.ServerRuntimeInfo(
                        version=_C.ProtocolVersion(
                            major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                        ),
                        host_build="mock-disagg-1.0",
                    ),
                )

            async def Health(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                return pb.control_pb2.HealthResponse(state=pb.control_pb2.HEALTH_STATE_SERVING)

            async def GetLoad(self, request: object, context: _ServicerCtx) -> ProtoMessage:
                del request, context
                load = pb.control_pb2.LoadInfo(running_requests=0, queued_requests=0)
                load.disagg.CopyFrom(st.disagg_load)
                return load

            async def ReleaseHandoffs(
                self, request: pb.control_pb2.ReleaseHandoffsRequest, context: _ServicerCtx
            ) -> ProtoMessage:
                del context
                results = []
                for item in request.items:
                    st.released.append((item.ctx_instance_id, int(item.disagg_request_id)))
                    results.append(
                        pb.control_pb2.ReleaseHandoffResult(
                            key=item, status=pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
                        )
                    )
                return pb.control_pb2.ReleaseHandoffsResponse(results=results)

            async def GetTransceiverState(
                self, request: object, context: _ServicerCtx
            ) -> ProtoMessage:
                del request
                if st.transceiver_unimplemented:
                    await context.abort(grpc.StatusCode.UNIMPLEMENTED, "not implemented")
                return pb.control_pb2.GetTransceiverStateResponse(state=st.transceiver_state)

            async def GetKvEvents(
                self, request: pb.control_pb2.GetKvEventsRequest, context: _ServicerCtx
            ) -> ProtoMessage:
                del request, context
                st.kv_pull_count += 1
                if st.kv_pull_batches:
                    return st.kv_pull_batches.pop(0)
                return pb.stats_pb2.KvEventBatch()

            async def SubscribeKvEvents(
                self, request: pb.control_pb2.SubscribeKvEventsRequest, context: _ServicerCtx
            ) -> AsyncIterator[pb.stats_pb2.KvEventBatch]:
                cursor = int(request.from_event_id) if request.HasField("from_event_id") else None
                st.kv_subscribe_cursors.append(cursor)
                idx = len(st.kv_subscribe_cursors) - 1
                items = st.kv_push_streams[idx] if idx < len(st.kv_push_streams) else []
                for item in items:
                    if isinstance(item, Exception):
                        await context.abort(grpc.StatusCode.UNAVAILABLE, str(item))
                        return
                    yield item
                    await asyncio.sleep(0.01)
                while not stop_evt.is_set():
                    await asyncio.sleep(0.05)

        class _Sess(grpc_stubs.SessionServiceServicer):
            async def Stream(
                self,
                request_iterator: AsyncIterator[pb.session_pb2.ClientMessage],
                context: _ServicerCtx,
            ) -> None:
                first = await request_iterator.__anext__()
                if first.WhichOneof("payload") != "open":
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected open")
                    return
                st.notice_event = asyncio.Event()
                st.drop_session_event = asyncio.Event()
                limits = pb.session_pb2.SessionLimits(
                    max_rows_per_frame=64,
                    max_frame_bytes=st.max_frame_bytes,
                    max_inflight_requests=64,
                    max_submit_batch=16,
                    max_submit_bytes=st.max_frame_bytes,
                    max_request_bytes=st.max_request_bytes,
                    progress_interval_frames=2,
                    progress_interval_ms=80,
                    session_stall_timeout_ms=5000,
                )
                await context.write(
                    pb.session_pb2.ServerMessage(
                        accepted=pb.session_pb2.SessionAccepted(
                            version=_C.ProtocolVersion(
                                major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                            ),
                            session_id=101,
                            capabilities=st.caps,
                            limits=limits,
                            host_clock_ns=time.monotonic_ns(),
                        )
                    )
                )
                seq = 0
                batch_seq = 0
                write_lock = asyncio.Lock()
                active_tasks: dict[int, asyncio.Task[None]] = {}

                async def _send(msg: pb.session_pb2.ServerMessage) -> None:
                    async with write_lock:
                        await context.write(msg)

                async def _notice_pump() -> None:
                    assert st.notice_event is not None
                    while not stop_evt.is_set():
                        await st.notice_event.wait()
                        st.notice_event.clear()
                        while st.notice_queue:
                            await _send(pb.session_pb2.ServerMessage(notice=st.notice_queue.pop(0)))

                async def _produce(
                    req: pb.request_pb2.Request, ack: pb.common_pb2.SubmitAck | None
                ) -> None:
                    nonlocal seq
                    handle = int(req.handle)
                    if st.slow_delay_s > 0.0:
                        await asyncio.sleep(st.slow_delay_s)
                    if st.reject_submit_code is not None:
                        seq += 1
                        rej = pb.common_pb2.SubmitAck(
                            batch_seq=ack.batch_seq if ack else batch_seq,
                            rejected=[
                                pb.common_pb2.RejectedRequest(
                                    handle=handle,
                                    error=pb.common_pb2.ErrorInfo(
                                        code=st.reject_submit_code,
                                        message="rejected by mock engine",
                                    ),
                                )
                            ],
                        )
                        await _send(
                            pb.session_pb2.ServerMessage(
                                frame=wire_codec.encode_frame([], frame_seq=seq, acks=[rej])
                            )
                        )
                        return

                    flags_done = (
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    )
                    if req.phase == _C.PHASE_CONTEXT_ONLY:
                        seq += 1
                        mode = st.context_mode
                        if mode == "early_stop":
                            row = wire_codec.FrameRow(
                                handle=handle,
                                seq=0,
                                tokens=[2],
                                finish=_C.FINISH_REASON_END_ID,
                                row_flags=flags_done,
                                extra=pb.output_pb2.RowExtra(
                                    final_info=pb.output_pb2.FinalInfo(
                                        usage=pb.output_pb2.Usage(
                                            prompt_tokens=len(req.prompt_tokens),
                                            completion_tokens=1,
                                        ),
                                        prefill_usage=_C.PrefillUsage(
                                            prompt_tokens=len(req.prompt_tokens), cached_tokens=1
                                        ),
                                    )
                                ),
                            )
                        elif mode in ("cancelled", "timed_out", "error"):
                            fin = {
                                "cancelled": _C.FINISH_REASON_CANCELLED,
                                "timed_out": _C.FINISH_REASON_TIMED_OUT,
                                "error": _C.FINISH_REASON_ERROR,
                            }[mode]
                            extra = (
                                pb.output_pb2.RowExtra(
                                    error=_C.ErrorInfo(
                                        code=_C.ERROR_CODE_INTERNAL, message="ctx error"
                                    )
                                )
                                if mode == "error"
                                else None
                            )
                            row = wire_codec.FrameRow(
                                handle=handle,
                                seq=0,
                                tokens=[],
                                finish=fin,
                                row_flags=(
                                    flags_done
                                    if extra is not None
                                    else (flags_done & ~wire_codec.ROW_FLAG_HAS_EXTRA)
                                ),
                                extra=extra,
                            )
                        else:
                            signed = engine._build_signed_handoff(req)
                            row = wire_codec.FrameRow(
                                handle=handle,
                                seq=0,
                                tokens=[],
                                finish=_C.FINISH_REASON_CONTEXT_DONE,
                                row_flags=flags_done,
                                extra=pb.output_pb2.RowExtra(
                                    handoff=signed,
                                    final_info=pb.output_pb2.FinalInfo(
                                        usage=pb.output_pb2.Usage(
                                            prompt_tokens=len(req.prompt_tokens),
                                            completion_tokens=0,
                                        ),
                                        prefill_usage=_C.PrefillUsage(
                                            prompt_tokens=len(req.prompt_tokens), cached_tokens=2
                                        ),
                                    ),
                                ),
                            )
                        frame = wire_codec.encode_frame(
                            [row], frame_seq=seq, acks=[ack] if ack else ()
                        )
                        await _send(pb.session_pb2.ServerMessage(frame=frame))
                        return

                    # Generation-only or aggregated leg.
                    emit = list(st.gen_tokens)
                    if req.HasField("stop") and req.stop.HasField("max_tokens"):
                        emit = emit[: int(req.stop.max_tokens)]
                    for idx, tid in enumerate(emit):
                        seq += 1
                        is_first = idx == 0
                        is_last = idx == len(emit) - 1
                        flags = 0
                        if is_first:
                            flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        extra_g = None
                        if is_last:
                            flags |= (
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            )
                            extra_g = pb.output_pb2.RowExtra(
                                final_info=pb.output_pb2.FinalInfo(
                                    usage=pb.output_pb2.Usage(
                                        prompt_tokens=len(req.prompt_tokens),
                                        completion_tokens=len(emit),
                                    )
                                )
                            )
                        fin = (
                            _C.FINISH_REASON_END_ID
                            if (is_last and tid == 2)
                            else (
                                _C.FINISH_REASON_LENGTH
                                if is_last
                                else _C.FINISH_REASON_NOT_FINISHED
                            )
                        )
                        row = wire_codec.FrameRow(
                            handle=handle,
                            seq=0,
                            tokens=[tid],
                            finish=fin,
                            row_flags=flags,
                            extra=extra_g,
                        )
                        frame = wire_codec.encode_frame(
                            [row], frame_seq=seq, acks=[ack] if (is_first and ack) else ()
                        )
                        await _send(pb.session_pb2.ServerMessage(frame=frame))

                notice_task = asyncio.create_task(_notice_pump())

                async def _read_loop() -> None:
                    nonlocal seq, batch_seq
                    async for msg in request_iterator:
                        which = msg.WhichOneof("payload")
                        if which == "submit_batch":
                            batch_seq += 1
                            ack = _C.SubmitAck(batch_seq=batch_seq)
                            immediate_ack = st.reject_submit_code is None
                            if immediate_ack:
                                seq += 1
                                await _send(
                                    pb.session_pb2.ServerMessage(
                                        frame=wire_codec.encode_frame([], frame_seq=seq, acks=[ack])
                                    )
                                )
                            for i, req in enumerate(msg.submit_batch.requests):
                                copy_req = pb.request_pb2.Request()
                                copy_req.CopyFrom(req)
                                st.submitted.append(copy_req)
                                active_tasks[int(req.handle)] = asyncio.create_task(
                                    _produce(
                                        copy_req,
                                        None if immediate_ack else (ack if i == 0 else None),
                                    )
                                )
                        elif which == "cancel_batch":
                            for item in msg.cancel_batch.cancels:
                                h = int(item.handle)
                                st.cancelled.append((h, int(item.reason)))
                                t = active_tasks.pop(h, None)
                                if t is not None and not t.done():
                                    t.cancel()

                read_task = asyncio.create_task(_read_loop())
                assert st.drop_session_event is not None
                drop_task = asyncio.create_task(st.drop_session_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {read_task, drop_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if drop_task in done:
                        await context.abort(grpc.StatusCode.UNAVAILABLE, "simulated disconnect")
                finally:
                    notice_task.cancel()
                    read_task.cancel()
                    drop_task.cancel()
                    for t in list(active_tasks.values()):
                        t.cancel()

        server = grpc.aio.server(
            options=[
                ("grpc.max_send_message_length", 64 << 20),
                ("grpc.max_receive_message_length", 64 << 20),
            ]
        )
        grpc_stubs.add_SessionServiceServicer_to_server(_Sess(), server)
        grpc_stubs.add_ControlServiceServicer_to_server(_Ctrl(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        self._ready_q.put(f"127.0.0.1:{port}")
        await self._stop_evt.wait()
        await server.stop(grace=0.5)


@contextmanager
def _run_mock_engine(state: _MockDisaggState) -> Iterator[_MockDisaggEngine]:
    eng = _MockDisaggEngine(state)
    eng.start()
    try:
        yield eng
    finally:
        eng.stop()


def _make_proxy(
    endpoint: str,
    *,
    server_role: str | None = None,
    frontend_id: int = 0,
    start_health_watcher: bool = False,
    on_engine_lost: Callable[[GenerationExecutorGrpcProxy], None] | None = None,
    on_release_handoff: Callable[[str, int], None] | None = None,
    llm_args: object = None,
    max_queued_responses: int = 16384,
    max_kv_events_buffered: int = 4096,
    health_poll_interval: float = 0.05,
    engine_lost_timeout: float = 5.0,
) -> GenerationExecutorGrpcProxy:
    return GenerationExecutorGrpcProxy(
        endpoint,
        tokenizer=_SimpleTokenizer(),
        llm_args=llm_args,
        is_llm_executor=True,
        ready_timeout=10.0,
        control_timeout=3.0,
        check_tokenizer_fingerprint=False,
        start_health_watcher=start_health_watcher,
        server_role=server_role,
        frontend_id=frontend_id,
        on_engine_lost=on_engine_lost,
        on_release_handoff=on_release_handoff,
        max_queued_responses=max_queued_responses,
        max_kv_events_buffered=max_kv_events_buffered,
        health_poll_interval=health_poll_interval,
        engine_lost_timeout=engine_lost_timeout,
    )


def test_magic_constant_single_source_of_truth() -> None:
    """handoff.py, disagg_auth.py, and disaggregated_params.py share identical magic bytes."""
    assert handoff_m.SIGNED_HANDOFF_OPAQUE_MAGIC == disagg_auth.SIGNED_HANDOFF_OPAQUE_MAGIC
    assert handoff_m.SIGNED_HANDOFF_OPAQUE_MAGIC == DISAGG_PARAMS_MAGIC == b"\x00TRTLLM_SH1\x00"


@pytest.mark.parametrize(
    "integrity_scheme", [_CAP.INTEGRITY_SCHEME_HMAC_SHA256, _CAP.INTEGRITY_SCHEME_NONE]
)
def test_context_first_paired_pd_e2e_and_max_tokens_1_context_done(
    monkeypatch: pytest.MonkeyPatch,
    integrity_scheme: int,
) -> None:
    """Paired P/D context_first: stop budget, byte-exact HTTP round-trip, 3 P terminal cases, ZMQ isolation."""

    # ZMQ disagg_codec.apply_result_handoff must never be entered from GrpcProxy.
    def _forbid_zmq_handoff(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("GrpcProxy must never fall through to ZMQ disagg_codec")

    monkeypatch.setattr(zmq_disagg_codec, "apply_result_handoff", _forbid_zmq_handoff)

    sign_key = _KEY if integrity_scheme == _CAP.INTEGRITY_SCHEME_HMAC_SHA256 else None
    p_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,),
            instance_id="ctx-0",
            integrity_scheme=integrity_scheme,
        ),
        sign_key=sign_key,
    )
    d_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_GENERATION_ONLY,),
            instance_id="gen-0",
            integrity_scheme=integrity_scheme,
        ),
        sign_key=sign_key,
    )
    cap_m.validate_pd_peer_pair(p_state.caps, d_state.caps)

    with _run_mock_engine(p_state) as p_eng, _run_mock_engine(d_state) as d_eng:
        p_proxy = _make_proxy(p_eng.endpoint, server_role="context")
        d_proxy = _make_proxy(d_eng.endpoint, server_role="generation")
        try:
            assert p_proxy.disagg_transfer_backend == "nixl"
            assert d_proxy.disagg_transfer_backend == "nixl"

            # 1. Context-only request preserves original stop budget (max_tokens=128, min_tokens=5)
            #    and yields byte-exact SignedHandoff through HTTP serialization round-trip.
            did = (1 << 40) + 123
            sp_ctx = SamplingParams(max_tokens=128, min_tokens=5, end_id=2, pad_id=0)
            ctx_req = GenerationRequest(
                prompt_token_ids=[10, 11, 12, 13],
                sampling_params=sp_ctx,
                streaming=False,
                disaggregated_params=DisaggregatedParams(
                    request_type="context_only",
                    disagg_request_id=did,
                    schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                ),
            )
            ctx_res = p_proxy.submit(ctx_req)
            ctx_res.result(timeout=10.0)
            assert ctx_res.finished is True
            assert ctx_res.outputs[0].token_ids == []
            assert ctx_res.outputs[0].finish_reason == "not_finished"
            # R1: P received original max_tokens=128 & min_tokens=5 (not overwritten to 1).
            p_wire_req = p_state.submitted[-1]
            assert p_wire_req.phase == _C.PHASE_CONTEXT_ONLY
            assert p_wire_req.stop.max_tokens == 128 and p_wire_req.stop.min_tokens == 5

            p_dp = ctx_res.outputs[0].disaggregated_params
            assert p_dp is not None
            assert p_dp.disagg_request_id == did and p_dp.ctx_dp_rank == 0
            assert p_dp.first_gen_tokens == [21] and p_dp.draft_tokens == [22, 23]
            assert p_dp.opaque_state is not None
            assert p_dp.opaque_state.startswith(handoff_m.SIGNED_HANDOFF_OPAQUE_MAGIC)

            # R5: repr(GenerationResult) never leaks magic prefix, MAC, or raw engine_state.
            ctx_repr = repr(ctx_res)
            assert "TRTLLM_SH1" not in ctx_repr
            assert repr(_DRAFT_12B) not in ctx_repr

            # R6 parity: FrameDecoder yields identical raw SignedHandoff bytes.
            raw_from_proxy = handoff_m.unwrap_signed_handoff_from_opaque_state(p_dp.opaque_state)
            built_signed = p_eng._build_signed_handoff(p_wire_req)
            fd_row = fd_m.FrameDecoder().decode(
                wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=1,
                            seq=0,
                            tokens=[],
                            finish=_C.FINISH_REASON_CONTEXT_DONE,
                            row_flags=(
                                wire_codec.ROW_FLAG_FIRST_ROW
                                | wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=pb.output_pb2.RowExtra(handoff=built_signed),
                        )
                    ],
                    frame_seq=1,
                )
            )[0]
            assert fd_row.raw_handoff_bytes == raw_from_proxy

            # HTTP round-trip: to_disaggregated_params -> JSON base64 -> to_llm_disaggregated_params.
            http_dp = to_disaggregated_params(p_dp)
            assert http_dp.encoded_opaque_state is not None
            assert disagg_auth.is_signed_handoff_opaque_state(http_dp.encoded_opaque_state)
            gen_http_dp = http_dp.model_copy(
                update={"request_type": "generation_only", "orig_elapsed_s": 0.25}
            )
            d_dp = to_llm_disaggregated_params(gen_http_dp)

            # Submit D leg and verify byte-exact SignedHandoff + MAC + engine_state + unknown tail.
            gen_res = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13],
                    sampling_params=sp_ctx,
                    streaming=False,
                    disaggregated_params=d_dp,
                )
            )
            gen_res.result(timeout=10.0)
            assert gen_res.outputs[0].token_ids == [21, 22, 2]
            assert gen_res.outputs[0].finish_reason == "stop"
            d_wire_req = d_state.submitted[-1]
            assert d_wire_req.phase == _C.PHASE_GENERATION_ONLY
            assert d_wire_req.disagg.request_id == did
            assert d_wire_req.HasField("queue_age_us") and d_wire_req.queue_age_us == 250_000
            assert d_wire_req.disagg.handoff.SerializeToString() == raw_from_proxy
            unpacked = wire_codec.verify_and_unpack_handoff(
                d_wire_req.disagg.handoff,
                keys={"k1": _KEY} if sign_key else {},
                require_signature=(sign_key is not None),
            )
            assert unpacked.engine_state == _DRAFT_12B
            assert _UNK_FWD in d_wire_req.disagg.handoff.handoff_bytes
            assert _UNK_FWD in d_wire_req.disagg.handoff.SerializeToString()

            # 2. FINISH_REASON_CONTEXT_DONE with max_tokens=1 normalizes to "length".
            sp_1 = SamplingParams(max_tokens=1, end_id=2, pad_id=0)
            ctx_1 = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp_1,
                    streaming=False,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did + 1,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            ctx_1.result(timeout=10.0)
            assert ctx_1.outputs[0].finish_reason == "length"
            assert ctx_1.outputs[0].token_ids == []

            # 3. Terminal case 2: EARLY_STOP_SKIP_GEN (END_ID on P -> completion_tokens=1, skip D).
            p_state.context_mode = "early_stop"
            ctx_early = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp_ctx,
                    streaming=False,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did + 2,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            ctx_early.result(timeout=10.0)
            assert ctx_early.outputs[0].finish_reason == "stop"
            assert ctx_early.outputs[0].token_ids == [2]
            early_dp = ctx_early.outputs[0].disaggregated_params
            assert early_dp is not None and early_dp.opaque_state is None
            assert early_dp.ctx_request_id is None and early_dp.disagg_request_id is None

            # 4. Terminal case 3: REMOTE_TAIL (never synthesizes output_token_ids, carries remote_tail_start).
            p_state.context_mode = "context_done"
            p_state.context_remote_tail_start = 32
            ctx_tail = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13],
                    sampling_params=sp_ctx,
                    streaming=False,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did + 3,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            ctx_tail.result(timeout=10.0)
            assert ctx_tail.outputs[0].token_ids == []
            tail_dp = ctx_tail.outputs[0].disaggregated_params
            assert tail_dp is not None and tail_dp.remote_tail_start == 32
            assert tail_dp.first_gen_tokens == [] and tail_dp.draft_tokens == []

            # 5. Negative controls: raw ZMQ opaque_state & mirror ID conflict rejected cleanly.
            with pytest.raises(EngineValidationError) as exc_zmq:
                d_proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp_ctx,
                        disaggregated_params=DisaggregatedParams(
                            request_type="generation_only",
                            disagg_request_id=did,
                            opaque_state=b"raw-zmq-opaque-state",
                        ),
                    )
                )
            assert exc_zmq.value.code == _C.ERROR_CODE_HANDOFF_INVALID

            with pytest.raises(EngineValidationError) as exc_conflict:
                d_proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp_ctx,
                        disaggregated_params=dataclasses.replace(d_dp, disagg_request_id=did + 999),
                    )
                )
            assert exc_conflict.value.code == _C.ERROR_CODE_HANDOFF_INVALID
        finally:
            p_proxy.shutdown()
            d_proxy.shutdown()


def test_generation_first_paired_pd_rendezvous_queue_age_and_prompt_tail_fallback() -> None:
    """C2 generation_first with CAP-15.rendezvous[], queue_age gating, and request_digest fallback."""
    ticket = _make_rendezvous_ticket(
        ctx_instance_id="ctx-gf",
        transfer_backend="nixl",
        endpoint="10.1.2.3:9500",
        dp_rank=0,
        signed=True,
    )
    styles = (_C.SCHEDULE_STYLE_CONTEXT_FIRST, _C.SCHEDULE_STYLE_GENERATION_FIRST)
    p_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,),
            instance_id="ctx-gf",
            schedule_styles=styles,
            rendezvous=(ticket,),
            queue_age=False,
            digest_versions=(1,),
        ),
        context_digest_version=1,
        context_request_digest=b"\xaa" * 32,
    )
    d_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_GENERATION_ONLY,),
            instance_id="gen-gf",
            schedule_styles=styles,
            queue_age=False,
            digest_versions=(1,),
        ),
    )

    class _FakeLlmArgs:
        gen_prompt_tail_tokens = 2
        return_perf_metrics = False

    with _run_mock_engine(p_state) as p_eng, _run_mock_engine(d_state) as d_eng:
        p_proxy = _make_proxy(p_eng.endpoint, server_role="context")
        d_proxy = _make_proxy(d_eng.endpoint, server_role="generation", llm_args=_FakeLlmArgs())
        try:
            # C2: /server_info.disaggregated_params synthesized from CAP-15.rendezvous[].
            srv_dp = p_proxy.get_disaggregated_params()
            assert srv_dp["ctx_dp_rank"] == 0
            assert srv_dp["ctx_info_endpoint"] == ["10.1.2.3:9500"]
            encoded_b64 = srv_dp["encoded_opaque_state"]
            assert isinstance(encoded_b64, str)
            assert disagg_auth.is_signed_handoff_opaque_state(encoded_b64)

            # Orchestrator builds P and D legs for generation_first.
            did = 42001
            sp = SamplingParams(max_tokens=8, end_id=2, pad_id=0)
            p_res = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did,
                        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
                        orig_elapsed_s=1.5,
                    ),
                )
            )
            p_res.result(timeout=10.0)
            # CAP-13.queue_age=False -> orig_elapsed_s silently omitted on wire.
            assert not p_state.submitted[-1].HasField("queue_age_us")

            d_res = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="generation_only",
                        disagg_request_id=did,
                        ctx_request_id=did,
                        ctx_dp_rank=0,
                        ctx_info_endpoint="10.1.2.3:9500",
                        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
                        opaque_state=base64.b64decode(encoded_b64),
                        orig_elapsed_s=1.5,
                    ),
                )
            )
            d_res.result(timeout=10.0)
            d_req = d_state.submitted[-1]
            assert d_req.phase == _C.PHASE_GENERATION_ONLY
            assert d_req.disagg.request_id == did
            assert d_req.disagg.schedule_style == _C.SCHEDULE_STYLE_GENERATION_FIRST
            assert not d_req.HasField("queue_age_us")
            assert not d_req.disagg.handoff.mac and not d_req.disagg.handoff.key_id
            kv_sent = pb.disagg_pb2.KvHandoff.FromString(d_req.disagg.handoff.handoff_bytes)
            assert kv_sent.rendezvous_ticket == ticket
            assert kv_sent.disagg_request_id == did
            assert d_req.disagg.prompt_tail_omitted_tokens == 0

            # Request with request_digest/digest_version falls back to full prompt even when
            # gen_prompt_tail_tokens=2 is enabled.
            ctx_dig = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did + 1,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            ctx_dig.result(timeout=10.0)
            dig_dp = ctx_dig.outputs[0].disaggregated_params
            assert dig_dp is not None
            d_dig_res = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(
                        dig_dp, request_type="generation_only"
                    ),
                )
            )
            d_dig_res.result(timeout=10.0)
            assert d_state.submitted[-1].disagg.prompt_tail_omitted_tokens == 0
            assert list(d_state.submitted[-1].prompt_tokens) == [10, 11, 12, 13, 14]

            # Without request_digest/digest_version, gen_prompt_tail_tokens=2 trims leading tokens.
            p_state.context_digest_version = 0
            p_state.context_request_digest = b""
            ctx_plain = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=did + 2,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            ctx_plain.result(timeout=10.0)
            plain_dp = ctx_plain.outputs[0].disaggregated_params
            assert plain_dp is not None
            d_plain_res = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11, 12, 13, 14],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(
                        plain_dp, request_type="generation_only"
                    ),
                )
            )
            d_plain_res.result(timeout=10.0)
            assert d_state.submitted[-1].disagg.prompt_tail_omitted_tokens == 3
            assert list(d_state.submitted[-1].prompt_tokens) == [13, 14]
        finally:
            p_proxy.shutdown()
            d_proxy.shutdown()


def test_r4_retry_scope_cancel_d_reject_release_handoffs_and_metrics_dedup() -> None:
    """R4 phase-aware RetryScope, ReleaseHandoffs vs TTL, non-handoff row dispatch, and /metrics."""
    p_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-r4", supports_release=True
        ),
        slow_delay_s=0.35,
    )
    p_state.disagg_load.active_handoffs = 2
    p_state.disagg_load.accepted_context_only = 5
    d_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_GENERATION_ONLY,), instance_id="gen-r4", supports_release=True
        ),
        slow_delay_s=0.35,
    )
    ttl_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-ttl", supports_release=False
        ),
        slow_delay_s=0.0,
    )

    d_released_callbacks: list[tuple[str, int]] = []
    with (
        _run_mock_engine(p_state) as p_eng,
        _run_mock_engine(d_state) as d_eng,
        _run_mock_engine(ttl_state) as ttl_eng,
    ):
        p_proxy = _make_proxy(p_eng.endpoint, server_role="context")
        d_proxy = _make_proxy(
            d_eng.endpoint,
            server_role="generation",
            on_release_handoff=lambda inst, rid: d_released_callbacks.append((inst, rid)),
        )
        ttl_proxy = _make_proxy(ttl_eng.endpoint, server_role="context")
        try:
            sp = SamplingParams(max_tokens=16, end_id=2, pad_id=0)

            # 1. /metrics fallback get_stats() emits camelCase disaggLoadStats and does not
            #    suppress snapshots while active_handoffs > 0 or counters change.
            s1 = p_proxy.get_stats(timeout=2.0)
            assert len(s1) == 1
            dstats = cast("dict[str, int]", s1[0]["disaggLoadStats"])
            assert dstats["activeHandoffs"] == 2 and dstats["acceptedContextOnly"] == 5
            s2 = p_proxy.get_stats(timeout=2.0)
            assert len(s2) == 1  # active_handoffs > 0 is never deduplicated as idle
            p_state.disagg_load.active_handoffs = 0
            p_state.disagg_load.released_handoffs = 2
            s3 = p_proxy.get_stats(timeout=2.0)
            assert (
                len(s3) == 1
                and cast("dict[str, int]", s3[0]["disaggLoadStats"])["releasedHandoffs"] == 2
            )
            # Now truly idle and unchanged -> deduplicated.
            assert p_proxy.get_stats(timeout=2.0) == []

            # 2. Abort on P with supports_release=True triggers ControlService.ReleaseHandoffs.
            res_abort = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=8801,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            res_abort.abort()
            deadline = time.monotonic() + 5.0
            while ("ctx-r4", 8801) not in p_state.released and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ("ctx-r4", 8801) in p_state.released

            # 3. supports_release=False uses TTL path and never calls ReleaseHandoffs.
            assert ttl_proxy.release_handoffs([8802]) == []
            assert ttl_state.released == []

            # 4. CANCELLED / TIMED_OUT / ERROR context rows dispatch before decode_context_response.
            p_state.slow_delay_s = 0.0
            for mode, exp_reason in (("cancelled", "cancelled"), ("timed_out", "timeout")):
                p_state.context_mode = mode
                r_term = p_proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp,
                        disaggregated_params=DisaggregatedParams(
                            request_type="context_only",
                            disagg_request_id=8810 if mode == "cancelled" else 8811,
                            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                        ),
                    )
                )
                r_term.result(timeout=5.0)
                assert r_term.outputs[0].finish_reason == exp_reason

            p_state.context_mode = "error"
            r_err = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=8812,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            with pytest.raises(EngineRequestError) as exc_row:
                r_err.result(timeout=5.0)
            assert exc_row.value.code == _C.ERROR_CODE_INTERNAL

            # 5. Rejections:
            #    - P ALREADY_EXISTS SubmitAck rejection must NEVER call ReleaseHandoffs;
            #    - D HANDOFF_INVALID SubmitAck rejection must NEVER fire on_release_handoff;
            #    - D OVERLOADED SubmitAck rejection notifies callback & P explicit release works.
            p_state.context_mode = "context_done"
            p_ok = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=8820,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            p_ok.result(timeout=5.0)
            p_dp = p_ok.outputs[0].disaggregated_params
            assert p_dp is not None

            p_state.reject_submit_code = _C.ERROR_CODE_ALREADY_EXISTS
            r_p_dup = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=8820,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            with pytest.raises(EngineRequestError) as exc_p_dup:
                r_p_dup.result(timeout=5.0)
            assert exc_p_dup.value.code == _C.ERROR_CODE_ALREADY_EXISTS
            p_state.reject_submit_code = None
            time.sleep(0.05)
            assert ("ctx-r4", 8820) not in p_state.released

            d_state.slow_delay_s = 0.0
            d_state.reject_submit_code = _C.ERROR_CODE_HANDOFF_INVALID
            r_d_bad = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(p_dp, request_type="generation_only"),
                )
            )
            with pytest.raises(EngineRequestError) as exc_d_bad:
                r_d_bad.result(timeout=5.0)
            assert exc_d_bad.value.code == _C.ERROR_CODE_HANDOFF_INVALID
            assert ("ctx-r4", 8820) not in d_released_callbacks

            d_state.reject_submit_code = _C.ERROR_CODE_OVERLOADED
            r_d_rej = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(p_dp, request_type="generation_only"),
                )
            )
            with pytest.raises(EngineRequestError) as exc_d_rej:
                r_d_rej.result(timeout=5.0)
            assert exc_d_rej.value.code == _C.ERROR_CODE_OVERLOADED
            assert ("ctx-r4", 8820) in d_released_callbacks
            statuses = p_proxy.release_handoffs([8820])
            assert statuses == [int(pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED)]
            assert ("ctx-r4", 8820) in p_state.released

            # 6. Mid-flight disconnect yields phase-aware RetryScope:
            #    P -> RETRY_SCOPE_NEW_DISAGG_ID, D -> RETRY_SCOPE_FROM_PREFILL.
            p_state.slow_delay_s = 5.0
            d_state.reject_submit_code = None
            d_state.slow_delay_s = 5.0
            r_p_disc = p_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=8830,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            r_d_disc = d_proxy.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(p_dp, request_type="generation_only"),
                )
            )
            p_eng.drop_active_session()
            d_eng.drop_active_session()
            with pytest.raises(EngineRequestError) as exc_p_disc:
                r_p_disc.result(timeout=5.0)
            assert exc_p_disc.value.retry_scope == _C.RETRY_SCOPE_NEW_DISAGG_ID
            with pytest.raises(EngineRequestError) as exc_d_disc:
                r_d_disc.result(timeout=5.0)
            assert exc_d_disc.value.retry_scope == _C.RETRY_SCOPE_FROM_PREFILL
        finally:
            p_proxy.shutdown()
            d_proxy.shutdown()
            ttl_proxy.shutdown()


def _make_kv_stored_event(
    event_id: int, block_hash: int, *, hash_algo: str | None = "sha256"
) -> pb.stats_pb2.KvEvent:
    ev = pb.stats_pb2.KvEvent(
        event_id=event_id,
        window_size=0,
        kind=pb.stats_pb2.KV_EVENT_KIND_STORED,
    )
    if hash_algo is not None:
        ev.hash_algo = hash_algo
    blk = ev.stored.blocks.add(block_hash=block_hash, cache_level=0, priority=1)
    blk.tokens.add(token_id=10, token_extra_id=0)
    return ev


def _make_kv_removed_event(event_id: int, block_hash: int) -> pb.stats_pb2.KvEvent:
    ev = pb.stats_pb2.KvEvent(
        event_id=event_id,
        window_size=0,
        kind=pb.stats_pb2.KV_EVENT_KIND_REMOVED,
        hash_algo="sha256",
    )
    ev.removed.block_hashes.append(block_hash)
    return ev


def test_c4_transceiver_state_and_c5_kv_events_push_pull_recovery() -> None:
    """C4 GetTransceiverState and C5 SubscribeKvEvents (push) / GetKvEvents (pull) + recovery."""
    # Stream 1: events 1, 2 then transient disconnect;
    # Stream 2: overlapping event 2 (deduped!), gap jump to 5 (emits all_cleared), then truncated batch.
    push_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,),
            instance_id="ctx-kv-push",
            kv_events_mode=_CAP.KV_EVENTS_MODE_PUSH,
        ),
        transceiver_state=b"\xde\xad\xbe\xef-state",
        kv_push_streams=[
            [
                pb.stats_pb2.KvEventBatch(
                    events=[_make_kv_stored_event(1, 1001), _make_kv_stored_event(2, 1002)]
                ),
                RuntimeError("transient drop"),
            ],
            [
                pb.stats_pb2.KvEventBatch(
                    events=[_make_kv_stored_event(2, 1002), _make_kv_removed_event(5, 1001)]
                ),
                pb.stats_pb2.KvEventBatch(
                    truncated=True,
                    events=[_make_kv_stored_event(10, 2001, hash_algo=None)],
                ),
            ],
        ],
    )
    pull_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,),
            instance_id="ctx-kv-pull",
            kv_events_mode=_CAP.KV_EVENTS_MODE_PULL,
        ),
        transceiver_unimplemented=True,
        kv_pull_batches=[
            pb.stats_pb2.KvEventBatch(events=[_make_kv_stored_event(1, 5001)]),
            pb.stats_pb2.KvEventBatch(
                events=[_make_kv_stored_event(1, 5001), _make_kv_stored_event(2, 5002)]
            ),
        ],
    )
    agg_state = _MockDisaggState(
        caps=_make_caps(phases=(_C.PHASE_AGGREGATED,), instance_id="agg-0", transfer_backend=""),
    )

    with (
        _run_mock_engine(push_state) as push_eng,
        _run_mock_engine(pull_state) as pull_eng,
        _run_mock_engine(agg_state) as agg_eng,
    ):
        # C5 launcher-only: frontend_id=1 must never subscribe or return KV events.
        attached = _make_proxy(push_eng.endpoint, server_role="context", frontend_id=1)
        try:
            time.sleep(0.05)
            assert push_state.kv_subscribe_cursors == []
            assert attached.get_kv_events(timeout=0.0) == []
            assert asyncio.run(_drain_async(attached.aget_kv_events(timeout=0.0))) == []
        finally:
            attached.shutdown()

        launcher = _make_proxy(push_eng.endpoint, server_role="context", frontend_id=0)
        pull_proxy = _make_proxy(pull_eng.endpoint, server_role="context", frontend_id=0)
        agg_proxy = _make_proxy(agg_eng.endpoint, server_role="aggregated", frontend_id=0)
        try:
            # C4: GetTransceiverState succeeds on disagg, raises EngineUnsupportedError on non-disagg / UNIMPLEMENTED.
            assert launcher.get_data_transceiver_state() == b"\xde\xad\xbe\xef-state"
            with pytest.raises(EngineUnsupportedError):
                pull_proxy.get_data_transceiver_state()
            with pytest.raises(EngineUnsupportedError):
                agg_proxy.get_data_transceiver_state()

            # C5 Push: wait for both streams (initial + reconnect with cursor=2) to finish delivery.
            deadline = time.monotonic() + 5.0
            collected: list[dict[str, object]] = []
            while time.monotonic() < deadline:
                collected.extend(launcher.get_kv_events(timeout=0.05))
                if any(
                    isinstance(ev.get("data"), dict)
                    and cast("dict[str, object]", ev["data"]).get("type") == "stored"
                    and ev.get("event_id") == 10
                    for ev in collected
                ):
                    break
            assert len(push_state.kv_subscribe_cursors) >= 2
            assert push_state.kv_subscribe_cursors[0] is None
            assert push_state.kv_subscribe_cursors[1] == 2
            # Event id 2 was deduplicated across reconnect, and truncated batch emitted all_cleared.
            stored_ids = [
                ev["event_id"]
                for ev in collected
                if cast("dict[str, object]", ev["data"])["type"] != "all_cleared"
            ]
            assert stored_ids.count(2) <= 1
            assert 10 in stored_ids
            assert any(
                cast("dict[str, object]", ev["data"])["type"] == "all_cleared"
                and ev.get("truncated") is True
                for ev in collected
            )

            # Verify native dict schema is directly consumable by KvCacheAwareRouter's state.
            state = KvCacheAwareServerState(
                "http://ctx:8000", use_tokens=False, tokens_per_block=16
            )
            state.update_with_events(collected)
            assert 2001 in state._block_table("sha256")

            # Bounded buffer invariant holds even across repeated cursor gaps.
            launcher._kv_events_max_buffered = 3
            for eid in (20, 25, 30, 35, 40):
                launcher._ingest_kv_event_batch(
                    pb.stats_pb2.KvEventBatch(
                        events=[_make_kv_stored_event(eid, 9000 + eid, hash_algo=None)]
                    )
                )
            assert len(launcher._kv_events_buf_obj()) <= 3
            gap_drained = launcher.get_kv_events(timeout=0.0)
            assert any(
                cast("dict[str, object]", ev["data"])["type"] == "all_cleared"
                and ev.get("truncated") is True
                for ev in gap_drained
            )

            # C5 Pull: GetKvEvents deduplicates overlapping event_id=1 and works via aget_kv_events(0).
            pull_1 = pull_proxy.get_kv_events(timeout=0.0)
            assert [ev["event_id"] for ev in pull_1] == [1]
            pull_2 = asyncio.run(_drain_async(pull_proxy.aget_kv_events(timeout=0.0)))
            assert [ev["event_id"] for ev in pull_2] == [2]
            assert pull_state.kv_pull_count == 2
        finally:
            launcher.shutdown()
            pull_proxy.shutdown()
            agg_proxy.shutdown()


async def _drain_async(aiter: object) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    async for item in cast("AsyncIterator[dict[str, object]]", aiter):
        out.append(item)
    return out


def test_r7_4mib_payload_r12_role_reconnect_capabilities_drift_and_subagent_affinity() -> None:
    """R7 >=4 MiB handoff & max_handoff_bytes=0, R12 role/reconnect/CAPABILITIES_CHANGED drift, subagent."""
    # 1. R7: >4 MiB SignedHandoff passes with max_handoff_bytes == 0 (unlimited) and rejects when capped.
    big_blob = b"X" * ((4 << 20) + 16384)
    p_big_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,),
            instance_id="ctx-big",
            integrity_scheme=_CAP.INTEGRITY_SCHEME_NONE,
            max_handoff_bytes=0,
        ),
        sign_key=None,
        max_request_bytes=16 << 20,
        max_frame_bytes=16 << 20,
        context_engine_state=big_blob,
        context_unknown_tail=b"",
    )
    d_big_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_GENERATION_ONLY,),
            instance_id="gen-big",
            integrity_scheme=_CAP.INTEGRITY_SCHEME_NONE,
            max_handoff_bytes=0,
        ),
        sign_key=None,
        max_request_bytes=16 << 20,
        max_frame_bytes=16 << 20,
    )
    d_small_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_GENERATION_ONLY,),
            instance_id="gen-small",
            integrity_scheme=_CAP.INTEGRITY_SCHEME_NONE,
            max_handoff_bytes=1024,
        ),
        sign_key=None,
    )

    with (
        _run_mock_engine(p_big_state) as p_big_eng,
        _run_mock_engine(d_big_state) as d_big_eng,
        _run_mock_engine(d_small_state) as d_small_eng,
    ):
        # R12 startup role mismatch fails fast with EngineStartupError(fatal=True).
        with pytest.raises(EngineStartupError) as exc_role:
            _make_proxy(p_big_eng.endpoint, server_role="generation")
        assert exc_role.value.fatal is True

        p_big = _make_proxy(p_big_eng.endpoint, server_role="context")
        d_big = _make_proxy(d_big_eng.endpoint, server_role="generation")
        d_small = _make_proxy(d_small_eng.endpoint, server_role="generation")
        try:
            sp = SamplingParams(max_tokens=8, end_id=2, pad_id=0)
            # Phased subagent_affinity_id allowed on P with non-empty conversation_id.
            r_big_p = p_big.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    conversation_params=ConversationParams(conversation_id="conv-1"),
                    scheduling_params=SchedulingParams(subagent_affinity_id="parent-1"),
                    disaggregated_params=DisaggregatedParams(
                        request_type="context_only",
                        disagg_request_id=77001,
                        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                    ),
                )
            )
            r_big_p.result(timeout=15.0)
            big_dp = r_big_p.outputs[0].disaggregated_params
            assert big_dp is not None and big_dp.opaque_state is not None
            assert len(big_dp.opaque_state) > (4 << 20)

            # Phased subagent_affinity_id without conversation_id rejected on P.
            with pytest.raises(EngineValidationError) as exc_sub_p:
                p_big.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp,
                        scheduling_params=SchedulingParams(subagent_affinity_id="parent-1"),
                        disaggregated_params=DisaggregatedParams(
                            request_type="context_only",
                            disagg_request_id=77002,
                            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                        ),
                    )
                )
            assert exc_sub_p.value.field == "sched.conversation_id"

            # >4 MiB SignedHandoff succeeds on D with max_handoff_bytes=0 (unlimited).
            r_big_d = d_big.submit(
                GenerationRequest(
                    prompt_token_ids=[10, 11],
                    sampling_params=sp,
                    disaggregated_params=dataclasses.replace(
                        big_dp, request_type="generation_only"
                    ),
                )
            )
            r_big_d.result(timeout=15.0)
            kv_recv = pb.disagg_pb2.KvHandoff.FromString(
                d_big_state.submitted[-1].disagg.handoff.handoff_bytes
            )
            assert len(kv_recv.engine_state) == len(big_blob)

            # Phased subagent_affinity_id rejected on D.
            with pytest.raises(EngineValidationError) as exc_sub_d:
                d_big.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp,
                        conversation_params=ConversationParams(conversation_id="conv-1"),
                        scheduling_params=SchedulingParams(subagent_affinity_id="parent-1"),
                        disaggregated_params=dataclasses.replace(
                            big_dp, request_type="generation_only"
                        ),
                    )
                )
            assert exc_sub_d.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

            # >4 MiB SignedHandoff rejected cleanly when D caps max_handoff_bytes=1024.
            with pytest.raises(EngineValidationError) as exc_cap:
                d_small.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=sp,
                        disaggregated_params=dataclasses.replace(
                            big_dp, request_type="generation_only"
                        ),
                    )
                )
            assert exc_cap.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG
            assert exc_cap.value.field == "disagg.handoff"
        finally:
            p_big.shutdown()
            d_big.shutdown()
            d_small.shutdown()

    # 2. Live CAPABILITIES_CHANGED drift marks engine lost; compatible refresh passes.
    drift_state = _MockDisaggState(
        caps=_make_caps(phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-drift", key_ids=("k1",)),
    )
    lost_events: list[str] = []
    with _run_mock_engine(drift_state) as drift_eng:
        proxy = _make_proxy(
            drift_eng.endpoint,
            server_role="context",
            on_engine_lost=lambda _p: lost_events.append("lost"),
        )
        try:
            # Compatible refresh (adding rotation key k2) keeps proxy healthy.
            compat_caps = _make_caps(
                phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-drift", key_ids=("k1", "k2")
            )
            drift_eng.push_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                    capabilities=compat_caps,
                )
            )
            time.sleep(0.1)
            assert proxy.check_health() is True and lost_events == []

            # Incompatible drift (kv_layout changed) triggers fatal engine loss.
            bad_caps = _make_caps(
                phases=(_C.PHASE_CONTEXT_ONLY,),
                instance_id="ctx-drift",
                key_ids=("k1", "k2"),
                layout_fp=b"layout-v2-broken",
            )
            drift_eng.push_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                    capabilities=bad_caps,
                )
            )
            deadline = time.monotonic() + 5.0
            while not lost_events and time.monotonic() < deadline:
                time.sleep(0.02)
            assert lost_events == ["lost"]
            assert proxy.check_health() is False
            with pytest.raises(EngineDeadError):
                proxy.submit(
                    GenerationRequest(
                        prompt_token_ids=[10, 11],
                        sampling_params=SamplingParams(max_tokens=4, end_id=2, pad_id=0),
                    )
                )
        finally:
            proxy.shutdown()

    # 3. R12 reconnect drift: after session drop, reconnecting to drifted transfer_backend fails fatal.
    rec_state = _MockDisaggState(
        caps=_make_caps(
            phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-rec", transfer_backend="nixl"
        ),
    )
    rec_lost: list[str] = []
    with _run_mock_engine(rec_state) as rec_eng:
        rec_proxy = _make_proxy(
            rec_eng.endpoint,
            server_role="context",
            start_health_watcher=True,
            health_poll_interval=0.05,
            on_engine_lost=lambda _p: rec_lost.append("lost"),
        )
        try:
            rec_state.caps = _make_caps(
                phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-rec", transfer_backend="ucx"
            )
            rec_eng.drop_active_session()
            deadline = time.monotonic() + 5.0
            while not rec_lost and time.monotonic() < deadline:
                time.sleep(0.02)
            assert rec_lost == ["lost"]
            assert rec_proxy.check_health() is False
        finally:
            rec_proxy.shutdown()


def test_llm_remote_context_only_preserves_sampling_max_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """R1: LLM._generate_async preserves original max_tokens for remote gRPC context_only requests."""
    import json
    from pathlib import Path

    from tensorrt_llm.llmapi import LLM

    model_dir = Path(str(tmp_path)) / "r1_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["UnregisteredCustomEngineForCausalLM"],
                "model_type": "llama",
                "vocab_size": 64,
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 64,
                "eos_token_id": 2,
                "bos_token_id": 1,
                "pad_token_id": 0,
            }
        ),
        encoding="utf-8",
    )

    p_state = _MockDisaggState(
        caps=_make_caps(phases=(_C.PHASE_CONTEXT_ONLY,), instance_id="ctx-llm-r1"),
    )
    with _run_mock_engine(p_state) as p_eng:
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", p_eng.endpoint)
        monkeypatch.setenv("TLLM_ENGINE_READY_TIMEOUT", "10")
        monkeypatch.setenv("TLLM_ENGINE_CONTROL_TIMEOUT", "3")
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        tok = _SimpleTokenizer()
        llm = LLM(model=str(model_dir), tokenizer=tok)
        try:
            assert isinstance(llm._executor, GenerationExecutorGrpcProxy)
            assert llm._executor.server_role == "context"
            assert llm._executor.disagg_transfer_backend == "nixl"
            out = llm.generate(
                {"prompt_token_ids": [10, 11, 12]},
                sampling_params=SamplingParams(max_tokens=128, min_tokens=5, end_id=2, pad_id=0),
                disaggregated_params=DisaggregatedParams(
                    request_type="context_only",
                    disagg_request_id=55501,
                    schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                ),
                use_tqdm=False,
            )
            assert out.finished is True
            # Verify max_tokens=128 & min_tokens=5 arrived untouched on the wire.
            wire_req = p_state.submitted[-1]
            assert wire_req.stop.max_tokens == 128
            assert wire_req.stop.min_tokens == 5
        finally:
            llm.shutdown()
