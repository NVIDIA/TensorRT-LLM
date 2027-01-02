# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame decoder and per-sequence state tracker for trtllm.engine.v1."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection
from typing import Protocol, TypeVar, cast

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .errors import EngineProtocolError

_T = TypeVar("_T")

__all__ = [
    "DecodedPromptLogprobs",
    "DecodedRow",
    "DecodedTimeBreakdown",
    "FrameDecoder",
    "SequenceAssemblyState",
    "decode_prompt_logprobs_proto",
    "finish_reason_to_str",
]

_FINISH_TO_STR: dict[int, str | None] = {
    pb.common_pb2.FINISH_REASON_NOT_FINISHED: None,
    pb.common_pb2.FINISH_REASON_END_ID: "stop",
    pb.common_pb2.FINISH_REASON_STOP_SEQUENCE: "stop",
    pb.common_pb2.FINISH_REASON_LENGTH: "length",
    pb.common_pb2.FINISH_REASON_TIMED_OUT: "timeout",
    pb.common_pb2.FINISH_REASON_CANCELLED: "cancelled",
    pb.common_pb2.FINISH_REASON_ERROR: None,
    pb.common_pb2.FINISH_REASON_CONTEXT_DONE: "length",
    pb.common_pb2.FINISH_REASON_ENCODER_DONE: "stop",
}

_VALID_FINISHES: frozenset[int] = frozenset(_FINISH_TO_STR)
_INTERRUPTED_FINISHES = (pb.common_pb2.FINISH_REASON_ERROR, pb.common_pb2.FINISH_REASON_CANCELLED)
_MAX_CONTINUATION_ENTRIES = 1_000_000
_MAX_CONTINUATION_FRAGMENTS = 10_000
_MAX_PROMPT_LOGPROBS_TOPK_ENTRIES = 10_000_000


def finish_reason_to_str(finish: int) -> str | None:
    """Map trtllm.engine.v1.FinishReason enum to native CompletionOutput finish_reason string."""
    return _FINISH_TO_STR.get(int(finish), None)


def _unpack_le_int(raw: bytes, fmt_char: str, count: int, name: str) -> list[int]:
    try:
        return [int(v) for v in wire_codec._unpack_col(raw, fmt_char, count, name)]
    except ValueError as exc:
        raise EngineProtocolError(str(exc)) from exc


def _unpack_le_float(raw: bytes, fmt_char: str, count: int, name: str) -> list[float]:
    try:
        return [float(v) for v in wire_codec._unpack_col(raw, fmt_char, count, name)]
    except ValueError as exc:
        raise EngineProtocolError(str(exc)) from exc


@dataclasses.dataclass
class DecodedPromptLogprobs:
    """Reassembled inline PromptLogprobs."""

    start: int = 0
    ids: list[int] = dataclasses.field(default_factory=list)
    sampled: list[float] = dataclasses.field(default_factory=list)
    ranks: list[int] = dataclasses.field(default_factory=list)
    topk: list[list[tuple[int, float]]] = dataclasses.field(default_factory=list)
    complete: bool = False


@dataclasses.dataclass
class DecodedTimeBreakdown:
    """Reassembled inline TimeBreakdown across continuation rows."""

    steps: list[ProtoMessage] = dataclasses.field(default_factory=list)
    ctx_chunks: list[ProtoMessage] = dataclasses.field(default_factory=list)
    ctx_gpu_forward_ms: float | None = None
    ctx_gpu_sample_ms: float | None = None
    complete: bool = False


class _PromptLogprobsProto(Protocol):
    """Typed structural view over ``output_pb2.PromptLogprobs``."""

    start: int
    count: int
    ids: bytes
    sampled: bytes
    rank: bytes
    topk_offsets: bytes
    topk_ids: bytes
    topk_logprobs: bytes
    has_more: bool

    def WhichOneof(self, oneof_group: str) -> str | None: ...


def decode_prompt_logprobs_proto(
    plp: ProtoMessage,
    *,
    max_entries: int = _MAX_CONTINUATION_ENTRIES,
    max_topk_entries: int = _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES,
) -> DecodedPromptLogprobs:
    """Decode inline columnar bytes of ``output_pb2.PromptLogprobs`` into lists.

    Args:
        plp: ``output_pb2.PromptLogprobs`` protobuf message to decode.
        max_entries: Upper bound on the end token index ``start + count``.
        max_topk_entries: Maximum total top-k candidate entries permitted in this piece.

    Raises:
        EngineProtocolError: If an unsupported ``payload_ref`` is set, bounds are exceeded,
            or any columnar byte buffer violates the CSR/column length invariants.
    """
    plp_msg = cast(_PromptLogprobsProto, plp)
    ref_kind = plp_msg.WhichOneof("payload_ref")
    if ref_kind is not None:
        raise EngineProtocolError(
            f"PromptLogprobs payload_ref={ref_kind} is not supported on inline-only client"
        )

    count = int(plp_msg.count)
    start = int(plp_msg.start)
    if start < 0 or count < 0:
        raise EngineProtocolError(
            f"PromptLogprobs start={start} and count={count} must be non-negative"
        )
    if start + count > max_entries:
        raise EngineProtocolError(
            f"PromptLogprobs range start+count={start + count} exceeds limit {max_entries}"
        )

    if count == 0:
        if plp_msg.topk_offsets:
            offsets = _unpack_le_int(plp_msg.topk_offsets, "I", 1, "prompt_logprobs.topk_offsets")
            if offsets[0] != 0:
                raise EngineProtocolError(f"prompt_logprobs.topk_offsets[0]={offsets[0]} != 0")
        inline_cols: tuple[tuple[str, bytes], ...] = (
            ("ids", plp_msg.ids),
            ("sampled", plp_msg.sampled),
            ("rank", plp_msg.rank),
            ("topk_ids", plp_msg.topk_ids),
            ("topk_logprobs", plp_msg.topk_logprobs),
        )
        for col_name, raw in inline_cols:
            if raw:
                raise EngineProtocolError(
                    f"PromptLogprobs.{col_name} must be empty when count=0 (got {len(raw)}B)"
                )
        return DecodedPromptLogprobs(start=start, complete=not bool(plp_msg.has_more))

    ids = _unpack_le_int(plp_msg.ids, "i", count, "prompt_logprobs.ids")
    sampled = _unpack_le_float(plp_msg.sampled, "f", count, "prompt_logprobs.sampled")
    ranks = (
        _unpack_le_int(plp_msg.rank, "I", count, "prompt_logprobs.rank")
        if plp_msg.rank
        else [0] * count
    )
    topk: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    if plp_msg.topk_offsets:
        offsets = _unpack_le_int(
            plp_msg.topk_offsets, "I", count + 1, "prompt_logprobs.topk_offsets"
        )
        if offsets[0] != 0:
            raise EngineProtocolError(f"prompt_logprobs.topk_offsets[0]={offsets[0]} != 0")
        for i in range(count):
            if offsets[i] > offsets[i + 1]:
                raise EngineProtocolError(f"prompt_logprobs.topk_offsets not monotonic at {i}")
        total = offsets[-1]
        if total > max_topk_entries:
            raise EngineProtocolError(
                f"PromptLogprobs topk candidates {total} exceed limit {max_topk_entries}"
            )
        c_ids = _unpack_le_int(plp_msg.topk_ids, "i", total, "prompt_logprobs.topk_ids")
        c_lps = _unpack_le_float(plp_msg.topk_logprobs, "f", total, "prompt_logprobs.topk_logprobs")
        for i in range(count):
            c0, c1 = offsets[i], offsets[i + 1]
            topk[i] = [(c_ids[j], c_lps[j]) for j in range(c0, c1)]
    elif plp_msg.topk_ids or plp_msg.topk_logprobs:
        raise EngineProtocolError(
            "PromptLogprobs topk_ids/topk_logprobs must be empty when topk_offsets is absent"
        )

    return DecodedPromptLogprobs(
        start=start,
        ids=ids,
        sampled=sampled,
        ranks=ranks,
        topk=topk,
        complete=not bool(plp_msg.has_more),
    )


def _extend_aligned(
    target: list[_T | None],
    prev_len: int,
    values: list[_T | None] | None,
) -> None:
    if values is not None:
        if len(target) < prev_len:
            target.extend([None] * (prev_len - len(target)))
        target.extend(values)


@dataclasses.dataclass
class SequenceAssemblyState:
    """Per-(handle, seq) stateful token/logprobs/fragment tracker."""

    handle: int
    seq: int
    token_ids: list[int] = dataclasses.field(default_factory=list)
    lp_sampled: list[float | None] = dataclasses.field(default_factory=list)
    lp_rank: list[int | None] = dataclasses.field(default_factory=list)
    lp_topk: list[list[tuple[int, float]] | None] = dataclasses.field(default_factory=list)
    cum_logprob: float | None = None
    has_cum_logprob: bool = False
    decoding_iter: int = 0
    cached_tokens: int = 0
    avg_decoded_tokens_per_iter: float | None = None
    ctx_chunks: ProtoMessage | None = None
    finish: int = pb.common_pb2.FINISH_REASON_NOT_FINISHED
    stop_index: int = wire_codec.NO_STOP_INDEX
    prompt_logprobs_buf: DecodedPromptLogprobs | None = None
    prompt_logprobs_fragments: int = 0
    prompt_logprobs_topk_entries: int = 0
    time_breakdown_buf: DecodedTimeBreakdown | None = None
    time_breakdown_fragments: int = 0


@dataclasses.dataclass
class DecodedRow:
    """One decoded, stateful row ready for per-request delivery."""

    frame_seq: int
    iter_first: int
    iter_last: int
    handle: int
    seq: int
    tokens: list[int]
    replace_from: int
    all_token_ids: list[int]
    finish: int
    row_flags: int
    stop_index: int
    cum_logprob: float | None
    decoding_iter: int
    cached_tokens: int
    lp_sampled: list[float] | None = None
    lp_rank: list[int] | None = None
    lp_topk: list[list[tuple[int, float]]] | None = None
    has_logprobs: bool = False
    omit_first_logprob: bool = False
    has_cum_logprob: bool = False
    avg_decoded_tokens_per_iter: float | None = None
    ctx_chunks: ProtoMessage | None = None
    prompt_info: ProtoMessage | None = None
    prompt_logprobs: DecodedPromptLogprobs | None = None
    final_info: ProtoMessage | None = None
    time_breakdown: DecodedTimeBreakdown | None = None
    step_metrics: ProtoMessage | None = None
    error: ProtoMessage | None = None
    handoff: pb.disagg_pb2.SignedHandoff | None = dataclasses.field(default=None, repr=False)
    raw_handoff_bytes: bytes | None = dataclasses.field(default=None, repr=False)
    encoder_handoff: pb.disagg_pb2.SignedEncoderHandoff | None = dataclasses.field(
        default=None, repr=False
    )

    @property
    def is_first_row(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_FIRST_ROW)

    @property
    def is_seq_final(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)

    @property
    def is_request_done(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)


class FrameDecoder:
    """Stateful columnar Frame decoder for a single SessionClient."""

    def __init__(self, *, accumulate_tokens: bool = True) -> None:
        self._states: dict[int, dict[int, SequenceAssemblyState]] = {}
        self._beam_handles: set[int] = set()
        self._accumulate_tokens = bool(accumulate_tokens)

    def register_beam_handle(self, handle: int) -> None:
        """Allow beam-history ``replace_from`` rewrites for ``handle``."""
        self._beam_handles.add(int(handle))

    def clear_handle(self, handle: int) -> None:
        """Drop state for all sequences of a finished handle."""
        self._states.pop(handle, None)
        self._beam_handles.discard(int(handle))

    def clear_all(self) -> None:
        self._states.clear()
        self._beam_handles.clear()

    def get_state(self, handle: int, seq: int = 0) -> SequenceAssemblyState | None:
        seqs = self._states.get(handle)
        if seqs is None:
            return None
        return seqs.get(seq)

    def _get_or_create_state(self, handle: int, seq: int) -> SequenceAssemblyState:
        seqs = self._states.get(handle)
        if seqs is None:
            seqs = {}
            self._states[handle] = seqs
        st = seqs.get(seq)
        if st is None:
            st = SequenceAssemblyState(handle=handle, seq=seq)
            seqs[seq] = st
        return st

    def decode(
        self,
        frame: pb.output_pb2.Frame | wire_codec.DecodedFrame,
        *,
        active_handles: Collection[int] | None = None,
    ) -> list[DecodedRow]:
        """Decode all rows of an ``output_pb2.Frame`` or pre-decoded ``wire_codec.DecodedFrame``.

        Args:
            frame: Encoded protobuf frame or pre-decoded columnar frame.
            active_handles: Optional set of currently active handles; rows for inactive
                handles are skipped and their assembly state is cleared.

        Clears handle assembly state on ``ROW_FLAG_REQUEST_DONE`` (and skips subsequent rows
        for that handle within the same frame) or on per-row decode exceptions, and clears
        per-sequence state on error or cancellation rows without ``ROW_FLAG_REQUEST_DONE``.
        """
        if isinstance(frame, wire_codec.DecodedFrame):
            raw_rows = frame.rows
        else:
            try:
                raw_rows = wire_codec.decode_frame(frame)
            except ValueError as exc:
                raise EngineProtocolError(
                    f"Invalid columnar Frame(seq={frame.frame_seq}): {exc}"
                ) from exc

        decoded_rows: list[DecodedRow] = []
        done_handles: set[int] = set()
        frame_seq = int(frame.frame_seq)
        iter_first = int(frame.iter_first)
        iter_last = int(frame.iter_last)

        for row in raw_rows:
            if row.handle in done_handles or (
                active_handles is not None and row.handle not in active_handles
            ):
                self.clear_handle(row.handle)
                continue
            try:
                drow = self._apply_row(
                    row,
                    frame_seq=frame_seq,
                    iter_first=iter_first,
                    iter_last=iter_last,
                )
            except BaseException:
                self.clear_handle(row.handle)
                raise
            decoded_rows.append(drow)
            if drow.is_request_done:
                done_handles.add(drow.handle)
                self.clear_handle(drow.handle)
            elif drow.finish in _INTERRUPTED_FINISHES:
                seqs = self._states.get(drow.handle)
                if seqs is not None:
                    seqs.pop(drow.seq, None)
                    if not seqs:
                        self._states.pop(drow.handle, None)
        return decoded_rows

    def _apply_row(
        self,
        row: wire_codec.FrameRow,
        *,
        frame_seq: int,
        iter_first: int,
        iter_last: int,
    ) -> DecodedRow:
        st = self._get_or_create_state(row.handle, row.seq)
        row_flags = int(row.row_flags)

        has_logprobs = bool(row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS)
        omit_first_logprob = (
            has_logprobs
            and bool(row_flags & wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB)
            and bool(row.tokens)
        )
        has_cum_logprob = bool(row_flags & wire_codec.ROW_FLAG_HAS_CUM_LOGPROB)

        row_lp_sampled: list[float] | None = None
        row_lp_rank: list[int] | None = None
        row_lp_topk: list[list[tuple[int, float]]] | None = None
        if has_logprobs:
            if row.lp_sampled is not None:
                row_lp_sampled = (
                    list(row.lp_sampled[1:]) if omit_first_logprob else list(row.lp_sampled)
                )
            elif not row.tokens:
                row_lp_sampled = []
            if row.lp_rank is not None:
                row_lp_rank = list(row.lp_rank[1:]) if omit_first_logprob else list(row.lp_rank)
            if row.lp_topk is not None:
                row_lp_topk = list(row.lp_topk[1:]) if omit_first_logprob else list(row.lp_topk)

        st_lp_sampled: list[float | None] | None = None
        st_lp_rank: list[int | None] | None = None
        st_lp_topk: list[list[tuple[int, float]] | None] | None = None
        if row_lp_sampled is not None:
            st_lp_sampled = [None, *row_lp_sampled] if omit_first_logprob else list(row_lp_sampled)
        if row_lp_rank is not None:
            st_lp_rank = [None, *row_lp_rank] if omit_first_logprob else list(row_lp_rank)
        if row_lp_topk is not None:
            st_lp_topk = [None, *row_lp_topk] if omit_first_logprob else list(row_lp_topk)

        if row.replace_from != wire_codec.NO_REPLACE_FROM:
            if int(row.handle) not in self._beam_handles:
                raise EngineProtocolError(
                    f"Unexpected beam replace_from={row.replace_from} on non-beam client"
                )
            if self._accumulate_tokens:
                rep = int(row.replace_from)
                if rep < 0 or rep > len(st.token_ids):
                    raise EngineProtocolError(
                        f"Invalid beam replace_from={rep} for accumulated len={len(st.token_ids)}"
                    )
                del st.token_ids[rep:]
                if st.lp_sampled is not None:
                    del st.lp_sampled[rep:]
                if st.lp_rank is not None:
                    del st.lp_rank[rep:]
                if st.lp_topk is not None:
                    del st.lp_topk[rep:]

        if self._accumulate_tokens:
            prev_len = len(st.token_ids)
            if row.tokens:
                st.token_ids.extend(row.tokens)
            _extend_aligned(st.lp_sampled, prev_len, st_lp_sampled)
            _extend_aligned(st.lp_rank, prev_len, st_lp_rank)
            _extend_aligned(st.lp_topk, prev_len, st_lp_topk)

        if has_cum_logprob and row.cum_logprob is not None:
            st.cum_logprob = float(row.cum_logprob)
            st.has_cum_logprob = True
        if row.decoding_iter:
            st.decoding_iter = int(row.decoding_iter)
        if row.cached_tokens:
            st.cached_tokens = int(row.cached_tokens)
        if row.avg_decoded_tokens_per_iter is not None:
            st.avg_decoded_tokens_per_iter = float(row.avg_decoded_tokens_per_iter)
        if row.stop_index != wire_codec.NO_STOP_INDEX:
            st.stop_index = int(row.stop_index)

        finish = int(row.finish)
        synth_error: ProtoMessage | None = None
        if finish not in _VALID_FINISHES:
            synth_error = pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INTERNAL,
                message=f"Unknown FinishReason={finish} received from engine",
            )
            finish = pb.common_pb2.FINISH_REASON_ERROR
            row_flags |= wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
        st.finish = finish

        prompt_info: ProtoMessage | None = None
        prompt_logprobs_done: DecodedPromptLogprobs | None = None
        final_info: ProtoMessage | None = None
        time_breakdown_done: DecodedTimeBreakdown | None = None
        step_metrics: ProtoMessage | None = None
        ctx_chunks: ProtoMessage | None = None
        error_info: ProtoMessage | None = synth_error
        handoff: pb.disagg_pb2.SignedHandoff | None = None
        raw_handoff_bytes: bytes | None = None
        encoder_handoff: pb.disagg_pb2.SignedEncoderHandoff | None = None

        try:
            extra = row.parsed_extra()
        except DecodeError as exc:
            raise EngineProtocolError(
                f"Invalid RowExtra in Frame(seq={frame_seq}, handle={row.handle}): "
                f"malformed RowExtra: {exc}"
            ) from exc

        if extra is not None:
            if extra.HasField("prompt_info"):
                pinfo = extra.prompt_info
                prompt_info = pinfo
                if pinfo.HasField("ctx_chunks"):
                    ctx_chunks = pinfo.ctx_chunks
                    st.ctx_chunks = ctx_chunks
                if pinfo.HasField("prompt_logprobs"):
                    prompt_logprobs_done = self._apply_prompt_logprobs(st, pinfo.prompt_logprobs)
            if extra.HasField("final_info"):
                finfo = extra.final_info
                final_info = finfo
                if finfo.HasField("ctx_chunks"):
                    ctx_chunks = finfo.ctx_chunks
                    st.ctx_chunks = ctx_chunks
                if finfo.HasField("time_breakdown"):
                    time_breakdown_done = self._apply_time_breakdown(st, finfo.time_breakdown)
            if extra.HasField("step_metrics"):
                step_metrics = extra.step_metrics
            if extra.HasField("error"):
                error_info = extra.error
            if extra.HasField("handoff"):
                handoff = extra.handoff
                raw_handoff_bytes = extra.handoff.SerializeToString()
            if extra.HasField("encoder_handoff"):
                encoder_handoff = extra.encoder_handoff

        if finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE:
            if encoder_handoff is not None:
                raise EngineProtocolError(
                    f"CONTEXT_DONE must not carry encoder_handoff "
                    f"(seq={frame_seq}, handle={row.handle})"
                )
            if handoff is None and row.seq == 0:
                raise EngineProtocolError(
                    f"CONTEXT_DONE row 0 missing handoff (seq={frame_seq}, handle={row.handle})"
                )
            if handoff is not None and not handoff.handoff_bytes:
                raise EngineProtocolError(
                    f"CONTEXT_DONE empty handoff_bytes (seq={frame_seq}, handle={row.handle})"
                )
        elif finish == pb.common_pb2.FINISH_REASON_ENCODER_DONE:
            if row.tokens:
                raise EngineProtocolError(
                    f"ENCODER_DONE requires empty tokens (seq={frame_seq}, handle={row.handle})"
                )
            if handoff is not None:
                raise EngineProtocolError(
                    f"ENCODER_DONE must not carry handoff (seq={frame_seq}, handle={row.handle})"
                )
            if encoder_handoff is not None and not encoder_handoff.handoff_bytes:
                raise EngineProtocolError(
                    f"ENCODER_DONE empty encoder_handoff handoff_bytes "
                    f"(seq={frame_seq}, handle={row.handle})"
                )
            has_legacy_handles = extra is not None and (
                bool(extra.mm_embedding_handles)
                or bool(extra.has_empty_mm_embedding_handles)
                or extra.HasField("mrope_position_ids_handle")
                or extra.HasField("mrope_position_deltas_handle")
            )
            if encoder_handoff is None and not has_legacy_handles and row.seq == 0:
                raise EngineProtocolError(
                    f"ENCODER_DONE row 0 missing encoder_handoff "
                    f"(seq={frame_seq}, handle={row.handle})"
                )

        is_seq_final = bool(row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
        is_request_done = bool(row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
        if (is_seq_final or is_request_done) and finish not in _INTERRUPTED_FINISHES:
            states_to_check = (
                list(self._states.get(row.handle, {}).values()) if is_request_done else [st]
            )
            for check_st in states_to_check:
                if check_st.prompt_logprobs_buf is not None:
                    raise EngineProtocolError(
                        f"Incomplete PromptLogprobs continuation for seq={check_st.seq} "
                        f"at terminal row (handle={row.handle}, seq={row.seq})"
                    )
                if check_st.time_breakdown_buf is not None:
                    raise EngineProtocolError(
                        f"Incomplete TimeBreakdown continuation for seq={check_st.seq} "
                        f"at terminal row (handle={row.handle}, seq={row.seq})"
                    )

        return DecodedRow(
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            handle=row.handle,
            seq=row.seq,
            tokens=list(row.tokens),
            replace_from=row.replace_from,
            all_token_ids=list(st.token_ids) if self._accumulate_tokens else [],
            finish=finish,
            row_flags=row_flags,
            stop_index=row.stop_index,
            cum_logprob=st.cum_logprob,
            decoding_iter=st.decoding_iter,
            cached_tokens=st.cached_tokens,
            lp_sampled=row_lp_sampled,
            lp_rank=row_lp_rank,
            lp_topk=row_lp_topk,
            has_logprobs=has_logprobs,
            omit_first_logprob=omit_first_logprob,
            has_cum_logprob=has_cum_logprob or st.has_cum_logprob,
            avg_decoded_tokens_per_iter=st.avg_decoded_tokens_per_iter,
            ctx_chunks=ctx_chunks,
            prompt_info=prompt_info,
            prompt_logprobs=prompt_logprobs_done,
            final_info=final_info,
            time_breakdown=time_breakdown_done,
            step_metrics=step_metrics,
            error=error_info,
            handoff=handoff,
            raw_handoff_bytes=raw_handoff_bytes,
            encoder_handoff=encoder_handoff,
        )

    def _apply_prompt_logprobs(
        self, st: SequenceAssemblyState, plp: ProtoMessage
    ) -> DecodedPromptLogprobs | None:
        buf = st.prompt_logprobs_buf
        if buf is None:
            remaining_topk = _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES
        else:
            if st.prompt_logprobs_fragments + 1 > _MAX_CONTINUATION_FRAGMENTS:
                raise EngineProtocolError(
                    f"PromptLogprobs continuation fragment count {st.prompt_logprobs_fragments + 1} "
                    f"exceeds limit {_MAX_CONTINUATION_FRAGMENTS}"
                )
            remaining_topk = max(
                0, _MAX_PROMPT_LOGPROBS_TOPK_ENTRIES - st.prompt_logprobs_topk_entries
            )
        frag = decode_prompt_logprobs_proto(
            plp,
            max_entries=_MAX_CONTINUATION_ENTRIES,
            max_topk_entries=remaining_topk,
        )
        frag_topk_entries = sum(len(cands) for cands in frag.topk)
        if buf is None:
            st.prompt_logprobs_buf = frag
            st.prompt_logprobs_fragments = 1
            st.prompt_logprobs_topk_entries = frag_topk_entries
            buf = frag
        else:
            st.prompt_logprobs_fragments += 1
            expected_start = buf.start + len(buf.ids)
            if frag.start != expected_start:
                raise EngineProtocolError(
                    f"PromptLogprobs continuation start mismatch: got {frag.start}, expected {expected_start}"
                )
            buf.ids.extend(frag.ids)
            buf.sampled.extend(frag.sampled)
            buf.ranks.extend(frag.ranks)
            buf.topk.extend(frag.topk)
            st.prompt_logprobs_topk_entries += frag_topk_entries
            buf.complete = frag.complete
        if buf.complete:
            st.prompt_logprobs_buf = None
            st.prompt_logprobs_fragments = 0
            st.prompt_logprobs_topk_entries = 0
            return buf
        return None

    def _apply_time_breakdown(
        self, st: SequenceAssemblyState, tb: pb.output_pb2.TimeBreakdown
    ) -> DecodedTimeBreakdown | None:
        ref_kind = tb.WhichOneof("payload_ref")
        if ref_kind is not None:
            raise EngineProtocolError(
                f"TimeBreakdown payload_ref={ref_kind} is not supported on inline-only client"
            )
        buf = st.time_breakdown_buf
        if buf is None:
            buf = DecodedTimeBreakdown()
            st.time_breakdown_buf = buf
            st.time_breakdown_fragments = 0
        st.time_breakdown_fragments += 1
        if st.time_breakdown_fragments > _MAX_CONTINUATION_FRAGMENTS:
            raise EngineProtocolError(
                f"TimeBreakdown continuation fragment count {st.time_breakdown_fragments} "
                f"exceeds limit {_MAX_CONTINUATION_FRAGMENTS}"
            )
        offset = int(tb.steps_offset)
        if tb.steps:
            if offset != len(buf.steps):
                raise EngineProtocolError(
                    f"TimeBreakdown continuation steps_offset={offset} != current {len(buf.steps)}"
                )
            if len(buf.steps) + len(tb.steps) > _MAX_CONTINUATION_ENTRIES:
                raise EngineProtocolError(
                    f"TimeBreakdown accumulated steps {len(buf.steps) + len(tb.steps)} "
                    f"exceed limit {_MAX_CONTINUATION_ENTRIES}"
                )
            buf.steps.extend(tb.steps)
        ctx_offset = int(tb.ctx_chunks_offset)
        if tb.ctx_chunks:
            if ctx_offset != len(buf.ctx_chunks):
                raise EngineProtocolError(
                    f"TimeBreakdown continuation ctx_chunks_offset={ctx_offset} != current "
                    f"{len(buf.ctx_chunks)}"
                )
            if len(buf.ctx_chunks) + len(tb.ctx_chunks) > _MAX_CONTINUATION_ENTRIES:
                raise EngineProtocolError(
                    f"TimeBreakdown accumulated ctx_chunks "
                    f"{len(buf.ctx_chunks) + len(tb.ctx_chunks)} exceed limit "
                    f"{_MAX_CONTINUATION_ENTRIES}"
                )
            buf.ctx_chunks.extend(tb.ctx_chunks)
        if tb.HasField("ctx_gpu_forward_ms"):
            buf.ctx_gpu_forward_ms = float(tb.ctx_gpu_forward_ms)
        if tb.HasField("ctx_gpu_sample_ms"):
            buf.ctx_gpu_sample_ms = float(tb.ctx_gpu_sample_ms)
        if not tb.has_more:
            buf.complete = True
            st.time_breakdown_buf = None
            st.time_breakdown_fragments = 0
            return buf
        return None
