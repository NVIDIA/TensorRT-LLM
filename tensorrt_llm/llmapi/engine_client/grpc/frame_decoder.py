# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame decoder, sequence state tracker, and continuation/fragment assembler."""

from __future__ import annotations

import dataclasses

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blobs import BlobClient
from .errors import EngineProtocolError

__all__ = [
    "DecodedPromptLogprobs",
    "DecodedRow",
    "DecodedTimeBreakdown",
    "FrameDecoder",
    "SequenceAssemblyState",
    "TensorSegmentTracker",
    "decode_prompt_logprobs_proto",
    "finish_reason_to_str",
]

# FinishReason enum -> native CompletionOutput.finish_reason string (or None if unfinished/error)
_FINISH_TO_STR: dict[int, str | None] = {
    pb.common_pb2.FINISH_REASON_NOT_FINISHED: None,
    pb.common_pb2.FINISH_REASON_END_ID: "stop",
    pb.common_pb2.FINISH_REASON_STOP_SEQUENCE: "stop",
    pb.common_pb2.FINISH_REASON_LENGTH: "length",
    pb.common_pb2.FINISH_REASON_TIMED_OUT: "timeout",
    pb.common_pb2.FINISH_REASON_CANCELLED: "cancelled",
    pb.common_pb2.FINISH_REASON_ERROR: None,
    pb.common_pb2.FINISH_REASON_CONTEXT_DONE: "length",
}

_VALID_FINISHES: frozenset[int] = frozenset(_FINISH_TO_STR)


def finish_reason_to_str(finish: int) -> str | None:
    """Map trtllm.engine.v1.FinishReason enum to native CompletionOutput finish_reason string."""
    return _FINISH_TO_STR.get(int(finish), None)


def _unpack_le_int(raw: bytes, fmt_char: str, count: int, name: str) -> list[int]:
    return [int(v) for v in wire_codec._unpack_col(raw, fmt_char, count, name)]


def _unpack_le_float(raw: bytes, fmt_char: str, count: int, name: str) -> list[float]:
    return [float(v) for v in wire_codec._unpack_col(raw, fmt_char, count, name)]


@dataclasses.dataclass
class DecodedPromptLogprobs:
    """Reassembled PromptLogprobs (from inline fragments or SHM/Blob payload_ref)."""

    start: int = 0
    ids: list[int] = dataclasses.field(default_factory=list)
    sampled: list[float] = dataclasses.field(default_factory=list)
    ranks: list[int] = dataclasses.field(default_factory=list)
    topk: list[list[tuple[int, float]]] = dataclasses.field(default_factory=list)
    complete: bool = False


@dataclasses.dataclass
class DecodedTimeBreakdown:
    """Reassembled TimeBreakdown across continuation rows (steps_offset / ctx_chunks_offset / has_more)."""

    steps: list[ProtoMessage] = dataclasses.field(default_factory=list)
    ctx_chunks: list[ProtoMessage] = dataclasses.field(default_factory=list)
    ctx_gpu_forward_ms: float | None = None
    ctx_gpu_sample_ms: float | None = None
    complete: bool = False


def decode_prompt_logprobs_proto(plp: ProtoMessage) -> DecodedPromptLogprobs:
    """Decode inline columnar bytes of output_pb2.PromptLogprobs into lists."""
    count = int(plp.count)
    start = int(plp.start)
    if count == 0:
        return DecodedPromptLogprobs(start=start, complete=not bool(plp.has_more))

    ids = _unpack_le_int(plp.ids, "i", count, "prompt_logprobs.ids")
    sampled = _unpack_le_float(plp.sampled, "f", count, "prompt_logprobs.sampled")
    ranks = (
        _unpack_le_int(plp.rank, "I", count, "prompt_logprobs.rank") if plp.rank else [0] * count
    )
    topk: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    if plp.topk_offsets:
        offsets = _unpack_le_int(plp.topk_offsets, "I", count + 1, "prompt_logprobs.topk_offsets")
        if offsets[0] != 0:
            raise EngineProtocolError(f"prompt_logprobs.topk_offsets[0]={offsets[0]} != 0")
        for i in range(count):
            if offsets[i] > offsets[i + 1]:
                raise EngineProtocolError(f"prompt_logprobs.topk_offsets not monotonic at {i}")
        total = offsets[-1]
        c_ids = (
            _unpack_le_int(plp.topk_ids, "i", total, "prompt_logprobs.topk_ids")
            if total > 0
            else []
        )
        c_lps = (
            _unpack_le_float(plp.topk_logprobs, "f", total, "prompt_logprobs.topk_logprobs")
            if total > 0
            else []
        )
        for i in range(count):
            c0, c1 = offsets[i], offsets[i + 1]
            topk[i] = [(c_ids[j], c_lps[j]) for j in range(c0, c1)]

    return DecodedPromptLogprobs(
        start=start,
        ids=ids,
        sampled=sampled,
        ranks=ranks,
        topk=topk,
        complete=not bool(plp.has_more),
    )


@dataclasses.dataclass
class TensorSegmentTracker:
    """Tracks streaming append-only base ref for a single (handle, seq, kind, name)."""

    kind: int
    name: str
    base_ref: ProtoMessage | None = None


@dataclasses.dataclass
class SequenceAssemblyState:
    """Per-(handle, seq) stateful token/beam/logprobs/fragment tracker."""

    handle: int
    seq: int
    token_ids: list[int] = dataclasses.field(default_factory=list)
    lp_sampled: list[float] = dataclasses.field(default_factory=list)
    lp_rank: list[int] = dataclasses.field(default_factory=list)
    lp_topk: list[list[tuple[int, float]]] = dataclasses.field(default_factory=list)
    cum_logprob: float | None = None
    has_cum_logprob: bool = False
    decoding_iter: int = 0
    cached_tokens: int = 0
    avg_decoded_tokens_per_iter: float | None = None
    ctx_chunks: ProtoMessage | None = None
    finish: int = pb.common_pb2.FINISH_REASON_NOT_FINISHED
    stop_index: int = wire_codec.NO_STOP_INDEX
    # Reassembly buffers
    prompt_logprobs_buf: DecodedPromptLogprobs | None = None
    time_breakdown_buf: DecodedTimeBreakdown | None = None
    # Streaming tensor segments keyed by (kind, name)
    tensor_segments: dict[tuple[int, str], TensorSegmentTracker] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass
class DecodedRow:
    """One decoded, stateful row ready for per-request delivery."""

    frame_seq: int
    iter_first: int
    iter_last: int
    handle: int
    seq: int
    # Incremental or replaced tokens for this row
    tokens: list[int]
    replace_from: int
    # Full sequence token ids after applying this row
    all_token_ids: list[int]
    finish: int
    row_flags: int
    stop_index: int
    cum_logprob: float | None
    decoding_iter: int
    cached_tokens: int
    # Per-token logprobs aligned with `tokens` (or `tokens[1:]` when omit_first_logprob is True)
    lp_sampled: list[float] | None = None
    lp_rank: list[int] | None = None
    lp_topk: list[list[tuple[int, float]]] | None = None
    # Explicit presence / omission flags from RowFlag bits
    has_logprobs: bool = False
    omit_first_logprob: bool = False
    has_cum_logprob: bool = False
    # Hot column average decoded tokens per iteration (optional)
    avg_decoded_tokens_per_iter: float | None = None
    # Chunked-context prefill counters from PromptInfo.ctx_chunks or FinalInfo.ctx_chunks
    ctx_chunks: ProtoMessage | None = None
    # Attachments (after continuation / payload_ref / tensor resolution)
    prompt_info: ProtoMessage | None = None
    prompt_logprobs: DecodedPromptLogprobs | None = None
    final_info: ProtoMessage | None = None
    time_breakdown: DecodedTimeBreakdown | None = None
    step_metrics: ProtoMessage | None = None
    error: ProtoMessage | None = None
    handoff: ProtoMessage | None = None
    # Resolved tensors produced on this row: list of (kind, name, begin, end, tensor)
    tensors: list[tuple[int, str, int, int, object]] = dataclasses.field(default_factory=list)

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
    """Stateful columnar Frame decoder for a single SessionClient.

    Decodes hot columns via wire_codec.decode_frame in bulk, honors ROW_FLAG_HAS_LOGPROBS /
    ROW_FLAG_OMIT_FIRST_LOGPROB / ROW_FLAG_HAS_CUM_LOGPROB, applies per-(handle, seq) beam
    replace_from overwrite semantics, reassembles fragmented PromptLogprobs and TimeBreakdown
    continuations (including SHM/Blob payload_ref), and resolves INLINE / SHM / CUDA_IPC /
    BLOB_FETCH tensors.
    """

    def __init__(self, blob_client: BlobClient | None = None) -> None:
        self._blob_client = blob_client
        # (handle, seq) -> SequenceAssemblyState
        self._states: dict[tuple[int, int], SequenceAssemblyState] = {}

    def clear_handle(self, handle: int) -> None:
        """Drop state for all sequences of a finished handle."""
        keys = [k for k in self._states if k[0] == handle]
        for k in keys:
            self._states.pop(k, None)

    def clear_all(self) -> None:
        self._states.clear()

    def get_state(self, handle: int, seq: int = 0) -> SequenceAssemblyState | None:
        return self._states.get((handle, seq))

    def _get_or_create_state(self, handle: int, seq: int) -> SequenceAssemblyState:
        key = (handle, seq)
        st = self._states.get(key)
        if st is None:
            st = SequenceAssemblyState(handle=handle, seq=seq)
            self._states[key] = st
        return st

    async def decode(
        self,
        frame: ProtoMessage,
        *,
        resolve_tensors: bool = True,
        unlink_shm: bool = False,
    ) -> list[DecodedRow]:
        """Decode all rows of an output_pb2.Frame in wire order."""
        try:
            raw_rows = wire_codec.decode_frame(frame)
        except ValueError as exc:
            raise EngineProtocolError(
                f"Invalid columnar Frame(seq={frame.frame_seq}): {exc}"
            ) from exc

        decoded_rows: list[DecodedRow] = []
        frame_seq = int(frame.frame_seq)
        iter_first = int(frame.iter_first)
        iter_last = int(frame.iter_last)

        for row in raw_rows:
            drow = await self._apply_row(
                row,
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                resolve_tensors=resolve_tensors,
                unlink_shm=unlink_shm,
            )
            decoded_rows.append(drow)
            if drow.is_request_done:
                self.clear_handle(drow.handle)

        return decoded_rows

    async def _apply_row(
        self,
        row: wire_codec.FrameRow,
        *,
        frame_seq: int,
        iter_first: int,
        iter_last: int,
        resolve_tensors: bool,
        unlink_shm: bool,
    ) -> DecodedRow:
        st = self._get_or_create_state(row.handle, row.seq)
        row_flags = int(row.row_flags)

        has_logprobs = bool(row_flags & wire_codec.ROW_FLAG_HAS_LOGPROBS)
        omit_first_logprob = has_logprobs and bool(
            row_flags & wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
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

        # Apply token append or beam replace_from overwrite semantics
        if row.replace_from != wire_codec.NO_REPLACE_FROM:
            pos = int(row.replace_from)
            if pos > len(st.token_ids):
                pos = len(st.token_ids)
            st.token_ids[pos:] = row.tokens
            if row_lp_sampled is not None:
                st.lp_sampled[pos:] = row_lp_sampled
            elif pos < len(st.lp_sampled):
                del st.lp_sampled[pos:]
            if row_lp_rank is not None:
                st.lp_rank[pos:] = row_lp_rank
            elif pos < len(st.lp_rank):
                del st.lp_rank[pos:]
            if row_lp_topk is not None:
                st.lp_topk[pos:] = row_lp_topk
            elif pos < len(st.lp_topk):
                del st.lp_topk[pos:]
        else:
            if row.tokens:
                st.token_ids.extend(row.tokens)
            if row_lp_sampled is not None:
                st.lp_sampled.extend(row_lp_sampled)
            if row_lp_rank is not None:
                st.lp_rank.extend(row_lp_rank)
            if row_lp_topk is not None:
                st.lp_topk.extend(row_lp_topk)

        # Honor ROW_FLAG_HAS_CUM_LOGPROB so a genuine NaN cum_logprob is preserved and
        # an absent row padded with NaN does not overwrite prior state.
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
        # Protocol common.proto rule: unknown FinishReason -> treat as terminal ERROR.
        synth_error: ProtoMessage | None = None
        if finish not in _VALID_FINISHES:
            synth_error = pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INTERNAL,
                message=f"Unknown FinishReason={finish} received from engine",
            )
            finish = pb.common_pb2.FINISH_REASON_ERROR
            row_flags |= wire_codec.ROW_FLAG_SEQ_FINAL

        st.finish = finish

        prompt_info: ProtoMessage | None = None
        prompt_logprobs_done: DecodedPromptLogprobs | None = None
        final_info: ProtoMessage | None = None
        time_breakdown_done: DecodedTimeBreakdown | None = None
        step_metrics: ProtoMessage | None = None
        ctx_chunks: ProtoMessage | None = None
        error_info: ProtoMessage | None = synth_error
        handoff_msg: ProtoMessage | None = None
        resolved_tensors: list[tuple[int, str, int, int, object]] = []

        extra = row.extra
        if extra is not None and not isinstance(extra, (bytes, bytearray, memoryview)):
            # 1) PromptInfo & PromptLogprobs (including fragments & payload_ref)
            if extra.HasField("prompt_info"):
                prompt_info = extra.prompt_info
                if prompt_info.HasField("ctx_chunks"):
                    ctx_chunks = prompt_info.ctx_chunks
                    st.ctx_chunks = ctx_chunks
                if prompt_info.HasField("prompt_logprobs"):
                    prompt_logprobs_done = await self._apply_prompt_logprobs(
                        st, prompt_info.prompt_logprobs, unlink_shm=unlink_shm
                    )
                if resolve_tensors and prompt_info.tensors:
                    for out_tensor in prompt_info.tensors:
                        resolved = await self._resolve_output_tensor(
                            st, out_tensor, streaming_segment=False, unlink_shm=unlink_shm
                        )
                        if resolved is not None:
                            resolved_tensors.append(resolved)

            # 2) RowExtra.tensors[] (streaming append-only segments)
            if resolve_tensors and extra.tensors:
                for out_tensor in extra.tensors:
                    resolved = await self._resolve_output_tensor(
                        st, out_tensor, streaming_segment=True, unlink_shm=unlink_shm
                    )
                    if resolved is not None:
                        resolved_tensors.append(resolved)

            # 3) FinalInfo & TimeBreakdown (including continuation fragments & payload_ref)
            if extra.HasField("final_info"):
                final_info = extra.final_info
                if final_info.HasField("ctx_chunks"):
                    ctx_chunks = final_info.ctx_chunks
                    st.ctx_chunks = ctx_chunks
                if final_info.HasField("time_breakdown"):
                    time_breakdown_done = await self._apply_time_breakdown(
                        st, final_info.time_breakdown, unlink_shm=unlink_shm
                    )
                if resolve_tensors and final_info.tensors:
                    for out_tensor in final_info.tensors:
                        resolved = await self._resolve_output_tensor(
                            st, out_tensor, streaming_segment=False, unlink_shm=unlink_shm
                        )
                        if resolved is not None:
                            resolved_tensors.append(resolved)

            # 4) StepMetrics, ErrorInfo & SignedHandoff
            if extra.HasField("step_metrics"):
                step_metrics = extra.step_metrics
            if extra.HasField("error"):
                error_info = extra.error
            if extra.HasField("handoff"):
                handoff_msg = extra.handoff

        return DecodedRow(
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            handle=row.handle,
            seq=row.seq,
            tokens=list(row.tokens),
            replace_from=row.replace_from,
            all_token_ids=list(st.token_ids),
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
            handoff=handoff_msg,
            tensors=resolved_tensors,
        )

    async def _apply_prompt_logprobs(
        self,
        st: SequenceAssemblyState,
        plp: ProtoMessage,
        *,
        unlink_shm: bool,
    ) -> DecodedPromptLogprobs | None:
        """Reassemble fragmented PromptLogprobs or fetch via payload_ref (SHM/Blob)."""
        ref_kind = plp.WhichOneof("payload_ref")
        outer_has_more = bool(plp.has_more)
        if ref_kind in ("shm", "blob"):
            if self._blob_client is None:
                raise EngineProtocolError(
                    f"PromptLogprobs uses payload_ref={ref_kind} but no BlobClient is configured"
                )
            raw = await self._blob_client.read_payload_ref(
                shm=plp.shm if ref_kind == "shm" else None,
                blob=plp.blob if ref_kind == "blob" else None,
                unlink_shm=unlink_shm,
            )
            inner = pb.output_pb2.PromptLogprobs()
            inner.ParseFromString(raw)
            plp = inner

        frag = decode_prompt_logprobs_proto(plp)
        if outer_has_more:
            frag.complete = False
        buf = st.prompt_logprobs_buf
        if buf is None:
            st.prompt_logprobs_buf = frag
            buf = frag
        else:
            expected_start = buf.start + len(buf.ids)
            if frag.start != expected_start:
                raise EngineProtocolError(
                    f"PromptLogprobs continuation start mismatch: got {frag.start}, expected {expected_start}"
                )
            buf.ids.extend(frag.ids)
            buf.sampled.extend(frag.sampled)
            buf.ranks.extend(frag.ranks)
            buf.topk.extend(frag.topk)
            buf.complete = frag.complete

        if buf.complete:
            st.prompt_logprobs_buf = None
            return buf
        return None

    async def _apply_time_breakdown(
        self,
        st: SequenceAssemblyState,
        tb: ProtoMessage,
        *,
        unlink_shm: bool,
    ) -> DecodedTimeBreakdown | None:
        """Reassemble fragmented TimeBreakdown continuations or fetch via payload_ref."""
        ref_kind = tb.WhichOneof("payload_ref")
        outer_has_more = bool(tb.has_more)
        if ref_kind in ("shm", "blob"):
            if self._blob_client is None:
                raise EngineProtocolError(
                    f"TimeBreakdown uses payload_ref={ref_kind} but no BlobClient is configured"
                )
            raw = await self._blob_client.read_payload_ref(
                shm=tb.shm if ref_kind == "shm" else None,
                blob=tb.blob if ref_kind == "blob" else None,
                unlink_shm=unlink_shm,
            )
            inner = pb.output_pb2.TimeBreakdown()
            inner.ParseFromString(raw)
            tb = inner

        buf = st.time_breakdown_buf
        if buf is None:
            buf = DecodedTimeBreakdown()
            st.time_breakdown_buf = buf
        offset = int(tb.steps_offset)
        if offset != len(buf.steps) and tb.steps:
            if offset < len(buf.steps):
                buf.steps[offset:] = list(tb.steps)
            else:
                raise EngineProtocolError(
                    f"TimeBreakdown continuation steps_offset={offset} != current {len(buf.steps)}"
                )
        else:
            buf.steps.extend(tb.steps)

        ctx_offset = int(tb.ctx_chunks_offset)
        if ctx_offset != len(buf.ctx_chunks) and tb.ctx_chunks:
            if ctx_offset < len(buf.ctx_chunks):
                buf.ctx_chunks[ctx_offset:] = list(tb.ctx_chunks)
            else:
                raise EngineProtocolError(
                    f"TimeBreakdown continuation ctx_chunks_offset={ctx_offset} != current {len(buf.ctx_chunks)}"
                )
        else:
            buf.ctx_chunks.extend(tb.ctx_chunks)

        if tb.HasField("ctx_gpu_forward_ms"):
            buf.ctx_gpu_forward_ms = float(tb.ctx_gpu_forward_ms)
        if tb.HasField("ctx_gpu_sample_ms"):
            buf.ctx_gpu_sample_ms = float(tb.ctx_gpu_sample_ms)
        if not (outer_has_more or tb.has_more):
            buf.complete = True
            st.time_breakdown_buf = None
            return buf
        return None

    async def _resolve_output_tensor(
        self,
        st: SequenceAssemblyState,
        out_tensor: ProtoMessage,
        *,
        streaming_segment: bool,
        unlink_shm: bool,
    ) -> tuple[int, str, int, int, object] | None:
        """Resolve an output_pb2.OutputTensor, supporting append-only streaming segment continuation."""
        kind = int(out_tensor.kind)
        name = out_tensor.name if out_tensor.HasField("name") else ""
        begin = int(out_tensor.token_range.begin) if out_tensor.HasField("token_range") else 0
        end = int(out_tensor.token_range.end) if out_tensor.HasField("token_range") else 0
        has_ref = out_tensor.HasField("ref") and out_tensor.ref.WhichOneof("location") is not None

        key = (kind, name)
        if streaming_segment:
            seg = st.tensor_segments.get(key)
            if seg is None:
                seg = TensorSegmentTracker(kind=kind, name=name)
                st.tensor_segments[key] = seg
            if has_ref:
                ref = out_tensor.ref
                seg.base_ref = ref
                tensor = await self._read_ref(ref, unlink_shm=unlink_shm)
            else:
                if seg.base_ref is None:
                    raise EngineProtocolError(
                        f"Streaming OutputTensor(kind={kind}, name={name!r}) omitted ref before any base ref"
                    )
                ref = seg.base_ref
                n_toks = max(0, end - begin)
                if n_toks == 0:
                    return None
                info = wire_codec.DTYPE_INFO.get(int(ref.dtype))
                if info is None:
                    raise EngineProtocolError(f"Unsupported DType {ref.dtype} in OutputTensor")
                itemsize = info[2]
                tail_dims = list(ref.shape[1:]) if len(ref.shape) > 1 else []
                row_elems = 1
                for d in tail_dims:
                    row_elems *= int(d)
                row_bytes = row_elems * itemsize
                byte_offset = begin * row_bytes
                byte_length = n_toks * row_bytes
                slice_shape = [n_toks, *tail_dims] if ref.shape else [n_toks]
                tensor = await self._read_ref(
                    ref,
                    byte_offset=byte_offset,
                    byte_length=byte_length,
                    shape_override=slice_shape,
                    unlink_shm=False,
                )
            return (kind, name, begin, end, tensor)

        if not has_ref:
            return None
        tensor = await self._read_ref(out_tensor.ref, unlink_shm=unlink_shm)
        return (kind, name, begin, end, tensor)

    async def _read_ref(
        self,
        ref: ProtoMessage,
        *,
        byte_offset: int = 0,
        byte_length: int = 0,
        shape_override: list[int] | None = None,
        unlink_shm: bool = False,
    ) -> object:
        if self._blob_client is not None:
            return await self._blob_client.read_tensor_ref(
                ref,
                byte_offset=byte_offset,
                byte_length=byte_length,
                shape_override=shape_override,
                unlink_shm=unlink_shm,
            )
        loc_kind = ref.WhichOneof("location")
        temp_client = BlobClient(None)
        if loc_kind == "blob":
            raise EngineProtocolError("Cannot fetch TensorRef.blob without a BlobClient")
        return await temp_client.read_tensor_ref(
            ref,
            byte_offset=byte_offset,
            byte_length=byte_length,
            shape_override=shape_override,
            unlink_shm=unlink_shm,
        )
