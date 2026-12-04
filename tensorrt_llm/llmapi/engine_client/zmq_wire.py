# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor proxy's side of trtllm.engine.v1 over the executor's ZeroMQ queues.

Controlled by ``TLLM_ENGINE_PROTO_MODE=off|auto|strict`` (default ``off``):
  - ``proxy_send_request`` encodes a GenerationRequest / CancellingRequest /
    Start- or StopProfileRequest into a signed ClientMessage frame instead of pickling it.
  - ``proxy_decode_raw_frame`` decodes a ServerMessage frame from the rank-0 worker into the
    responses ``GenerationResult`` consumes.

Disaggregated-serving requests are carried; a request whose disaggregated-serving state has no
serve_engine.v1 field takes the pickle path in ``auto`` mode and raises DisaggNotSupportedError
in ``strict`` mode.
"""

from __future__ import annotations

import datetime
import struct
import threading
from typing import Mapping, Optional, Sequence

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.logprobs import LogProbsResult
from tensorrt_llm.executor.request import (
    CancellingRequest,
    GenerationRequest,
    StartProfileRequest,
    StopProfileRequest,
)
from tensorrt_llm.executor.utils import ErrorResponse, ResponseWrapper
from tensorrt_llm.executor.zmq_wire.codec import (
    ZmqFinishReason,
    ZmqStepResponse,
    ZmqStepResult,
    capture_encode_rollback,
    decode_step_server_message_bytes,
    encode_cancel_batch,
    encode_generation_requests,
    shm_locations_in,
    unlink_untracked_shm,
)
from tensorrt_llm.executor.zmq_wire.disagg_codec import (
    DisaggNotSupportedError,
    unsupported_request_reason,
)
from tensorrt_llm.executor.zmq_wire.transport import (
    ChannelTag,
    StrictProtoWireError,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import (
    _bump_stat,
    encode_profile_control_payload,
    send_raw_proto,
)

# Highest frame_seq each frontend lane (optionally scoped by proxy session_key) has consumed;
# reported back in every ClientMessage.
_PROXY_SEQ_LOCK = threading.Lock()
_PROXY_CONSUMED_SEQ: dict[int | tuple[object, int], int] = {}


def _seq_state_key(frontend_id: int, session_key: object = None) -> int | tuple[object, int]:
    return (session_key, frontend_id) if session_key is not None else frontend_id


def reset_proxy_wire_state(
    frontend_id: int | None = None,
    *,
    session_key: object = None,
) -> None:
    """Reset per-session proxy consumed frame sequence tracking on proxy init/shutdown."""
    with _PROXY_SEQ_LOCK:
        if session_key is not None:
            if frontend_id is None:
                stale_keys = [
                    k
                    for k in _PROXY_CONSUMED_SEQ
                    if isinstance(k, tuple) and len(k) == 2 and k[0] is session_key
                ]
                for k in stale_keys:
                    _PROXY_CONSUMED_SEQ.pop(k, None)
            else:
                _PROXY_CONSUMED_SEQ.pop((session_key, frontend_id), None)
        elif frontend_id is None:
            _PROXY_CONSUMED_SEQ.clear()
        else:
            _PROXY_CONSUMED_SEQ.pop(frontend_id, None)


def proxy_send_request(
    request_queue: object,
    request: object,
    *,
    mode: str,
    frontend_id: int = 0,
    request_sender: object = None,
    session_key: object = None,
) -> bool:
    """Send ``request`` as a serve_engine.v1 frame.

    Returns True if the frame was sent and False if the caller must pickle the request instead,
    which happens only in ``auto`` mode; in ``strict`` mode such a request raises
    StrictProtoWireError.
    """
    if mode == "off":
        return False
    strict = mode == "strict"

    if isinstance(request, GenerationRequest):
        reason = unsupported_request_reason(request)
        if reason is not None:
            if strict:
                raise DisaggNotSupportedError(
                    f"Strict serve_engine ZMQ mode cannot send request {request.id}: {reason}"
                )
            _bump_stat("pickle_fallbacks")
            return False

    zmq_q = getattr(request_queue, "queue", request_queue)
    has_hmac_key = bool(getattr(zmq_q, "hmac_key", None))
    if not strict and not has_hmac_key:
        _bump_stat("pickle_fallbacks")
        return False

    def _dropped_or_fallback() -> bool:
        # send_raw_proto returns 0 either because the queue has no HMAC key in auto mode
        # (genuine pickle fallback) or because a closed request_sender rejected the frame
        # during shutdown (not a pickle fallback).
        if not (request_sender is not None and has_hmac_key):
            _bump_stat("pickle_fallbacks")
        return False

    with _PROXY_SEQ_LOCK:
        consumed_seq = _PROXY_CONSUMED_SEQ.get(_seq_state_key(frontend_id, session_key), 0)
    try:
        if isinstance(request, GenerationRequest):
            with capture_encode_rollback() as rb_journal:
                cmsg = encode_generation_requests(
                    [request], consumed_frame_seq=consumed_seq, strict=strict
                )
            shm_locs = shm_locations_in(cmsg)
            has_rollback = bool(
                shm_locs
                or rb_journal.on_rollback
                or rb_journal.shm
                or rb_journal.blobs
                or rb_journal.cuda_ipc
            )
            cleaned = False

            def _cleanup_on_unsent() -> None:
                nonlocal cleaned
                if cleaned:
                    return
                cleaned = True
                if shm_locs:
                    unlink_untracked_shm(shm_locs)
                rb_journal.rollback()

            sent = 0
            try:
                sent = send_raw_proto(
                    request_queue,
                    ChannelTag.CLIENT_MESSAGE,
                    frontend_id,
                    cmsg,
                    strict=strict,
                    request_sender=request_sender,
                    on_drop=_cleanup_on_unsent
                    if (request_sender is not None and has_rollback)
                    else None,
                )
            finally:
                # The worker unlinks the SHM segments of a frame it reads; a frame that was not
                # sent (synchronously or because a closed request_sender dropped it) leaves them
                # and any captured encode rollback state (such as popped REBUILD_LOCAL handles)
                # to us. For queued frames that later fail on the sender thread, on_drop runs
                # _cleanup_on_unsent once. A frame sent over the socket but never read because the
                # worker exits first still leaves SHM segments in /dev/shm.
                if sent == 0:
                    _cleanup_on_unsent()
            if sent == 0:
                return _dropped_or_fallback()
            return True
        if isinstance(request, CancellingRequest):
            cmsg = encode_cancel_batch(
                [int(request.id)],
                reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                consumed_frame_seq=consumed_seq,
            )
            sent = send_raw_proto(
                request_queue,
                ChannelTag.CLIENT_MESSAGE,
                frontend_id,
                cmsg,
                strict=strict,
                request_sender=request_sender,
            )
            if sent == 0:
                return _dropped_or_fallback()
            return True
        if isinstance(request, (StartProfileRequest, StopProfileRequest)):
            sub_tag, ctrl_payload = encode_profile_control_payload(request)
            sent = send_raw_proto(
                request_queue,
                ChannelTag.CONTROL_REQUEST,
                sub_tag,
                ctrl_payload,
                strict=strict,
                request_sender=request_sender,
            )
            if sent == 0:
                return _dropped_or_fallback()
            return True
        if strict:
            raise StrictProtoWireError(
                f"Strict serve_engine ZMQ mode does not allow legacy pickled request {type(request).__name__}"
            )
        _bump_stat("pickle_fallbacks")
        return False
    except StrictProtoWireError:
        # Includes UnsupportedCallableError (a Python logits processor) and
        # DisaggNotSupportedError: fields the contract cannot carry.
        if strict:
            raise
        _bump_stat("pickle_fallbacks")
        return False
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError, struct.error) as exc:
        if strict:
            raise StrictProtoWireError(
                f"Failed to encode {type(request).__name__} over strict serve_engine ZMQ wire: {exc}"
            ) from exc
        _bump_stat("pickle_fallbacks")
        return False


# Optional scalar/object RowExtra-derived fields on ZmqStepResult merged by taking the first
# non-None value across sorted beam rows when coalescing a multi-beam group.
_BEAM_MERGE_FIRST_NON_NONE_FIELDS: tuple[str, ...] = (
    "context_phase_params",
    "signed_handoff",
    "context_logits",
    "generation_logits",
    "encoder_output",
    "routed_experts",
    "request_perf_metrics",
    "time_breakdown_metrics",
    "ctx_usage",
    "usage",
    "remote_tail_start",
    "first_gen_log_probs",
    "first_gen_logits",
    "mm_embedding_handles",
    "mrope_position_ids",
    "mrope_position_deltas",
    "mrope_position_ids_handle",
    "mrope_position_deltas_handle",
    "prompt_logprobs",
    "expanded_prompt_tokens",
    "prompt_len",
    "effective_max_tokens",
    "avg_decoded_tokens_per_iter",
    "per_pos_drafted",
    "per_pos_accepted",
    "spec_dec_totals",
)


def _coalesce_beam_group(rows: Sequence[ZmqStepResponse]) -> ZmqStepResponse:
    """Coalesce a multi-beam group sorted by sequence_index and merge RowExtra metadata."""
    ordered = sorted(
        rows,
        key=lambda r: r.result.sequence_index if r.result is not None else 0,
    )
    anchor_rsp = ordered[0]
    anchor_res = anchor_rsp.result
    if anchor_res is None:
        return anchor_rsp

    output_token_ids: list[list[int]] = []
    finish_reasons: list[object] = []
    has_any_clp = any(r.result is not None and r.result.cum_log_probs is not None for r in ordered)
    has_any_lp = any(r.result is not None and r.result.log_probs is not None for r in ordered)
    cum_log_probs: Optional[list[object]] = [] if has_any_clp else None
    log_probs: Optional[list[object]] = [] if has_any_lp else None

    is_request_done = False
    max_tokens_clamped = False
    cached_tokens = 0
    decoding_iter = 0
    ctx_computed_tokens = 0
    ctx_num_chunks = 0
    ctx_first_begin = -1
    row_flags = 0
    stop_index = wc.NO_STOP_INDEX
    replace_from = wc.NO_REPLACE_FROM
    cancel_reason = 0

    merged_ctx_outputs: Optional[dict[str, object]] = None
    merged_gen_outputs: Optional[dict[str, object]] = None
    streaming_tensor_ranges: list[tuple[int, str, tuple[int, int], object]] = []
    scalar_values: dict[str, object] = {}

    for sr in ordered:
        res = sr.result
        if res is None:
            continue
        n_beams = len(res.output_token_ids)
        output_token_ids.extend(res.output_token_ids)
        finish_reasons.extend(res.finish_reasons)
        if cum_log_probs is not None:
            if res.cum_log_probs is not None:
                cum_log_probs.extend(res.cum_log_probs)
            else:
                cum_log_probs.extend([None] * n_beams)
        if log_probs is not None:
            if res.log_probs is not None:
                log_probs.extend(res.log_probs)
            else:
                log_probs.extend([None] * n_beams)

        is_request_done = is_request_done or bool(res.is_request_done)
        max_tokens_clamped = max_tokens_clamped or bool(res.max_tokens_clamped)
        if res.cached_tokens > cached_tokens:
            cached_tokens = res.cached_tokens
        if res.decoding_iter > decoding_iter:
            decoding_iter = res.decoding_iter
        if res.ctx_computed_tokens > ctx_computed_tokens:
            ctx_computed_tokens = res.ctx_computed_tokens
        if res.ctx_num_chunks > ctx_num_chunks:
            ctx_num_chunks = res.ctx_num_chunks
        if ctx_first_begin < 0 and res.ctx_first_begin >= 0:
            ctx_first_begin = res.ctx_first_begin
        row_flags |= res.row_flags
        if stop_index == wc.NO_STOP_INDEX and res.stop_index != wc.NO_STOP_INDEX:
            stop_index = res.stop_index
        if replace_from == wc.NO_REPLACE_FROM and res.replace_from != wc.NO_REPLACE_FROM:
            replace_from = res.replace_from
        if cancel_reason == 0 and res.cancel_reason:
            cancel_reason = res.cancel_reason

        for field_name in _BEAM_MERGE_FIRST_NON_NONE_FIELDS:
            if field_name not in scalar_values:
                val = getattr(res, field_name, None)
                if val is not None:
                    scalar_values[field_name] = val

        if res.additional_context_outputs is not None:
            if merged_ctx_outputs is None:
                merged_ctx_outputs = {}
            for k, v in res.additional_context_outputs.items():
                if k not in merged_ctx_outputs or merged_ctx_outputs[k] is None:
                    merged_ctx_outputs[k] = v

        if res.additional_generation_outputs is not None:
            if merged_gen_outputs is None:
                merged_gen_outputs = {}
            for k, v in res.additional_generation_outputs.items():
                if k not in merged_gen_outputs or merged_gen_outputs[k] is None:
                    merged_gen_outputs[k] = v

        if res.streaming_tensor_ranges:
            streaming_tensor_ranges.extend(res.streaming_tensor_ranges)

    combined = ZmqStepResult(
        is_final=bool(is_request_done),
        is_request_done=is_request_done,
        sequence_index=anchor_res.sequence_index,
        output_token_ids=output_token_ids,
        cum_log_probs=cum_log_probs,
        log_probs=log_probs,
        finish_reasons=finish_reasons,
        stop_index=stop_index,
        replace_from=replace_from,
        row_flags=row_flags,
        additional_context_outputs=merged_ctx_outputs,
        additional_generation_outputs=merged_gen_outputs,
        cached_tokens=cached_tokens,
        ctx_computed_tokens=ctx_computed_tokens,
        ctx_first_begin=ctx_first_begin,
        ctx_num_chunks=ctx_num_chunks,
        decoding_iter=decoding_iter,
        max_tokens_clamped=max_tokens_clamped,
        cancel_reason=cancel_reason,
        streaming_tensor_ranges=streaming_tensor_ranges,
    )
    for field_name, val in scalar_values.items():
        setattr(combined, field_name, val)

    req_id = anchor_rsp.request_id
    if req_id == anchor_rsp.client_id:
        for sr in ordered:
            if sr.request_id != sr.client_id:
                req_id = sr.request_id
                break

    return ZmqStepResponse(
        client_id=anchor_rsp.client_id,
        request_id=req_id,
        result=combined,
        frame_seq=anchor_rsp.frame_seq,
    )


def proxy_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    *,
    frontend_id: int = 0,
    results_map: Mapping[int, object] | None = None,
    session_key: object = None,
    verify_hmac: bool = True,
) -> Optional[Sequence[ZmqStepResponse | ErrorResponse | ResponseWrapper]]:
    """Decode one verified raw serve_engine.v1 ServerMessage ZMQ frame on the proxy.

    Returns a sequence of ZmqStepResponse / ErrorResponse / ResponseWrapper, or None on
    SHUTDOWN_SENTINEL. Pass ``verify_hmac=False`` only when the receiving ``ZeroMqQueue``
    already authenticated the frame.
    """
    tag, _sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key, verify_hmac=verify_hmac)
    _bump_stat("proto_frames_recv")
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        return None
    if tag != ChannelTag.SERVER_MESSAGE:
        raise StrictProtoWireError(f"Proxy expected SERVER_MESSAGE frame, got {tag!r}")

    fseq, step_rsps, pre_finalized = decode_step_server_message_bytes(
        payload,
        results_map=results_map,
        unlink_shm=True,
    )
    if fseq is None:
        return []
    with _PROXY_SEQ_LOCK:
        _PROXY_CONSUMED_SEQ[_seq_state_key(frontend_id, session_key)] = fseq
    if pre_finalized:
        return step_rsps

    # Coalesce multi-beam rows belonging to the same request into one multi-beam
    # ZmqStepResponse ONLY when beam search is active for that request. Non-beam
    # n > 1 / best_of > 1 rows carry independent sequences indexed by sequence_index
    # and MUST remain separate ZmqStepResponse objects so GenerationResult._handle_sequence
    # updates each sequence independently and never smears is_final across sequences.
    def _is_beam_row(cid: int, res_obj: object) -> bool:
        if results_map is not None:
            gen_res = results_map.get(cid)
            sp = getattr(gen_res, "sampling_params", None)
            if sp is not None:
                return bool(getattr(sp, "use_beam_search", False))
        # Fallback when results_map is not supplied (unit tests / offline decode):
        # beam rows carry replace_from != NO_REPLACE_FROM.
        return (
            res_obj is not None
            and getattr(res_obj, "replace_from", wc.NO_REPLACE_FROM) != wc.NO_REPLACE_FROM
        )

    grouped: list[ZmqStepResponse] = []
    beam_groups: dict[int, list[ZmqStepResponse]] = {}
    beam_group_slots: dict[int, int] = {}
    beam_group_seen_seqs: dict[int, set[int]] = {}

    def _finalize_group(key: int) -> None:
        rows_in_group = beam_groups.pop(key, None)
        slot = beam_group_slots.pop(key, None)
        beam_group_seen_seqs.pop(key, None)
        if rows_in_group is not None and slot is not None and len(rows_in_group) > 1:
            grouped[slot] = _coalesce_beam_group(rows_in_group)

    for sr in step_rsps:
        if sr.has_error():
            _finalize_group(sr.client_id)
            grouped.append(sr)
            continue
        res = sr.result
        key = sr.client_id
        active_group = beam_groups.get(key)
        if (
            active_group is not None
            and active_group[0].result is not None
            and res is not None
            and res.sequence_index not in beam_group_seen_seqs[key]
            and (_is_beam_row(key, res) or _is_beam_row(key, active_group[0].result))
        ):
            active_group.append(sr)
            beam_group_seen_seqs[key].add(res.sequence_index)
            continue
        _finalize_group(key)
        if res is not None and _is_beam_row(key, res):
            beam_groups[key] = [sr]
            beam_group_slots[key] = len(grouped)
            beam_group_seen_seqs[key] = {res.sequence_index}
        grouped.append(sr)

    for key in list(beam_groups):
        _finalize_group(key)

    out: list[ZmqStepResponse | ErrorResponse | ResponseWrapper] = []
    for sr in grouped:
        if sr.has_error():
            out.append(ErrorResponse(sr.client_id, sr.error_msg, sr.request_id))
            continue
        res = sr.result
        lp_res = None
        perf_dict = None
        if res is not None:
            sp = None
            if results_map is not None:
                gen_res = results_map.get(sr.client_id)
                sp = getattr(gen_res, "sampling_params", None)
            # Capture per-sequence finality before overwriting res.is_final with whole-request
            # completion so early-finishing n > 1 sequences still resolve zero-delta final timing.
            seq_final = bool((res.row_flags & wc.ROW_FLAG_SEQ_FINAL) != 0 or res.is_final)
            # GenerationResult._handle_response sets self._done = response_result.is_final and
            # proxy.py pops self._results[cid] on res.result.is_final. Always reflect
            # whole-request completion (ROW_FLAG_REQUEST_DONE) in res.is_final so an
            # early-finishing sequence or beam does not prematurely finalize the request.
            res.is_final = bool(res.is_request_done)
            if (
                sp is not None
                and getattr(sp, "logprobs_simple_format", False)
                and res.log_probs is not None
            ):
                res.log_probs = [
                    None
                    if seq_lps is None
                    else _collapse_logprobs_to_simple(
                        seq_lps,
                        seq_toks[-len(seq_lps) :]
                        if seq_lps and len(seq_lps) < len(seq_toks)
                        else seq_toks,
                    )
                    for seq_lps, seq_toks in zip(res.log_probs, res.output_token_ids)
                ]
            if isinstance(res.prompt_logprobs, dict) and "entries" in res.prompt_logprobs:
                prompt_entries = res.prompt_logprobs["entries"]
                if sp is not None and getattr(sp, "prompt_logprobs_simple_format", False):
                    prompt_entries = _collapse_logprobs_to_simple(
                        prompt_entries, res.prompt_logprobs.get("ids")
                    )
                lp_res = LogProbsResult(prompt=prompt_entries)
            base_s = 0.0
            if isinstance(res.request_perf_metrics, dict):
                timing_dict = res.request_perf_metrics
                base_s = float(timing_dict.get("host_accept_ns", 0)) * 1e-9
                if sp is not None and not getattr(sp, "return_perf_metrics", False):
                    # The client did not request RequestPerfMetrics; timing_dict was only
                    # emitted because worker-side time_breakdown/decoding_stats enabled perf
                    # collection (providing base_s to anchor time_breakdown_metrics).
                    res.request_perf_metrics = None
                else:
                    # A synthetic timing anchor carrying only host_accept_ns (no timing fields)
                    # may be emitted solely for time_breakdown_metrics; avoid synthesizing a
                    # bogus RequestPerfMetrics when no actual timing fields are present.
                    has_perf = bool(getattr(sp, "return_perf_metrics", False)) or any(
                        timing_dict.get(k)
                        for k in (
                            "first_scheduled_us",
                            "first_token_us",
                            "last_token_us",
                            "kv_cache_hit_rate",
                            "first_iter",
                            "last_iter",
                            "kv_blocks",
                            "kv_transfer_start_us",
                            "kv_transfer_end_us",
                            "kv_transfer_bytes",
                        )
                    )
                    if has_perf or res.time_breakdown_metrics is None:
                        completed_with_output = _completed_with_output(res, seq_final=seq_final)
                        perf_dict = _timing_dict_to_event_metrics(
                            timing_dict, is_final=completed_with_output
                        )
                        res.request_perf_metrics = _build_native_perf_metrics(
                            timing_dict, is_final=completed_with_output
                        )
                    else:
                        res.request_perf_metrics = None
            if isinstance(res.time_breakdown_metrics, dict):
                res.time_breakdown_metrics = _build_native_time_breakdown(
                    res.time_breakdown_metrics, base_s=base_s
                )
        if lp_res is not None or perf_dict:
            out.append(ResponseWrapper(sr, lp_res, perf_dict))
        else:
            out.append(sr)
    return out


def _collapse_logprobs_to_simple(
    entries: Sequence[object], target_ids: Sequence[int] | None = None
) -> list[float]:
    """Collapse per-token {token_id: Logprob} dicts into flat list[float] for *_simple_format."""
    out: list[float] = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, (int, float)):
            out.append(float(entry))
        elif isinstance(entry, dict) and entry:
            lp_obj = None
            if target_ids is not None and idx < len(target_ids):
                lp_obj = entry.get(int(target_ids[idx]))
            if lp_obj is None:
                lp_obj = next(iter(entry.values()))
            out.append(float(getattr(lp_obj, "logprob", lp_obj)))
        else:
            out.append(float("nan"))
    return out


def _build_native_time_breakdown(
    tb: Mapping[str, object], *, base_s: float = 0.0
) -> dict[str, object]:
    """Convert decoded TimeBreakdown dict into native LlmResult.time_breakdown_metrics keys."""
    if "step_metrics" in tb or "ctx_chunk_metrics" in tb:
        return dict(tb)

    def _to_native_step(st: Mapping[str, object]) -> dict[str, object]:
        fwd_start_us = int(st.get("forward_start_us", 0))
        fwd_end_us = int(st.get("forward_end_us", 0))
        smp_start_us = int(st.get("sample_start_us", 0))
        smp_end_us = int(st.get("sample_end_us", 0))
        # Intermediate chunked-prefill chunks skip the sampler and record sample_*_time = None,
        # which proto encodes as 0 while forward_end_us > 0; avoid fabricating base_s for them.
        sampler_skipped = smp_start_us == 0 and smp_end_us == 0 and fwd_end_us > 0
        d: dict[str, object] = {
            "forward_start_time": base_s + float(fwd_start_us) * 1e-6,
            "forward_end_time": base_s + float(fwd_end_us) * 1e-6,
            "sample_start_time": None if sampler_skipped else base_s + float(smp_start_us) * 1e-6,
            "sample_end_time": None if sampler_skipped else base_s + float(smp_end_us) * 1e-6,
            "token_time": base_s + float(st.get("token_us", 0)) * 1e-6,
            "gpu_forward_time": float(st.get("gpu_forward_ms", 0.0)),
            "gpu_sample_time": float(st.get("gpu_sample_ms", 0.0)),
        }
        if "iter" in st:
            d["iter"] = int(st["iter"])
        return d

    out: dict[str, object] = {}
    steps = tb.get("steps")
    if steps:
        out["step_metrics"] = [_to_native_step(s) for s in steps]
    chunks = tb.get("ctx_chunks")
    if chunks:
        out["ctx_chunk_metrics"] = [_to_native_step(s) for s in chunks]
    if "ctx_gpu_forward_ms" in tb:
        out["ctx_gpu_forward_time"] = float(tb["ctx_gpu_forward_ms"])
    if "ctx_gpu_sample_ms" in tb:
        out["ctx_gpu_sample_time"] = float(tb["ctx_gpu_sample_ms"])
    return out


def _is_cancelled_finish(fr: object) -> bool:
    """Return True if ``fr`` represents a cancelled finish reason."""
    if isinstance(fr, int):
        return fr == int(ZmqFinishReason.CANCELLED)
    return getattr(fr, "name", None) == "CANCELLED"


def _completed_with_output(res: ZmqStepResult, *, seq_final: bool) -> bool:
    """Return True when a final sequence actually executed rather than cancelling with no output."""
    if not seq_final:
        return False
    all_cancelled = bool(res.finish_reasons) and all(
        _is_cancelled_finish(fr) for fr in res.finish_reasons
    )
    if all_cancelled:
        return False
    has_output_tokens = any(bool(seq) for seq in (res.output_token_ids or ()))
    has_execution_output = (
        has_output_tokens
        or int(getattr(res, "decoding_iter", 0) or 0) > 0
        or getattr(res, "context_phase_params", None) is not None
        or getattr(res, "signed_handoff", None) is not None
    )
    return has_execution_output


def _milestone_seconds(base_s: float, delta_us: int, *, reached: bool) -> float:
    """Reconstruct an absolute timestamp in seconds, returning 0.0 when unreached."""
    if not reached:
        return 0.0
    return base_s + float(delta_us) * 1e-6


def _timing_dict_to_event_metrics(
    timing: Mapping[str, object], *, is_final: bool = False
) -> dict[object, float]:
    """Convert decoded RequestTiming dict into native RequestEventTiming -> float seconds dict."""
    from tensorrt_llm.metrics.enums import RequestEventTiming

    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us = int(timing.get("first_scheduled_us", 0) or 0)
    ft_us = int(timing.get("first_token_us", 0) or 0)
    lt_us = int(timing.get("last_token_us", 0) or 0)
    first_iter = int(timing.get("first_iter", 0) or 0)
    last_iter = int(timing.get("last_iter", 0) or 0)
    # proto3 uint64 cannot distinguish delta==0 (immediate scheduling/first/last token) from
    # unset/unreached. Treat a zero delta as reached when a later milestone, iteration, or final
    # response confirms execution.
    lt_reached = lt_us > 0 or is_final
    ft_reached = ft_us > 0 or lt_reached or first_iter > 0
    sched_reached = sched_us > 0 or ft_reached or last_iter > 0
    out: dict[object, float] = {
        RequestEventTiming.ARRIVAL_TIME: base_s,
        RequestEventTiming.FIRST_SCHEDULED_TIME: _milestone_seconds(
            base_s, sched_us, reached=sched_reached
        ),
        RequestEventTiming.FIRST_TOKEN_TIME: _milestone_seconds(base_s, ft_us, reached=ft_reached),
        RequestEventTiming.LAST_TOKEN_TIME: _milestone_seconds(base_s, lt_us, reached=lt_reached),
    }
    if "kv_transfer_start_us" in timing:
        out[RequestEventTiming.KV_CACHE_TRANSFER_START] = (
            base_s + float(timing["kv_transfer_start_us"]) * 1e-6
        )
    if "kv_transfer_end_us" in timing:
        out[RequestEventTiming.KV_CACHE_TRANSFER_END] = (
            base_s + float(timing["kv_transfer_end_us"]) * 1e-6
        )
    if "kv_transfer_bytes" in timing:
        out[RequestEventTiming.KV_CACHE_SIZE] = float(timing["kv_transfer_bytes"])
    return out


def _build_native_perf_metrics(timing: Mapping[str, object], *, is_final: bool = False) -> object:
    """Convert decoded RequestTiming dict into bindings.executor.RequestPerfMetrics if available."""
    from tensorrt_llm.bindings import executor as tllm

    rpm = tllm.RequestPerfMetrics()
    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us = int(timing.get("first_scheduled_us", 0) or 0)
    ft_us = int(timing.get("first_token_us", 0) or 0)
    lt_us = int(timing.get("last_token_us", 0) or 0)
    first_iter = int(timing.get("first_iter", 0) or 0)
    last_iter = int(timing.get("last_iter", 0) or 0)
    lt_reached = lt_us > 0 or is_final
    ft_reached = ft_us > 0 or lt_reached or first_iter > 0
    sched_reached = sched_us > 0 or ft_reached or last_iter > 0
    rpm.timing_metrics.arrival_time = datetime.timedelta(seconds=base_s)
    rpm.timing_metrics.first_scheduled_time = datetime.timedelta(
        seconds=_milestone_seconds(base_s, sched_us, reached=sched_reached)
    )
    rpm.timing_metrics.first_token_time = datetime.timedelta(
        seconds=_milestone_seconds(base_s, ft_us, reached=ft_reached)
    )
    rpm.timing_metrics.last_token_time = datetime.timedelta(
        seconds=_milestone_seconds(base_s, lt_us, reached=lt_reached)
    )
    if "kv_transfer_start_us" in timing:
        rpm.timing_metrics.kv_cache_transfer_start = datetime.timedelta(
            seconds=base_s + float(timing["kv_transfer_start_us"]) * 1e-6
        )
    if "kv_transfer_end_us" in timing:
        rpm.timing_metrics.kv_cache_transfer_end = datetime.timedelta(
            seconds=base_s + float(timing["kv_transfer_end_us"]) * 1e-6
        )
    if "kv_transfer_bytes" in timing:
        rpm.timing_metrics.kv_cache_size = int(timing["kv_transfer_bytes"])
    rpm.first_iter = first_iter
    rpm.last_iter = last_iter if lt_reached else 0
    rpm.iter = last_iter
    kvb = timing.get("kv_blocks")
    if kvb:
        reused = int(kvb.get("reused", 0))
        missed = int(kvb.get("missed", 0))
        rpm.kv_cache_metrics.num_total_allocated_blocks = int(kvb.get("allocated", 0))
        rpm.kv_cache_metrics.num_new_allocated_blocks = int(kvb.get("new_blocks", 0))
        rpm.kv_cache_metrics.num_reused_blocks = reused
        rpm.kv_cache_metrics.num_missed_blocks = missed
        hit_rate = timing.get("kv_cache_hit_rate")
        if hit_rate is not None and float(hit_rate) != 0.0:
            rpm.kv_cache_metrics.kv_cache_hit_rate = float(hit_rate)
        elif reused + missed > 0:
            rpm.kv_cache_metrics.kv_cache_hit_rate = float(reused) / float(reused + missed)
    elif timing.get("kv_cache_hit_rate"):
        rpm.kv_cache_metrics.kv_cache_hit_rate = float(timing["kv_cache_hit_rate"])
    return rpm
