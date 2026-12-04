# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor proxy's side of trtllm.engine.v1 over the executor's ZeroMQ queues.

Controlled by ``TLLM_SERVE_ENGINE_ZMQ=auto|strict|off`` (default ``auto``):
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
from copy import copy
from typing import Mapping, Optional, Sequence

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.logprobs import Logprob, LogProbsResult
from tensorrt_llm.executor.request import (
    CancellingRequest,
    GenerationRequest,
    StartProfileRequest,
    StopProfileRequest,
)
from tensorrt_llm.executor.utils import ErrorResponse, ResponseWrapper
from tensorrt_llm.executor.zmq_wire.codec import (
    DENSE_BIAS_SIZE_SUB_TAG,
    ZmqStepResponse,
    decode_step_server_message_bytes,
    dense_embedding_bias_size,
    encode_cancel_batch,
    encode_generation_requests,
    external_tensor_handles_in,
    multimodal_requires_v1_3,
    shm_locations_in,
    unlink_untracked_shm,
)
from tensorrt_llm.executor.zmq_wire.disagg_codec import (
    DisaggNotSupportedError,
    unsupported_request_reason,
)
from tensorrt_llm.executor.zmq_wire.tensor_handles import (
    is_local_tensor_handle,
    release_external_tensor_handle,
    request_tensor_handles,
)
from tensorrt_llm.executor.zmq_wire.transport import (
    ChannelTag,
    StrictProtoWireError,
    UnsupportedCallableError,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import (
    _bump_stat,
    encode_profile_control_payload,
    send_raw_proto,
)
from tensorrt_llm.logger import logger

from ..thinking_budget import ThinkingBudgetLogitsProcessor
from .thinking_budget import ThinkingBudget

# Highest frame_seq each frontend lane has consumed; reported back in every ClientMessage.
_PROXY_SEQ_LOCK = threading.Lock()
_PROXY_CONSUMED_SEQ: dict[int, int] = {}
_CALLABLE_WARNING_LOCK = threading.Lock()
_callable_warning_emitted = False


class ProxyThinkingBudget:
    """Continue the classic proxy's wire requests under a stable GenerationResult."""

    @staticmethod
    def validate_request(request: GenerationRequest) -> None:
        sp = request.sampling_params
        dp = request.disaggregated_params
        if dp is not None and dp.request_type not in ("aggregated", "context_and_generation"):
            if dp.request_type == "context_only":
                reason = "the first sampled token is committed in the KV handoff"
            else:
                reason = "a continuation cannot reuse the original KV handoff"
            raise StrictProtoWireError(
                f"thinking_token_budget cannot continue a {dp.request_type} disaggregated "
                f"request because {reason}"
            )
        if sp.use_beam_search or sp.beam_width_array:
            raise StrictProtoWireError("thinking_token_budget does not support beam search")
        if request.multimodal_params is not None or request.encoder_input_token_ids is not None:
            raise StrictProtoWireError("thinking_token_budget requires a text decoder-only request")
        if sp.params_imply_top_p_decay_active(sp.top_p_decay):
            raise StrictProtoWireError("thinking_token_budget cannot continue top_p_decay state")

    def __init__(
        self,
        request: GenerationRequest,
        processor: ThinkingBudgetLogitsProcessor,
        sequence_index: int,
    ) -> None:
        sp = request.sampling_params
        self.request = request
        self.sequence_index = sequence_index
        self.budget = ThinkingBudget(processor, request.prompt_token_ids)
        self.aborted = False
        self.submitted = False
        self._generated: list[int] = []
        self._pending_tokens: list[int] = []
        self._pending_logprobs: list = []
        self._prefix_len = len(sp._decoder_output_token_prefix)
        self._max_tokens = sp.max_tokens
        self._phase_max_tokens: int | None = None
        self._phase_offset = 0
        self._phase_cum_logprob = 0.0
        self._cum_logprob: float | None = None
        self._cached_tokens = 0
        self._cutoff: tuple[ZmqStepResponse | ResponseWrapper, int | None] | None = None

    def _continue(
        self, response: ZmqStepResponse | ResponseWrapper, remaining: int | None
    ) -> GenerationRequest | None:
        step = response.result
        if self.aborted:
            step.finish_reasons = [type(step.finish_reasons[0]).CANCELLED]
            step.is_final = step.is_request_done = True
        if step.is_final:
            return None
        self._phase_offset = len(self._generated)
        self._phase_cum_logprob = self._cum_logprob or 0.0
        self._phase_max_tokens = None
        request = copy(self.request)
        request.id = None
        request.prompt_token_ids = self.request.prompt_token_ids + self._generated
        sp = request.sampling_params = copy(self.request.sampling_params)
        sp.max_tokens = remaining
        if sp.min_tokens is not None:
            sp.min_tokens = max(0, sp.min_tokens - self._phase_offset - self._prefix_len)
        sp._decoder_output_token_prefix = ()
        sp._begin_suppress_token_ids = ()
        if isinstance(sp.logits_processor, list):
            from ..._whisper_logits import _WhisperSuppressTokensLogitsProcessor

            callbacks = []
            for processor in sp.logits_processor:
                if type(processor) is _WhisperSuppressTokensLogitsProcessor:
                    if processor.suppress_token_ids:
                        callbacks.append(
                            _WhisperSuppressTokensLogitsProcessor(
                                suppress_token_ids=processor.suppress_token_ids,
                                begin_suppress_token_ids=(),
                            )
                        )
                else:
                    callbacks.append(processor)
            sp.logits_processor = callbacks or None
        sp.prompt_logprobs = None
        sp.prompt_logprobs_simple_format = False
        sp.return_context_logits = False
        return request

    def consume(
        self, response: ZmqStepResponse | ResponseWrapper | ErrorResponse
    ) -> tuple[
        ZmqStepResponse | ResponseWrapper | ErrorResponse | None, bool, GenerationRequest | None
    ]:
        """Return the client response, whether to cancel, and any ready continuation."""
        if isinstance(response, ErrorResponse) or response.has_error():
            return response, False, None
        step = response.result
        finish = step.finish_reasons[0]
        if not self._phase_offset and (step.cached_tokens or step.is_request_done):
            usage = step.usage
            self._cached_tokens = usage["cached_tokens"] if usage else step.cached_tokens
        step.cached_tokens = self._cached_tokens
        if self._cutoff is not None:
            if not step.is_request_done:
                return None, False, None
            cutoff, remaining = self._cutoff
            self._cutoff = None
            cutoff.result.cached_tokens = self._cached_tokens
            return cutoff, False, self._continue(cutoff, remaining)

        if step.effective_max_tokens:
            self._phase_max_tokens = step.effective_max_tokens
        new_tokens = step.output_token_ids[0]
        tokens = self._pending_tokens + new_tokens
        logprobs = self._pending_logprobs + (step.log_probs[0] if step.log_probs else [])
        suffix = []
        if self.aborted or finish.name in ("CANCELLED", "TIMED_OUT"):
            keep = len(tokens)
        else:
            keep, suffix = self.budget.advance(
                new_tokens,
                final=step.is_request_done,
                terminal=finish.name in ("END_ID", "STOP_WORDS", "LENGTH"),
            )

        cutoff = bool(suffix)
        remaining = None
        if cutoff:
            limit = self._max_tokens - self._prefix_len if self._max_tokens is not None else None
            if self._phase_max_tokens is not None:
                phase_limit = self._phase_offset + self._phase_max_tokens
                limit = phase_limit if limit is None else min(limit, phase_limit)
            if limit is not None:
                available = limit - len(self._generated) - keep
                suffix = suffix[: max(0, available)]
                remaining = available - len(suffix)

        self._pending_tokens = [] if cutoff else tokens[keep:]
        self._pending_logprobs = [] if cutoff else logprobs[keep:]
        kept = tokens[:keep] + suffix
        self._generated.extend(kept)
        step.output_token_ids = [kept]
        if step.cum_log_probs:
            cumulative = self._phase_cum_logprob + step.cum_log_probs[0]
            if cutoff and keep < len(tokens):
                if len(logprobs) == len(tokens):
                    cumulative -= sum(
                        lp if isinstance(lp, float) else lp[tok].logprob
                        for tok, lp in zip(tokens[keep:], logprobs[keep:])
                    )
                else:
                    cumulative = self._cum_logprob
            self._cum_logprob = cumulative
            step.cum_log_probs = [cumulative] if cumulative is not None else None
        if logprobs or self.request.sampling_params.logprobs is not None:
            simple = self.request.sampling_params.logprobs_simple_format
            step.log_probs = [
                logprobs[:keep]
                + [0.0 if simple else {tok: Logprob(logprob=0.0, rank=1)} for tok in suffix]
            ]
        if not cutoff:
            return response, False, None

        was_done = step.is_request_done
        finished = remaining is not None and remaining <= 0
        step.is_final = step.is_request_done = finished
        step.finish_reasons = [type(finish).LENGTH if finished else type(finish).NOT_FINISHED]
        if was_done:
            return response, False, self._continue(response, remaining)
        self._cutoff = (response, remaining)
        return None, True, None


def reset_proxy_wire_state(frontend_id: int | None = None) -> None:
    """Reset per-session proxy consumed frame sequence tracking on proxy init/shutdown."""
    with _PROXY_SEQ_LOCK:
        if frontend_id is None:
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
    peer_protocol_minor: int | None = None,
    original_request: GenerationRequest | None = None,
) -> bool:
    """Send ``request`` as a serve_engine.v1 frame.

    Returns True if the frame was sent and False if the caller must pickle the request instead,
    which happens only in ``auto`` mode; in ``strict`` mode such a request raises
    StrictProtoWireError.
    """
    global _callable_warning_emitted

    handles = []
    if isinstance(request, GenerationRequest):
        if isinstance(request.multimodal_params, pb.request_pb2.MultimodalInput):
            handles.extend(external_tensor_handles_in(request.multimodal_params))
        handles.extend(request_tensor_handles(request))
    if any(is_local_tensor_handle(handle) for handle in handles):
        for handle in handles:
            release_external_tensor_handle(handle)
        raise StrictProtoWireError(
            "Process-local tensor handle cannot be submitted across processes"
        )
    if mode == "off":
        return False
    strict = mode == "strict"
    legacy_multimodal = peer_protocol_minor is not None and peer_protocol_minor < 3

    transferred_exports = False
    try:
        if isinstance(request, GenerationRequest):
            original_request = original_request if original_request is not None else request
            original_request._wire_generated_only = False
            if peer_protocol_minor is not None and peer_protocol_minor < 2:
                sp = request.sampling_params
                if (
                    (sp.use_beam_search and (sp.best_of or 1) <= 1)
                    or sp.watermarking is not None
                    or sp._decoder_output_token_prefix
                    or request._prompt_tail_tokens > 0
                ):
                    raise StrictProtoWireError(
                        f"Request {request.id} uses features that require protocol v1.2 "
                        f"(engine supports v1.{peer_protocol_minor})"
                    )
            reason = unsupported_request_reason(request)
            if reason is not None:
                raise DisaggNotSupportedError(
                    f"Strict serve_engine ZMQ mode cannot send request {request.id}: {reason}"
                )

        with _PROXY_SEQ_LOCK:
            consumed_seq = _PROXY_CONSUMED_SEQ.get(frontend_id, 0)
        if isinstance(request, GenerationRequest):
            cmsg = encode_generation_requests(
                [request],
                consumed_frame_seq=consumed_seq,
                strict=strict,
                legacy_multimodal=legacy_multimodal,
            )
            sent = 0
            try:
                wire_request = cmsg.submit_batch.requests[0]
                if legacy_multimodal and multimodal_requires_v1_3(wire_request.mm):
                    raise StrictProtoWireError(
                        f"Request {request.id} uses multimodal features that require protocol v1.3 "
                        f"(engine supports v1.{peer_protocol_minor})"
                    )
                if (
                    peer_protocol_minor is not None
                    and peer_protocol_minor < 4
                    and (
                        wire_request.stop.begin_suppress_token_ids
                        or wire_request.stop.suppress_token_ids
                        or wire_request.logits_processors
                    )
                ):
                    raise StrictProtoWireError(
                        f"Request {request.id} uses token suppression or named "
                        f"logits processors, which require protocol v1.4 "
                        f"(engine supports v1.{peer_protocol_minor})"
                    )
                wire_request.accepts_external_tensor_results = not legacy_multimodal
                dense_size = dense_embedding_bias_size(request.sampling_params)
                sub_tag = (
                    frontend_id if dense_size is None else DENSE_BIAS_SIZE_SUB_TAG | dense_size
                )
                # The response can arrive as soon as the request is sent, and a
                # mixed batch can use pickle even for this protobuf submission.
                assert original_request is not None
                original_request._wire_generated_only = True
                sent = send_raw_proto(
                    request_queue,
                    ChannelTag.CLIENT_MESSAGE,
                    sub_tag,
                    cmsg,
                    strict=strict,
                    request_sender=request_sender,
                )
            finally:
                # The worker unlinks the SHM segments of a frame it reads; a frame that was not
                # sent leaves them to us. A frame dropped by a closed request sender, or one the
                # worker never reads because it exits first, still leaves them in /dev/shm.
                if sent == 0:
                    original_request._wire_generated_only = False
                    unlink_untracked_shm(shm_locations_in(cmsg))
            transferred_exports = True
            if sent == 0:
                _bump_stat("pickle_fallbacks")
                return False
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
                _bump_stat("pickle_fallbacks")
                return False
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
                _bump_stat("pickle_fallbacks")
                return False
            return True
        if strict:
            raise StrictProtoWireError(
                f"Strict serve_engine ZMQ mode does not allow legacy pickled request {type(request).__name__}"
            )
        _bump_stat("pickle_fallbacks")
        return False
    except StrictProtoWireError as exc:
        # Fields the contract cannot carry, including legacy Python callbacks.
        if strict:
            raise
        if isinstance(exc, UnsupportedCallableError):
            with _CALLABLE_WARNING_LOCK:
                if not _callable_warning_emitted:
                    logger.warning(
                        "Falling back to pickle for a per-request Python logits_processor or "
                        "apply_batched_logits_processor=True. Both are deprecated over ZeroMQ. "
                        "Use startup-registered named logits_processors instead."
                    )
                    _callable_warning_emitted = True
        transferred_exports = True  # The pickle fallback still owns the exports.
        _bump_stat("pickle_fallbacks")
        return False
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError, struct.error) as exc:
        if strict:
            raise StrictProtoWireError(
                f"Failed to encode {type(request).__name__} over strict serve_engine ZMQ wire: {exc}"
            ) from exc
        transferred_exports = True
        _bump_stat("pickle_fallbacks")
        return False
    finally:
        if not transferred_exports:
            for handle in handles:
                release_external_tensor_handle(handle)


def proxy_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    *,
    frontend_id: int = 0,
    results_map: Mapping[int, object] | None = None,
) -> Optional[Sequence[ZmqStepResponse | ErrorResponse | ResponseWrapper]]:
    """Decode one verified raw serve_engine.v1 ServerMessage ZMQ frame on the proxy.

    Returns a sequence of ZmqStepResponse / ErrorResponse / ResponseWrapper, or None on
    SHUTDOWN_SENTINEL.
    """
    tag, _sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key)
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
        _PROXY_CONSUMED_SEQ[frontend_id] = fseq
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
    beam_group_by_key: dict[int, ZmqStepResponse] = {}
    for sr in step_rsps:
        if sr.has_error():
            grouped.append(sr)
            continue
        res = sr.result
        key = sr.client_id
        prev = beam_group_by_key.get(key)
        if (
            prev is not None
            and prev.result is not None
            and res is not None
            and res.sequence_index != prev.result.sequence_index
            and (_is_beam_row(key, res) or _is_beam_row(key, prev.result))
        ):
            prev_res = prev.result
            prev_beams = len(prev_res.output_token_ids)
            add_beams = len(res.output_token_ids)
            prev_res.output_token_ids.extend(res.output_token_ids)
            prev_res.finish_reasons.extend(res.finish_reasons)
            if res.cum_log_probs is not None:
                if prev_res.cum_log_probs is None:
                    prev_res.cum_log_probs = [None] * prev_beams
                prev_res.cum_log_probs.extend(res.cum_log_probs)
            elif prev_res.cum_log_probs is not None:
                prev_res.cum_log_probs.extend([None] * add_beams)
            if res.log_probs is not None:
                if prev_res.log_probs is None:
                    prev_res.log_probs = [None] * prev_beams
                prev_res.log_probs.extend(res.log_probs)
            elif prev_res.log_probs is not None:
                prev_res.log_probs.extend([None] * add_beams)
            prev_res.is_request_done = prev_res.is_request_done or res.is_request_done
            prev_res.is_final = bool(prev_res.is_request_done)
            continue
        if _is_beam_row(key, res):
            beam_group_by_key[key] = sr
        grouped.append(sr)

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
                if has_perf:
                    perf_dict = _timing_dict_to_event_metrics(timing_dict)
                    res.request_perf_metrics = _build_native_perf_metrics(timing_dict)
                elif res.time_breakdown_metrics is not None or (
                    sp is not None and not getattr(sp, "return_perf_metrics", False)
                ):
                    res.request_perf_metrics = None
                else:
                    perf_dict = _timing_dict_to_event_metrics(timing_dict)
                    res.request_perf_metrics = _build_native_perf_metrics(timing_dict)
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


def _milestone_seconds(base_s: float, delta_us: int, *, reached: bool) -> float:
    """Reconstruct an absolute timestamp in seconds, returning 0.0 when unreached."""
    if not reached:
        return 0.0
    return base_s + float(delta_us) * 1e-6


def _timing_dict_to_event_metrics(timing: Mapping[str, object]) -> dict[object, float]:
    """Convert decoded RequestTiming dict into native RequestEventTiming -> float seconds dict."""
    from tensorrt_llm.metrics.enums import RequestEventTiming

    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us = int(timing.get("first_scheduled_us", 0) or 0)
    ft_us = int(timing.get("first_token_us", 0) or 0)
    lt_us = int(timing.get("last_token_us", 0) or 0)
    first_iter = int(timing.get("first_iter", 0) or 0)
    last_iter = int(timing.get("last_iter", 0) or 0)
    # proto3 uint64 cannot distinguish delta==0 (immediate scheduling) from unset/unreached.
    # Treat a zero delta as reached when a later milestone or iteration confirms execution.
    lt_reached = lt_us > 0
    ft_reached = ft_us > 0 or lt_reached
    sched_reached = sched_us > 0 or ft_reached or first_iter > 0 or last_iter > 0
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


def _build_native_perf_metrics(timing: Mapping[str, object]) -> object:
    """Convert decoded RequestTiming dict into bindings.executor.RequestPerfMetrics if available."""
    from tensorrt_llm.bindings import executor as tllm

    rpm = tllm.RequestPerfMetrics()
    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us = int(timing.get("first_scheduled_us", 0) or 0)
    ft_us = int(timing.get("first_token_us", 0) or 0)
    lt_us = int(timing.get("last_token_us", 0) or 0)
    first_iter = int(timing.get("first_iter", 0) or 0)
    last_iter = int(timing.get("last_iter", 0) or 0)
    lt_reached = lt_us > 0
    ft_reached = ft_us > 0 or lt_reached
    sched_reached = sched_us > 0 or ft_reached or first_iter > 0 or last_iter > 0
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
    rpm.first_iter = int(timing.get("first_iter", 0))
    rpm.last_iter = int(timing.get("last_iter", 0))
    rpm.iter = int(timing.get("last_iter", 0))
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
