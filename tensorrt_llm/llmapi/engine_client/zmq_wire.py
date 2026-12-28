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
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import fields, is_dataclass
from typing import cast

from google.protobuf.message import DecodeError

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.ipc import RawServeEngineFrame
from tensorrt_llm.executor.logprobs import Logprob, LogProbsResult
from tensorrt_llm.executor.request import (
    CancellingRequest,
    GenerationRequest,
    StandbyStreamEnd,
    StartProfileRequest,
    StopProfileRequest,
)
from tensorrt_llm.executor.utils import (
    AdmissionResponse,
    EngineDeadError,
    ErrorResponse,
    RequestRejectedError,
    ResponseWrapper,
)
from tensorrt_llm.executor.zmq_wire.codec import (
    DENSE_BIAS_SIZE_SUB_TAG,
    ZmqFinishReason,
    ZmqStepResponse,
    ZmqStepResult,
    capture_encode_rollback,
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
    encode_external_tensor_handle,
    is_external_tensor_handle,
    is_local_tensor_handle,
    release_external_tensor_handle,
    request_tensor_handles,
)
from tensorrt_llm.executor.zmq_wire.transport import (
    ENGINE_DEAD_SENTINEL_SUB_TAG,
    ChannelTag,
    FrameAuthError,
    FrameFormatError,
    StrictProtoWireError,
    pack_raw_frame,
    unpack_raw_frame,
)
from tensorrt_llm.executor.zmq_wire.worker_bridge import (
    ADMISSION_SUB_TAG,
    STANDBY_STREAM_END_SUB_TAG,
    STANDBY_STREAM_HEADER,
    STANDBY_STREAM_SUB_TAG,
    _bump_stat,
    encode_profile_control_payload,
    send_raw_proto,
)
from tensorrt_llm.logger import logger

from ..thinking_budget import ThinkingBudgetLogitsProcessor
from .thinking_budget import ThinkingBudget

__all__ = [
    "ChannelTag",
    "DisaggNotSupportedError",
    "FrameAuthError",
    "FrameFormatError",
    "ProxyThinkingBudget",
    "StrictProtoWireError",
    "cleanup_proxy_pending_shm",
    "clear_proxy_pending_shm_handle",
    "finalize_step_responses",
    "merge_raw_submit_frames",
    "pack_raw_frame",
    "proxy_decode_raw_frame",
    "proxy_send_request",
    "reset_proxy_wire_state",
    "unpack_raw_frame",
]

# Highest frame_seq each frontend lane (optionally scoped by proxy session_key) has consumed;
# reported back in every ClientMessage.
_PROXY_SEQ_LOCK = threading.Lock()
_PROXY_CONSUMED_SEQ: dict[int | tuple[object, int], int] = {}
# Outstanding request-side SHM locations keyed by (state_key, handle). Entries are added once a
# request carrying SHM tensors is sent and removed when any response for that handle arrives
# (proving the worker read the frame and unlinked its SHM), or unlinked on engine death / reset.
_PROXY_PENDING_SHM: dict[int | tuple[object, int], dict[int, list[pb.common_pb2.ShmLocation]]] = {}
# Deduplication keys (exc_type_name, code_field) for auto-mode pickle fallback warnings.
_AUTO_FALLBACK_LOGGED: set[tuple[str, str]] = set()


def _is_plain_aggregated_disagg(dp: object) -> bool:
    if dp is None:
        return True
    if getattr(dp, "request_type", None) not in (None, "aggregated", "context_and_generation"):
        return False
    if is_dataclass(dp):
        return all(getattr(dp, f.name) is None for f in fields(dp) if f.name != "request_type")
    return True


def _match_synthesized_stop(
    sp: object,
    prompt_token_ids: Sequence[int],
    generated_before_suffix: list[int],
    suffix: list[int],
    finish_cls: type,
    *,
    prefix_len: int = 0,
    available_tokens: int | None = None,
) -> tuple[list[int], object | None]:
    ignore_eos = bool(getattr(sp, "ignore_eos", False))
    end_id = None if ignore_eos else getattr(sp, "end_id", None)
    stop_words: list[list[int]] = []
    if not ignore_eos:
        if getattr(sp, "stop_token_ids", None):
            stop_words.extend([[int(t)] for t in sp.stop_token_ids])
        stop_word_ids = getattr(sp, "_stop_word_ids", None)
        if stop_word_ids:
            stop_words.extend([list(seq) for seq in stop_word_ids if seq])
    min_tokens = getattr(sp, "min_tokens", None) or 0
    max_stop_len = max((len(seq) for seq in stop_words), default=1)
    prompt_tail = list(prompt_token_ids[-(max_stop_len - 1) :]) if max_stop_len > 1 else []
    history = prompt_tail + list(generated_before_suffix)
    base_generated = prefix_len + len(generated_before_suffix)
    for idx, tok in enumerate(suffix):
        history.append(tok)
        allow_single_stop = (base_generated + idx) >= min_tokens
        if allow_single_stop and end_id is not None and tok == end_id:
            return suffix[: idx + 1], finish_cls.END_ID
        if available_tokens is not None and (idx + 1) >= available_tokens:
            return suffix[: idx + 1], finish_cls.LENGTH
        for stop_seq in stop_words:
            if len(stop_seq) == 1 and not allow_single_stop:
                continue
            if len(history) >= len(stop_seq) and history[-len(stop_seq) :] == stop_seq:
                return suffix[: idx + 1], finish_cls.STOP_WORDS
    return suffix, None


class ProxyThinkingBudget:
    """Continue the classic proxy's wire requests under a stable GenerationResult."""

    @staticmethod
    def validate_request(request: GenerationRequest) -> None:
        sp = request.sampling_params
        if sp.return_generation_logits:
            raise StrictProtoWireError(
                "thinking_token_budget does not support return_generation_logits"
            )
        if sp.return_routed_experts or sp.additional_model_outputs:
            raise StrictProtoWireError(
                "thinking_token_budget does not support token-aligned generation outputs"
            )
        dp = request.disaggregated_params
        if not _is_plain_aggregated_disagg(dp):
            req_type = getattr(dp, "request_type", None)
            if req_type == "context_only":
                reason = "the first sampled token is committed in the KV handoff"
            elif req_type not in (None, "aggregated", "context_and_generation"):
                reason = "a continuation cannot reuse the original KV handoff"
            else:
                reason = "a continuation cannot carry disaggregated handoff state"
            raise StrictProtoWireError(
                f"thinking_token_budget cannot continue a {req_type} disaggregated "
                f"request because {reason}"
            )
        if sp.use_beam_search or sp.beam_width_array:
            raise StrictProtoWireError("thinking_token_budget does not support beam search")
        if request.multimodal_params is not None or request.encoder_input_token_ids is not None:
            raise StrictProtoWireError("thinking_token_budget requires a text decoder-only request")
        if sp.params_imply_top_p_decay_active(sp.top_p_decay):
            raise StrictProtoWireError("thinking_token_budget cannot continue top_p_decay state")
        if sp.guided_decoding is not None:
            raise StrictProtoWireError("thinking_token_budget does not support guided_decoding")

    def __init__(
        self,
        request: GenerationRequest,
        processor: ThinkingBudgetLogitsProcessor,
        effective_max_tokens: int | None,
        sequence_index: int = 0,
    ) -> None:
        sp = request.sampling_params
        self.request = request
        self.sequence_index = sequence_index
        assert request.id is not None
        self.active_id = request.id
        self.budget = ThinkingBudget(processor, request.prompt_token_ids)
        self.aborted = False
        self.submitted = False
        self._generated: list[int] = []
        self._pending_tokens: list[int] = []
        self._pending_logprobs: list = []
        self._prefix_len = len(sp._decoder_output_token_prefix)
        self._user_max_tokens = (
            sp.max_tokens - self._prefix_len if sp.max_tokens is not None else None
        )
        self._max_tokens = effective_max_tokens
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
        assert step is not None
        if self.aborted:
            step.finish_reasons = [type(step.finish_reasons[0]).CANCELLED]
            step.is_final = step.is_request_done = True
        if step.is_final:
            return None
        self._phase_offset = len(self._generated)
        self._phase_cum_logprob = self._cum_logprob or 0.0
        self._phase_max_tokens = remaining
        request = copy(self.request)
        request.id = None
        request.prompt_token_ids = self.request.prompt_token_ids + self._generated
        sp = request.sampling_params = copy(self.request.sampling_params)
        sp.max_tokens = remaining
        if sp.min_tokens is not None:
            sp.min_tokens = max(0, sp.min_tokens - self._phase_offset - self._prefix_len)
        if sp.prompt_ignore_length is not None and sp.prompt_ignore_length > 0:
            sp.prompt_ignore_length = min(
                sp.prompt_ignore_length, len(self.request.prompt_token_ids)
            )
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
        if step is None or not step.finish_reasons or not step.output_token_ids:
            return response, False, None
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
            assert cutoff.result is not None
            cutoff.result.cached_tokens = self._cached_tokens
            return cutoff, False, self._continue(cutoff, remaining)

        if step.effective_max_tokens:
            self._phase_max_tokens = (
                step.effective_max_tokens
                if self._phase_max_tokens is None
                else min(self._phase_max_tokens, step.effective_max_tokens)
            )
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
        stop_finish = None
        if cutoff:
            if self._phase_max_tokens is not None:
                phase_limit = self._phase_offset + self._phase_max_tokens
                limit = (
                    phase_limit
                    if self._user_max_tokens is None
                    else min(self._user_max_tokens, phase_limit)
                )
            else:
                limit = self._max_tokens
            available: int | None = None
            if limit is not None:
                available = max(0, limit - len(self._generated) - keep)
                suffix = suffix[:available]
            suffix, stop_finish = _match_synthesized_stop(
                self.request.sampling_params,
                self.request.prompt_token_ids,
                self._generated + tokens[:keep],
                suffix,
                type(finish),
                prefix_len=self._prefix_len,
                available_tokens=available,
            )
            if available is not None:
                remaining = available - len(suffix)

        self._pending_tokens = [] if cutoff else tokens[keep:]
        self._pending_logprobs = [] if cutoff else logprobs[keep:]
        kept = tokens[:keep] + suffix
        self._generated.extend(kept)
        step.output_token_ids = [kept]
        if step.cum_log_probs and step.cum_log_probs[0] is not None:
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
        finished = stop_finish is not None or (remaining is not None and remaining <= 0)
        step.is_final = step.is_request_done = finished
        if stop_finish is not None:
            step.finish_reasons = [stop_finish]
        else:
            step.finish_reasons = [type(finish).LENGTH if finished else type(finish).NOT_FINISHED]
        if was_done:
            return response, False, self._continue(response, remaining)
        self._cutoff = (response, remaining)
        return None, True, None


def _seq_state_key(frontend_id: int, session_key: object = None) -> int | tuple[object, int]:
    return (session_key, frontend_id) if session_key is not None else frontend_id


def _pop_pending_shm_locked(
    frontend_id: int | None = None,
    *,
    session_key: object = None,
) -> list[pb.common_pb2.ShmLocation]:
    """Remove and return tracked request SHM locations matching the given scope."""
    stale_locs: list[pb.common_pb2.ShmLocation] = []
    if session_key is not None:
        if frontend_id is None:
            stale_keys = [
                k
                for k in _PROXY_PENDING_SHM
                if isinstance(k, tuple) and len(k) == 2 and k[0] is session_key
            ]
            for k in stale_keys:
                by_handle = _PROXY_PENDING_SHM.pop(k, None)
                if by_handle:
                    for locs in by_handle.values():
                        stale_locs.extend(locs)
        else:
            by_handle = _PROXY_PENDING_SHM.pop((session_key, frontend_id), None)
            if by_handle:
                for locs in by_handle.values():
                    stale_locs.extend(locs)
    elif frontend_id is None:
        for by_handle in _PROXY_PENDING_SHM.values():
            for locs in by_handle.values():
                stale_locs.extend(locs)
        _PROXY_PENDING_SHM.clear()
    else:
        by_handle = _PROXY_PENDING_SHM.pop(frontend_id, None)
        if by_handle:
            for locs in by_handle.values():
                stale_locs.extend(locs)
    return stale_locs


def _track_pending_shm(
    state_key: int | tuple[object, int],
    handle: int,
    shm_locs: Sequence[pb.common_pb2.ShmLocation],
) -> None:
    if not shm_locs:
        return
    # Store detached ShmLocation copies so the parent protobuf ClientMessage arena can be GC'd.
    detached_locs = [
        pb.common_pb2.ShmLocation(name=loc.name, offset=loc.offset, size=loc.size)
        for loc in shm_locs
    ]
    with _PROXY_SEQ_LOCK:
        _PROXY_PENDING_SHM.setdefault(state_key, {})[handle] = detached_locs


def _clear_pending_shm_handle(
    state_key: int | tuple[object, int],
    handle: int,
) -> None:
    with _PROXY_SEQ_LOCK:
        by_handle = _PROXY_PENDING_SHM.get(state_key)
        if by_handle is not None:
            by_handle.pop(handle, None)
            if not by_handle:
                _PROXY_PENDING_SHM.pop(state_key, None)


def clear_proxy_pending_shm_handle(
    frontend_id: int,
    handle: int,
    *,
    session_key: object = None,
) -> None:
    """Clear a tracked request-side SHM record without unlinking once any response arrives."""
    _clear_pending_shm_handle(_seq_state_key(frontend_id, session_key), int(handle))


def cleanup_proxy_pending_shm(
    frontend_id: int | None = None,
    *,
    session_key: object = None,
) -> int:
    """Unlink any outstanding request-side SHM segments tracked for a dead or closing session.

    Returns the number of SHM locations cleaned up. Already-unlinked segments are ignored safely.
    """
    with _PROXY_SEQ_LOCK:
        stale_locs = _pop_pending_shm_locked(frontend_id, session_key=session_key)
    if stale_locs:
        unlink_untracked_shm(stale_locs)
    return len(stale_locs)


def reset_proxy_wire_state(
    frontend_id: int | None = None,
    *,
    session_key: object = None,
    unlink_pending_shm: bool = True,
) -> None:
    """Reset per-session proxy frame sequence tracking and pending request SHM records.

    When ``unlink_pending_shm`` is True (default), also unlinks any outstanding request-side SHM
    segments tracked for this scope. Pass ``unlink_pending_shm=False`` when an attached frontend
    exits while the worker process stays alive so queued frames remain readable by the worker.
    """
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
            _AUTO_FALLBACK_LOGGED.clear()
        else:
            _PROXY_CONSUMED_SEQ.pop(frontend_id, None)
        stale_locs = _pop_pending_shm_locked(frontend_id, session_key=session_key)
    if unlink_pending_shm and stale_locs:
        unlink_untracked_shm(stale_locs)


def merge_raw_submit_frames(
    frames: Sequence[RawServeEngineFrame],
    hmac_key: bytes | None,
) -> bytes | None:
    """Merge consecutive CLIENT_MESSAGE SubmitBatch frames into one signed frame if eligible.

    Returns the merged raw frame bytes when all ``frames`` (len >= 2) are CLIENT_MESSAGE frames
    sharing the same ``sub_tag`` and carrying non-empty ``submit_batch`` payloads with distinct
    handles; returns None otherwise so the caller sends the frames individually in order.
    """
    if len(frames) < 2 or not hmac_key:
        return None
    merged_batch = pb.session_pb2.SubmitBatch()
    seen_handles: set[int] = set()
    common_sub_tag: int | None = None
    max_consumed_seq = 0
    for frame in frames:
        try:
            tag, sub_tag, payload = unpack_raw_frame(frame.data, hmac_key, verify_hmac=False)
        except (FrameFormatError, FrameAuthError, ValueError):
            return None
        if tag != ChannelTag.CLIENT_MESSAGE or sub_tag & DENSE_BIAS_SIZE_SUB_TAG:
            return None
        if common_sub_tag is None:
            common_sub_tag = sub_tag
        elif sub_tag != common_sub_tag:
            return None
        cmsg = pb.session_pb2.ClientMessage()
        try:
            cmsg.ParseFromString(payload)
        except DecodeError:
            return None
        if cmsg.WhichOneof("payload") != "submit_batch":
            return None
        sb = cmsg.submit_batch
        if not sb.requests:
            return None
        if sb.consumed_frame_seq > max_consumed_seq:
            max_consumed_seq = int(sb.consumed_frame_seq)
        for req in sb.requests:
            handle = int(req.handle)
            if handle in seen_handles:
                return None
            seen_handles.add(handle)
            merged_batch.requests.add().CopyFrom(req)
    merged_batch.consumed_frame_seq = max_consumed_seq
    merged_cmsg = pb.session_pb2.ClientMessage(submit_batch=merged_batch)
    return pack_raw_frame(
        ChannelTag.CLIENT_MESSAGE,
        common_sub_tag if common_sub_tag is not None else 0,
        merged_cmsg.SerializeToString(),
        hmac_key,
    )


def _auto_fallback_code_field(request: object, exc: BaseException) -> str:
    """Derive a bounded deduplication key from request type and wire traceback frame only."""
    req_name = type(request).__name__
    innermost_wire_fn = ""
    innermost_fn = ""
    tb = exc.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        fname = code.co_filename
        innermost_fn = code.co_name
        if "zmq_wire" in fname or "wire_codec" in fname:
            innermost_wire_fn = code.co_name
        tb = tb.tb_next
    fn_name = innermost_wire_fn or innermost_fn or "unknown"
    return f"{req_name}.{fn_name}"


def proxy_send_request(
    request_queue: object,
    request: object,
    *,
    mode: str,
    frontend_id: int = 0,
    request_sender: object = None,
    session_key: object = None,
    peer_protocol_minor: int | None = None,
    original_request: GenerationRequest | None = None,
    shm_token: str | None = None,
    pre_send_check: Callable[[], None] | None = None,
) -> bool:
    """Send ``request`` as a serve_engine.v1 frame.

    Returns True if the frame was sent and False if the caller must pickle the request instead,
    which happens only in ``auto`` mode; in ``strict`` mode such a request raises
    StrictProtoWireError.
    """
    if mode == "off":
        return False
    handles = []
    local_handles: list[object] = []
    unmaterializable_handles: list[object] = []
    if isinstance(request, GenerationRequest):
        if isinstance(request.multimodal_params, pb.request_pb2.MultimodalInput):
            unmaterializable_handles.extend(external_tensor_handles_in(request.multimodal_params))
        if request.disaggregated_params is not None:
            unmaterializable_handles.extend(
                h
                for h in (
                    *(
                        getattr(request.disaggregated_params, "multimodal_embedding_handles", None)
                        or ()
                    ),
                    getattr(request.disaggregated_params, "mrope_position_ids_handle", None),
                    getattr(request.disaggregated_params, "mrope_position_deltas_handle", None),
                )
                if h is not None
            )
        seen_handle_ids: set[int] = set()
        seen_local_keys: set[tuple[int, int]] = set()
        seen_export_indices: set[int] = set()

        def _local_key(handle_obj: object) -> tuple[int, int] | None:
            try:
                encoded = encode_external_tensor_handle(handle_obj, for_release=True)
            except (KeyError, TypeError, ValueError):
                return None
            if encoded.WhichOneof("transport") == "local":
                return (int(encoded.local.producer_pid), int(encoded.local.local_token))
            return None

        def _export_index(handle_obj: object) -> int | None:
            if isinstance(handle_obj, pb.common_pb2.ExternalTensorHandle) and handle_obj.HasField(
                "request_export_index"
            ):
                return int(handle_obj.request_export_index)
            return None

        for h in unmaterializable_handles:
            if is_local_tensor_handle(h):
                local_key = _local_key(h)
                if local_key is not None:
                    if local_key in seen_local_keys:
                        continue
                    seen_local_keys.add(local_key)
            else:
                export_index = _export_index(h)
                if export_index is not None:
                    if export_index in seen_export_indices:
                        continue
                    seen_export_indices.add(export_index)
            if id(h) not in seen_handle_ids:
                seen_handle_ids.add(id(h))
                handles.append(h)
        for h in request_tensor_handles(request):
            if is_local_tensor_handle(h):
                local_key = _local_key(h)
                if local_key is not None:
                    if local_key in seen_local_keys:
                        continue
                    seen_local_keys.add(local_key)
                elif id(h) in seen_handle_ids:
                    continue
                seen_handle_ids.add(id(h))
                local_handles.append(h)
            else:
                export_index = _export_index(h)
                if export_index is not None:
                    if export_index in seen_export_indices:
                        continue
                    seen_export_indices.add(export_index)
                if id(h) not in seen_handle_ids:
                    seen_handle_ids.add(id(h))
                    handles.append(h)
    export_lock = threading.Lock() if (handles or local_handles) else None

    def _release_exports(*, include_local: bool = True) -> None:
        if export_lock is not None:
            with export_lock:
                while handles:
                    handle = handles.pop()
                    if is_external_tensor_handle(handle):
                        release_external_tensor_handle(handle)
                if include_local:
                    while local_handles:
                        handle = local_handles.pop()
                        if is_external_tensor_handle(handle):
                            release_external_tensor_handle(handle)

    strict = mode == "strict"
    if any(is_local_tensor_handle(handle) for handle in unmaterializable_handles):
        if strict:
            _release_exports()
            raise StrictProtoWireError(
                "Process-local tensor handle cannot be submitted across processes"
            )
        _bump_stat("pickle_fallbacks")
        return False
    legacy_multimodal = peer_protocol_minor is not None and peer_protocol_minor < 3

    if isinstance(request, GenerationRequest):
        original_request = original_request if original_request is not None else request
        original_request._wire_generated_only = False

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

    state_key = _seq_state_key(frontend_id, session_key)
    with _PROXY_SEQ_LOCK:
        consumed_seq = _PROXY_CONSUMED_SEQ.get(state_key, 0)
    release_restored_on_abort: Callable[[], None] | None = None
    send_started = False
    try:
        if isinstance(request, GenerationRequest):
            if peer_protocol_minor is not None and peer_protocol_minor < 2:
                sp = request.sampling_params
                if (
                    sp.watermarking is not None
                    or sp._decoder_output_token_prefix
                    or request._prompt_tail_tokens > 0
                ):
                    if strict:
                        raise StrictProtoWireError(
                            f"Request {request.id} uses features that require protocol v1.2 "
                            f"(engine supports v1.{peer_protocol_minor})"
                        )
                    _bump_stat("pickle_fallbacks")
                    return False
            reason = unsupported_request_reason(request)
            if reason is not None:
                if strict:
                    raise DisaggNotSupportedError(
                        f"Strict serve_engine ZMQ mode cannot send request {request.id}: {reason}"
                    )
                _bump_stat("pickle_fallbacks")
                return False

            if legacy_multimodal and handles:
                from tensorrt_llm._torch.shared_tensor import _SharedTensorRebuildMethodRegistry

                if unmaterializable_handles or any(
                    not (
                        isinstance(h, Mapping)
                        and h.get("method_key") == _SharedTensorRebuildMethodRegistry.REBUILD_CPU
                    )
                    for h in handles
                ):
                    raise StrictProtoWireError(
                        f"Request {request.id} uses multimodal features that require protocol v1.3 "
                        f"(engine supports v1.{peer_protocol_minor})"
                    )
            dense_size = dense_embedding_bias_size(request.sampling_params)
            if (
                dense_size is not None
                and peer_protocol_minor is not None
                and peer_protocol_minor < 2
            ):
                raise StrictProtoWireError("Dense embedding_bias requires protocol v1.2")
            sub_tag = frontend_id if dense_size is None else DENSE_BIAS_SIZE_SUB_TAG | dense_size
            with wc.use_shm_token(shm_token), capture_encode_rollback() as rb_journal:
                cmsg = encode_generation_requests(
                    [request],
                    consumed_frame_seq=consumed_seq,
                    strict=strict,
                    legacy_multimodal=legacy_multimodal,
                )
            legacy_materialized_cpu = bool(legacy_multimodal and handles)
            if legacy_materialized_cpu and export_lock is not None:
                # Legacy v1.2 encoding already materialized CPU handles (with rollback registered
                # in rb_journal); drop them from handles so _release_exports cannot double-release.
                with export_lock:
                    handles.clear()
            shm_locs = shm_locations_in(cmsg)
            req_handle: int | None = None
            if shm_locs and cmsg.submit_batch.requests:
                req_handle = int(cmsg.submit_batch.requests[0].handle)
            has_rollback = bool(
                shm_locs
                or rb_journal.on_rollback
                or rb_journal.shm
                or rb_journal.blobs
                or rb_journal.cuda_ipc
            )
            cleaned = False
            restored_released = False
            cleanup_lock = threading.Lock()

            def _release_restored_legacy_handles() -> None:
                nonlocal restored_released
                if not legacy_materialized_cpu or restored_released:
                    return
                restored_released = True
                seen_restored: set[int] = set()
                for restored in request_tensor_handles(request):
                    if not is_local_tensor_handle(restored) and id(restored) not in seen_restored:
                        seen_restored.add(id(restored))
                        release_external_tensor_handle(restored)

            if legacy_materialized_cpu:
                release_restored_on_abort = _release_restored_legacy_handles

            def _cleanup_on_unsent(*, release_restored: bool = False) -> None:
                nonlocal cleaned
                with cleanup_lock:
                    if cleaned:
                        return
                    cleaned = True
                if req_handle is not None:
                    _clear_pending_shm_handle(state_key, req_handle)
                if shm_locs:
                    unlink_untracked_shm(shm_locs)
                try:
                    rb_journal.rollback()
                except StrictProtoWireError as exc:
                    if getattr(exc, "_unrecoverable_export", False):
                        _release_restored_legacy_handles()
                        if not release_restored:
                            raise
                        return
                    raise
                if release_restored:
                    _release_restored_legacy_handles()

            def _cleanup_on_drop() -> None:
                # Asynchronous drop happens after proxy_send_request already returned True,
                # so neither strict nor auto mode will fall back to pickle; reclaim restored
                # IPC handles while keeping rolled-back same-process REBUILD_LOCAL tokens intact.
                _cleanup_on_unsent(release_restored=True)
                _release_exports(include_local=False)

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
                    )
                ):
                    raise StrictProtoWireError(
                        f"Request {request.id} uses Whisper token suppression fields that require protocol v1.4 "
                        f"(engine supports v1.{peer_protocol_minor})"
                    )
                wire_request.accepts_external_tensor_results = not legacy_multimodal
                if pre_send_check is not None:
                    pre_send_check()
                if req_handle is not None:
                    # Register before sending so a fast worker response or concurrent on_drop
                    # cannot race ahead of tracking and leave a stale entry behind.
                    _track_pending_shm(state_key, req_handle, shm_locs)
                # The response can arrive as soon as the request is sent, and a
                # mixed batch can use pickle even for this protobuf submission.
                assert original_request is not None
                original_request._wire_generated_only = True
                tag = ChannelTag.CLIENT_MESSAGE
                payload = cmsg
                if request._standby_stream_id is not None:
                    tag = ChannelTag.CONTROL_REQUEST
                    payload = (
                        STANDBY_STREAM_HEADER.pack(request._standby_stream_id, sub_tag)
                        + cmsg.SerializeToString()
                    )
                    sub_tag = STANDBY_STREAM_SUB_TAG
                send_started = True
                sent = send_raw_proto(
                    request_queue,
                    tag,
                    sub_tag,
                    payload,
                    strict=strict,
                    request_sender=request_sender,
                    on_drop=_cleanup_on_drop
                    if (request_sender is not None and (has_rollback or handles))
                    else None,
                )
            finally:
                # The worker unlinks the SHM segments of a frame it reads; a frame that was not
                # sent (synchronously or because a closed request_sender dropped it) leaves them
                # and any captured encode rollback state (such as popped REBUILD_LOCAL handles)
                # to us. For queued frames that later fail on the sender thread, on_drop runs
                # _cleanup_on_unsent once. Successfully sent SHM handles remain tracked until any
                # response for the handle arrives, or until engine death / session reset.
                if sent == 0:
                    original_request._wire_generated_only = False
                    _cleanup_on_unsent(release_restored=strict)
            if sent == 0:
                if strict:
                    _release_exports(include_local=False)
                return _dropped_or_fallback()
            return True
        if isinstance(request, StandbyStreamEnd):
            return bool(
                send_raw_proto(
                    request_queue,
                    ChannelTag.CONTROL_REQUEST,
                    STANDBY_STREAM_END_SUB_TAG,
                    struct.pack("<Q", request.id),
                    strict=strict,
                    request_sender=request_sender,
                )
            )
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
    except StrictProtoWireError as exc:
        # Includes UnsupportedCallableError (a Python logits processor) and
        # DisaggNotSupportedError: fields the contract cannot carry. If a one-shot export
        # was already consumed before failing, pickle fallback is impossible even in auto mode.
        if strict or getattr(exc, "_unrecoverable_export", False):
            _release_exports()
            raise
        _bump_stat("pickle_fallbacks")
        return False
    except (
        AttributeError,
        KeyError,
        OSError,
        OverflowError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        if strict:
            _release_exports()
            if isinstance(exc, OSError):
                logger.error(
                    "Failed to encode %s over strict serve_engine ZMQ wire: %s",
                    type(request).__name__,
                    exc,
                )
                raise StrictProtoWireError(
                    f"Failed to encode {type(request).__name__} over strict serve_engine ZMQ wire "
                    "(shared memory or I/O error)"
                ) from exc
            raise StrictProtoWireError(
                f"Failed to encode {type(request).__name__} over strict serve_engine ZMQ wire: {exc}"
            ) from exc
        code_field = _auto_fallback_code_field(request, exc)
        warn_key = (type(exc).__name__, code_field)
        should_warn = False
        with _PROXY_SEQ_LOCK:
            if warn_key not in _AUTO_FALLBACK_LOGGED:
                _AUTO_FALLBACK_LOGGED.add(warn_key)
                should_warn = True
        if should_warn:
            logger.warning(
                "serve_engine.v1 auto mode falling back to pickle for %s (%s at %s): %s",
                type(request).__name__,
                type(exc).__name__,
                code_field,
                exc,
            )
        _bump_stat("pickle_fallbacks")
        return False
    except BaseException:
        if release_restored_on_abort is not None:
            release_restored_on_abort()
        _release_exports(include_local=not send_started)
        raise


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
    cum_log_probs: list[object] | None = [] if has_any_clp else None
    log_probs: list[object] | None = [] if has_any_lp else None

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

    merged_ctx_outputs: dict[str, object] | None = None
    merged_gen_outputs: dict[str, object] | None = None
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


def _is_not_finished_reason(fr: object) -> bool:
    """Return True when ``fr`` represents NOT_FINISHED (native binding enum or ZmqFinishReason)."""
    if fr == ZmqFinishReason.NOT_FINISHED:
        return True
    if getattr(fr, "name", None) == "NOT_FINISHED":
        return True
    return getattr(fr, "value", None) == int(ZmqFinishReason.NOT_FINISHED)


def _apply_empty_additional_outputs(
    sr: ZmqStepResponse, sp: object, gen_res: object = None
) -> None:
    """Preserve empty ``{}`` dicts when additional outputs were requested but no tensors arrived."""
    res = sr.result
    if res is None or sp is None:
        return
    req_add_model = bool(getattr(sp, "additional_model_outputs", None))
    req_add_ctx = req_add_model or bool(getattr(sp, "additional_context_outputs", None))
    req_add_gen = req_add_model or bool(getattr(sp, "additional_generation_outputs", None))
    need_ctx = req_add_ctx and res.additional_context_outputs is None
    need_gen = req_add_gen and res.additional_generation_outputs is None
    if not (need_ctx or need_gen):
        return
    existing_outputs = getattr(gen_res, "_outputs", None)
    if isinstance(existing_outputs, Sequence) and existing_outputs:
        if getattr(sp, "use_beam_search", False):
            target_outputs = existing_outputs
        else:
            seq_idx = int(getattr(res, "sequence_index", 0) or 0)
            target_outputs = (
                (existing_outputs[seq_idx],) if 0 <= seq_idx < len(existing_outputs) else ()
            )
        if need_ctx and any(
            getattr(out, "additional_context_outputs", None) is not None for out in target_outputs
        ):
            need_ctx = False
        if need_gen and any(
            getattr(out, "additional_generation_outputs", None) is not None
            for out in target_outputs
        ):
            need_gen = False
    if not (need_ctx or need_gen):
        return
    if not isinstance(res, ZmqStepResult):
        # _FastZmqStepResult stores cold fields as read-only class defaults; promote to
        # ZmqStepResult only when a request explicitly asked for additional outputs.
        res = ZmqStepResult(
            is_final=res.is_final,
            is_request_done=res.is_request_done,
            sequence_index=res.sequence_index,
            output_token_ids=res.output_token_ids,
            cum_log_probs=res.cum_log_probs,
            log_probs=res.log_probs,
            finish_reasons=res.finish_reasons,
            stop_index=res.stop_index,
            replace_from=res.replace_from,
            row_flags=res.row_flags,
            cached_tokens=res.cached_tokens,
            decoding_iter=res.decoding_iter,
            avg_decoded_tokens_per_iter=res.avg_decoded_tokens_per_iter,
        )
        sr.result = res
    if need_ctx:
        res.additional_context_outputs = {}
    if need_gen:
        res.additional_generation_outputs = {}


def proxy_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    *,
    frontend_id: int = 0,
    results_map: Mapping[int, object] | None = None,
    session_key: object = None,
    verify_hmac: bool = True,
    failed_handles_out: list[tuple[int, Exception]] | None = None,
    admissions_out: list[AdmissionResponse] | None = None,
) -> Sequence[ZmqStepResponse | ErrorResponse | ResponseWrapper] | None:
    """Decode one verified raw serve_engine.v1 ServerMessage ZMQ frame on the proxy.

    Return generation responses, or None on SHUTDOWN_SENTINEL. Admission control
    frames require an explicit admissions_out sink and return no generation rows.
    Pass ``verify_hmac=False`` only when the receiving ``ZeroMqQueue``
    already authenticated the frame. When ``failed_handles_out`` is supplied, per-row decode
    or post-processing failures are appended as ``(handle, exc)`` pairs instead of failing the
    entire frame.
    """
    tag, _sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key, verify_hmac=verify_hmac)
    if (
        admissions_out is not None
        and tag == ChannelTag.CONTROL_RESPONSE
        and _sub_tag == ADMISSION_SUB_TAG
    ):
        _bump_stat("control_frames_recv")
        if not payload or len(payload) % 8:
            raise FrameFormatError("Invalid admission acknowledgement length")
        admissions_out.extend(
            AdmissionResponse(cid) for (cid,) in struct.iter_unpack("<Q", payload)
        )
        return []
    _bump_stat("proto_frames_recv")
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        if _sub_tag == ENGINE_DEAD_SENTINEL_SUB_TAG:
            raw_reason = payload.decode("utf-8", errors="replace").strip()
            if raw_reason.startswith("unavailable:"):
                leader_dead = False
                reason = raw_reason[len("unavailable:") :].strip()
            elif raw_reason.startswith("leader_dead:"):
                leader_dead = True
                reason = raw_reason[len("leader_dead:") :].strip()
            else:
                return None
            err = EngineDeadError(RuntimeError(reason or "Supervised engine worker died"))
            err._leader_confirmed_dead = leader_dead  # type: ignore[attr-defined]
            raise err
        return None
    if tag != ChannelTag.SERVER_MESSAGE:
        raise StrictProtoWireError(f"Proxy expected SERVER_MESSAGE frame, got {tag!r}")

    row_errors: list[tuple[int, Exception]] = (
        failed_handles_out if failed_handles_out is not None else []
    )
    fseq, step_rsps, pre_finalized = decode_step_server_message_bytes(
        payload,
        results_map=results_map,
        unlink_shm=True,
        failed_handles_out=row_errors,
    )
    if fseq is None:
        return []
    state_key = _seq_state_key(frontend_id, session_key)
    with _PROXY_SEQ_LOCK:
        _PROXY_CONSUMED_SEQ[state_key] = fseq
        by_handle = _PROXY_PENDING_SHM.get(state_key)
        if by_handle:
            for sr in step_rsps:
                cid = getattr(sr, "client_id", None)
                if cid is not None:
                    by_handle.pop(int(cid), None)
            if not by_handle:
                _PROXY_PENDING_SHM.pop(state_key, None)
    if pre_finalized or not step_rsps:
        if step_rsps and results_map is not None:
            pre_out: list[ZmqStepResponse | ErrorResponse | ResponseWrapper] = []
            for sr in step_rsps:
                if sr.has_error() or sr.result is None:
                    pre_out.append(sr)
                    continue
                try:
                    gen_res = results_map.get(sr.client_id)
                    sp = getattr(gen_res, "sampling_params", None)
                    if sp is not None:
                        _apply_empty_additional_outputs(sr, sp, gen_res)
                    pre_out.append(sr)
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    OverflowError,
                    KeyError,
                    RuntimeError,
                ) as pre_exc:
                    row_errors.append((sr.client_id, pre_exc))
                    pre_out.append(
                        ErrorResponse(
                            sr.client_id,
                            "Failed to decode response payload",
                            sr.request_id,
                        )
                    )
            return pre_out
        return step_rsps

    # The native decoder leaves a frame with error rows to this path. Keyed by
    # message too, so a local decode failure of the same request stays one.
    rejected = {(sr.client_id, sr.error_msg) for sr in step_rsps if _is_rejection(sr)}
    out = finalize_step_responses(step_rsps, results_map=results_map, row_errors=row_errors)
    if not rejected:
        return out
    return [
        _rejection(rsp)
        if isinstance(rsp, ErrorResponse) and (rsp.client_id, rsp.error_msg) in rejected
        else rsp
        for rsp in out
    ]


def _is_rejection(rsp: ZmqStepResponse) -> bool:
    """Whether the worker refused the request, which it sends as INVALID_ARGUMENT."""
    return (
        rsp.has_error()
        and (rsp.error_info or {}).get("code") == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    )


def _rejection(rsp: ZmqStepResponse | ErrorResponse) -> ErrorResponse:
    """The refusal as a RequestRejectedError, as the pickled path delivers it.

    Only the ZeroMQ proxy rebuilds it: the gRPC proxy turns the error row into
    its own structured error.
    """
    return ErrorResponse(rsp.client_id, RequestRejectedError(str(rsp.error_msg)), rsp.request_id)


def finalize_step_responses(
    step_rsps: Sequence[ZmqStepResponse],
    *,
    results_map: Mapping[int, object] | None = None,
    row_errors: list[tuple[int, Exception]] | None = None,
    return_perf_metrics_default: bool = False,
    preserve_prompt_logprobs_start: bool = False,
    preserve_logprobs_dict_format: bool = False,
) -> list[ZmqStepResponse | ErrorResponse | ResponseWrapper]:
    """Post-process decoded step responses into objects consumed by ``GenerationResult``."""
    if row_errors is None:
        row_errors = []
    if not step_rsps:
        return []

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
            try:
                grouped[slot] = _coalesce_beam_group(rows_in_group)
            except (
                OSError,
                ValueError,
                TypeError,
                OverflowError,
                KeyError,
                RuntimeError,
            ) as coal_exc:
                row_errors.append((key, coal_exc))
                grouped[slot] = ZmqStepResponse(
                    client_id=key,
                    request_id=rows_in_group[0].request_id,
                    result=None,
                    error_msg="Failed to decode response payload",
                    frame_seq=rows_in_group[0].frame_seq,
                )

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
        try:
            res = sr.result
            lp_res = None
            perf_dict = None
            if res is not None:
                gen_res = None
                sp = None
                if results_map is not None:
                    gen_res = results_map.get(sr.client_id)
                    sp = getattr(gen_res, "sampling_params", None)
                # GenerationResult._handle_response sets self._done = response_result.is_final and
                # proxy.py pops self._results[cid] on res.result.is_final. Always reflect
                # whole-request completion (ROW_FLAG_REQUEST_DONE) in res.is_final so an
                # early-finishing sequence or beam does not prematurely finalize the request.
                res.is_final = bool(res.is_request_done)
                is_context_done = (
                    res.context_phase_params is not None
                    and bool(res.is_request_done)
                    and bool(res.finish_reasons)
                    and all(_is_not_finished_reason(fr) for fr in res.finish_reasons)
                )
                if is_context_done and sp is not None:
                    if getattr(sp, "logprobs", None) is None:
                        res.log_probs = None
                    if getattr(sp, "use_beam_search", False):
                        n_keep = int(getattr(sp, "n", 1) or 1)
                        best_of_val = getattr(sp, "best_of", None)
                        cap_beams = max(int(best_of_val), n_keep) if best_of_val else n_keep
                        if (
                            n_keep > 0
                            and len(res.output_token_ids) == 1
                            and len(res.output_token_ids[0]) > 1
                        ):
                            kept_toks = res.output_token_ids[0][:n_keep]
                            res.output_token_ids = [[tok] for tok in kept_toks]
                            if len(res.finish_reasons) == 1 and len(kept_toks) > 1:
                                res.finish_reasons = [res.finish_reasons[0]] * len(kept_toks)
                            if res.cum_log_probs is not None and len(res.cum_log_probs) < len(
                                kept_toks
                            ):
                                res.cum_log_probs = None
                            if res.log_probs is not None and len(res.log_probs) == 1:
                                if res.log_probs[0] is not None and len(res.log_probs[0]) >= len(
                                    kept_toks
                                ):
                                    res.log_probs = [
                                        [lp] for lp in res.log_probs[0][: len(kept_toks)]
                                    ]
                                elif len(kept_toks) > 1:
                                    res.log_probs = None
                        elif cap_beams > 0 and len(res.output_token_ids) > cap_beams:
                            res.output_token_ids = list(res.output_token_ids[:cap_beams])
                            if len(res.finish_reasons) > cap_beams:
                                res.finish_reasons = list(res.finish_reasons[:cap_beams])
                            if res.log_probs is not None and len(res.log_probs) > cap_beams:
                                res.log_probs = list(res.log_probs[:cap_beams])
                            if res.cum_log_probs is not None and len(res.cum_log_probs) > cap_beams:
                                res.cum_log_probs = list(res.cum_log_probs[:cap_beams])
                if sp is not None:
                    _apply_empty_additional_outputs(sr, sp, gen_res)
                    res = sr.result
                if sp is not None and res.log_probs is not None:
                    if getattr(sp, "logprobs_simple_format", False):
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
                    elif preserve_logprobs_dict_format:
                        res.log_probs = [
                            None
                            if seq_lps is None
                            else _expand_logprobs_to_dict(
                                seq_lps,
                                seq_toks[-len(seq_lps) :]
                                if seq_lps and len(seq_lps) < len(seq_toks)
                                else seq_toks,
                            )
                            for seq_lps, seq_toks in zip(res.log_probs, res.output_token_ids)
                        ]
                if isinstance(res.prompt_logprobs, dict) and "entries" in res.prompt_logprobs:
                    prompt_entries = list(res.prompt_logprobs["entries"])
                    prompt_ids = res.prompt_logprobs.get("ids")
                    if sp is not None and getattr(sp, "prompt_logprobs_simple_format", False):
                        prompt_entries = _collapse_logprobs_to_simple(prompt_entries, prompt_ids)
                    elif preserve_logprobs_dict_format:
                        prompt_entries = _expand_logprobs_to_dict(prompt_entries, prompt_ids)
                    if preserve_prompt_logprobs_start:
                        raw_start = res.prompt_logprobs.get("start", 0)
                        start_offset = (
                            int(raw_start)
                            if isinstance(raw_start, int)
                            and not isinstance(raw_start, bool)
                            and raw_start > 0
                            else 0
                        )
                        if start_offset > 0:
                            prompt_entries = [None] * start_offset + prompt_entries
                    lp_res = LogProbsResult(prompt=prompt_entries)
                base_s = 0.0
                if isinstance(res.request_perf_metrics, dict):
                    # Only the full result carries mutable timing data.
                    res = cast(ZmqStepResult, res)
                    timing_dict = res.request_perf_metrics
                    base_s = float(timing_dict.get("host_accept_ns", 0)) * 1e-9
                    want_perf = return_perf_metrics_default or (
                        bool(getattr(sp, "return_perf_metrics", False)) if sp is not None else True
                    )
                    if sp is not None and not want_perf:
                        # The client did not request RequestPerfMetrics; timing_dict was only
                        # emitted because worker-side time_breakdown/decoding_stats enabled perf
                        # collection (providing base_s to anchor time_breakdown_metrics).
                        res.request_perf_metrics = None
                    else:
                        # A synthetic timing anchor carrying only host_accept_ns (no timing fields)
                        # may be emitted solely for time_breakdown_metrics; avoid synthesizing a
                        # bogus RequestPerfMetrics when no actual timing fields are present.
                        has_explicit_milestone = any(
                            timing_dict.get(k) is not None
                            for k in (
                                "first_scheduled_us",
                                "first_token_us",
                                "last_token_us",
                                "kv_transfer_start_us",
                                "kv_transfer_end_us",
                                "kv_transfer_bytes",
                                "kv_transfer_local_bytes",
                                "kv_transfer_local_duration_s",
                            )
                        )
                        has_perf = (
                            bool(getattr(sp, "return_perf_metrics", False))
                            or return_perf_metrics_default
                            or has_explicit_milestone
                            or any(
                                timing_dict.get(k)
                                for k in (
                                    "kv_cache_hit_rate",
                                    "first_iter",
                                    "last_iter",
                                    "kv_blocks",
                                )
                            )
                        )
                        if has_perf or res.time_breakdown_metrics is None:
                            perf_dict = _timing_dict_to_event_metrics(timing_dict)
                            res.request_perf_metrics = _build_native_perf_metrics(timing_dict)
                        else:
                            res.request_perf_metrics = None
                if isinstance(res.time_breakdown_metrics, dict):
                    res = cast(ZmqStepResult, res)
                    res.time_breakdown_metrics = _build_native_time_breakdown(
                        res.time_breakdown_metrics, base_s=base_s
                    )
            if lp_res is not None or perf_dict:
                out.append(ResponseWrapper(sr, lp_res, perf_dict))
            else:
                out.append(sr)
        except (OSError, ValueError, TypeError, OverflowError, KeyError, RuntimeError) as post_exc:
            row_errors.append((sr.client_id, post_exc))
            out.append(
                ErrorResponse(sr.client_id, "Failed to decode response payload", sr.request_id)
            )
    return out


def _collapse_logprobs_to_simple(
    entries: Sequence[object], target_ids: Sequence[int] | None = None
) -> list[float | None]:
    """Collapse per-token {token_id: Logprob} dicts into flat list[float] for *_simple_format."""
    out: list[float | None] = []
    for idx, entry in enumerate(entries):
        if entry is None:
            out.append(None)
        elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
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


def _expand_logprobs_to_dict(
    entries: Sequence[object], target_ids: Sequence[int] | None = None
) -> list[object]:
    """Wrap bare float entries into ``{token_id: Logprob(logprob, rank=None)}`` when simple format is off."""
    out: list[object] = []
    for idx, entry in enumerate(entries):
        if (
            isinstance(entry, (int, float))
            and not isinstance(entry, bool)
            and target_ids is not None
            and idx < len(target_ids)
        ):
            out.append({int(target_ids[idx]): Logprob(logprob=float(entry), rank=None)})
        else:
            out.append(entry)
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


def _extract_milestone(timing: Mapping[str, object], key: str) -> tuple[int, bool]:
    """Return ``(delta_us, reached)`` using explicit presence (key absent or None = unreached)."""
    raw = timing.get(key)
    if raw is None:
        return 0, False
    return int(raw), True


def _timing_dict_to_event_metrics(
    timing: Mapping[str, object], *, is_final: bool = False
) -> dict[object, float | int]:
    """Convert decoded RequestTiming dict into native RequestEventTiming -> numeric metrics dict."""
    from tensorrt_llm.metrics.enums import RequestEventTiming

    del is_final
    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us, sched_reached = _extract_milestone(timing, "first_scheduled_us")
    ft_us, ft_reached = _extract_milestone(timing, "first_token_us")
    lt_us, lt_reached = _extract_milestone(timing, "last_token_us")
    out: dict[object, float | int] = {
        RequestEventTiming.ARRIVAL_TIME: base_s,
        RequestEventTiming.FIRST_SCHEDULED_TIME: _milestone_seconds(
            base_s, sched_us, reached=sched_reached
        ),
        RequestEventTiming.FIRST_TOKEN_TIME: _milestone_seconds(base_s, ft_us, reached=ft_reached),
        RequestEventTiming.LAST_TOKEN_TIME: _milestone_seconds(base_s, lt_us, reached=lt_reached),
    }
    if timing.get("kv_transfer_start_us") is not None:
        out[RequestEventTiming.KV_CACHE_TRANSFER_START] = (
            base_s + float(timing["kv_transfer_start_us"]) * 1e-6
        )
    if timing.get("kv_transfer_end_us") is not None:
        out[RequestEventTiming.KV_CACHE_TRANSFER_END] = (
            base_s + float(timing["kv_transfer_end_us"]) * 1e-6
        )
    if timing.get("kv_transfer_bytes") is not None:
        out[RequestEventTiming.KV_CACHE_SIZE] = float(timing["kv_transfer_bytes"])
    if timing.get("kv_transfer_local_bytes") is not None:
        out[RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE] = int(
            timing["kv_transfer_local_bytes"]
        )
    if timing.get("kv_transfer_local_duration_s") is not None:
        out[RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_DURATION] = float(
            timing["kv_transfer_local_duration_s"]
        )
    return out


def _build_native_perf_metrics(timing: Mapping[str, object], *, is_final: bool = False) -> object:
    """Convert decoded RequestTiming dict into bindings.executor.RequestPerfMetrics if available."""
    from tensorrt_llm.bindings import executor as tllm

    del is_final
    rpm = tllm.RequestPerfMetrics()
    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    sched_us, sched_reached = _extract_milestone(timing, "first_scheduled_us")
    ft_us, ft_reached = _extract_milestone(timing, "first_token_us")
    lt_us, lt_reached = _extract_milestone(timing, "last_token_us")
    first_iter = int(timing.get("first_iter", 0) or 0)
    last_iter = int(timing.get("last_iter", 0) or 0)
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
    if timing.get("kv_transfer_start_us") is not None:
        rpm.timing_metrics.kv_cache_transfer_start = datetime.timedelta(
            seconds=base_s + float(timing["kv_transfer_start_us"]) * 1e-6
        )
    if timing.get("kv_transfer_end_us") is not None:
        rpm.timing_metrics.kv_cache_transfer_end = datetime.timedelta(
            seconds=base_s + float(timing["kv_transfer_end_us"]) * 1e-6
        )
    if timing.get("kv_transfer_bytes") is not None:
        rpm.timing_metrics.kv_cache_size = int(timing["kv_transfer_bytes"])
    if timing.get("kv_transfer_local_bytes") is not None:
        rpm.timing_metrics.kv_cache_transfer_local_size = int(timing["kv_transfer_local_bytes"])
    if timing.get("kv_transfer_local_duration_s") is not None:
        rpm.timing_metrics.kv_cache_transfer_local_duration = float(
            timing["kv_transfer_local_duration_s"]
        )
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
