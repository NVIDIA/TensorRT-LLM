# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rank-0 worker's side of trtllm.engine.v1 over the executor's ZeroMQ queues.

Controlled by ``TLLM_ENGINE_PROTO_MODE=off|auto|strict`` (default ``off``):
  - ``worker_decode_raw_frame`` turns an authenticated ClientMessage frame from a frontend into
    the GenerationRequest / CancellingRequest / Start- and StopProfileRequest objects that
    ``worker_main`` already handles.
  - ``worker_publish_responses`` encodes one batch of engine responses into a columnar
    ServerMessage frame per frontend lane instead of pickling them.
  - ``send_raw_proto`` / ``send_shutdown_sentinel`` sign and send frames; the frontend client
    (tensorrt_llm/llmapi/engine_client/zmq_wire.py) uses them too.

Disaggregated-serving requests and results are carried (disagg_codec.py); state with no
serve_engine.v1 field takes the pickle path in ``auto`` mode. In ``strict`` mode such a request
raises DisaggNotSupportedError in the client, and such a result fails only its own request.

Process-wide counters (``get_global_wire_stats``) are appended as one JSON line to
``TLLM_ENGINE_PROTO_STATS_PATH`` at exit when that variable is set.
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import datetime
import fcntl
import importlib
import json
import os
import re
import struct
import threading
import time
import types
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

from google.protobuf.message import DecodeError
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor.whisper_suppress import attach_whisper_suppress_tokens
from tensorrt_llm.executor.worker_capabilities import resolve_worker_vocab_size
from tensorrt_llm.logger import logger

from ..ipc import RawServeEngineFrame
from .codec import (
    DENSE_BIAS_SIZE_SUB_TAG,
    DecodedRequest,
    capture_untracked_shm,
    decode_cancel_batch,
    decode_request_proto,
    encode_step_responses_bytes,
    external_tensor_handles_in,
    shm_locations_in,
    unlink_untracked_shm,
    unsupported_result_tensor_reason,
)
from .disagg_codec import (
    DisaggNotSupportedError,
    schedule_style_to_proto,
    unsupported_result_reason,
)
from .tensor_handles import (
    VerifiedTensorHandle,
    is_external_tensor_handle,
    iter_verified_tensor_handles,
    release_external_tensor_handle,
)
from .transport import (
    ChannelTag,
    FrameFormatError,
    StrictProtoWireError,
    WireStats,
    get_zmq_wire_mode,
    pack_raw_frame,
    unpack_raw_frame,
)

_PROFILE_SUB_TAG_START = 1
_PROFILE_SUB_TAG_STOP = 2

STATS_PATH_ENV = "TLLM_ENGINE_PROTO_STATS_PATH"

_GLOBAL_LOCK = threading.Lock()
_GLOBAL_STATS = WireStats()
_WORKER_FRAME_SEQ: dict[int, int] = {}
_WORKER_ITER_COUNTER = 0
_NEXT_WORKER_STATE_KEY = 0
_WORKER_RESPONSE_SHM_TOKEN: Optional[str] = None

# Maximum inline frame size used when strict mode retries after a response SHM OSError.
_STRICT_INLINE_RETRY_MAX_BYTES = 128 * 1024 * 1024


@dataclasses.dataclass(slots=True)
class _ClientStreamState:
    """Per-request publishing metadata tracked on the rank-0 worker."""

    is_beam: bool = False
    is_streaming: bool = False
    prompt_len: int = 0
    effective_max_tokens: int = 0
    # The caller's own limit, counted like effective_max_tokens; 0 when it gave none.
    requested_max_tokens: int = 0
    max_tokens_emitted: bool = False
    emitted_tokens: dict[int, int] = dataclasses.field(default_factory=dict)
    prompt_embeds_identity: Optional[object] = None
    ctx_schedule_style: Optional[object] = None


def _extract_ctx_handoff_state(
    disagg_params: object,
    prompt_embeds: object,
) -> tuple[Optional[object], Optional[object]]:
    """Return ``(ctx_schedule_style, prompt_embeds_identity)`` for context-only requests."""
    if (
        disagg_params is None
        or str(getattr(disagg_params, "request_type", "") or "").lower() != "context_only"
    ):
        return None, None
    ctx_schedule_style = getattr(disagg_params, "schedule_style", None)
    try:
        is_generation_first = (
            schedule_style_to_proto(ctx_schedule_style)
            == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        )
    except (TypeError, ValueError, OverflowError):
        return ctx_schedule_style, None
    if prompt_embeds is None or is_generation_first:
        return ctx_schedule_style, None
    identity = (
        prompt_embeds.identity_only()
        if getattr(prompt_embeds, "embeds", None) is not None
        else prompt_embeds
    )
    return ctx_schedule_style, identity


_CLIENT_FIRST_GEN_TOKEN: dict[tuple[int, int], int] = {}
_CLIENT_PROMPT_LP_SENT: set[tuple[int, int, int]] = set()
_CLIENT_CTX_CHUNKS_SENT: dict[tuple[int, int], tuple[int, int, int]] = {}
_CLIENT_STREAM_STATE: dict[tuple[int, int], _ClientStreamState] = {}
_DUMP_REGISTERED = False
_SEND_DELIVERED = threading.local()

_RECOVERABLE_ENCODE_ERRORS = (
    ValueError,
    TypeError,
    DecodeError,
    DisaggNotSupportedError,
    StrictProtoWireError,
    OverflowError,
    struct.error,
    OSError,
)


@dataclasses.dataclass(frozen=True, slots=True)
class _PublishHelpers:
    release_undelivered_response: Callable[[object], None]
    llm_result_cls: type[object]
    base_worker_mod: types.ModuleType
    error_response_cls: Callable[[int, str, int], object]
    packed_responses_cls: type[object]
    response_wrapper_cls: Callable[[object, object, object], object]
    frontend_lane_index: Callable[[int, int], int]


# Lazy-cached hot-path helpers from base_worker / llm_request / utils (avoid repeated
# per-step local imports while preserving circular-import safety at module load time).
_PUBLISH_HELPERS: _PublishHelpers | None = None


def _get_publish_helpers() -> _PublishHelpers:
    global _PUBLISH_HELPERS
    if _PUBLISH_HELPERS is None:
        from tensorrt_llm._torch.pyexecutor.llm_request import (
            LlmResult,
            release_undelivered_response,
        )
        from tensorrt_llm.executor.utils import (
            ErrorResponse,
            PackedResponses,
            ResponseWrapper,
            frontend_lane_index,
        )

        base_worker_mod = importlib.import_module("tensorrt_llm.executor.base_worker")
        _PUBLISH_HELPERS = _PublishHelpers(
            release_undelivered_response=release_undelivered_response,
            llm_result_cls=LlmResult,
            base_worker_mod=base_worker_mod,
            error_response_cls=ErrorResponse,
            packed_responses_cls=PackedResponses,
            response_wrapper_cls=ResponseWrapper,
            frontend_lane_index=frontend_lane_index,
        )
    return _PUBLISH_HELPERS


def zmq_wire_strict() -> bool:
    """Return True when TLLM_ENGINE_PROTO_MODE is 'strict'."""
    return get_zmq_wire_mode() == "strict"


def get_global_wire_stats() -> dict[str, int]:
    with _GLOBAL_LOCK:
        return _GLOBAL_STATS.as_dict()


def reset_global_wire_stats() -> None:
    with _GLOBAL_LOCK:
        _GLOBAL_STATS.proto_frames_sent = 0
        _GLOBAL_STATS.proto_frames_recv = 0
        _GLOBAL_STATS.control_frames_sent = 0
        _GLOBAL_STATS.control_frames_recv = 0
        _GLOBAL_STATS.pickle_fallbacks = 0


_StatField = Literal[
    "proto_frames_sent",
    "proto_frames_recv",
    "control_frames_sent",
    "control_frames_recv",
    "pickle_fallbacks",
]


def _bump_stat(field: _StatField, delta: int = 1) -> None:
    global _DUMP_REGISTERED
    with _GLOBAL_LOCK:
        if field == "proto_frames_sent":
            _GLOBAL_STATS.proto_frames_sent += delta
        elif field == "proto_frames_recv":
            _GLOBAL_STATS.proto_frames_recv += delta
        elif field == "control_frames_sent":
            _GLOBAL_STATS.control_frames_sent += delta
        elif field == "control_frames_recv":
            _GLOBAL_STATS.control_frames_recv += delta
        elif field == "pickle_fallbacks":
            _GLOBAL_STATS.pickle_fallbacks += delta
        else:
            raise ValueError(f"Unknown wire stat field: {field!r}")
        if not _DUMP_REGISTERED:
            _DUMP_REGISTERED = True
            atexit.register(dump_wire_stats_if_configured)


def _worker_state_key(worker: object, *, create: bool = True) -> int:
    """Return a stable integer key shared by a worker and any weakref.proxy to it."""
    global _NEXT_WORKER_STATE_KEY
    key = getattr(worker, "_serve_engine_wire_state_key", None)
    if isinstance(key, int):
        return key
    if not create:
        return id(worker)
    with _GLOBAL_LOCK:
        key = getattr(worker, "_serve_engine_wire_state_key", None)
        if isinstance(key, int):
            return key
        _NEXT_WORKER_STATE_KEY += 1
        key = _NEXT_WORKER_STATE_KEY
        try:
            setattr(worker, "_serve_engine_wire_state_key", key)
        except (AttributeError, TypeError):
            return id(worker)
        return key


def _clear_client_prompt_lp_state_locked(worker_key: int, cid: int) -> None:
    _CLIENT_FIRST_GEN_TOKEN.pop((worker_key, cid), None)
    _CLIENT_CTX_CHUNKS_SENT.pop((worker_key, cid), None)
    _CLIENT_STREAM_STATE.pop((worker_key, cid), None)
    for key in [k for k in _CLIENT_PROMPT_LP_SENT if k[0] == worker_key and k[1] == cid]:
        _CLIENT_PROMPT_LP_SENT.discard(key)


def clear_client_wire_state(worker: object, cid: int) -> None:
    """Clear per-client wire metadata for ``worker`` (e.g. when retired via pickle fallback)."""
    worker_key = _worker_state_key(worker, create=False)
    if worker_key is None:
        return
    with _GLOBAL_LOCK:
        _clear_client_prompt_lp_state_locked(worker_key, int(cid))


# Sentinel returned by _lookup_worker_result when cid is absent from worker._results,
# distinguishing an untracked client ID from a tracked prefill-only entry stored as None.
_UNTRACKED = object()


def _lookup_worker_result(worker: object, cid: int) -> object:
    """Return ``worker._results[cid]`` under ``worker._results_lock``, or ``_UNTRACKED``."""
    worker_results = getattr(worker, "_results", None)
    if not isinstance(worker_results, Mapping):
        return _UNTRACKED
    results_lock = getattr(worker, "_results_lock", None)
    if isinstance(results_lock, contextlib.AbstractContextManager):
        with results_lock:
            return worker_results.get(cid, _UNTRACKED)
    return worker_results.get(cid, _UNTRACKED)


def _is_single_sequence_result(gen_res: object) -> bool:
    """Return True when a tracked result belongs to a single-sequence or beam-search request."""
    if gen_res is _UNTRACKED or gen_res is None:
        return False
    sp = getattr(gen_res, "sampling_params", None)
    if sp is None:
        return False
    return bool(getattr(sp, "use_beam_search", False)) or (
        int(getattr(sp, "n", 1) or 1) <= 1 and int(getattr(sp, "best_of", 1) or 1) <= 1
    )


def _is_single_sequence_request(worker: object, cid: int) -> bool:
    """Return True when ``cid`` is known to be a single-sequence or beam-search request."""
    return _is_single_sequence_result(_lookup_worker_result(worker, cid))


def _inspect_result_no_mutate(res: object) -> object:
    """Return a readable result view without mutating serialized ``LlmResult._result``."""
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
        get_result = getattr(res, "get_result", None)
        if callable(get_result):
            return get_result()
        res.deserialize()
    return res


def _read_ctx_chunk_stats_no_deserialize(res: object) -> tuple[int, int, int] | None:
    """Read non-default chunked-context prefill stats from ``res`` without deserializing ``_result``."""
    res_dict = getattr(res, "__dict__", None)
    use_dict = isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes)
    if use_dict:
        raw_computed = res_dict.get("ctx_computed_tokens")
        raw_first_begin = res_dict.get("ctx_first_begin")
        raw_num_chunks = res_dict.get("ctx_num_chunks")
    else:
        raw_computed = getattr(res, "ctx_computed_tokens", None)
        raw_first_begin = getattr(res, "ctx_first_begin", None)
        raw_num_chunks = getattr(res, "ctx_num_chunks", None)

    if raw_computed is None:
        computed = 0
    elif isinstance(raw_computed, bool) or not isinstance(raw_computed, int):
        return None
    else:
        computed = raw_computed

    if raw_first_begin is None:
        first_begin = -1
    elif isinstance(raw_first_begin, bool) or not isinstance(raw_first_begin, int):
        return None
    else:
        first_begin = raw_first_begin

    if raw_num_chunks is None:
        num_chunks = 0
    elif isinstance(raw_num_chunks, bool) or not isinstance(raw_num_chunks, int):
        return None
    else:
        num_chunks = raw_num_chunks

    if num_chunks >= 1 or computed >= 1 or first_begin >= 0:
        return (computed, first_begin, num_chunks)
    return None


def init_worker_response_shm_token() -> str:
    """Create and bind a fresh per-engine SHM token for rank-0 response segments."""
    global _WORKER_RESPONSE_SHM_TOKEN
    token = uuid.uuid4().hex[:16]
    with _GLOBAL_LOCK:
        _WORKER_RESPONSE_SHM_TOKEN = token
    return token


def get_worker_response_shm_token() -> Optional[str]:
    """Return the active rank-0 response SHM token, or None when unset."""
    with _GLOBAL_LOCK:
        return _WORKER_RESPONSE_SHM_TOKEN


def sweep_worker_response_shm(token: Optional[str] = None) -> int:
    """Sweep orphaned response SHM segments for ``token`` (or the active worker token)."""
    tok = token if token is not None else get_worker_response_shm_token()
    if not tok:
        return 0
    return wc.sweep_shm_token(tok)


def reset_worker_wire_state(worker: object | None = None) -> None:
    """Reset per-session worker sequence and first-token caches (e.g. on worker init/shutdown)."""
    global _WORKER_ITER_COUNTER, _WORKER_RESPONSE_SHM_TOKEN
    worker_key = _worker_state_key(worker, create=False) if worker is not None else None
    with _GLOBAL_LOCK:
        if worker_key is None:
            _WORKER_FRAME_SEQ.clear()
            _WORKER_ITER_COUNTER = 0
            _WORKER_RESPONSE_SHM_TOKEN = None
            _CLIENT_FIRST_GEN_TOKEN.clear()
            _CLIENT_PROMPT_LP_SENT.clear()
            _CLIENT_CTX_CHUNKS_SENT.clear()
            _CLIENT_STREAM_STATE.clear()
        else:
            for key in [k for k in _CLIENT_FIRST_GEN_TOKEN if k[0] == worker_key]:
                _CLIENT_FIRST_GEN_TOKEN.pop(key, None)
            for key in [k for k in _CLIENT_PROMPT_LP_SENT if k[0] == worker_key]:
                _CLIENT_PROMPT_LP_SENT.discard(key)
            for key in [k for k in _CLIENT_CTX_CHUNKS_SENT if k[0] == worker_key]:
                _CLIENT_CTX_CHUNKS_SENT.pop(key, None)
            for key in [k for k in _CLIENT_STREAM_STATE if k[0] == worker_key]:
                _CLIENT_STREAM_STATE.pop(key, None)


def dump_wire_stats_if_configured() -> None:
    """Append this process's wire stats JSON line to TLLM_ENGINE_PROTO_STATS_PATH if set."""
    target = os.environ.get(STATS_PATH_ENV)
    if not target:
        return
    try:
        stats: dict[str, int | str] = dict(get_global_wire_stats())
        stats["pid"] = os.getpid()
        try:
            stats["mode"] = get_zmq_wire_mode()
        except ValueError:
            stats["mode"] = os.environ.get("TLLM_ENGINE_PROTO_MODE", "invalid")
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(stats) + "\n"
        with open(p, "a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        logger.warning("Failed to write serve_engine ZMQ wire stats to %s: %s", target, exc)


class BoundedSendTimeoutError(RuntimeError):
    """The result lane did not accept a frame before the deadline."""


class FrontendPermissionError(StrictProtoWireError):
    """The frontend requested an operation that only the owner can perform."""


def send_raw_proto(
    queue_obj: object,
    channel_tag: int | ChannelTag,
    sub_tag: int,
    msg: ProtoMessage | bytes | bytearray | memoryview,
    *,
    strict: bool | None = None,
    request_sender: object = None,
    on_drop: Callable[[], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    deadline: float | None = None,
    timeout_ms: int | None = None,
) -> int:
    """Sign ``msg`` into a serve_engine.v1 frame and send it on a ZeroMqQueue / FusedIpcQueue.

    With ``request_sender`` (the proxy's batching sender) the frame is handed to the sender's
    thread, the only writer of that queue. Returns the frame length, or 0 when ``strict`` is
    False and the queue has no HMAC key (so ``auto`` mode can pickle instead) or when
    ``request_sender`` rejects the frame because it is already closed. When ``on_drop`` is
    supplied with ``request_sender``, it is forwarded so the sender can release resources
    (such as untracked SHM segments) if the queued frame is later dropped or fails to send.
    """
    zmq_q = getattr(queue_obj, "queue", queue_obj)
    hmac_key = getattr(zmq_q, "hmac_key", None)
    eff_strict = zmq_wire_strict() if strict is None else bool(strict)
    if not hmac_key:
        if eff_strict:
            raise StrictProtoWireError(
                "ZeroMqQueue has no hmac_key for raw serve_engine proto frame"
            )
        return 0
    if isinstance(msg, (bytes, bytearray, memoryview)):
        payload = msg
    elif hasattr(msg, "SerializeToString"):
        payload = msg.SerializeToString()
    else:
        payload = bytes(msg)
    raw = pack_raw_frame(channel_tag, sub_tag, payload, hmac_key)
    if request_sender is not None:
        frame = RawServeEngineFrame(raw)
        send_kwargs: dict[str, object] = {}
        if on_drop is not None:
            send_kwargs["on_drop"] = on_drop
        if deadline is not None:
            send_kwargs["deadline"] = deadline
        if send_kwargs:
            try:
                accepted = request_sender.send(frame, **send_kwargs)
            except TypeError as exc:
                err_text = str(exc)
                if "on_drop" not in err_text and "deadline" not in err_text:
                    raise
                if "deadline" in send_kwargs and "deadline" in err_text:
                    send_kwargs.pop("deadline")
                if "on_drop" in send_kwargs and "on_drop" in err_text:
                    logger.warning(
                        "request_sender.send does not accept on_drop; dropped queued frames will not "
                        "invoke the cleanup callback."
                    )
                    send_kwargs.pop("on_drop")
                accepted = request_sender.send(frame, **send_kwargs)
        else:
            accepted = request_sender.send(frame)
        if accepted is False:
            return 0
    elif timeout_ms is not None:
        if not zmq_q.send_raw_noblock(raw, timeout_ms=timeout_ms):
            raise BoundedSendTimeoutError(f"Result lane {sub_tag} timed out after {timeout_ms} ms")
    else:
        if should_stop is not None and hasattr(zmq_q, "send_raw_interruptible"):
            zmq_q.send_raw_interruptible(raw, should_stop)
        else:
            zmq_q.send_raw(raw)
    delivered_flag = getattr(_SEND_DELIVERED, "flag", None)
    if delivered_flag is not None:
        delivered_flag[0] = True
    try:
        if channel_tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
            _bump_stat("control_frames_sent")
        else:
            _bump_stat("proto_frames_sent")
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        logger.debug("Failed to record wire frame stat after send: %s", exc)
    return len(raw)


def send_shutdown_sentinel(
    queue_obj: object,
    sub_tag: int = 0,
    *,
    strict: bool | None = None,
    raise_on_transport_error: bool = False,
    timeout_ms: int = 500,
) -> bool:
    """Send a SHUTDOWN_SENTINEL frame, or a pickled None in auto mode without an HMAC key.

    Returns True when the sentinel was handed to the queue, or False if the non-blocking
    send could not deliver it within the bounded timeout.
    """
    zmq_q = getattr(queue_obj, "queue", queue_obj)
    hmac_key = getattr(zmq_q, "hmac_key", None)
    eff_strict = zmq_wire_strict() if strict is None else bool(strict)
    if not hmac_key:
        if eff_strict:
            raise StrictProtoWireError("ZeroMqQueue has no hmac_key for shutdown sentinel")
        # FusedIpcQueue wraps ZeroMqQueue without exposing put_noblock directly; delegate to zmq_q
        # when queue_obj does not define put_noblock. ZeroMqQueue.put_noblock returns None.
        target = queue_obj if hasattr(queue_obj, "put_noblock") else zmq_q
        _bump_stat("pickle_fallbacks")
        res = target.put_noblock(None, retry=4)
        return True if res is None else bool(res)
    raw = pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, sub_tag, b"", hmac_key)
    # Like the pickled sentinel, never block indefinitely on a peer that has already gone away,
    # while allowing a bounded timeout budget for lazy connect handshakes and transient HWM pressure.
    eff_timeout_ms = max(1, int(timeout_ms))
    if raise_on_transport_error:
        sent = zmq_q.send_raw_noblock(raw, timeout_ms=eff_timeout_ms, raise_on_transport_error=True)
    else:
        sent = zmq_q.send_raw_noblock(raw, timeout_ms=eff_timeout_ms)
    if sent:
        _bump_stat("proto_frames_sent")
        return True
    return False


def _build_native_sampling_params(dreq: DecodedRequest) -> object:
    """Reconstruct tensorrt_llm.sampling_params.SamplingParams from DecodedRequest."""
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    sp_kwargs: dict[str, object] = {}
    s = dreq.sampling
    st = dreq.stop
    out = dreq.output

    # Sampling fields
    mapping_fields = (
        ("num_sequences", "n"),
        ("beam_width", "best_of"),
        ("temperature", "temperature"),
        ("top_k", "top_k"),
        ("top_p", "top_p"),
        ("top_p_decay", "top_p_decay"),
        ("top_p_min", "top_p_min"),
        ("top_p_reset_ids", "top_p_reset_ids"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("repetition_penalty", "repetition_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("prompt_ignore_length", "prompt_ignore_length"),
        ("no_repeat_ngram_size", "no_repeat_ngram_size"),
        ("length_penalty", "length_penalty"),
        ("early_stopping", "early_stopping"),
        ("beam_search_diversity_rate", "beam_search_diversity_rate"),
    )
    for src_k, dst_k in mapping_fields:
        val = s.get(src_k)
        if val is not None:
            sp_kwargs[dst_k] = val

    if s.get("watermarking") is not None:
        sp_kwargs["watermarking"] = s["watermarking"]

    bw = s.get("beam_width")
    nseq = s.get("num_sequences")
    bwa = s.get("beam_width_array")
    explicit_beam = bool(s.get("use_beam_search", False))
    if explicit_beam or (bw is not None and bw > 1) or bool(bwa):
        sp_kwargs["use_beam_search"] = True
        bw_int = int(bw) if (bw is not None and bw > 0) else 0
        if bw_int > 0:
            eff_bw = bw_int
        elif bwa:
            eff_bw = max(int(x) for x in bwa)
        else:
            eff_bw = 1
        sp_kwargs["best_of"] = eff_bw
        sp_kwargs["n"] = s.get("num_return_beams") or eff_bw
    elif nseq is not None:
        # Per request.proto, SamplingParams.num_sequences represents native best_of for
        # worker-side generation while the proxy GenerationResult retains the original n
        # for top-n selection.
        sp_kwargs["n"] = nseq
        sp_kwargs["best_of"] = nseq
    else:
        sp_kwargs.pop("best_of", None)

    if bwa:
        sp_kwargs["beam_width_array"] = list(bwa)

    if s.get("logit_bias"):
        # Pass sparse dict/list; materialized to embedding_bias tensor on worker if vocab_size known
        sp_kwargs["_serve_engine_logit_bias"] = list(s["logit_bias"])

    # Stop fields
    if st.get("max_tokens") is not None:
        sp_kwargs["max_tokens"] = st["max_tokens"]
    else:
        # Preserve unset max_tokens=None instead of falling back to SamplingParams default (32).
        sp_kwargs["max_tokens"] = None
    if st.get("min_tokens") is not None:
        sp_kwargs["min_tokens"] = st["min_tokens"]
    if st.get("end_id") is not None:
        sp_kwargs["end_id"] = st["end_id"]
    if st.get("pad_id") is not None:
        sp_kwargs["pad_id"] = st["pad_id"]
    if st.get("ignore_eos"):
        sp_kwargs["ignore_eos"] = True
    if st.get("sequences"):
        seqs: list[list[int]] = []
        for seq in st["sequences"]:
            if not seq:
                raise ValueError("Stop sequence must not be empty")
            seqs.append(list(seq))
        if all(len(seq) == 1 for seq in seqs):
            sp_kwargs["stop_token_ids"] = [seq[0] for seq in seqs]
        else:
            sp_kwargs["_stop_word_ids"] = seqs
    if st.get("bad_sequences"):
        bad_seqs: list[list[int]] = []
        for seq in st["bad_sequences"]:
            if not seq:
                raise ValueError("Bad word sequence must not be empty")
            bad_seqs.append(list(seq))
        if all(len(seq) == 1 for seq in bad_seqs):
            sp_kwargs["bad_token_ids"] = [seq[0] for seq in bad_seqs]
        else:
            sp_kwargs["_bad_word_ids"] = bad_seqs

    if s.get("logprobs_mode"):
        sp_kwargs["logprobs_mode"] = s["logprobs_mode"]

    # Output options
    if out.get("logprobs") is not None:
        sp_kwargs["logprobs"] = out["logprobs"]
        if (
            out["logprobs"] == 0
            and out.get("logprob_rank") is False
            and not sp_kwargs.get("use_beam_search")
        ):
            sp_kwargs["logprobs_simple_format"] = True
    if out.get("prompt_logprobs") is not None:
        sp_kwargs["prompt_logprobs"] = out["prompt_logprobs"]
        prompt_lp_rank = out.get("prompt_logprob_rank")
        if prompt_lp_rank is None:
            prompt_lp_rank = out.get("logprob_rank")
        if out["prompt_logprobs"] == 0 and prompt_lp_rank is False:
            sp_kwargs["prompt_logprobs_simple_format"] = True
    tensors = out.get("tensors") or {}
    if tensors.get("context_logits"):
        sp_kwargs["return_context_logits"] = True
    if tensors.get("generation_logits"):
        sp_kwargs["return_generation_logits"] = True
    if tensors.get("encoder_output"):
        sp_kwargs["return_encoder_output"] = True
    if tensors.get("routed_experts"):
        sp_kwargs["return_routed_experts"] = True
    # In PyExecutor, SamplingParams.additional_model_outputs takes a single list[str]
    # and HandleAdditionalOutputs infers context vs. generation axis from each model
    # output tensor's leading dimension at runtime. Preserve all requested names from
    # both additional_generation and additional_context (deduplicated, order-preserving).
    additional_names: list[str] = []
    for name in list(tensors.get("additional_generation") or ()) + list(
        tensors.get("additional_context") or ()
    ):
        name_str = str(name)
        if name_str not in additional_names:
            additional_names.append(name_str)
    if additional_names:
        sp_kwargs["additional_model_outputs"] = additional_names
    metrics = out.get("metrics") or {}
    if metrics.get("perf") or metrics.get("time_breakdown") or metrics.get("decoding_stats"):
        sp_kwargs["return_perf_metrics"] = True

    # Guided decoding
    if dreq.guided:
        g = dreq.guided
        kind = g.get("kind")
        val = g.get("value")
        if kind == "json_schema":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=val)
        elif kind == "json_object":
            if not bool(val):
                raise ValueError("Guided json_object decoding requires json_object=True")
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json_object=True)
        elif kind == "regex":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=val)
        elif kind == "ebnf_grammar":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(grammar=val)
        elif kind == "structural_tag":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(structural_tag=val)
        elif kind == "choice":
            choices = list(g.get("choices") or ())
            if not choices:
                raise ValueError("Guided choice decoding requires at least one choice")
            pattern = "^(?:" + "|".join(re.escape(str(c)) for c in choices) + ")$"
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=pattern)

    for proc_name in dreq.logits_processors or ():
        if proc_name == "default_batched":
            sp_kwargs["apply_batched_logits_processor"] = True
        else:
            raise StrictProtoWireError(
                f"Unsupported named logits_processor {proc_name!r} on rank-0 worker"
            )

    # Detokenize stays on frontend; worker only deals with token ids
    sp_kwargs.setdefault("detokenize", False)
    sp_kwargs.pop("_serve_engine_logit_bias", None)
    stop_word_ids = sp_kwargs.pop("_stop_word_ids", None)
    bad_word_ids = sp_kwargs.pop("_bad_word_ids", None)

    # Filter kwargs to accepted SamplingParams fields safely
    import dataclasses as _dc

    valid_fields = {f.name for f in _dc.fields(SamplingParams)}
    filtered = {k: v for k, v in sp_kwargs.items() if k in valid_fields}
    try:
        sp = SamplingParams(**filtered)
    except ValueError as exc:
        if "TLLM_ALLOW_N_GREEDY_DECODING" not in str(exc):
            raise
        # The frontend already validated and accepted best_of > 1 under greedy decoding (for
        # example with TLLM_ALLOW_N_GREEDY_DECODING=1), while the worker process may not share
        # that env var. Validate all other fields via n=best_of=1 without mutating os.environ.
        raw_n = filtered.get("n", 1)
        orig_n = 1 if raw_n is None else int(raw_n)
        raw_best_of = filtered.get("best_of")
        orig_best_of = orig_n if raw_best_of is None else int(raw_best_of)
        if not (orig_n >= 1 and orig_best_of >= orig_n and orig_best_of > 1):
            raise
        base_filtered = dict(filtered)
        base_filtered["n"] = 1
        base_filtered["best_of"] = 1
        sp = SamplingParams(**base_filtered)
        sp.n = orig_n
        sp.best_of = orig_best_of
    sp._decoder_output_token_prefix = tuple(s.get("decoder_output_token_prefix", ()))
    sp._begin_suppress_token_ids = tuple(st.get("begin_suppress_token_ids", ()))
    # The contract carries stop and bad words as token sequences only. The rank-0 worker reads
    # them through _get_stop_words / _get_bad_words, which return _stop_word_ids / _bad_word_ids
    # only while ``stop`` / ``bad`` is set, so one non-empty placeholder string per sequence is
    # assigned after validation. Stop-reason strings are resolved by the client's own
    # SamplingParams, never by these placeholders.
    if stop_word_ids:
        sp.stop = [_WIRE_WORD_PLACEHOLDER] * len(stop_word_ids)
        sp._stop_word_ids = stop_word_ids
    if bad_word_ids:
        sp.bad = [_WIRE_WORD_PLACEHOLDER] * len(bad_word_ids)
        sp._bad_word_ids = bad_word_ids

    return sp


# Stands in for a stop / bad word string the contract does not carry (see above).
_WIRE_WORD_PLACEHOLDER = "<serve_engine.v1 token sequence>"


def _has_missing_embedding_entry(value: object, *, in_sequence: bool = False) -> bool:
    if isinstance(value, (list, tuple)):
        return any(
            entry is None or _has_missing_embedding_entry(entry, in_sequence=True)
            for entry in value
        )
    if isinstance(value, Mapping):
        if isinstance(value, VerifiedTensorHandle) or is_external_tensor_handle(value):
            return False
        if "mm_embeddings" in value:
            mm_embeddings = value["mm_embeddings"]
            return mm_embeddings is None or _has_missing_embedding_entry(
                mm_embeddings, in_sequence=True
            )
        if in_sequence:
            return True
        return any(
            entry is None or _has_missing_embedding_entry(entry, in_sequence=True)
            for entry in value.values()
        )
    return False


def _reconstruct_generation_request(dreq: DecodedRequest, worker: object = None) -> object:
    """Rebuild a native GenerationRequest on rank0 from a decoded request."""
    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
    from tensorrt_llm.scheduling_params import SchedulingParams

    sp = _build_native_sampling_params(dreq)
    attach_whisper_suppress_tokens(
        sp,
        dreq.stop.get("suppress_token_ids", ()),
        sp._begin_suppress_token_ids,
        vocab_size=resolve_worker_vocab_size(worker),
    )

    # Reconstruct sparse logit_bias as the native EmbeddingBias tuple of (token_id, bias) pairs.
    # base_worker passes sparse tuples straight to PyExecutor._validate_embedding_bias, which
    # preserves native bounds checks and avoids allocating a full-vocab dense float32 tensor.
    sparse_lb = dreq.sampling.get("logit_bias") if dreq.sampling else None
    if sparse_lb:
        sp.embedding_bias = tuple((int(tid), float(bias)) for tid, bias in sparse_lb)

    # LoRA
    lora_req = None
    if dreq.lora:
        lora_req = LoRARequest(
            lora_name=dreq.lora.get("name") or f"lora-{dreq.lora.get('adapter_id', 0)}",
            lora_int_id=int(dreq.lora.get("adapter_id", 0)),
            lora_path=dreq.lora.get("path") or "",
            lora_ckpt_source=dreq.lora.get("format") or "hf",
        )

    disagg_params = _reconstruct_disaggregated_params(dreq)

    # SchedulingParams & ConversationParams
    sched_params = None
    conv_params = None
    priority = None
    if dreq.sched:
        priority = dreq.sched.get("priority")
        sc_kwargs: dict[str, object] = {}
        if dreq.sched.get("attention_dp_rank") is not None:
            sc_kwargs["attention_dp_rank"] = dreq.sched["attention_dp_rank"]
        if dreq.sched.get("attention_dp_relax") is not None:
            sc_kwargs["attention_dp_relax"] = dreq.sched["attention_dp_relax"]
        if dreq.sched.get("agent_hierarchy"):
            sc_kwargs["agent_hierarchy"] = [
                (str(t), int(nid)) for t, nid in dreq.sched["agent_hierarchy"]
            ]
        if dreq.sched.get("subagent_affinity_id") is not None:
            sc_kwargs["subagent_affinity_id"] = str(dreq.sched["subagent_affinity_id"])
        if sc_kwargs:
            sched_params = SchedulingParams(**sc_kwargs)
        conv_id = dreq.sched.get("conversation_id")
        if conv_id is not None and str(conv_id).strip():
            conv_params = ConversationParams(conversation_id=str(conv_id))

    # KvParams
    cache_salt = dreq.kv.get("cache_salt") if dreq.kv else None
    kv_retention = None
    kv_hints = None
    if dreq.kv and dreq.kv.get("retention"):
        try:
            from tensorrt_llm.bindings.executor import KvCacheRetentionConfig, KvCacheTransferMode

            mode_map = {
                pb.request_pb2.KV_TRANSFER_MODE_DRAM: KvCacheTransferMode.DRAM,
                pb.request_pb2.KV_TRANSFER_MODE_GDS: KvCacheTransferMode.GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: (
                    KvCacheTransferMode.POSIX_DEBUG_FALLBACK
                ),
            }
            ret = dreq.kv["retention"]
            ranges = [
                KvCacheRetentionConfig.TokenRangeRetentionConfig(
                    token_start=r["token_start"],
                    token_end=r.get("token_end"),
                    priority=r["priority"],
                    duration_ms=(
                        datetime.timedelta(milliseconds=int(r["duration_ms"]))
                        if r.get("duration_ms") is not None
                        else None
                    ),
                )
                for r in ret.get("ranges", [])
            ]
            dec_dur = ret.get("decode_duration_ms")
            raw_tmode = int(ret.get("transfer_mode", 0))
            if raw_tmode not in mode_map:
                raise ValueError(f"Unsupported KvTransferMode enum value: {raw_tmode}")
            kv_retention = KvCacheRetentionConfig(
                token_range_retention_configs=ranges,
                decode_retention_priority=ret.get("decode_priority", 35),
                decode_duration_ms=(
                    datetime.timedelta(milliseconds=int(dec_dur)) if dec_dur is not None else None
                ),
                transfer_mode=mode_map[raw_tmode],
                directory=ret.get("directory") or "",
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("Failed to reconstruct KvCacheRetentionConfig: %s", exc)
            raise
    if dreq.kv and dreq.kv.get("hints"):
        try:
            hdict = dreq.kv["hints"]
            extra_env = hdict.get("extra_fields")
            if extra_env is not None and not isinstance(extra_env, dict):
                raise ValueError(
                    f"kv.hints.extra_fields must be a dict, got {type(extra_env).__name__}"
                )
            # Apply extra_fields first so typed protobuf fields always take precedence.
            env_dict: dict[str, object] = dict(extra_env) if extra_env else {}
            actions_out: list[dict[str, object]] = []
            for act in hdict.get("actions") or ():
                extra_act = act.get("extra_fields")
                if extra_act is not None and not isinstance(extra_act, dict):
                    raise ValueError(
                        f"kv.hints.actions[].extra_fields must be a dict, got "
                        f"{type(extra_act).__name__}"
                    )
                entry: dict[str, object] = dict(extra_act) if extra_act else {}
                entry["action_id"] = act["action_id"]
                entry["action_type"] = act["action_type"]
                entry["action_version"] = act["action_version"]
                entry["payload"] = act.get("payload", {})
                actions_out.append(entry)
            env_dict["protocol_version"] = hdict["protocol_version"]
            env_dict["message_id"] = hdict["message_id"]
            env_dict["actions"] = actions_out
            kv_hints = env_dict
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            logger.warning("Failed to reconstruct kv_hints: %s", exc)
            raise

    # Multimodal: unflatten dotted model_inputs back into nested multimodal_data
    # and reconstruct MultimodalInput + MultimodalItemMetadata for native PyExecutor.
    mm_params = None
    if dreq.mm:
        if dreq.mm.get("mode") == "media" or dreq.mm.get("media"):
            raise StrictProtoWireError(
                "MULTIMODAL_MODE_MEDIA inputs cannot be reconstructed into native "
                "MultimodalParams on the rank-0 worker"
            )
        from tensorrt_llm.inputs.multimodal import (
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
            MultimodalInput,
            MultimodalItemMetadata,
            MultimodalItemPartition,
            MultimodalParams,
            MultimodalRuntimeData,
        )

        flat_inputs = dreq.mm.get("model_inputs") or {}
        nested_mm: dict[str, object] = {}
        list_buckets: dict[str, dict[int, object]] = {}

        def set_path(path: str, value: object) -> None:
            parts = path.split(".")
            cur = nested_mm
            for part in parts[:-1]:
                nxt = cur.setdefault(part, {})
                if type(nxt) is not dict:
                    raise ValueError(f"Conflicting multimodal model_input path at {path!r}")
                cur = nxt
            if parts[-1] in cur:
                raise ValueError(f"Conflicting multimodal model_input path at {path!r}")
            cur[parts[-1]] = value

        # Older peers used qualified paths with a synthetic list index.
        for path, value in flat_inputs.items():
            if ".__list__." in path:
                base, index_text = path.rsplit(".__list__.", 1)
                bucket = list_buckets.setdefault(base, {})
                index = int(index_text)
                if index in bucket:
                    raise ValueError(f"Duplicate multimodal list index at {path!r}")
                bucket[index] = value
            else:
                set_path(path, value)
        for base, indexed in list_buckets.items():
            if sorted(indexed) != list(range(len(indexed))):
                raise ValueError(f"Non-contiguous multimodal list at {base!r}")
            set_path(base, [indexed[i] for i in range(len(indexed))])
        if "embeddings" in dreq.mm:
            embeddings = dreq.mm["embeddings"]
            if dreq.mm.get("legacy_embeddings"):
                if not embeddings:
                    raise ValueError("Legacy multimodal embedding list is empty")
                ordered = sorted(embeddings, key=lambda entry: entry["item_index"])
                items = dreq.mm.get("items") or []
                item_refs = (dreq.mm.get("item_metadata") or {}).get("item_refs") or []
                known_count = max(len(items), len(item_refs))
                count = ordered[-1]["item_index"] + 1
                if count > (known_count or len(dreq.prompt_tokens)):
                    raise ValueError("Legacy multimodal embedding index exceeds prompt items")
                expected_count = known_count or count
                indices = [entry["item_index"] for entry in ordered]
                if indices != list(range(expected_count)) or any(
                    entry["tensor"] is None for entry in ordered
                ):
                    raise ValueError(
                        "Legacy multimodal embedding list has missing items; "
                        f"expected contiguous indices 0..{expected_count - 1}, got {indices}"
                    )
                embeddings = [entry["tensor"] for entry in ordered]
            elif embeddings is None:
                raise ValueError("Multimodal embedding list has missing items")
            set_path("multimodal_embedding", embeddings)
        if _has_missing_embedding_entry(nested_mm.get("multimodal_embedding")):
            raise ValueError("Multimodal embedding list has missing items")

        im_dict = dreq.mm.get("item_metadata")
        if im_dict:
            partitions_map: dict[str, dict[str, MultimodalItemPartition]] = {
                modality: {} for modality in im_dict.get("empty_partition_modalities") or ()
            }
            for p in im_dict.get("partitions") or ():
                partitions_map.setdefault(p["modality"], {})[p["field"]] = MultimodalItemPartition(
                    item_axis=p.get("item_axis"),
                    item_lengths=(
                        tuple(p["item_lengths"]) if p.get("item_lengths") is not None else None
                    ),
                )
            set_path(
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
                MultimodalItemMetadata(
                    item_refs=im_dict.get("item_refs") or (),
                    encoder_token_lengths=im_dict.get("encoder_token_lengths"),
                    output_embedding_lengths=im_dict.get("output_embedding_lengths"),
                    input_partitions=partitions_map,
                ),
            )

        mm_input_obj = None
        items = dreq.mm.get("items") or []
        if items:
            hashes = [it["hash_i32"] for it in items]
            positions = [int(it["position"]) for it in items]
            lengths = [int(it["length"]) for it in items]
            uuids = [it.get("uuid") for it in items]
            if not dreq.mm.get("has_null_uuids") and all(u is None for u in uuids):
                uuids = None
            has_runs = any(it.get("run_positions") for it in items)
            if has_runs:
                cu = [0]
                rpos: list[int] = []
                rlen: list[int] = []
                for it in items:
                    rpos.extend(int(x) for x in it.get("run_positions") or ())
                    rlen.extend(int(x) for x in it.get("run_lengths") or ())
                    cu.append(len(rpos))
                mm_input_obj = MultimodalInput.from_components(
                    hashes,
                    positions,
                    lengths,
                    mm_uuids=uuids,
                    mm_item_run_cu_offsets=cu,
                    mm_run_positions=rpos,
                    mm_run_lengths=rlen,
                )
            else:
                mm_input_obj = MultimodalInput.from_components(
                    hashes,
                    positions,
                    lengths,
                    mm_uuids=uuids,
                )

        runtime = dreq.mm.get("runtime")
        mm_params = MultimodalParams(
            multimodal_input=mm_input_obj,
            multimodal_data=nested_mm,
            multimodal_runtime=(
                MultimodalRuntimeData(
                    past_seen_token_num=runtime["past_seen_token_num"],
                    chunk_end_pos=runtime["chunk_end_pos"],
                    embed_mask_cumsum=runtime["embed_mask_cumsum"],
                )
                if runtime is not None
                else None
            ),
            input_ids_start_offset=dreq.mm.get("input_ids_start_offset", 0),
        )
        mm_params._require_verified_handles = True

    if mm_params is not None:
        for handle in iter_verified_tensor_handles(mm_params.multimodal_data):
            if "method_key" not in handle:
                raise StrictProtoWireError(
                    f"Unsupported external tensor transport {handle.get('transport')!r} "
                    "in multimodal model inputs on rank-0 worker"
                )

    if disagg_params is not None:
        if disagg_params.multimodal_embedding_handles:
            mm_embedding_handle_ids = (
                {id(h) for h in iter_verified_tensor_handles(mm_params.embeddings)}
                if mm_params is not None
                else set()
            )
            if any(
                id(h) not in mm_embedding_handle_ids
                for h in disagg_params.multimodal_embedding_handles
            ):
                raise StrictProtoWireError(
                    "DisaggregatedParams.multimodal_embedding_handles must also be attached "
                    "to MultimodalParams.embeddings on rank-0 worker admission"
                )
        mrope_cfg = (
            mm_params.multimodal_data.get("mrope_config")
            if mm_params is not None and isinstance(mm_params.multimodal_data, Mapping)
            else None
        )
        for dp_field, cfg_key in (
            ("mrope_position_ids_handle", "mrope_position_ids"),
            ("mrope_position_deltas_handle", "mrope_position_deltas"),
        ):
            dp_handle = getattr(disagg_params, dp_field, None)
            if dp_handle is not None and (
                not isinstance(mrope_cfg, Mapping) or mrope_cfg.get(cfg_key) is not dp_handle
            ):
                raise StrictProtoWireError(
                    f"DisaggregatedParams.{dp_field} must also be attached to "
                    f"MultimodalParams.multimodal_data['mrope_config'][{cfg_key!r}] "
                    "on rank-0 worker admission"
                )

    omitted = dreq.prompt_tail_omitted_tokens
    req_kwargs: dict[str, object] = {
        "prompt_token_ids": dreq.prompt_tokens,
        "sampling_params": sp,
        "encoder_input_token_ids": (
            list(dreq.encoder_input_tokens) if dreq.encoder_input_tokens else None
        ),
        "lora_request": lora_req,
        "streaming": bool(dreq.streaming),
        "kv_cache_retention_config": kv_retention,
        "cache_salt": cache_salt,
        "scheduling_params": sched_params,
        "conversation_params": conv_params,
        "multimodal_params": mm_params,
        "disaggregated_params": disagg_params,
    }
    if dreq.prompt_embeds is not None:
        req_kwargs["prompt_embeds"] = dreq.prompt_embeds
    if priority is not None:
        req_kwargs["priority"] = priority
    if kv_hints is not None:
        req_kwargs["kv_hints"] = kv_hints
    arrival_time_ns = getattr(dreq, "arrival_time_ns", None)
    if arrival_time_ns is not None:
        req_kwargs["arrival_time"] = datetime.timedelta(microseconds=int(arrival_time_ns) / 1000.0)
    gen_req = GenerationRequest(**req_kwargs)
    if omitted:
        import numpy as np

        gen_req._prompt_token_ids_i32 = np.asarray(dreq.prompt_tokens, dtype=np.int32)
        gen_req._prompt_token_ids = None
        gen_req._prompt_trimmed_prefix = omitted
    gen_req.set_id(int(dreq.handle))
    gen_req._decoded_from_proto_wire = True
    gen_req._accepts_external_tensor_results = bool(
        dreq.raw_proto is not None and dreq.raw_proto.accepts_external_tensor_results
    )
    if dreq.trace:
        gen_req.trace_headers = dict(dreq.trace)
    if worker is not None:
        ctx_schedule_style, ctx_prompt_embeds_identity = _extract_ctx_handoff_state(
            disagg_params, dreq.prompt_embeds
        )
        worker_key = _worker_state_key(worker)
        with _GLOBAL_LOCK:
            _CLIENT_STREAM_STATE[(worker_key, int(dreq.handle))] = _ClientStreamState(
                is_beam=bool(getattr(sp, "use_beam_search", False)),
                is_streaming=bool(dreq.streaming),
                prompt_len=gen_req.prompt_len,
                requested_max_tokens=_requested_max_tokens(sp),
                prompt_embeds_identity=ctx_prompt_embeds_identity,
                ctx_schedule_style=ctx_schedule_style,
            )
    return gen_req


def _reconstruct_disaggregated_params(dreq: DecodedRequest) -> Optional[DisaggregatedParams]:
    """Rebuild DisaggregatedParams from the decoded Request.phase / Request.disagg fields."""
    if dreq.disagg is None:
        return None
    from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
    from tensorrt_llm.executor.logprobs import Logprob

    fields = dict(dreq.disagg)
    style = fields.get("schedule_style")
    if style is not None:
        fields["schedule_style"] = DisaggScheduleStyle(style)
    first_gen_log_probs = fields.get("first_gen_log_probs")
    if first_gen_log_probs:
        fields["first_gen_log_probs"] = [
            {tid: Logprob(logprob=lp.logprob, rank=lp.rank) for tid, lp in entry.items()}
            if isinstance(entry, dict)
            else entry
            for entry in first_gen_log_probs
        ]
    return DisaggregatedParams(**{k: v for k, v in fields.items() if v is not None})


def encode_profile_control_payload(request: object) -> tuple[int, bytes]:
    """Encode StartProfileRequest or StopProfileRequest into (sub_tag, JSON payload bytes)."""
    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    ack_addr = getattr(request, "ack_addr", None)
    ack_endpoint = None
    ack_hmac_hex = None
    ack_is_tuple = False
    if isinstance(ack_addr, tuple) and len(ack_addr) == 2:
        ack_is_tuple = True
        ack_endpoint = str(ack_addr[0])
        ack_hmac_hex = ack_addr[1].hex() if isinstance(ack_addr[1], (bytes, bytearray)) else None
    elif isinstance(ack_addr, str) and ack_addr:
        ack_endpoint = ack_addr

    if isinstance(request, StartProfileRequest):
        valid_start = (
            isinstance(request.start_step, int)
            and not isinstance(request.start_step, bool)
            and 0 <= request.start_step <= 0xFFFFFFFF
        )
        cmd = pb.control_pb2.StartProfileCommand(
            start_step=request.start_step if valid_start else 0
        )
        resolved_output_dir: str | None = None
        valid_output_dir = request.output_dir is None
        if request.output_dir is not None and isinstance(request.output_dir, (str, os.PathLike)):
            try:
                candidate_dir = os.fspath(request.output_dir)
                if isinstance(candidate_dir, str) and candidate_dir:
                    resolved_output_dir = candidate_dir
                    valid_output_dir = True
            except TypeError:
                pass
        if resolved_output_dir is not None:
            cmd.output_dir = resolved_output_dir
        valid_num = (
            isinstance(request.num_steps, int)
            and not isinstance(request.num_steps, bool)
            and 0 <= request.num_steps <= 0xFFFFFFFF
        )
        if valid_num:
            cmd.num_steps = request.num_steps
        valid_activities = (
            isinstance(request.activities, (list, tuple))
            and len(request.activities) > 0
            and all(isinstance(a, str) for a in request.activities)
        )
        if valid_activities:
            cmd.activities.extend(request.activities)
        admin_req = pb.control_pb2.AdminRequest(start_profile=cmd)
        sub_tag = _PROFILE_SUB_TAG_START

        def _json_safe_invalid(value: object, sentinel: object) -> object:
            try:
                json.dumps(value)
                return value
            except (TypeError, ValueError):
                return sentinel

        extra_fields = {
            "with_stack": request.with_stack
            if isinstance(request.with_stack, bool)
            else _json_safe_invalid(request.with_stack, 0),
            "record_shapes": request.record_shapes
            if isinstance(request.record_shapes, bool)
            else _json_safe_invalid(request.record_shapes, 0),
            "profile_memory": request.profile_memory
            if isinstance(request.profile_memory, bool)
            else _json_safe_invalid(request.profile_memory, 0),
            "profile_prefix": request.profile_prefix
            if request.profile_prefix is None or isinstance(request.profile_prefix, str)
            else _json_safe_invalid(request.profile_prefix, 0),
            "request_id": getattr(request, "request_id", None),
        }

        if not valid_output_dir:
            extra_fields["raw_output_dir"] = _json_safe_invalid(request.output_dir, 0)
        if not valid_start:
            extra_fields["raw_start_step"] = _json_safe_invalid(request.start_step, -1)
        if request.num_steps is not None and not valid_num:
            extra_fields["raw_num_steps"] = _json_safe_invalid(request.num_steps, 0)
        if request.activities is not None and not valid_activities:
            extra_fields["raw_activities"] = _json_safe_invalid(request.activities, [])
    elif isinstance(request, StopProfileRequest):
        admin_req = pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
        sub_tag = _PROFILE_SUB_TAG_STOP
        extra_fields = {"request_id": getattr(request, "request_id", None)}
    else:
        raise TypeError(f"Unsupported profile control request: {type(request).__name__}")

    env = {
        "admin_req_hex": admin_req.SerializeToString().hex(),
        "ack_endpoint": ack_endpoint,
        "ack_hmac_hex": ack_hmac_hex,
        "ack_is_tuple": ack_is_tuple,
        **extra_fields,
    }
    return sub_tag, json.dumps(env, separators=(",", ":")).encode("utf-8")


def decode_profile_control_payload(sub_tag: int, payload: bytes) -> object:
    """Decode ChannelTag.CONTROL_REQUEST profile payload back into native Start/StopProfileRequest."""
    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    env = json.loads(payload.decode("utf-8"))
    admin_req = pb.control_pb2.AdminRequest()
    admin_req.ParseFromString(bytes.fromhex(env["admin_req_hex"]))
    ack_addr: str | tuple[str, bytes | None] | None = None
    if env.get("ack_endpoint") is not None:
        if env.get("ack_is_tuple", True) or env.get("ack_hmac_hex") is not None:
            ack_key = bytes.fromhex(env["ack_hmac_hex"]) if env.get("ack_hmac_hex") else None
            ack_addr = (str(env["ack_endpoint"]), ack_key)
        else:
            ack_addr = str(env["ack_endpoint"])

    cmd_kind = admin_req.WhichOneof("command")
    if cmd_kind == "start_profile" and sub_tag == _PROFILE_SUB_TAG_START:
        sp = admin_req.start_profile
        start_step = env["raw_start_step"] if "raw_start_step" in env else int(sp.start_step)
        num_steps = (
            env["raw_num_steps"]
            if "raw_num_steps" in env
            else (int(sp.num_steps) if sp.HasField("num_steps") else None)
        )
        activities = (
            env["raw_activities"]
            if "raw_activities" in env
            else (list(sp.activities) if sp.activities else None)
        )
        output_dir = (
            env["raw_output_dir"]
            if "raw_output_dir" in env
            else (sp.output_dir if sp.HasField("output_dir") else None)
        )
        req = StartProfileRequest(
            output_dir=output_dir,
            num_steps=num_steps,
            start_step=start_step,
            activities=activities,
            with_stack=env.get("with_stack", False),
            record_shapes=env.get("record_shapes", True),
            profile_memory=env.get("profile_memory", False),
            profile_prefix=env.get("profile_prefix"),
            ack_addr=ack_addr,
        )
        if env.get("request_id") is not None:
            req.request_id = str(env["request_id"])
        return req
    if cmd_kind == "stop_profile" and sub_tag == _PROFILE_SUB_TAG_STOP:
        req = StopProfileRequest(ack_addr=ack_addr)
        if env.get("request_id") is not None:
            req.request_id = str(env["request_id"])
        return req
    raise StrictProtoWireError(
        f"Unsupported or mismatched CONTROL_REQUEST admin command {cmd_kind!r} "
        f"with sub_tag={sub_tag}"
    )


def encode_profile_ack_payload(
    kind: str,
    error_msg: str | ValueError | None,
    *,
    request_id: str | None = None,
) -> tuple[int, bytes]:
    """Encode a (kind, error_msg[, request_id]) profile ack into (sub_tag, JSON payload bytes)."""
    sub_tag = _PROFILE_SUB_TAG_START if kind == "start" else _PROFILE_SUB_TAG_STOP
    is_value_error = isinstance(error_msg, ValueError)
    err_text = str(error_msg) if error_msg is not None else None
    admin_rsp = pb.control_pb2.AdminResponse(message=err_text if err_text else "ok")
    env: dict[str, object] = {
        "kind": str(kind),
        "error_msg": err_text,
        "error_is_value_error": is_value_error,
        "admin_rsp_hex": admin_rsp.SerializeToString().hex(),
    }
    if request_id is not None:
        env["request_id"] = str(request_id)
    return sub_tag, json.dumps(env, separators=(",", ":")).encode("utf-8")


def decode_profile_ack_payload(
    sub_tag: int, payload: bytes
) -> tuple[str, str | ValueError | None] | tuple[str, str | ValueError | None, str]:
    """Decode a ChannelTag.CONTROL_RESPONSE profile ack payload."""
    env = json.loads(payload.decode("utf-8"))
    admin_rsp = pb.control_pb2.AdminResponse()
    admin_rsp.ParseFromString(bytes.fromhex(env["admin_rsp_hex"]))
    kind = env.get("kind")
    if not kind:
        kind = "start" if sub_tag == _PROFILE_SUB_TAG_START else "stop"
    error_msg = env.get("error_msg")
    error: str | ValueError | None
    if error_msg is None:
        error = None
    elif env.get("error_is_value_error"):
        error = ValueError(str(error_msg))
    else:
        error = str(error_msg)
    request_id = env.get("request_id")
    if request_id is not None:
        return str(kind), error, str(request_id)
    return str(kind), error


def send_profile_ack_frame(
    queue_obj: object,
    kind: str,
    error_msg: str | ValueError | None,
    *,
    request_id: str | None = None,
    strict: bool = False,
) -> bool:
    """Send a profile ack as a signed CONTROL_RESPONSE frame.

    Returns True when sent as a raw frame, or False when ``strict`` is False and
    the queue has no HMAC key so the caller may fall back to pickle.
    """
    sub_tag, payload = encode_profile_ack_payload(kind, error_msg, request_id=request_id)
    sent = send_raw_proto(
        queue_obj,
        ChannelTag.CONTROL_RESPONSE,
        sub_tag,
        payload,
        strict=strict,
    )
    return sent > 0


def decode_profile_ack_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    *,
    verify_hmac: bool = True,
) -> tuple[str, str | ValueError | None] | tuple[str, str | ValueError | None, str]:
    """Decode a raw CONTROL_RESPONSE profile ack frame (verifying HMAC unless already verified)."""
    tag, sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key, verify_hmac=verify_hmac)
    if tag != ChannelTag.CONTROL_RESPONSE:
        raise StrictProtoWireError(f"Expected CONTROL_RESPONSE frame for profile ack, got {tag!r}")
    _bump_stat("control_frames_recv")
    return decode_profile_ack_payload(sub_tag, payload)


# ============================================================================
# Hooks invoked by worker.py and base_worker.py
# ============================================================================


def worker_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    worker: object = None,
    *,
    strict: bool | None = None,
    verify_hmac: bool = True,
) -> list[object]:
    """Decode one verified raw serve_engine.v1 ZMQ frame on rank0 into native request objects.

    Returns a list of GenerationRequest / CancellingRequest / StartProfileRequest /
    StopProfileRequest / None (shutdown sentinel). Pass ``verify_hmac=False`` only when the
    receiving ``ZeroMqQueue`` already authenticated the frame.
    """
    from tensorrt_llm.executor.request import CancellingRequest

    tag, sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key, verify_hmac=verify_hmac)
    config = getattr(worker, "supervised_config", None)
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        if config is not None:
            raise FrontendPermissionError("Frontend shutdown is forbidden")
        _bump_stat("proto_frames_recv")
        return [None]
    if config is not None and tag != ChannelTag.CLIENT_MESSAGE:
        raise FrontendPermissionError(f"Forbidden frontend request tag {tag!r}")
    if tag == ChannelTag.CONTROL_REQUEST:
        _bump_stat("control_frames_recv")
        return [decode_profile_control_payload(sub_tag, payload)]
    _bump_stat("proto_frames_recv")
    if tag != ChannelTag.CLIENT_MESSAGE:
        raise StrictProtoWireError(f"Worker expected CLIENT_MESSAGE frame, got {tag!r}")

    cmsg = pb.session_pb2.ClientMessage()
    try:
        cmsg.ParseFromString(payload)
    except DecodeError as exc:
        raise FrameFormatError(f"Malformed serve_engine ClientMessage protobuf: {exc}") from exc
    kind = cmsg.WhichOneof("payload")
    if kind == "submit_batch":
        requests = cmsg.submit_batch.requests
        dense_size = None
        if sub_tag & DENSE_BIAS_SIZE_SUB_TAG:
            if len(requests) != 1:
                raise StrictProtoWireError("Dense embedding_bias size requires a single request")
            dense_size = sub_tag & (DENSE_BIAS_SIZE_SUB_TAG - 1)
        return [
            _decode_and_reconstruct_or_error(req, worker, dense_bias_size=dense_size)
            for req in requests
        ]
    if kind == "cancel_batch":
        if config is not None and cmsg.cancel_batch.all:
            raise FrontendPermissionError("Frontend cancel-all is forbidden")
        cb = decode_cancel_batch(cmsg.cancel_batch)
        handles: list[int] = []
        seen_handles: set[int] = set()
        for h, _reason in cb.cancels:
            ih = int(h)
            if ih not in seen_handles:
                seen_handles.add(ih)
                handles.append(ih)
        if cb.all and worker is not None:
            results_lock = getattr(worker, "_results_lock", None)
            if isinstance(results_lock, contextlib.AbstractContextManager):
                with results_lock:
                    active_results = list(getattr(worker, "_results", None) or ())
                    active_req_ids = list(getattr(worker, "_client_id_to_request_id", None) or ())
            else:
                active_results = list(getattr(worker, "_results", None) or ())
                active_req_ids = list(getattr(worker, "_client_id_to_request_id", None) or ())
            for active_h in active_results + active_req_ids:
                ih = int(active_h)
                if ih not in seen_handles:
                    seen_handles.add(ih)
                    handles.append(ih)
        return [CancellingRequest(h) for h in handles]
    return []


def _cleanup_failed_request_resources(req_proto: pb.request_pb2.Request) -> None:
    """Clean up SHM segments and external tensor handles for a failed request decode."""
    unlink_untracked_shm(shm_locations_in(req_proto))
    released_exports: set[int] = set()
    for tensor_handle in external_tensor_handles_in(req_proto.mm):
        if tensor_handle.HasField("request_export_index"):
            index = tensor_handle.request_export_index
            if index in released_exports:
                continue
            released_exports.add(index)
        release_external_tensor_handle(tensor_handle)


def _decode_and_reconstruct_or_error(
    req_proto: pb.request_pb2.Request,
    worker: object,
    *,
    dense_bias_size: int | None = None,
) -> object:
    """Decode and rebuild one request, or return an ErrorResponse that fails only that request.

    The frame itself is already authenticated and parsed, so a per-request decode or
    reconstruction failure (for example a missing SHM segment, invalid handoff, or a value
    rejected by SamplingParams / LoRARequest) answers only that client with an error instead
    of stopping the rank-0 worker.
    """
    from tensorrt_llm.executor.utils import ErrorResponse, RequestError

    handle = int(getattr(req_proto, "handle", 0))
    if worker is not None:
        worker_key = _worker_state_key(worker, create=False)
        if worker_key is not None:
            with _GLOBAL_LOCK:
                _clear_client_prompt_lp_state_locked(worker_key, handle)
    try:
        omitted = req_proto.disagg.prompt_tail_omitted_tokens
        if omitted:
            if (
                req_proto.phase != pb.common_pb2.PHASE_GENERATION_ONLY
                or not req_proto.prompt_tokens
            ):
                raise ValueError(
                    "Prompt-tail omission requires generation_only and a non-empty tail"
                )
            max_seq_len = (
                getattr(worker, "max_seq_len", None)
                or getattr(getattr(worker, "engine", None), "max_seq_len", None)
                or (1 << 20)
            )
            if len(req_proto.prompt_tokens) + omitted > max_seq_len:
                raise ValueError("Prompt length exceeds max_seq_len")
        if dense_bias_size is not None:
            engine = getattr(worker, "engine", None)
            model = getattr(getattr(engine, "model_engine", None), "model", None)
            vocab_size = (
                getattr(engine, "_num_embeddings", None)
                or getattr(model, "embedding_bias_vocab_size", None)
                or getattr(worker, "vocab_size", None)
            )
            if vocab_size and dense_bias_size != vocab_size:
                raise ValueError(
                    f"embedding_bias length {dense_bias_size} must equal vocab_size {vocab_size}"
                )
        dreq = decode_request_proto(req_proto, unlink_shm=True)
        return _reconstruct_generation_request(dreq, worker=worker)
    except (
        RequestError,
        StrictProtoWireError,
        DecodeError,
        AssertionError,
        ValueError,
        TypeError,
        OverflowError,
        struct.error,
        OSError,
        RuntimeError,
    ) as exc:
        # Clean up any SHM segments referenced by this request that were not yet unlinked before
        # decode failed (already-unlinked segments raise FileNotFoundError and are ignored).
        _cleanup_failed_request_resources(req_proto)
        logger.error("Failed to decode/rebuild serve_engine.v1 request %s: %s", handle, exc)
        if isinstance(exc, OSError):
            return ErrorResponse(handle, "Invalid request: shared memory or I/O error", handle)
        return ErrorResponse(handle, f"Invalid request: {exc}", handle)
    except BaseException:
        _cleanup_failed_request_resources(req_proto)
        raise


def _unsupported_response_reason(worker: object, response: object) -> Optional[str]:
    """Return a descriptor validation error for a result that will be published.

    Responses that are never published as results are skipped: errors, responses of refused
    clients (dropped), and every response while the worker has a background error (replaced by
    an error response).
    """
    helpers = _get_publish_helpers()
    if isinstance(response, helpers.packed_responses_cls):
        return "PackedResponses cannot be published on serve_engine.v1 wire"
    if not hasattr(response, "has_error") or response.has_error():
        return None
    refused_ids = getattr(worker, "_refused_client_ids", None)
    if refused_ids and getattr(response, "client_id", None) in refused_ids:
        return None
    if worker._has_background_error():
        return None
    res = getattr(response, "result", None)
    raw_cid = getattr(response, "client_id", None)
    cid = 0 if raw_cid is None else int(raw_cid)
    if (
        getattr(res, "mm_embedding_handles", None) is not None
        or getattr(res, "mrope_position_ids_handle", None) is not None
        or getattr(res, "mrope_position_deltas_handle", None) is not None
    ) and cid not in getattr(worker, "_wire_external_tensor_result_clients", ()):
        return "the frontend did not opt in to protocol v1.3 external tensor results"
    res_dict = getattr(res, "__dict__", None)
    is_ser_cpp = isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes)
    if is_ser_cpp:
        gen_res = _lookup_worker_result(worker, cid)
        if not _is_single_sequence_result(gen_res):
            # Skip deserializing non-final serialized C++ results unless the request may be
            # disaggregated: only context-phase disaggregated requests can produce
            # context_phase_params on a non-final sequence chunk. Tracked prefill-only requests
            # stored as None have no GenerationResult and stay on the zero-deserialize fast path.
            if gen_res is _UNTRACKED:
                may_carry_disagg_cpp = True
            elif gen_res is None:
                may_carry_disagg_cpp = False
            else:
                gen_req = getattr(gen_res, "_generation_request", None)
                may_carry_disagg_cpp = (
                    gen_req is None or getattr(gen_req, "disaggregated_params", None) is not None
                )
            reason = unsupported_result_reason(
                res, allow_non_final_serialized_cpp=may_carry_disagg_cpp
            )
        else:
            reason = unsupported_result_reason(res)
    else:
        reason = unsupported_result_reason(res)
    if reason is not None:
        return reason
    return unsupported_result_tensor_reason(res)


def _refuse_unsupported_response(worker: object, response: object, reason: str) -> object:
    """Fail only the request whose result strict mode cannot carry, and stop generating it."""
    helpers = _get_publish_helpers()
    worker_key = _worker_state_key(worker)
    raw_cid = getattr(response, "client_id", None)

    msg = (
        f"Strict serve_engine ZMQ mode cannot publish the response for request {raw_cid}: {reason}"
    )
    logger.error(msg)
    res = getattr(response, "result", None)
    if res is None:
        is_req_done = True
    elif type(res) is helpers.llm_result_cls:
        res_dict = res.__dict__
        is_req_done = bool(res_dict.get("is_request_done", res_dict.get("is_final", False)))
    else:
        res_dict = getattr(res, "__dict__", None)
        if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
            is_req_done = bool(res_dict.get("is_request_done", res_dict.get("is_final", False)))
        else:
            is_req_done = bool(getattr(res, "is_request_done", getattr(res, "is_final", False)))
    try:
        if not is_req_done and raw_cid is not None:
            refused_ids = getattr(worker, "_refused_client_ids", None)
            if refused_ids is not None:
                refused_ids.add(raw_cid)
            worker.abort_request(raw_cid)
        if raw_cid is not None:
            with _GLOBAL_LOCK:
                _clear_client_prompt_lp_state_locked(worker_key, raw_cid)
    finally:
        helpers.release_undelivered_response(response)
    err_cid = 0 if raw_cid is None else int(raw_cid)
    return helpers.error_response_cls(err_cid, msg, response.request_id)


def _strip_direct_prompt_logprobs_view(
    wrapped: object,
    inner_rsp: object,
    inner_res: object,
    response_wrapper_cls: Callable[[object, object, object], object],
) -> object:
    """Return a non-mutating view of ``wrapped`` with ``inner_res.prompt_logprobs`` masked to None."""
    if inner_res is None:
        return wrapped

    class _PromptLpSuppressedResult:
        __slots__ = ("_inner",)

        def __init__(self, inner: object) -> None:
            self._inner = inner

        @property
        def prompt_logprobs(self) -> None:
            return None

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    class _PromptLpSuppressedResponse:
        __slots__ = ("_inner", "result")

        def __init__(self, inner: object, masked_res: object) -> None:
            self._inner = inner
            self.result = masked_res

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    masked_rsp = _PromptLpSuppressedResponse(inner_rsp, _PromptLpSuppressedResult(inner_res))
    if hasattr(wrapped, "_response"):
        return response_wrapper_cls(
            masked_rsp,
            getattr(wrapped, "logprobs", None),
            getattr(wrapped, "request_perf_metrics", None),
        )
    return masked_rsp


def _has_direct_prompt_logprobs(res: object) -> bool:
    """Return True when ``res`` directly exposes a non-None ``prompt_logprobs`` attribute."""
    if res is None:
        return False
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict):
        if isinstance(res_dict.get("_result"), bytes):
            return res_dict.get("prompt_logprobs") is not None
        if "prompt_logprobs" in res_dict:
            return res_dict["prompt_logprobs"] is not None
        return False
    return getattr(res, "prompt_logprobs", None) is not None


def _requested_max_tokens(sampling_params: object) -> int:
    """The caller's own generation limit, counted like the worker's; 0 when it gave none."""
    max_tokens = getattr(sampling_params, "max_tokens", None)
    if max_tokens is None:
        return 0
    return max_tokens - len(getattr(sampling_params, "_decoder_output_token_prefix", ()))


def record_request_effective_max_tokens(
    worker: object, cid: int, effective_max_tokens: int
) -> None:
    """Populate worker-deduced max_tokens on an existing decoded stream state."""
    if effective_max_tokens <= 0:
        return
    worker_key = _worker_state_key(worker)
    with _GLOBAL_LOCK:
        state = _CLIENT_STREAM_STATE.get((worker_key, int(cid)))
        if state is not None and not state.max_tokens_emitted:
            state.effective_max_tokens = int(effective_max_tokens)


def _get_or_init_stream_state(
    worker_key: int,
    cid: int,
    worker: object,
) -> _ClientStreamState:
    """Fetch or lazily populate per-request publishing metadata for ``(worker_key, cid)``."""
    with _GLOBAL_LOCK:
        state = _CLIENT_STREAM_STATE.get((worker_key, cid))
    if state is not None:
        if state.effective_max_tokens == 0 and not state.max_tokens_emitted:
            gen_res = _lookup_worker_result(worker, cid)
            gen_req = (
                getattr(gen_res, "_generation_request", None)
                if gen_res is not _UNTRACKED and gen_res is not None
                else None
            )
            eff_max = getattr(gen_req, "_wire_effective_max_tokens", None)
            if isinstance(eff_max, int) and not isinstance(eff_max, bool) and eff_max > 0:
                with _GLOBAL_LOCK:
                    if not state.max_tokens_emitted:
                        state.effective_max_tokens = eff_max
        return state

    is_beam = False
    is_streaming = False
    prompt_len = 0
    effective_max_tokens = 0
    requested_max_tokens = 0
    prompt_embeds_identity = None
    ctx_schedule_style = None
    gen_res = _lookup_worker_result(worker, cid)
    if gen_res is not _UNTRACKED and gen_res is not None:
        sp = getattr(gen_res, "sampling_params", None)
        if sp is not None:
            is_beam = bool(getattr(sp, "use_beam_search", False))
            requested_max_tokens = _requested_max_tokens(sp)
        is_streaming = bool(getattr(gen_res, "_streaming", False))
        gen_req = getattr(gen_res, "_generation_request", None)
        if gen_req is not None:
            gen_pe = getattr(gen_req, "prompt_embeds", None)
            gen_dp = getattr(gen_req, "disaggregated_params", None)
            ctx_schedule_style, prompt_embeds_identity = _extract_ctx_handoff_state(gen_dp, gen_pe)
            eff_max = getattr(gen_req, "_wire_effective_max_tokens", None)
            if isinstance(eff_max, int) and not isinstance(eff_max, bool) and eff_max > 0:
                effective_max_tokens = eff_max
            p_len = getattr(gen_req, "prompt_len", None)
            if isinstance(p_len, int) and not isinstance(p_len, bool):
                prompt_len = p_len
            else:
                try:
                    p_ids = getattr(gen_req, "prompt_token_ids", None)
                except RuntimeError:
                    p_ids = None
                if p_ids is not None:
                    try:
                        prompt_len = len(p_ids)
                    except TypeError:
                        prompt_len = 0
    state = _ClientStreamState(
        is_beam=is_beam,
        is_streaming=is_streaming,
        prompt_len=prompt_len,
        effective_max_tokens=effective_max_tokens,
        requested_max_tokens=requested_max_tokens,
        prompt_embeds_identity=prompt_embeds_identity,
        ctx_schedule_style=ctx_schedule_style,
    )
    with _GLOBAL_LOCK:
        existing = _CLIENT_STREAM_STATE.get((worker_key, cid))
        if existing is not None:
            return existing
        _CLIENT_STREAM_STATE[(worker_key, cid)] = state
        return state


def _extract_response_token_counts(res: object) -> list[tuple[int, int]]:
    """Return ``[(seq_num, num_tokens), ...]`` for a response without deserializing C++ bytes."""
    if res is None:
        return []
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
        out_toks = res_dict.get("output_token_ids")
        if out_toks is None:
            return []
        base_seq = int(res_dict.get("sequence_index", 0) or 0)
    else:
        out_toks = getattr(res, "output_token_ids", None)
        if not out_toks:
            return []
        base_seq = int(getattr(res, "sequence_index", 0) or 0)
    if not out_toks:
        return []
    num_seqs = len(out_toks)
    counts: list[tuple[int, int]] = []
    for s_idx, seq_toks in enumerate(out_toks):
        seq_num = s_idx if num_seqs > 1 else base_seq
        counts.append((seq_num, len(seq_toks)))
    return counts


def _extract_frame_token_updates(
    smsg_bytes: bytes,
    target_cids: set[int],
    beam_cids: Optional[set[int]],
    prior_tokens: Mapping[tuple[int, int], int],
) -> list[tuple[int, int, int]]:
    """Extract cumulative ``(cid, seq_num, new_total)`` updates from an encoded ServerMessage.

    Used for serialized C++ streaming ``LlmResult`` batches so ``worker_publish_responses``
    never calls ``deserialize()`` ahead of ``encode_step_responses_bytes`` (keeping C++
    ``encode_step_fast`` zero-deserialize) while still advancing per-sequence token counts
    for subsequent streaming chunks and ``SEQ_FINAL`` ``FinalInfo.usage``.
    """
    if not target_cids or not smsg_bytes:
        return []
    smsg = pb.session_pb2.ServerMessage()
    smsg.ParseFromString(smsg_bytes)
    if smsg.WhichOneof("payload") != "frame":
        return []
    frame = smsg.frame
    n = int(frame.n_rows)
    if n <= 0:
        return []
    if len(frame.handle) != n * 8 or len(frame.token_offsets) != (n + 1) * 4:
        return []
    handles = struct.unpack(f"<{n}Q", frame.handle)
    seqs = struct.unpack(f"<{n}I", frame.seq) if frame.seq and len(frame.seq) == n * 4 else None
    tok_offs = struct.unpack(f"<{n + 1}I", frame.token_offsets)
    finishes = frame.finish if len(frame.finish) == n else None
    running: dict[tuple[int, int], int] = {}
    updates: list[tuple[int, int, int]] = []
    ctx_done_code = int(pb.common_pb2.FINISH_REASON_CONTEXT_DONE)
    for i in range(n):
        cid = int(handles[i])
        if cid not in target_cids:
            continue
        if finishes is not None and finishes[i] == ctx_done_code:
            continue
        seq_num = int(seqs[i]) if seqs is not None else 0
        n_toks = int(tok_offs[i + 1]) - int(tok_offs[i])
        key_cs = (cid, seq_num)
        if beam_cids is not None and cid in beam_cids:
            new_total = n_toks
        else:
            prev = running.get(key_cs, prior_tokens.get(key_cs, 0))
            new_total = prev + n_toks
        running[key_cs] = new_total
        updates.append((cid, seq_num, new_total))
    return updates


def _release_frame_exports(smsg_bytes: bytes) -> None:
    """Release encoder tensor exports embedded in an unsent ServerMessage frame."""
    if not smsg_bytes:
        return
    smsg = pb.session_pb2.ServerMessage()
    try:
        smsg.ParseFromString(smsg_bytes)
    except DecodeError as exc:
        logger.warning("Could not parse unsent ServerMessage frame for export release: %s", exc)
        return
    if smsg.WhichOneof("payload") != "frame":
        return
    for tensor_handle in external_tensor_handles_in(smsg.frame):
        release_external_tensor_handle(tensor_handle)


def _is_context_done_response(res: object) -> bool:
    """Return True when ``res`` is a context_only handoff result without decoding tokens."""
    if res is None:
        return False
    res_dict = getattr(res, "__dict__", None)
    if isinstance(res_dict, dict) and isinstance(res_dict.get("_result"), bytes):
        return res_dict.get("context_phase_params") is not None
    return getattr(res, "context_phase_params", None) is not None


def _encode_lane_bytes(
    lane_rsps: Sequence[object],
    *,
    frame_seq: int,
    iter_num: int,
    emit_time_ns: int,
    prompt_token_ids_by_client: Optional[Mapping[int, Sequence[int]]],
    first_gen_token_by_client: Optional[Mapping[int | tuple[int, int], int]],
    suppress_ctx_chunks_cids: Optional[set[int]],
    beam_cids: Optional[set[int]],
    streaming_cids: Optional[set[int]],
    prompt_len_by_client: Optional[Mapping[int, int]],
    effective_max_tokens_by_client: Optional[Mapping[int, tuple[int, bool]]] = None,
    prior_token_counts: Optional[Mapping[tuple[int, int], int]],
    prompt_embeds_by_client: Optional[Mapping[int, object]] = None,
    schedule_style_by_client: Optional[Mapping[int, object]] = None,
    max_inline_bytes: Optional[int] = None,
) -> tuple[bytes, list[ProtoMessage]]:
    """Encode one lane into ServerMessage bytes, returning ``(bytes, written_shm_locs)``."""
    extra_kwargs: dict[str, object] = {}
    if max_inline_bytes is not None:
        extra_kwargs["max_inline_bytes"] = max_inline_bytes
    shm_token = get_worker_response_shm_token()
    with wc.use_shm_token(shm_token), capture_untracked_shm() as captured_shm:
        smsg_bytes = encode_step_responses_bytes(
            lane_rsps,
            frame_seq=frame_seq,
            iter_first=iter_num,
            iter_last=iter_num,
            emit_time_ns=emit_time_ns,
            prompt_token_ids_by_client=prompt_token_ids_by_client or None,
            first_gen_token_by_client=first_gen_token_by_client or None,
            suppress_ctx_chunks_cids=suppress_ctx_chunks_cids or None,
            beam_cids=beam_cids or None,
            streaming_cids=streaming_cids or None,
            prompt_len_by_client=prompt_len_by_client or None,
            effective_max_tokens_by_client=effective_max_tokens_by_client or None,
            prior_token_counts=prior_token_counts or None,
            prompt_embeds_by_client=prompt_embeds_by_client or None,
            schedule_style_by_client=schedule_style_by_client or None,
            **extra_kwargs,
        )
        return smsg_bytes, list(captured_shm)


def _rollback_encode_counters_locked(lane_seqs: Mapping[int, int], iter_num: int) -> None:
    """Revert lane frame sequences and iteration counter under ``_GLOBAL_LOCK``."""
    global _WORKER_ITER_COUNTER
    for fid, seq in lane_seqs.items():
        if _WORKER_FRAME_SEQ.get(fid) == seq:
            if seq <= 1:
                _WORKER_FRAME_SEQ.pop(fid, None)
            else:
                _WORKER_FRAME_SEQ[fid] = seq - 1
    if _WORKER_ITER_COUNTER == iter_num:
        _WORKER_ITER_COUNTER = iter_num - 1


def record_pickle_published_responses(
    worker: object,
    responses: Sequence[object],
) -> None:
    """Advance streaming token counts after a pickle-fallback batch is published.

    In ``auto`` mode a streaming request can publish earlier chunks over protobuf, fall back to
    pickle on a middle chunk, and resume protobuf on a later chunk. Advancing
    ``_ClientStreamState.emitted_tokens`` for delivered non-final streaming chunks keeps
    subsequent ``token_range`` offsets and ``FinalInfo.usage.completion_tokens`` accurate.
    """
    if not responses:
        return
    helpers = _get_publish_helpers()
    ErrorResponse = helpers.error_response_cls
    PackedResponses = helpers.packed_responses_cls

    # Pre-scan terminal responses so clients retired in this batch (whose wire state was
    # cleared by _pop_result) do not have stale stream state recreated.
    done_cids: set[int] = set()
    active_items: list[tuple[int, object, bool]] = []
    for rsp in responses:
        if isinstance(rsp, PackedResponses):
            continue
        raw_cid = getattr(rsp, "client_id", None)
        if raw_cid is None:
            continue
        cid = int(raw_cid)
        if isinstance(rsp, ErrorResponse):
            done_cids.add(cid)
            continue
        inner_rsp = getattr(rsp, "_response", rsp)
        has_error_fn = getattr(inner_rsp, "has_error", None)
        if callable(has_error_fn) and bool(has_error_fn()):
            done_cids.add(cid)
            continue
        inner_res = getattr(inner_rsp, "result", None)
        if inner_res is None:
            continue
        res_dict = getattr(inner_res, "__dict__", None)
        is_serialized_cpp = isinstance(res_dict, dict) and isinstance(
            res_dict.get("_result"), bytes
        )
        if type(inner_res) is helpers.llm_result_cls or is_serialized_cpp:
            assert isinstance(res_dict, dict)
            is_final_flag = bool(res_dict.get("is_final", False))
            is_req_done = bool(res_dict.get("is_request_done", is_final_flag))
        else:
            is_final_flag = bool(getattr(inner_res, "is_final", False))
            is_req_done = bool(getattr(inner_res, "is_request_done", is_final_flag))
        if is_final_flag or is_req_done:
            done_cids.add(cid)
            continue
        active_items.append((cid, inner_res, is_serialized_cpp))

    if not active_items:
        return

    for cid, inner_res, is_serialized_cpp in active_items:
        if cid in done_cids:
            continue
        existing_key = _worker_state_key(worker, create=False)
        with _GLOBAL_LOCK:
            stream_state = _CLIENT_STREAM_STATE.get((existing_key, cid))
        if stream_state is None:
            gen_res = _lookup_worker_result(worker, cid)
            if gen_res is _UNTRACKED or gen_res is None:
                continue
            if not bool(getattr(gen_res, "_streaming", False)):
                continue
            worker_key = _worker_state_key(worker)
            stream_state = _get_or_init_stream_state(worker_key, cid, worker)
        else:
            worker_key = existing_key
        if not stream_state.is_streaming:
            continue
        if _is_context_done_response(inner_res):
            continue
        tok_counts = _extract_response_token_counts(inner_res)
        if not tok_counts and is_serialized_cpp:
            inspected = _inspect_result_no_mutate(inner_res)
            if _is_context_done_response(inspected):
                continue
            tok_counts = _extract_response_token_counts(inspected)
        if not tok_counts:
            continue
        with _GLOBAL_LOCK:
            st = _CLIENT_STREAM_STATE.get((worker_key, cid))
            if st is not None:
                for seq_num, n_toks in tok_counts:
                    if st.is_beam:
                        st.emitted_tokens[seq_num] = n_toks
                    else:
                        st.emitted_tokens[seq_num] = st.emitted_tokens.get(seq_num, 0) + n_toks


def worker_publish_responses(
    worker: object,
    responses: Sequence[object],
    *,
    mode: str,
    enable_postproc: bool = False,
    fallback_responses_out: list[object] | None = None,
) -> bool:
    """Publish one batch of rank-0 responses as columnar ServerMessage frames, one per lane.

    Returns False when the batch must take the pickle path instead: ``mode`` is ``off``; ``auto``
    with postprocess workers; ``auto`` with a ``PackedResponses`` batch or a response whose
    disaggregated-serving state or tensor dtype has no serve_engine.v1 representation; a queue
    without an HMAC key in ``auto``; or a recoverable encode error in ``auto``. When falling back
    after response preparation (``_maybe_wrap_response``), any already-prepared responses are
    appended to ``fallback_responses_out`` (if supplied) so the caller can send them over pickle
    without re-wrapping or losing one-shot prompt logprobs. In ``strict`` mode postprocess workers
    and ``PackedResponses`` raise StrictProtoWireError, a response with unsupported state fails
    only its own request (an error response, and the request is aborted), and a queue without an
    HMAC key raises.
    """
    global _WORKER_ITER_COUNTER
    config = getattr(worker, "supervised_config", None)
    if config is not None:
        mode = "strict"
    if mode == "off":
        return False
    strict = mode == "strict"

    if enable_postproc:
        if strict:
            raise StrictProtoWireError(
                "Strict serve_engine ZMQ mode does not support postprocess workers "
                "(enable_postproc=True)"
            )
        if not responses:
            return True
        _bump_stat("pickle_fallbacks")
        return False

    if not responses:
        return True

    helpers = _get_publish_helpers()
    PackedResponses = helpers.packed_responses_cls
    for rsp in responses:
        if isinstance(rsp, PackedResponses):
            if strict:
                raise StrictProtoWireError(
                    "Strict serve_engine ZMQ mode does not support PackedResponses"
                )
            _bump_stat("pickle_fallbacks")
            return False

    if not strict:
        origins = getattr(worker, "_wire_request_origins", {})
        for rsp in responses:
            if (
                origins.get(getattr(rsp, "client_id", None)) is False
                or _unsupported_response_reason(worker, rsp) is not None
            ):
                _bump_stat("pickle_fallbacks")
                return False

    release_undelivered_response = helpers.release_undelivered_response
    _drop_refused_response = helpers.base_worker_mod._drop_refused_response
    _maybe_wrap_response = helpers.base_worker_mod._maybe_wrap_response
    ErrorResponse = helpers.error_response_cls
    ResponseWrapper = helpers.response_wrapper_cls
    frontend_lane_index = helpers.frontend_lane_index

    lanes = worker.frontend_result_queues
    num_lanes = len(lanes) if lanes is not None else 0
    if not strict and responses:
        # Check queue HMAC availability once per touched lane before mutating worker state
        # (_maybe_wrap_response / _pop_result) so an auto-mode pickle fallback sees untouched
        # responses and worker._results. Responses dropped by _drop_refused_response never
        # touch a queue and must not trigger an unnecessary fallback.
        refused_ids = getattr(worker, "_refused_client_ids", None)
        if lanes is not None:
            checked_lanes: set[int] = set()
            for r in responses:
                if (
                    not isinstance(r, ErrorResponse)
                    and refused_ids
                    and getattr(r, "client_id", None) in refused_ids
                ):
                    continue
                raw_cid = getattr(r, "client_id", None)
                r_cid = 0 if raw_cid is None else int(raw_cid)
                fid = frontend_lane_index(r_cid, num_lanes)
                if not (0 <= fid < num_lanes):
                    raise ValueError(
                        f"frontend lane index {fid} out of range for {num_lanes} lanes "
                        f"(client_id={r_cid})"
                    )
                if fid not in checked_lanes:
                    checked_lanes.add(fid)
                    q_obj = lanes[fid]
                    zmq_q = getattr(q_obj, "queue", q_obj)
                    if not getattr(zmq_q, "hmac_key", None):
                        _bump_stat("pickle_fallbacks")
                        return False
        else:
            has_publishable = any(
                isinstance(r, ErrorResponse)
                or not (refused_ids and getattr(r, "client_id", None) in refused_ids)
                for r in responses
            )
            if has_publishable:
                q_obj = worker.result_queue
                zmq_q = getattr(q_obj, "queue", q_obj)
                if not getattr(zmq_q, "hmac_key", None):
                    _bump_stat("pickle_fallbacks")
                    return False

    worker_key = _worker_state_key(worker)
    prepared_in_order: list[object] = []
    by_lane: dict[int, list[object]] = {}
    orig_by_lane: dict[int, list[object]] = {}
    released_orig_ids: set[int] = set()
    done_cids_by_lane: dict[int, list[int]] = {}
    prompt_lp_sent_by_lane: dict[int, list[tuple[int, int]]] = {}
    suppress_ctx_chunks_by_lane: dict[int, set[int]] = {}
    ctx_chunks_sent_by_lane: dict[int, list[tuple[int, tuple[int, int, int]]]] = {}
    batch_ctx_chunks_sent: dict[int, tuple[int, int, int]] = {}
    prompt_token_ids_by_client: dict[int, Sequence[int]] = {}
    first_gen_token_by_client: dict[int | tuple[int, int], int] = {}
    batch_prompt_lp_sent: set[tuple[int, int]] = set()
    beam_cids_by_lane: dict[int, set[int]] = {}
    streaming_cids_by_lane: dict[int, set[int]] = {}
    prompt_len_by_lane: dict[int, dict[int, int]] = {}
    effective_max_tokens_by_lane: dict[int, dict[int, tuple[int, bool]]] = {}
    prompt_embeds_by_lane: dict[int, dict[int, object]] = {}
    schedule_style_by_lane: dict[int, dict[int, object]] = {}
    prior_tokens_by_lane: dict[int, dict[tuple[int, int], int]] = {}
    token_updates_by_lane: dict[int, list[tuple[int, int, int]]] = {}
    deferred_tok_cids_by_lane: dict[int, set[int]] = {}
    batch_emitted_tokens: dict[tuple[int, int], int] = {}

    def _release_remaining_responses(items: Sequence[object]) -> None:
        for orig_item in items:
            if id(orig_item) in released_orig_ids:
                continue
            released_orig_ids.add(id(orig_item))
            try:
                release_undelivered_response(orig_item)
            except (KeyError, ValueError, TypeError, OSError, RuntimeError) as rel_exc:
                logger.warning(
                    "Could not release undelivered response during publish rollback: %s",
                    rel_exc,
                )

    try:
        for rsp in responses:
            if isinstance(rsp, ErrorResponse):
                wrapped = rsp
            elif _drop_refused_response(worker, rsp):
                released_orig_ids.add(id(rsp))
                dropped_cid = getattr(rsp, "client_id", None)
                if dropped_cid is not None:
                    with _GLOBAL_LOCK:
                        _clear_client_prompt_lp_state_locked(worker_key, dropped_cid)
                continue
            elif worker._has_background_error():
                try:
                    release_undelivered_response(rsp)
                finally:
                    released_orig_ids.add(id(rsp))
                wrapped = worker._create_error_response(rsp)
            elif strict and (reason := _unsupported_response_reason(worker, rsp)) is not None:
                try:
                    wrapped = _refuse_unsupported_response(worker, rsp, reason)
                finally:
                    released_orig_ids.add(id(rsp))
            elif rsp.has_error():
                wrapped = ErrorResponse(rsp.client_id, rsp.error_msg, rsp.request_id)
            else:
                wrapped = _maybe_wrap_response(worker, rsp)
            prepared_in_order.append(wrapped)

            raw_cid = getattr(wrapped, "client_id", None)
            cid = 0 if raw_cid is None else int(raw_cid)
            wrapper_lp = (
                getattr(wrapped, "logprobs", None) if hasattr(wrapped, "_response") else None
            )
            has_wrapper_prompt_lp = (
                getattr(wrapper_lp, "prompt", None) is not None if wrapper_lp is not None else False
            )
            inner_rsp = getattr(wrapped, "_response", wrapped)
            inner_res = getattr(inner_rsp, "result", None)
            has_direct_prompt_lp = _has_direct_prompt_logprobs(inner_res)
            if lanes is not None:
                fid = frontend_lane_index(cid, num_lanes)
                if not (0 <= fid < num_lanes):
                    raise ValueError(
                        f"frontend lane index {fid} out of range for {num_lanes} lanes "
                        f"(client_id={cid})"
                    )
            else:
                fid = 0

            stream_state = _get_or_init_stream_state(worker_key, cid, worker)
            if stream_state.is_beam:
                beam_cids_by_lane.setdefault(fid, set()).add(cid)
            if stream_state.is_streaming:
                streaming_cids_by_lane.setdefault(fid, set()).add(cid)
            if stream_state.prompt_len > 0:
                prompt_len_by_lane.setdefault(fid, {})[cid] = stream_state.prompt_len
            if stream_state.prompt_embeds_identity is not None:
                prompt_embeds_by_lane.setdefault(fid, {})[cid] = stream_state.prompt_embeds_identity
            if stream_state.ctx_schedule_style is not None:
                schedule_style_by_lane.setdefault(fid, {})[cid] = stream_state.ctx_schedule_style
            if stream_state.effective_max_tokens > 0 and not stream_state.max_tokens_emitted:
                # Admission can lower the recorded budget: the request's first response carries
                # the limit it runs with. The limit is clamped when the caller asked for more.
                admitted = getattr(inner_res, "admitted_max_tokens", None)
                limit = (
                    admitted
                    if isinstance(admitted, int) and admitted > 0
                    else stream_state.effective_max_tokens
                )
                effective_max_tokens_by_lane.setdefault(fid, {}).setdefault(
                    cid, (limit, stream_state.requested_max_tokens > limit)
                )

            if has_wrapper_prompt_lp or has_direct_prompt_lp:
                looked_up = _lookup_worker_result(worker, cid)
                gen_res = None if looked_up is _UNTRACKED else looked_up
                is_streaming = stream_state.is_streaming or bool(
                    getattr(gen_res, "_streaming", False)
                )
                inspected_res: object = None
                # For single-sequence (n <= 1, best_of <= 1) or beam search, sequence_index is always 0,
                # so avoid deserializing LlmResult._result bytes on streaming chunks 2+ to keep C++
                # encodeStepFast on its zero-deserialize fast path.
                single_seq = _is_single_sequence_result(looked_up)
                if single_seq:
                    seq_idx = 0
                else:
                    if inner_res is not None:
                        inspected_res = _inspect_result_no_mutate(inner_res)
                    seq_idx = (
                        int(getattr(inspected_res, "sequence_index", 0) or 0)
                        if inspected_res is not None
                        else 0
                    )
                with _GLOBAL_LOCK:
                    already_sent = (worker_key, cid, seq_idx) in _CLIENT_PROMPT_LP_SENT
                if is_streaming and (already_sent or (cid, seq_idx) in batch_prompt_lp_sent):
                    # Streaming prompt_logprobs are cached on base_worker and re-attached to every
                    # decode step, whereas the proxy's CompletionOutput retains prompt_logprobs after
                    # the first chunk for this sequence_index. Strip the redundant prompt logprobs
                    # (both wrapper_lp.prompt and direct res.prompt_logprobs) so chunks 2+ stay on
                    # the fast encode path without resending megabytes of prompt LPs.
                    if has_wrapper_prompt_lp:
                        wrapper_perf = getattr(wrapped, "request_perf_metrics", None)
                        if wrapper_perf:
                            wrapped = ResponseWrapper(inner_rsp, None, wrapper_perf)
                        else:
                            wrapped = inner_rsp
                    if has_direct_prompt_lp:
                        wrapped = _strip_direct_prompt_logprobs_view(
                            wrapped, inner_rsp, inner_res, ResponseWrapper
                        )
                else:
                    if has_wrapper_prompt_lp:
                        if gen_res is not None and cid not in prompt_token_ids_by_client:
                            gen_req = getattr(gen_res, "_generation_request", None)
                            if gen_req is not None:
                                try:
                                    p_ids = getattr(gen_req, "prompt_token_ids", None)
                                except RuntimeError:
                                    p_ids = None
                                if p_ids is not None:
                                    prompt_token_ids_by_client[cid] = p_ids
                        if is_streaming:
                            # Record the exact first generated token used by
                            # _compute_pytorch_prompt_logprobs when caching streaming prompt_logprobs
                            # (persisting across an auto-mode pickle fallback on chunk 1), falling back
                            # to sequence 0's first output token otherwise.
                            gen_res_first_tok = (
                                getattr(gen_res, "_cached_prompt_logprobs_first_token", None)
                                if gen_res is not None
                                else None
                            )
                            if gen_res_first_tok is not None:
                                cached_tok: int | None = int(gen_res_first_tok)
                                with _GLOBAL_LOCK:
                                    _CLIENT_FIRST_GEN_TOKEN[(worker_key, cid)] = cached_tok
                            else:
                                with _GLOBAL_LOCK:
                                    cached_tok = _CLIENT_FIRST_GEN_TOKEN.get((worker_key, cid))
                                if cached_tok is None and inner_res is not None:
                                    if inspected_res is None:
                                        inspected_res = _inspect_result_no_mutate(inner_res)
                                    out_toks = getattr(inspected_res, "output_token_ids", None)
                                    if out_toks and out_toks[0]:
                                        if seq_idx == 0:
                                            cached_tok = int(out_toks[0][0])
                                            with _GLOBAL_LOCK:
                                                _CLIENT_FIRST_GEN_TOKEN[(worker_key, cid)] = (
                                                    cached_tok
                                                )
                                        else:
                                            # When _cached_prompt_logprobs_first_token is absent and a
                                            # non-zero sequence arrives first, seq_idx's first token may
                                            # coincide with a top-k candidate of a seq-0-computed prompt
                                            # logprobs tail. Only bind it as (cid, seq_idx)'s target
                                            # when it does not contradict an unambiguous out-of-topk
                                            # entry.
                                            cand_tok = int(out_toks[0][0])
                                            plp_prompt = getattr(wrapper_lp, "prompt", None)
                                            last_entry = plp_prompt[-1] if plp_prompt else None
                                            if isinstance(last_entry, Mapping):
                                                if cand_tok in last_entry:
                                                    cand_entry = last_entry[cand_tok]
                                                    cand_rank = int(
                                                        getattr(cand_entry, "rank", 0) or 0
                                                    )
                                                    other_ranks = [
                                                        int(getattr(v, "rank", 0) or 0)
                                                        for k, v in last_entry.items()
                                                        if int(k) != cand_tok
                                                    ]
                                                    other_out_of_topk = any(
                                                        rk > len(last_entry) - 1
                                                        for rk in other_ranks
                                                    )
                                                    all_pos_ranks = [
                                                        int(getattr(v, "rank", 0) or 0)
                                                        for v in last_entry.values()
                                                        if int(getattr(v, "rank", 0) or 0) > 0
                                                    ]
                                                    has_dup_rank = len(all_pos_ranks) != len(
                                                        set(all_pos_ranks)
                                                    )
                                                    if not (
                                                        cand_rank > 0
                                                        and cand_rank <= len(last_entry) - 1
                                                        and (other_out_of_topk or has_dup_rank)
                                                    ):
                                                        first_gen_token_by_client[
                                                            (cid, seq_idx)
                                                        ] = cand_tok
                                            else:
                                                first_gen_token_by_client[(cid, seq_idx)] = cand_tok
                            if cached_tok is not None:
                                first_gen_token_by_client[cid] = cached_tok
                        elif inner_res is not None:
                            # Non-streaming requests do not cache prompt_logprobs across sequences: each
                            # sequence computes its trailing prompt_logprobs entry against its own first
                            # generated token, so record per-(cid, seq_idx) without touching the shared
                            # streaming cache.
                            if inspected_res is None:
                                inspected_res = _inspect_result_no_mutate(inner_res)
                            out_toks = getattr(inspected_res, "output_token_ids", None)
                            if out_toks and out_toks[0]:
                                first_gen_token_by_client[(cid, seq_idx)] = int(out_toks[0][0])
                    if is_streaming:
                        batch_prompt_lp_sent.add((cid, seq_idx))
                        prompt_lp_sent_by_lane.setdefault(fid, []).append((cid, seq_idx))

            lane_list = by_lane.get(fid)
            if lane_list is None:
                by_lane[fid] = [wrapped]
                orig_by_lane[fid] = [rsp]
            else:
                lane_list.append(wrapped)
                orig_by_lane[fid].append(rsp)

            # Defer dropping the worker's record until the lane's frame has been encoded and sent.
            res_dict = getattr(inner_res, "__dict__", None) if inner_res is not None else None
            is_serialized_cpp = isinstance(res_dict, dict) and isinstance(
                res_dict.get("_result"), bytes
            )
            if inner_res is None:
                is_final_flag = False
                is_seq_final_flag = False
                is_req_done = False
            elif type(inner_res) is helpers.llm_result_cls:
                assert isinstance(res_dict, dict)
                is_final_flag = bool(res_dict.get("is_final", False))
                if is_serialized_cpp:
                    is_seq_final_flag = bool(res_dict.get("is_sequence_final", False))
                else:
                    inner_cpp_res = res_dict.get("_result")
                    is_seq_final_flag = bool(
                        res_dict.get(
                            "is_sequence_final",
                            getattr(inner_cpp_res, "is_sequence_final", False)
                            if inner_cpp_res is not None
                            else False,
                        )
                    )
                is_req_done = bool(res_dict.get("is_request_done", is_final_flag))
            elif is_serialized_cpp:
                assert isinstance(res_dict, dict)
                is_final_flag = bool(res_dict.get("is_final", False))
                is_seq_final_flag = bool(res_dict.get("is_sequence_final", False))
                is_req_done = bool(res_dict.get("is_request_done", is_final_flag))
            else:
                is_final_flag = bool(getattr(inner_res, "is_final", False))
                is_seq_final_flag = bool(getattr(inner_res, "is_sequence_final", False))
                is_req_done = bool(getattr(inner_res, "is_request_done", is_final_flag))
            has_err = isinstance(wrapped, ErrorResponse) or (
                hasattr(wrapped, "has_error") and bool(wrapped.has_error())
            )
            is_done = has_err or is_req_done
            if not has_err and inner_res is not None:
                # Record cumulative prior token counts per (cid, seq) before this chunk for
                # streaming token_range / FinalInfo.usage accounting; committed only after send.
                # Never deserialize serialized C++ bytes ahead of encode_step_responses_bytes so
                # C++ encode_step_fast keeps its zero-deserialize fast path; for serialized C++
                # streaming results, seed prior_tokens from committed state and read emitted counts
                # back from the encoded frame columns after encode.
                if stream_state.is_streaming and not _is_context_done_response(inner_res):
                    tok_counts = _extract_response_token_counts(inner_res)
                    lane_prior = prior_tokens_by_lane.setdefault(fid, {})
                    if tok_counts:
                        lane_updates = token_updates_by_lane.setdefault(fid, [])
                        for seq_num, n_toks in tok_counts:
                            key_cs = (cid, seq_num)
                            if key_cs in batch_emitted_tokens:
                                prior_cnt = batch_emitted_tokens[key_cs]
                            else:
                                with _GLOBAL_LOCK:
                                    prior_cnt = stream_state.emitted_tokens.get(seq_num, 0)
                            if key_cs not in lane_prior:
                                lane_prior[key_cs] = prior_cnt
                            new_total = n_toks if stream_state.is_beam else (prior_cnt + n_toks)
                            batch_emitted_tokens[key_cs] = new_total
                            lane_updates.append((cid, seq_num, new_total))
                    elif is_serialized_cpp:
                        with _GLOBAL_LOCK:
                            for seq_num, committed_cnt in stream_state.emitted_tokens.items():
                                lane_prior.setdefault((cid, seq_num), committed_cnt)
                        deferred_tok_cids_by_lane.setdefault(fid, set()).add(cid)
                # On serialized C++ LlmResult, is_sequence_final lives inside _result bytes rather
                # than __dict__. For multi-sequence (n > 1 or best_of > 1 non-beam) requests, an
                # early-finishing sequence has is_final=False in __dict__ while is_sequence_final=True
                # in _result; only apply zero-deserialize ctx_chunks suppression to serialized results
                # when the request is known to be single-sequence or beam search.
                may_be_seq_final = is_serialized_cpp and not _is_single_sequence_request(
                    worker, cid
                )
                is_non_final = (
                    not is_final_flag
                    and not is_seq_final_flag
                    and not is_req_done
                    and not may_be_seq_final
                )
                if is_non_final:
                    ctx_stats = _read_ctx_chunk_stats_no_deserialize(inner_res)
                    if ctx_stats is not None:
                        with _GLOBAL_LOCK:
                            prev_committed = _CLIENT_CTX_CHUNKS_SENT.get((worker_key, cid))
                        if prev_committed == ctx_stats and cid not in batch_ctx_chunks_sent:
                            suppress_ctx_chunks_by_lane.setdefault(fid, set()).add(cid)
                        else:
                            if fid in suppress_ctx_chunks_by_lane:
                                suppress_ctx_chunks_by_lane[fid].discard(cid)
                            batch_ctx_chunks_sent[cid] = ctx_stats
                            ctx_chunks_sent_by_lane.setdefault(fid, []).append((cid, ctx_stats))
            if is_done:
                done_cids_by_lane.setdefault(fid, []).append(cid)
    except BaseException:
        _release_remaining_responses(responses)
        raise

    if not by_lane:
        return True

    with _GLOBAL_LOCK:
        _WORKER_ITER_COUNTER += 1
        iter_num = _WORKER_ITER_COUNTER
        lane_seqs: dict[int, int] = {}
        for fid in by_lane:
            seq = _WORKER_FRAME_SEQ.get(fid, 0) + 1
            _WORKER_FRAME_SEQ[fid] = seq
            lane_seqs[fid] = seq

    # Encode all touched lanes before sending any so an encoding error on a later lane
    # cleans up all written SHM segments without leaving earlier lanes half-published.
    encoded_lanes: list[tuple[int, bytes, list[ProtoMessage]]] = []
    current_written_shm: list[ProtoMessage] = []
    emit_ts = time.monotonic_ns()
    try:
        for fid, lane_rsps in by_lane.items():
            current_written_shm = []
            smsg_bytes: bytes | None = None
            written_shm: list[ProtoMessage] = []
            seq = lane_seqs[fid]
            lane_suppress = suppress_ctx_chunks_by_lane.get(fid)
            lane_beam = beam_cids_by_lane.get(fid)
            lane_streaming = streaming_cids_by_lane.get(fid)
            lane_prompt_len = prompt_len_by_lane.get(fid)
            lane_eff_max = effective_max_tokens_by_lane.get(fid)
            lane_prompt_embeds = prompt_embeds_by_lane.get(fid)
            lane_schedule_style = schedule_style_by_lane.get(fid)
            lane_prior = prior_tokens_by_lane.get(fid)
            try:
                smsg_bytes, written_shm = _encode_lane_bytes(
                    lane_rsps,
                    frame_seq=seq,
                    iter_num=iter_num,
                    emit_time_ns=emit_ts,
                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                    first_gen_token_by_client=first_gen_token_by_client or None,
                    suppress_ctx_chunks_cids=lane_suppress,
                    beam_cids=lane_beam,
                    streaming_cids=lane_streaming,
                    prompt_len_by_client=lane_prompt_len,
                    effective_max_tokens_by_client=lane_eff_max,
                    prior_token_counts=lane_prior,
                    prompt_embeds_by_client=lane_prompt_embeds,
                    schedule_style_by_client=lane_schedule_style,
                )
            except _RECOVERABLE_ENCODE_ERRORS as enc_exc:
                if not strict:
                    logger.warning(
                        "serve_engine.v1 auto mode falling back to pickle after lane %d "
                        "encode error: %s",
                        fid,
                        enc_exc,
                    )
                    with _GLOBAL_LOCK:
                        _rollback_encode_counters_locked(lane_seqs, iter_num)
                    for _enc_fid, _enc_bytes, enc_shm in encoded_lanes:
                        if enc_shm:
                            unlink_untracked_shm(enc_shm)
                    _bump_stat("pickle_fallbacks")
                    if fallback_responses_out is not None:
                        fallback_responses_out.extend(prepared_in_order)
                    return False

                # Strict mode: on OSError (e.g. /dev/shm ENOSPC), try once to inline the whole
                # lane under the bounded frame size cap before isolating individual responses.
                inline_retried = False
                if isinstance(enc_exc, OSError):
                    try:
                        retry_bytes, retry_shm = _encode_lane_bytes(
                            lane_rsps,
                            frame_seq=seq,
                            iter_num=iter_num,
                            emit_time_ns=emit_ts,
                            prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                            first_gen_token_by_client=first_gen_token_by_client or None,
                            suppress_ctx_chunks_cids=lane_suppress,
                            beam_cids=lane_beam,
                            streaming_cids=lane_streaming,
                            prompt_len_by_client=lane_prompt_len,
                            effective_max_tokens_by_client=lane_eff_max,
                            prior_token_counts=lane_prior,
                            prompt_embeds_by_client=lane_prompt_embeds,
                            schedule_style_by_client=lane_schedule_style,
                            max_inline_bytes=_STRICT_INLINE_RETRY_MAX_BYTES,
                        )
                        if len(retry_bytes) > _STRICT_INLINE_RETRY_MAX_BYTES:
                            if retry_shm:
                                unlink_untracked_shm(retry_shm)
                            raise ValueError(
                                "Strict serve_engine inline retry exceeded frame size cap"
                            )
                        smsg_bytes, written_shm = retry_bytes, retry_shm
                        inline_retried = True
                        logger.warning(
                            "serve_engine.v1 strict mode fell back to inline encoding on lane %d "
                            "after SHM/I/O error (%d bytes): %s",
                            fid,
                            len(smsg_bytes),
                            enc_exc,
                        )
                    except _RECOVERABLE_ENCODE_ERRORS as retry_exc:
                        logger.error(
                            "serve_engine.v1 strict mode inline retry failed on lane %d "
                            "(initial error: %s; retry error: %s)",
                            fid,
                            enc_exc,
                            retry_exc,
                        )

                if not inline_retried:
                    # Strict mode: isolate the failing response(s) in this lane and fail only
                    # those requests with ErrorResponse so healthy siblings in the same batch
                    # are still published.
                    def _purge_isolated_lane_tracking(bad_cids: set[int]) -> None:
                        if fid in prompt_lp_sent_by_lane:
                            prompt_lp_sent_by_lane[fid] = [
                                k for k in prompt_lp_sent_by_lane[fid] if k[0] not in bad_cids
                            ]
                        if fid in ctx_chunks_sent_by_lane:
                            ctx_chunks_sent_by_lane[fid] = [
                                k for k in ctx_chunks_sent_by_lane[fid] if k[0] not in bad_cids
                            ]
                        if fid in token_updates_by_lane:
                            token_updates_by_lane[fid] = [
                                k for k in token_updates_by_lane[fid] if k[0] not in bad_cids
                            ]
                        if fid in deferred_tok_cids_by_lane:
                            deferred_tok_cids_by_lane[fid].difference_update(bad_cids)

                    lane_orig_rsps = orig_by_lane[fid]
                    orig_by_wrapped_id = {
                        id(wrapped_item): orig_item
                        for wrapped_item, orig_item in zip(lane_rsps, lane_orig_rsps)
                    }

                    def _isolate_item(orig_item: object, reason: str) -> object:
                        target_orig = orig_by_wrapped_id.get(id(orig_item), orig_item)
                        try:
                            err_rsp = _refuse_unsupported_response(worker, target_orig, reason)
                        finally:
                            released_orig_ids.add(id(orig_item))
                            released_orig_ids.add(id(target_orig))
                        err_cid = getattr(err_rsp, "client_id", None)
                        if err_cid is not None:
                            err_cid_i = int(err_cid)
                            isolated_bad_cids.add(err_cid_i)
                            done_cids = done_cids_by_lane.setdefault(fid, [])
                            if err_cid_i not in done_cids:
                                done_cids.append(err_cid_i)
                        return err_rsp

                    repaired_rsps: list[object] = []
                    repaired_probe_sizes: list[int] = []
                    isolated_bad_cids: set[int] = set()
                    is_os_error = isinstance(enc_exc, OSError)
                    probe_inline_cap = _STRICT_INLINE_RETRY_MAX_BYTES if is_os_error else None
                    for wrapped_item, orig_item in zip(lane_rsps, lane_orig_rsps):
                        try:
                            probe_bytes, probe_shm = _encode_lane_bytes(
                                [wrapped_item],
                                frame_seq=seq,
                                iter_num=iter_num,
                                emit_time_ns=emit_ts,
                                prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                first_gen_token_by_client=first_gen_token_by_client or None,
                                suppress_ctx_chunks_cids=lane_suppress,
                                beam_cids=lane_beam,
                                streaming_cids=lane_streaming,
                                prompt_len_by_client=lane_prompt_len,
                                effective_max_tokens_by_client=lane_eff_max,
                                prior_token_counts=lane_prior,
                                prompt_embeds_by_client=lane_prompt_embeds,
                                schedule_style_by_client=lane_schedule_style,
                                max_inline_bytes=probe_inline_cap,
                            )
                            if probe_shm:
                                unlink_untracked_shm(probe_shm)
                            if (
                                probe_inline_cap is not None
                                and len(probe_bytes) > _STRICT_INLINE_RETRY_MAX_BYTES
                            ):
                                raise ValueError("frame size limit exceeded")
                            repaired_rsps.append(wrapped_item)
                            repaired_probe_sizes.append(len(probe_bytes))
                        except _RECOVERABLE_ENCODE_ERRORS as item_exc:
                            if isinstance(item_exc, OSError):
                                logger.error(
                                    "Strict serve_engine ZMQ response encode OSError for "
                                    "request %s: %s",
                                    getattr(orig_item, "client_id", None),
                                    item_exc,
                                )
                                reason = "shared memory or I/O error"
                            else:
                                reason = str(item_exc)
                            repaired_rsps.append(_isolate_item(orig_item, reason))
                            repaired_probe_sizes.append(0)

                    def _dedup_isolated_rows(
                        items: list[object], bad_cids: set[int]
                    ) -> list[object]:
                        """Drop earlier non-error rows for any client_id isolated in this lane."""
                        if not bad_cids:
                            return items
                        kept: list[object] = []
                        seen_err_cids: set[int] = set()
                        for cur_item in items:
                            cur_cid = getattr(cur_item, "client_id", None)
                            if cur_cid is None:
                                kept.append(cur_item)
                                continue
                            cur_cid_i = int(cur_cid)
                            if cur_cid_i not in bad_cids:
                                kept.append(cur_item)
                            elif isinstance(cur_item, ErrorResponse):
                                if cur_cid_i not in seen_err_cids:
                                    seen_err_cids.add(cur_cid_i)
                                    kept.append(cur_item)
                            else:
                                target_orig = orig_by_wrapped_id.get(id(cur_item), cur_item)
                                if id(target_orig) not in released_orig_ids:
                                    released_orig_ids.add(id(cur_item))
                                    released_orig_ids.add(id(target_orig))
                                    try:
                                        release_undelivered_response(target_orig)
                                    except (
                                        KeyError,
                                        ValueError,
                                        TypeError,
                                        OSError,
                                        RuntimeError,
                                    ) as rel_exc:
                                        logger.warning(
                                            "Could not release deduplicated response exports: %s",
                                            rel_exc,
                                        )
                        return kept

                    if not isolated_bad_cids and not is_os_error:
                        raise

                    if is_os_error:
                        # On OSError, avoid re-attempting the failing SHM path and instead fit
                        # the repaired lane under _STRICT_INLINE_RETRY_MAX_BYTES, isolating only
                        # the largest non-error responses until healthy siblings fit inline.
                        while True:
                            candidate_rsps = _dedup_isolated_rows(repaired_rsps, isolated_bad_cids)
                            _purge_isolated_lane_tracking(isolated_bad_cids)
                            try:
                                retry_bytes, retry_shm = _encode_lane_bytes(
                                    candidate_rsps,
                                    frame_seq=seq,
                                    iter_num=iter_num,
                                    emit_time_ns=emit_ts,
                                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                    first_gen_token_by_client=first_gen_token_by_client or None,
                                    suppress_ctx_chunks_cids=lane_suppress,
                                    beam_cids=lane_beam,
                                    streaming_cids=lane_streaming,
                                    prompt_len_by_client=lane_prompt_len,
                                    effective_max_tokens_by_client=lane_eff_max,
                                    prior_token_counts=lane_prior,
                                    prompt_embeds_by_client=lane_prompt_embeds,
                                    schedule_style_by_client=lane_schedule_style,
                                    max_inline_bytes=_STRICT_INLINE_RETRY_MAX_BYTES,
                                )
                                if len(retry_bytes) <= _STRICT_INLINE_RETRY_MAX_BYTES:
                                    smsg_bytes, written_shm = retry_bytes, retry_shm
                                    break
                                if retry_shm:
                                    unlink_untracked_shm(retry_shm)
                            except _RECOVERABLE_ENCODE_ERRORS as retry_exc:
                                logger.warning(
                                    "serve_engine.v1 strict mode repaired inline encode failed "
                                    "on lane %d: %s",
                                    fid,
                                    retry_exc,
                                )
                            # Pick the largest remaining non-error item (preferring later index on
                            # ties) to isolate so smaller healthy siblings stay deliverable.
                            victim_idx = -1
                            victim_size = -1
                            for idx, cur_item in enumerate(repaired_rsps):
                                if isinstance(cur_item, ErrorResponse):
                                    continue
                                cur_cid = getattr(cur_item, "client_id", None)
                                if cur_cid is not None and int(cur_cid) in isolated_bad_cids:
                                    continue
                                item_size = repaired_probe_sizes[idx]
                                if item_size >= victim_size:
                                    victim_size = item_size
                                    victim_idx = idx
                            if victim_idx < 0:
                                smsg_bytes, written_shm = _encode_lane_bytes(
                                    candidate_rsps,
                                    frame_seq=seq,
                                    iter_num=iter_num,
                                    emit_time_ns=emit_ts,
                                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                    first_gen_token_by_client=first_gen_token_by_client or None,
                                    suppress_ctx_chunks_cids=lane_suppress,
                                    beam_cids=lane_beam,
                                    streaming_cids=lane_streaming,
                                    prompt_len_by_client=lane_prompt_len,
                                    effective_max_tokens_by_client=lane_eff_max,
                                    prior_token_counts=lane_prior,
                                    prompt_embeds_by_client=lane_prompt_embeds,
                                    schedule_style_by_client=lane_schedule_style,
                                )
                                break
                            repaired_rsps[victim_idx] = _isolate_item(
                                lane_orig_rsps[victim_idx],
                                "shared memory or frame size limit exceeded",
                            )
                            repaired_probe_sizes[victim_idx] = 0
                    else:
                        repaired_rsps = _dedup_isolated_rows(repaired_rsps, isolated_bad_cids)
                        _purge_isolated_lane_tracking(isolated_bad_cids)
                        try:
                            smsg_bytes, written_shm = _encode_lane_bytes(
                                repaired_rsps,
                                frame_seq=seq,
                                iter_num=iter_num,
                                emit_time_ns=emit_ts,
                                prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                first_gen_token_by_client=first_gen_token_by_client or None,
                                suppress_ctx_chunks_cids=lane_suppress,
                                beam_cids=lane_beam,
                                streaming_cids=lane_streaming,
                                prompt_len_by_client=lane_prompt_len,
                                effective_max_tokens_by_client=lane_eff_max,
                                prior_token_counts=lane_prior,
                                prompt_embeds_by_client=lane_prompt_embeds,
                                schedule_style_by_client=lane_schedule_style,
                            )
                        except OSError as repaired_os_exc:
                            logger.warning(
                                "serve_engine.v1 strict mode retrying repaired lane %d inline after "
                                "SHM/I/O error: %s",
                                fid,
                                repaired_os_exc,
                            )
                            try:
                                retry_bytes, retry_shm = _encode_lane_bytes(
                                    repaired_rsps,
                                    frame_seq=seq,
                                    iter_num=iter_num,
                                    emit_time_ns=emit_ts,
                                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                    first_gen_token_by_client=first_gen_token_by_client or None,
                                    suppress_ctx_chunks_cids=lane_suppress,
                                    beam_cids=lane_beam,
                                    streaming_cids=lane_streaming,
                                    prompt_len_by_client=lane_prompt_len,
                                    effective_max_tokens_by_client=lane_eff_max,
                                    prior_token_counts=lane_prior,
                                    prompt_embeds_by_client=lane_prompt_embeds,
                                    schedule_style_by_client=lane_schedule_style,
                                    max_inline_bytes=_STRICT_INLINE_RETRY_MAX_BYTES,
                                )
                                if len(retry_bytes) > _STRICT_INLINE_RETRY_MAX_BYTES:
                                    if retry_shm:
                                        unlink_untracked_shm(retry_shm)
                                    raise ValueError("frame size limit exceeded")
                                smsg_bytes, written_shm = retry_bytes, retry_shm
                            except _RECOVERABLE_ENCODE_ERRORS as final_exc:
                                logger.error(
                                    "serve_engine.v1 strict mode isolating remaining responses on "
                                    "lane %d after repaired inline retry failed: %s",
                                    fid,
                                    final_exc,
                                )
                                all_err_rsps: list[object] = []
                                for cur_item in repaired_rsps:
                                    if isinstance(cur_item, ErrorResponse):
                                        all_err_rsps.append(cur_item)
                                    else:
                                        all_err_rsps.append(
                                            _isolate_item(
                                                cur_item,
                                                "shared memory or frame size limit exceeded",
                                            )
                                        )
                                all_err_rsps = _dedup_isolated_rows(all_err_rsps, isolated_bad_cids)
                                _purge_isolated_lane_tracking(isolated_bad_cids)
                                smsg_bytes, written_shm = _encode_lane_bytes(
                                    all_err_rsps,
                                    frame_seq=seq,
                                    iter_num=iter_num,
                                    emit_time_ns=emit_ts,
                                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                                    first_gen_token_by_client=first_gen_token_by_client or None,
                                    suppress_ctx_chunks_cids=lane_suppress,
                                    beam_cids=lane_beam,
                                    streaming_cids=lane_streaming,
                                    prompt_len_by_client=lane_prompt_len,
                                    effective_max_tokens_by_client=lane_eff_max,
                                    prior_token_counts=lane_prior,
                                    prompt_embeds_by_client=lane_prompt_embeds,
                                    schedule_style_by_client=lane_schedule_style,
                                )
            current_written_shm = written_shm
            if smsg_bytes is None:
                raise RuntimeError(f"No response frame was encoded for lane {fid}")
            deferred_cids = deferred_tok_cids_by_lane.get(fid)
            if deferred_cids:
                deferred_updates = _extract_frame_token_updates(
                    smsg_bytes,
                    deferred_cids,
                    lane_beam,
                    lane_prior or {},
                )
                if deferred_updates:
                    token_updates_by_lane.setdefault(fid, []).extend(deferred_updates)
            encoded_lanes.append((fid, smsg_bytes, written_shm))
            current_written_shm = []
    except BaseException:
        with _GLOBAL_LOCK:
            _rollback_encode_counters_locked(lane_seqs, iter_num)
            for done_cids in done_cids_by_lane.values():
                for cid in done_cids:
                    _clear_client_prompt_lp_state_locked(worker_key, cid)
        for _fid, _smsg_bytes, written_shm in encoded_lanes:
            if written_shm:
                unlink_untracked_shm(written_shm)
        if current_written_shm:
            unlink_untracked_shm(current_written_shm)
        for lane_orig_rsps in orig_by_lane.values():
            _release_remaining_responses(lane_orig_rsps)
        raise

    any_lane_sent = False
    for idx, (fid, smsg_bytes, written_shm) in enumerate(encoded_lanes):
        sent = 0
        delivered_flag = [False]
        prev_delivered_flag = getattr(_SEND_DELIVERED, "flag", None)
        _SEND_DELIVERED.flag = delivered_flag
        try:
            target_q = lanes[fid] if lanes is not None else worker.result_queue
            sent = send_raw_proto(
                target_q,
                ChannelTag.SERVER_MESSAGE,
                fid,
                smsg_bytes,
                strict=strict,
                **({"timeout_ms": config.bounded_send_timeout_ms} if config is not None else {}),
            )
        except BaseException:
            lane_delivered = sent != 0 or delivered_flag[0]
            unsent_lanes = encoded_lanes[idx + 1 :] if lane_delivered else encoded_lanes[idx:]
            with _GLOBAL_LOCK:
                for rem_fid, _rem_bytes, _rem_shm in unsent_lanes:
                    rem_seq = lane_seqs[rem_fid]
                    if _WORKER_FRAME_SEQ.get(rem_fid) == rem_seq:
                        if rem_seq <= 1:
                            _WORKER_FRAME_SEQ.pop(rem_fid, None)
                        else:
                            _WORKER_FRAME_SEQ[rem_fid] = rem_seq - 1
                if not any_lane_sent and not lane_delivered and _WORKER_ITER_COUNTER == iter_num:
                    _WORKER_ITER_COUNTER = iter_num - 1
                for rem_fid, _rem_bytes, _rem_shm in encoded_lanes[idx:]:
                    for cid in done_cids_by_lane.get(rem_fid, ()):
                        _clear_client_prompt_lp_state_locked(worker_key, cid)
            for _rem_fid, rem_bytes, rem_shm in unsent_lanes:
                if rem_shm:
                    unlink_untracked_shm(rem_shm)
                _release_frame_exports(rem_bytes)
            raise
        finally:
            _SEND_DELIVERED.flag = prev_delivered_flag
        if sent == 0:
            done_cids = done_cids_by_lane.get(fid, ())
            logger.warning(
                "Failed to publish serve_engine frame on lane %d (sent == 0); "
                "rolling back sequence and cleaning up %d done client(s).",
                fid,
                len(done_cids),
            )
            with _GLOBAL_LOCK:
                fid_seq = lane_seqs[fid]
                if _WORKER_FRAME_SEQ.get(fid) == fid_seq:
                    if fid_seq <= 1:
                        _WORKER_FRAME_SEQ.pop(fid, None)
                    else:
                        _WORKER_FRAME_SEQ[fid] = fid_seq - 1
                if (
                    not any_lane_sent
                    and idx == len(encoded_lanes) - 1
                    and _WORKER_ITER_COUNTER == iter_num
                ):
                    _WORKER_ITER_COUNTER = iter_num - 1
                for cid in done_cids:
                    _clear_client_prompt_lp_state_locked(worker_key, cid)
            if written_shm:
                unlink_untracked_shm(written_shm)
            _release_frame_exports(smsg_bytes)
            pop_result = getattr(worker, "_pop_result", None)
            if callable(pop_result):
                for cid in done_cids:
                    pop_result(cid)
            continue
        any_lane_sent = True
        sent_lp_keys = prompt_lp_sent_by_lane.get(fid, ())
        sent_ctx_chunks = ctx_chunks_sent_by_lane.get(fid, ())
        sent_tok_updates = token_updates_by_lane.get(fid, ())
        sent_eff_max = effective_max_tokens_by_lane.get(fid, ())
        done_cids = done_cids_by_lane.get(fid, ())
        if sent_lp_keys or sent_ctx_chunks or sent_tok_updates or sent_eff_max or done_cids:
            with _GLOBAL_LOCK:
                for lp_cid, lp_seq_idx in sent_lp_keys:
                    _CLIENT_PROMPT_LP_SENT.add((worker_key, lp_cid, lp_seq_idx))
                for ctx_cid, ctx_triple in sent_ctx_chunks:
                    _CLIENT_CTX_CHUNKS_SENT[(worker_key, ctx_cid)] = ctx_triple
                for tok_cid, tok_seq, new_total in sent_tok_updates:
                    st = _CLIENT_STREAM_STATE.get((worker_key, tok_cid))
                    if st is not None:
                        st.emitted_tokens[tok_seq] = new_total
                for eff_cid in sent_eff_max:
                    st = _CLIENT_STREAM_STATE.get((worker_key, eff_cid))
                    if st is not None:
                        st.max_tokens_emitted = True
                for cid in done_cids:
                    _clear_client_prompt_lp_state_locked(worker_key, cid)
        for cid in done_cids:
            worker._pop_result(cid)
    return True
