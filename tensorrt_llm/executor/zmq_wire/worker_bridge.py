# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rank-0 worker's side of trtllm.engine.v1 over the executor's ZeroMQ queues.

Controlled by ``TLLM_SERVE_ENGINE_ZMQ=auto|strict|off`` (default ``auto``):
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
``TLLM_SERVE_ENGINE_ZMQ_STATS_PATH`` at exit when that variable is set.
"""

from __future__ import annotations

import atexit
import dataclasses
import datetime
import fcntl
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb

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
)
from .disagg_codec import unsupported_result_reason
from .logits_registry import LEGACY_BATCHED_PROCESSOR, LogitsProcessorRegistry
from .tensor_handles import release_external_tensor_handle
from .transport import (
    ChannelTag,
    StrictProtoWireError,
    WireStats,
    get_zmq_wire_mode,
    pack_raw_frame,
    unpack_raw_frame,
)

logger = logging.getLogger(__name__)

_PROFILE_SUB_TAG_START = 1
_PROFILE_SUB_TAG_STOP = 2

STATS_PATH_ENV = "TLLM_SERVE_ENGINE_ZMQ_STATS_PATH"

_GLOBAL_LOCK = threading.Lock()
_GLOBAL_STATS = WireStats()
_WORKER_FRAME_SEQ: dict[int, int] = {}
_WORKER_ITER_COUNTER = 0
_CLIENT_FIRST_GEN_TOKEN: dict[int, int] = {}
_DUMP_REGISTERED = False


@dataclasses.dataclass(frozen=True, slots=True)
class _PublishHelpers:
    release_undelivered_response: Callable[[object], None]
    drop_refused_response: Callable[[object, object], bool]
    maybe_wrap_response: Callable[[object, object], object]
    error_response_cls: Callable[[int, str, int], object]
    frontend_lane_index: Callable[[int, int], int]


# Lazy-cached hot-path helpers from base_worker / llm_request / utils (avoid repeated
# per-step local imports while preserving circular-import safety at module load time).
_PUBLISH_HELPERS: _PublishHelpers | None = None


def _get_publish_helpers() -> _PublishHelpers:
    global _PUBLISH_HELPERS
    if _PUBLISH_HELPERS is None:
        from tensorrt_llm._torch.pyexecutor.llm_request import release_undelivered_response
        from tensorrt_llm.executor.base_worker import _drop_refused_response, _maybe_wrap_response
        from tensorrt_llm.executor.utils import ErrorResponse, frontend_lane_index

        _PUBLISH_HELPERS = _PublishHelpers(
            release_undelivered_response=release_undelivered_response,
            drop_refused_response=_drop_refused_response,
            maybe_wrap_response=_maybe_wrap_response,
            error_response_cls=ErrorResponse,
            frontend_lane_index=frontend_lane_index,
        )
    return _PUBLISH_HELPERS


def zmq_wire_enabled() -> bool:
    """Return True when TLLM_SERVE_ENGINE_ZMQ is 'auto' or 'strict'."""
    return get_zmq_wire_mode() != "off"


def zmq_wire_strict() -> bool:
    """Return True when TLLM_SERVE_ENGINE_ZMQ is 'strict'."""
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


def reset_worker_wire_state() -> None:
    """Reset per-session worker sequence and first-token caches (e.g. on worker init/shutdown)."""
    global _WORKER_ITER_COUNTER
    with _GLOBAL_LOCK:
        _WORKER_FRAME_SEQ.clear()
        _WORKER_ITER_COUNTER = 0
        _CLIENT_FIRST_GEN_TOKEN.clear()


def dump_wire_stats_if_configured() -> None:
    """Append this process's wire stats JSON line to TLLM_SERVE_ENGINE_ZMQ_STATS_PATH if set."""
    target = os.environ.get(STATS_PATH_ENV)
    if not target:
        return
    try:
        stats = get_global_wire_stats()
        stats["pid"] = os.getpid()
        stats["mode"] = get_zmq_wire_mode()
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


def send_raw_proto(
    queue_obj: object,
    channel_tag: ChannelTag,
    sub_tag: int,
    msg: ProtoMessage | bytes | bytearray | memoryview,
    *,
    strict: bool | None = None,
    request_sender: object = None,
) -> int:
    """Sign ``msg`` into a serve_engine.v1 frame and send it on a ZeroMqQueue / FusedIpcQueue.

    With ``request_sender`` (the proxy's batching sender) the frame is handed to the sender's
    thread, the only writer of that queue. Returns the frame length, or 0 when ``strict`` is
    False and the queue has no HMAC key, so that ``auto`` mode can pickle instead.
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
        request_sender.send(RawServeEngineFrame(raw))
    else:
        zmq_q.send_raw(raw)
    if channel_tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
        _bump_stat("control_frames_sent")
    else:
        _bump_stat("proto_frames_sent")
    return len(raw)


def send_shutdown_sentinel(
    queue_obj: object, sub_tag: int = 0, *, strict: bool | None = None
) -> None:
    """Send a SHUTDOWN_SENTINEL frame, or a pickled None in auto mode without an HMAC key."""
    zmq_q = getattr(queue_obj, "queue", queue_obj)
    hmac_key = getattr(zmq_q, "hmac_key", None)
    eff_strict = zmq_wire_strict() if strict is None else bool(strict)
    if not hmac_key:
        if eff_strict:
            raise StrictProtoWireError("ZeroMqQueue has no hmac_key for shutdown sentinel")
        queue_obj.put_noblock(None, retry=4)
        return
    raw = pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, sub_tag, b"", hmac_key)
    # Like the pickled sentinel, never block indefinitely on a peer that has already gone away,
    # while allowing a bounded 500ms budget for lazy connect handshakes and transient HWM pressure.
    if zmq_q.send_raw_noblock(raw, timeout_ms=500):
        _bump_stat("proto_frames_sent")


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
    use_beam = s.get("use_beam_search")
    if use_beam is None:
        use_beam = (bw is not None and bw > 1) or bool(bwa)
    if use_beam:
        sp_kwargs["use_beam_search"] = True
        eff_bw = bw if (bw is not None and bw > 0) else (int(bwa[0]) if bwa else 1)
        sp_kwargs["best_of"] = eff_bw
        sp_kwargs["n"] = s.get("num_return_beams") or eff_bw
    elif nseq is not None:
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
        single_ids = [seq[0] for seq in st["sequences"] if len(seq) == 1]
        multi_seqs = [list(seq) for seq in st["sequences"] if len(seq) > 1]
        if single_ids:
            sp_kwargs["stop_token_ids"] = single_ids
        if multi_seqs:
            sp_kwargs["_stop_word_ids"] = multi_seqs
    if st.get("bad_sequences"):
        single_bad = [seq[0] for seq in st["bad_sequences"] if len(seq) == 1]
        multi_bad = [list(seq) for seq in st["bad_sequences"] if len(seq) > 1]
        if single_bad:
            sp_kwargs["bad_token_ids"] = single_bad
        if multi_bad:
            sp_kwargs["_bad_word_ids"] = multi_bad

    if s.get("logprobs_mode"):
        sp_kwargs["logprobs_mode"] = s["logprobs_mode"]

    # Output options
    if out.get("logprobs") is not None:
        sp_kwargs["logprobs"] = out["logprobs"]
        if out["logprobs"] == 0 and out.get("logprob_rank") is False:
            sp_kwargs["logprobs_simple_format"] = True
    if out.get("prompt_logprobs") is not None:
        sp_kwargs["prompt_logprobs"] = out["prompt_logprobs"]
    tensors = out.get("tensors") or {}
    if tensors.get("context_logits"):
        sp_kwargs["return_context_logits"] = True
    if tensors.get("generation_logits"):
        sp_kwargs["return_generation_logits"] = True
    if tensors.get("encoder_output"):
        sp_kwargs["return_encoder_output"] = True
    if tensors.get("routed_experts"):
        sp_kwargs["return_routed_experts"] = True
    additional_names: list[str] = []
    for name in list(tensors.get("additional_generation") or ()) + list(
        tensors.get("additional_context") or ()
    ):
        if name not in additional_names:
            additional_names.append(str(name))
    if additional_names:
        sp_kwargs["additional_model_outputs"] = additional_names
    metrics = out.get("metrics") or {}
    if (
        metrics.get("perf")
        or metrics.get("timing")
        or metrics.get("time_breakdown")
        or metrics.get("decoding_stats")
    ):
        sp_kwargs["return_perf_metrics"] = True

    # Guided decoding
    if dreq.guided:
        g = dreq.guided
        kind = g.get("kind")
        val = g.get("value")
        if kind == "json_schema":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=val)
        elif kind == "json_object":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json_object=bool(val))
        elif kind == "regex":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=val)
        elif kind == "ebnf_grammar":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(grammar=val)
        elif kind == "structural_tag":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(structural_tag=val)
        elif kind == "choice":
            choices = list(g.get("choices") or ())
            if choices:
                pattern = "^(?:" + "|".join(re.escape(str(c)) for c in choices) + ")$"
                sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=pattern)

    # Detokenize stays on frontend; worker only deals with token ids
    sp_kwargs.setdefault("detokenize", False)
    sp_kwargs.pop("_serve_engine_logit_bias", None)
    stop_word_ids = sp_kwargs.pop("_stop_word_ids", None)
    bad_word_ids = sp_kwargs.pop("_bad_word_ids", None)

    # Filter kwargs to accepted SamplingParams fields safely
    import dataclasses as _dc

    valid_fields = {f.name for f in _dc.fields(SamplingParams)}
    filtered = {k: v for k, v in sp_kwargs.items() if k in valid_fields}
    sp = SamplingParams(**filtered)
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


def _reconstruct_generation_request(dreq: DecodedRequest, worker: object = None) -> object:
    """Rebuild a native GenerationRequest on rank0 from a decoded request."""
    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
    from tensorrt_llm.scheduling_params import SchedulingParams

    sp = _build_native_sampling_params(dreq)
    callbacks = []
    if dreq.logits_processors:
        registry: LogitsProcessorRegistry | None = getattr(
            worker, "logits_processor_registry", None
        )
        for name in dreq.logits_processors:
            if name == LEGACY_BATCHED_PROCESSOR:
                sp.apply_batched_logits_processor = True
                continue
            if registry is None:
                raise ValueError(f"Unknown logits processor name {name!r}")
            registered = registry.resolve(name)
            # Model-owned epilogues already run in the LM head.
            if not registered.model_owned:
                callbacks.append(registered.processor)
    suppress = dreq.stop.get("suppress_token_ids", ())
    begin_suppress = sp._begin_suppress_token_ids
    if suppress or begin_suppress:
        from tensorrt_llm._whisper_logits import _WhisperSuppressTokensLogitsProcessor

        vocab_size = _worker_vocab_size(worker)
        for field, tokens in (
            ("suppress_token_ids", suppress),
            ("begin_suppress_token_ids", begin_suppress),
        ):
            for token in tokens:
                if token < 0 or (vocab_size is not None and token >= vocab_size):
                    raise ValueError(
                        f"{field} contains invalid token ID {token} (vocab_size={vocab_size})"
                    )
        callbacks.append(
            _WhisperSuppressTokensLogitsProcessor(
                suppress_token_ids=tuple(dict.fromkeys(suppress)),
                begin_suppress_token_ids=tuple(dict.fromkeys(begin_suppress)),
            )
        )
        sp._begin_suppress_token_ids = ()
    sp.logits_processor = callbacks or None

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
            kv_retention = KvCacheRetentionConfig(
                token_range_retention_configs=ranges,
                decode_retention_priority=ret.get("decode_priority", 35),
                decode_duration_ms=(
                    datetime.timedelta(milliseconds=int(dec_dur)) if dec_dur is not None else None
                ),
                transfer_mode=mode_map.get(
                    int(ret.get("transfer_mode", 0)), KvCacheTransferMode.DRAM
                ),
                directory=ret.get("directory") or "",
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Failed to reconstruct KvCacheRetentionConfig: %s", exc)
            raise
    if dreq.kv and dreq.kv.get("hints"):
        try:
            from tensorrt_llm.kv_hints.protocol import KvHintsSnapshot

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
            kv_hints = KvHintsSnapshot(
                wire_json=json.dumps(env_dict, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            logger.warning("Failed to reconstruct KvHintsSnapshot: %s", exc)
            raise

    # Multimodal: unflatten dotted model_inputs back into nested multimodal_data
    # and reconstruct MultimodalInput + MultimodalItemMetadata for native PyExecutor.
    mm_params = None
    if dreq.mm:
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
                items = dreq.mm.get("items") or []
                item_refs = (dreq.mm.get("item_metadata") or {}).get("item_refs") or []
                known_count = len(items) or len(item_refs)
                count = embeddings[-1]["item_index"] + 1
                if count > (known_count or len(dreq.prompt_tokens)):
                    raise ValueError("Legacy multimodal embedding index exceeds prompt items")
                sparse = [None] * (known_count or count)
                for entry in embeddings:
                    sparse[entry["item_index"]] = entry["tensor"]
                embeddings = sparse
            set_path("multimodal_embedding", embeddings)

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
            nested_mm[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
                item_refs=im_dict.get("item_refs") or (),
                encoder_token_lengths=im_dict.get("encoder_token_lengths"),
                output_embedding_lengths=im_dict.get("output_embedding_lengths"),
                input_partitions=partitions_map,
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

    omitted = dreq.prompt_tail_omitted_tokens
    req_kwargs: dict[str, object] = {
        "prompt_token_ids": [0] * omitted + dreq.prompt_tokens,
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
    if priority is not None:
        req_kwargs["priority"] = priority
    if sp.return_perf_metrics or (
        worker is not None
        and getattr(getattr(worker, "llm_args", None), "return_perf_metrics", False)
    ):
        from tensorrt_llm.bindings import steady_clock_now

        req_kwargs["arrival_time"] = steady_clock_now()
    gen_req = GenerationRequest(**req_kwargs)
    gen_req.set_id(int(dreq.handle))
    gen_req._decoded_from_proto_wire = True
    gen_req._accepts_external_tensor_results = bool(
        dreq.raw_proto is not None and dreq.raw_proto.accepts_external_tensor_results
    )
    if kv_hints is not None:
        gen_req.kv_hints = kv_hints
    if dreq.trace:
        gen_req.trace_headers = dict(dreq.trace)
    return gen_req


def _reconstruct_disaggregated_params(dreq: DecodedRequest) -> object:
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
        cmd = pb.control_pb2.StartProfileCommand(start_step=int(request.start_step or 0))
        if request.output_dir is not None:
            cmd.output_dir = str(request.output_dir)
        if request.num_steps is not None:
            cmd.num_steps = int(request.num_steps)
        if request.activities:
            cmd.activities.extend(str(a) for a in request.activities)
        admin_req = pb.control_pb2.AdminRequest(start_profile=cmd)
        sub_tag = _PROFILE_SUB_TAG_START
    elif isinstance(request, StopProfileRequest):
        admin_req = pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
        sub_tag = _PROFILE_SUB_TAG_STOP
    else:
        raise TypeError(f"Unsupported profile control request: {type(request).__name__}")

    env = {
        "admin_req_hex": admin_req.SerializeToString().hex(),
        "ack_endpoint": ack_endpoint,
        "ack_hmac_hex": ack_hmac_hex,
        "ack_is_tuple": ack_is_tuple,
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
    if cmd_kind == "start_profile" or sub_tag == _PROFILE_SUB_TAG_START:
        sp = admin_req.start_profile
        return StartProfileRequest(
            output_dir=sp.output_dir if sp.HasField("output_dir") else None,
            num_steps=int(sp.num_steps) if sp.HasField("num_steps") else None,
            start_step=int(sp.start_step),
            activities=list(sp.activities) if sp.activities else None,
            ack_addr=ack_addr,
        )
    if cmd_kind == "stop_profile" or sub_tag == _PROFILE_SUB_TAG_STOP:
        return StopProfileRequest(ack_addr=ack_addr)
    raise StrictProtoWireError(f"Unsupported CONTROL_REQUEST admin command: {cmd_kind!r}")


# ============================================================================
# Hooks invoked by worker.py and base_worker.py
# ============================================================================


def worker_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    worker: object = None,
    *,
    strict: bool | None = None,
) -> list[object]:
    """Decode one verified raw serve_engine.v1 ZMQ frame on rank0 into native request objects.

    Returns a list of GenerationRequest / CancellingRequest / StartProfileRequest /
    StopProfileRequest / None (shutdown sentinel).
    """
    from tensorrt_llm.executor.request import CancellingRequest

    tag, sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key)
    if tag == ChannelTag.CONTROL_REQUEST:
        _bump_stat("control_frames_recv")
        return [decode_profile_control_payload(sub_tag, payload)]
    _bump_stat("proto_frames_recv")
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        return [None]
    if tag != ChannelTag.CLIENT_MESSAGE:
        raise StrictProtoWireError(f"Worker expected CLIENT_MESSAGE frame, got {tag!r}")

    cmsg = pb.session_pb2.ClientMessage()
    cmsg.ParseFromString(payload)
    kind = cmsg.WhichOneof("payload")
    if kind == "submit_batch":
        requests = cmsg.submit_batch.requests
        dense_size = None
        if sub_tag & DENSE_BIAS_SIZE_SUB_TAG:
            if len(requests) != 1:
                raise StrictProtoWireError("Dense embedding_bias size requires a single request")
            dense_size = sub_tag & (DENSE_BIAS_SIZE_SUB_TAG - 1)
        return [
            _decode_and_reconstruct_or_error(req, worker, dense_bias_size=dense_size, strict=strict)
            for req in requests
        ]
    if kind == "cancel_batch":
        cb = decode_cancel_batch(cmsg.cancel_batch)
        return [CancellingRequest(h) for h, _reason in cb.cancels]
    return []


def _worker_vocab_size(worker: object) -> int | None:
    engine = getattr(worker, "engine", None)
    model = getattr(getattr(engine, "model_engine", None), "model", None)
    for size in (
        getattr(engine, "_num_embeddings", None),
        getattr(model, "embedding_bias_vocab_size", None),
        getattr(worker, "vocab_size", None),
        getattr(engine, "vocab_size", None),
        getattr(model, "vocab_size", None),
    ):
        if size is not None:
            return size
    return None


def _decode_and_reconstruct_or_error(
    req_proto: pb.request_pb2.Request,
    worker: object,
    *,
    dense_bias_size: int | None = None,
    strict: bool | None = None,
) -> object:
    """Decode and rebuild one request, or return an ErrorResponse that fails only that request.

    The frame itself is already authenticated and parsed, so a per-request decode or
    reconstruction failure (for example a missing SHM segment, invalid handoff, or a value
    rejected by SamplingParams / LoRARequest) answers only that client with an error instead
    of stopping the rank-0 worker.
    """
    from google.protobuf.message import DecodeError

    from tensorrt_llm.executor.utils import ErrorResponse, RequestError

    handle = int(getattr(req_proto, "handle", 0))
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
            vocab_size = _worker_vocab_size(worker)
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
        AttributeError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        RuntimeError,
    ) as exc:
        # Clean up any SHM segments referenced by this request that were not yet unlinked before
        # decode failed (already-unlinked segments raise FileNotFoundError and are ignored).
        unlink_untracked_shm(shm_locations_in(req_proto))
        released_exports: set[int] = set()
        for tensor_handle in external_tensor_handles_in(req_proto.mm):
            if tensor_handle.HasField("request_export_index"):
                index = tensor_handle.request_export_index
                if index in released_exports:
                    continue
                released_exports.add(index)
            release_external_tensor_handle(tensor_handle)
        logger.error("Failed to decode/rebuild serve_engine.v1 request %s: %s", handle, exc)
        return ErrorResponse(handle, f"Invalid request: {exc}", handle)


def _unsupported_response_reason(worker: object, response: object) -> Optional[str]:
    """Return a descriptor validation error for a result that will be published.

    Responses that are never published as results are skipped: errors, responses of refused
    clients (dropped), and every response while the worker has a background error (replaced by
    an error response).
    """
    if not hasattr(response, "has_error") or response.has_error():
        return None
    if getattr(response, "client_id", None) in worker._refused_client_ids:
        return None
    if worker._has_background_error():
        return None
    result = getattr(response, "result", None)
    if (
        getattr(result, "mm_embedding_handles", None) is not None
        or getattr(result, "mrope_position_ids_handle", None) is not None
        or getattr(result, "mrope_position_deltas_handle", None) is not None
    ) and response.client_id not in getattr(worker, "_wire_external_tensor_result_clients", ()):
        return "the frontend did not opt in to protocol v1.3 external tensor results"
    return unsupported_result_reason(result)


def _refuse_unsupported_response(worker: object, response: object, reason: str) -> object:
    """Fail only the request whose result strict mode cannot carry, and stop generating it."""
    helpers = _get_publish_helpers()

    msg = (
        f"Strict serve_engine ZMQ mode cannot publish the response for request "
        f"{response.client_id}: {reason}"
    )
    logger.error(msg)
    if not response.result.is_final:
        worker._refused_client_ids.add(response.client_id)
        worker.abort_request(response.client_id)
    with _GLOBAL_LOCK:
        _CLIENT_FIRST_GEN_TOKEN.pop(response.client_id, None)
    helpers.release_undelivered_response(response)
    return helpers.error_response_cls(response.client_id, msg, response.request_id)


def worker_publish_responses(
    worker: object,
    responses: Sequence[object],
    *,
    mode: str,
    enable_postproc: bool = False,
) -> bool:
    """Publish one batch of rank-0 responses as columnar ServerMessage frames, one per lane.

    Returns False, before touching any state, when the batch must take the pickle path instead:
    ``mode`` is ``off``; ``auto`` with postprocess workers; ``auto`` with a response whose
    external tensor descriptor is malformed; or a queue without an HMAC key in
    ``auto``. In ``strict`` mode a response with such a descriptor fails only its own request (an error
    response, and the request is aborted), and a queue without an HMAC key raises.
    """
    global _WORKER_ITER_COUNTER
    if mode == "off":
        return False
    strict = mode == "strict"

    if enable_postproc and not strict:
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

    helpers = _get_publish_helpers()
    release_undelivered_response = helpers.release_undelivered_response
    _drop_refused_response = helpers.drop_refused_response
    _maybe_wrap_response = helpers.maybe_wrap_response
    ErrorResponse = helpers.error_response_cls
    frontend_lane_index = helpers.frontend_lane_index

    lanes = worker.frontend_result_queues
    num_lanes = len(lanes) if lanes is not None else 0
    if not strict and responses:
        # Check queue HMAC availability once per touched lane before mutating worker state
        # (_maybe_wrap_response / _pop_result) so an auto-mode pickle fallback sees untouched
        # responses and worker._results.
        if lanes is not None:
            checked_lanes: set[int] = set()
            for r in responses:
                fid = frontend_lane_index(getattr(r, "client_id", 0), num_lanes)
                if fid not in checked_lanes:
                    checked_lanes.add(fid)
                    q_obj = lanes[fid]
                    zmq_q = getattr(q_obj, "queue", q_obj)
                    if not getattr(zmq_q, "hmac_key", None):
                        _bump_stat("pickle_fallbacks")
                        return False
        else:
            q_obj = worker.result_queue
            zmq_q = getattr(q_obj, "queue", q_obj)
            if not getattr(zmq_q, "hmac_key", None):
                _bump_stat("pickle_fallbacks")
                return False

    by_lane: dict[int, list[object]] = {}
    done_cids_by_lane: dict[int, list[int]] = {}
    prompt_token_ids_by_client: dict[int, Sequence[int]] = {}
    first_gen_token_by_client: dict[int, int] = {}
    worker_results = getattr(worker, "_results", None)
    for rsp in responses:
        if isinstance(rsp, ErrorResponse):
            wrapped = rsp
        elif _drop_refused_response(worker, rsp):
            dropped_cid = getattr(rsp, "client_id", None)
            if dropped_cid is not None:
                with _GLOBAL_LOCK:
                    _CLIENT_FIRST_GEN_TOKEN.pop(dropped_cid, None)
            continue
        elif strict and (reason := _unsupported_response_reason(worker, rsp)) is not None:
            wrapped = _refuse_unsupported_response(worker, rsp, reason)
        elif worker._has_background_error():
            release_undelivered_response(rsp)
            wrapped = worker._create_error_response(rsp)
        elif rsp.has_error():
            wrapped = ErrorResponse(rsp.client_id, rsp.error_msg, rsp.request_id)
        else:
            wrapped = _maybe_wrap_response(worker, rsp)

        cid = getattr(wrapped, "client_id", 0)
        wrapper_lp = getattr(wrapped, "logprobs", None) if hasattr(wrapped, "_response") else None
        has_wrapper_prompt_lp = (
            getattr(wrapper_lp, "prompt", None) is not None if wrapper_lp is not None else False
        )
        inner_rsp = getattr(wrapped, "_response", wrapped)
        inner_res = getattr(inner_rsp, "result", None)

        if has_wrapper_prompt_lp:
            if worker_results is not None and cid not in prompt_token_ids_by_client:
                gen_res = worker_results.get(cid)
                gen_req = (
                    getattr(gen_res, "_generation_request", None) if gen_res is not None else None
                )
                p_ids = getattr(gen_req, "prompt_token_ids", None) if gen_req is not None else None
                if p_ids is not None:
                    prompt_token_ids_by_client[cid] = p_ids
            # Record the first generated token per client so streaming chunk 2+ keeps aligning
            # cached prompt_logprobs[-1] against chunk 1's first token rather than the current step's.
            with _GLOBAL_LOCK:
                cached_tok = _CLIENT_FIRST_GEN_TOKEN.get(cid)
            if cached_tok is None and inner_res is not None:
                if hasattr(inner_res, "_result") and isinstance(
                    getattr(inner_res, "_result", None), bytes
                ):
                    inner_res.deserialize()
                out_toks = getattr(inner_res, "output_token_ids", None)
                if out_toks and out_toks[0]:
                    cached_tok = int(out_toks[0][0])
                    with _GLOBAL_LOCK:
                        _CLIENT_FIRST_GEN_TOKEN[cid] = cached_tok
            if cached_tok is not None:
                first_gen_token_by_client[cid] = cached_tok

        fid = frontend_lane_index(cid, num_lanes) if lanes is not None else 0
        lane_list = by_lane.get(fid)
        if lane_list is None:
            by_lane[fid] = [wrapped]
        else:
            lane_list.append(wrapped)

        # Defer dropping the worker's record until the lane's frame has been encoded and sent.
        is_req_done = (
            getattr(inner_res, "is_request_done", getattr(inner_res, "is_final", False))
            if inner_res is not None
            else False
        )
        is_done = isinstance(wrapped, ErrorResponse) or (
            hasattr(wrapped, "has_error") and (wrapped.has_error() or bool(is_req_done))
        )
        if is_done:
            done_cids_by_lane.setdefault(fid, []).append(cid)

    with _GLOBAL_LOCK:
        _WORKER_ITER_COUNTER += 1
        iter_num = _WORKER_ITER_COUNTER
        lane_seqs: dict[int, int] = {}
        for fid in by_lane:
            seq = _WORKER_FRAME_SEQ.get(fid, 0) + 1
            _WORKER_FRAME_SEQ[fid] = seq
            lane_seqs[fid] = seq

    for fid, lane_rsps in by_lane.items():
        seq = lane_seqs[fid]
        sent = 0
        written_shm: list[ProtoMessage] = []
        try:
            with capture_untracked_shm() as captured_shm:
                smsg_bytes = encode_step_responses_bytes(
                    lane_rsps,
                    frame_seq=seq,
                    iter_first=iter_num,
                    iter_last=iter_num,
                    emit_time_ns=time.monotonic_ns(),
                    prompt_token_ids_by_client=prompt_token_ids_by_client or None,
                    first_gen_token_by_client=first_gen_token_by_client or None,
                )
                written_shm = list(captured_shm)
            target_q = lanes[fid] if lanes is not None else worker.result_queue
            sent = send_raw_proto(target_q, ChannelTag.SERVER_MESSAGE, fid, smsg_bytes, strict=True)
        finally:
            if sent == 0 and written_shm:
                unlink_untracked_shm(written_shm)
        for cid in done_cids_by_lane.get(fid, ()):
            worker._pop_result(cid)
            with _GLOBAL_LOCK:
                _CLIENT_FIRST_GEN_TOKEN.pop(cid, None)
    return True
