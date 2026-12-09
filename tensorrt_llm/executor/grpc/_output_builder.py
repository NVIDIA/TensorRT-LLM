# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Output translation helpers: engine results -> FrameRow / PromptInfo / FinalInfo / SignedHandoff / OutputTensor."""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from typing import Protocol, SupportsFloat, SupportsIndex, SupportsInt, TypeGuard, runtime_checkable

from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec

from .blob_store import BlobStore, TensorDeliveryError
from .request_mapper import MappedRequest


@runtime_checkable
class _SliceableTensor(Protocol):
    """Protocol for tensor/array objects supporting axis-0 slice indexing."""

    @property
    def shape(self) -> Sequence[int]: ...

    def __getitem__(self, key: slice, /) -> object: ...


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_bytes_sequence(obj: object) -> TypeGuard[Sequence[object]]:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _as_float(value: object) -> float | None:
    """Convert a numeric/float-like value to float, returning None on non-numeric or bool."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _as_strict_int(value: object) -> int:
    """Convert a non-bool integer-like value to int, rejecting None, bool, and non-numeric types."""
    if isinstance(value, bool):
        raise TypeError("Expected integer-like value, got bool")
    if isinstance(value, (int, float, str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"Expected integer-like value, got {type(value).__name__}")


def _as_int_or_zero(value: object) -> int:
    """Convert an integer-like value to int, treating None as 0 while rejecting bool/invalid types."""
    if value is None:
        return 0
    return _as_strict_int(value)


def _get_field(obj: object, key: str, default: object = None) -> object:
    """Read ``key`` from either a ``Mapping`` or an object attribute."""
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _extract_lp_and_rank(lp_obj: object) -> tuple[float, int]:
    """Extract ``(logprob, rank)`` from a float, dict, or logprob object."""
    if isinstance(lp_obj, (int, float)):
        return float(lp_obj), 0
    if isinstance(lp_obj, dict):
        return float(lp_obj.get("logprob", float("nan"))), int(lp_obj.get("rank") or 0)
    return float(getattr(lp_obj, "logprob", float("nan"))), int(getattr(lp_obj, "rank", 0) or 0)


def _sort_key_logprob_desc(val: float) -> float:
    return -math.inf if math.isnan(val) else val


def _candidate_sort_key(item: tuple[int, float, int]) -> tuple[int, int, int, float]:
    """Order positive ranks ascending first, then unranked by descending logprob (NaN last)."""
    _cid, val, rk = item
    is_nan = 1 if math.isnan(val) else 0
    neg_val = 0.0 if is_nan else -val
    if rk > 0:
        return (0, rk, is_nan, neg_val)
    return (1, 0, is_nan, neg_val)


def _select_logprob_candidates(
    entry: Mapping[object, object],
    target_id: int,
    *,
    want_top_k: int | None,
) -> tuple[float, int, list[tuple[int, float]]]:
    """Extract ``(target_logprob, target_rank, ordered_topk)`` preserving rank order on ties.

    When ``want_top_k`` is ``0``, returns an empty candidate list. When ``want_top_k`` is positive,
    excludes an out-of-top-k target token (rank > k, ranked non-targets already filling 1..k, or
    unranked target when ``len(entry) > want_top_k`` or non-targets carry ranks), sorts remaining
    candidates by ascending positive rank (tie-breaking by descending logprob, NaN last), and
    slices to ``[:want_top_k]``. When ``want_top_k`` is ``None``, retains all non-excluded
    candidates sorted in rank order without slicing.
    """
    sampled_val = float("nan")
    sampled_rank = 0
    sampled_found = False
    parsed_entries: list[tuple[int, float, int]] = []
    for cid, lp_obj in entry.items():
        cid_i = _as_strict_int(cid)
        val, rk = _extract_lp_and_rank(lp_obj)
        if cid_i == target_id:
            sampled_val = val
            sampled_rank = rk
            sampled_found = True
        parsed_entries.append((cid_i, val, rk))

    if not sampled_found and parsed_entries:
        best_entry = min(parsed_entries, key=_candidate_sort_key)
        sampled_val = best_entry[1]

    if want_top_k is not None and want_top_k <= 0:
        return sampled_val, sampled_rank, []

    other_has_rank = any(rk > 0 for cid_i, _v, rk in parsed_entries if cid_i != target_id)
    exclude_target = False
    if sampled_found:
        if want_top_k is not None:
            ranked_non_targets = {
                rk
                for cid_i, _v, rk in parsed_entries
                if cid_i != target_id and 1 <= rk <= want_top_k
            }
            if sampled_rank > 0:
                exclude_target = sampled_rank > want_top_k or len(ranked_non_targets) >= want_top_k
            else:
                exclude_target = (
                    len(parsed_entries) > want_top_k
                    or len(ranked_non_targets) >= want_top_k
                    or other_has_rank
                )
        else:
            exclude_target = (
                (len(parsed_entries) == 1 and sampled_rank == 0)
                or sampled_rank > len(parsed_entries)
                or (sampled_rank == 0 and other_has_rank)
            )

    filtered = [item for item in parsed_entries if not (exclude_target and item[0] == target_id)]
    filtered.sort(key=_candidate_sort_key)
    if want_top_k is not None:
        filtered = filtered[:want_top_k]
    ordered = [(cid_i, val) for cid_i, val, _rk in filtered]
    return sampled_val, sampled_rank, ordered


_UINT32_MAX = 0xFFFFFFFF


_NATIVE_STEP_TIMESTAMP_KEYS: tuple[str, ...] = (
    "forward_start_time",
    "forward_end_time",
    "sample_start_time",
    "sample_end_time",
    "token_time",
)
_NATIVE_STEP_ALL_KEYS: tuple[str, ...] = (
    *_NATIVE_STEP_TIMESTAMP_KEYS,
    "gpu_forward_time",
    "gpu_sample_time",
)

_FINISH_STR_TO_ENUM: dict[str, int] = {
    "not_finished": pb.common_pb2.FINISH_REASON_NOT_FINISHED,
    "stop": pb.common_pb2.FINISH_REASON_END_ID,
    "end_id": pb.common_pb2.FINISH_REASON_END_ID,
    "stop_words": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    "stop_sequence": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    "length": pb.common_pb2.FINISH_REASON_LENGTH,
    "timeout": pb.common_pb2.FINISH_REASON_TIMED_OUT,
    "timed_out": pb.common_pb2.FINISH_REASON_TIMED_OUT,
    "cancelled": pb.common_pb2.FINISH_REASON_CANCELLED,
    "error": pb.common_pb2.FINISH_REASON_ERROR,
    "context_done": pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
}


def match_stop_sequence_index(
    tokens: Sequence[int],
    stop_sequences: list[list[int]],
    *,
    prompt_tokens: Sequence[int] | None = None,
    decoder_prefix_len: int = 0,
) -> int:
    """Return the minimum index in ``stop_sequences`` matching a suffix of ``tokens``, or -1.

    Checks every configured stop sequence in index order (with O(1) last-token prefilter).
    For sequences longer than ``tokens`` when ``prompt_tokens`` is supplied, matches against
    the effective prompt tail (trimmed by ``decoder_prefix_len``) concatenated with ``tokens``.
    """
    if not tokens or not stop_sequences:
        return wire_codec.NO_STOP_INDEX
    n = len(tokens)
    last_tok = int(tokens[-1])
    eff_prompt_len = (
        max(0, len(prompt_tokens) - max(0, int(decoder_prefix_len)))
        if prompt_tokens is not None
        else 0
    )
    for idx, seq in enumerate(stop_sequences):
        m = len(seq)
        if m <= 0 or seq[-1] != last_tok:
            continue
        if m <= n:
            if m == 1:
                return idx
            start = n - m
            if all(int(tokens[start + j]) == seq[j] for j in range(m - 1)):
                return idx
        elif prompt_tokens is not None and eff_prompt_len > 0:
            need_from_prompt = m - n
            if need_from_prompt > eff_prompt_len:
                continue
            if not all(int(tokens[j]) == seq[need_from_prompt + j] for j in range(n - 1)):
                continue
            p_start = eff_prompt_len - need_from_prompt
            if all(int(prompt_tokens[p_start + j]) == seq[j] for j in range(need_from_prompt)):
                return idx
    return wire_codec.NO_STOP_INDEX


def resolve_finish_reason(
    output: object,
    mapped: MappedRequest,
    all_tokens: Sequence[int],
    *,
    cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
    prompt_tokens: Sequence[int] | None = None,
    decoder_prefix_len: int = 0,
) -> tuple[int, int]:
    """Resolve ``(FinishReason enum, stop_index)`` from a TRT-LLM CompletionOutput.

    Protocol-1 contract: engine never strips matched stop tokens; when a stop sequence
    matches the suffix (including across the prompt/completion boundary), returns
    ``FINISH_REASON_STOP_SEQUENCE`` and minimum matching index.
    """
    raw_fr = getattr(output, "finish_reason", None)
    if raw_fr is None:
        return pb.common_pb2.FINISH_REASON_NOT_FINISHED, wire_codec.NO_STOP_INDEX

    if isinstance(raw_fr, int):
        fr = int(raw_fr)
    else:
        fr = _FINISH_STR_TO_ENUM.get(str(raw_fr).lower(), pb.common_pb2.FINISH_REASON_END_ID)

    # Disambiguate "stop" between END_ID and STOP_SEQUENCE.
    stop_index = wire_codec.NO_STOP_INDEX
    explicit_stop_idx = getattr(output, "stop_index", None)
    if explicit_stop_idx is not None and int(explicit_stop_idx) >= 0:
        stop_index = int(explicit_stop_idx)
        fr = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
    elif fr in (
        pb.common_pb2.FINISH_REASON_END_ID,
        pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    ):
        eff_decoder_prefix_len = decoder_prefix_len
        if eff_decoder_prefix_len == 0 and mapped.sampling_params is not None:
            raw_prefix = getattr(mapped.sampling_params, "_decoder_output_token_prefix", None)
            if _is_non_bytes_sequence(raw_prefix):
                eff_decoder_prefix_len = len(raw_prefix)
        matched = match_stop_sequence_index(
            all_tokens,
            mapped.stop_sequences,
            prompt_tokens=prompt_tokens,
            decoder_prefix_len=eff_decoder_prefix_len,
        )
        if matched != wire_codec.NO_STOP_INDEX:
            stop_index = matched
            fr = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
        elif not mapped.ignore_eos and all_tokens and int(all_tokens[-1]) == mapped.end_id:
            fr = pb.common_pb2.FINISH_REASON_END_ID
        elif fr == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
            stop_index = 0 if mapped.stop_sequences else wire_codec.NO_STOP_INDEX

    if cancel_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
        fr = pb.common_pb2.FINISH_REASON_CANCELLED
        stop_index = wire_codec.NO_STOP_INDEX

    return fr, stop_index


def extract_token_logprobs(
    token_ids: list[int],
    raw_logprobs: Sequence[object] | None,
    *,
    want_top_k: int,
    want_rank: bool,
) -> tuple[list[float], list[int] | None, list[list[tuple[int, float]]] | None]:
    """Extract aligned ``(lp_sampled, lp_rank, lp_topk)`` lists for ``token_ids``."""
    nt = len(token_ids)
    if nt == 0:
        return [], ([] if want_rank else None), ([] if want_top_k > 0 else None)

    lp_sampled: list[float] = []
    lp_rank: list[int] = []
    lp_topk: list[list[tuple[int, float]]] = []

    raw_list = list(raw_logprobs) if raw_logprobs is not None else []
    for i, tid in enumerate(token_ids):
        entry = raw_list[i] if i < len(raw_list) else None
        if entry is None:
            lp_sampled.append(float("nan"))
            lp_rank.append(0)
            lp_topk.append([])
        elif isinstance(entry, (int, float)):
            lp_sampled.append(float(entry))
            lp_rank.append(0)
            lp_topk.append([])
        elif isinstance(entry, Mapping):
            sampled_val, sampled_rank, ordered_topk = _select_logprob_candidates(
                entry,
                tid,
                want_top_k=want_top_k,
            )
            lp_sampled.append(sampled_val)
            lp_rank.append(sampled_rank if want_rank else 0)
            lp_topk.append(ordered_topk if want_top_k > 0 else [])
        else:
            lp_sampled.append(float(getattr(entry, "logprob", float("nan"))))
            rk = int(getattr(entry, "rank", 0) or 0)
            lp_rank.append(rk if want_rank else 0)
            lp_topk.append([])

    return (
        lp_sampled,
        lp_rank if want_rank else None,
        lp_topk if want_top_k > 0 else None,
    )


def build_prompt_logprobs_chunks(
    prompt_tokens: list[int],
    raw_prompt_logprobs: Sequence[object] | None,
    *,
    first_gen_token: int | None,
    want_top_k: int,
    want_rank: bool,
    max_frame_bytes: int,
    start_offset: int = 0,
    blob_store: BlobStore | None = None,
    session_id: int = 0,
    handle: int = 0,
    preferred_deliveries: tuple[int, ...] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
) -> list[ProtoMessage]:
    """Build one or more ``output_pb2.PromptLogprobs`` chunks respecting ``max_frame_bytes``.

    When the packed PromptLogprobs fits within ``max_frame_bytes``, returns a single
    inline ``PromptLogprobs(has_more=False)``.
    When larger than ``max_frame_bytes``, splits along prompt positions into multiple
    chunks with ``has_more=True`` on all non-final chunks.
    """
    if not raw_prompt_logprobs:
        return []
    raw_list = list(raw_prompt_logprobs)
    total = len(raw_list)
    if total == 0:
        return []

    # Target token ids for positions start_offset + i + 1 (last is first_gen_token if present).
    target_ids: list[int] = []
    for i in range(total):
        pos = start_offset + i + 1
        if pos < len(prompt_tokens):
            target_ids.append(int(prompt_tokens[pos]))
        elif first_gen_token is not None:
            target_ids.append(int(first_gen_token))
        else:
            entry = raw_list[i]
            if isinstance(entry, dict) and entry:
                target_ids.append(int(next(iter(entry.keys()))))
            else:
                target_ids.append(0)

    sampled, ranks, topk = extract_token_logprobs(
        target_ids,
        raw_list,
        want_top_k=want_top_k,
        want_rank=want_rank,
    )

    def _pack_slice(lo: int, hi: int, has_more: bool) -> ProtoMessage:
        cnt = hi - lo
        sub_ids = target_ids[lo:hi]
        sub_sampled = sampled[lo:hi]
        msg = pb.output_pb2.PromptLogprobs(
            start=start_offset + lo,
            count=cnt,
            ids=wire_codec._pack_array("i", sub_ids),
            sampled=wire_codec._pack_array("f", sub_sampled),
            has_more=has_more,
        )
        if ranks is not None:
            msg.rank = wire_codec._pack_array("I", ranks[lo:hi])
        if topk is not None:
            offs = [0]
            cids: list[int] = []
            clps: list[float] = []
            for cands in topk[lo:hi]:
                for cid, clp in cands:
                    cids.append(int(cid))
                    clps.append(float(clp))
                offs.append(len(cids))
            msg.topk_offsets = wire_codec._pack_array("I", offs)
            if cids:
                msg.topk_ids = wire_codec._pack_array("i", cids)
                msg.topk_logprobs = wire_codec._pack_array("f", clps)
        return msg

    # Reserve headroom for Frame + RowExtra wrapper fields.
    budget = max(512, int(max_frame_bytes * 0.85))
    whole = _pack_slice(0, total, has_more=False)
    if whole.ByteSize() <= budget:
        return [whole]

    # Split along prompt positions so each chunk fits comfortably inside max_frame_bytes.
    # Estimate bytes per entry conservatively from whole.ByteSize().
    avg_entry_bytes = max(16, (whole.ByteSize() + total - 1) // total)
    step = max(1, budget // avg_entry_bytes)

    chunks: list[ProtoMessage] = []
    spilled_blob_ids: list[int] = []
    spilled_shm_names: list[str] = []
    pos = 0
    try:
        while pos < total:
            hi = min(total, pos + step)
            chunk = _pack_slice(pos, hi, has_more=(hi < total))
            # Shrink if this specific slice had more top-k entries than average.
            while chunk.ByteSize() > budget and hi > pos + 1:
                hi = pos + max(1, (hi - pos) // 2)
                chunk = _pack_slice(pos, hi, has_more=(hi < total))
            # If even a single entry exceeds budget and blob_store is available, spill to payload_ref.
            if chunk.ByteSize() > budget and blob_store is not None:
                # Per output.proto:217-219, payload_ref holds serialized PromptLogprobs with fields 1-8
                # only (has_more=False on the inner payload; outer wrapper carries has_more).
                inner_chunk = pb.output_pb2.PromptLogprobs()
                inner_chunk.CopyFrom(chunk)
                inner_chunk.has_more = False
                raw_bytes = inner_chunk.SerializeToString()
                nbytes = len(raw_bytes)
                spilled = False
                for delivery in preferred_deliveries:
                    if delivery == pb.common_pb2.TENSOR_DELIVERY_SHM:
                        loc = blob_store.put_shm_bytes(
                            session_id,
                            raw_bytes,
                            handle=handle,
                            quota_error_label="SHM prompt_logprobs chunk",
                        )
                        if loc.name:
                            spilled_shm_names.append(str(loc.name))
                        chunk = pb.output_pb2.PromptLogprobs(
                            start=start_offset + pos,
                            count=hi - pos,
                            has_more=(hi < total),
                            shm=loc,
                        )
                        spilled = True
                        break
                    if delivery == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
                        loc = blob_store.put_blob(session_id, raw_bytes, handle=handle)
                        if loc.blob_id:
                            spilled_blob_ids.append(int(loc.blob_id))
                        chunk = pb.output_pb2.PromptLogprobs(
                            start=start_offset + pos,
                            count=hi - pos,
                            has_more=(hi < total),
                            blob=loc,
                        )
                        spilled = True
                        break
                if not spilled:
                    raise TensorDeliveryError(
                        f"Cannot spill oversized prompt_logprobs chunk ({nbytes} B) under negotiated "
                        f"deliveries {list(preferred_deliveries)}"
                    )
            chunks.append(chunk)
            pos = hi
    except BaseException:
        if blob_store is not None:
            if spilled_blob_ids:
                blob_store.release_blob_ids(session_id, spilled_blob_ids)
            if spilled_shm_names:
                blob_store.release_shm_names(session_id, spilled_shm_names)
        raise
    return chunks


def _timedelta_to_us(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0:
            return int(round(value * 1_000_000.0))
        return None
    if isinstance(value, int):
        return max(0, int(value))
    total_seconds = getattr(value, "total_seconds", None)
    if callable(total_seconds):
        sec = float(total_seconds())
        if math.isfinite(sec) and sec >= 0:
            return int(round(sec * 1_000_000.0))
    return None


def _timedelta_or_float_to_seconds(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    total_seconds = getattr(value, "total_seconds", None)
    if callable(total_seconds):
        sec = float(total_seconds())
    elif isinstance(value, (int, float)):
        sec = float(value)
    else:
        return None
    return sec if math.isfinite(sec) else None


def build_context_chunk_stats(result: object) -> ProtoMessage | None:
    """Build ``output_pb2.ContextChunkStats`` when chunked-context counters are present."""
    computed_tokens = int(getattr(result, "ctx_computed_tokens", 0) or 0)
    raw_first_begin = getattr(result, "ctx_first_begin", None)
    first_begin = int(raw_first_begin) if raw_first_begin is not None else -1
    num_chunks = int(getattr(result, "ctx_num_chunks", 0) or 0)
    if num_chunks <= 0 and computed_tokens <= 0 and first_begin < 0:
        return None
    cc = pb.output_pb2.ContextChunkStats(
        computed_tokens=max(0, computed_tokens),
        num_chunks=max(0, num_chunks),
    )
    if first_begin >= 0:
        cc.first_begin = first_begin
    return cc


def _engine_ts_in_host_window_ns(
    ts_ns: int | None,
    *,
    host_accept_ns: int,
    terminal_ns: int,
) -> bool:
    """Return True if an engine steady-clock timestamp (ns) lies in ``[host_accept_ns, terminal_ns]``."""
    if ts_ns is None or ts_ns <= 0:
        return False
    # Allow 1 ms rounding tolerance on upper/lower boundary (timedelta microsecond quantization).
    tol_ns = 1_000_000
    return (host_accept_ns - tol_ns) <= ts_ns <= (terminal_ns + tol_ns)


def build_request_timing(
    output: object,
    *,
    host_accept_ns: int,
    first_token_ns: int | None,
    last_token_ns: int | None,
    first_iter: int,
    last_iter: int,
    terminal_ns: int | None = None,
    last_token_engine_ts_us: int | None = None,
) -> ProtoMessage:
    """Build ``output_pb2.RequestTiming`` (FI-05) anchored at ``host_accept_ns``.

    Per ``output.proto:304-310``, ``t0`` is the host monotonic timestamp when the servicer
    accepted the request (``host_accept_ns``). Alignment with the host clock domain is decided
    solely from post-acceptance ``RequestPerfMetrics`` timestamps (``first_scheduled_time``,
    ``first_token_time``, ``last_token_time``, ``kv_cache_transfer_start``,
    ``kv_cache_transfer_end``); ``arrival_time`` is excluded because a co-located frontend may
    forward an earlier stamp before host acceptance.

    When all positive post-acceptance engine timestamps lie within
    ``[host_accept_ns - 1 ms, terminal_ns + 1 ms]``, every ``*_us`` field is computed directly as
    ``engine_ts - host_accept_ns``. When they fall outside that window (e.g. rank 0 running on
    another node with a different monotonic clock), if a host/engine token timestamp pair exists
    (preferring ``last_token_ns`` with ``last_token_engine_ts_us`` or ``last_token_time``, falling
    back to ``first_token_ns`` with ``first_token_time``), all positive engine stamps are shifted
    onto the host clock with that single offset and clamped at 0. When no pairing exists, falls
    back to host-measured ``first_token_ns`` / ``last_token_ns`` relative to ``host_accept_ns``
    and leaves scheduling/KV-transfer stamps unset.
    """
    rpm = getattr(output, "request_perf_metrics", None)
    tm = getattr(rpm, "timing_metrics", None) if rpm is not None else None
    kv_m = getattr(rpm, "kv_cache_metrics", None) if rpm is not None else None

    eff_terminal_ns = terminal_ns if terminal_ns is not None else time.monotonic_ns()
    if last_token_ns is not None and last_token_ns > eff_terminal_ns:
        eff_terminal_ns = last_token_ns
    if first_token_ns is not None and first_token_ns > eff_terminal_ns:
        eff_terminal_ns = first_token_ns
    if host_accept_ns > eff_terminal_ns:
        eff_terminal_ns = host_accept_ns

    raw_sched_us = (
        _timedelta_to_us(getattr(tm, "first_scheduled_time", None)) if tm is not None else None
    )
    sched_us = raw_sched_us if raw_sched_us is not None and raw_sched_us > 0 else None
    raw_ft_us = _timedelta_to_us(getattr(tm, "first_token_time", None)) if tm is not None else None
    ft_us = raw_ft_us if raw_ft_us is not None and raw_ft_us > 0 else None
    raw_lt_us = _timedelta_to_us(getattr(tm, "last_token_time", None)) if tm is not None else None
    lt_us = raw_lt_us if raw_lt_us is not None and raw_lt_us > 0 else None
    raw_kv_s = (
        _timedelta_to_us(getattr(tm, "kv_cache_transfer_start", None)) if tm is not None else None
    )
    kv_s = raw_kv_s if raw_kv_s is not None and raw_kv_s > 0 else None
    raw_kv_e = (
        _timedelta_to_us(getattr(tm, "kv_cache_transfer_end", None)) if tm is not None else None
    )
    kv_e = raw_kv_e if raw_kv_e is not None and raw_kv_e > 0 else None

    positive_engine_ts_ns = [
        ts_us * 1000 for ts_us in (sched_us, ft_us, lt_us, kv_s, kv_e) if ts_us is not None
    ]
    engine_clock_aligned = (
        host_accept_ns > 0
        and eff_terminal_ns > 0
        and bool(positive_engine_ts_ns)
        and all(
            _engine_ts_in_host_window_ns(
                ts_ns, host_accept_ns=host_accept_ns, terminal_ns=eff_terminal_ns
            )
            for ts_ns in positive_engine_ts_ns
        )
    )

    clock_offset_ns: int | None = None
    if engine_clock_aligned:
        clock_offset_ns = 0
    elif positive_engine_ts_ns:
        paired_engine_lt_us = (
            last_token_engine_ts_us
            if last_token_engine_ts_us is not None and last_token_engine_ts_us > 0
            else lt_us
        )
        if last_token_ns is not None and last_token_ns > 0 and paired_engine_lt_us is not None:
            clock_offset_ns = last_token_ns - paired_engine_lt_us * 1000
        elif first_token_ns is not None and first_token_ns > 0 and ft_us is not None:
            clock_offset_ns = first_token_ns - ft_us * 1000

    first_scheduled_rel_us: int | None = None
    first_token_rel_us: int | None = None
    last_token_rel_us: int | None = None

    if clock_offset_ns is not None:
        if sched_us is not None:
            first_scheduled_rel_us = max(
                0, (sched_us * 1000 + clock_offset_ns - host_accept_ns) // 1000
            )
        if ft_us is not None:
            first_token_rel_us = max(0, (ft_us * 1000 + clock_offset_ns - host_accept_ns) // 1000)
        if lt_us is not None:
            last_token_rel_us = max(0, (lt_us * 1000 + clock_offset_ns - host_accept_ns) // 1000)
    else:
        if first_token_ns is not None:
            first_token_rel_us = max(0, (first_token_ns - host_accept_ns) // 1000)
        if last_token_ns is not None:
            last_token_rel_us = max(0, (last_token_ns - host_accept_ns) // 1000)

    allocated = int(getattr(kv_m, "num_total_allocated_blocks", 0) or 0) if kv_m else 0
    new_blocks = int(getattr(kv_m, "num_new_allocated_blocks", 0) or 0) if kv_m else 0
    reused = int(getattr(kv_m, "num_reused_blocks", 0) or 0) if kv_m else 0
    missed = int(getattr(kv_m, "num_missed_blocks", 0) or 0) if kv_m else 0
    denom = reused + missed
    hit_rate = float(reused / denom) if denom > 0 else 0.0

    eff_first_iter = first_iter
    eff_last_iter = last_iter
    if rpm is not None:
        raw_first_iter = getattr(rpm, "first_iter", None)
        if _is_strict_int(raw_first_iter) and raw_first_iter > 0:
            eff_first_iter = raw_first_iter
        raw_last_iter = getattr(rpm, "last_iter", None)
        raw_iter = getattr(rpm, "iter", None)
        rpm_last_i = raw_last_iter if _is_strict_int(raw_last_iter) else 0
        rpm_iter_i = raw_iter if _is_strict_int(raw_iter) else 0
        rpm_max_iter = max(rpm_last_i, rpm_iter_i)
        if rpm_max_iter > 0:
            eff_last_iter = rpm_max_iter

    timing = pb.output_pb2.RequestTiming(
        host_accept_ns=host_accept_ns,
        kv_blocks=pb.output_pb2.KvBlockStats(
            allocated=allocated,
            new_blocks=new_blocks,
            reused=reused,
            missed=missed,
        ),
        kv_cache_hit_rate=hit_rate,
        first_iter=eff_first_iter,
        last_iter=eff_last_iter,
    )
    if first_scheduled_rel_us is not None:
        timing.first_scheduled_us = first_scheduled_rel_us
    if first_token_rel_us is not None:
        timing.first_token_us = first_token_rel_us
    if last_token_rel_us is not None:
        timing.last_token_us = last_token_rel_us

    if tm is not None:
        if clock_offset_ns is not None:
            if kv_s is not None:
                timing.kv_transfer_start_us = max(
                    0, (kv_s * 1000 + clock_offset_ns - host_accept_ns) // 1000
                )
            if kv_e is not None:
                timing.kv_transfer_end_us = max(
                    0, (kv_e * 1000 + clock_offset_ns - host_accept_ns) // 1000
                )
        kv_sz = getattr(tm, "kv_cache_size", None)
        if _is_strict_int(kv_sz) and kv_sz > 0:
            timing.kv_transfer_bytes = kv_sz
        local_sz = getattr(tm, "kv_cache_transfer_local_size", None)
        if _is_strict_int(local_sz) and local_sz >= 0:
            timing.kv_transfer_local_bytes = local_sz
        local_dur = _timedelta_or_float_to_seconds(
            getattr(tm, "kv_cache_transfer_local_duration", None)
        )
        if local_dur is not None:
            timing.kv_transfer_local_duration_s = local_dur
    return timing


def _steady_seconds_to_rel_us(
    value: object,
    t0_s: float,
    *,
    offset_ns: int = 0,
    host_accept_ns: int | None = None,
) -> int:
    """Convert an absolute steady-clock second timestamp to microsecond offset from ``t0_s``.

    When ``host_accept_ns`` is provided, uses integer nanosecond arithmetic
    ``max(0, (int(round(sec * 1e9)) + offset_ns - host_accept_ns) // 1000)`` to avoid floating
    point cancellation when ``offset_ns`` bridges distant monotonic epochs.
    """
    sec = _as_float(value)
    if sec is None or not math.isfinite(sec):
        return 0
    if host_accept_ns is not None:
        stamp_ns = int(round(sec * 1_000_000_000.0))
        return max(0, (stamp_ns + offset_ns - host_accept_ns) // 1000)
    delta_us = int(round((sec - t0_s) * 1_000_000.0))
    return max(0, delta_us)


def _resolve_time_breakdown_clock_mapping(
    raw: object,
    *,
    host_accept_ns: int,
    terminal_ns: int | None = None,
    last_token_ns: int | None = None,
) -> tuple[bool, int, float]:
    """Resolve TimeBreakdown clock mapping as ``(mapped, offset_ns, legacy_t0_s)``.

    Alignment is decided solely from the breakdown's own positive CPU timestamps (steps and
    ctx_chunks), independently of ``RequestTiming`` because attention DP can execute steps on a
    rank with a different monotonic clock.

    - When ``host_accept_ns <= 0``: returns ``(True, 0, min_positive_or_0)`` (legacy fallback).
    - When ``host_accept_ns > 0`` and all positive CPU timestamps lie in
      ``[host_accept_ns - 1 ms, terminal_ns + 1 ms]``: returns ``(True, 0, host_accept_ns / 1e9)``.
    - When ``host_accept_ns > 0`` and timestamps fall outside that window, if ``last_token_ns > 0``
      and a positive ``token_time`` exists across ``steps`` and ``ctx_chunks``, returns
      ``(True, last_token_ns - latest_tb_token_ns, (host_accept_ns - offset_ns) / 1e9)``.
    - Otherwise returns ``(False, 0, 0.0)`` so callers omit uncalibrated CPU timestamps rather than
      reporting misleading zeros.
    """
    eff_terminal_ns = terminal_ns if terminal_ns is not None else time.monotonic_ns()
    if last_token_ns is not None and last_token_ns > eff_terminal_ns:
        eff_terminal_ns = last_token_ns
    if host_accept_ns > eff_terminal_ns:
        eff_terminal_ns = host_accept_ns

    positive_candidates: list[float] = []
    latest_token_time_s: float | None = None
    for seq_key in ("ctx_chunk_metrics", "step_metrics", "ctx_chunks", "steps"):
        seq = _get_field(raw, seq_key)
        if not _is_non_bytes_sequence(seq):
            continue
        for item in seq:
            if isinstance(item, pb.output_pb2.StepTiming):
                continue
            for ts_key in _NATIVE_STEP_TIMESTAMP_KEYS:
                fval = _as_float(_get_field(item, ts_key, None))
                if fval is not None and math.isfinite(fval) and fval > 0.0:
                    positive_candidates.append(fval)
                    if ts_key == "token_time" and (
                        latest_token_time_s is None or fval > latest_token_time_s
                    ):
                        latest_token_time_s = fval

    if host_accept_ns <= 0:
        return True, 0, (min(positive_candidates) if positive_candidates else 0.0)

    if not positive_candidates:
        return True, 0, float(host_accept_ns) / 1_000_000_000.0

    if eff_terminal_ns > 0 and all(
        _engine_ts_in_host_window_ns(
            int(round(c * 1_000_000_000.0)),
            host_accept_ns=host_accept_ns,
            terminal_ns=eff_terminal_ns,
        )
        for c in positive_candidates
    ):
        return True, 0, float(host_accept_ns) / 1_000_000_000.0

    if last_token_ns is not None and last_token_ns > 0 and latest_token_time_s is not None:
        latest_tb_token_ns = int(round(latest_token_time_s * 1_000_000_000.0))
        offset_ns = last_token_ns - latest_tb_token_ns
        return True, offset_ns, float(host_accept_ns - offset_ns) / 1_000_000_000.0

    return False, 0, 0.0


def _infer_time_breakdown_t0_seconds(
    raw: object,
    output: object,
    *,
    host_accept_ns: int,
    terminal_ns: int | None = None,
    last_token_ns: int | None = None,
) -> float | None:
    """Resolve the steady-clock baseline (seconds) for PyExecutor ``TimeBreakdownMetrics``."""
    del output
    mapped, _offset_ns, t0_s = _resolve_time_breakdown_clock_mapping(
        raw,
        host_accept_ns=host_accept_ns,
        terminal_ns=terminal_ns,
        last_token_ns=last_token_ns,
    )
    return t0_s if mapped else None


def _has_native_step_timestamps(seq: object) -> bool:
    if not _is_non_bytes_sequence(seq):
        return False
    for item in seq:
        if isinstance(item, pb.output_pb2.StepTiming):
            continue
        if any(_get_field(item, k, None) is not None for k in _NATIVE_STEP_TIMESTAMP_KEYS):
            return True
    return False


def build_time_breakdown(
    result_or_output: object,
    output: object = None,
    *,
    host_accept_ns: int,
    terminal_ns: int | None = None,
    last_token_ns: int | None = None,
) -> ProtoMessage | None:
    """Build ``output_pb2.TimeBreakdown`` (FI-06) when engine provides step/ctx breakdown.

    Accepts either ``build_time_breakdown(result, output, host_accept_ns=...)`` or the legacy
    single-argument form ``build_time_breakdown(output, host_accept_ns=...)``. Reads PyExecutor's
    native ``result.time_breakdown_metrics`` first, falling back to ``output.time_breakdown`` and
    ``output.request_perf_metrics.time_breakdown`` for test doubles.

    Clock alignment is decided independently of ``RequestTiming`` from the breakdown's own step
    and chunk CPU stamps. When unaligned with ``host_accept_ns`` and a ``last_token_ns`` /
    ``token_time`` pairing exists, all CPU stamps are mapped onto ``host_accept_ns`` with a single
    offset (clamped at 0). When unaligned with no pairing, native step/chunk entries carrying
    uncalibrated CPU stamps are omitted rather than reporting misleading zeros (context-level GPU
    totals are still kept if present; returns ``None`` if nothing remains).
    """
    if output is None:
        result = None
        out = result_or_output
    else:
        result = result_or_output
        out = output

    raw = getattr(result, "time_breakdown_metrics", None) if result is not None else None
    if raw is None:
        raw = getattr(out, "time_breakdown_metrics", None)
    if raw is None:
        raw = getattr(out, "time_breakdown", None)
    if raw is None:
        rpm = getattr(out, "request_perf_metrics", None)
        raw = getattr(rpm, "time_breakdown", None) if rpm is not None else None
    if raw is None:
        return None
    if isinstance(raw, pb.output_pb2.TimeBreakdown):
        return raw

    native_steps = _get_field(raw, "step_metrics", None)
    native_chunks = _get_field(raw, "ctx_chunk_metrics", None)
    native_cgf = _get_field(raw, "ctx_gpu_forward_time", None)
    native_cgs = _get_field(raw, "ctx_gpu_sample_time", None)
    raw_steps = native_steps if native_steps is not None else _get_field(raw, "steps")
    raw_chunks = native_chunks if native_chunks is not None else _get_field(raw, "ctx_chunks")
    uses_native_schema = (
        any(x is not None for x in (native_steps, native_chunks, native_cgf, native_cgs))
        or _has_native_step_timestamps(raw_steps)
        or _has_native_step_timestamps(raw_chunks)
    )

    if uses_native_schema:
        tb_clock_mapped, tb_offset_ns, t0_s = _resolve_time_breakdown_clock_mapping(
            raw,
            host_accept_ns=host_accept_ns,
            terminal_ns=terminal_ns,
            last_token_ns=last_token_ns,
        )
    else:
        tb_clock_mapped = True
        tb_offset_ns = 0
        t0_s = 0.0

    use_int_host_anchor = host_accept_ns > 0

    def _to_step(s: object) -> ProtoMessage | None:
        if isinstance(s, pb.output_pb2.StepTiming):
            return s

        has_native_fields = any(_get_field(s, k, None) is not None for k in _NATIVE_STEP_ALL_KEYS)
        if has_native_fields:
            gf = _get_field(s, "gpu_forward_time", None)
            gs = _get_field(s, "gpu_sample_time", None)
            if not tb_clock_mapped:
                # Unaligned clock with no host/engine pairing: omit CPU stamps rather than
                # reporting zeros on a StepTiming whose proto fields are non-optional uint64.
                return None
            eff_anchor_ns = host_accept_ns if use_int_host_anchor else None
            fwd_start_us = _steady_seconds_to_rel_us(
                _get_field(s, "forward_start_time", None),
                t0_s,
                offset_ns=tb_offset_ns,
                host_accept_ns=eff_anchor_ns,
            )
            fwd_end_us = _steady_seconds_to_rel_us(
                _get_field(s, "forward_end_time", None),
                t0_s,
                offset_ns=tb_offset_ns,
                host_accept_ns=eff_anchor_ns,
            )
            raw_smp_start = _get_field(s, "sample_start_time", None)
            raw_smp_end = _get_field(s, "sample_end_time", None)
            # Intermediate chunked-prefill ctx chunks skip the sampler (None -> 0, 0).
            if raw_smp_start is None and raw_smp_end is None:
                smp_start_us = 0
                smp_end_us = 0
            else:
                smp_start_us = _steady_seconds_to_rel_us(
                    raw_smp_start,
                    t0_s,
                    offset_ns=tb_offset_ns,
                    host_accept_ns=eff_anchor_ns,
                )
                smp_end_us = _steady_seconds_to_rel_us(
                    raw_smp_end,
                    t0_s,
                    offset_ns=tb_offset_ns,
                    host_accept_ns=eff_anchor_ns,
                )
            tok_us = _steady_seconds_to_rel_us(
                _get_field(s, "token_time", None),
                t0_s,
                offset_ns=tb_offset_ns,
                host_accept_ns=eff_anchor_ns,
            )
        else:
            fwd_start_us = _as_int_or_zero(_get_field(s, "forward_start_us", 0))
            fwd_end_us = _as_int_or_zero(_get_field(s, "forward_end_us", 0))
            smp_start_us = _as_int_or_zero(_get_field(s, "sample_start_us", 0))
            smp_end_us = _as_int_or_zero(_get_field(s, "sample_end_us", 0))
            tok_us = _as_int_or_zero(_get_field(s, "token_us", 0))
            gf = _get_field(s, "gpu_forward_ms", None)
            gs = _get_field(s, "gpu_sample_ms", None)

        st = pb.output_pb2.StepTiming(
            forward_start_us=fwd_start_us,
            forward_end_us=fwd_end_us,
            sample_start_us=smp_start_us,
            sample_end_us=smp_end_us,
            token_us=tok_us,
        )
        it = _get_field(s, "iter", None)
        if it is not None:
            st.iter = _as_strict_int(it)
        if gf is not None:
            gf_f = _as_float(gf)
            if gf_f is not None:
                st.gpu_forward_ms = gf_f
        if gs is not None:
            gs_f = _as_float(gs)
            if gs_f is not None:
                st.gpu_sample_ms = gs_f
        return st

    steps = [
        st
        for x in (raw_steps if _is_non_bytes_sequence(raw_steps) else ())
        if (st := _to_step(x)) is not None
    ]
    ctx_chunks = [
        st
        for x in (raw_chunks if _is_non_bytes_sequence(raw_chunks) else ())
        if (st := _to_step(x)) is not None
    ]
    tb = pb.output_pb2.TimeBreakdown(steps=steps, ctx_chunks=ctx_chunks)
    cgf = native_cgf if native_cgf is not None else _get_field(raw, "ctx_gpu_forward_ms", None)
    if cgf is not None:
        cgf_f = _as_float(cgf)
        if cgf_f is not None:
            tb.ctx_gpu_forward_ms = cgf_f
    cgs = native_cgs if native_cgs is not None else _get_field(raw, "ctx_gpu_sample_ms", None)
    if cgs is not None:
        cgs_f = _as_float(cgs)
        if cgs_f is not None:
            tb.ctx_gpu_sample_ms = cgs_f
    if (
        uses_native_schema
        and not tb_clock_mapped
        and not steps
        and not ctx_chunks
        and not tb.HasField("ctx_gpu_forward_ms")
        and not tb.HasField("ctx_gpu_sample_ms")
    ):
        return None
    return tb


def _extract_spec_dec_fields(
    source: object,
) -> tuple[object, object, object]:
    """Extract ``(drafted, accepted, totals)`` from a counter mapping or object."""
    if source is None:
        return None, None, None
    if isinstance(source, Mapping):
        drafted = source.get("drafted_per_pos")
        if drafted is None:
            drafted = source.get("per_pos_drafted")
        accepted = source.get("accepted_per_pos")
        if accepted is None:
            accepted = source.get("per_pos_accepted")
    else:
        drafted = getattr(source, "per_pos_drafted", None)
        if drafted is None:
            drafted = getattr(source, "drafted_per_pos", None)
        accepted = getattr(source, "per_pos_accepted", None)
        if accepted is None:
            accepted = getattr(source, "accepted_per_pos", None)
    totals = _get_field(source, "spec_dec_totals")
    if totals is None:
        tot_d = _get_field(source, "total_drafted")
        tot_a = _get_field(source, "total_accepted")
        if tot_d is not None or tot_a is not None:
            totals = (_as_int_or_zero(tot_a), _as_int_or_zero(tot_d))
    return drafted, accepted, totals


def build_spec_stats(result: object, output: object) -> ProtoMessage | None:
    """Build ``output_pb2.SpecDecodingStats`` (FI-04) from output or result counters."""
    drafted: object = None
    accepted: object = None
    totals: object = None
    for source in (
        getattr(output, "_spec_dec_counters", None),
        getattr(output, "spec_dec_stats", None),
        result,
    ):
        cand_d, cand_a, cand_t = _extract_spec_dec_fields(source)
        if cand_d is not None or cand_a is not None or cand_t is not None:
            drafted, accepted, totals = cand_d, cand_a, cand_t
            break

    if drafted is None and accepted is None and totals is None:
        return None
    if _is_non_bytes_sequence(drafted):
        drafted_list = [_as_strict_int(x) for x in drafted]
    else:
        drafted_list = []
    if _is_non_bytes_sequence(accepted):
        accepted_list = [_as_strict_int(x) for x in accepted]
    else:
        accepted_list = []
    if _is_non_bytes_sequence(totals) and len(totals) >= 2:
        total_accepted, total_drafted = _as_strict_int(totals[0]), _as_strict_int(totals[1])
    else:
        total_drafted = sum(drafted_list)
        total_accepted = sum(accepted_list)
    if (
        total_drafted == 0
        and total_accepted == 0
        and not any(drafted_list)
        and not any(accepted_list)
    ):
        return None
    return pb.output_pb2.SpecDecodingStats(
        drafted_per_pos=drafted_list,
        accepted_per_pos=accepted_list,
        total_drafted=total_drafted,
        total_accepted=total_accepted,
    )


def _encode_inline_tensor_or_handle(value: object) -> ProtoMessage | None:
    """Encode an InlineTensor, raw_bytes dict, tensor, or SharedTensorContainer dict handle."""
    if value is None:
        return None
    if isinstance(value, pb.common_pb2.InlineTensor):
        return value
    if isinstance(value, Mapping):
        if "raw_bytes" in value:
            raw_dtype = value["dtype"]
            raw_shape = value["shape"]
            raw_data = value["raw_bytes"]
            if not _is_strict_int(raw_dtype):
                raise ValueError(f"Invalid handoff InlineTensor dtype: {raw_dtype!r}")
            if not _is_non_bytes_sequence(raw_shape):
                raise ValueError(f"Invalid handoff InlineTensor shape: {raw_shape!r}")
            if not isinstance(raw_data, (bytes, bytearray, memoryview)):
                raise ValueError(
                    f"Invalid handoff InlineTensor raw_bytes type: {type(raw_data).__name__}"
                )
            return pb.common_pb2.InlineTensor(
                dtype=raw_dtype,
                shape=[_as_strict_int(d) for d in raw_shape],
                data=bytes(raw_data),
            )
        if "method_key" in value:
            from tensorrt_llm._torch.shared_tensor.shared_tensor import SharedTensorContainer

            tensor = SharedTensorContainer.from_dict(dict(value)).get_local_view()
            return wire_codec.tensor_to_inline_tensor(tensor)
        raise ValueError(
            "Unsupported mapping for handoff InlineTensor (expected 'raw_bytes' or 'method_key')"
        )
    return wire_codec.tensor_to_inline_tensor(value)


def build_signed_handoff(
    out_disagg: object,
    *,
    ctx_instance_id: str,
    transfer_backend: str,
    expanded_prompt_tokens: list[int] | None = None,
    handoff_ttl_ms: int = 0,
    effective_max_tokens: int | None = None,
    max_tokens_clamped: bool = False,
    want_top_k: int | None = None,
) -> ProtoMessage:
    """Build unsigned ``disagg_pb2.SignedHandoff`` wrapping ``disagg_pb2.KvHandoff``."""
    clamped_ttl_ms = max(0, min(_UINT32_MAX, int(handoff_ttl_ms)))
    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=int(getattr(out_disagg, "disagg_request_id", 0) or 0),
        ctx_instance_id=ctx_instance_id,
        ctx_endpoint=str(getattr(out_disagg, "ctx_info_endpoint", "") or ""),
        transfer_backend=transfer_backend,
        opaque_state=bytes(getattr(out_disagg, "opaque_state", b"") or b""),
        expires_after_ms=clamped_ttl_ms,
    )

    ctx_req_id = getattr(out_disagg, "ctx_request_id", None)
    if ctx_req_id is not None:
        ho.ctx_engine_request_id = int(ctx_req_id)
        if ho.disagg_request_id == 0:
            ho.disagg_request_id = int(ctx_req_id)

    ctx_dp = getattr(out_disagg, "ctx_dp_rank", None)
    if ctx_dp is not None:
        ho.ctx_dp_rank = int(ctx_dp)

    raw_style = getattr(out_disagg, "schedule_style", None)
    if raw_style is not None:
        ho.schedule_style = (
            pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            if int(raw_style) == 1
            else pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        )
    else:
        ho.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST

    fgt = getattr(out_disagg, "first_gen_tokens", None)
    if fgt:
        ho.first_gen_tokens.extend(int(t) for t in fgt)

    fglp = getattr(out_disagg, "first_gen_log_probs", None)
    if fglp:
        for idx, pos in enumerate(fglp):
            tid = int(fgt[idx]) if (fgt and idx < len(fgt)) else 0
            if isinstance(pos, (int, float)):
                ho.first_gen_logprobs.add(token_id=tid, logprob=float(pos), rank=0)
            elif isinstance(pos, Mapping):
                sampled_lp, sampled_rk, sorted_topks = _select_logprob_candidates(
                    pos,
                    tid,
                    want_top_k=want_top_k,
                )
                topks: list[ProtoMessage] = [
                    pb.disagg_pb2.TopLogprob(token_id=cid_i, logprob=v) for cid_i, v in sorted_topks
                ]
                ho.first_gen_logprobs.add(
                    token_id=tid,
                    logprob=sampled_lp,
                    rank=sampled_rk,
                    topk=topks,
                )

    fg_logits = getattr(out_disagg, "first_gen_logits", None)
    if fg_logits:
        for t in fg_logits:
            if isinstance(t, pb.common_pb2.InlineTensor):
                ho.first_gen_logits.add().CopyFrom(t)
            elif isinstance(t, dict) and "raw_bytes" in t:
                ho.first_gen_logits.add(
                    dtype=int(t["dtype"]),
                    shape=[int(d) for d in t["shape"]],
                    data=bytes(t["raw_bytes"]),
                )
            else:
                ho.first_gen_logits.add().CopyFrom(wire_codec.tensor_to_inline_tensor(t))

    draft = getattr(out_disagg, "draft_tokens", None)
    if draft:
        ho.draft_tokens.extend(int(t) for t in draft)

    rts = getattr(out_disagg, "remote_tail_start", None)
    if rts is not None:
        ho.remote_tail_start = int(rts)

    mm_pos = getattr(out_disagg, "multimodal_positions", None)
    mm_len = getattr(out_disagg, "multimodal_lengths", None)
    if mm_pos is not None and mm_len is not None:
        ho.multimodal.positions.extend(int(x) for x in mm_pos)
        ho.multimodal.lengths.extend(int(x) for x in mm_len)

    mrope_ids = getattr(out_disagg, "mrope_position_ids_handle", None)
    if mrope_ids is None:
        mrope_ids = getattr(out_disagg, "mrope_position_ids", None)
    mrope_ids_inline = _encode_inline_tensor_or_handle(mrope_ids)
    if mrope_ids_inline is not None:
        ho.multimodal.mrope_position_ids.CopyFrom(mrope_ids_inline)

    mrope_deltas = getattr(out_disagg, "mrope_position_deltas_handle", None)
    if mrope_deltas is None:
        mrope_deltas = getattr(out_disagg, "mrope_position_deltas", None)
    mrope_deltas_inline = _encode_inline_tensor_or_handle(mrope_deltas)
    if mrope_deltas_inline is not None:
        ho.multimodal.mrope_position_deltas.CopyFrom(mrope_deltas_inline)

    if expanded_prompt_tokens:
        ho.expanded_prompt_tokens.tokens.extend(int(t) for t in expanded_prompt_tokens)

    if (
        effective_max_tokens is not None
        and ho.schedule_style != pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    ):
        ho.effective_max_tokens.CopyFrom(
            pb.disagg_pb2.EffectiveMaxTokens(
                value=int(effective_max_tokens),
                clamped=bool(max_tokens_clamped),
            )
        )

    # TRT-LLM engine emits unsigned SignedHandoff (integrity.scheme = NONE).
    return wire_codec.sign_handoff(ho, key=None)


def encode_output_tensor(
    tensor: object,
    *,
    kind: int,
    token_begin: int,
    token_end: int,
    name: str | None = None,
    blob_store: BlobStore,
    session_id: int,
    handle: int,
    preferred_deliveries: tuple[int, ...],
    max_inline_bytes: int,
) -> ProtoMessage:
    """Encode an output tensor into ``output_pb2.OutputTensor``."""
    if isinstance(tensor, pb.common_pb2.TensorRef):
        ref = tensor
    elif isinstance(tensor, dict) and "raw_bytes" in tensor:
        ref = blob_store.encode_raw_tensor_ref(
            dtype=int(tensor["dtype"]),
            shape=[int(d) for d in tensor["shape"]],
            raw=bytes(tensor["raw_bytes"]),
            session_id=session_id,
            handle=handle,
            inline_threshold_bytes=max_inline_bytes,
            allowed_deliveries=preferred_deliveries,
        )
    else:
        ref = blob_store.encode_tensor_ref(
            tensor,
            session_id=session_id,
            handle=handle,
            preferred_deliveries=preferred_deliveries,
            max_inline_bytes=max_inline_bytes,
        )

    out_tensor = pb.output_pb2.OutputTensor(
        kind=kind,
        token_range=pb.common_pb2.TokenRange(begin=token_begin, end=token_end),
        ref=ref,
    )
    if name is not None:
        out_tensor.name = name
    return out_tensor


@dataclasses.dataclass
class StreamingTensorSegment:
    """Tracks one append-only streaming segment keyed by ``(handle, seq, kind, name)``."""

    blob_id: int
    dtype: int
    trailing_shape: tuple[int, ...]
    bytes_per_token: int
    tokens_written: int = 0
    ref_emitted: bool = False


def _normalize_streaming_raw_slice(
    shape: list[int],
    raw: bytes,
    *,
    token_begin: int,
    token_end: int,
    n_tok: int,
    is_beam_replace: bool,
    eff_token_begin: int,
    eff_replace_from: int,
) -> tuple[list[int], bytes, int, int, int]:
    """Normalize a streaming slice's shape/raw bytes against ``[token_begin, token_end)``."""
    if len(shape) == 1 and (n_tok == 1 or (is_beam_replace and n_tok > 1)):
        # 1D per-step feature vector [D] represents a single token step -> shape [1, D].
        if is_beam_replace and n_tok > 1:
            eff_token_begin = token_end - 1
            n_tok = 1
            eff_replace_from = wire_codec.NO_REPLACE_FROM
        return [1, shape[0]], raw, n_tok, eff_token_begin, eff_replace_from
    if len(shape) >= 2:
        rows = shape[0]
        if rows != n_tok:
            if rows == 1 and is_beam_replace and n_tok > 1:
                eff_token_begin = token_end - 1
                n_tok = 1
                eff_replace_from = wire_codec.NO_REPLACE_FROM
            elif rows > n_tok and token_end <= rows:
                if len(raw) % rows != 0:
                    raise ValueError(
                        f"Streaming tensor raw byte length {len(raw)} is not divisible by "
                        f"axis-0 length {rows} (shape={shape})"
                    )
                bpt = len(raw) // rows
                raw = raw[token_begin * bpt : token_end * bpt]
                shape = [n_tok, *shape[1:]]
            else:
                raise ValueError(
                    f"Streaming tensor axis-0 length {rows} does not match token_range "
                    f"[{token_begin}, {token_end}) (n_tok={n_tok}, shape={shape})"
                )
        return shape, raw, n_tok, eff_token_begin, eff_replace_from
    raise ValueError(
        f"Streaming tensor shape {shape} is incompatible with token_range "
        f"[{token_begin}, {token_end}) (n_tok={n_tok})"
    )


def append_streaming_tensor_slice(
    tensor_slice: object,
    *,
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment],
    handle: int,
    seq: int,
    kind: int,
    name: str | None,
    token_begin: int,
    token_end: int,
    blob_store: BlobStore,
    session_id: int,
    replace_from: int = wire_codec.NO_REPLACE_FROM,
    preferred_deliveries: Sequence[int] | None = None,
) -> ProtoMessage:
    """Append (or overwrite for beam) one step slice into ``(handle, seq, kind, name)`` segment.

    First emission attaches ``OutputTensor.ref`` (BlobLocation); subsequent emissions omit
    ``ref`` and carry only ``token_range``.
    """
    if (
        preferred_deliveries is not None
        and pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH not in preferred_deliveries
    ):
        raise TensorDeliveryError(
            f"Streaming tensor delivery requires TENSOR_DELIVERY_BLOB_FETCH, "
            f"got negotiated deliveries {list(preferred_deliveries)}"
        )
    if token_begin < 0 or token_end <= token_begin:
        raise ValueError(
            f"Invalid streaming tensor token_range [{token_begin}, {token_end}) "
            f"(expected 0 <= token_begin < token_end)"
        )
    n_tok = token_end - token_begin
    # Beam-search streaming steps pass replace_from == token_begin >= 0 with
    # token_range=[replace_from, total_len), while real PyExecutor streaming generation_logits
    # only exposes the latest 1-token step chunk (rows == 1, or 1D [D]). Detect that case and
    # write it cleanly at [token_end - 1, token_end).
    if replace_from != wire_codec.NO_REPLACE_FROM:
        if replace_from < 0:
            raise ValueError(
                f"Invalid replace_from={replace_from} for {(handle, seq, kind, name or '')}"
            )
        if replace_from != token_begin:
            raise ValueError(
                f"Streaming tensor replace_from={replace_from} does not match "
                f"token_begin={token_begin} for {(handle, seq, kind, name or '')}"
            )
    is_beam_replace = replace_from != wire_codec.NO_REPLACE_FROM
    eff_token_begin = token_begin
    eff_replace_from = replace_from
    if isinstance(tensor_slice, dict) and "raw_bytes" in tensor_slice:
        dt = int(tensor_slice["dtype"])
        shape = [int(d) for d in tensor_slice["shape"]]
        raw = bytes(tensor_slice["raw_bytes"])
    else:
        # Native CompletionOutput exposes cumulative generation_logits / additional_generation_outputs
        # rather than per-step diffs; slice [token_begin:token_end] along axis 0 only when the
        # tensor is >= 2D (axis 0 is token dimension) so 1D per-step feature vectors [D] are not
        # sliced along their feature axis.
        t_shape = getattr(tensor_slice, "shape", None)
        if t_shape is not None:
            t_dims = [int(d) for d in t_shape]
            if len(t_dims) >= 2:
                rows = t_dims[0]
                if rows != n_tok:
                    if rows == 1 and is_beam_replace and n_tok > 1:
                        eff_token_begin = token_end - 1
                        n_tok = 1
                        eff_replace_from = wire_codec.NO_REPLACE_FROM
                    elif rows > n_tok and token_end <= rows:
                        if isinstance(tensor_slice, _SliceableTensor):
                            tensor_slice = tensor_slice[token_begin:token_end]
                    else:
                        raise ValueError(
                            f"Streaming tensor axis-0 length {rows} does not match token_range "
                            f"[{token_begin}, {token_end}) (n_tok={n_tok}, shape={t_dims})"
                        )
        dt, shape, raw = wire_codec.tensor_to_raw_bytes(tensor_slice)

    shape, raw, n_tok, eff_token_begin, eff_replace_from = _normalize_streaming_raw_slice(
        shape,
        raw,
        token_begin=token_begin,
        token_end=token_end,
        n_tok=n_tok,
        is_beam_replace=is_beam_replace,
        eff_token_begin=eff_token_begin,
        eff_replace_from=eff_replace_from,
    )

    if len(raw) % n_tok != 0:
        raise ValueError(
            f"Streaming tensor slice byte length {len(raw)} is not divisible by n_tok={n_tok} "
            f"(shape={shape})"
        )
    bytes_per_token = len(raw) // n_tok
    trailing = tuple(shape[1:]) if len(shape) > 1 else ()
    seg_key = (handle, seq, kind, name or "")
    seg = segments.get(seg_key)

    if seg is None:
        initial_data = raw
        if eff_token_begin > 0 and bytes_per_token > 0:
            initial_data = (b"\x00" * (eff_token_begin * bytes_per_token)) + raw
        loc = blob_store.create_append_blob(session_id, handle=handle, initial_data=initial_data)
        seg = StreamingTensorSegment(
            blob_id=int(getattr(loc, "blob_id")),
            dtype=dt,
            trailing_shape=trailing,
            bytes_per_token=bytes_per_token,
            tokens_written=token_end,
            ref_emitted=True,
        )
        segments[seg_key] = seg
        out_tensor = pb.output_pb2.OutputTensor(
            kind=kind,
            token_range=pb.common_pb2.TokenRange(begin=eff_token_begin, end=token_end),
            ref=pb.common_pb2.TensorRef(
                dtype=dt,
                shape=[token_end, *trailing],
                blob=loc,
            ),
        )
        if name is not None:
            out_tensor.name = name
        return out_tensor

    if dt != seg.dtype:
        raise ValueError(
            f"Streaming tensor dtype mismatch for {seg_key}: got {dt}, expected {seg.dtype}"
        )
    if trailing != seg.trailing_shape:
        raise ValueError(
            f"Streaming tensor trailing shape mismatch for {seg_key}: "
            f"got {trailing}, expected {seg.trailing_shape}"
        )
    expected_bytes = n_tok * seg.bytes_per_token
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Streaming tensor byte length mismatch for {seg_key}: "
            f"got {len(raw)}, expected {expected_bytes} "
            f"(n_tok={n_tok}, bytes_per_token={seg.bytes_per_token})"
        )

    if eff_replace_from != wire_codec.NO_REPLACE_FROM:
        if eff_replace_from < 0:
            raise ValueError(f"Invalid replace_from={eff_replace_from} for {seg_key}")
        if eff_replace_from != eff_token_begin:
            raise ValueError(
                f"Streaming tensor replace_from={eff_replace_from} does not match "
                f"token_begin={eff_token_begin} for {seg_key}"
            )
        offset_bytes = eff_replace_from * seg.bytes_per_token
        blob_store.write_at_blob(session_id, seg.blob_id, offset_bytes, raw, truncate=True)
        seg.tokens_written = token_end
    elif eff_token_begin == seg.tokens_written:
        blob_store.append_blob(session_id, seg.blob_id, raw)
        seg.tokens_written = token_end
    else:
        offset_bytes = eff_token_begin * seg.bytes_per_token
        blob_store.write_at_blob(session_id, seg.blob_id, offset_bytes, raw, truncate=False)
        seg.tokens_written = max(seg.tokens_written, token_end)

    out_tensor = pb.output_pb2.OutputTensor(
        kind=kind,
        token_range=pb.common_pb2.TokenRange(begin=eff_token_begin, end=token_end),
    )
    if name is not None:
        out_tensor.name = name
    return out_tensor


__all__ = [
    "StreamingTensorSegment",
    "append_streaming_tensor_slice",
    "build_context_chunk_stats",
    "build_prompt_logprobs_chunks",
    "build_request_timing",
    "build_signed_handoff",
    "build_spec_stats",
    "build_time_breakdown",
    "encode_output_tensor",
    "extract_token_logprobs",
    "match_stop_sequence_index",
    "resolve_finish_reason",
]
