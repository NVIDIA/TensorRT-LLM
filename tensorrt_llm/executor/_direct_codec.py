# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wire formats for metadata and generation responses on the direct ADP path."""

from __future__ import annotations

import array
import hashlib
import hmac
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar, Optional

import msgpack

from .ipc import HmacVerificationError
from .utils import ErrorResponse, RequestRejectedError, ResponseWrapper, get_metrics_dict

# The magic identifies this wire layout. Keep scalar positions append-only
# and allocate a new magic for incompatible changes.
DIRECT_FRAME_MAGIC = 0x45
FRAME_DIRECT_RESPONSES, FRAME_RETIRE_CLIENT_IDS, FRAME_FALLBACK_RESPONSES, FRAME_DIRECT_ACK = (
    1,
    2,
    3,
    4,
)
FRAME_RETIRE_ACK = 5
FRAME_FALLBACK_ACK = 6
_VALID_TYPES = frozenset(
    (
        FRAME_DIRECT_RESPONSES,
        FRAME_RETIRE_CLIENT_IDS,
        FRAME_FALLBACK_RESPONSES,
        FRAME_DIRECT_ACK,
        FRAME_RETIRE_ACK,
        FRAME_FALLBACK_ACK,
    )
)
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_SCALARS = (
    "is_final",
    "ends_after_context",
    "return_perf_metrics",
    "cached_tokens",
    "per_pos_drafted",
    "per_pos_accepted",
    "spec_dec_totals",
    "ctx_usage",
    "remote_tail_start",
    "time_breakdown_metrics",
    "ctx_computed_tokens",
    "ctx_first_begin",
    "ctx_num_chunks",
)
_FINAL_INDEX = _SCALARS.index("is_final")
_TIMING_INDEX = _SCALARS.index("time_breakdown_metrics")
# Resolve layout once, outside the response loop.
_COPY_FIELDS = tuple(
    (i, field) for i, field in enumerate(_SCALARS) if i not in (_FINAL_INDEX, _TIMING_INDEX)
)
_PY_ATTRS = (
    "log_probs",
    "cum_log_probs",
    "first_gen_log_probs",
    "context_prompt_logprob_rows",
    "context_prompt_last_logprobs",
    "context_logits",
    "generation_logits",
    "additional_context_outputs",
    "additional_generation_outputs",
)
_ALLOWED_TORCH_DTYPES = frozenset(
    (
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "int32",
        "int64",
        "bool",
    )
)


@dataclass(slots=True)
class _DirectPyResult:
    mm_embedding_handles: ClassVar[None] = None
    mrope_position_ids_handle: ClassVar[None] = None
    mrope_position_deltas_handle: ClassVar[None] = None

    log_probs: Any = None
    cum_log_probs: Any = None
    first_gen_log_probs: Any = None
    context_prompt_logprob_rows: Any = None
    context_prompt_last_logprobs: Any = None
    context_logits: Any = None
    generation_logits: Any = None
    additional_context_outputs: Any = None
    additional_generation_outputs: Any = None
    mm_embeddings: Any = None
    mrope_position_ids: Any = None
    mrope_position_deltas: Any = None
    encoder_output: Any = None

    @property
    def _context_logits(self) -> Any:
        return self.context_logits

    @_context_logits.setter
    def _context_logits(self, value: Any) -> None:
        self.context_logits = value


def pack_direct_frame(frame_type: int, body: Any, hmac_key: bytes) -> bytes:
    if frame_type not in _VALID_TYPES:
        raise ValueError(f"Unknown direct frame type: {frame_type!r}")
    raw = bytes((DIRECT_FRAME_MAGIC, frame_type)) + msgpack.packb(body, use_bin_type=True)
    return raw + hmac.new(hmac_key, raw, hashlib.sha256).digest()


def unpack_direct_frame(raw: bytes, hmac_key: bytes) -> tuple[int, Any]:
    if len(raw) < 34:
        raise HmacVerificationError("Direct postproc frame HMAC verification failed")
    mv = memoryview(raw)
    if not hmac.compare_digest(hmac.new(hmac_key, mv[:-32], hashlib.sha256).digest(), mv[-32:]):
        raise HmacVerificationError("Direct postproc frame HMAC verification failed")
    if raw[0] != DIRECT_FRAME_MAGIC or raw[1] not in _VALID_TYPES:
        raise ValueError(f"Invalid direct frame header: {raw[:2]!r}")
    return int(raw[1]), msgpack.unpackb(mv[2:-32], raw=False, strict_map_key=False)


def _compact_host_tensor(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        t = val.detach().contiguous().cpu()
        if hasattr(t, "untyped_storage") and hasattr(t, "numel") and hasattr(t, "element_size"):
            expected_bytes = int(t.numel()) * int(t.element_size())
            if int(t.untyped_storage().nbytes()) > expected_bytes:
                t = t.clone()
        return t
    if isinstance(val, dict):
        return {k: _compact_host_tensor(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_compact_host_tensor(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_compact_host_tensor(v) for v in val)
    return val


def pack_reg_fp_prompt_ids(prompt_ids: Any) -> Any:
    """Pack eligible int32 prompt token ID lists into a compact byte buffer."""
    if not isinstance(prompt_ids, list) or not prompt_ids:
        return prompt_ids
    for tok in prompt_ids:
        if type(tok) is not int or tok < _INT32_MIN or tok > _INT32_MAX:
            return prompt_ids
    return ("I32", array.array("i", prompt_ids).tobytes())


def unpack_reg_fp_prompt_ids(prompt_ids: Any) -> Any:
    """Restore a packed int32 prompt token ID buffer back to a Python int list."""
    if (
        type(prompt_ids) is tuple
        and len(prompt_ids) == 2
        and prompt_ids[0] == "I32"
        and isinstance(prompt_ids[1], (bytes, bytearray, memoryview))
    ):
        arr = array.array("i")
        arr.frombytes(prompt_ids[1])
        return arr.tolist()
    return prompt_ids


def _validate_mm_spans(
    positions: Any, lengths: Any
) -> tuple[Optional[list[int]], Optional[list[int]]]:
    if (positions is None) != (lengths is None):
        raise ValueError("multimodal_positions and multimodal_lengths must be provided together")
    if positions is None:
        return None, None
    if not isinstance(positions, (list, tuple)) or not isinstance(lengths, (list, tuple)):
        raise ValueError("multimodal_positions and multimodal_lengths must be sequences of ints")
    pos_list: list[int] = []
    len_list: list[int] = []
    for p in positions:
        if type(p) is not int or p < 0:
            raise ValueError("multimodal_positions must be non-negative ints")
        pos_list.append(p)
    for length in lengths:
        if type(length) is not int or length <= 0:
            raise ValueError("multimodal_lengths must be positive ints")
        len_list.append(length)
    if len(pos_list) != len(len_list):
        raise ValueError("multimodal_positions and multimodal_lengths must have the same length")
    return pos_list, len_list


def build_direct_reg_fp_msg(req: Any) -> tuple:
    sp, dp = req.sampling_params, req.disaggregated_params
    # With prompt logprobs, the postprocessor consumes the logits and returns the scores.
    if getattr(sp, "return_context_logits", False) and sp.prompt_logprobs is None:
        raise ValueError("Direct postprocessing cannot return raw context logits.")
    if dp is not None and getattr(dp, "request_type", None) == "generation_only":
        base_dp = (
            "GD",
            dp.first_gen_tokens,
            dp.ctx_request_id,
            dp.disagg_request_id,
            getattr(dp, "ctx_dp_rank", None),
            getattr(dp, "ctx_info_endpoint", None),
            getattr(dp, "schedule_style", None),
            getattr(dp, "ctx_usage", None),
            getattr(dp, "remote_tail_start", None),
        )
        fglp = getattr(dp, "first_gen_log_probs", None)
        fgl = getattr(dp, "first_gen_logits", None)
        dt = getattr(dp, "draft_tokens", None)
        mm_pos = getattr(dp, "multimodal_positions", None)
        mm_len = getattr(dp, "multimodal_lengths", None)
        if mm_pos is not None or mm_len is not None:
            mm_pos_v, mm_len_v = _validate_mm_spans(mm_pos, mm_len)
            dp = (
                *base_dp,
                fglp,
                _compact_host_tensor(fgl),
                dt,
                mm_pos_v,
                mm_len_v,
            )
        elif fglp is not None or fgl is not None or dt is not None:
            dp = (*base_dp, fglp, _compact_host_tensor(fgl), dt)
        else:
            dp = base_dp
    has_plp = sp is not None and getattr(sp, "prompt_logprobs", None) is not None
    base = ("REG_FP_SYNC", req.id, sp, req.postproc_params, dp, req.streaming)
    return (*base, pack_reg_fp_prompt_ids(req.prompt_token_ids)) if has_plp else base


def decode_reg_fp_dp(dp: Any) -> Any:
    if type(dp) is tuple and dp and dp[0] == "GD":
        from ..disaggregated_params import DisaggregatedParams

        mm_pos, mm_len = None, None
        if len(dp) >= 14:
            mm_pos, mm_len = _validate_mm_spans(dp[12], dp[13])
        out = DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=dp[1],
            ctx_request_id=dp[2],
            opaque_state=None,
            disagg_request_id=dp[3],
            multimodal_positions=mm_pos,
            multimodal_lengths=mm_len,
        )
        if len(dp) >= 9:
            for attr, val in zip(
                (
                    "ctx_dp_rank",
                    "ctx_info_endpoint",
                    "schedule_style",
                    "ctx_usage",
                    "remote_tail_start",
                ),
                dp[4:9],
            ):
                if val is not None and hasattr(out, attr):
                    setattr(out, attr, val)
        if len(dp) >= 12:
            for attr, val in zip(
                (
                    "first_gen_log_probs",
                    "first_gen_logits",
                    "draft_tokens",
                ),
                dp[9:12],
            ):
                if val is not None and hasattr(out, attr):
                    setattr(out, attr, val)
        return out
    return dp


def _pack_val(v: Any) -> Any:
    if hasattr(v, "detach") and hasattr(v, "cpu"):
        import torch

        c = v.detach().contiguous().cpu()
        dt = str(c.dtype).replace("torch.", "")
        if dt not in _ALLOWED_TORCH_DTYPES:
            raise ValueError(f"Unsupported tensor dtype in direct frame: {dt!r}")
        buf = c.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {"__T__": [dt, list(c.shape), buf]}
    if hasattr(v, "logprob") and hasattr(v, "rank"):
        return {"__L__": [float(v.logprob), v.rank]}
    if isinstance(v, dict):
        return {k: _pack_val(val) for k, val in v.items()}
    return [_pack_val(x) for x in v] if isinstance(v, (list, tuple)) else v


def _unpack_val(v: Any) -> Any:
    if isinstance(v, dict):
        if "__T__" in v:
            import numpy as np
            import torch

            dt, shape, buf = v["__T__"]
            if dt not in _ALLOWED_TORCH_DTYPES:
                raise ValueError(f"Disallowed tensor dtype in direct frame: {dt!r}")
            arr = torch.from_numpy(np.frombuffer(buf, dtype=np.uint8).copy())
            return arr.view(getattr(torch, dt)).reshape(shape)
        if "__L__" in v:
            from .logprobs import Logprob

            return Logprob(logprob=float(v["__L__"][0]), rank=v["__L__"][1])
        return {k: _unpack_val(val) for k, val in v.items()}
    return [_unpack_val(x) for x in v] if isinstance(v, list) else v


def is_terminal_response(rsp: Any) -> bool:
    """An encoding error that requests cancellation still has a backend final pending."""
    if getattr(rsp, "error_msg", None) is not None:
        return not getattr(rsp, "should_abort", False)
    return bool(getattr(getattr(rsp, "result", None), "is_final", False))


def _encode_error(
    cid: int, req_id: int, error: Any, should_abort: bool, sequence: int
) -> list[Any]:
    return [
        "E",
        cid,
        str(error),
        req_id,
        should_abort,
        isinstance(error, RequestRejectedError),
        sequence,
    ]


def encode_response_item(rid: int, rsp: Any, *, sequence: int = 1) -> list[Any]:
    raw_rid = getattr(rsp, "request_id", None)
    req_id = int(rid if raw_rid is None else raw_rid)
    if isinstance(rsp, ErrorResponse) or getattr(rsp, "error_msg", None) is not None:
        return _encode_error(
            rsp.client_id,
            req_id,
            rsp.error_msg,
            bool(getattr(rsp, "should_abort", False)),
            sequence,
        )
    res, raw = rsp.result, getattr(rsp.result, "_result", None)
    if isinstance(raw, (bytes, bytearray)):
        tag, payload = "B", bytes(raw)
    else:
        src = raw if raw is not None else res
        frs = [int(getattr(fr, "value", fr)) for fr in getattr(src, "finish_reasons", [])]
        toks = [list(b) for b in getattr(src, "output_token_ids", [[]])]
        seq_i = int(getattr(src, "sequence_index", 0))
        dec_i = int(getattr(src, "decoding_iter", 0))
        is_seq_final = bool(getattr(src, "is_sequence_final", getattr(res, "is_final", False)))
        avg_dt = getattr(src, "avg_decoded_tokens_per_iter", None)
        tag = "D"
        payload = [
            bool(getattr(res, "is_final", False)),
            toks,
            frs,
            seq_i,
            dec_i,
            is_seq_final,
            None if avg_dt is None else float(avg_dt),
        ]
    try:
        py = {a: _pack_val(val) for a in _PY_ATTRS if (val := getattr(res, a, None)) is not None}
    except ValueError as exc:
        should_abort = not bool(getattr(res, "is_final", True))
        return _encode_error(
            rsp.client_id, req_id, f"Direct response encode failed: {exc}", should_abort, sequence
        )
    meta = [
        list(v) if a == "spec_dec_totals" and v is not None else v
        for a in _SCALARS
        for v in (getattr(res, a, None),)
    ]
    return ["R", req_id, rsp.client_id, tag, payload, meta, py, sequence]


def response_item_sequence(item: list[Any]) -> int:
    """Read the per-client transport sequence independently of the decoding iteration."""
    if not item or not ((item[0] == "R" and len(item) == 8) or (item[0] == "E" and len(item) == 7)):
        raise ValueError("Missing direct response sequence")
    sequence = item[-1]
    if type(sequence) is not int or sequence < 1:
        raise ValueError("Invalid direct response sequence")
    return sequence


def peek_direct_item_envelope(item: Any) -> Optional[tuple[int, int, bool]]:
    """Extract (client_id, request_id, is_final) from a raw direct item without full decode."""
    if not isinstance(item, (list, tuple)) or not item:
        return None
    try:
        tag = item[0]
        if tag == "E" and len(item) >= 4:
            cid = int(item[1])
            req_id = int(item[3])
            is_final = not bool(item[4]) if len(item) >= 5 else True
            return cid, req_id, is_final
        if tag == "R" and len(item) >= 6 and isinstance(item[5], (list, tuple)) and item[5]:
            req_id = int(item[1])
            cid = int(item[2])
            is_final = bool(item[5][_FINAL_INDEX])
            return cid, req_id, is_final
    except (TypeError, ValueError):
        return None
    return None


def decode_response_item(item: list[Any]) -> tuple[int, Any]:
    if item[0] == "E":
        should_abort = bool(item[4]) if len(item) >= 5 else False
        # Preserve client errors across the wire without serializing exceptions.
        error = RequestRejectedError(item[2]) if len(item) == 7 and item[5] is True else item[2]
        return int(item[3]), ErrorResponse(item[1], error, int(item[3]), should_abort=should_abort)
    from .._torch.pyexecutor.llm_request import LlmResponse, LlmResult
    from ..bindings import executor as tllm

    _, req_id, cid, tag, payload, meta, py = item[:7]
    py_res = _DirectPyResult(**{a: _unpack_val(py[a]) for a in _PY_ATTRS if a in py})
    if tag == "B":
        inner: Any = payload
    else:
        inner = tllm.Result()
        inner.is_final, inner.output_token_ids = bool(payload[0]), payload[1]
        inner.finish_reasons = [tllm.FinishReason(v) for v in payload[2]]
        inner.sequence_index, inner.decoding_iter = int(payload[3]), int(payload[4])
        if len(payload) >= 6:
            inner.is_sequence_final = bool(payload[5])
        if len(payload) >= 7 and payload[6] is not None:
            inner.avg_decoded_tokens_per_iter = float(payload[6])
    tbm = meta[_TIMING_INDEX] if len(meta) > _TIMING_INDEX else None
    llm_res = LlmResult(
        inner, py_res, is_final=bool(meta[_FINAL_INDEX]), time_breakdown_metrics=tbm
    )  # type: ignore[arg-type]
    for idx, attr in _COPY_FIELDS:
        if idx >= len(meta):
            break
        v = meta[idx]
        if v is None:
            continue
        setattr(llm_res, attr, tuple(v) if attr == "spec_dec_totals" else v)
    return int(req_id), LlmResponse(request_id=int(req_id), result=llm_res, client_id=cid)


def _clear_prompt_logit_fields(result: Any) -> None:
    if (py_res := getattr(result, "_py_result", None)) is not None:
        for attr in (
            "context_logits",
            "context_prompt_logprob_rows",
            "context_prompt_last_logprobs",
        ):
            if hasattr(py_res, attr):
                setattr(py_res, attr, None)


def wrap_direct_postproc_response(
    rsp: Any,
    sp: Any,
    prompt_ids: Any,
    return_perf: bool,
    scored_seq_indices: Optional[set[int]] = None,
) -> Any:
    """Compute prompt logprobs (reusing BaseWorker logic) and perf metrics in PostprocWorker."""
    lp, res = None, getattr(rsp, "result", None)
    has_ctx = res is not None and (
        getattr(res, "context_logits", None) is not None
        or getattr(res, "context_prompt_logprob_rows", None) is not None
    )
    pids = unpack_reg_fp_prompt_ids(prompt_ids) if prompt_ids is not None else None
    should_score = False
    seq_key: Optional[int] = None
    if sp and pids and getattr(sp, "prompt_logprobs", None) is not None and has_ctx:
        if scored_seq_indices is None:
            should_score = True
        elif getattr(sp, "use_beam_search", False):
            seq_key = 0
            should_score = seq_key not in scored_seq_indices
        else:
            try:
                native = res.get_result() if hasattr(res, "get_result") else res
            except Exception as exc:
                non_final = not bool(getattr(res, "is_final", True))
                return ErrorResponse(
                    rsp.client_id, str(exc), rsp.request_id, should_abort=non_final
                )
            raw_seq_idx = getattr(native, "sequence_index", None)
            if isinstance(raw_seq_idx, int) and not isinstance(raw_seq_idx, bool):
                seq_key = raw_seq_idx
                should_score = seq_key not in scored_seq_indices
    if should_score:
        from .base_worker import _compute_pytorch_prompt_logprobs

        fmt = getattr(sp, "prompt_logprobs_simple_format", False)
        lpp = SimpleNamespace(prompt_logprobs=sp.prompt_logprobs, prompt_logprobs_simple_format=fmt)
        req_ns = SimpleNamespace(prompt_token_ids=pids)
        stub = SimpleNamespace(_logprob_params=lpp, _streaming=False, _generation_request=req_ns)
        try:
            lp = _compute_pytorch_prompt_logprobs(stub, rsp)  # type: ignore[arg-type]
        except Exception as exc:
            non_final = not bool(getattr(res, "is_final", True))
            return ErrorResponse(rsp.client_id, str(exc), rsp.request_id, should_abort=non_final)
        if scored_seq_indices is not None and seq_key is not None:
            scored_seq_indices.add(seq_key)
        _clear_prompt_logit_fields(res)
    elif res is not None and has_ctx:
        # Clear residual context logits on non-prompt-logprobs or follow-up chunks so
        # PostprocWorker._handle_input never rejects unexpected context logits.
        _clear_prompt_logit_fields(res)
    try:
        req_pm = get_metrics_dict(rsp) if return_perf else None
    except Exception as exc:
        non_final = not bool(getattr(res, "is_final", True))
        return ErrorResponse(
            rsp.client_id,
            f"Postprocessing error: {exc}",
            getattr(rsp, "request_id", -1),
            should_abort=non_final,
        )
    return ResponseWrapper(rsp, lp, req_pm) if (lp is not None or req_pm is not None) else rsp


def _estimate_tensor_tree_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_estimate_tensor_tree_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tensor_tree_bytes(x) for x in obj)
    return 0


def _estimate_mapping_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, dict):
        return 64 + sum(48 + _estimate_mapping_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return 32 + sum(_estimate_mapping_bytes(x) for x in obj)
    if isinstance(obj, (bytes, bytearray, str)):
        return len(obj) + 16
    return 24


def _estimate_batch_bytes(responses: list[tuple[int, Any]]) -> int:
    total = 0
    for _rid, rsp in responses:
        res = getattr(rsp, "result", None)
        if res is None:
            total += 128
            continue
        raw = getattr(res, "_result", None)
        if isinstance(raw, (bytes, bytearray)):
            total += len(raw)
        else:
            src = raw if raw is not None else res
            total += 256 + 16 * sum(len(beam) for beam in getattr(src, "output_token_ids", ()))
        for attr in (
            "context_logits",
            "generation_logits",
            "context_prompt_last_logprobs",
            "context_prompt_logprob_rows",
            "additional_context_outputs",
            "additional_generation_outputs",
        ):
            total += _estimate_tensor_tree_bytes(getattr(res, attr, None))
        total += _estimate_mapping_bytes(getattr(res, "time_breakdown_metrics", None))
        lps = getattr(res, "log_probs", None)
        if lps:
            for beam_lps in lps:
                if isinstance(beam_lps, (list, tuple)):
                    for tok_lp in beam_lps:
                        total += 32 * len(tok_lp) if isinstance(tok_lp, dict) else 16
        fg_lps = getattr(res, "first_gen_log_probs", None)
        if fg_lps:
            for tok_lp in fg_lps:
                total += 32 * len(tok_lp) if isinstance(tok_lp, dict) else 16
    return max(total, 64)
