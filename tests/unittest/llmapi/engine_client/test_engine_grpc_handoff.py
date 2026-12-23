# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and golden vectors for standalone gRPC disaggregated handoff codec."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import math
import struct
from http import HTTPStatus
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.contracts.engine.v1.bindings import (
    common_pb2,
    disagg_pb2,
    output_pb2,
    request_pb2,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.llmapi.engine_client.grpc import handoff as h
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineProtocolError, EngineValidationError
from tensorrt_llm.serve.openai_protocol import PromptTokensDetails, UsageInfo

pytestmark = pytest.mark.cpu_only
_KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
_DRAFT_12B = b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
_UNK_99 = b"\x9a\x06\x04fwd1"
_SIGNED_MAC = "8c5a66182ae6b6b7173cf9410263ffc1805f9e548b18b76862cdf7bd4f984b22"


def _req(
    max_t: int | None = 128, min_t: int | None = None, toks: tuple[int, ...] = (1, 2, 3, 4)
) -> request_pb2.Request:
    req = request_pb2.Request(handle=1, prompt_tokens=list(toks))
    req.stop.end_id = 2
    if max_t is not None:
        req.stop.max_tokens = max_t
    if min_t is not None:
        req.stop.min_tokens = min_t
    return req


def _signed(
    *,
    did: int = (1 << 40) + 77,
    ctx_instance_id: str = "ctx-host-01",
    cid: int | None = 42,
    dp_rank: int | None = 0,
    tail: int | None = None,
    schedule_style: int = 1,
    digest_version: int = 0,
    request_digest: bytes = b"",
    expanded_prompt_tokens: tuple[int, ...] = (),
    key: bytes | None = _KEY,
    mac_override: bytes | None = None,
    key_id_override: str | None = None,
    unk_kv: bool = True,
    unk_out: bool = False,
) -> tuple[bytes, disagg_pb2.KvHandoff]:
    kv = disagg_pb2.KvHandoff(
        disagg_request_id=did,
        ctx_instance_id=ctx_instance_id,
        ctx_endpoint="10.0.0.1:9001",
        transfer_backend="nixl",
        opaque_state=b"native-nixl-state",
        schedule_style=schedule_style,
        first_gen_tokens=[55],
        draft_tokens=[56, 57],
        engine_state=_DRAFT_12B,
        expires_after_ms=30_000,
        digest_version=digest_version,
        request_digest=request_digest,
    )
    if expanded_prompt_tokens:
        kv.expanded_prompt_tokens.tokens.extend(expanded_prompt_tokens)
    if cid is not None:
        kv.ctx_engine_request_id = cid
    if dp_rank is not None:
        kv.ctx_dp_rank = dp_rank
    if tail is not None:
        kv.remote_tail_start = tail
    kv_b = kv.SerializeToString() + (_UNK_99 if unk_kv else b"")
    kid = key_id_override if key_id_override is not None else ("k2026-01" if key else "")
    kid_b = kid.encode("utf-8")
    if mac_override is not None:
        mac = mac_override
    elif key:
        mac_in = (
            b"trtllm.engine.v1.SignedHandoff\x00" + struct.pack("<I", len(kid_b)) + kid_b + kv_b
        )
        mac = hmac.new(key, mac_in, hashlib.sha256).digest()
    else:
        mac = b""
    sh = disagg_pb2.SignedHandoff(handoff_bytes=kv_b, mac=mac, key_id=kid)
    return sh.SerializeToString() + (_UNK_99 if unk_out else b""), kv


def test_magic_envelope_and_raw_zmq_rejection() -> None:
    assert all(hasattr(h, name) for name in h.__all__)
    assert h.SIGNED_HANDOFF_OPAQUE_MAGIC == b"\x00TRTLLM_SH1\x00"
    non_canon = b"\x1a\x02k1\x0a\x03abc" + _UNK_99
    wrapped = h.wrap_signed_handoff_as_opaque_state(non_canon)
    assert wrapped == h.SIGNED_HANDOFF_OPAQUE_MAGIC + non_canon
    b64 = base64.b64encode(wrapped).decode("utf-8")
    assert h.unwrap_signed_handoff_from_opaque_state(base64.b64decode(b64)) == non_canon
    err_inv = common_pb2.ERROR_CODE_HANDOFF_INVALID
    for bad_w in (b"", wrapped):
        with pytest.raises(EngineValidationError) as exc:
            h.wrap_signed_handoff_as_opaque_state(bad_w)
        assert exc.value.code == err_inv and isinstance(exc.value, ValueError)
    for bad in (None, b"", b"raw-zmq-state", b"\x00TRTLLM_SH1", h.SIGNED_HANDOFF_OPAQUE_MAGIC):
        with pytest.raises(EngineValidationError) as exc:
            h.unwrap_signed_handoff_from_opaque_state(bad)
        assert exc.value.code == err_inv and exc.value.field == "disagg.handoff"


def test_schedule_style_lookup_and_rejection() -> None:
    cf, gf = DisaggScheduleStyle.CONTEXT_FIRST, DisaggScheduleStyle.GENERATION_FIRST
    to_p, from_p = h.schedule_style_to_proto, h.schedule_style_from_proto
    assert h.NATIVE_SCHEDULE_STYLE_TO_PROTO == {0: 1, 1: 2}
    assert h.PROTO_SCHEDULE_STYLE_TO_NATIVE == {1: cf, 2: gf}
    assert to_p(cf) == to_p("context_first") == 1 and to_p(gf) == to_p("GENERATION_FIRST") == 2
    assert to_p(None, allow_none=True) == 0 and from_p(0, allow_unspecified=True) is None
    assert from_p(1) is cf and from_p(2) is gf
    bad_n: tuple[DisaggScheduleStyle | int | str | None, ...] = (None, True, False, -1, 2, 99, "x")
    for bn in bad_n:
        with pytest.raises(EngineValidationError) as exc:
            to_p(bn)
        assert exc.value.field == "disagg.schedule_style"
    for bp in (0, -1, 3, True, False):
        with pytest.raises(EngineValidationError) as exc:
            from_p(bp)
        assert exc.value.field == "disagg.schedule_style"


@pytest.mark.parametrize("max_t,min_t", [(None, None), (1, None), (128, 5), (None, 5)])
def test_context_request_preserves_stop_budget(max_t: int | None, min_t: int | None) -> None:
    req, did, cf = _req(max_t=max_t, min_t=min_t), (1 << 40) + 9, DisaggScheduleStyle.CONTEXT_FIRST
    dp = DisaggregatedParams(request_type="context_only", disagg_request_id=did, schedule_style=cf)
    h.apply_context_request_disagg(req, dp)
    assert req.phase == common_pb2.PHASE_CONTEXT_ONLY and req.disagg.request_id == did
    assert req.disagg.schedule_style == 1 and not req.disagg.HasField("handoff")
    assert req.stop.HasField("max_tokens") is (max_t is not None)
    assert max_t is None or req.stop.max_tokens == max_t
    assert min_t is None or req.stop.min_tokens == min_t


def test_context_request_validation_edges() -> None:
    req, c_only = _req(max_t=64), DisaggregatedParams(request_type="context_only")
    h.apply_context_request_disagg(req, c_only)
    assert not req.disagg.HasField("request_id") and req.disagg.schedule_style == 1
    gf_dp = dataclasses.replace(c_only, schedule_style=DisaggScheduleStyle.GENERATION_FIRST)
    with pytest.raises(EngineValidationError) as exc:
        h.apply_context_request_disagg(_req(), gf_dp)
    assert exc.value.field == "disagg.request_id"
    req_n2 = _req()
    req_n2.sampling.num_sequences = 2
    mm_dp = dataclasses.replace(c_only, multimodal_embedding_handles=[{"a": 1}])
    for bad_r, bad_dp in ((req_n2, c_only), (_req(), mm_dp)):
        with pytest.raises(EngineValidationError) as exc:
            h.apply_context_request_disagg(bad_r, bad_dp)
        assert exc.value.code == common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG


def test_context_response_context_done_and_rich_payload() -> None:
    kv_golden = disagg_pb2.KvHandoff.FromString(bytes.fromhex("09010000000000000012066374782d3031"))
    assert wire_codec.sign_handoff(kv_golden, key=_KEY, key_id="k2026-01").mac.hex() == _SIGNED_MAC
    raw_hmac, kv_rich = _signed(dp_rank=0, unk_out=True)
    topk = [disagg_pb2.TopLogprob(token_id=t, logprob=lp) for t, lp in ((55, -0.25), (9, -1.5))]
    kv_rich.first_gen_logprobs.add(token_id=55, logprob=-0.25, rank=1, topk=topk)
    kv_rich.first_gen_logits.append(
        wire_codec.tensor_to_inline_tensor(np.array([1.0, 2.0], np.float32))
    )
    prefill_usage = common_pb2.PrefillUsage(prompt_tokens=4, cached_tokens=1)
    final_info = output_pb2.FinalInfo(
        usage=output_pb2.Usage(prompt_tokens=4, completion_tokens=0),
        prefill_usage=prefill_usage,
    )
    extra = output_pb2.RowExtra(
        handoff=wire_codec.sign_handoff(kv_rich, key=_KEY, key_id="k2026-01"),
        final_info=final_info,
    )
    res = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE,
        raw_signed_handoff=raw_hmac,
        row_extra=extra,
        prefer_torch=False,
    )
    dp = res.disaggregated_params
    assert res.terminal_case is h.ContextTerminalCase.CONTEXT_DONE and res.needs_generation
    assert res.finish_reason == "length" and res.output_token_ids == []
    assert res.completion_tokens == 0
    assert dp.ctx_dp_rank == 0 and dp.ctx_request_id == 42
    assert dp.disagg_request_id == (1 << 40) + 77 and dp.ctx_info_endpoint == "10.0.0.1:9001"
    assert dp.first_gen_tokens == [55] and dp.draft_tokens == [56, 57]
    assert dp.ctx_usage == {
        "prompt_tokens": 4,
        "completion_tokens": 0,
        "total_tokens": 4,
        "prompt_tokens_details": {"cached_tokens": 1},
    }
    assert h.unwrap_signed_handoff_from_opaque_state(dp.opaque_state) == raw_hmac
    dp_rich = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE, row_extra=extra, prefer_torch=False
    ).disaggregated_params
    assert dp_rich.first_gen_log_probs is not None and len(dp_rich.first_gen_log_probs) == 1
    lp_map = dp_rich.first_gen_log_probs[0]
    assert isinstance(lp_map, dict) and set(lp_map) == {55, 9}
    assert lp_map[55].logprob == pytest.approx(-0.25) and lp_map[55].rank == 1
    assert lp_map[9].logprob == pytest.approx(-1.5) and lp_map[9].rank == 2
    assert dp_rich.first_gen_logits is not None and len(dp_rich.first_gen_logits) == 1
    logit_arr = dp_rich.first_gen_logits[0]
    assert isinstance(logit_arr, np.ndarray)
    assert logit_arr.shape == (2,) and logit_arr.dtype == np.float32
    assert np.array_equal(logit_arr, np.array([1.0, 2.0], np.float32))
    raw_none, _ = _signed(dp_rank=None, cid=None, key=None)
    dp_none = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw_none
    ).disaggregated_params
    assert dp_none.ctx_dp_rank is None and dp_none.ctx_request_id == dp_none.disagg_request_id
    assert dp_none.ctx_usage is None


@pytest.mark.parametrize(
    "finish_reason",
    [common_pb2.FINISH_REASON_END_ID, common_pb2.FINISH_REASON_STOP_SEQUENCE],
)
def test_context_response_early_stop_skips_generation(finish_reason: int) -> None:
    res = h.decode_context_response(finish_reason, row_tokens=[2])
    dp = res.disaggregated_params
    assert res.terminal_case is h.ContextTerminalCase.EARLY_STOP_SKIP_GEN
    assert not res.needs_generation and res.finish_reason == "stop"
    assert res.output_token_ids == [2] and res.completion_tokens == 1
    assert dp.opaque_state is None and dp.ctx_request_id is None
    res_with_usage = h.decode_context_response(
        finish_reason, row_tokens=[2], usage=output_pb2.Usage(completion_tokens=3)
    )
    assert res_with_usage.completion_tokens == 3
    with pytest.raises(EngineProtocolError):
        h.decode_context_response(finish_reason, row_tokens=())


def test_context_response_remote_tail() -> None:
    raw_tail, _ = _signed(tail=64, key=None)
    res = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw_tail
    )
    dp = res.disaggregated_params
    assert res.terminal_case is h.ContextTerminalCase.REMOTE_TAIL and res.needs_generation
    assert res.output_token_ids == [] and res.completion_tokens == 0 and dp.remote_tail_start == 64
    assert dp.first_gen_tokens == [] and dp.draft_tokens == [] and dp.first_gen_log_probs is None


@pytest.mark.parametrize(
    ("finish_reason", "row_tokens", "usage"),
    [
        (common_pb2.FINISH_REASON_CONTEXT_DONE, (5,), None),
        (common_pb2.FINISH_REASON_CONTEXT_DONE, (), output_pb2.Usage(completion_tokens=1)),
        (common_pb2.FINISH_REASON_END_ID, (2,), None),
    ],
)
def test_context_response_rejects_inconsistent_tokens_or_handoff(
    finish_reason: int,
    row_tokens: tuple[int, ...],
    usage: output_pb2.Usage | None,
) -> None:
    raw_none, _ = _signed(dp_rank=None, cid=None, key=None)
    with pytest.raises(EngineProtocolError):
        h.decode_context_response(
            finish_reason, raw_signed_handoff=raw_none, row_tokens=row_tokens, usage=usage
        )


def test_generation_request_roundtrip_and_mirror_conflicts() -> None:
    raw_hmac, _ = _signed(dp_rank=0, key=_KEY, unk_kv=True, unk_out=True)
    pu = common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=4)
    p_dp = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw_hmac, prefill_usage=pu
    ).disaggregated_params
    raw_b64 = base64.b64decode(base64.b64encode(p_dp.opaque_state or b"").decode("utf-8"))
    d_dp = dataclasses.replace(p_dp, request_type="generation_only", opaque_state=raw_b64)
    d_req = _req(128, 5)
    d_req.handle = 2
    meta = h.apply_generation_request_disagg(d_req, d_dp, prompt_tail_omitted_tokens=16)
    assert d_req.phase == common_pb2.PHASE_GENERATION_ONLY
    assert d_req.disagg.request_id == meta.disagg_request_id == (1 << 40) + 77
    assert d_req.disagg.prompt_tail_omitted_tokens == 16 and d_req.stop.max_tokens == 128
    assert d_req.stop.min_tokens == 5 and meta.raw_signed_handoff == raw_hmac
    assert d_req.disagg.prefill_usage == common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=4)
    kv_v = wire_codec.verify_and_unpack_handoff(
        d_req.disagg.handoff, keys={"k2026-01": _KEY}, require_signature=True
    )
    assert kv_v.engine_state == _DRAFT_12B and _UNK_99 in d_req.disagg.handoff.handoff_bytes
    assert _UNK_99 in d_req.disagg.handoff.SerializeToString()
    gf = DisaggScheduleStyle.GENERATION_FIRST
    bad_cases: tuple[tuple[str, DisaggregatedParams], ...] = (
        ("disagg.request_id", dataclasses.replace(d_dp, disagg_request_id=999)),
        ("disagg.handoff", dataclasses.replace(d_dp, ctx_request_id=999)),
        ("disagg.schedule_style", dataclasses.replace(d_dp, schedule_style=gf)),
        ("disagg.handoff", dataclasses.replace(d_dp, remote_tail_start=10)),
        ("disagg.handoff", dataclasses.replace(d_dp, opaque_state=b"raw-zmq-state")),
    )
    for exp_f, mut in bad_cases:
        with pytest.raises(EngineValidationError) as exc:
            h.apply_generation_request_disagg(_req(), mut)
        assert exc.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID and exc.value.field == exp_f


def _gen_dp(
    raw: bytes, *, schedule_style: DisaggScheduleStyle | None = None
) -> DisaggregatedParams:
    return DisaggregatedParams(
        request_type="generation_only",
        opaque_state=h.wrap_signed_handoff_as_opaque_state(raw),
        schedule_style=schedule_style,
    )


def test_prompt_tail_omitted_tokens_compatibility() -> None:
    raw_plain, _ = _signed(schedule_style=1, digest_version=0, request_digest=b"")
    req_ok = _req()
    h.apply_generation_request_disagg(req_ok, _gen_dp(raw_plain), prompt_tail_omitted_tokens=12)
    assert req_ok.disagg.prompt_tail_omitted_tokens == 12

    incompatible_handoffs: tuple[tuple[bytes, DisaggScheduleStyle | None], ...] = (
        (_signed(tail=32, key=None)[0], None),
        (_signed(schedule_style=2, key=None)[0], DisaggScheduleStyle.GENERATION_FIRST),
        (_signed(request_digest=b"\xaa" * 32, digest_version=0)[0], None),
        (_signed(request_digest=b"", digest_version=1)[0], None),
    )
    for raw_incompat, style in incompatible_handoffs:
        dp_incompat = _gen_dp(raw_incompat, schedule_style=style)
        # Forwarded verbatim when prompt_tail_omitted_tokens == 0.
        req_zero = _req()
        h.apply_generation_request_disagg(req_zero, dp_incompat, prompt_tail_omitted_tokens=0)
        assert req_zero.disagg.prompt_tail_omitted_tokens == 0
        # Rejected when prompt_tail_omitted_tokens > 0 (leaving req untouched).
        req_bad = _req()
        with pytest.raises(EngineValidationError) as exc:
            h.apply_generation_request_disagg(req_bad, dp_incompat, prompt_tail_omitted_tokens=4)
        assert exc.value.code == common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
        assert exc.value.field == "disagg.prompt_tail_omitted_tokens"
        assert req_bad.phase == common_pb2.PHASE_AGGREGATED and not req_bad.HasField("disagg")


@patch("tensorrt_llm.disaggregated_params.tllme")
def test_native_context_phase_params_rejects_grpc_signed_handoff_magic(
    mock_tllme: MagicMock,
) -> None:
    wrapped = h.wrap_signed_handoff_as_opaque_state(_signed()[0])
    dp_grpc = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[55],
        disagg_request_id=7,
        opaque_state=wrapped,
    )
    for buf in (wrapped, bytearray(wrapped), memoryview(wrapped)):
        setattr(dp_grpc, "opaque_state", buf)
        with pytest.raises(ValueError, match="SignedHandoff-wrapped opaque_state"):
            dp_grpc.get_context_phase_params()
    mock_tllme.ContextPhaseParams.assert_not_called()

    sentinel = MagicMock()
    mock_tllme.ContextPhaseParams.return_value = sentinel
    dp_native = dataclasses.replace(dp_grpc, opaque_state=b"native-nixl-state")
    assert dp_native.get_context_phase_params() is sentinel
    mock_tllme.ContextPhaseParams.assert_called_once_with(
        [55], 7, b"native-nixl-state", None, None, None
    )


def test_decode_context_response_protocol_error_classification() -> None:
    fin_cd, dec = common_pb2.FINISH_REASON_CONTEXT_DONE, h.decode_context_response
    empty_extra = output_pb2.RowExtra(handoff=disagg_pb2.SignedHandoff())
    wrapped_raw = h.wrap_signed_handoff_as_opaque_state(_signed()[0])
    bad_raws: list[bytes] = [b"", wrapped_raw]
    for bad_tensor in (
        common_pb2.InlineTensor(dtype=999, shape=[2], data=b"\x00" * 8),
        common_pb2.InlineTensor(dtype=common_pb2.DTYPE_F32, shape=[2, 2], data=b"\x00\x00"),
    ):
        _, kv_t = _signed(key=None, unk_kv=False)
        kv_t.first_gen_logits.append(bad_tensor)
        bad_raws.append(
            disagg_pb2.SignedHandoff(handoff_bytes=kv_t.SerializeToString()).SerializeToString()
        )
    for positions, lengths in (([0, 5], [3]), ([0], []), ([], [3]), ([0], [0])):
        _, kv_mm = _signed(key=None, unk_kv=False)
        kv_mm.multimodal.positions.extend(positions)
        kv_mm.multimodal.lengths.extend(lengths)
        bad_raws.append(
            disagg_pb2.SignedHandoff(handoff_bytes=kv_mm.SerializeToString()).SerializeToString()
        )

    calls = [
        lambda: dec(fin_cd, row_extra=empty_extra),
        lambda: getattr(h, "decode_context_response")(fin_cd, raw_signed_handoff=123),
        *[
            (lambda r=raw: dec(fin_cd, raw_signed_handoff=r, prefer_torch=False))
            for raw in bad_raws
        ],
    ]
    for fn in calls:
        with pytest.raises(EngineProtocolError) as exc:
            fn()
        assert not isinstance(exc.value, EngineValidationError)
        assert exc.value.http_status == HTTPStatus.INTERNAL_SERVER_ERROR


@pytest.mark.parametrize("bad_style", [0, 99])
@pytest.mark.parametrize("outer_style", [None, DisaggScheduleStyle.CONTEXT_FIRST])
def test_generation_request_rejects_invalid_envelope_schedule_style(
    bad_style: int, outer_style: DisaggScheduleStyle | None
) -> None:
    raw_bad_style, _ = _signed(schedule_style=bad_style, key=None)
    with pytest.raises(EngineValidationError) as exc:
        h.apply_generation_request_disagg(
            _req(), _gen_dp(raw_bad_style, schedule_style=outer_style)
        )
    assert exc.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert exc.value.field == "disagg.schedule_style"


def test_envelope_mac_and_key_id_validation() -> None:
    raw_bad_mac_len = _signed(mac_override=b"\x01" * 16, key_id_override="k2026-01")[0]
    raw_cf_mac_empty_kid = _signed(mac_override=b"\x02" * 32, key_id_override="")[0]
    raw_cf_mac_blank_kid = _signed(mac_override=b"\x02" * 32, key_id_override="   ")[0]
    raw_cf_empty_inst = _signed(ctx_instance_id="", key=None)[0]
    raw_cf_blank_inst = _signed(ctx_instance_id="  \t ", key=None)[0]
    raw_gf_signed = _signed(schedule_style=2, key=_KEY)[0]
    raw_gf_mac_only = _signed(schedule_style=2, mac_override=b"\x02" * 32, key_id_override="")[0]
    raw_gf_kid_only = _signed(schedule_style=2, mac_override=b"", key_id_override="k2026-01")[0]
    raw_gf_blank_inst = _signed(schedule_style=2, ctx_instance_id=" ", key=None)[0]
    proto_bad = (
        raw_bad_mac_len,
        raw_cf_mac_empty_kid,
        raw_cf_mac_blank_kid,
        raw_cf_empty_inst,
        raw_cf_blank_inst,
        raw_gf_mac_only,
        raw_gf_kid_only,
        raw_gf_blank_inst,
    )
    for raw_bad in (*proto_bad, raw_gf_signed):
        with pytest.raises(EngineValidationError) as exc:
            h.apply_generation_request_disagg(_req(), _gen_dp(raw_bad))
        assert exc.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID
        assert exc.value.field == "disagg.handoff"
    for raw_proto_bad in proto_bad:
        with pytest.raises(EngineProtocolError):
            h.decode_context_response(
                common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw_proto_bad
            )


def test_generation_first_context_done_signed_and_remote_tail() -> None:
    gf = DisaggScheduleStyle.GENERATION_FIRST
    fin_cd = common_pb2.FINISH_REASON_CONTEXT_DONE

    # Signed GENERATION_FIRST CONTEXT_DONE from the context host is valid and already paired.
    raw_gf_signed = _signed(schedule_style=2, key=_KEY)[0]
    ctx_gf_signed = h.decode_context_response(fin_cd, raw_signed_handoff=raw_gf_signed)
    assert ctx_gf_signed.terminal_case is h.ContextTerminalCase.CONTEXT_DONE
    assert not ctx_gf_signed.needs_generation
    assert ctx_gf_signed.disaggregated_params.schedule_style is gf
    assert (
        h.unwrap_signed_handoff_from_opaque_state(ctx_gf_signed.disaggregated_params.opaque_state)
        == raw_gf_signed
    )

    raw_gf_tail = _signed(schedule_style=2, tail=64, key=_KEY)[0]
    ctx_gf_tail = h.decode_context_response(fin_cd, raw_signed_handoff=raw_gf_tail)
    assert ctx_gf_tail.terminal_case is h.ContextTerminalCase.REMOTE_TAIL
    assert not ctx_gf_tail.needs_generation
    assert ctx_gf_tail.disaggregated_params.remote_tail_start == 64

    raw_gf_unsigned, _ = _signed(schedule_style=2, key=None)
    ctx_gf_unsigned = h.decode_context_response(fin_cd, raw_signed_handoff=raw_gf_unsigned)
    assert ctx_gf_unsigned.terminal_case is h.ContextTerminalCase.CONTEXT_DONE
    assert not ctx_gf_unsigned.needs_generation
    assert ctx_gf_unsigned.disaggregated_params.schedule_style is gf
    meta_gf = h.apply_generation_request_disagg(
        _req(),
        dataclasses.replace(ctx_gf_unsigned.disaggregated_params, request_type="generation_only"),
    )
    assert meta_gf.schedule_style is gf

    # Omitted outer schedule_style must never accept a GENERATION_FIRST envelope.
    with pytest.raises(EngineValidationError) as exc_sec:
        h.apply_generation_request_disagg(_req(), _gen_dp(raw_gf_unsigned, schedule_style=None))
    assert exc_sec.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert exc_sec.value.field == "disagg.schedule_style"


def test_generation_first_rendezvous_builder_and_template_stamping() -> None:
    ticket = disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-host-01",
        transfer_backend="nixl",
        attention_dp_rank=0,
        endpoint="10.0.0.1:9001",
        issued_at_unix_ms=1700000000000,
        ttl_ms=30_000,
        key_id="k1",
        mac=b"\x07" * 32,
    )
    signed = h.build_generation_first_handoff(ticket, 777)
    assert not signed.mac and not signed.key_id
    kv = disagg_pb2.KvHandoff.FromString(signed.handoff_bytes)
    assert kv.disagg_request_id == 777
    assert kv.ctx_instance_id == "ctx-host-01"
    assert kv.ctx_endpoint == "10.0.0.1:9001"
    assert kv.transfer_backend == "nixl"
    assert kv.HasField("ctx_dp_rank") and kv.ctx_dp_rank == 0
    assert kv.schedule_style == common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert kv.rendezvous_ticket == ticket

    # Broadcast ticket preferred over rank-specific ticket in /server_info synthesis.
    bcast = disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-host-01",
        transfer_backend="nixl",
        endpoint="10.0.0.1:9000",
        key_id="k1",
        mac=b"\x08" * 32,
    )
    info = h.build_generation_first_server_info_params([ticket, bcast])
    assert info["ctx_dp_rank"] is None
    assert info["ctx_info_endpoint"] == ["10.0.0.1:9000"]
    encoded = info["encoded_opaque_state"]
    assert isinstance(encoded, str)
    opaque_bytes = base64.b64decode(encoded)

    # Generation frontend stamps the real disagg_request_id onto the template while preserving ticket.
    req = _req(max_t=64)
    gen_dp = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=9001,
        ctx_request_id=9001,
        ctx_info_endpoint="10.0.0.1:9000",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        opaque_state=opaque_bytes,
    )
    meta = h.apply_generation_request_disagg(req, gen_dp)
    assert meta.disagg_request_id == 9001
    assert meta.schedule_style is DisaggScheduleStyle.GENERATION_FIRST
    assert req.disagg.request_id == 9001
    assert req.disagg.schedule_style == common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert meta.kv_handoff.rendezvous_ticket == bcast
    assert not req.disagg.handoff.mac and not req.disagg.handoff.key_id

    # Conflicting endpoint or dp_rank on template stamping is rejected.
    for bad_dp in (
        dataclasses.replace(gen_dp, ctx_info_endpoint="10.0.0.2:9000"),
        dataclasses.replace(gen_dp, ctx_dp_rank=1),
    ):
        with pytest.raises(EngineValidationError) as exc:
            h.apply_generation_request_disagg(_req(), bad_dp)
        assert exc.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID

    # Unstamped /server_info template with missing or zero disagg_request_id is rejected.
    for missing_id in (None, 0):
        with pytest.raises(EngineValidationError) as exc_zero:
            h.apply_generation_request_disagg(
                _req(), dataclasses.replace(gen_dp, disagg_request_id=missing_id)
            )
        assert exc_zero.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID
        assert exc_zero.value.field == "disagg.request_id"

    # Pre-stamped GENERATION_FIRST handoffs still verify ctx_info_endpoint and ctx_dp_rank mirrors.
    prestamped_opaque = h.wrap_signed_handoff_as_opaque_state(signed.SerializeToString())
    prestamped_dp = DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=777,
        ctx_request_id=777,
        ctx_info_endpoint="10.0.0.1:9001",
        ctx_dp_rank=0,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        opaque_state=prestamped_opaque,
    )
    assert h.apply_generation_request_disagg(_req(), prestamped_dp).disagg_request_id == 777
    for bad_pre in (
        dataclasses.replace(prestamped_dp, ctx_info_endpoint="10.0.0.9:9001"),
        dataclasses.replace(prestamped_dp, ctx_dp_rank=2),
    ):
        with pytest.raises(EngineValidationError) as exc_pre:
            h.apply_generation_request_disagg(_req(), bad_pre)
        assert exc_pre.value.code == common_pb2.ERROR_CODE_HANDOFF_INVALID

    # /server_info synthesis filters mismatched identity/integrity, DP topology, and oversized tickets.
    # Broadcast works even when attention_dp_size is unknown (None).
    assert (
        h.build_generation_first_server_info_params([bcast], attention_dp_size=None)["ctx_dp_rank"]
        is None
    )
    # Single-rank host may fall back to rank-0 targeted ticket; multi-rank / unknown / rank-1 return {}.
    assert (
        h.build_generation_first_server_info_params([ticket], attention_dp_size=1)["ctx_dp_rank"]
        == 0
    )
    ticket_rank1 = disagg_pb2.RendezvousTicket()
    ticket_rank1.CopyFrom(ticket)
    ticket_rank1.attention_dp_rank = 1
    assert h.build_generation_first_server_info_params([ticket], attention_dp_size=2) == {}
    assert h.build_generation_first_server_info_params([ticket_rank1], attention_dp_size=1) == {}
    assert h.build_generation_first_server_info_params([ticket], attention_dp_size=None) == {}
    assert (
        h.build_generation_first_server_info_params(
            [bcast], attention_dp_size=1, expected_instance_id="other-ctx"
        )
        == {}
    )
    assert (
        h.build_generation_first_server_info_params(
            [bcast], attention_dp_size=1, require_mac=True, valid_key_ids=frozenset({"k2"})
        )
        == {}
    )
    assert (
        h.build_generation_first_server_info_params(
            [bcast], attention_dp_size=1, max_handoff_bytes=8
        )
        == {}
    )
    assert h.build_generation_first_server_info_params([], attention_dp_size=1) == {}


def test_max_handoff_bytes_and_validate_before_mutate() -> None:
    raw, _ = _signed(key=_KEY, unk_kv=True, unk_out=True)
    wrapped, dp_gen = h.wrap_signed_handoff_as_opaque_state(raw), _gen_dp(raw)
    fin_cd, lim = common_pb2.FINISH_REASON_CONTEXT_DONE, len(raw)
    unwrap, dec, apply_gen = (
        h.unwrap_signed_handoff_from_opaque_state,
        h.decode_context_response,
        h.apply_generation_request_disagg,
    )
    assert unwrap(memoryview(wrapped), max_handoff_bytes=lim) == raw
    assert (
        dec(fin_cd, raw_signed_handoff=memoryview(raw), max_handoff_bytes=lim).raw_signed_handoff
        == raw
    )
    assert apply_gen(_req(), dp_gen, max_handoff_bytes=lim).raw_signed_handoff == raw

    req_limit = _req()
    for fn in (
        lambda: unwrap(memoryview(wrapped), max_handoff_bytes=lim - 1),
        lambda: apply_gen(req_limit, dp_gen, max_handoff_bytes=lim - 1),
    ):
        with pytest.raises(EngineValidationError) as exc:
            fn()
        assert exc.value.code == common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
        assert exc.value.field == "disagg.handoff"
    assert req_limit.phase == common_pb2.PHASE_AGGREGATED and not req_limit.HasField("disagg")

    sh_msg = disagg_pb2.SignedHandoff()
    sh_msg.ParseFromString(raw)
    for dec_fn in (
        lambda: dec(fin_cd, raw_signed_handoff=raw, max_handoff_bytes=lim - 1),
        lambda: dec(
            fin_cd, row_extra=output_pb2.RowExtra(handoff=sh_msg), max_handoff_bytes=lim - 1
        ),
    ):
        with pytest.raises(EngineProtocolError):
            dec_fn()
    for bad_limit in (0, -1, True, False):
        with pytest.raises(EngineValidationError):
            unwrap(wrapped, max_handoff_bytes=bad_limit)

    # Validate-before-mutate: failed apply_* leaves req untouched.
    req_ctx, req_gen = _req(), _req()
    dp_ctx_bad = DisaggregatedParams(
        request_type="context_only", schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )
    with pytest.raises(EngineValidationError):
        h.apply_context_request_disagg(req_ctx, dp_ctx_bad)
    assert req_ctx.phase == common_pb2.PHASE_AGGREGATED and not req_ctx.HasField("disagg")
    with pytest.raises(EngineValidationError):
        apply_gen(req_gen, dataclasses.replace(dp_gen, ctx_usage={"prompt_tokens": -1}))
    assert req_gen.phase == common_pb2.PHASE_AGGREGATED and not req_gen.HasField("disagg")


def test_handoff_dataclasses_redact_sensitive_repr() -> None:
    raw, _ = _signed(key=_KEY, expanded_prompt_tokens=(918273, 445566))
    signed = disagg_pb2.SignedHandoff()
    signed.ParseFromString(raw)
    ctx_h = h.decode_context_response(common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw)
    gen_h = h.apply_generation_request_disagg(
        _req(), dataclasses.replace(ctx_h.disaggregated_params, request_type="generation_only")
    )
    ctx_repr, gen_repr = repr(ctx_h), repr(gen_h)
    markers = ("10.0.0.1:9001", "native-nixl-state", "k2026-01", "918273", "445566") + (
        repr(signed.mac),
        "raw_signed_handoff",
        "kv_handoff",
        "disaggregated_params",
    )
    for marker in markers:
        assert marker not in ctx_repr and marker not in gen_repr
    assert "CONTEXT_DONE" in ctx_repr and str(gen_h.disagg_request_id) in gen_repr


def test_prefill_usage_encoding_precedence_and_usage_info() -> None:
    decoded = h.decode_prefill_usage(common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=4))
    assert decoded == {
        "prompt_tokens": 12,
        "completion_tokens": 0,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 4},
    }
    assert h.encode_prefill_usage(None) is None
    assert h.encode_prefill_usage({"prompt_tokens": 12, "cached_tokens": 4}) == (
        common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=4)
    )
    # Nested prompt_tokens_details.cached_tokens=0 overrides flat cached_tokens=4.
    assert h.encode_prefill_usage(
        {
            "prompt_tokens": 12,
            "cached_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
    ) == common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=0)
    usage_info = UsageInfo(
        prompt_tokens=12,
        total_tokens=12,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
    )
    assert h.encode_prefill_usage(usage_info) == common_pb2.PrefillUsage(
        prompt_tokens=12, cached_tokens=4
    )
    assert h.encode_prefill_usage(UsageInfo(prompt_tokens=12, total_tokens=12)) == (
        common_pb2.PrefillUsage(prompt_tokens=12, cached_tokens=0)
    )


@pytest.mark.parametrize(
    ("entry", "expected_kind"),
    [
        (disagg_pb2.FirstTokenLogprob(token_id=7, logprob=-0.5, rank=0), "simple"),
        (disagg_pb2.FirstTokenLogprob(token_id=-1, logprob=math.nan, rank=0), "empty"),
        (
            disagg_pb2.FirstTokenLogprob(
                token_id=55,
                logprob=-0.25,
                rank=1,
                topk=[
                    disagg_pb2.TopLogprob(token_id=55, logprob=-0.25),
                    disagg_pb2.TopLogprob(token_id=9, logprob=-1.5),
                ],
            ),
            "rich",
        ),
    ],
)
def test_first_token_logprobs_representations(
    entry: disagg_pb2.FirstTokenLogprob, expected_kind: str
) -> None:
    _, kv = _signed(key=None, unk_kv=False)
    kv.first_gen_logprobs.append(entry)
    raw = disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString()).SerializeToString()
    lps = h.decode_context_response(
        common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw
    ).disaggregated_params.first_gen_log_probs
    assert lps is not None and len(lps) == 1
    item = lps[0]
    if expected_kind == "simple":
        assert isinstance(item, float) and item == pytest.approx(-0.5)
    elif expected_kind == "empty":
        assert item == {}
    else:
        assert isinstance(item, dict) and set(item) == {55, 9}
        assert item[55].logprob == pytest.approx(-0.25) and item[55].rank == 1
        assert item[9].logprob == pytest.approx(-1.5) and item[9].rank == 2


def test_context_response_rejects_prompt_embeds_in_kv_handoff() -> None:
    _, kv = _signed(key=None, unk_kv=False)
    kv.prompt_embeds.positions.extend([0, 1])
    kv.prompt_embeds.hidden_size = 4
    kv.prompt_embeds.dtype = common_pb2.DTYPE_F32
    kv.prompt_embeds.row_digests = b"\x01" * 64
    kv.prompt_embeds.digest = b"\x02" * 32
    raw = disagg_pb2.SignedHandoff(handoff_bytes=kv.SerializeToString()).SerializeToString()
    with pytest.raises(EngineProtocolError, match=r"KvHandoff\.prompt_embeds is unsupported"):
        h.decode_context_response(common_pb2.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw)
