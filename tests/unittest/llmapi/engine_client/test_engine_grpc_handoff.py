# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and shared R1/R2 golden vectors for standalone gRPC disagg handoff codec."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import math
import struct

import numpy as np
import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.llmapi.engine_client.grpc import handoff as h
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineProtocolError, EngineValidationError

pytestmark = pytest.mark.cpu_only
_C, _D, _R, _O = pb.common_pb2, pb.disagg_pb2, pb.request_pb2, pb.output_pb2
_DP, _SS = DisaggregatedParams, DisaggScheduleStyle
_KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
_DRAFT_12B = b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"
_UNK_99 = b"\x9a\x06\x04fwd1"
_TV1_SHA = "0d352c7a497cf46d754d84f29494c1ff97176bd28addcc12dd7bb8ee3009587d"
_TV2_SHA = "b3c001ded6584036da4a85ee8ca395d5627f1b34fa19a37d95bb15d52195fd65"
_TV3_SHA = "285a3e3a1d50ad8f2ceb31c1322e8453369e9d10267ff2e744077011b069e94b"
_SIGNED_MAC = "8c5a66182ae6b6b7173cf9410263ffc1805f9e548b18b76862cdf7bd4f984b22"


def _req(*, max_t: int | None = 128, min_t: int | None = None, handle: int = 1) -> _R.Request:
    req = _R.Request(handle=handle, prompt_tokens=[1, 2, 3, 4])
    req.stop.end_id = 2
    if max_t is not None:
        req.stop.max_tokens = max_t
    if min_t is not None:
        req.stop.min_tokens = min_t
    return req


def _signed(
    *,
    did: int = (1 << 40) + 77,
    cid: int | None = 42,
    dp_rank: int | None = 0,
    tail: int | None = None,
    key: bytes | None = _KEY,
    unk_kv: bool = True,
    unk_out: bool = False,
) -> tuple[bytes, _D.KvHandoff]:
    kv = _D.KvHandoff(
        disagg_request_id=did,
        ctx_instance_id="ctx-host-01",
        ctx_endpoint="10.0.0.1:9001",
        transfer_backend="nixl",
        opaque_state=b"native-nixl-state",
        schedule_style=1,
        first_gen_tokens=[55],
        draft_tokens=[56, 57],
        engine_state=_DRAFT_12B,
        expires_after_ms=30_000,
        digest_version=h.REQUEST_DIGEST_VERSION,
    )
    if cid is not None:
        kv.ctx_engine_request_id = cid
    if dp_rank is not None:
        kv.ctx_dp_rank = dp_rank
    if tail is not None:
        kv.remote_tail_start = tail
    kv_b = kv.SerializeToString() + (_UNK_99 if unk_kv else b"")
    mac_in = b"trtllm.engine.v1.SignedHandoff\x00" + struct.pack("<I", 8) + b"k2026-01" + kv_b
    mac = hmac.new(key, mac_in, hashlib.sha256).digest() if key else b""
    sh = _D.SignedHandoff(handoff_bytes=kv_b, mac=mac, key_id="k2026-01" if key else "")
    return sh.SerializeToString() + (_UNK_99 if unk_out else b""), kv


def test_magic_envelope_and_raw_zmq_rejection() -> None:
    assert h.SIGNED_HANDOFF_OPAQUE_MAGIC == b"\x00TRTLLM_SH1\x00"
    non_canon = b"\x1a\x02k1\x0a\x03abc" + _UNK_99
    wrapped = h.wrap_signed_handoff_as_opaque_state(non_canon)
    assert wrapped == h.SIGNED_HANDOFF_OPAQUE_MAGIC + non_canon
    b64 = base64.b64encode(wrapped).decode("utf-8")
    assert h.unwrap_signed_handoff_from_opaque_state(base64.b64decode(b64)) == non_canon
    for bad_w in (b"", wrapped):
        with pytest.raises(EngineValidationError) as exc:
            h.wrap_signed_handoff_as_opaque_state(bad_w)
        assert exc.value.code == _C.ERROR_CODE_HANDOFF_INVALID and isinstance(exc.value, ValueError)
    for bad in (None, b"", b"raw-zmq-state", b"\x00TRTLLM_SH1", h.SIGNED_HANDOFF_OPAQUE_MAGIC):
        with pytest.raises(EngineValidationError) as exc:
            h.unwrap_signed_handoff_from_opaque_state(bad)
        assert exc.value.code == _C.ERROR_CODE_HANDOFF_INVALID
        assert exc.value.field == "disagg.handoff"


def test_schedule_style_lookup_and_rejection() -> None:
    assert h.NATIVE_SCHEDULE_STYLE_TO_PROTO == {0: 1, 1: 2}
    assert h.PROTO_SCHEDULE_STYLE_TO_NATIVE == {1: _SS.CONTEXT_FIRST, 2: _SS.GENERATION_FIRST}
    assert (
        h.schedule_style_to_proto(_SS.CONTEXT_FIRST)
        == h.schedule_style_to_proto("context_first")
        == 1
    )
    assert (
        h.schedule_style_to_proto(_SS.GENERATION_FIRST)
        == h.schedule_style_to_proto("GENERATION_FIRST")
        == 2
    )
    assert h.schedule_style_to_proto(None, allow_none=True) == 0
    assert h.schedule_style_from_proto(1) is _SS.CONTEXT_FIRST
    assert h.schedule_style_from_proto(2) is _SS.GENERATION_FIRST
    assert h.schedule_style_from_proto(0, allow_unspecified=True) is None
    bad_n: tuple[_SS | int | str | None, ...] = (None, True, False, -1, 2, 99, "x")
    for bn in bad_n:
        with pytest.raises(EngineValidationError) as exc:
            h.schedule_style_to_proto(bn)
        assert exc.value.field == "disagg.schedule_style"
    for bp in (0, -1, 3, True, False):
        with pytest.raises(EngineValidationError) as exc:
            h.schedule_style_from_proto(bp)
        assert exc.value.field == "disagg.schedule_style"


@pytest.mark.parametrize("max_t,min_t", [(None, None), (1, None), (128, 5), (None, 5)])
def test_context_request_preserves_stop_budget(max_t: int | None, min_t: int | None) -> None:
    req, did = _req(max_t=max_t, min_t=min_t), (1 << 40) + 9
    dp = _DP(request_type="context_only", disagg_request_id=did, schedule_style=_SS.CONTEXT_FIRST)
    h.apply_context_request_disagg(req, dp)
    assert req.phase == _C.PHASE_CONTEXT_ONLY and req.disagg.request_id == did
    assert req.disagg.schedule_style == 1 and not req.disagg.HasField("handoff")
    assert req.stop.HasField("max_tokens") is (max_t is not None)
    assert max_t is None or req.stop.max_tokens == max_t
    assert min_t is None or req.stop.min_tokens == min_t


def test_context_request_validation_edges() -> None:
    req, c_only = _req(max_t=64), _DP(request_type="context_only")
    h.apply_context_request_disagg(req, c_only)
    assert not req.disagg.HasField("request_id") and req.disagg.schedule_style == 1
    with pytest.raises(EngineValidationError) as exc:
        h.apply_context_request_disagg(
            _req(), dataclasses.replace(c_only, schedule_style=_SS.GENERATION_FIRST)
        )
    assert exc.value.field == "disagg.request_id"
    req_n2 = _req()
    req_n2.sampling.num_sequences = 2
    mm_dp = dataclasses.replace(c_only, multimodal_embedding_handles=[{"a": 1}])
    for bad_r, bad_dp in ((req_n2, c_only), (_req(), mm_dp)):
        with pytest.raises(EngineValidationError) as exc:
            h.apply_context_request_disagg(bad_r, bad_dp)
        assert exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG


def test_context_response_three_terminal_cases() -> None:
    kv_g = _D.KvHandoff.FromString(bytes.fromhex("09010000000000000012066374782d3031"))
    assert wire_codec.sign_handoff(kv_g, key=_KEY, key_id="k2026-01").mac.hex() == _SIGNED_MAC

    raw_hmac, kv_b = _signed(dp_rank=0, unk_out=True)
    tk = [_D.TopLogprob(token_id=55, logprob=-0.25), _D.TopLogprob(token_id=9, logprob=-1.5)]
    kv_b.first_gen_logprobs.append(
        _D.FirstTokenLogprob(token_id=55, logprob=-0.25, rank=1, topk=tk)
    )
    t_in = wire_codec.tensor_to_inline_tensor(np.array([1.0, 2.0], np.float32))
    kv_b.first_gen_logits.append(t_in)
    pu = _C.PrefillUsage(prompt_tokens=4, cached_tokens=1)
    fi = _O.FinalInfo(usage=_O.Usage(prompt_tokens=4, completion_tokens=0), prefill_usage=pu)
    sh_rich = wire_codec.sign_handoff(kv_b, key=_KEY, key_id="k2026-01")
    extra, fin_cd, dec = (
        _O.RowExtra(handoff=sh_rich, final_info=fi),
        _C.FINISH_REASON_CONTEXT_DONE,
        h.decode_context_response,
    )
    c1 = dec(fin_cd, raw_signed_handoff=raw_hmac, row_extra=extra, prefer_torch=False)
    dp1 = c1.disaggregated_params
    assert c1.terminal_case is h.ContextTerminalCase.CONTEXT_DONE and c1.needs_generation
    assert c1.finish_reason == "length" and c1.output_token_ids == [] and c1.completion_tokens == 0
    assert dp1.ctx_dp_rank == 0 and dp1.ctx_request_id == 42
    assert dp1.disagg_request_id == (1 << 40) + 77 and dp1.ctx_info_endpoint == "10.0.0.1:9001"
    assert dp1.first_gen_tokens == [55] and dp1.draft_tokens == [56, 57]
    assert dp1.ctx_usage == h.decode_prefill_usage(pu)
    assert h.unwrap_signed_handoff_from_opaque_state(dp1.opaque_state) == raw_hmac

    dp_r = dec(fin_cd, row_extra=extra, prefer_torch=False).disaggregated_params
    assert dp_r.first_gen_log_probs is not None and 55 in dp_r.first_gen_log_probs[0]
    assert dp_r.first_gen_logits is not None
    raw_none, _ = _signed(dp_rank=None, cid=None, key=None)
    dp_n = dec(fin_cd, raw_signed_handoff=raw_none).disaggregated_params
    assert dp_n.ctx_dp_rank is None and dp_n.ctx_request_id == dp_n.disagg_request_id

    for fin in (_C.FINISH_REASON_END_ID, _C.FINISH_REASON_STOP_SEQUENCE):
        c2 = dec(fin, row_tokens=[2])
        assert c2.terminal_case is h.ContextTerminalCase.EARLY_STOP_SKIP_GEN
        assert not c2.needs_generation and c2.finish_reason == "stop"
        assert c2.output_token_ids == [2] and c2.completion_tokens == 1
        assert c2.disaggregated_params.opaque_state is None
        assert c2.disaggregated_params.ctx_request_id is None

    raw_tail, _ = _signed(tail=64, key=None)
    c3 = dec(fin_cd, raw_signed_handoff=raw_tail)
    dp3 = c3.disaggregated_params
    assert c3.terminal_case is h.ContextTerminalCase.REMOTE_TAIL_NEEDS_GEN and c3.needs_generation
    assert c3.output_token_ids == [] and c3.completion_tokens == 0 and dp3.remote_tail_start == 64
    assert dp3.first_gen_tokens == [] and dp3.draft_tokens == [] and dp3.first_gen_log_probs is None

    u1 = _O.Usage(completion_tokens=1)
    with pytest.raises(EngineProtocolError):
        dec(fin_cd, raw_signed_handoff=raw_none, row_tokens=[5])
    with pytest.raises(EngineProtocolError):
        dec(fin_cd, raw_signed_handoff=raw_none, usage=u1)
    with pytest.raises(EngineProtocolError):
        dec(_C.FINISH_REASON_END_ID, raw_signed_handoff=raw_none, row_tokens=[2])


def test_generation_request_roundtrip_and_mirror_conflicts() -> None:
    raw_hmac, _ = _signed(dp_rank=0, key=_KEY, unk_kv=True, unk_out=True)
    pu = _C.PrefillUsage(prompt_tokens=12, cached_tokens=4)
    dec = h.decode_context_response
    p_dp = dec(
        _C.FINISH_REASON_CONTEXT_DONE, raw_signed_handoff=raw_hmac, prefill_usage=pu
    ).disaggregated_params
    b64 = base64.b64encode(p_dp.opaque_state or b"").decode("utf-8")
    d_dp = dataclasses.replace(
        p_dp, request_type="generation_only", opaque_state=base64.b64decode(b64)
    )
    d_req = _req(max_t=128, min_t=5, handle=2)
    meta = h.apply_generation_request_disagg(d_req, d_dp, prompt_tail_omitted_tokens=16)
    assert d_req.phase == _C.PHASE_GENERATION_ONLY
    assert d_req.disagg.request_id == meta.disagg_request_id == (1 << 40) + 77
    assert d_req.disagg.prompt_tail_omitted_tokens == 16 and d_req.stop.max_tokens == 128
    assert d_req.stop.min_tokens == 5 and meta.raw_signed_handoff == raw_hmac
    assert d_req.disagg.prefill_usage == h.encode_prefill_usage(p_dp.ctx_usage)
    kv_v = wire_codec.verify_and_unpack_handoff(
        d_req.disagg.handoff, keys={"k2026-01": _KEY}, require_signature=True
    )
    assert kv_v.engine_state == _DRAFT_12B and _UNK_99 in d_req.disagg.handoff.handoff_bytes
    assert _UNK_99 in d_req.disagg.handoff.SerializeToString()

    bad_cases: tuple[tuple[str, _DP], ...] = (
        ("disagg.request_id", dataclasses.replace(d_dp, disagg_request_id=999)),
        ("disagg.handoff", dataclasses.replace(d_dp, ctx_request_id=999)),
        ("disagg.schedule_style", dataclasses.replace(d_dp, schedule_style=_SS.GENERATION_FIRST)),
        ("disagg.handoff", dataclasses.replace(d_dp, remote_tail_start=10)),
        ("disagg.handoff", dataclasses.replace(d_dp, opaque_state=b"raw-zmq-state")),
    )
    for exp_f, mut in bad_cases:
        with pytest.raises(EngineValidationError) as exc:
            h.apply_generation_request_disagg(_req(), mut)
        assert exc.value.code == _C.ERROR_CODE_HANDOFF_INVALID and exc.value.field == exp_f


def test_ho15_v12_golden_vectors_and_r1_isolation() -> None:
    nos, dig, tlv = (
        h.REQUEST_DIGEST_ALLOWLIST_FIELD_NOS,
        h.compute_request_digest,
        h.encode_request_digest_tlv,
    )
    assert h.REQUEST_DIGEST_DOMAIN == b"trtllm.engine.v1.RequestDigest\x00"
    assert len(nos) == 40 and 520 not in nos and list(nos) == sorted(nos)

    tv1, tv1_ex = _req(max_t=None), _req(max_t=None)
    assert len(tlv(tv1)) == 185 and dig(tv1).hex() == _TV1_SHA
    tv1_ex.sampling.num_sequences, tv1_ex.sampling.beam_width = 1, 1
    tv1_ex.stop.ignore_eos, tv1_ex.output.logprob_rank = False, True
    tv1_ex.output.tensors.generation_logits, tv1_ex.output.tensors.routed_experts = False, False
    assert dig(tv1_ex) == dig(tv1)

    tv2 = _req(max_t=128)
    tv2.sampling.temperature, tv2.sampling.top_p = 0.7, 0.95
    lb = [_R.LogitBias(token_id=42, bias=-1.5), _R.LogitBias(token_id=7, bias=2.0)]
    tv2.sampling.logit_bias.extend(lb)
    tv2.output.logprobs, tv2.output.logprob_rank = 5, False
    tv2.guided.choice.choices.extend(["yes", "no"])
    tv2.lora.adapter_id, tv2.lora.path, tv2.kv.cache_salt = 9, "/lora/a", "s1"
    assert len(tlv(tv2)) == 272 and dig(tv2).hex() == _TV2_SHA

    tv3 = _req(max_t=None)
    tv3.guided.json_object = True
    assert len(tlv(tv3)) == 194 and dig(tv3).hex() == _TV3_SHA
    r0, rn0 = _req(max_t=None), _req(max_t=None)
    r0.sampling.temperature, rn0.sampling.temperature = 0.0, math.copysign(0.0, -1.0)
    assert dig(r0) == dig(rn0)

    assert len({dig(_req(max_t=m, min_t=5 if m != 1 else 1)) for m in (None, 1, 128)}) == 3
    p_req, d_req = _req(max_t=128, min_t=5, handle=10), _req(max_t=128, min_t=5, handle=20)
    p_dp = _DP(request_type="context_only", disagg_request_id=(1 << 40) + 77)
    h.apply_context_request_disagg(p_req, p_dp)
    d_req.streaming, d_req.queue_age_us = True, 5000
    raw_h, _ = _signed()
    d_dp = _DP(
        request_type="generation_only", opaque_state=h.wrap_signed_handoff_as_opaque_state(raw_h)
    )
    h.apply_generation_request_disagg(d_req, d_dp)
    p_dig = dig(p_req)
    h.verify_request_digest(d_req, p_dig)
    d_req.stop.max_tokens = 1
    with pytest.raises(EngineValidationError) as exc:
        h.verify_request_digest(d_req, p_dig)
    assert exc.value.code == _C.ERROR_CODE_HANDOFF_INVALID

    d_exp = _R.Request(handle=99, prompt_tokens=[9, 8, 7, 6])
    d_exp.stop.end_id, d_exp.stop.max_tokens = 2, 16
    h.verify_request_digest(d_exp, dig(_req(max_t=16), expanded_prompt_tokens=[9, 8, 7, 6]))
    with pytest.raises(EngineValidationError):
        h.verify_request_digest(d_exp, b"short")
    with pytest.raises(EngineValidationError):
        dig(d_exp, digest_version=2)
