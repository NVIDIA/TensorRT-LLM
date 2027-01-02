# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for C++ Layer 1 ProtocolValidator (version negotiation, minor gating, unknown fields)."""

from __future__ import annotations

from types import ModuleType
from typing import cast

import pytest

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.executor.grpc.server import build_default_capabilities

pytestmark = pytest.mark.cpu_only


def _basic_request(handle: int = 1, tokens: list[int] | None = None) -> pb.request_pb2.Request:
    return pb.request_pb2.Request(
        handle=handle,
        prompt_tokens=tokens if tokens is not None else [10, 20, 30],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=2),
    )


def test_version_negotiation_and_error_code_sanitization(svc_mod: ModuleType) -> None:
    assert (svc_mod.PROTOCOL_MAJOR, svc_mod.PROTOCOL_MINOR) == (1, 5)

    for client_minor, expected_minor in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (9, 5)):
        neg = svc_mod.negotiate_protocol_version(1, client_minor)
        assert neg.ok
        assert (neg.major, neg.effective_minor) == (1, expected_minor)

    bad_major = svc_mod.negotiate_protocol_version(2, 0)
    assert not bad_major.ok
    assert bad_major.error_message

    # v1.2+ ERROR_CODE_FAILED_PRECONDITION must downgrade to INTERNAL for minor < 2, preserved for >= 2.
    fp_code = int(pb.common_pb2.ERROR_CODE_FAILED_PRECONDITION)
    assert svc_mod.sanitize_error_code_for_minor(fp_code, 2) == fp_code
    assert svc_mod.sanitize_error_code_for_minor(fp_code, 1) == int(
        pb.common_pb2.ERROR_CODE_INTERNAL
    )
    invalid_arg = int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)
    assert svc_mod.sanitize_error_code_for_minor(invalid_arg, 1) == invalid_arg


def test_minor_version_allowlist_and_capabilities_filtering(svc_mod: ModuleType) -> None:
    caps = build_default_capabilities()
    caps.mm.model_input_names.add(
        path="tensor_v1", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR
    )
    caps.mm.model_input_names.add(
        path="ext_v13", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_EXTERNAL_TENSOR
    )
    caps.mm.model_input_names.add(
        path="bytes_v13", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BYTES
    )
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    # Capabilities filtering strips v1.3 mm model_input_names kinds for minor < 3.
    caps_v12 = pb.capabilities_pb2.Capabilities.FromString(validator.filter_capabilities_bytes(2))
    caps_v13 = pb.capabilities_pb2.Capabilities.FromString(validator.filter_capabilities_bytes(3))
    assert [s.path for s in caps_v13.mm.model_input_names] == ["tensor_v1", "ext_v13", "bytes_v13"]
    assert [s.path for s in caps_v12.mm.model_input_names] == ["tensor_v1"]

    # v1.3 field (accepts_external_tensor_results) accepted on minor=3, rejected on minor=2.
    req_v13 = _basic_request(handle=42)
    req_v13.accepts_external_tensor_results = True
    batch = pb.session_pb2.SubmitBatch(requests=[req_v13])

    acc3, ack3_bytes = validator.validate_submit_batch_detailed(
        batch.SerializeToString(), batch_seq=1, effective_minor=3
    )
    ack3 = pb.common_pb2.SubmitAck.FromString(ack3_bytes)
    assert acc3 == [0]
    assert len(ack3.rejected) == 0

    acc2, ack2_bytes = validator.validate_submit_batch_detailed(
        batch.SerializeToString(), batch_seq=2, effective_minor=2
    )
    ack2 = pb.common_pb2.SubmitAck.FromString(ack2_bytes)
    assert acc2 == []
    assert len(ack2.rejected) == 1
    assert ack2.rejected[0].handle == 42
    assert ack2.rejected[0].error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    # v1.2 field (sampling.watermarking) accepted on minor=2, rejected on minor=1.
    req_v12 = _basic_request(handle=43)
    req_v12.sampling.watermarking = True
    batch_v12 = pb.session_pb2.SubmitBatch(requests=[req_v12])
    acc_m2, _ = validator.validate_submit_batch_detailed(
        batch_v12.SerializeToString(), batch_seq=3, effective_minor=2
    )
    acc_m1, ack_m1_bytes = validator.validate_submit_batch_detailed(
        batch_v12.SerializeToString(), batch_seq=4, effective_minor=1
    )
    assert acc_m2 == [0]
    assert acc_m1 == []
    assert pb.common_pb2.SubmitAck.FromString(ack_m1_bytes).rejected[0].error.code == (
        pb.common_pb2.ERROR_CODE_UNSUPPORTED
    )


def test_recursive_unknown_fields_and_mixed_batch_per_row_rejection(svc_mod: ModuleType) -> None:
    caps = build_default_capabilities()
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    # Inject an unknown varint field (field number 999, wire type 0) inside Request.sampling.
    # Tag = (999 << 3) | 0 = 7992 -> varint bytes b"\xb8\x3e", value = 1 -> b"\x01".
    req_unknown = _basic_request(handle=10)
    req_unknown.sampling.temperature = 0.5
    raw_sampling = req_unknown.sampling.SerializeToString() + b"\xb8\x3e\x01"
    # Wrap raw_sampling into Request field 20 (sampling) so unknown field is nested inside Request.sampling.
    req_good_1 = _basic_request(handle=11)
    req_bad_empty = _basic_request(handle=12, tokens=[])
    req_bad_dup = _basic_request(handle=11)  # duplicate handle in same batch
    req_good_2 = _basic_request(handle=13)

    # Assemble SubmitBatch manually so unknown field survives serialization verbatim.
    def _len_delim(field_no: int, payload: bytes) -> bytes:
        tag = (field_no << 3) | 2
        out = bytearray()
        for v in (tag, len(payload)):
            while v >= 0x80:
                out.append((v & 0x7F) | 0x80)
                v >>= 7
            out.append(v)
        out.extend(payload)
        return bytes(out)

    req_unknown_raw = _basic_request(handle=10).SerializeToString() + _len_delim(20, raw_sampling)
    raw_batch = b"".join(
        _len_delim(1, payload)
        for payload in (
            req_unknown_raw,
            req_good_1.SerializeToString(),
            req_bad_empty.SerializeToString(),
            req_bad_dup.SerializeToString(),
            req_good_2.SerializeToString(),
        )
    )

    accepted, ack_bytes = validator.validate_submit_batch_detailed(
        raw_batch,
        batch_seq=77,
        effective_minor=3,
        used_handles=[99],
    )
    ack = pb.common_pb2.SubmitAck.FromString(ack_bytes)
    assert ack.batch_seq == 77
    assert accepted == [1, 4]
    rejected_by_handle = {r.handle: r.error.code for r in ack.rejected}
    assert set(rejected_by_handle) == {10, 11, 12}
    assert rejected_by_handle[10] == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert rejected_by_handle[12] == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert rejected_by_handle[11] == pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE


def test_admission_rejection_for_draining_dead_and_inflight_cap(svc_mod: ModuleType) -> None:
    validator = svc_mod.ProtocolValidator(build_default_capabilities().SerializeToString())
    batch = pb.session_pb2.SubmitBatch(
        requests=[_basic_request(handle=1), _basic_request(handle=2)]
    )
    raw = batch.SerializeToString()

    acc_drain, ack_drain_bytes = validator.validate_submit_batch_detailed(
        raw, batch_seq=1, draining=True
    )
    ack_drain = pb.common_pb2.SubmitAck.FromString(ack_drain_bytes)
    assert acc_drain == []
    assert [r.error.code for r in ack_drain.rejected] == [
        pb.common_pb2.ERROR_CODE_DRAINING,
        pb.common_pb2.ERROR_CODE_DRAINING,
    ]

    acc_dead, ack_dead_bytes = validator.validate_submit_batch_detailed(
        raw, batch_seq=2, engine_dead=True
    )
    ack_dead = pb.common_pb2.SubmitAck.FromString(ack_dead_bytes)
    assert acc_dead == []
    assert len(ack_dead.rejected) == 2
    assert [r.handle for r in ack_dead.rejected] == [1, 2]
    assert all(r.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD for r in ack_dead.rejected)

    acc_cap, ack_cap_bytes = validator.validate_submit_batch_detailed(
        raw, batch_seq=3, current_inflight=3, max_inflight_requests=4
    )
    ack_cap = pb.common_pb2.SubmitAck.FromString(ack_cap_bytes)
    assert acc_cap == [0]
    assert len(ack_cap.rejected) == 1
    assert ack_cap.rejected[0].handle == 2
    assert ack_cap.rejected[0].error.code == pb.common_pb2.ERROR_CODE_OVERLOADED


def test_default_logprob_rank_mm_none_payload_and_error_truncation(svc_mod: ModuleType) -> None:
    caps = build_default_capabilities(vocab_size=128)
    caps.logprobs.rank = False
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    # Omitting logprob_rank defaults to true -> rejected when caps.logprobs.rank is False.
    req_rank = _basic_request(handle=10)
    req_rank.output.logprobs = 2
    # mm.mode == NONE with populated payload -> rejected with INVALID_ARGUMENT.
    req_mm = _basic_request(handle=11)
    req_mm.mm.mode = pb.request_pb2.MULTIMODAL_MODE_NONE
    req_mm.mm.media.add()
    # Huge untrusted logits processor name -> error message is truncated.
    req_lp = _basic_request(handle=12)
    req_lp.logits_processors.append("x" * 2048)

    batch = pb.session_pb2.SubmitBatch(requests=[req_rank, req_mm, req_lp])
    accepted, ack_bytes = validator.validate_submit_batch_detailed(batch.SerializeToString())
    ack = pb.common_pb2.SubmitAck.FromString(ack_bytes)
    assert accepted == []
    by_h = {r.handle: r.error for r in ack.rejected}
    assert by_h[10].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h[10].field == "output.logprob_rank"
    assert by_h[11].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_h[11].field == "mm.mode"
    assert by_h[12].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert len(by_h[12].message) < 160


def test_stop_end_id_and_pad_id_negative_one_accepted_and_below_rejected(
    svc_mod: ModuleType,
) -> None:
    """Verify stop.end_id=-1 and stop.pad_id=-1 are accepted while -2 is rejected."""
    caps = build_default_capabilities(vocab_size=128)
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    req_no_eos = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=-1, pad_id=-1),
    )
    req_bad_end = pb.request_pb2.Request(
        handle=2,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=-2, pad_id=0),
    )
    req_bad_pad = pb.request_pb2.Request(
        handle=3,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=2, pad_id=-2),
    )
    req_valid_edge = pb.request_pb2.Request(
        handle=4,
        prompt_tokens=[10, 20],
        streaming=True,
        stop=pb.request_pb2.StopParams(end_id=127, pad_id=-1),
    )
    batch = pb.session_pb2.SubmitBatch(
        requests=[req_no_eos, req_bad_end, req_bad_pad, req_valid_edge]
    )
    accepted, ack_bytes = validator.validate_submit_batch_detailed(batch.SerializeToString())
    ack = pb.common_pb2.SubmitAck.FromString(ack_bytes)
    assert accepted == [0, 3]
    assert len(ack.rejected) == 2
    by_h = {r.handle: r.error for r in ack.rejected}
    assert set(by_h) == {2, 3}
    assert by_h[2].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_h[2].field == "stop.end_id"
    assert by_h[3].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_h[3].field == "stop.pad_id"


def test_kv_retention_transfer_mode_validation(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """ProtocolValidator must reject invalid kv.retention.transfer_mode enum values pre-acceptance."""
    _ring_mod, svc_mod = native_mods
    caps = build_default_capabilities(vocab_size=128)
    caps.kv.retention = True
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    valid_modes = [
        pb.request_pb2.KV_TRANSFER_MODE_DRAM,
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    ]
    reqs = []
    for idx, mode in enumerate(valid_modes, start=1):
        r = _basic_request(handle=idx)
        r.kv.retention.decode_priority = 35
        r.kv.retention.transfer_mode = mode
        reqs.append(r)
    bad = _basic_request(handle=99)
    bad.kv.retention.decode_priority = 35
    bad.kv.retention.transfer_mode = cast(pb.request_pb2.KvTransferMode, 99)
    reqs.append(bad)

    batch = pb.session_pb2.SubmitBatch(requests=reqs)
    accepted, ack_bytes = validator.validate_submit_batch_detailed(batch.SerializeToString())
    ack = pb.common_pb2.SubmitAck.FromString(ack_bytes)
    assert accepted == [0, 1, 2]
    assert len(ack.rejected) == 1
    assert ack.rejected[0].handle == 99
    assert ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert ack.rejected[0].error.field == "kv.retention.transfer_mode"


def test_v1_4_whisper_suppress_token_ids_gating_and_bounds(svc_mod: ModuleType) -> None:
    """ProtocolValidator enforces v1.4 minor gating and [0, vocab_size) bounds on suppression tokens."""
    caps = build_default_capabilities(vocab_size=128)
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    req_begin = _basic_request(handle=10)
    req_begin.stop.begin_suppress_token_ids.extend([3, 7])
    req_sup = _basic_request(handle=11)
    req_sup.stop.suppress_token_ids.extend([0, 127])
    batch = pb.session_pb2.SubmitBatch(requests=[req_begin, req_sup])

    # Negotiated minor 3 must reject both v1.4 fields with ERROR_CODE_UNSUPPORTED.
    acc3, ack3_bytes = validator.validate_submit_batch_detailed(
        batch.SerializeToString(), batch_seq=1, effective_minor=3
    )
    ack3 = pb.common_pb2.SubmitAck.FromString(ack3_bytes)
    assert acc3 == []
    by_h3 = {r.handle: r.error for r in ack3.rejected}
    assert by_h3[10].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h3[10].field == "stop.begin_suppress_token_ids"
    assert by_h3[11].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h3[11].field == "stop.suppress_token_ids"

    # Negotiated minor 4 accepts valid [0, vocab_size) lists and rejects negative / out-of-range IDs.
    req_neg_begin = _basic_request(handle=12)
    req_neg_begin.stop.begin_suppress_token_ids.append(-1)
    req_oob_begin = _basic_request(handle=13)
    req_oob_begin.stop.begin_suppress_token_ids.append(128)
    req_neg_sup = _basic_request(handle=14)
    req_neg_sup.stop.suppress_token_ids.append(-5)
    req_oob_sup = _basic_request(handle=15)
    req_oob_sup.stop.suppress_token_ids.append(128)
    batch4 = pb.session_pb2.SubmitBatch(
        requests=[req_begin, req_sup, req_neg_begin, req_oob_begin, req_neg_sup, req_oob_sup]
    )
    acc4, ack4_bytes = validator.validate_submit_batch_detailed(
        batch4.SerializeToString(), batch_seq=2, effective_minor=4
    )
    ack4 = pb.common_pb2.SubmitAck.FromString(ack4_bytes)
    assert acc4 == [0, 1]
    by_h4 = {r.handle: r.error for r in ack4.rejected}
    assert set(by_h4) == {12, 13, 14, 15}
    for h in (12, 13):
        assert by_h4[h].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert by_h4[h].field == "stop.begin_suppress_token_ids"
    for h in (14, 15):
        assert by_h4[h].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert by_h4[h].field == "stop.suppress_token_ids"

    # Excessively long suppression lists must be rejected in Layer 1 before entering RingBridge.
    req_long_begin = _basic_request(handle=16)
    req_long_begin.stop.begin_suppress_token_ids.extend([1] * 4097)
    req_long_sup = _basic_request(handle=17)
    req_long_sup.stop.suppress_token_ids.extend([2] * 4097)
    batch_long = pb.session_pb2.SubmitBatch(requests=[req_long_begin, req_long_sup])
    acc_long, ack_long_bytes = validator.validate_submit_batch_detailed(
        batch_long.SerializeToString(), batch_seq=3, effective_minor=4
    )
    ack_long = pb.common_pb2.SubmitAck.FromString(ack_long_bytes)
    assert acc_long == []
    by_h_long = {r.handle: r.error for r in ack_long.rejected}
    assert by_h_long[16].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_h_long[16].field == "stop.begin_suppress_token_ids"
    assert by_h_long[17].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_h_long[17].field == "stop.suppress_token_ids"


def test_v1_5_fields_minor_gating_and_capabilities_filtering(svc_mod: ModuleType) -> None:
    """ProtocolValidator gates v1.5 Request/Disagg fields and filters v1.5 Capabilities for minor < 5."""
    caps = build_default_capabilities(vocab_size=128)
    caps.model.prompt_embeds = True
    caps.disagg.transfer_backend = "nixl"
    caps.disagg.phases.extend(
        [
            pb.common_pb2.PHASE_AGGREGATED,
            pb.common_pb2.PHASE_CONTEXT_ONLY,
            pb.common_pb2.PHASE_GENERATION_ONLY,
            pb.common_pb2.PHASE_ENCODER_ONLY,
        ]
    )
    caps.disagg.encoder_disagg = True
    caps.disagg.min_prompt_tail_tokens = 4
    caps.disagg.prompt_embeds_handoff = True
    caps.disagg.encoder_only = True
    caps.disagg.encoder_handoff_consumer = True
    caps.disagg.encoder_external_tensor_handles = True
    caps.disagg.encoder_encoded_media_ref = True
    caps.disagg.mrope_handoff = True
    caps.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256
    caps.disagg.integrity.key_ids.append("k-enc")
    caps.disagg.extra.ext_namespace = "disagg.vendor"
    caps.disagg.extra.entries.add(key="flag", value=pb.common_pb2.TypedValue(bool_value=True))
    caps.ext.namespaces.add(ext_namespace="mm.io")
    ns_disagg = caps.ext.namespaces.add(ext_namespace="disagg.vendor")
    ns_disagg.keys.add(key="flag", kind=pb.common_pb2.TYPED_VALUE_KIND_BOOL)
    caps.ext.max_bytes = 256
    validator = svc_mod.ProtocolValidator(caps.SerializeToString())

    # Capabilities filtering strips v1.5 model/disagg/ext additions for minor=4, preserves for minor=5.
    caps_v14 = pb.capabilities_pb2.Capabilities.FromString(validator.filter_capabilities_bytes(4))
    caps_v15 = pb.capabilities_pb2.Capabilities.FromString(validator.filter_capabilities_bytes(5))
    assert caps_v15.model.prompt_embeds is True
    assert caps_v14.model.prompt_embeds is False
    assert pb.common_pb2.PHASE_ENCODER_ONLY in list(caps_v15.disagg.phases)
    assert pb.common_pb2.PHASE_ENCODER_ONLY not in list(caps_v14.disagg.phases)
    assert caps_v15.disagg.encoder_disagg is True
    assert caps_v14.disagg.encoder_disagg is False
    assert caps_v15.disagg.min_prompt_tail_tokens == caps.disagg.min_prompt_tail_tokens
    assert caps_v14.disagg.min_prompt_tail_tokens == 0
    assert caps_v15.disagg.prompt_embeds_handoff is True
    assert not caps_v14.disagg.prompt_embeds_handoff
    assert caps_v15.disagg.encoder_only is True
    assert not caps_v14.disagg.encoder_only
    assert caps_v15.disagg.encoder_handoff_consumer is True
    assert not caps_v14.disagg.encoder_handoff_consumer
    assert caps_v15.disagg.encoder_external_tensor_handles is True
    assert not caps_v14.disagg.encoder_external_tensor_handles
    assert caps_v15.disagg.encoder_encoded_media_ref is True
    assert not caps_v14.disagg.encoder_encoded_media_ref
    assert caps_v15.disagg.mrope_handoff is True
    assert not caps_v14.disagg.mrope_handoff
    assert caps_v15.disagg.HasField("extra")
    assert caps_v15.disagg.extra.ext_namespace == "disagg.vendor"
    assert len(caps_v15.disagg.extra.entries) == 1
    assert caps_v15.disagg.extra.entries[0].key == "flag"
    assert caps_v15.disagg.extra.entries[0].value.bool_value is True
    assert not caps_v14.disagg.HasField("extra")
    assert [ns.ext_namespace for ns in caps_v14.ext.namespaces] == ["mm.io"]
    assert [ns.ext_namespace for ns in caps_v15.ext.namespaces] == ["mm.io", "disagg.vendor"]

    # v1.5 Request fields rejected on effective_minor=4 with ERROR_CODE_UNSUPPORTED.
    req_pe = _basic_request(handle=20)
    req_pe.prompt_embeds.hidden_size = 8
    req_enc = _basic_request(handle=21)
    req_enc.phase = pb.common_pb2.PHASE_ENCODER_ONLY
    req_extra = _basic_request(handle=22)
    req_extra.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
    req_extra.disagg.extra.ext_namespace = "disagg.vendor"
    req_eh = _basic_request(handle=23)
    req_eh.encoder_handoff.handoff_bytes = b"enc"
    batch = pb.session_pb2.SubmitBatch(requests=[req_pe, req_enc, req_extra, req_eh])
    acc4, ack4_bytes = validator.validate_submit_batch_detailed(
        batch.SerializeToString(), batch_seq=1, effective_minor=4
    )
    ack4 = pb.common_pb2.SubmitAck.FromString(ack4_bytes)
    assert acc4 == []
    by_h4 = {r.handle: r.error for r in ack4.rejected}
    assert by_h4[20].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h4[20].field == "prompt_embeds"
    assert by_h4[21].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h4[21].field == "phase"
    assert by_h4[22].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h4[22].field == "disagg.extra"
    assert by_h4[23].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h4[23].field == "encoder_handoff"

    # At effective_minor=5: valid PHASE_ENCODER_ONLY, E->PD (AGGREGATED + SignedEncoderHandoff),
    # E->P (CONTEXT_ONLY + SignedEncoderHandoff + registered disagg.extra), and prompt_embeds pass.
    req_epd_ok = _basic_request(handle=30)
    req_epd_ok.encoder_handoff.handoff_bytes = b"enc"
    req_epd_ok.encoder_handoff.key_id = "k-enc"
    req_epd_ok.encoder_handoff.mac = b"\xaa" * 32
    req_ctx_ok = _basic_request(handle=31)
    req_ctx_ok.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
    req_ctx_ok.prompt_embeds.hidden_size = 8
    req_ctx_ok.encoder_handoff.CopyFrom(req_epd_ok.encoder_handoff)
    req_ctx_ok.disagg.extra.ext_namespace = "disagg.vendor"
    req_ctx_ok.disagg.extra.entries.add(key="flag", value=pb.common_pb2.TypedValue(bool_value=True))
    req_enc_ok = _basic_request(handle=32)
    req_enc_ok.phase = pb.common_pb2.PHASE_ENCODER_ONLY
    acc_ok, ack_ok_bytes = validator.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(
            requests=[req_epd_ok, req_ctx_ok, req_enc_ok]
        ).SerializeToString(),
        batch_seq=2,
        effective_minor=5,
    )
    assert acc_ok == [0, 1, 2]
    assert len(pb.common_pb2.SubmitAck.FromString(ack_ok_bytes).rejected) == 0

    # At effective_minor=5: verify fail-closed checks on PHASE_AGGREGATED+disagg,
    # SignedEncoderHandoff integrity/phase, unregistered disagg.extra, and prompt_embeds_handoff.
    req_agg_disagg = _basic_request(handle=40)
    req_agg_disagg.disagg.request_id = 1
    req_eh_unsigned = _basic_request(handle=41)
    req_eh_unsigned.encoder_handoff.handoff_bytes = b"enc"
    req_eh_bad_kid = _basic_request(handle=42)
    req_eh_bad_kid.encoder_handoff.handoff_bytes = b"enc"
    req_eh_bad_kid.encoder_handoff.key_id = "k-unknown"
    req_eh_bad_kid.encoder_handoff.mac = b"\xbb" * 32
    req_eh_gen = _basic_request(handle=43)
    req_eh_gen.phase = pb.common_pb2.PHASE_GENERATION_ONLY
    req_eh_gen.encoder_handoff.CopyFrom(req_epd_ok.encoder_handoff)
    req_bad_ext_key = _basic_request(handle=44)
    req_bad_ext_key.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
    req_bad_ext_key.disagg.extra.ext_namespace = "disagg.vendor"
    req_bad_ext_key.disagg.extra.entries.add(
        key="unknown", value=pb.common_pb2.TypedValue(bool_value=True)
    )
    req_bad_ext_kind = _basic_request(handle=45)
    req_bad_ext_kind.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
    req_bad_ext_kind.disagg.extra.ext_namespace = "disagg.vendor"
    req_bad_ext_kind.disagg.extra.entries.add(
        key="flag", value=pb.common_pb2.TypedValue(i64_value=1)
    )
    req_enc_pe = _basic_request(handle=46)
    req_enc_pe.phase = pb.common_pb2.PHASE_ENCODER_ONLY
    req_enc_pe.prompt_embeds.hidden_size = 8
    acc_bad, ack_bad_bytes = validator.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(
            requests=[
                req_agg_disagg,
                req_eh_unsigned,
                req_eh_bad_kid,
                req_eh_gen,
                req_bad_ext_key,
                req_bad_ext_kind,
                req_enc_pe,
            ]
        ).SerializeToString(),
        batch_seq=3,
        effective_minor=5,
    )
    assert acc_bad == []
    by_bad = {r.handle: r.error for r in pb.common_pb2.SubmitAck.FromString(ack_bad_bytes).rejected}
    assert by_bad[40].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_bad[40].field == "disagg"
    assert by_bad[41].code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert by_bad[41].field == "encoder_handoff"
    assert by_bad[42].code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert by_bad[42].field == "encoder_handoff"
    assert by_bad[43].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_bad[43].field == "encoder_handoff"
    assert by_bad[44].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_bad[44].field == "disagg.vendor.unknown"
    assert by_bad[45].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_bad[45].field == "disagg.vendor.flag"
    assert by_bad[46].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_bad[46].field == "prompt_embeds"

    # HMAC_SHA256 rejects wrong-length MAC (!= 32 bytes); INTEGRITY_SCHEME_NONE rejects non-empty
    # MAC; unknown IntegrityScheme fails closed; fixed-role encoder-only (model.prompt_embeds=False)
    # still returns INVALID_ARGUMENT for prompt_embeds.
    req_eh_short_mac = _basic_request(handle=48)
    req_eh_short_mac.encoder_handoff.handoff_bytes = b"enc"
    req_eh_short_mac.encoder_handoff.key_id = "k-enc"
    req_eh_short_mac.encoder_handoff.mac = b"\xaa" * 16
    acc_sm, ack_sm_bytes = validator.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(requests=[req_eh_short_mac]).SerializeToString(),
        batch_seq=4,
        effective_minor=5,
    )
    assert acc_sm == []
    rej_sm = pb.common_pb2.SubmitAck.FromString(ack_sm_bytes).rejected[0].error
    assert rej_sm.code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert rej_sm.field == "encoder_handoff"

    caps_none = pb.capabilities_pb2.Capabilities()
    caps_none.CopyFrom(caps)
    caps_none.model.prompt_embeds = False
    caps_none.disagg.integrity.scheme = pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
    caps_none.disagg.integrity.ClearField("key_ids")
    v_none = svc_mod.ProtocolValidator(caps_none.SerializeToString())
    acc_n, ack_n_bytes = v_none.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(requests=[req_epd_ok, req_enc_pe]).SerializeToString(),
        batch_seq=5,
        effective_minor=5,
    )
    assert acc_n == []
    by_n = {r.handle: r.error for r in pb.common_pb2.SubmitAck.FromString(ack_n_bytes).rejected}
    assert by_n[30].code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
    assert by_n[30].field == "encoder_handoff"
    assert by_n[46].code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert by_n[46].field == "prompt_embeds"

    caps_unk_scheme = pb.capabilities_pb2.Capabilities()
    caps_unk_scheme.CopyFrom(caps_none)
    # Wire field 1 (scheme) = varint 99 (unknown IntegrityScheme enum value).
    caps_unk_scheme.disagg.integrity.ParseFromString(b"\x08\x63")
    v_unk_scheme = svc_mod.ProtocolValidator(caps_unk_scheme.SerializeToString())
    acc_us, ack_us_bytes = v_unk_scheme.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(requests=[req_epd_ok, req_eh]).SerializeToString(),
        batch_seq=6,
        effective_minor=5,
    )
    assert acc_us == []
    by_us = {r.handle: r.error for r in pb.common_pb2.SubmitAck.FromString(ack_us_bytes).rejected}
    assert set(by_us) == {30, 23}
    for h in (30, 23):
        assert by_us[h].code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID
        assert by_us[h].field == "encoder_handoff"

    # PromptEmbeds on CONTEXT_ONLY requires prompt_embeds_handoff capability.
    caps_no_pe_ho = pb.capabilities_pb2.Capabilities()
    caps_no_pe_ho.CopyFrom(caps)
    caps_no_pe_ho.disagg.prompt_embeds_handoff = False
    v_no_pe_ho = svc_mod.ProtocolValidator(caps_no_pe_ho.SerializeToString())
    req_ctx_pe = _basic_request(handle=47)
    req_ctx_pe.phase = pb.common_pb2.PHASE_CONTEXT_ONLY
    req_ctx_pe.prompt_embeds.hidden_size = 8
    acc_pe_ho, ack_pe_ho_bytes = v_no_pe_ho.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(requests=[req_ctx_pe]).SerializeToString(),
        batch_seq=4,
        effective_minor=5,
    )
    assert acc_pe_ho == []
    rej_pe_ho = pb.common_pb2.SubmitAck.FromString(ack_pe_ho_bytes).rejected[0].error
    assert rej_pe_ho.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    assert rej_pe_ho.field == "prompt_embeds"

    # Default aggregated capabilities at effective_minor=5 reject unsupported prompt_embeds,
    # encoder_handoff, and PHASE_ENCODER_ONLY.
    agg_validator = svc_mod.ProtocolValidator(
        build_default_capabilities(vocab_size=128).SerializeToString()
    )
    acc5, ack5_bytes = agg_validator.validate_submit_batch_detailed(
        pb.session_pb2.SubmitBatch(requests=[req_pe, req_enc, req_eh]).SerializeToString(),
        batch_seq=5,
        effective_minor=5,
    )
    ack5 = pb.common_pb2.SubmitAck.FromString(ack5_bytes)
    assert acc5 == []
    by_h5 = {r.handle: r.error for r in ack5.rejected}
    assert by_h5[20].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h5[20].field == "prompt_embeds"
    assert by_h5[21].code == pb.common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED
    assert by_h5[21].field == "phase"
    assert by_h5[23].code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert by_h5[23].field == "encoder_handoff"


_AUDITED_REQUEST_PROTO_FIELDS: dict[str, tuple[tuple[int, str], ...]] = {
    "Request": (
        (1, "handle"),
        (2, "request_id"),
        (3, "prompt_tokens"),
        (4, "encoder_input_tokens"),
        (5, "phase"),
        (6, "streaming"),
        (7, "queue_age_us"),
        (8, "arrival_time_ns"),
        (10, "mm"),
        (20, "sampling"),
        (40, "stop"),
        (47, "output"),
        (53, "logits_processors"),
        (54, "guided"),
        (55, "lora"),
        (60, "sched"),
        (66, "kv"),
        (69, "trace"),
        (70, "disagg"),
        (71, "accepts_external_tensor_results"),
        (72, "prompt_embeds"),
        (74, "encoder_handoff"),
    ),
    "MediaItem": (
        (1, "modality"),
        (2, "url"),
        (3, "data"),
        (4, "blob"),
        (5, "mime_type"),
        (6, "uuid"),
        (7, "placeholder_index"),
    ),
    "MultimodalItem": (
        (1, "hash"),
        (2, "uuid"),
        (3, "position"),
        (4, "length"),
        (5, "run_positions"),
        (6, "run_lengths"),
    ),
    "ModelInput": (
        (1, "path"),
        (2, "tensor"),
        (3, "i64_list"),
        (4, "f64_list"),
        (5, "bool_value"),
        (6, "i64_value"),
        (7, "f64_value"),
        (8, "string_value"),
        (9, "sequence"),
        (10, "mapping"),
        (11, "null_value"),
        (12, "external_tensor"),
        (13, "embedding_index"),
        (14, "bytes_value"),
    ),
    "ModelInputList": ((1, "values"), (2, "is_tuple")),
    "ModelInputMapping": ((1, "entries"),),
    "ModelInputNull": (),
    "PrecomputedEmbedding": ((1, "item_index"), (2, "tensor")),
    "MultimodalEmbeddingItem": (
        (1, "modality"),
        (2, "item_hash"),
        (3, "prompt_offset"),
        (4, "token_length"),
        (10, "tensor"),
        (11, "handle"),
    ),
    "MultimodalRuntimeData": (
        (1, "past_seen_token_num"),
        (2, "chunk_end_pos"),
        (3, "embed_mask_cumsum"),
    ),
    "MultimodalItemRef": ((1, "modality"), (2, "index")),
    "MultimodalPartition": (
        (1, "modality"),
        (2, "field"),
        (3, "item_axis"),
        (4, "item_lengths"),
        (5, "has_item_lengths"),
        (6, "negative_item_axis"),
    ),
    "MultimodalItemMetadata": (
        (1, "item_refs"),
        (2, "encoder_token_lengths"),
        (3, "output_embedding_lengths"),
        (4, "partitions"),
        (5, "empty_partition_modalities"),
    ),
    "MultimodalInput": (
        (1, "mode"),
        (2, "media"),
        (3, "io_options"),
        (4, "processor_options"),
        (5, "items"),
        (6, "model_inputs"),
        (7, "embeddings"),
        (8, "item_metadata"),
        (9, "has_null_uuids"),
        (11, "embedding_items"),
        (12, "mrope_position_ids"),
        (13, "mrope_position_deltas"),
        (14, "multimodal_input_layout"),
        (15, "multimodal_hashes"),
        (16, "disagg_embedding_handles"),
        (17, "embedding_structure"),
        (18, "runtime"),
        (19, "input_ids_start_offset"),
        (20, "disagg_prompt_offsets"),
        (21, "disagg_token_lengths"),
        (22, "has_empty_disagg_embedding_handles"),
        (23, "has_empty_multimodal_hashes"),
    ),
    "LogitBias": ((1, "token_id"), (2, "bias")),
    "SamplingParams": (
        (1, "num_sequences"),
        (2, "beam_width"),
        (3, "num_return_beams"),
        (4, "beam_width_array"),
        (5, "temperature"),
        (6, "top_k"),
        (7, "top_p"),
        (8, "top_p_decay"),
        (9, "top_p_min"),
        (10, "top_p_reset_ids"),
        (11, "min_p"),
        (12, "seed"),
        (13, "repetition_penalty"),
        (14, "presence_penalty"),
        (15, "frequency_penalty"),
        (16, "prompt_ignore_length"),
        (17, "no_repeat_ngram_size"),
        (18, "length_penalty"),
        (19, "early_stopping"),
        (20, "beam_search_diversity_rate"),
        (21, "logit_bias"),
        (22, "logprobs_mode"),
        (23, "use_beam_search"),
        (24, "watermarking"),
        (25, "decoder_output_token_prefix"),
    ),
    "StopParams": (
        (1, "max_tokens"),
        (2, "min_tokens"),
        (3, "end_id"),
        (4, "pad_id"),
        (5, "ignore_eos"),
        (6, "sequences"),
        (7, "bad_sequences"),
        (8, "begin_suppress_token_ids"),
        (9, "suppress_token_ids"),
    ),
    "TensorOutputRequest": (
        (1, "context_logits"),
        (2, "generation_logits"),
        (3, "encoder_output"),
        (4, "routed_experts"),
        (5, "additional_context"),
        (6, "additional_generation"),
    ),
    "MetricsRequest": ((1, "perf"), (2, "time_breakdown"), (3, "decoding_stats")),
    "OutputOptions": (
        (1, "logprobs"),
        (2, "logprob_rank"),
        (3, "prompt_logprobs"),
        (4, "tensors"),
        (5, "metrics"),
        (6, "return_expanded_prompt"),
        (7, "prompt_logprob_rank"),
    ),
    "ChoiceList": ((1, "choices"),),
    "GuidedDecoding": (
        (1, "json_schema"),
        (2, "json_object"),
        (3, "regex"),
        (4, "ebnf_grammar"),
        (5, "structural_tag"),
        (6, "choice"),
    ),
    "LoraRef": ((1, "adapter_id"), (2, "name"), (3, "path"), (4, "format")),
    "AgentHierarchyNode": ((1, "agent_type"), (2, "node_id")),
    "SchedulingParams": (
        (1, "priority"),
        (2, "attention_dp_rank"),
        (3, "attention_dp_relax"),
        (4, "agent_hierarchy"),
        (5, "subagent_affinity_id"),
        (6, "conversation_id"),
    ),
    "TokenRangeRetention": (
        (1, "token_start"),
        (2, "token_end"),
        (3, "priority"),
        (4, "duration_ms"),
    ),
    "KvRetention": (
        (1, "ranges"),
        (2, "decode_priority"),
        (3, "decode_duration_ms"),
        (4, "transfer_mode"),
        (5, "directory"),
    ),
    "KvHintAction": (
        (1, "action_id"),
        (2, "action_type"),
        (3, "action_version"),
        (4, "payload"),
        (5, "extra_fields"),
    ),
    "KvHints": (
        (1, "protocol_version"),
        (2, "message_id"),
        (3, "actions"),
        (4, "extra_fields"),
    ),
    "KvParams": ((1, "cache_salt"), (2, "retention"), (3, "hints")),
    "TraceContext": ((1, "traceparent"), (2, "tracestate")),
    "PromptEmbedsInput": (
        (1, "embeds"),
        (2, "external_embeds"),
        (3, "positions"),
        (4, "hidden_size"),
        (5, "dtype"),
        (6, "row_digests"),
        (7, "digest"),
        (8, "identity_version"),
        (9, "prefillable"),
    ),
    "DisaggParams": (
        (1, "request_id"),
        (2, "schedule_style"),
        (3, "handoff"),
        (4, "prefill_usage"),
        (5, "prompt_tail_omitted_tokens"),
        (99, "extra"),
    ),
}


def test_request_descriptor_fields_and_protocol_minor_guard(svc_mod: ModuleType) -> None:
    """Fail loudly if request.proto or PROTOCOL_MINOR advances without updating DirectGrpcServer."""
    assert (svc_mod.PROTOCOL_MAJOR, svc_mod.PROTOCOL_MINOR) == (
        pb.PROTOCOL_MAJOR,
        pb.PROTOCOL_MINOR,
    ), (
        "DirectGrpcServer protocol version is out of sync with contracts/engine/v1/manifest.json; "
        "update protocolValidator.{h,cpp} and executor/grpc/request_mapper.py."
    )
    actual = {
        msg_name: tuple((f.number, f.name) for f in desc.fields)
        for msg_name, desc in pb.request_pb2.DESCRIPTOR.message_types_by_name.items()
    }
    assert actual == _AUDITED_REQUEST_PROTO_FIELDS, (
        "contracts/engine/v1/request.proto fields changed without updating DirectGrpcServer; "
        "audit ProtocolValidator (checkMinorVersionAllowlist / validate*) and "
        "executor/grpc/request_mapper.py, then update _AUDITED_REQUEST_PROTO_FIELDS."
    )
