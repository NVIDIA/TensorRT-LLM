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
    assert (svc_mod.PROTOCOL_MAJOR, svc_mod.PROTOCOL_MINOR) == (1, 3)

    for client_minor, expected_minor in ((0, 0), (1, 1), (2, 2), (3, 3), (9, 3)):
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
