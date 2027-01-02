# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the frozen trtllm.engine.v1 (v1.5) contract and columnar wire_codec."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import threading
import types
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from google.protobuf import descriptor as pb_descriptor
from google.protobuf import descriptor_pb2
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import _native, grpc_stubs
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT_DIR = _REPO_ROOT / "tensorrt_llm" / "contracts" / "engine" / "v1"
_PROTO_ROOT = _REPO_ROOT / "contracts"
_EXPECTED_PROTOS = (
    "capabilities",
    "common",
    "control",
    "disagg",
    "output",
    "request",
    "session",
    "stats",
)


def test_manifest_and_proto_tree_digest_match() -> None:
    manifest = json.loads((_CONTRACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["contract"] == "trtllm.engine.v1"
    assert manifest["protocol_version"] == {"major": 1, "minor": 5}
    assert pb.PROTOCOL_MAJOR == 1
    assert pb.PROTOCOL_MINOR == 5

    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for name in sorted(_EXPECTED_PROTOS):
        rel = f"engine/v1/{name}.proto"
        digest = hashlib.sha256((_PROTO_ROOT / rel).read_bytes()).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}\0{digest}\n".encode("utf-8"))

    computed_digest = f"sha256-tree-v1:{h.hexdigest()}"
    assert manifest["files"] == per_file
    assert manifest["tree_digest"] == computed_digest
    assert pb.TREE_DIGEST == computed_digest


def test_v1_4_whisper_suppression_and_runtime_metadata() -> None:
    stop = pb.request_pb2.StopParams.DESCRIPTOR.fields_by_name
    for name, number in (("begin_suppress_token_ids", 8), ("suppress_token_ids", 9)):
        assert stop[name].number == number
        assert stop[name].is_repeated

    control_service = pb.control_pb2.DESCRIPTOR.services_by_name["ControlService"]
    metadata = control_service.methods_by_name["GetRuntimeMetadata"]
    assert metadata.input_type == pb.control_pb2.GetRuntimeMetadataRequest.DESCRIPTOR
    assert metadata.output_type == pb.control_pb2.GetRuntimeMetadataResponse.DESCRIPTOR


def _assert_reserved_numbers(desc: pb_descriptor.Descriptor, numbers: Sequence[int]) -> None:
    proto = descriptor_pb2.DescriptorProto()
    desc.CopyToProto(proto)
    for num in numbers:
        assert num not in desc.fields_by_number
        assert any(r.start <= num < r.end for r in proto.reserved_range), (
            f"{desc.full_name} missing reserved number {num}"
        )


def test_v1_5_disagg_extra_slots_and_reserved_ranges() -> None:
    extra_targets = (
        pb.request_pb2.DisaggParams,
        pb.disagg_pb2.KvHandoff,
        pb.output_pb2.RequestTiming,
        pb.capabilities_pb2.DisaggCapabilities,
        pb.control_pb2.DisaggLoadInfo,
        pb.stats_pb2.DisServingRequestStats,
    )
    typed_ext_desc = pb.common_pb2.TypedExtension.DESCRIPTOR
    for msg_cls in extra_targets:
        desc = msg_cls.DESCRIPTOR
        extra_field = desc.fields_by_name["extra"]
        assert extra_field.number == 99
        assert extra_field.message_type is typed_ext_desc
        _assert_reserved_numbers(desc, range(90, 99))

        ext = pb.common_pb2.TypedExtension(
            ext_namespace="disagg.experimental",
            entries=[
                pb.common_pb2.ExtensionEntry(
                    key="trace_tag",
                    value=pb.common_pb2.TypedValue(string_value="v15-check"),
                ),
                pb.common_pb2.ExtensionEntry(
                    key="priority_hint",
                    value=pb.common_pb2.TypedValue(i64_value=7),
                ),
            ],
        )
        msg = msg_cls(extra=ext)
        parsed = msg_cls()
        parsed.ParseFromString(msg.SerializeToString())
        assert parsed.HasField("extra")
        assert parsed.extra.ext_namespace == "disagg.experimental"
        assert [e.key for e in parsed.extra.entries] == ["trace_tag", "priority_hint"]
        assert parsed.extra.entries[0].value.string_value == "v15-check"
        assert parsed.extra.entries[1].value.i64_value == 7

    # KvHandoff.extra preserves raw SignedHandoff bytes and HMAC-SHA256 verification.
    kh = pb.disagg_pb2.KvHandoff(
        disagg_request_id=0x10000000001,
        ctx_instance_id="ctx-v15",
        transfer_backend="nixl",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        extra=pb.common_pb2.TypedExtension(
            ext_namespace="disagg.handoff",
            entries=[
                pb.common_pb2.ExtensionEntry(
                    key="epoch",
                    value=pb.common_pb2.TypedValue(i64_value=42),
                )
            ],
        ),
    )
    signed = wc.sign_handoff(kh, key=b"shared-key", key_id="k-v15")
    roundtrip = wc.verify_and_unpack_handoff(
        signed, keys={"k-v15": b"shared-key"}, require_signature=True
    )
    assert roundtrip.extra.ext_namespace == "disagg.handoff"
    assert roundtrip.extra.entries[0].value.i64_value == 42


def test_v1_5_prompt_tail_encoder_disagg_and_prompt_embeds() -> None:
    # Phase & FinishReason encoder disagg values unlocked.
    assert pb.common_pb2.PHASE_ENCODER_ONLY == 3
    assert pb.common_pb2.FINISH_REASON_ENCODER_DONE == 8

    # DisaggCapabilities: min_prompt_tail_tokens=27, prompt_embeds_handoff=28, encoder bits 40..44.
    dcap_desc = pb.capabilities_pb2.DisaggCapabilities.DESCRIPTOR
    assert dcap_desc.fields_by_name["min_prompt_tail_tokens"].number == 27
    assert dcap_desc.fields_by_name["min_prompt_tail_tokens"].default_value == 0
    assert dcap_desc.fields_by_name["prompt_embeds_handoff"].number == 28
    assert dcap_desc.fields_by_name["prompt_embeds_handoff"].default_value is False
    for name, num in (
        ("encoder_only", 40),
        ("encoder_handoff_consumer", 41),
        ("encoder_external_tensor_handles", 42),
        ("encoder_encoded_media_ref", 43),
        ("mrope_handoff", 44),
    ):
        assert dcap_desc.fields_by_name[name].number == num
        assert dcap_desc.fields_by_name[name].default_value is False
    _assert_reserved_numbers(dcap_desc, list(range(30, 40)) + list(range(45, 50)))

    # ModelCapabilities.prompt_embeds = 18.
    mcap_desc = pb.capabilities_pb2.ModelCapabilities.DESCRIPTOR
    assert mcap_desc.fields_by_name["prompt_embeds"].number == 18
    assert mcap_desc.fields_by_name["prompt_embeds"].default_value is False

    # Top-level Request.encoder_handoff = 74 (SignedEncoderHandoff) + reserved 75..79.
    req_desc = pb.request_pb2.Request.DESCRIPTOR
    assert req_desc.fields_by_name["encoder_handoff"].number == 74
    assert req_desc.fields_by_name["encoder_handoff"].message_type is (
        pb.disagg_pb2.SignedEncoderHandoff.DESCRIPTOR
    )
    _assert_reserved_numbers(req_desc, list(range(75, 80)))

    # DisaggParams keeps reserved 10..19 and 20..29 (encoder handoff is top-level on Request).
    dp_desc = pb.request_pb2.DisaggParams.DESCRIPTOR
    assert "encoder_handoff" not in dp_desc.fields_by_name
    assert "encoded_media_refs" not in dp_desc.fields_by_name
    _assert_reserved_numbers(dp_desc, list(range(10, 20)) + list(range(20, 30)))

    # KvHandoff prompt_embeds_identity=23, encoder=40 + reserved 30..39, 41..49.
    kh_desc = pb.disagg_pb2.KvHandoff.DESCRIPTOR
    assert kh_desc.fields_by_name["prompt_embeds_identity"].number == 23
    assert kh_desc.fields_by_name["encoder"].number == 40
    _assert_reserved_numbers(kh_desc, list(range(30, 40)) + list(range(41, 50)))

    # RowExtra.encoder_handoff = 11 (SignedEncoderHandoff).
    re_desc = pb.output_pb2.RowExtra.DESCRIPTOR
    assert re_desc.fields_by_name["encoder_handoff"].number == 11
    assert re_desc.fields_by_name["encoder_handoff"].message_type is (
        pb.disagg_pb2.SignedEncoderHandoff.DESCRIPTOR
    )

    # Dual-track SignedEncoderHandoff roundtrip (ExternalTensorHandle + EncodedMediaRef + HMAC).
    enc_ho = pb.disagg_pb2.EncoderHandoff(
        embedding_handles=[
            pb.common_pb2.ExternalTensorHandle(
                dtype=pb.common_pb2.DTYPE_BF16,
                shape=[16, 4096],
                strides=[4096, 1],
                byte_size=16 * 4096 * 2,
                nixl=pb.common_pb2.NixlTensorHandle(
                    agent_name="enc-0",
                    endpoint="10.0.0.1:9009",
                    xfer_descriptor=b"meta",
                    lease_id="lease-1",
                ),
            )
        ],
        multimodal_hashes=[b"\x01" * 32],
        multimodal_input_layout='{"prompt_token_ids":[1,2]}',
        encoded_media_refs=[pb.disagg_pb2.EncodedMediaRef(opaque_state=b"enc-opaque-1")],
    )
    signed_enc = wc.sign_encoder_handoff(enc_ho, key=b"enc-secret", key_id="k-enc")
    assert signed_enc.key_id == "k-enc"
    assert len(signed_enc.mac) == 32
    unpacked_enc = wc.verify_and_unpack_encoder_handoff(
        signed_enc, keys={"k-enc": b"enc-secret"}, require_signature=True
    )
    assert unpacked_enc.embedding_handles[0].WhichOneof("transport") == "nixl"
    assert unpacked_enc.encoded_media_refs[0].opaque_state == b"enc-opaque-1"

    # Tampered MAC and cross-domain replay (SignedHandoff <-> SignedEncoderHandoff) fail closed.
    tampered = pb.disagg_pb2.SignedEncoderHandoff(
        handoff_bytes=signed_enc.handoff_bytes,
        mac=bytes([signed_enc.mac[0] ^ 0xFF]) + signed_enc.mac[1:],
        key_id=signed_enc.key_id,
    )
    with pytest.raises(ValueError, match="HMAC verification failed"):
        wc.verify_and_unpack_encoder_handoff(
            tampered, keys={"k-enc": b"enc-secret"}, require_signature=True
        )
    replayed_as_kv = pb.disagg_pb2.SignedHandoff(
        handoff_bytes=signed_enc.handoff_bytes,
        mac=signed_enc.mac,
        key_id=signed_enc.key_id,
    )
    with pytest.raises(ValueError, match="HMAC verification failed"):
        wc.verify_and_unpack_handoff(
            replayed_as_kv, keys={"k-enc": b"enc-secret"}, require_signature=True
        )
    with pytest.raises(ValueError, match="Empty HMAC key"):
        wc.verify_and_unpack_encoder_handoff(
            signed_enc, keys={"k-enc": b""}, require_signature=True
        )
    unsigned_enc = wc.sign_encoder_handoff(enc_ho)
    assert unsigned_enc.mac == b"" and unsigned_enc.key_id == ""
    assert (
        wc.verify_and_unpack_encoder_handoff(unsigned_enc).encoded_media_refs[0].opaque_state
        == b"enc-opaque-1"
    )

    # Top-level Request.encoder_handoff works on both PHASE_AGGREGATED (E -> PD) without
    # Request.disagg and PHASE_CONTEXT_ONLY (E -> P -> D).
    req = pb.request_pb2.Request(
        handle=7,
        prompt_tokens=[1, 2, 3],
        phase=pb.common_pb2.PHASE_AGGREGATED,
        encoder_handoff=signed_enc,
        prompt_embeds=pb.request_pb2.PromptEmbedsInput(
            embeds=pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_F16,
                shape=[2, 4],
                inline_bytes=b"\x00" * 16,
            ),
            positions=[0, 2],
            hidden_size=4,
            dtype=pb.common_pb2.DTYPE_F16,
            row_digests=b"\xab" * 64,
            digest="deadbeef" * 8,
            identity_version=1,
            prefillable=True,
        ),
    )
    req_rt = pb.request_pb2.Request()
    req_rt.ParseFromString(req.SerializeToString())
    assert not req_rt.HasField("disagg")
    assert req_rt.HasField("encoder_handoff")
    enc_rt = wc.verify_and_unpack_encoder_handoff(
        req_rt.encoder_handoff, keys={"k-enc": b"enc-secret"}, require_signature=True
    )
    assert enc_rt.embedding_handles[0].WhichOneof("transport") == "nixl"
    assert enc_rt.encoded_media_refs[0].opaque_state == b"enc-opaque-1"
    assert req_rt.prompt_embeds.WhichOneof("tensor") == "embeds"
    assert list(req_rt.prompt_embeds.positions) == [0, 2]
    assert req_rt.prompt_embeds.prefillable is True

    # KvHandoff.prompt_embeds_identity (identity_only form) roundtrip.
    kh = pb.disagg_pb2.KvHandoff(
        disagg_request_id=99,
        prompt_embeds_identity=pb.disagg_pb2.PromptEmbedsIdentity(
            positions=[0, 2],
            hidden_size=4,
            dtype=pb.common_pb2.DTYPE_BF16,
            row_digests=b"\xcd" * 64,
            digest="01234567" * 8,
            identity_version=1,
            derived_cache_salt="prompt_embeds.v1:abc",
        ),
    )
    kh_rt = pb.disagg_pb2.KvHandoff()
    kh_rt.ParseFromString(kh.SerializeToString())
    assert kh_rt.HasField("prompt_embeds_identity")
    assert list(kh_rt.prompt_embeds_identity.positions) == [0, 2]
    assert kh_rt.prompt_embeds_identity.derived_cache_salt == "prompt_embeds.v1:abc"


def test_v1_5_top_logprob_rank_presence_and_cross_minor_compat() -> None:
    top_desc = pb.disagg_pb2.TopLogprob.DESCRIPTOR
    rank_field = top_desc.fields_by_name["rank"]
    assert rank_field.number == 3
    assert rank_field.has_presence

    # Distinguish unset (None), explicit 0, and non-contiguous 1-based ranks.
    t_none = pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.5)
    t_zero = pb.disagg_pb2.TopLogprob(token_id=11, logprob=-1.0, rank=0)
    t_gap = pb.disagg_pb2.TopLogprob(token_id=12, logprob=-2.5, rank=7)
    ftl = pb.disagg_pb2.FirstTokenLogprob(
        token_id=10, logprob=-0.5, rank=1, topk=[t_none, t_zero, t_gap]
    )
    parsed = pb.disagg_pb2.FirstTokenLogprob()
    parsed.ParseFromString(ftl.SerializeToString())
    assert not parsed.topk[0].HasField("rank")
    assert parsed.topk[1].HasField("rank") and parsed.topk[1].rank == 0
    assert parsed.topk[2].HasField("rank") and parsed.topk[2].rank == 7

    # Cross-minor wire compatibility: legacy v1.4 payload without v1.5 fields decodes cleanly
    # with zero/absent defaults.
    legacy_kh = pb.disagg_pb2.KvHandoff(
        disagg_request_id=123,
        ctx_instance_id="legacy-v14",
        transfer_backend="ucx",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
    )
    legacy_rt = pb.disagg_pb2.KvHandoff()
    legacy_rt.ParseFromString(legacy_kh.SerializeToString())
    assert not legacy_rt.HasField("prompt_embeds_identity")
    assert not legacy_rt.HasField("encoder")
    assert not legacy_rt.HasField("extra")
    legacy_caps = pb.capabilities_pb2.DisaggCapabilities()
    legacy_caps.ParseFromString(b"")
    assert legacy_caps.min_prompt_tail_tokens == 0
    assert legacy_caps.prompt_embeds_handoff is False
    assert legacy_caps.encoder_only is False
    assert not legacy_caps.HasField("extra")


def test_v1_2_request_fields() -> None:
    sampling = pb.request_pb2.SamplingParams.DESCRIPTOR.fields_by_name
    for field, number in (("use_beam_search", 23), ("watermarking", 24)):
        assert sampling[field].number == number
        assert sampling[field].has_presence
    assert sampling["decoder_output_token_prefix"].number == 25
    assert sampling["decoder_output_token_prefix"].is_repeated
    disagg = pb.request_pb2.DisaggParams.DESCRIPTOR.fields_by_name
    assert disagg["prompt_tail_omitted_tokens"].number == 5
    assert disagg["prompt_tail_omitted_tokens"].default_value == 0


def test_v1_1_additions_and_reserved_fields() -> None:
    # Request field 52 (thinking_budget) was moved to client layer and reserved.
    req_desc = pb.request_pb2.Request.DESCRIPTOR
    assert 52 not in req_desc.fields_by_number
    assert "thinking_budget" not in req_desc.fields_by_name
    req_proto = descriptor_pb2.DescriptorProto()
    req_desc.CopyToProto(req_proto)
    assert any(r.start <= 52 < r.end for r in req_proto.reserved_range)
    assert "thinking_budget" in req_proto.reserved_name

    # LoadInfo (field 15) and DpRankLoad (field 8) expose sampled_at_unix_nanos.
    assert "sampled_at_unix_nanos" in pb.control_pb2.LoadInfo.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.LoadInfo.DESCRIPTOR.fields_by_name["sampled_at_unix_nanos"].number == 15
    assert "sampled_at_unix_nanos" in pb.control_pb2.DpRankLoad.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.DpRankLoad.DESCRIPTOR.fields_by_name["sampled_at_unix_nanos"].number == 8

    # MultimodalCapabilities exposes image_routing_version (field 10);
    # io_option_keys / processor_option_keys live solely in Capabilities.ext.namespaces.
    mm_cap = pb.capabilities_pb2.MultimodalCapabilities.DESCRIPTOR.fields_by_name
    assert "image_routing_version" in mm_cap
    assert mm_cap["image_routing_version"].number == 10
    assert "io_option_keys" not in mm_cap
    assert "processor_option_keys" not in mm_cap

    # RequestTiming omits redundant queue_us (first_scheduled_us is the single queueing metric).
    rt_fields = pb.output_pb2.RequestTiming.DESCRIPTOR.fields_by_name
    assert "first_scheduled_us" in rt_fields
    assert "queue_us" not in rt_fields

    # OutputTensorKind omits unused OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS.
    # pyrefly: ignore [missing-attribute]
    otk_values = pb.output_pb2.OutputTensorKind.DESCRIPTOR.values_by_name
    assert "OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS" not in otk_values

    # KvHints / KvHintAction use extra_fields (not unknown_fields) to avoid protobuf >=4.22 C++ clash.
    for msg_cls in (pb.request_pb2.KvHints, pb.request_pb2.KvHintAction):
        fnames = msg_cls.DESCRIPTOR.fields_by_name
        assert "extra_fields" in fnames
        assert "unknown_fields" not in fnames

    # AdminCapabilities / AdminRequest / AdminResponse carry memory_report (field 7 / 9 / 3).
    assert "memory_report" in pb.capabilities_pb2.AdminCapabilities.DESCRIPTOR.fields_by_name
    assert (
        pb.capabilities_pb2.AdminCapabilities.DESCRIPTOR.fields_by_name["memory_report"].number == 7
    )
    assert "get_memory_report" in pb.control_pb2.AdminRequest.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.AdminRequest.DESCRIPTOR.fields_by_name["get_memory_report"].number == 9
    assert "memory_report" in pb.control_pb2.AdminResponse.DESCRIPTOR.fields_by_name
    assert pb.control_pb2.AdminResponse.DESCRIPTOR.fields_by_name["memory_report"].number == 3
    mr_fields = pb.control_pb2.MemoryReportInfo.DESCRIPTOR.fields_by_name
    assert "reports_json" in mr_fields and "blob" in mr_fields

    # KvEventsCapability exposes sources (field 3).
    kv_cap = pb.capabilities_pb2.KvEventsCapability.DESCRIPTOR.fields_by_name
    assert "sources" in kv_cap
    assert kv_cap["sources"].number == 3

    # Preprocessed ModelInput scalar branches (bool, i64, f64, string) and matching capability enum.
    mi_fields = pb.request_pb2.ModelInput.DESCRIPTOR.fields_by_name
    for fname, fnum in (
        ("bool_value", 5),
        ("i64_value", 6),
        ("f64_value", 7),
        ("string_value", 8),
    ):
        assert fname in mi_fields
        assert mi_fields[fname].number == fnum
    # pyrefly: ignore [missing-attribute]
    mi_enum = pb.capabilities_pb2.ModelInputValueKind.DESCRIPTOR.values_by_name
    for ename, enum_val in (
        ("MODEL_INPUT_VALUE_KIND_BOOL", 4),
        ("MODEL_INPUT_VALUE_KIND_I64", 5),
        ("MODEL_INPUT_VALUE_KIND_F64", 6),
        ("MODEL_INPUT_VALUE_KIND_STRING", 7),
    ):
        assert ename in mi_enum
        assert mi_enum[ename].number == enum_val

    # Chunked-context prefill stats on PromptInfo (9) and FinalInfo (10).
    cc_fields = pb.output_pb2.ContextChunkStats.DESCRIPTOR.fields_by_name
    assert cc_fields["computed_tokens"].number == 1
    assert cc_fields["first_begin"].number == 2
    assert cc_fields["num_chunks"].number == 3
    pi_fields = pb.output_pb2.PromptInfo.DESCRIPTOR.fields_by_name
    assert "ctx_chunks" in pi_fields and pi_fields["ctx_chunks"].number == 9
    fi_fields = pb.output_pb2.FinalInfo.DESCRIPTOR.fields_by_name
    assert "ctx_chunks" in fi_fields and fi_fields["ctx_chunks"].number == 10

    # RowFlag defines ROW_FLAG_HAS_LOGPROBS (16), ROW_FLAG_OMIT_FIRST_LOGPROB (32),
    # and ROW_FLAG_HAS_CUM_LOGPROB (64).
    # pyrefly: ignore [missing-attribute]
    rf_values = pb.common_pb2.RowFlag.DESCRIPTOR.values_by_name
    assert rf_values["ROW_FLAG_HAS_LOGPROBS"].number == 16
    assert rf_values["ROW_FLAG_OMIT_FIRST_LOGPROB"].number == 32
    assert rf_values["ROW_FLAG_HAS_CUM_LOGPROB"].number == 64
    assert wc.ROW_FLAG_HAS_LOGPROBS == 16
    assert wc.ROW_FLAG_OMIT_FIRST_LOGPROB == 32
    assert wc.ROW_FLAG_HAS_CUM_LOGPROB == 64
    assert not hasattr(wc, "DISAGG_OMITTED_FIRST_LP_NAN_BITS")
    assert not hasattr(wc, "DISAGG_OMITTED_FIRST_LP_NAN")
    assert not hasattr(wc, "is_disagg_omitted_first_lp_nan")

    # P2: OutputOptions.prompt_logprob_rank (7) is explicit optional, independent of logprob_rank.
    oo_fields = pb.request_pb2.OutputOptions.DESCRIPTOR.fields_by_name
    assert oo_fields["logprob_rank"].number == 2
    assert oo_fields["logprob_rank"].has_presence
    assert oo_fields["prompt_logprob_rank"].number == 7
    assert oo_fields["prompt_logprob_rank"].has_presence
    oo_msg = pb.request_pb2.OutputOptions(logprob_rank=True, prompt_logprob_rank=False)
    assert oo_msg.HasField("logprob_rank") and oo_msg.logprob_rank is True
    assert oo_msg.HasField("prompt_logprob_rank") and oo_msg.prompt_logprob_rank is False

    # RequestTiming first_scheduled_us (3), first_token_us (4), last_token_us (5),
    # kv_transfer_local_bytes (13), and kv_transfer_local_duration_s (14) are optional.
    for fname, fnum in (
        ("first_scheduled_us", 3),
        ("first_token_us", 4),
        ("last_token_us", 5),
        ("kv_transfer_local_bytes", 13),
        ("kv_transfer_local_duration_s", 14),
    ):
        assert fname in rt_fields
        assert rt_fields[fname].number == fnum
        assert rt_fields[fname].has_presence
    rt_unset = pb.output_pb2.RequestTiming()
    assert not rt_unset.HasField("first_scheduled_us")
    assert not rt_unset.HasField("first_token_us")
    assert not rt_unset.HasField("last_token_us")
    assert not rt_unset.HasField("kv_transfer_local_bytes")
    assert not rt_unset.HasField("kv_transfer_local_duration_s")
    rt_zero = pb.output_pb2.RequestTiming(
        first_scheduled_us=0,
        first_token_us=0,
        last_token_us=0,
        kv_transfer_local_bytes=0,
        kv_transfer_local_duration_s=0.0,
    )
    assert rt_zero.HasField("first_scheduled_us") and rt_zero.first_scheduled_us == 0
    assert rt_zero.HasField("first_token_us") and rt_zero.first_token_us == 0
    assert rt_zero.HasField("last_token_us") and rt_zero.last_token_us == 0
    assert rt_zero.HasField("kv_transfer_local_bytes") and rt_zero.kv_transfer_local_bytes == 0
    assert (
        rt_zero.HasField("kv_transfer_local_duration_s")
        and rt_zero.kv_transfer_local_duration_s == 0.0
    )

    # P4: Request.handle (1) has explicit presence and Request.arrival_time_ns (8) is optional.
    req_fields = req_desc.fields_by_name
    assert req_fields["handle"].number == 1
    assert req_fields["handle"].has_presence
    assert req_fields["arrival_time_ns"].number == 8
    assert req_fields["arrival_time_ns"].has_presence
    req_unset = pb.request_pb2.Request()
    assert not req_unset.HasField("handle")
    assert not req_unset.HasField("arrival_time_ns")
    req_zero = pb.request_pb2.Request(handle=0, arrival_time_ns=0)
    assert req_zero.HasField("handle") and req_zero.handle == 0
    assert req_zero.HasField("arrival_time_ns") and req_zero.arrival_time_ns == 0

    # P5: Frame.avg_decoded_tokens_per_iter (22, 23..29 reserved) and RowExtra.step_metrics (6).
    frame_desc = pb.output_pb2.Frame.DESCRIPTOR
    assert frame_desc.fields_by_name["avg_decoded_tokens_per_iter"].number == 22
    frame_proto = descriptor_pb2.DescriptorProto()
    frame_desc.CopyToProto(frame_proto)
    for reserved_num in range(23, 30):
        assert reserved_num not in frame_desc.fields_by_number
        assert any(r.start <= reserved_num < r.end for r in frame_proto.reserved_range)
    re_fields = pb.output_pb2.RowExtra.DESCRIPTOR.fields_by_name
    assert re_fields["step_metrics"].number == 6
    assert re_fields["step_metrics"].message_type is pb.output_pb2.StepMetrics.DESCRIPTOR
    sm_fields = pb.output_pb2.StepMetrics.DESCRIPTOR.fields_by_name
    assert sm_fields["timing"].number == 1
    assert sm_fields["timing"].message_type is pb.output_pb2.RequestTiming.DESCRIPTOR
    assert sm_fields["spec"].number == 2
    assert sm_fields["spec"].message_type is pb.output_pb2.SpecDecodingStats.DESCRIPTOR

    # P6: TimeBreakdown adds ctx_chunks_offset (7) and oneof payload_ref { shm = 8; blob = 9; }.
    tb_fields = pb.output_pb2.TimeBreakdown.DESCRIPTOR.fields_by_name
    assert tb_fields["ctx_chunks_offset"].number == 7
    assert tb_fields["shm"].number == 8
    assert tb_fields["blob"].number == 9
    assert tb_fields["shm"].containing_oneof is not None
    assert tb_fields["shm"].containing_oneof.name == "payload_ref"
    assert tb_fields["blob"].containing_oneof is tb_fields["shm"].containing_oneof
    assert tb_fields["shm"].message_type is pb.common_pb2.ShmLocation.DESCRIPTOR
    assert tb_fields["blob"].message_type is pb.common_pb2.BlobLocation.DESCRIPTOR

    # P7: MemoryReportInfo adds blob_session_id (3) and blob_ttl_ms (4).
    assert mr_fields["blob_session_id"].number == 3
    assert mr_fields["blob_ttl_ms"].number == 4

    # P9: SamplingParams adds optional bool use_beam_search (23).
    sp_fields = pb.request_pb2.SamplingParams.DESCRIPTOR.fields_by_name
    assert sp_fields["use_beam_search"].number == 23
    assert sp_fields["use_beam_search"].has_presence
    sp_unset = pb.request_pb2.SamplingParams()
    assert not sp_unset.HasField("use_beam_search")
    sp_set = pb.request_pb2.SamplingParams(use_beam_search=True)
    assert sp_set.HasField("use_beam_search") and sp_set.use_beam_search is True


def _sample_frame_inputs(
    *,
    row0_avg_decoded_tokens_per_iter: float | None = 2.5,
    row1_with_logprobs: bool = False,
) -> tuple[
    list[wc.FrameRow],
    list[ProtoMessage],
    list[ProtoMessage],
    list[ProtoMessage],
]:
    extra0 = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(
            engine_request_id=1001,
            prompt_len=16,
            max_tokens=32,
        )
    )
    rows = [
        wc.FrameRow(
            handle=101,
            seq=0,
            tokens=[10, 11],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_HAS_EXTRA,
            stop_index=wc.NO_STOP_INDEX,
            replace_from=wc.NO_REPLACE_FROM,
            cum_logprob=-1.25,
            decoding_iter=1,
            cached_tokens=8,
            lp_sampled=[-0.5, -0.75],
            lp_rank=[1, 2],
            lp_topk=[[(10, -0.5), (12, -1.2)], [(11, -0.75)]],
            extra=extra0,
            avg_decoded_tokens_per_iter=row0_avg_decoded_tokens_per_iter,
        ),
        wc.FrameRow(
            handle=102,
            seq=1,
            tokens=[42],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            stop_index=0,
            replace_from=0,
            cum_logprob=None,
            decoding_iter=4,
            cached_tokens=0,
            lp_sampled=[-0.1] if row1_with_logprobs else None,
            lp_rank=[1] if row1_with_logprobs else None,
            lp_topk=[[(42, -0.1)]] if row1_with_logprobs else None,
            extra=None,
            avg_decoded_tokens_per_iter=None,
        ),
    ]
    acks: list[ProtoMessage] = [pb.common_pb2.SubmitAck(batch_seq=7)]
    stats: list[ProtoMessage] = [
        pb.stats_pb2.IterationStats(iter=11, timestamp_ns=999, num_active_requests=2)
    ]
    lora: list[ProtoMessage] = [pb.common_pb2.LoraSetChanged(removed=[55])]
    return rows, acks, stats, lora


def test_columnar_frame_encode_decode_roundtrip() -> None:
    rows, _, _, _ = _sample_frame_inputs(
        row0_avg_decoded_tokens_per_iter=None,
        row1_with_logprobs=True,
    )

    frame = wc.encode_frame(rows, frame_seq=7, iter_first=10, iter_last=11, emit_time_ns=123456)
    raw = frame.SerializeToString()

    parsed = pb.output_pb2.Frame()
    parsed.ParseFromString(raw)
    decoded = wc.decode_frame(parsed)

    assert len(decoded) == 2
    r0, r1 = decoded
    assert r0.handle == 101
    assert r0.seq == 0
    assert r0.tokens == [10, 11]
    assert r0.finish == pb.common_pb2.FINISH_REASON_NOT_FINISHED
    assert r0.row_flags == (
        wc.ROW_FLAG_FIRST_ROW
        | wc.ROW_FLAG_HAS_EXTRA
        | wc.ROW_FLAG_HAS_LOGPROBS
        | wc.ROW_FLAG_HAS_CUM_LOGPROB
    )
    assert math.isclose(r0.cum_logprob, -1.25, rel_tol=1e-6)
    assert r0.decoding_iter == 1
    assert r0.cached_tokens == 8
    assert r0.lp_rank == [1, 2]
    assert r0.lp_topk[0][0][0] == 10
    assert isinstance(r0.extra, pb.output_pb2.RowExtra)
    assert r0.extra.prompt_info.prompt_len == 16

    assert r1.handle == 102
    assert r1.seq == 1
    assert r1.tokens == [42]
    assert r1.finish == pb.common_pb2.FINISH_REASON_END_ID
    assert r1.row_flags == (
        wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE | wc.ROW_FLAG_HAS_LOGPROBS
    )
    assert r1.stop_index == 0
    assert r1.replace_from == 0
    assert r1.cum_logprob is None
    assert r1.extra is None


def test_columnar_frame_rejects_corrupt_columns() -> None:
    frame = wc.encode_frame(
        [wc.FrameRow(handle=1, tokens=[5], finish=0, row_flags=0)],
        frame_seq=1,
        iter_first=1,
    )
    bad_handle = pb.output_pb2.Frame()
    bad_handle.CopyFrom(frame)
    bad_handle.handle = b"\x01\x02"
    with pytest.raises(ValueError, match="handle"):
        wc.decode_frame(bad_handle)


def test_signed_handoff_unsigned_and_hmac_roundtrip() -> None:
    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=99,
        ctx_instance_id="ctx-0",
        ctx_endpoint="127.0.0.1:9000",
        transfer_backend="nixl",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[7],
    )
    unsigned = wc.sign_handoff(ho, key=None)
    assert unsigned.mac == b""
    unpacked = wc.verify_and_unpack_handoff(unsigned, require_signature=False)
    assert unpacked.disagg_request_id == 99
    assert list(unpacked.first_gen_tokens) == [7]

    key = b"secret-test-key"
    signed = wc.sign_handoff(ho, key=key, key_id="k1")
    assert len(signed.mac) == 32
    unpacked_signed = wc.verify_and_unpack_handoff(signed, keys={"k1": key}, require_signature=True)
    assert unpacked_signed.ctx_endpoint == "127.0.0.1:9000"


def _load_contract_generator() -> types.ModuleType:
    import importlib.util

    script = _REPO_ROOT / "scripts" / "generate_contract_protos.py"
    spec = importlib.util.spec_from_file_location("generate_contract_protos", script)
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def test_generated_bindings_not_checked_in_and_manifest_check(tmp_path: Path) -> None:
    gen = _load_contract_generator()

    # Verify the installed bindings have the expected proto package.
    assert pb.request_pb2.Request.DESCRIPTOR.full_name == "trtllm.engine.v1.Request"

    # When running inside a git checkout, verify _generated/ is never checked in.
    if (_REPO_ROOT / ".git").exists():
        tracked = subprocess.run(
            [
                "git",
                "-C",
                str(_REPO_ROOT),
                "ls-files",
                "tensorrt_llm/contracts/engine/v1/_generated",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert tracked.stdout.strip() == "", f"_generated/ must not be tracked: {tracked.stdout}"

    # Verify default manifest check succeeds without requiring a protoc binary.
    assert gen.main(["--check"]) == 0
    # Passing an explicit missing --out-dir must fail rather than silently returning 0.
    assert gen.main(["--check", "--out-dir", str(tmp_path / "missing")]) == 1

    # Generator refuses to overwrite a directory without its ownership marker.
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    (unowned / "keep.txt").write_text("keep\n", encoding="utf-8")
    dummy_artifacts = {
        "__init__.py": b"",
        ".contracts-generated": b"Owned\n",
    }
    with pytest.raises(RuntimeError, match="missing .contracts-generated"):
        gen.write_artifacts(unowned, dummy_artifacts)
    assert (unowned / "keep.txt").read_text(encoding="utf-8") == "keep\n"

    # Symlinked ownership marker must also be refused.
    real_marker = tmp_path / "real_marker"
    real_marker.write_text("fake\n", encoding="utf-8")
    (unowned / gen._MARKER_NAME).symlink_to(real_marker)
    with pytest.raises(RuntimeError, match="missing .contracts-generated"):
        gen.write_artifacts(unowned, dummy_artifacts)
    assert (unowned / "keep.txt").read_text(encoding="utf-8") == "keep\n"

    # Replacing a symlinked output directory unlinks the symlink without modifying its target.
    target = tmp_path / "cmake_generated_py"
    target.mkdir()
    (target / "sentinel.txt").write_text("cmake-owned\n", encoding="utf-8")
    link = tmp_path / "linked_generated"
    link.symlink_to(target, target_is_directory=True)
    gen.write_artifacts(link, dummy_artifacts)
    assert not link.is_symlink() and link.is_dir()
    assert (link / ".contracts-generated").is_file()
    assert (target / "sentinel.txt").read_text(encoding="utf-8") == "cmake-owned\n"


def test_generator_roundtrip_and_import_isolation(tmp_path: Path) -> None:
    gen = _load_contract_generator()
    try:
        gen._resolve_protoc_cmd(None, include_grpc=False)
    except RuntimeError as exc:
        pytest.skip(f"No compatible protoc compiler available in test environment: {exc}")

    # Generate into an isolated package tree and actually import the generated modules
    # in a clean subprocess (separate descriptor pool from the already-imported wheel).
    pkg_root = tmp_path / "iso_pkg"
    out_dir = pkg_root / "iso_gen"
    pkg_root.mkdir()
    artifacts = gen.generate_to_dir(
        _PROTO_ROOT,
        out_dir,
        bindings_pkg="iso_gen",
    )
    expected_names = {
        "__init__.py",
        ".contracts-generated",
        *(f"{name}_pb2.py" for name in _EXPECTED_PROTOS),
        *(f"{name}_pb2.pyi" for name in _EXPECTED_PROTOS),
    }
    assert set(artifacts.keys()) == expected_names
    assert gen.main(["--check", "--out-dir", str(out_dir)]) == 0

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from iso_gen import request_pb2, output_pb2, disagg_pb2; "
                "assert request_pb2.Request.DESCRIPTOR.full_name == 'trtllm.engine.v1.Request'; "
                "assert output_pb2.Frame.DESCRIPTOR.full_name == 'trtllm.engine.v1.Frame'; "
                "assert disagg_pb2.KvHandoff.DESCRIPTOR.full_name == 'trtllm.engine.v1.KvHandoff'"
            ),
            str(pkg_root),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert probe.returncode == 0, f"Fresh import of generated bindings failed:\n{probe.stderr}"


class _FakeCudaDeviceCtx:
    def __init__(self, idx: int) -> None:
        self.idx = idx

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeCudaStream:
    def __init__(self, cuda_stream: int) -> None:
        self.cuda_stream = cuda_stream


class _FakeCudaTensor:
    is_cuda: bool = True
    dtype: str = "torch.float32"

    def __init__(
        self,
        shape: tuple[int, ...] = (4,),
        *,
        ptr: int = 0x10008,
        device_index: int = 0,
    ) -> None:
        self.shape = shape
        self._ptr = ptr
        self.device = types.SimpleNamespace(index=device_index)

    def detach(self) -> _FakeCudaTensor:
        return self

    def contiguous(self) -> _FakeCudaTensor:
        return self

    def data_ptr(self) -> int:
        return self._ptr

    def element_size(self) -> int:
        return 4

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


def test_make_cuda_ipc_ref_raw_export_and_zero_byte_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destroyed: list[object] = []

    fake_torch = types.ModuleType("torch")
    setattr(
        fake_torch,
        "cuda",
        types.SimpleNamespace(
            current_device=lambda: 0,
            device=_FakeCudaDeviceCtx,
            current_stream=lambda _dev: _FakeCudaStream(0x5555),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeExportBackend:
        def get_address_range(self, ptr: int) -> tuple[int, int]:
            assert ptr == 0x10008
            return 0x10000, 64

        def get_mem_handle(self, base_ptr: int) -> bytes:
            assert base_ptr == 0x10000
            return b"\x11" * 64

        def record_ipc_event(
            self, stream_ptr: int, *, device_index: int | None = None
        ) -> tuple[bytes, wc._CudaIpcEventKeepalive]:
            assert stream_ptr == 0x5555
            return (
                b"\x22" * 64,
                wc._CudaIpcEventKeepalive(destroyed.append, "ev-export", device_index=device_index),
            )

    monkeypatch.setattr(wc, "_CUDA_IPC", _FakeExportBackend())

    # Non-empty tensor exports raw CUDA IPC mem_handle + event_handle + keepalive tuple.
    tensor = _FakeCudaTensor(shape=(4,), ptr=0x10008, device_index=0)
    res = wc.make_cuda_ipc_ref(tensor)
    assert res is not None
    ref, keepalive = res
    assert isinstance(keepalive, tuple) and keepalive[0] is tensor
    assert ref.WhichOneof("location") == "cuda_ipc"
    assert ref.cuda_ipc.device == 0
    assert ref.cuda_ipc.mem_handle == b"\x11" * 64
    assert ref.cuda_ipc.offset == 8
    assert ref.cuda_ipc.size == 16
    assert ref.cuda_ipc.event_handle == b"\x22" * 64
    wc.close_cuda_ipc_keepalive(keepalive)
    assert destroyed == ["ev-export"]

    # Zero-byte tensor skips CUDA IPC handle export and returns zeroed 64B mem_handle.
    empty_tensor = _FakeCudaTensor(shape=(0, 4), ptr=0, device_index=0)
    empty_res = wc.make_cuda_ipc_ref(empty_tensor)
    assert empty_res is not None
    empty_ref, empty_keepalive = empty_res
    assert empty_keepalive is empty_tensor
    assert empty_ref.cuda_ipc.mem_handle == b"\x00" * 64
    assert empty_ref.cuda_ipc.size == 0


def test_open_cuda_ipc_ref_copy_and_close_with_mocked_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify open_cuda_ipc_ref validates slices, copies with base+slice offset, and closes handle."""

    class _FakeAllocTensor:
        def __init__(self, shape: tuple[int, ...], dtype: str, device: str, ptr: int) -> None:
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(
        device_count=lambda: 2,
        device=_FakeCudaDeviceCtx,
        current_stream=lambda _dev: _FakeCudaStream(0xCAFE),
    )
    setattr(fake_torch, "float32", "float32")
    setattr(
        fake_torch,
        "empty",
        lambda shape, dtype, device: _FakeAllocTensor(shape, dtype, device, 0x20000),
    )
    setattr(fake_torch, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    events: list[tuple[object, ...]] = []

    class _FakeBackend:
        def open_mem_handle(self, h: bytes) -> int:
            events.append(("open", len(h)))
            return 0x10000

        def get_address_range(self, ptr: int) -> tuple[int, int]:
            events.append(("range", ptr))
            return ptr, 64

        def wait_ipc_event(self, ev: bytes, stream: int) -> None:
            events.append(("wait", len(ev), stream))

        def memcpy_d2d_and_sync(self, dst: int, src: int, nbytes: int, stream: int) -> None:
            events.append(("copy", dst, src, nbytes, stream))

        def close_mem_handle(self, ptr: int) -> None:
            events.append(("close", ptr))

    monkeypatch.setattr(wc, "_CUDA_IPC", _FakeBackend())

    ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[4],
        device=1,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=1,
            mem_handle=b"M" * 64,
            offset=13,  # intentionally unaligned relative to float32
            size=16,
            event_handle=b"E" * 64,
        ),
    )

    out = wc.open_cuda_ipc_ref(ref, byte_offset=4, byte_length=8, shape_override=[2])
    assert isinstance(out, _FakeAllocTensor)
    assert out.shape == (2,)
    assert out.device == "cuda:1"
    assert events == [
        ("open", 64),
        ("range", 0x10000),
        ("wait", 64, 0xCAFE),
        ("copy", 0x20000, 0x10000 + 13 + 4, 8, 0xCAFE),
        ("close", 0x10000),
    ]

    # Malformed mem_handle fails before opening IPC handle.
    events.clear()
    bad_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[4],
        device=0,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"short",
            offset=0,
            size=16,
            event_handle=b"",
        ),
    )
    with pytest.raises(ValueError, match="mem_handle"):
        wc.open_cuda_ipc_ref(bad_ref)
    assert events == []

    # Out-of-bounds slice must fail before opening IPC handle.
    with pytest.raises(ValueError, match="exceeds location size"):
        wc.open_cuda_ipc_ref(ref, byte_offset=12, byte_length=8, shape_override=[2])
    assert events == []

    # max_bytes cap must reject before opening IPC handle.
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        wc.open_cuda_ipc_ref(ref, max_bytes=8)
    assert events == []

    # Out-of-range CUDA device index fails BEFORE entering torch.cuda.device or opening IPC handle.
    entered_devices: list[int] = []

    class _ForbiddenDeviceCtx:
        def __init__(self, idx: int) -> None:
            entered_devices.append(idx)

        def __enter__(self) -> None:
            raise AssertionError("torch.cuda.device must not be entered for invalid device index")

        def __exit__(self, *_args: object) -> None:
            return None

    fake_cuda.device = _ForbiddenDeviceCtx
    events.clear()
    for bad_dev in (-1, 2, 99):
        bad_dev_ref = pb.common_pb2.TensorRef(
            dtype=pb.common_pb2.DTYPE_F32,
            shape=[4],
            device=bad_dev,
            cuda_ipc=pb.common_pb2.CudaIpcLocation(
                device=bad_dev,
                mem_handle=b"M" * 64,
                offset=0,
                size=16,
                event_handle=b"",
            ),
        )
        with pytest.raises(ValueError, match="out of range"):
            wc.open_cuda_ipc_ref(bad_dev_ref)
    assert entered_devices == []
    assert events == []
    fake_cuda.device = _FakeCudaDeviceCtx

    # Mapped allocation OOB (offset + size > mapped_size) must reject AND close handle.
    class _SmallMappedBackend(_FakeBackend):
        def get_address_range(self, ptr: int) -> tuple[int, int]:
            events.append(("range", ptr))
            return ptr, 20  # offset 13 + size 16 = 29 > 20

    monkeypatch.setattr(wc, "_CUDA_IPC", _SmallMappedBackend())
    with pytest.raises(ValueError, match="exceeds mapped allocation size"):
        wc.open_cuda_ipc_ref(ref)
    assert events == [("open", 64), ("range", 0x10000), ("close", 0x10000)]

    # Close must still run if memcpy raises.
    events.clear()

    class _FailingCopyBackend(_FakeBackend):
        def memcpy_d2d_and_sync(self, dst: int, src: int, nbytes: int, stream: int) -> None:
            raise RuntimeError("simulated copy failure")

    monkeypatch.setattr(wc, "_CUDA_IPC", _FailingCopyBackend())
    with pytest.raises(RuntimeError, match="simulated copy failure"):
        wc.open_cuda_ipc_ref(ref)
    assert ("close", 0x10000) in events


def test_cuda_ipc_ctypes_handle_struct_and_event_keepalive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctypes ABI uses by-value 64B Structure and record_ipc_event defers cudaEventDestroy."""
    import ctypes

    assert issubclass(wc._CudaIpcHandleStruct, ctypes.Structure)
    assert ctypes.sizeof(wc._CudaIpcHandleStruct) == 64

    destroyed: list[int] = []

    class _FakeCudart:
        def cudaEventCreateWithFlags(self, ev_ptr: object, flags: object) -> int:
            setattr(getattr(ev_ptr, "_obj"), "value", 0xBEEF)
            return 0

        def cudaEventRecord(self, _ev: object, _stream: object) -> int:
            return 0

        def cudaIpcGetEventHandle(self, buf_ptr: object, _ev: object) -> int:
            setattr(getattr(buf_ptr, "_obj"), "value", b"E" * 64)
            return 0

        def cudaEventDestroy(self, ev: object) -> int:
            raw_val = getattr(ev, "value", ev)
            assert isinstance(raw_val, int)
            destroyed.append(raw_val)
            return 0

        def cudaIpcOpenMemHandle(self, dev_ptr: object, handle: object, _flags: object) -> int:
            assert isinstance(handle, wc._CudaIpcHandleStruct)
            assert bytes(handle.reserved) == b"M" * 64
            setattr(getattr(dev_ptr, "_obj"), "value", 0x30000)
            return 0

        def cudaIpcOpenEventHandle(self, ev_ptr: object, handle: object) -> int:
            assert isinstance(handle, wc._CudaIpcHandleStruct)
            assert bytes(handle.reserved) == b"E" * 64
            setattr(getattr(ev_ptr, "_obj"), "value", 0xCAFE)
            return 0

        def cudaStreamWaitEvent(self, _stream: object, _ev: object, _flags: object) -> int:
            return 0

    backend = wc._CudaIpcBackend()
    backend._mode = "ctypes"
    backend._cudart = _FakeCudart()
    backend._cuda = None

    ev_bytes, ev_keepalive = backend.record_ipc_event(0x1234, device_index=0)
    assert len(ev_bytes) == 64
    assert ev_keepalive._device_index == 0
    assert destroyed == []
    ev_keepalive.close()
    assert destroyed == [0xBEEF]
    ev_keepalive.close()  # idempotent
    assert destroyed == [0xBEEF]

    entered_devices: list[int] = []
    dev_destroyed: list[object] = []

    class _RecordingDeviceCtx:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def __enter__(self) -> None:
            entered_devices.append(self._idx)

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    setattr(
        fake_torch,
        "cuda",
        types.SimpleNamespace(
            is_initialized=lambda: True,
            device=lambda idx: _RecordingDeviceCtx(idx),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    ev_dev = wc._CudaIpcEventKeepalive(dev_destroyed.append, 0xFACE, device_index=3)
    wc.close_cuda_ipc_keepalive((object(), ev_dev))
    assert entered_devices == [3]
    assert dev_destroyed == [0xFACE]

    assert backend.open_mem_handle(b"M" * 64) == 0x30000
    backend.wait_ipc_event(b"E" * 64, 0x1234)
    assert destroyed[-1] == 0xCAFE

    dummy_rt = types.SimpleNamespace(
        **{
            fn: types.SimpleNamespace()
            for fn in (
                "cudaIpcGetMemHandle",
                "cudaIpcOpenMemHandle",
                "cudaIpcCloseMemHandle",
                "cudaEventCreateWithFlags",
                "cudaEventRecord",
                "cudaEventDestroy",
                "cudaIpcGetEventHandle",
                "cudaIpcOpenEventHandle",
                "cudaStreamWaitEvent",
                "cudaMemcpyAsync",
                "cudaStreamSynchronize",
            )
        }
    )
    wc._CudaIpcBackend._configure_ctypes(dummy_rt, None)
    assert dummy_rt.cudaIpcOpenMemHandle.argtypes[1] is wc._CudaIpcHandleStruct
    assert dummy_rt.cudaIpcOpenEventHandle.argtypes[1] is wc._CudaIpcHandleStruct


def test_grpc_stubs_descriptor_parity_and_registration() -> None:
    """Verify handwritten grpc_stubs matches all 18 RPCs in the compiled proto descriptors."""
    import grpc
    from google.protobuf import message_factory

    expected_services = {
        "SessionService": (
            pb.session_pb2.DESCRIPTOR.services_by_name["SessionService"],
            grpc_stubs.SESSION_SERVICE_NAME,
            grpc_stubs.SESSION_SERVICE_METHODS,
            grpc_stubs.SessionServiceStub,
            grpc_stubs.SessionServiceServicer,
            grpc_stubs.add_SessionServiceServicer_to_server,
            1,
        ),
        "ControlService": (
            pb.control_pb2.DESCRIPTOR.services_by_name["ControlService"],
            grpc_stubs.CONTROL_SERVICE_NAME,
            grpc_stubs.CONTROL_SERVICE_METHODS,
            grpc_stubs.ControlServiceStub,
            grpc_stubs.ControlServiceServicer,
            grpc_stubs.add_ControlServiceServicer_to_server,
            14,
        ),
        "BlobService": (
            pb.control_pb2.DESCRIPTOR.services_by_name["BlobService"],
            grpc_stubs.BLOB_SERVICE_NAME,
            grpc_stubs.BLOB_SERVICE_METHODS,
            grpc_stubs.BlobServiceStub,
            grpc_stubs.BlobServiceServicer,
            grpc_stubs.add_BlobServiceServicer_to_server,
            3,
        ),
    }

    # Verify top-level SERVICE_METHODS registry covers exactly the 3 services (18 RPCs total).
    assert set(grpc_stubs.SERVICE_METHODS.keys()) == {
        grpc_stubs.SESSION_SERVICE_NAME,
        grpc_stubs.CONTROL_SERVICE_NAME,
        grpc_stubs.BLOB_SERVICE_NAME,
    }

    total_rpcs = 0

    class _FakeChannel:
        def __init__(self) -> None:
            self.calls: dict[str, tuple[str, str, object, object]] = {}

        def _record(
            self,
            cardinality: str,
            method: str,
            request_serializer: object = None,
            response_deserializer: object = None,
            **_kwargs: object,
        ) -> tuple[str, str, object, object]:
            entry = (cardinality, method, request_serializer, response_deserializer)
            self.calls[method] = entry
            return entry

        def unary_unary(self, method: str, **kwargs: object) -> tuple[str, str, object, object]:
            return self._record("unary_unary", method, **kwargs)

        def unary_stream(self, method: str, **kwargs: object) -> tuple[str, str, object, object]:
            return self._record("unary_stream", method, **kwargs)

        def stream_unary(self, method: str, **kwargs: object) -> tuple[str, str, object, object]:
            return self._record("stream_unary", method, **kwargs)

        def stream_stream(self, method: str, **kwargs: object) -> tuple[str, str, object, object]:
            return self._record("stream_stream", method, **kwargs)

    class _FakeServer:
        def __init__(self) -> None:
            self.generic_handlers: list[grpc.GenericRpcHandler] = []
            self.registered_handlers: dict[str, dict[str, grpc.RpcMethodHandler]] = {}

        def add_generic_rpc_handlers(self, handlers: tuple[grpc.GenericRpcHandler, ...]) -> None:
            self.generic_handlers.extend(handlers)

        def add_registered_method_handlers(
            self,
            service_name: str,
            method_handlers: dict[str, grpc.RpcMethodHandler],
        ) -> None:
            self.registered_handlers[service_name] = dict(method_handlers)

    fake_server = _FakeServer()

    for (
        svc_short_name,
        (
            svc_desc,
            svc_full_name,
            methods_map,
            stub_cls,
            servicer_cls,
            add_fn,
            expected_count,
        ),
    ) in expected_services.items():
        assert svc_desc.full_name == f"trtllm.engine.v1.{svc_short_name}"
        assert svc_full_name == svc_desc.full_name
        assert len(svc_desc.methods) == expected_count
        assert set(methods_map.keys()) == set(svc_desc.methods_by_name.keys())
        total_rpcs += len(svc_desc.methods)

        fake_channel = _FakeChannel()
        stub = stub_cls(cast(grpc.Channel, fake_channel))
        servicer = servicer_cls()
        add_fn(servicer, cast(grpc.Server, fake_server))

        registered = fake_server.registered_handlers[svc_full_name]
        assert set(registered.keys()) == set(svc_desc.methods_by_name.keys())

        for method_desc in svc_desc.methods:
            mname = method_desc.name
            spec = methods_map[mname]
            expected_path = f"/{svc_desc.full_name}/{mname}"
            expected_cardinality = (
                ("stream" if method_desc.client_streaming else "unary")
                + "_"
                + ("stream" if method_desc.server_streaming else "unary")
            )
            expected_req_cls = message_factory.GetMessageClass(method_desc.input_type)
            expected_resp_cls = message_factory.GetMessageClass(method_desc.output_type)

            # 1) Spec matches protobuf descriptor 100%.
            assert spec.service_name == svc_desc.full_name
            assert spec.method_name == mname
            assert spec.full_path == expected_path
            assert spec.cardinality == expected_cardinality
            assert spec.request_type is expected_req_cls
            assert spec.response_type is expected_resp_cls

            # 2) Stub exposes matching attribute wired with exact cardinality, path, and codecs.
            stub_entry = getattr(stub, mname)
            assert stub_entry == (
                expected_cardinality,
                expected_path,
                expected_req_cls.SerializeToString,
                expected_resp_cls.FromString,
            )

            # 3) Servicer exposes matching method and registered handler matches streaming flags & codecs.
            assert callable(getattr(servicer, mname))
            handler = registered[mname]
            assert handler.request_streaming is method_desc.client_streaming
            assert handler.response_streaming is method_desc.server_streaming
            assert handler.request_deserializer == expected_req_cls.FromString
            assert handler.response_serializer == expected_resp_cls.SerializeToString

    assert total_rpcs == 18
    assert len(fake_server.generic_handlers) == 3
    assert sum(len(m) for m in fake_server.registered_handlers.values()) == 18


def test_write_shm_bytes_unlinks_on_write_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    import mmap
    import uuid

    shm_root = wc._shm_root_dir()

    prefix_falloc = f"trtllm_test_falloc_{uuid.uuid4().hex[:8]}_"

    def _fail_fallocate(_fd: int, _offset: int, _length: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    if hasattr(os, "posix_fallocate"):
        monkeypatch.setattr(os, "posix_fallocate", _fail_fallocate)
    else:

        def _fail_write(_fd: int, _data: object) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "write", _fail_write)
    with pytest.raises(OSError, match="No space left on device"):
        wc.write_shm_bytes(b"payload-bytes", prefix=prefix_falloc)
    assert [p for p in shm_root.iterdir() if p.name.startswith(prefix_falloc)] == []

    monkeypatch.undo()

    if hasattr(os, "posix_fallocate"):
        prefix_fallback = f"trtllm_test_eopnotsupp_{uuid.uuid4().hex[:8]}_"

        def _eopnotsupp_fallocate(_fd: int, _offset: int, _length: int) -> None:
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        real_write = os.write
        short_write_chunks: list[int] = []

        def _short_write(fd: int, data: memoryview) -> int:
            chunk = bytes(data[:3])
            short_write_chunks.append(len(chunk))
            return real_write(fd, chunk)

        def _forbid_mmap(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("mmap must not be used in posix_fallocate fallback")

        monkeypatch.setattr(os, "posix_fallocate", _eopnotsupp_fallocate)
        monkeypatch.setattr(os, "write", _short_write)
        monkeypatch.setattr(mmap, "mmap", _forbid_mmap)
        loc = wc.write_shm_bytes(b"fallback-bytes", prefix=prefix_fallback)
        try:
            assert len(short_write_chunks) == 5
            assert (
                wc.read_shm_bytes(loc, unlink=True, required_prefix=prefix_fallback)
                == b"fallback-bytes"
            )
        finally:
            wc.unlink_shm(loc, required_prefix=prefix_fallback)
        assert [p for p in shm_root.iterdir() if p.name.startswith(prefix_fallback)] == []

        # ENOSPC mid-write on the looped os.write fallback cleans up the partial segment.
        prefix_enospc = f"trtllm_test_enospc_{uuid.uuid4().hex[:8]}_"
        write_calls = 0

        def _fail_enospc_mid_write(fd: int, data: memoryview) -> int:
            nonlocal write_calls
            write_calls += 1
            if write_calls == 1:
                return real_write(fd, bytes(data[:4]))
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "write", _fail_enospc_mid_write)
        with pytest.raises(OSError) as exc_enospc:
            wc.write_shm_bytes(b"abcdefghijkl", prefix=prefix_enospc)
        assert exc_enospc.value.errno == errno.ENOSPC
        assert [p for p in shm_root.iterdir() if p.name.startswith(prefix_enospc)] == []

        monkeypatch.undo()

    prefix_mmap = f"trtllm_test_mmap_{uuid.uuid4().hex[:8]}_"

    def _fail_mmap(*_args: object, **_kwargs: object) -> object:
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    monkeypatch.setattr(mmap, "mmap", _fail_mmap)
    with pytest.raises(OSError, match="Cannot allocate memory"):
        wc.write_shm_bytes(b"payload-bytes", prefix=prefix_mmap)
    assert [p for p in shm_root.iterdir() if p.name.startswith(prefix_mmap)] == []


def test_shm_default_prefix_enforcement_and_sanitized_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default SHM helpers enforce trtllm_se_ prefix and keep error messages sanitized."""
    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)

    # Non-trtllm_se_ names are rejected by default without echoing segment name or paths.
    for bad_name in (
        "",
        "seg_ok",
        "/other_prefix_123",
        "nccl_shm_0",
        "/TRTLLM_SE_upper",
        "../etc/passwd",
        "/trtllm_se_a/b",
        "trtllm_se_\x00bad",
    ):
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_info:
            wc._shm_path_for_name(bad_name)
        if bad_name:
            assert bad_name not in str(exc_info.value)
            assert bad_name.lstrip("/") not in str(exc_info.value)

        bad_loc = pb.common_pb2.ShmLocation(name=bad_name, offset=0, size=4)
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_read_bad:
            wc.read_shm_bytes(bad_loc, max_bytes=1024)
        if bad_name:
            assert bad_name not in str(exc_read_bad.value)
            assert bad_name.lstrip("/") not in str(exc_read_bad.value)

        with pytest.raises(
            ValueError, match="invalid shared memory segment name"
        ) as exc_unlink_bad:
            wc.unlink_shm(bad_loc)
        if bad_name:
            assert bad_name not in str(exc_unlink_bad.value)
            assert bad_name.lstrip("/") not in str(exc_unlink_bad.value)

    # Custom prefix segments are rejected under default required_prefix and accepted when explicit.
    custom_loc = wc.write_shm_bytes(b"custom-payload", prefix="trtllm_test_custom_")
    try:
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_read:
            wc.read_shm_bytes(custom_loc)
        assert custom_loc.name not in str(exc_read.value)
        assert custom_loc.name.lstrip("/") not in str(exc_read.value)
        with pytest.raises(ValueError, match="invalid shared memory segment name") as exc_unlink:
            wc.unlink_shm(custom_loc)
        assert custom_loc.name not in str(exc_unlink.value)
        assert custom_loc.name.lstrip("/") not in str(exc_unlink.value)
        assert (
            wc.read_shm_bytes(custom_loc, required_prefix="trtllm_test_custom_")
            == b"custom-payload"
        )
    finally:
        wc.unlink_shm(custom_loc, required_prefix="trtllm_test_custom_")

    # OOB, max_bytes, unavailable segment, and UID mismatch errors stay sanitized.
    payload = b"0123456789abcdef"  # 16 bytes
    loc = wc.write_shm_bytes(payload)
    try:
        # Exact max_bytes boundary succeeds.
        assert wc.read_shm_bytes(loc, max_bytes=16) == payload

        with pytest.raises(ValueError, match="exceeds max_bytes limit") as exc_cap:
            wc.read_shm_bytes(loc, max_bytes=8)
        assert loc.name not in str(exc_cap.value)
        assert loc.name.lstrip("/") not in str(exc_cap.value)

        oob_loc = pb.common_pb2.ShmLocation(name=loc.name, offset=0, size=100)
        with pytest.raises(ValueError, match="exceeds segment bounds") as exc_oob:
            wc.read_shm_bytes(oob_loc, max_bytes=1024)
        assert "16" not in str(exc_oob.value)
        assert loc.name not in str(exc_oob.value)
        assert loc.name.lstrip("/") not in str(exc_oob.value)

        real_fstat = os.fstat
        fake_uid = os.getuid() + 12345

        def _fake_fstat(fd: int) -> types.SimpleNamespace:
            st = real_fstat(fd)
            return types.SimpleNamespace(st_mode=st.st_mode, st_uid=fake_uid, st_size=st.st_size)

        monkeypatch.setattr(wc.os, "fstat", _fake_fstat)
        with pytest.raises(PermissionError, match="not owned by current user") as exc_uid:
            wc.read_shm_bytes(loc, max_bytes=1024)
        assert str(fake_uid) not in str(exc_uid.value)
        assert str(os.getuid()) not in str(exc_uid.value)
        assert loc.name not in str(exc_uid.value)
        assert loc.name.lstrip("/") not in str(exc_uid.value)
        monkeypatch.undo()
        monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)

        real_lstat = os.lstat

        def _fake_lstat(path: Path) -> types.SimpleNamespace:
            st = real_lstat(path)
            return types.SimpleNamespace(st_mode=st.st_mode, st_uid=fake_uid, st_size=st.st_size)

        monkeypatch.setattr(wc.os, "lstat", _fake_lstat)
        with pytest.raises(PermissionError, match="owned by another user") as exc_ul_uid:
            wc.unlink_shm(loc)
        assert str(fake_uid) not in str(exc_ul_uid.value)
        assert str(os.getuid()) not in str(exc_ul_uid.value)
        assert loc.name not in str(exc_ul_uid.value)
        assert loc.name.lstrip("/") not in str(exc_ul_uid.value)
        monkeypatch.undo()
        monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
    finally:
        wc.unlink_shm(loc)

    # Reading an unlinked/missing segment raises sanitized ValueError without path echo.
    with pytest.raises(ValueError, match="unavailable") as exc_missing:
        wc.read_shm_bytes(loc)
    assert loc.name not in str(exc_missing.value)
    assert loc.name.lstrip("/") not in str(exc_missing.value)
    assert str(tmp_path) not in str(exc_missing.value)


def test_use_shm_token_and_sweep_shm_token() -> None:
    import uuid

    token_a = f"tokA_{uuid.uuid4().hex[:12]}"
    token_b = f"tokB_{uuid.uuid4().hex[:12]}"

    locs_a: list[object] = []
    loc_b = None
    loc_default = None
    try:
        with wc.use_shm_token(token_a):
            locs_a.append(wc.write_shm_bytes(b"payload-a1"))
            locs_a.append(wc.write_shm_bytes(b"payload-a2"))
            # Explicit custom prefix bypasses token scoping.
            loc_custom = wc.write_shm_bytes(b"custom", prefix="trtllm_test_custom_")
            assert f"trtllm_se_{token_a}_" not in loc_custom.name
            wc.unlink_shm(loc_custom, required_prefix="trtllm_test_custom_")
        with wc.use_shm_token(token_b):
            loc_b = wc.write_shm_bytes(b"payload-b1")
        # Outside use_shm_token, default PID prefix is restored.
        loc_default = wc.write_shm_bytes(b"payload-default")

        for loc in locs_a:
            assert loc.name.startswith(f"/trtllm_se_{token_a}_")
        assert loc_b.name.startswith(f"/trtllm_se_{token_b}_")
        assert loc_default.name.startswith(f"/trtllm_se_{os.getpid()}_")

        # Output prefix segments also honor use_shm_token and sweep_shm_token, and remain readable.
        with wc.use_shm_token(token_a):
            loc_out = wc.write_shm_bytes(b"payload-out", prefix=wc.SHM_OUTPUT_PREFIX)
            locs_a.append(loc_out)
        assert loc_out.name.startswith(f"/{wc.SHM_OUTPUT_PREFIX}{token_a}_")
        assert wc.read_shm_bytes(loc_out, unlink=False) == b"payload-out"

        assert wc.sweep_shm_token(token_a) == 3
        assert wc.sweep_shm_token(token_a) == 0

        # Unrelated token and default-prefix segments remain intact.
        assert wc.read_shm_bytes(loc_b) == b"payload-b1"
        assert wc.read_shm_bytes(loc_default) == b"payload-default"

        assert wc.sweep_shm_token(token_b) == 1
    finally:
        for loc in locs_a:
            wc.unlink_shm(loc)
        if loc_b is not None:
            wc.unlink_shm(loc_b)
        if loc_default is not None:
            wc.unlink_shm(loc_default)

    for bad_token in ("", "short", "../escape123", "bad/slash123", "bad*glob1234", "a" * 65):
        with pytest.raises(ValueError, match="Invalid SHM token"):
            with wc.use_shm_token(bad_token):
                pass
        with pytest.raises(ValueError, match="Invalid SHM token"):
            wc.sweep_shm_token(bad_token)


@pytest.mark.parametrize(
    ("shape", "raw_len"),
    [
        ([-2, -2], 16),
        ([-1, 4], 16),
        ([2, -1], 0),
    ],
    ids=["double_negative", "leading_negative", "trailing_negative"],
)
def test_raw_bytes_to_tensor_rejects_negative_dimensions(shape: list[int], raw_len: int) -> None:
    with pytest.raises(ValueError, match="Negative dimension"):
        wc.raw_bytes_to_tensor(
            pb.common_pb2.DTYPE_F32,
            shape,
            bytes(raw_len),
            prefer_torch=False,
        )


def test_raw_bytes_to_tensor_numpy_bf16_fp8_preserves_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    # Force fallback uint8 path even if ml_dtypes happens to be installed.
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)

    fp8_raw = bytes(range(6))
    fp8_arr = wc.raw_bytes_to_tensor(
        pb.common_pb2.DTYPE_FP8_E4M3, [2, 3], fp8_raw, prefer_torch=False
    )
    assert isinstance(fp8_arr, np.ndarray)
    assert fp8_arr.dtype == np.uint8
    assert fp8_arr.shape == (2, 3)
    assert fp8_arr.tobytes() == fp8_raw

    bf16_raw = bytes(range(12))
    bf16_arr = wc.raw_bytes_to_tensor(
        pb.common_pb2.DTYPE_BF16, [2, 3], bf16_raw, prefer_torch=False
    )
    assert isinstance(bf16_arr, np.ndarray)
    assert bf16_arr.dtype == np.uint8
    assert bf16_arr.shape == (2, 3, 2)
    assert bf16_arr.tobytes() == bf16_raw

    # Empty shapes preserve dimensions as well.
    empty_bf16 = wc.raw_bytes_to_tensor(pb.common_pb2.DTYPE_BF16, [0, 4], b"", prefer_torch=False)
    assert isinstance(empty_bf16, np.ndarray)
    assert empty_bf16.dtype == np.uint8
    assert empty_bf16.shape == (0, 4, 2)

    # When ml_dtypes exposes bfloat16/float8_e4m3fn, use exact dtype and shape.
    fake_ml_dtypes = types.ModuleType("ml_dtypes")
    setattr(fake_ml_dtypes, "bfloat16", np.uint16)
    setattr(fake_ml_dtypes, "float8_e4m3fn", np.uint8)
    monkeypatch.setitem(sys.modules, "ml_dtypes", fake_ml_dtypes)

    bf16_ml = wc.raw_bytes_to_tensor(pb.common_pb2.DTYPE_BF16, [2, 3], bf16_raw, prefer_torch=False)
    assert isinstance(bf16_ml, np.ndarray)
    assert bf16_ml.dtype == np.uint16
    assert bf16_ml.shape == (2, 3)
    assert bf16_ml.tobytes() == bf16_raw


def test_python_to_typed_value_empty_list_and_expected_kind() -> None:
    # Default (no expected_kind): empty list encodes as JSON "[]" instead of I64List.
    tv_default = wc.python_to_typed_value([])
    assert tv_default.WhichOneof("value") == "json"
    assert tv_default.json == "[]"
    assert wc.typed_value_to_python(tv_default) == []

    # Explicit I64_LIST hint.
    tv_i64 = wc.python_to_typed_value([], expected_kind=pb.common_pb2.TYPED_VALUE_KIND_I64_LIST)
    assert tv_i64.WhichOneof("value") == "i64_list"
    assert list(tv_i64.i64_list.values) == []

    # Explicit F64_LIST hint (both empty and int-coerced non-empty).
    tv_f64_empty = wc.python_to_typed_value(
        [], expected_kind=pb.common_pb2.TYPED_VALUE_KIND_F64_LIST
    )
    assert tv_f64_empty.WhichOneof("value") == "f64_list"
    assert list(tv_f64_empty.f64_list.values) == []

    tv_f64_ints = wc.python_to_typed_value(
        [1, 2], expected_kind=pb.common_pb2.TYPED_VALUE_KIND_F64_LIST
    )
    assert tv_f64_ints.WhichOneof("value") == "f64_list"
    assert list(tv_f64_ints.f64_list.values) == [1.0, 2.0]

    # Explicit JSON hint.
    tv_json = wc.python_to_typed_value([], expected_kind=pb.common_pb2.TYPED_VALUE_KIND_JSON)
    assert tv_json.WhichOneof("value") == "json"
    assert tv_json.json == "[]"

    # dict_to_typed_extension propagates key_kinds.
    ext = wc.dict_to_typed_extension(
        "mm.io",
        {"ints": [], "floats": [], "any": []},
        key_kinds={
            "ints": pb.common_pb2.TYPED_VALUE_KIND_I64_LIST,
            "floats": pb.common_pb2.TYPED_VALUE_KIND_F64_LIST,
        },
    )
    by_key = {e.key: e.value.WhichOneof("value") for e in ext.entries}
    assert by_key == {"any": "json", "floats": "f64_list", "ints": "i64_list"}


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_columnar_frame_row_flag_has_logprobs_and_nan_preservation(backend: str) -> None:
    rows = [
        wc.FrameRow(
            handle=1,
            tokens=[10, 11],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_NONE,
            lp_sampled=[float("nan"), float("nan")],
            lp_rank=[1, 2],
            lp_topk=[[(10, float("nan"))], [(11, float("nan"))]],
        ),
        wc.FrameRow(
            handle=2,
            tokens=[20],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_NONE,
            lp_sampled=None,
            lp_rank=None,
            lp_topk=None,
        ),
        wc.FrameRow(
            handle=3,
            tokens=[30],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            lp_sampled=[-0.25],
            lp_rank=[1],
            lp_topk=[[(30, -0.25)]],
        ),
    ]

    frame = wc.encode_frame(rows, frame_seq=1, iter_first=1, backend=backend)
    decoded = wc.decode_frame(frame, backend=backend)
    assert len(decoded) == 3
    r0, r1, r2 = decoded

    # Genuine all-NaN logprob row retains ROW_FLAG_HAS_LOGPROBS and all logprob slices.
    assert r0.row_flags & wc.ROW_FLAG_HAS_LOGPROBS
    assert r0.lp_sampled is not None
    assert len(r0.lp_sampled) == 2 and all(math.isnan(v) for v in r0.lp_sampled)
    assert r0.lp_rank == [1, 2]
    assert r0.lp_topk is not None
    assert len(r0.lp_topk) == 2
    assert r0.lp_topk[0][0][0] == 10 and math.isnan(r0.lp_topk[0][0][1])
    assert r0.lp_topk[1][0][0] == 11 and math.isnan(r0.lp_topk[1][0][1])

    # Non-logprob row in the same frame stays devoid of logprobs despite wire NaN padding.
    assert (r1.row_flags & wc.ROW_FLAG_HAS_LOGPROBS) == 0
    assert r1.lp_sampled is None
    assert r1.lp_rank is None
    assert r1.lp_topk is None

    # Normal logprob row decodes intact.
    assert r2.row_flags & wc.ROW_FLAG_HAS_LOGPROBS
    assert r2.lp_sampled is not None and math.isclose(r2.lp_sampled[0], -0.25, rel_tol=1e-6)
    assert r2.lp_rank == [1]

    # ROW_FLAG_HAS_LOGPROBS with non-empty tokens but absent lp_sampled must raise ValueError.
    missing_lp = pb.output_pb2.Frame()
    missing_lp.CopyFrom(frame)
    missing_lp.lp_sampled = b""
    with pytest.raises(ValueError):
        wc.decode_frame(missing_lp, backend=backend)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_columnar_frame_row_flag_has_cum_logprob_and_nan_preservation(backend: str) -> None:
    rows = [
        wc.FrameRow(
            handle=1,
            tokens=[10],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_NONE,
            cum_logprob=float("nan"),
        ),
        wc.FrameRow(
            handle=2,
            tokens=[20],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_HAS_CUM_LOGPROB,
            cum_logprob=None,
        ),
        wc.FrameRow(
            handle=3,
            tokens=[30],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            cum_logprob=-1.5,
        ),
    ]

    frame = wc.encode_frame(rows, frame_seq=1, iter_first=1, backend=backend)
    decoded = wc.decode_frame(frame, backend=backend)
    assert len(decoded) == 3
    r0, r1, r2 = decoded

    # Genuine NaN cum_logprob retains ROW_FLAG_HAS_CUM_LOGPROB and decodes as NaN.
    assert (r0.row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) != 0
    assert r0.cum_logprob is not None and math.isnan(r0.cum_logprob)

    # Absent cum_logprob clears ROW_FLAG_HAS_CUM_LOGPROB and decodes as None despite NaN padding.
    assert (r1.row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) == 0
    assert r1.cum_logprob is None

    # Finite cum_logprob decodes intact.
    assert (r2.row_flags & wc.ROW_FLAG_HAS_CUM_LOGPROB) != 0
    assert r2.cum_logprob is not None and math.isclose(r2.cum_logprob, -1.5, rel_tol=1e-6)

    # ROW_FLAG_HAS_CUM_LOGPROB with absent cum_logprob column must raise ValueError.
    missing_clp = pb.output_pb2.Frame()
    missing_clp.CopyFrom(frame)
    missing_clp.cum_logprob = b""
    with pytest.raises(ValueError, match="HAS_CUM_LOGPROB"):
        wc.decode_frame(missing_clp, backend=backend)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_columnar_frame_row_flag_omit_first_logprob(backend: str) -> None:
    rows = [
        wc.FrameRow(
            handle=10,
            tokens=[100, 101],
            finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            row_flags=wc.ROW_FLAG_HAS_LOGPROBS | wc.ROW_FLAG_OMIT_FIRST_LOGPROB,
            lp_sampled=[float("nan"), -0.4],
            lp_rank=[0, 1],
            lp_topk=[[], [(101, -0.4), (102, -1.1)]],
        ),
        wc.FrameRow(
            handle=11,
            tokens=[200],
            finish=pb.common_pb2.FINISH_REASON_END_ID,
            row_flags=(
                wc.ROW_FLAG_SEQ_FINAL
                | wc.ROW_FLAG_REQUEST_DONE
                | wc.ROW_FLAG_HAS_LOGPROBS
                | wc.ROW_FLAG_OMIT_FIRST_LOGPROB
            ),
            lp_sampled=[float("nan")],
            lp_rank=[0],
            lp_topk=[[]],
        ),
    ]

    frame = wc.encode_frame(rows, frame_seq=2, iter_first=5, backend=backend)
    decoded = wc.decode_frame(frame, backend=backend)
    assert len(decoded) == 2
    r0, r1 = decoded

    assert r0.row_flags & wc.ROW_FLAG_HAS_LOGPROBS
    assert r0.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB
    assert r0.lp_sampled is not None
    assert len(r0.lp_sampled) == 2
    assert math.isnan(r0.lp_sampled[0])
    assert math.isclose(r0.lp_sampled[1], -0.4, rel_tol=1e-6)
    assert r0.lp_rank == [0, 1]
    assert r0.lp_topk is not None
    assert r0.lp_topk[0] == []
    assert r0.lp_topk[1][0][0] == 101

    assert r1.row_flags & wc.ROW_FLAG_HAS_LOGPROBS
    assert r1.row_flags & wc.ROW_FLAG_OMIT_FIRST_LOGPROB
    assert r1.lp_sampled is not None
    assert len(r1.lp_sampled) == 1 and math.isnan(r1.lp_sampled[0])


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_columnar_frame_rejects_non_bijective_extra_index(backend: str) -> None:
    extra0 = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(engine_request_id=1, prompt_len=4, max_tokens=8)
    )
    extra1 = pb.output_pb2.RowExtra(
        prompt_info=pb.output_pb2.PromptInfo(engine_request_id=2, prompt_len=5, max_tokens=8)
    )

    two_row = wc.encode_frame(
        [
            wc.FrameRow(handle=1, tokens=[1], finish=0, row_flags=0, extra=extra0),
            wc.FrameRow(handle=2, tokens=[2], finish=0, row_flags=0, extra=extra1),
        ],
        frame_seq=1,
        iter_first=1,
        backend=backend,
    )
    # Duplicate extra_index: two rows point to extra 0.
    dup = pb.output_pb2.Frame()
    dup.CopyFrom(two_row)
    dup.extra_index = struct.pack("<II", 0, 0)
    with pytest.raises(ValueError):
        wc.decode_frame(dup, backend=backend)

    # Unreferenced extra: one row references extra 0, while extras[] holds two items.
    one_row = wc.encode_frame(
        [wc.FrameRow(handle=1, tokens=[1], finish=0, row_flags=0, extra=extra0)],
        frame_seq=2,
        iter_first=1,
        backend=backend,
    )
    orphan = pb.output_pb2.Frame()
    orphan.CopyFrom(one_row)
    orphan.extras.append(extra1)
    with pytest.raises(ValueError):
        wc.decode_frame(orphan, backend=backend)

    # Unreferenced extra when no row sets ROW_FLAG_HAS_EXTRA.
    no_extra = wc.encode_frame(
        [wc.FrameRow(handle=1, tokens=[1], finish=0, row_flags=0)],
        frame_seq=3,
        iter_first=1,
        backend=backend,
    )
    dangling = pb.output_pb2.Frame()
    dangling.CopyFrom(no_extra)
    dangling.extras.append(extra0)
    with pytest.raises(ValueError):
        wc.decode_frame(dangling, backend=backend)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_columnar_frame_avg_decoded_tokens_per_iter_roundtrip(backend: str) -> None:
    # Column is omitted when every row leaves avg_decoded_tokens_per_iter unset.
    omitted_frame = wc.encode_frame(
        [
            wc.FrameRow(handle=1, tokens=[1], finish=0, row_flags=0),
            wc.FrameRow(handle=2, tokens=[2], finish=0, row_flags=0),
        ],
        frame_seq=1,
        iter_first=1,
        backend=backend,
    )
    assert omitted_frame.avg_decoded_tokens_per_iter == b""
    omitted_rows = wc.decode_frame(omitted_frame, backend=backend)
    assert [r.avg_decoded_tokens_per_iter for r in omitted_rows] == [None, None]

    # Mixed rows preserve floats (including explicit 0.0) and map NaN back to None.
    mixed_frame = wc.encode_frame(
        [
            wc.FrameRow(
                handle=1, tokens=[1], finish=0, row_flags=0, avg_decoded_tokens_per_iter=2.5
            ),
            wc.FrameRow(
                handle=2, tokens=[2], finish=0, row_flags=0, avg_decoded_tokens_per_iter=None
            ),
            wc.FrameRow(
                handle=3, tokens=[3], finish=0, row_flags=0, avg_decoded_tokens_per_iter=0.0
            ),
        ],
        frame_seq=2,
        iter_first=2,
        backend=backend,
    )
    assert len(mixed_frame.avg_decoded_tokens_per_iter) == 3 * 4
    decoded = wc.decode_frame(mixed_frame, backend=backend)
    assert len(decoded) == 3
    assert decoded[0].avg_decoded_tokens_per_iter is not None
    assert math.isclose(decoded[0].avg_decoded_tokens_per_iter, 2.5, rel_tol=1e-6)
    assert decoded[1].avg_decoded_tokens_per_iter is None
    assert decoded[2].avg_decoded_tokens_per_iter == 0.0

    # Corrupt byte length is rejected.
    corrupt = pb.output_pb2.Frame()
    corrupt.CopyFrom(mixed_frame)
    corrupt.avg_decoded_tokens_per_iter = b"\x00\x01"
    with pytest.raises(ValueError):
        wc.decode_frame(corrupt, backend=backend)


def test_tensor_raw_bytes_empty_multidim_and_scalar_bfloat16() -> None:
    import numpy as np

    empty_np = np.empty((0, 3), dtype=np.float32)
    dt, shape, raw = wc.tensor_to_raw_bytes(empty_np)
    assert dt == pb.common_pb2.DTYPE_F32
    assert shape == [0, 3]
    assert raw == b""
    rt_np = wc.raw_bytes_to_tensor(dt, shape, raw, prefer_torch=False)
    assert isinstance(rt_np, np.ndarray)
    assert rt_np.shape == (0, 3)
    assert rt_np.dtype == np.float32

    scalar_np = np.array(3.25, dtype=np.float32)
    dt_s, shape_s, raw_s = wc.tensor_to_raw_bytes(scalar_np)
    assert dt_s == pb.common_pb2.DTYPE_F32
    assert shape_s == []
    assert len(raw_s) == 4
    rt_scalar_np = wc.raw_bytes_to_tensor(dt_s, shape_s, raw_s, prefer_torch=False)
    assert isinstance(rt_scalar_np, np.ndarray)
    assert rt_scalar_np.shape == ()
    assert math.isclose(float(rt_scalar_np), 3.25, rel_tol=1e-6)

    torch = pytest.importorskip("torch")

    empty_f32 = torch.empty((0, 3), dtype=torch.float32)
    dt_t, shape_t, raw_t = wc.tensor_to_raw_bytes(empty_f32)
    assert dt_t == pb.common_pb2.DTYPE_F32
    assert shape_t == [0, 3]
    assert raw_t == b""
    rt_f32 = wc.raw_bytes_to_tensor(dt_t, shape_t, raw_t, prefer_torch=True)
    assert tuple(rt_f32.shape) == (0, 3)
    assert rt_f32.dtype == torch.float32

    empty_bf16 = torch.empty((0, 3), dtype=torch.bfloat16)
    dt_eb, shape_eb, raw_eb = wc.tensor_to_raw_bytes(empty_bf16)
    assert dt_eb == pb.common_pb2.DTYPE_BF16
    assert shape_eb == [0, 3]
    assert raw_eb == b""
    rt_eb = wc.raw_bytes_to_tensor(dt_eb, shape_eb, raw_eb, prefer_torch=True)
    assert tuple(rt_eb.shape) == (0, 3)
    assert rt_eb.dtype == torch.bfloat16

    scalar_bf16 = torch.tensor(1.5, dtype=torch.bfloat16)
    dt_sb, shape_sb, raw_sb = wc.tensor_to_raw_bytes(scalar_bf16)
    assert dt_sb == pb.common_pb2.DTYPE_BF16
    assert shape_sb == []
    assert len(raw_sb) == 2
    rt_sb = wc.raw_bytes_to_tensor(dt_sb, shape_sb, raw_sb, prefer_torch=True)
    assert tuple(rt_sb.shape) == ()
    assert rt_sb.dtype == torch.bfloat16
    assert float(rt_sb.item()) == 1.5


def test_resolve_protoc_cmd_upper_bound_fallback_to_grpc_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = _load_contract_generator()

    def _make_fake_protoc(name: str, version_text: str) -> Path:
        p = tmp_path / name
        p.write_text(f"#!/bin/sh\necho '{version_text}'\n", encoding="utf-8")
        p.chmod(0o755)
        return p

    protoc_34_0 = _make_fake_protoc("protoc-34.0", "libprotoc 34.0")
    protoc_33_7 = _make_fake_protoc("protoc-33.7", "libprotoc 33.7")
    protoc_33_6 = _make_fake_protoc("protoc-33.6", "libprotoc 33.6")

    # libprotoc 34.0 exceeds floor 6.33.6 -> falls back to grpc_tools.protoc when installed.
    monkeypatch.setattr(shutil, "which", lambda _cmd: str(protoc_34_0))
    monkeypatch.setattr(gen, "_has_grpc_tools", lambda: True)
    assert gen._resolve_protoc_cmd(None, include_grpc=False, runtime_protobuf_floor="6.33.6") == [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
    ]
    assert gen._resolve_protoc_cmd(None, include_grpc=False) == [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
    ]

    # Without grpc_tools.protoc, too-new PATH protoc raises a clear upper-bound RuntimeError.
    monkeypatch.setattr(gen, "_has_grpc_tools", lambda: False)
    with pytest.raises(RuntimeError, match=r"34\.0.*33\.6"):
        gen._resolve_protoc_cmd(None, include_grpc=False, runtime_protobuf_floor="6.33.6")

    # Patch version 33.7 also exceeds 6.33.6 and falls back when grpc_tools is available.
    monkeypatch.setattr(shutil, "which", lambda _cmd: str(protoc_33_7))
    monkeypatch.setattr(gen, "_has_grpc_tools", lambda: True)
    assert gen._resolve_protoc_cmd(None, include_grpc=False, runtime_protobuf_floor="6.33.6") == [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
    ]

    # Compatible libprotoc 33.6 on PATH is selected directly.
    monkeypatch.setattr(shutil, "which", lambda _cmd: str(protoc_33_6))
    assert gen._resolve_protoc_cmd(None, include_grpc=False, runtime_protobuf_floor="6.33.6") == [
        str(protoc_33_6)
    ]


def test_generate_artifacts_gencode_floor_fallback_vs_explicit_protoc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = _load_contract_generator()

    fake_protoc = tmp_path / "protoc"
    fake_protoc.write_text("#!/bin/sh\necho 'libprotoc 33.6'\n", encoding="utf-8")
    fake_protoc.chmod(0o755)

    invoked: list[list[str]] = []

    def _fake_run(
        cmd: list[str],
        *,
        capture_output: bool = False,
        text: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="libprotoc 33.6\n", stderr="")
        is_grpc = cmd[:3] == [sys.executable, "-m", "grpc_tools.protoc"]
        invoked.append(cmd[:3] if is_grpc else [cmd[0]])
        out_arg = next(arg for arg in cmd if arg.startswith("--python_out="))
        out_dir = Path(out_arg.split("=", 1)[1]) / "engine" / "v1"
        out_dir.mkdir(parents=True, exist_ok=True)
        gencode_ver = "6.33.6" if is_grpc else "7.34.0"
        for name in _EXPECTED_PROTOS:
            (out_dir / f"{name}_pb2.py").write_text(
                f"# Protobuf Python Version: {gencode_ver}\n",
                encoding="utf-8",
            )
            (out_dir / f"{name}_pb2.pyi").write_text("# stub\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _cmd: str(fake_protoc))
    monkeypatch.setattr(gen, "_has_grpc_tools", lambda: True)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Auto-discovery falls back to grpc_tools.protoc when PATH protoc emits 7.34.0 gencode.
    artifacts = gen.generate_artifacts(
        _PROTO_ROOT,
        protoc=None,
        runtime_protobuf_floor="6.33.6",
    )
    assert invoked == [
        [str(fake_protoc)],
        [sys.executable, "-m", "grpc_tools.protoc"],
    ]
    assert b"# Protobuf Python Version: 6.33.6" in artifacts["common_pb2.py"]

    # Explicit --protoc must NOT silently fall back to grpc_tools.protoc.
    invoked.clear()
    with pytest.raises(RuntimeError, match="newer than the declared runtime floor"):
        gen.generate_artifacts(
            _PROTO_ROOT,
            protoc=fake_protoc,
            runtime_protobuf_floor="6.33.6",
        )
    assert invoked == [[str(fake_protoc.resolve())]]


def test_validate_generated_dir_floor(tmp_path: Path) -> None:
    gen = _load_contract_generator()

    gen_dir = tmp_path / "_generated"
    gen_dir.mkdir()
    (gen_dir / "common_pb2.py").write_text(
        "# Protobuf Python Version: 6.33.6\n",
        encoding="utf-8",
    )
    gen.validate_generated_dir_floor(gen_dir, "6.33.6")

    (gen_dir / "common_pb2.py").write_text(
        "# Protobuf Python Version: 7.34.0\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="newer than the declared runtime floor"):
        gen.validate_generated_dir_floor(gen_dir, "6.33.6")

    (gen_dir / "common_pb2.py").write_text(
        "# Protobuf Python Version: 4.25.3\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="major version is incompatible"):
        gen.validate_generated_dir_floor(gen_dir, "6.33.6")


def _load_setup_functions(
    names: Sequence[str],
    namespace: dict[str, object],
) -> dict[str, object]:
    setup_py = _REPO_ROOT / "setup.py"
    wanted = set(names)
    tree = ast.parse(setup_py.read_text(encoding="utf-8"))
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in nodes} == wanted
    ns: dict[str, object] = dict(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(setup_py), "exec"), ns)
    return ns


def _load_setup_extract_from_precompiled() -> Callable[[str, list[str], str], None]:
    wanted_names = (
        "is_visual_gen_native_artifact",
        "stage_visual_gen_native_libs",
        "should_skip_precompiled_package_data",
        "warn_on_build_skew",
        "extract_from_precompiled",
    )
    namespace = _load_setup_functions(wanted_names, {"os": os, "re": re, "Path": Path})
    extract_fn = namespace["extract_from_precompiled"]
    assert callable(extract_fn)
    return extract_fn


def _write_files(root: Path, files: Mapping[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (root / fname).write_text(content, encoding="utf-8")


def _assert_files_equal(
    root: Path,
    files: Mapping[str, str],
    *,
    reject_symlinks: bool = False,
) -> None:
    for fname, expected in files.items():
        path = root / fname
        if reject_symlinks:
            assert path.is_file() and not path.is_symlink()
        assert path.read_text(encoding="utf-8") == expected


def _make_complete_generated_files(tag: str) -> dict[str, str]:
    files: dict[str, str] = {
        "__init__.py": f"# generated init ({tag})\n",
        ".contracts-generated": f"tree_digest=sha256-tree-v1:{tag}\n",
    }
    for proto in _EXPECTED_PROTOS:
        files[f"{proto}_pb2.py"] = f"# Protobuf Python Version: 6.33.6 ({tag} {proto})\n"
        files[f"{proto}_pb2.pyi"] = f"# stub ({tag} {proto})\n"
    return files


@pytest.mark.parametrize("link", [False, True])
def test_setup_extract_from_precompiled_stages_symlinked_generated_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link: bool,
) -> None:
    """Local precompiled extraction stages _generated when it is a directory symlink."""
    extract_fn = _load_setup_extract_from_precompiled()

    # CMake-style generated directory targeted by a symlink in the precompiled checkout.
    cmake_gen = tmp_path / "cmake_build" / "generated_py"
    expected_files = _make_complete_generated_files("cmake-rev")
    _write_files(cmake_gen, expected_files)
    (cmake_gen / "stray.txt").write_text("ignored\n", encoding="utf-8")
    (cmake_gen / "__pycache__").mkdir()
    (cmake_gen / "__pycache__" / "common_pb2.cpython-311.pyc").write_bytes(b"pyc")

    precompiled_src = tmp_path / "precompiled_checkout"
    src_gen_parent = precompiled_src / "tensorrt_llm" / "contracts" / "engine" / "v1"
    src_gen_parent.mkdir(parents=True)
    (src_gen_parent / "_generated").symlink_to(cmake_gen, target_is_directory=True)

    # Regular native library and an unrelated symlinked directory that must NOT be traversed.
    src_libs = precompiled_src / "tensorrt_llm" / "libs"
    src_libs.mkdir(parents=True)
    src_so = src_libs / "libtensorrt_llm.so"
    src_so.write_bytes(b"fake-so")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "untracked.so").write_bytes(b"must-not-walk")
    (src_libs / "linked_subdir").symlink_to(outside_dir, target_is_directory=True)

    src_fmha = precompiled_src / "3rdparty" / "fmha_sm100"
    src_fmha.mkdir(parents=True)
    (src_fmha / "__init__.py").write_text("", encoding="utf-8")

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package_data = [
        "libs/*.so",
        "libs/**/*.so",
        "contracts/engine/v1/_generated/*.py",
        "contracts/engine/v1/_generated/*.pyi",
        "contracts/engine/v1/_generated/.contracts-generated",
    ]
    monkeypatch.setenv("TRTLLM_PRECOMPILED_LINK", "1" if link else "0")
    monkeypatch.chdir(checkout)
    extract_fn(str(precompiled_src), package_data, str(workspace))

    dst_gen = checkout / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    assert dst_gen.is_dir() and not dst_gen.is_symlink()
    _assert_files_equal(dst_gen, expected_files, reject_symlinks=True)
    for fname in expected_files:
        assert (dst_gen / fname).stat().st_ino != (cmake_gen / fname).stat().st_ino
    assert not (dst_gen / "stray.txt").exists()
    assert not (dst_gen / "__pycache__").exists()

    # Unrelated directory symlinks remain untraversed (followlinks=False preserved).
    assert not (checkout / "tensorrt_llm" / "libs" / "linked_subdir" / "untracked.so").exists()

    # Native libs still honor copy vs link mode.
    dst_so = checkout / "tensorrt_llm" / "libs" / "libtensorrt_llm.so"
    assert dst_so.is_symlink() is link


@pytest.mark.parametrize("source_kind", ["directory", "wheel"])
def test_setup_extract_from_precompiled_reuses_generated_only_as_complete_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """Incomplete precompiled _generated does not mix revisions; complete sets replace cleanly."""
    extract_fn = _load_setup_extract_from_precompiled()

    rev_a_files = _make_complete_generated_files("rev-a")
    rev_b_files = _make_complete_generated_files("rev-b")
    incomplete_rev_b = {k: v for k, v in rev_b_files.items() if k != "request_pb2.py"}

    checkout = tmp_path / "checkout"
    dst_gen = checkout / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    _write_files(dst_gen, rev_a_files)

    package_data = [
        "contracts/engine/v1/_generated/*.py",
        "contracts/engine/v1/_generated/*.pyi",
        "contracts/engine/v1/_generated/.contracts-generated",
    ]
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def _build_source(name: str, files: dict[str, str], *, symlink_entry: str | None = None) -> str:
        if source_kind == "directory":
            src_root = tmp_path / name
            src_gen = src_root / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
            src_gen.mkdir(parents=True)
            for fname, content in files.items():
                if fname == symlink_entry:
                    target = tmp_path / f"{name}_symlink_target.py"
                    target.write_text(content, encoding="utf-8")
                    (src_gen / fname).symlink_to(target)
                else:
                    (src_gen / fname).write_text(content, encoding="utf-8")
            (src_root / "3rdparty" / "fmha_sm100").mkdir(parents=True)
            (src_root / "3rdparty" / "fmha_sm100" / "__init__.py").write_text("", encoding="utf-8")
            return str(src_root)
        wheel_path = tmp_path / f"{name}.whl"
        with zipfile.ZipFile(wheel_path, "w") as whl:
            whl.writestr("fmha_sm100/__init__.py", "")
            for fname, content in files.items():
                member_name = f"tensorrt_llm/contracts/engine/v1/_generated/{fname}"
                if fname == symlink_entry:
                    info = zipfile.ZipInfo(member_name)
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    whl.writestr(info, content)
                else:
                    whl.writestr(member_name, content)
        return str(wheel_path)

    monkeypatch.delenv("TRTLLM_PRECOMPILED_LINK", raising=False)
    monkeypatch.chdir(checkout)

    # Incomplete rev-B source (missing request_pb2.py) must leave rev-A intact with no mixing.
    incomplete_src = _build_source("incomplete_rev_b", incomplete_rev_b)
    extract_fn(incomplete_src, package_data, str(workspace))
    assert dst_gen.is_dir() and not dst_gen.is_symlink()
    _assert_files_equal(dst_gen, rev_a_files)

    # Incoming set where one expected entry is a symlink must also be rejected as incomplete.
    symlinked_src = _build_source("symlink_rev_b", rev_b_files, symlink_entry="request_pb2.py")
    extract_fn(symlinked_src, package_data, str(workspace))
    _assert_files_equal(dst_gen, rev_a_files)

    # Complete rev-B source cleanly replaces all files in destination _generated (removing stale files).
    (dst_gen / "stale_rev_a_only.py").write_text("# stale\n", encoding="utf-8")
    complete_src = _build_source("complete_rev_b", rev_b_files)
    extract_fn(complete_src, package_data, str(workspace))
    assert dst_gen.is_dir() and not dst_gen.is_symlink()
    assert not (dst_gen / "stale_rev_a_only.py").exists()
    _assert_files_equal(dst_gen, rev_b_files, reject_symlinks=True)


@pytest.mark.parametrize(
    "case_kind",
    [
        "generated_dotdot",
        "leading_dotdot",
        "backslash_traversal",
        "absolute_path",
    ],
)
def test_setup_extract_from_precompiled_rejects_wheel_path_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_kind: str,
) -> None:
    """Malicious wheel member paths are rejected without deleting or overwriting outside files."""
    from setuptools.errors import SetupError

    extract_fn = _load_setup_extract_from_precompiled()

    checkout = tmp_path / "checkout"
    victim_inner = checkout / "tensorrt_llm" / "contracts" / "victim.py"
    victim_inner.parent.mkdir(parents=True)
    victim_inner.write_text("# intact inner\n", encoding="utf-8")
    victim_outer = tmp_path / "outside.py"
    victim_outer.write_text("# intact outer\n", encoding="utf-8")
    victim_abs = tmp_path / "absolute_victim.py"
    victim_abs.write_text("# intact absolute\n", encoding="utf-8")

    malicious_members = {
        "generated_dotdot": "tensorrt_llm/contracts/engine/v1/_generated/../../victim.py",
        "leading_dotdot": "../outside.py",
        "backslash_traversal": "tensorrt_llm/contracts/engine/v1/_generated\\..\\..\\victim.py",
        "absolute_path": str(victim_abs),
    }
    malicious_member = malicious_members[case_kind]

    # Seed valid rev-A _generated so we also confirm a rejected wheel leaves it untouched.
    rev_a_files = _make_complete_generated_files("rev-a")
    dst_gen = checkout / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    _write_files(dst_gen, rev_a_files)

    wheel_path = tmp_path / "malicious.whl"
    with zipfile.ZipFile(wheel_path, "w") as whl:
        whl.writestr("fmha_sm100/__init__.py", "")
        whl.writestr(malicious_member, "# pwned\n")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package_data = [
        "contracts/engine/v1/_generated/*.py",
        "contracts/engine/v1/_generated/*.pyi",
        "contracts/engine/v1/_generated/.contracts-generated",
    ]
    monkeypatch.delenv("TRTLLM_PRECOMPILED_LINK", raising=False)
    monkeypatch.chdir(checkout)

    with pytest.raises(SetupError):
        extract_fn(str(wheel_path), package_data, str(workspace))

    assert victim_inner.is_file()
    assert victim_inner.read_text(encoding="utf-8") == "# intact inner\n"
    assert victim_outer.is_file()
    assert victim_outer.read_text(encoding="utf-8") == "# intact outer\n"
    assert victim_abs.is_file()
    assert victim_abs.read_text(encoding="utf-8") == "# intact absolute\n"
    _assert_files_equal(dst_gen, rev_a_files)


@pytest.mark.parametrize("floor_source", ["requirements", "manifest"])
def test_setup_maybe_generate_validates_runtime_protobuf_floor(
    tmp_path: Path,
    floor_source: str,
) -> None:
    """_maybe_generate_engine_v1_contract_bindings validates gencode floor before early return."""
    staging = tmp_path / "checkout"
    proto_dir = staging / "contracts" / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    h = hashlib.sha256()
    for proto in sorted(_EXPECTED_PROTOS):
        proto_path = proto_dir / f"{proto}.proto"
        proto_path.write_text(
            f'syntax = "proto3"; package trtllm.engine.v1; // {proto}\n',
            encoding="utf-8",
        )
        digest = hashlib.sha256(proto_path.read_bytes()).hexdigest()
        h.update(f"engine/v1/{proto}.proto\0{digest}\n".encode("utf-8"))
    live_digest = f"sha256-tree-v1:{h.hexdigest()}"

    (staging / "scripts").mkdir(parents=True)
    (staging / "scripts" / "generate_contract_protos.py").write_text("# stub\n", encoding="utf-8")
    if floor_source == "requirements":
        (staging / "requirements.txt").write_text("protobuf>=6.33.6,<7\n", encoding="utf-8")
    else:
        (staging / "requirements.txt").write_text("numpy>=1.26\n", encoding="utf-8")
        manifest_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (manifest_dir / "manifest.json").write_text(
            json.dumps({"runtime_floors": {"protobuf": "6.33.6"}}) + "\n",
            encoding="utf-8",
        )

    gen_dir = staging / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"

    def _populate_generated(gencode_version: str) -> None:
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "__init__.py").write_text("# init\n", encoding="utf-8")
        (gen_dir / ".contracts-generated").write_text(
            f"Owned\ntree_digest={live_digest}\n",
            encoding="utf-8",
        )
        for proto in _EXPECTED_PROTOS:
            (gen_dir / f"{proto}_pb2.py").write_text(
                f"# Protobuf Python Version: {gencode_version}\n",
                encoding="utf-8",
            )
            (gen_dir / f"{proto}_pb2.pyi").write_text("# stub\n", encoding="utf-8")

    calls: list[list[str]] = []

    def _fake_check_call(cmd: list[str]) -> int:
        calls.append(cmd)
        _populate_generated("6.33.6")
        return 0

    fake_subprocess = types.SimpleNamespace(check_call=_fake_check_call)
    namespace = _load_setup_functions(
        ("_maybe_generate_engine_v1_contract_bindings",),
        {
            "Path": Path,
            "re": re,
            "subprocess": fake_subprocess,
            "sys": sys,
            "_ENGINE_V1_PROTO_NAMES": _EXPECTED_PROTOS,
            "__file__": str(staging / "setup.py"),
        },
    )
    maybe_gen = namespace["_maybe_generate_engine_v1_contract_bindings"]
    assert callable(maybe_gen)

    # Matching tree_digest + floor-compatible gencode (6.33.6) hits early return without protoc.
    _populate_generated("6.33.6")
    maybe_gen()
    assert calls == []

    # Matching tree_digest + newer gencode (7.34.0) must fall through to regenerate.
    (gen_dir / "common_pb2.py").write_text(
        "# Protobuf Python Version: 7.34.0\n",
        encoding="utf-8",
    )
    maybe_gen()
    assert len(calls) == 1
    assert "# Protobuf Python Version: 6.33.6" in (gen_dir / "common_pb2.py").read_text(
        encoding="utf-8"
    )

    # Subsequent call hits early return again.
    maybe_gen()
    assert len(calls) == 1

    # Matching tree_digest + incompatible older major gencode (4.25.3) also regenerates.
    (gen_dir / "common_pb2.py").write_text(
        "# Protobuf Python Version: 4.25.3\n",
        encoding="utf-8",
    )
    maybe_gen()
    assert len(calls) == 2

    # Undecodable .contracts-generated marker is treated as a cache miss and regenerates.
    (gen_dir / ".contracts-generated").write_bytes(b"\xff\xfe\xfd\n")
    maybe_gen()
    assert len(calls) == 3
    assert f"tree_digest={live_digest}" in (gen_dir / ".contracts-generated").read_text(
        encoding="utf-8"
    )


def test_setup_extract_from_precompiled_retains_backup_when_restore_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """If replacing _generated fails and restoring the backup also fails, keep the backup on disk."""
    extract_fn = _load_setup_extract_from_precompiled()

    checkout = tmp_path / "checkout"
    dst_gen = checkout / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    rev_a_files = _make_complete_generated_files("rev-a")
    _write_files(dst_gen, rev_a_files)

    precompiled_src = tmp_path / "precompiled_src"
    src_gen = precompiled_src / "tensorrt_llm" / "contracts" / "engine" / "v1" / "_generated"
    _write_files(src_gen, _make_complete_generated_files("rev-b"))
    (precompiled_src / "3rdparty" / "fmha_sm100").mkdir(parents=True)
    (precompiled_src / "3rdparty" / "fmha_sm100" / "__init__.py").write_text("", encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package_data = [
        "contracts/engine/v1/_generated/*.py",
        "contracts/engine/v1/_generated/*.pyi",
        "contracts/engine/v1/_generated/.contracts-generated",
    ]
    orig_replace = os.replace
    replace_calls = 0

    def _failing_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            # First replace moves existing _generated aside to backup_path.
            orig_replace(src, dst)
            return
        if replace_calls == 2:
            raise OSError("simulated install replace failure")
        raise OSError("simulated backup restore failure")

    monkeypatch.delenv("TRTLLM_PRECOMPILED_LINK", raising=False)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(os, "replace", _failing_replace)

    with pytest.raises(OSError, match="simulated install replace failure"):
        extract_fn(str(precompiled_src), package_data, str(workspace))

    backups = list(dst_gen.parent.glob("._generated_old_*"))
    assert len(backups) == 1
    assert backups[0].is_dir()
    _assert_files_equal(backups[0], rev_a_files)
    assert not list(dst_gen.parent.glob("._generated_stage_*"))
    assert "Backup retained on disk" in capfd.readouterr().err


def _available_wire_backends() -> list[str]:
    backends = ["python", "auto"]
    if _native.native_module() is not None:
        backends.append("cpp")
    return backends


def _all_server_message_cases() -> list[tuple[str | None, bytes, type[object], object]]:
    rows, acks, stats, lora = _sample_frame_inputs()
    expected_frame = wc.DecodedFrame(
        frame_seq=7,
        iter_first=10,
        iter_last=11,
        emit_time_ns=123456,
        rows=wc.decode_frame(
            wc.encode_frame(
                rows,
                frame_seq=7,
                iter_first=10,
                iter_last=11,
                emit_time_ns=123456,
                acks=acks,
                iteration_stats=stats,
                lora_set_changed=lora,
                backend="python",
            ),
            backend="python",
        ),
        acks=acks,
        iteration_stats=stats,
        lora_set_changed=lora,
    )
    accepted = pb.session_pb2.SessionAccepted(
        version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
        session_id=42,
        host_clock_ns=987654321,
    )
    submit_ack = pb.common_pb2.SubmitAck(
        batch_seq=9,
        rejected=[
            pb.common_pb2.RejectedRequest(
                index=0,
                handle=77,
                error=pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                    message="busy",
                ),
            )
        ],
    )
    notice = pb.session_pb2.SessionNotice(
        kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
        message="draining",
    )
    iter_stats = pb.stats_pb2.IterationStats(
        iter=15,
        timestamp_ns=555,
        num_active_requests=3,
    )
    lora_changed = pb.common_pb2.LoraSetChanged(
        added=[pb.common_pb2.LoraAdapterInfo(adapter_id=7, name="lora-a")],
        removed=[3],
    )
    frame_smsg = wc.encode_frame_bytes(
        rows,
        frame_seq=7,
        iter_first=10,
        iter_last=11,
        emit_time_ns=123456,
        acks=acks,
        iteration_stats=stats,
        lora_set_changed=lora,
        server_message=True,
        backend="python",
    )
    return [
        (
            "accepted",
            pb.session_pb2.ServerMessage(accepted=accepted).SerializeToString(),
            pb.session_pb2.SessionAccepted,
            accepted,
        ),
        (
            "frame",
            frame_smsg,
            wc.DecodedFrame,
            expected_frame,
        ),
        (
            "submit_ack",
            pb.session_pb2.ServerMessage(submit_ack=submit_ack).SerializeToString(),
            pb.common_pb2.SubmitAck,
            submit_ack,
        ),
        (
            "notice",
            pb.session_pb2.ServerMessage(notice=notice).SerializeToString(),
            pb.session_pb2.SessionNotice,
            notice,
        ),
        (
            "iteration_stats",
            pb.session_pb2.ServerMessage(iteration_stats=iter_stats).SerializeToString(),
            pb.stats_pb2.IterationStats,
            iter_stats,
        ),
        (
            "lora_set_changed",
            pb.session_pb2.ServerMessage(lora_set_changed=lora_changed).SerializeToString(),
            pb.common_pb2.LoraSetChanged,
            lora_changed,
        ),
        (
            None,
            pb.session_pb2.ServerMessage().SerializeToString(),
            type(None),
            None,
        ),
    ]


def test_encode_frame_bytes_server_message_and_decode_roundtrip() -> None:
    """encode_frame_bytes(server_message=...) matches ServerMessage{frame} bytes across backends."""
    rows, acks, stats, lora = _sample_frame_inputs()
    ref_frame = wc.encode_frame(
        rows,
        frame_seq=7,
        iter_first=10,
        iter_last=11,
        emit_time_ns=123456,
        acks=acks,
        iteration_stats=stats,
        lora_set_changed=lora,
        backend="python",
    )
    assert isinstance(ref_frame, pb.output_pb2.Frame)
    expected_frame_bytes = ref_frame.SerializeToString()
    expected_smsg_bytes = pb.session_pb2.ServerMessage(frame=ref_frame).SerializeToString()

    empty_frame = wc.encode_frame([], frame_seq=0, iter_first=0, backend="python")
    assert isinstance(empty_frame, pb.output_pb2.Frame)
    expected_empty_smsg = pb.session_pb2.ServerMessage(frame=empty_frame).SerializeToString()
    assert expected_empty_smsg == b"\x12\x00"

    ack_only_frame = wc.encode_frame([], frame_seq=3, iter_first=5, acks=acks, backend="python")
    assert isinstance(ack_only_frame, pb.output_pb2.Frame)
    expected_ack_only_smsg = pb.session_pb2.ServerMessage(frame=ack_only_frame).SerializeToString()

    decoded_by_backend: dict[str, wc.DecodedFrame] = {}
    for backend in _available_wire_backends():
        raw_frame = wc.encode_frame_bytes(
            rows,
            frame_seq=7,
            iter_first=10,
            iter_last=11,
            emit_time_ns=123456,
            acks=acks,
            iteration_stats=stats,
            lora_set_changed=lora,
            server_message=False,
            backend=backend,
        )
        raw_smsg = wc.encode_frame_bytes(
            rows,
            frame_seq=7,
            iter_first=10,
            iter_last=11,
            emit_time_ns=123456,
            acks=acks,
            iteration_stats=stats,
            lora_set_changed=lora,
            server_message=True,
            backend=backend,
        )
        assert raw_frame == expected_frame_bytes
        assert raw_smsg == expected_smsg_bytes

        decoded_frame = wc.decode_frame_bytes(raw_frame, backend=backend)
        assert decoded_frame == wc.decode_frame_bytes(bytearray(raw_frame), backend=backend)
        assert decoded_frame == wc.decode_frame_bytes(memoryview(raw_frame), backend=backend)

        kind, parsed = wc.parse_server_message(raw_smsg, backend=backend)
        assert kind == "frame"
        assert isinstance(parsed, wc.DecodedFrame)
        assert parsed == decoded_frame
        assert parsed.frame_seq == 7
        assert parsed.iter_first == 10
        assert parsed.iter_last == 11
        assert parsed.emit_time_ns == 123456
        assert parsed.acks == acks
        assert parsed.iteration_stats == stats
        assert parsed.lora_set_changed == lora
        decoded_by_backend[backend] = parsed

        # Empty and ack-only ServerMessage{frame} envelopes match protobuf serialization exactly.
        empty_smsg = wc.encode_frame_bytes(
            [], frame_seq=0, iter_first=0, server_message=True, backend=backend
        )
        assert empty_smsg == expected_empty_smsg
        empty_kind, empty_decoded = wc.parse_server_message(empty_smsg, backend=backend)
        assert empty_kind == "frame"
        assert isinstance(empty_decoded, wc.DecodedFrame)
        assert empty_decoded.rows == []

        ack_only_smsg = wc.encode_frame_bytes(
            [], frame_seq=3, iter_first=5, acks=acks, server_message=True, backend=backend
        )
        assert ack_only_smsg == expected_ack_only_smsg
        ack_kind, ack_decoded = wc.parse_server_message(ack_only_smsg, backend=backend)
        assert ack_kind == "frame"
        assert isinstance(ack_decoded, wc.DecodedFrame)
        assert ack_decoded.rows == []
        assert ack_decoded.acks == acks

    for backend, decoded in decoded_by_backend.items():
        assert decoded == decoded_by_backend["python"], f"DecodedFrame mismatch for {backend}"


def test_parse_server_message_all_oneof_kinds_and_backend_parity() -> None:
    """parse_server_message handles all ServerMessage oneofs identically across available backends."""
    cases = _all_server_message_cases()
    descriptor_kinds = {
        field.name
        for field in pb.session_pb2.ServerMessage.DESCRIPTOR.oneofs_by_name["payload"].fields
    }
    tested_kinds = {kind for kind, _, _, _ in cases if kind is not None}
    assert tested_kinds == descriptor_kinds

    backends = _available_wire_backends()
    for expected_kind, raw, expected_type, expected_payload in cases:
        py_res = wc.parse_server_message(raw, backend="python")
        assert py_res[0] == expected_kind
        assert type(py_res[1]) is expected_type
        assert py_res[1] == expected_payload

        for backend in backends:
            res = wc.parse_server_message(raw, backend=backend)
            assert res[0] == py_res[0]
            assert type(res[1]) is type(py_res[1])
            assert res[1] == py_res[1]
            assert wc.parse_server_message(bytearray(raw), backend=backend) == res
            assert wc.parse_server_message(memoryview(raw), backend=backend) == res

    # Malformed ServerMessage wire bytes and corrupt Frame columns raise ValueError on every backend.
    bad_frame = wc.encode_frame(
        [wc.FrameRow(handle=1, tokens=[5], finish=0, row_flags=0)],
        frame_seq=1,
        iter_first=1,
        backend="python",
    )
    assert isinstance(bad_frame, pb.output_pb2.Frame)
    bad_frame.handle = b"\x01\x02"
    bad_frame_smsg = pb.session_pb2.ServerMessage(frame=bad_frame).SerializeToString()

    for backend in backends:
        with pytest.raises(ValueError):
            wc.parse_server_message(b"\x12\x05\x0a", backend=backend)
        with pytest.raises(ValueError, match="handle"):
            wc.parse_server_message(bad_frame_smsg, backend=backend)


def test_wire_codec_native_dispatch_matches_python_for_all_server_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify wire_codec's native wrapper glue matches engineWire.cpp's return contract and Python."""

    def _fake_decode_frame(
        data: bytes | bytearray | memoryview, row_type: type[wc.FrameRow] | None = None
    ) -> tuple[
        tuple[int, int, int, int, int, list[bytes], list[bytes], list[bytes]],
        list[wc.FrameRow],
    ]:
        decoded = wc.decode_frame_bytes(data, backend="python")
        assert row_type is wc.FrameRow
        native_rows: list[wc.FrameRow] = []
        for row in decoded.rows:
            extra_bytes = (
                row.extra.SerializeToString() if isinstance(row.extra, ProtoMessage) else row.extra
            )
            native_rows.append(
                wc.FrameRow(
                    handle=row.handle,
                    tokens=list(row.tokens),
                    finish=row.finish,
                    row_flags=row.row_flags,
                    seq=row.seq,
                    stop_index=row.stop_index,
                    replace_from=row.replace_from,
                    cum_logprob=row.cum_logprob,
                    decoding_iter=row.decoding_iter,
                    cached_tokens=row.cached_tokens,
                    lp_sampled=None if row.lp_sampled is None else list(row.lp_sampled),
                    lp_rank=None if row.lp_rank is None else list(row.lp_rank),
                    lp_topk=row.lp_topk,
                    extra=extra_bytes,
                    avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
                )
            )
        header = (
            decoded.frame_seq,
            decoded.iter_first,
            decoded.iter_last,
            decoded.emit_time_ns,
            len(native_rows),
            [msg.SerializeToString() for msg in decoded.acks],
            [msg.SerializeToString() for msg in decoded.iteration_stats],
            [msg.SerializeToString() for msg in decoded.lora_set_changed],
        )
        return header, native_rows

    def _fake_encode_frame(
        rows: Sequence[wc.FrameRow],
        *,
        frame_seq: int,
        iter_first: int = 0,
        iter_last: int = 0,
        emit_time_ns: int = 0,
        acks: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
        iteration_stats: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
        lora_set_changed: Sequence[ProtoMessage | bytes | bytearray | memoryview] = (),
        server_message: bool = False,
    ) -> bytes:
        return wc.encode_frame_bytes(
            rows,
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            emit_time_ns=emit_time_ns,
            acks=acks,
            iteration_stats=iteration_stats,
            lora_set_changed=lora_set_changed,
            server_message=server_message,
            backend="python",
        )

    def _fake_parse_server_message(
        data: bytes | bytearray | memoryview, row_type: type[wc.FrameRow] | None = None
    ) -> tuple[str | None, object]:
        msg = pb.session_pb2.ServerMessage()
        msg.ParseFromString(bytes(data))
        kind = msg.WhichOneof("payload")
        if kind is None:
            return None, None
        if kind == "frame":
            return "frame", _fake_decode_frame(msg.frame.SerializeToString(), row_type)
        return kind, getattr(msg, kind).SerializeToString()

    fake_native = types.ModuleType("fake_engine_wire")
    setattr(fake_native, "encode_frame", _fake_encode_frame)
    setattr(fake_native, "decode_frame", _fake_decode_frame)
    setattr(fake_native, "parse_server_message", _fake_parse_server_message)
    monkeypatch.setattr(_native, "_native_module", fake_native)

    rows, acks, stats, lora = _sample_frame_inputs()
    for server_message in (False, True):
        assert wc.encode_frame_bytes(
            rows,
            frame_seq=7,
            iter_first=10,
            iter_last=11,
            emit_time_ns=123456,
            acks=acks,
            iteration_stats=stats,
            lora_set_changed=lora,
            server_message=server_message,
            backend="cpp",
        ) == wc.encode_frame_bytes(
            rows,
            frame_seq=7,
            iter_first=10,
            iter_last=11,
            emit_time_ns=123456,
            acks=acks,
            iteration_stats=stats,
            lora_set_changed=lora,
            server_message=server_message,
            backend="python",
        )

    raw_frame = wc.encode_frame_bytes(
        rows,
        frame_seq=7,
        iter_first=10,
        iter_last=11,
        emit_time_ns=123456,
        acks=acks,
        iteration_stats=stats,
        lora_set_changed=lora,
        server_message=False,
        backend="python",
    )
    assert wc.decode_frame_bytes(raw_frame, backend="cpp") == wc.decode_frame_bytes(
        raw_frame, backend="python"
    )

    for _expected_kind, raw, expected_type, expected_payload in _all_server_message_cases():
        cpp_kind, cpp_payload = wc.parse_server_message(raw, backend="cpp")
        py_kind, py_payload = wc.parse_server_message(raw, backend="python")
        assert cpp_kind == py_kind
        assert type(cpp_payload) is expected_type is type(py_payload)
        assert cpp_payload == expected_payload == py_payload

    # An unrecognized payload kind from a native module raises ValueError rather than KeyError.
    setattr(
        fake_native,
        "parse_server_message",
        lambda _data, _row_type=None: ("future_kind", b""),
    )
    with pytest.raises(ValueError, match="Unsupported ServerMessage payload kind"):
        wc.parse_server_message(b"", backend="cpp")


def test_read_shm_fd_into_bytearray_loops_on_short_reads_and_detects_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_read_shm_fd_into_bytearray loops until full size on partial readinto calls and fails on EOF."""
    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)

    payload = b"0123456789abcdef"  # 16 bytes
    loc = wc.write_shm_bytes(payload)
    try:
        real_fdopen = os.fdopen

        class _ChunkedReader:
            def __init__(
                self, inner: object, step: int, *, truncate_after: int | None = None
            ) -> None:
                self._inner = inner
                self._step = step
                self._truncate_after = truncate_after
                self._delivered = 0
                self.readinto_calls = 0

            def __enter__(self) -> _ChunkedReader:
                getattr(self._inner, "__enter__")()
                return self

            def __exit__(self, *args: object) -> object:
                return getattr(self._inner, "__exit__")(*args)

            def seek(self, offset: int) -> int:
                return int(getattr(self._inner, "seek")(offset))

            def readinto(self, buf: memoryview) -> int:
                self.readinto_calls += 1
                if self._truncate_after is not None and self._delivered >= self._truncate_after:
                    return 0
                limit = min(len(buf), self._step)
                if self._truncate_after is not None:
                    limit = min(limit, self._truncate_after - self._delivered)
                nread = int(getattr(self._inner, "readinto")(buf[:limit]))
                self._delivered += nread
                return nread

        readers: list[_ChunkedReader] = []

        def _chunked_fdopen(fd: int, mode: str) -> _ChunkedReader:
            r = _ChunkedReader(real_fdopen(fd, mode), step=5)
            readers.append(r)
            return r

        monkeypatch.setattr(wc.os, "fdopen", _chunked_fdopen)
        got = wc.read_shm_bytearray(loc)
        assert bytes(got) == payload
        assert len(readers) == 1 and readers[0].readinto_calls == 4

        # Premature EOF (readinto returns 0 before full size) raises short-read ValueError.
        def _eof_fdopen(fd: int, mode: str) -> _ChunkedReader:
            return _ChunkedReader(real_fdopen(fd, mode), step=5, truncate_after=7)

        monkeypatch.setattr(wc.os, "fdopen", _eof_fdopen)
        with pytest.raises(ValueError, match="shared memory short read"):
            wc.read_shm_bytearray(loc)
    finally:
        monkeypatch.undo()
        monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
        wc.unlink_shm(loc)


def test_open_cuda_ipc_ref_guards_missing_torch_dtype_and_preserves_primary_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """open_cuda_ipc_ref rejects missing torch dtypes cleanly and never masks primary errors on close."""

    class _FakeAllocTensor:
        def __init__(self, shape: tuple[int, ...], dtype: str, device: str, ptr: int) -> None:
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    fake_torch = types.ModuleType("torch")
    setattr(fake_torch, "float32", "float32")
    setattr(
        fake_torch,
        "empty",
        lambda shape, dtype, device: _FakeAllocTensor(shape, dtype, device, 0x20000),
    )
    setattr(
        fake_torch,
        "cuda",
        types.SimpleNamespace(
            device_count=lambda: 1,
            device=_FakeCudaDeviceCtx,
            current_stream=lambda _dev: _FakeCudaStream(0xCAFE),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 1) Missing torch dtype (e.g., float8_e4m3fn absent on older PyTorch) raises clear ValueError.
    fp8_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_FP8_E4M3,
        shape=[4],
        device=0,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"M" * 64,
            offset=0,
            size=4,
            event_handle=b"",
        ),
    )
    with pytest.raises(ValueError, match="does not support dtype"):
        wc.open_cuda_ipc_ref(fp8_ref)

    # 2) close_cuda_ipc_handle failure during exception cleanup must not mask primary exception.
    close_attempts: list[int] = []

    class _DoubleFailureBackend:
        def open_mem_handle(self, _h: bytes) -> int:
            return 0x40000

        def get_address_range(self, ptr: int) -> tuple[int, int]:
            return ptr, 64

        def wait_ipc_event(self, _ev: bytes, _stream: int) -> None:
            return None

        def memcpy_d2d_and_sync(self, _dst: int, _src: int, _nbytes: int, _stream: int) -> None:
            raise RuntimeError("primary copy failure")

        def close_mem_handle(self, ptr: int) -> None:
            close_attempts.append(ptr)
            raise RuntimeError("secondary close failure")

    monkeypatch.setattr(wc, "_CUDA_IPC", _DoubleFailureBackend())
    f32_ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[4],
        device=0,
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"M" * 64,
            offset=0,
            size=16,
            event_handle=b"",
        ),
    )
    with pytest.raises(RuntimeError, match="primary copy failure"):
        wc.open_cuda_ipc_ref(f32_ref)
    assert close_attempts == [0x40000]

    # 3) On the happy path (no primary exception), close_cuda_ipc_handle failure still surfaces.
    close_attempts.clear()

    class _CloseOnlyFailureBackend(_DoubleFailureBackend):
        def memcpy_d2d_and_sync(self, _dst: int, _src: int, _nbytes: int, _stream: int) -> None:
            return None

    monkeypatch.setattr(wc, "_CUDA_IPC", _CloseOnlyFailureBackend())
    with pytest.raises(RuntimeError, match="secondary close failure"):
        wc.open_cuda_ipc_ref(f32_ref)
    assert close_attempts == [0x40000]


def test_cuda_ipc_backend_ensure_loaded_double_checked_locking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent _ensure_loaded calls synchronize via _lock and initialize the backend once."""
    backend = wc._CudaIpcBackend()
    monkeypatch.setitem(sys.modules, "cuda", None)
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", None)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", None)

    load_entered = threading.Event()
    release_load = threading.Event()
    load_calls = 0

    dummy_rt = types.SimpleNamespace(
        **{
            fn: types.SimpleNamespace()
            for fn in (
                "cudaIpcGetMemHandle",
                "cudaIpcOpenMemHandle",
                "cudaIpcCloseMemHandle",
                "cudaEventCreateWithFlags",
                "cudaEventRecord",
                "cudaEventDestroy",
                "cudaIpcGetEventHandle",
                "cudaIpcOpenEventHandle",
                "cudaStreamWaitEvent",
                "cudaMemcpyAsync",
                "cudaStreamSynchronize",
            )
        }
    )

    def _gated_load_cdll(names: tuple[str, ...]) -> object:
        nonlocal load_calls
        if "libcudart.so" in names:
            load_calls += 1
            load_entered.set()
            assert release_load.wait(timeout=5.0)
            return dummy_rt
        return None

    monkeypatch.setattr(wc._CudaIpcBackend, "_load_cdll", staticmethod(_gated_load_cdll))

    errors: list[BaseException] = []

    def _run_load() -> None:
        try:
            backend._ensure_loaded()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run_load)
    t2 = threading.Thread(target=_run_load)
    t1.start()
    assert load_entered.wait(timeout=5.0)
    t2.start()
    release_load.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert load_calls == 1
    assert backend._mode == "ctypes"
    assert backend._cudart is dummy_rt


def test_add_session_servicer_respects_subclass_stream_override() -> None:
    """add_SessionServiceServicer_to_server must not bypass a subclass-overridden Stream()."""
    import grpc

    class _FakeServer:
        def __init__(self) -> None:
            self.registered_handlers: dict[str, dict[str, grpc.RpcMethodHandler]] = {}

        def add_generic_rpc_handlers(self, _handlers: tuple[grpc.GenericRpcHandler, ...]) -> None:
            return None

        def add_registered_method_handlers(
            self,
            service_name: str,
            method_handlers: dict[str, grpc.RpcMethodHandler],
        ) -> None:
            self.registered_handlers[service_name] = dict(method_handlers)

    class _ParentWithRaw(grpc_stubs.SessionServiceServicer):
        def Stream(
            self,
            request_iterator: object,
            context: object,
        ) -> object:
            return ("parent_stream", request_iterator, context)

        def _stream_raw_for_grpc(
            self,
            request_iterator: object,
            context: object,
        ) -> object:
            return ("parent_raw", request_iterator, context)

    class _ChildOverridesStream(_ParentWithRaw):
        def Stream(
            self,
            request_iterator: object,
            context: object,
        ) -> object:
            return ("child_stream", request_iterator, context)

    class _ChildOverridesBoth(_ParentWithRaw):
        def Stream(
            self,
            request_iterator: object,
            context: object,
        ) -> object:
            return ("child_stream", request_iterator, context)

        def _stream_raw_for_grpc(
            self,
            request_iterator: object,
            context: object,
        ) -> object:
            return ("child_raw", request_iterator, context)

    # 1) Parent with both Stream and _stream_raw_for_grpc binds _stream_raw_for_grpc fast path.
    srv_parent = _FakeServer()
    parent_inst = _ParentWithRaw()
    grpc_stubs.add_SessionServiceServicer_to_server(parent_inst, cast(grpc.Server, srv_parent))
    h_parent = srv_parent.registered_handlers[grpc_stubs.SESSION_SERVICE_NAME]["Stream"]
    assert h_parent.stream_stream == parent_inst._stream_raw_for_grpc
    assert h_parent.response_serializer is grpc_stubs._serialize_server_message_or_raw

    # 2) Subclass overriding Stream() without overriding _stream_raw_for_grpc binds subclass Stream().
    srv_child = _FakeServer()
    child_inst = _ChildOverridesStream()
    grpc_stubs.add_SessionServiceServicer_to_server(child_inst, cast(grpc.Server, srv_child))
    h_child = srv_child.registered_handlers[grpc_stubs.SESSION_SERVICE_NAME]["Stream"]
    assert h_child.stream_stream == child_inst.Stream
    assert h_child.response_serializer == pb.session_pb2.ServerMessage.SerializeToString

    # 3) Subclass overriding both Stream() and _stream_raw_for_grpc binds child _stream_raw_for_grpc.
    srv_both = _FakeServer()
    both_inst = _ChildOverridesBoth()
    grpc_stubs.add_SessionServiceServicer_to_server(both_inst, cast(grpc.Server, srv_both))
    h_both = srv_both.registered_handlers[grpc_stubs.SESSION_SERVICE_NAME]["Stream"]
    assert h_both.stream_stream == both_inst._stream_raw_for_grpc
    assert h_both.response_serializer is grpc_stubs._serialize_server_message_or_raw

    # 4) Instance-level Stream override on parent instance also takes precedence over class raw path.
    srv_inst = _FakeServer()
    patched_inst = _ParentWithRaw()

    def _instance_stream(request_iterator: object, context: object) -> object:
        return ("instance_stream", request_iterator, context)

    setattr(patched_inst, "Stream", _instance_stream)
    grpc_stubs.add_SessionServiceServicer_to_server(patched_inst, cast(grpc.Server, srv_inst))
    h_inst = srv_inst.registered_handlers[grpc_stubs.SESSION_SERVICE_NAME]["Stream"]
    assert h_inst.stream_stream is _instance_stream
    assert h_inst.response_serializer == pb.session_pb2.ServerMessage.SerializeToString


def test_v1_3_multimodal_fields_are_additive() -> None:
    req = pb.request_pb2
    common = pb.common_pb2
    output = pb.output_pb2
    assert req.MULTIMODAL_MODE_EMBEDDINGS == 3
    mm = req.MultimodalInput.DESCRIPTOR
    legacy = mm.fields_by_number[7]
    assert legacy.name == legacy.json_name == "embeddings"
    assert legacy.message_type is req.PrecomputedEmbedding.DESCRIPTOR
    assert not legacy.GetOptions().deprecated
    assert legacy.is_repeated
    assert req.Request.DESCRIPTOR.fields_by_name["accepts_external_tensor_results"].number == 71
    for name, number in {
        "embedding_items": 11,
        "mrope_position_ids": 12,
        "mrope_position_deltas": 13,
        "multimodal_input_layout": 14,
        "multimodal_hashes": 15,
    }.items():
        assert mm.fields_by_name[name].number == number
    assert mm.fields_by_name["embedding_items"].is_repeated
    assert (
        mm.fields_by_name["embedding_items"].message_type is req.MultimodalEmbeddingItem.DESCRIPTOR
    )
    metadata = common.ExternalTensorHandle.DESCRIPTOR.fields_by_name["metadata"]
    assert metadata.message_type is common.ModelInputProperties.DESCRIPTOR
    assert mm.fields_by_name["multimodal_hashes"].is_repeated
    kinds = pb.capabilities_pb2.ModelInputValueKind.DESCRIPTOR.values_by_name
    assert kinds["MODEL_INPUT_VALUE_KIND_SEQUENCE"].number == 8
    assert kinds["MODEL_INPUT_VALUE_KIND_EXTERNAL_TENSOR"].number == 11
    layout = mm.fields_by_name["multimodal_input_layout"]
    assert layout.type == layout.TYPE_STRING and layout.has_presence
    assert not set(req.DisaggParams.DESCRIPTOR.fields_by_number).intersection(
        set(range(10, 20)) | set(range(22, 30))
    )
    for name, index in {
        "cuda_ipc": 10,
        "shm_or_blob": 11,
        "nixl": 12,
        "local": 13,
    }.items():
        field = common.ExternalTensorHandle.DESCRIPTOR.fields_by_name[name]
        assert field.number == index and field.containing_oneof.name == "transport"
    for name, index in {"tensor": 10, "handle": 11}.items():
        field = req.MultimodalEmbeddingItem.DESCRIPTOR.fields_by_name[name]
        assert field.number == index and field.containing_oneof.name == "payload"
    row_fields = output.RowExtra.DESCRIPTOR.fields_by_name
    assert row_fields["step_metrics"].number == 6
    assert row_fields["step_metrics"].message_type is output.StepMetrics.DESCRIPTOR
    for name, number in {
        "mm_embedding_handles": 7,
        "mrope_position_ids_handle": 8,
        "mrope_position_deltas_handle": 9,
    }.items():
        field = row_fields[name]
        assert field.number == number
        assert field.message_type is common.ExternalTensorHandle.DESCRIPTOR
        assert field.is_repeated == (name == "mm_embedding_handles")
    empty = row_fields["has_empty_mm_embedding_handles"]
    assert empty.number == 10 and empty.type == empty.TYPE_BOOL


def test_multimodal_contract_parses_legacy_and_current_payloads() -> None:
    from google.protobuf.json_format import Parse

    common = pb.common_pb2
    request = pb.request_pb2
    old = Parse(
        '{"mode":"MULTIMODAL_MODE_PREPROCESSED","embeddings":[{"itemIndex":3}]}',
        request.MultimodalInput(),
    )
    assert old.embeddings[0].item_index == 3
    mm = request.MultimodalInput(mode=request.MULTIMODAL_MODE_EMBEDDINGS)
    mm.embeddings.add(item_index=3, tensor=common.TensorRef(inline_bytes=b"old"))
    cuda = common.ExternalTensorHandle(
        dtype=common.DTYPE_F16,
        shape=[2, 4],
        strides=[4, 1],
        byte_size=16,
        cuda_ipc=common.CudaIpcTensorHandle(storage_handle=b"x" * 64, byte_offset=8),
    )
    nixl = common.ExternalTensorHandle(
        dtype=common.DTYPE_I64,
        shape=[1],
        strides=[1],
        byte_size=8,
        expires_at_unix_ms=2**48,
        nixl=common.NixlTensorHandle(
            agent_name="encoder",
            endpoint="encoder.example:5000",
            xfer_descriptor=b"x",
            lease_id="lease",
        ),
    )
    mm.embedding_items.add(modality="image", prompt_offset=0, token_length=2, handle=cuda)
    mm.mrope_position_ids.CopyFrom(nixl)
    mm.mrope_position_deltas.CopyFrom(nixl)
    mm.multimodal_input_layout = '{"prompt_token_ids":[0,1]}'
    mm.multimodal_hashes.append(bytes(32))
    mm.model_inputs.add(path="image.optional").null_value.SetInParent()
    assert request.MultimodalInput.FromString(mm.SerializeToString()) == mm
    extra = pb.output_pb2.RowExtra(
        step_metrics=pb.output_pb2.StepMetrics(
            spec=pb.output_pb2.SpecDecodingStats(total_drafted=8, total_accepted=4)
        ),
        mm_embedding_handles=[cuda],
        mrope_position_ids_handle=nixl,
        mrope_position_deltas_handle=nixl,
    )
    assert pb.output_pb2.RowExtra.FromString(extra.SerializeToString()) == extra


def _live_file_descriptor_protos() -> dict[str, descriptor_pb2.FileDescriptorProto]:
    mods = (
        pb.capabilities_pb2,
        pb.common_pb2,
        pb.control_pb2,
        pb.disagg_pb2,
        pb.output_pb2,
        pb.request_pb2,
        pb.session_pb2,
        pb.stats_pb2,
    )
    out: dict[str, descriptor_pb2.FileDescriptorProto] = {}
    for mod in mods:
        fd_proto = descriptor_pb2.FileDescriptorProto()
        mod.DESCRIPTOR.CopyToProto(fd_proto)
        out[str(fd_proto.name)] = fd_proto
    return out


def test_disagg_surface_golden_matches_proto_descriptors() -> None:
    gen = _load_contract_generator()
    golden_path = _PROTO_ROOT / "engine" / "v1" / "disagg_surface_golden.json"
    diff = gen.diff_disagg_surface_golden(golden_path, _live_file_descriptor_protos())
    if diff is not None:
        pytest.fail(
            "Disaggregated contract surface drifted from contracts/engine/v1/disagg_surface_golden.json.\n"
            "Regenerate with: python3 scripts/generate_contract_protos.py --update-disagg-surface\n"
            f"{diff}"
        )


def test_disagg_surface_golden_allowlist_sensitivity_and_isolation() -> None:
    gen = _load_contract_generator()
    base_fds = _live_file_descriptor_protos()
    baseline = gen.render_disagg_surface_json(base_fds)

    def _clone_fds() -> dict[str, descriptor_pb2.FileDescriptorProto]:
        cloned: dict[str, descriptor_pb2.FileDescriptorProto] = {}
        for name, fd in base_fds.items():
            copy = descriptor_pb2.FileDescriptorProto()
            copy.CopyFrom(fd)
            cloned[name] = copy
        return cloned

    def _add_optional_field(
        fds: dict[str, descriptor_pb2.FileDescriptorProto],
        proto_file: str,
        msg_name: str,
        field_name: str,
        number: int,
        field_type: int,
    ) -> None:
        msg = next(m for m in fds[proto_file].message_type if m.name == msg_name)
        msg.field.add(
            name=field_name,
            number=number,
            label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
            type=field_type,
        )

    # Positive control 1: mutating DisaggParams triggers disagg surface drift.
    fds_dp = _clone_fds()
    _add_optional_field(
        fds_dp,
        "engine/v1/request.proto",
        "DisaggParams",
        "synthetic_disagg_field",
        89,
        descriptor_pb2.FieldDescriptorProto.TYPE_BOOL,
    )
    assert gen.render_disagg_surface_json(fds_dp) != baseline

    # Positive control 2: mutating disagg.proto (all_symbols) triggers drift.
    fds_kh = _clone_fds()
    _add_optional_field(
        fds_kh,
        "engine/v1/disagg.proto",
        "KvHandoff",
        "synthetic_handoff_field",
        89,
        descriptor_pb2.FieldDescriptorProto.TYPE_UINT32,
    )
    assert gen.render_disagg_surface_json(fds_kh) != baseline

    # Positive control 3: mutating RequestTiming disagg field triggers drift.
    fds_rt = _clone_fds()
    rt_msg = next(
        m for m in fds_rt["engine/v1/output.proto"].message_type if m.name == "RequestTiming"
    )
    kv_bytes = next(f for f in rt_msg.field if f.name == "kv_transfer_bytes")
    kv_bytes.type = descriptor_pb2.FieldDescriptorProto.TYPE_INT64
    assert gen.render_disagg_surface_json(fds_rt) != baseline

    # Positive control 4: mutating map<K, V> synthetic Entry nested_type triggers drift.
    fds_map = _clone_fds()
    props_msg = next(
        m
        for m in fds_map["engine/v1/common.proto"].message_type
        if m.name == "ModelInputProperties"
    )
    entry_msg = next(nt for nt in props_msg.nested_type if nt.name == "ValuesEntry")
    val_field = next(f for f in entry_msg.field if f.name == "value")
    val_field.type = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    val_field.type_name = ""
    assert gen.render_disagg_surface_json(fds_map) != baseline

    # Positive control 5: adding a nested enum or service in disagg.proto triggers drift.
    fds_nested = _clone_fds()
    kh_n = next(
        m for m in fds_nested["engine/v1/disagg.proto"].message_type if m.name == "KvHandoff"
    )
    ne = kh_n.enum_type.add(name="SyntheticNestedEnum")
    ne.value.add(name="SYNTHETIC_NESTED_ENUM_UNSPECIFIED", number=0)
    assert gen.render_disagg_surface_json(fds_nested) != baseline

    fds_svc = _clone_fds()
    svc = fds_svc["engine/v1/disagg.proto"].service.add(name="SyntheticDisaggService")
    svc.method.add(
        name="Ping",
        input_type=".trtllm.engine.v1.HandoffKey",
        output_type=".trtllm.engine.v1.HandoffKey",
    )
    assert gen.render_disagg_surface_json(fds_svc) != baseline

    # Positive control 6: mutating disagg ErrorCode value triggers drift.
    fds_err = _clone_fds()
    err_enum = next(e for e in fds_err["engine/v1/common.proto"].enum_type if e.name == "ErrorCode")
    ho_invalid = next(v for v in err_enum.value if v.name == "ERROR_CODE_HANDOFF_INVALID")
    ho_invalid.number = 149
    assert gen.render_disagg_surface_json(fds_err) != baseline

    # Positive control 7: renumbering Request.prompt_embeds, PromptEmbedsInput.positions,
    # or ModelCapabilities.prompt_embeds triggers disagg surface drift.
    for proto_file, msg_name, field_name in (
        ("engine/v1/request.proto", "Request", "prompt_embeds"),
        ("engine/v1/request.proto", "PromptEmbedsInput", "positions"),
        ("engine/v1/capabilities.proto", "ModelCapabilities", "prompt_embeds"),
    ):
        fds_pe = _clone_fds()
        msg_pe = next(m for m in fds_pe[proto_file].message_type if m.name == msg_name)
        fld_pe = next(f for f in msg_pe.field if f.name == field_name)
        fld_pe.number = 84
        assert gen.render_disagg_surface_json(fds_pe) != baseline

    # Negative control: adding non-disagg fields to Request, ModelCapabilities, and RequestTiming
    # leaves the disagg surface golden completely untouched.
    fds_non = _clone_fds()
    _add_optional_field(
        fds_non,
        "engine/v1/request.proto",
        "Request",
        "synthetic_general_option",
        88,
        descriptor_pb2.FieldDescriptorProto.TYPE_BOOL,
    )
    _add_optional_field(
        fds_non,
        "engine/v1/capabilities.proto",
        "ModelCapabilities",
        "synthetic_general_model_flag",
        88,
        descriptor_pb2.FieldDescriptorProto.TYPE_BOOL,
    )
    _add_optional_field(
        fds_non,
        "engine/v1/output.proto",
        "RequestTiming",
        "synthetic_non_disagg_timing_us",
        15,
        descriptor_pb2.FieldDescriptorProto.TYPE_UINT64,
    )
    assert gen.render_disagg_surface_json(fds_non) == baseline


def test_disagg_surface_cli_flags_and_conflict_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gen = _load_contract_generator()
    live_fds = _live_file_descriptor_protos()
    monkeypatch.setattr(gen, "_compile_file_descriptor_protos", lambda *a, **kw: live_fds)

    # Conflicting check + update flag combinations fail closed with exit code 2.
    assert gen.main(["--check-disagg-surface", "--update-disagg-surface"]) == 2
    assert gen.main(["--check", "--update-disagg-surface"]) == 2
    assert gen.main(["--check-disagg-surface", "--update-manifest"]) == 2

    # Combined --check --check-disagg-surface verifies both manifest and golden without short-circuit.
    assert gen.main(["--check", "--check-disagg-surface"]) == 0
    with monkeypatch.context() as mp:
        mp.setattr(gen, "diff_disagg_surface_golden", lambda *a, **kw: "synthetic drift")
        assert gen.main(["--check", "--check-disagg-surface"]) == 1

    # Isolated proto_root exercises --update-disagg-surface and --check-disagg-surface drift detection.
    proto_dir = tmp_path / "engine" / "v1"
    proto_dir.mkdir(parents=True)
    golden = proto_dir / "disagg_surface_golden.json"
    assert gen.main(["--proto-root", str(tmp_path), "--check-disagg-surface"]) == 1
    assert gen.main(["--proto-root", str(tmp_path), "--update-disagg-surface"]) == 0
    assert golden.is_file()
    assert gen.main(["--proto-root", str(tmp_path), "--check-disagg-surface"]) == 0
    golden.write_text("{}\n", encoding="utf-8")
    assert gen.main(["--proto-root", str(tmp_path), "--check-disagg-surface"]) == 1
