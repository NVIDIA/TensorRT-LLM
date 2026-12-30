# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for trtllm.engine.v1 v1.5 disaggregated client & proxy features."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from test_common.engine_client import make_stub_proxy as _make_stub_proxy

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.executor import GenerationRequest, GenerationResult
from tensorrt_llm.executor.zmq_wire import tensor_handles
from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
from tensorrt_llm.inputs.prompt_embeds import (
    build_prompt_embeds,
    plain_cache_salt,
    prompt_embeds_cache_salt,
)
from tensorrt_llm.llmapi.engine_client.grpc import capabilities as cap_m
from tensorrt_llm.llmapi.engine_client.grpc import control as ctrl_m
from tensorrt_llm.llmapi.engine_client.grpc import frame_decoder as fd_m
from tensorrt_llm.llmapi.engine_client.grpc import handoff as ho_m
from tensorrt_llm.llmapi.engine_client.grpc import request_mapper as rm_m
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineProtocolError,
    EngineStartupError,
    EngineValidationError,
    make_logprob,
)
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only

_C = pb.common_pb2
_CAP = pb.capabilities_pb2
_DA = pb.disagg_pb2
_OUT = pb.output_pb2
_REQ = pb.request_pb2
_KEY = b"v15-unit-test-hmac-key-32-bytes!"


def _v15_caps(
    *,
    phases: tuple[int, ...] = (
        _C.PHASE_AGGREGATED,
        _C.PHASE_CONTEXT_ONLY,
        _C.PHASE_GENERATION_ONLY,
        _C.PHASE_ENCODER_ONLY,
    ),
    styles: tuple[int, ...] = (
        _C.SCHEDULE_STYLE_CONTEXT_FIRST,
        _C.SCHEDULE_STYLE_GENERATION_FIRST,
    ),
    min_prompt_tail_tokens: int = 0,
    prompt_embeds: bool = True,
    prompt_embeds_handoff: bool = True,
    encoder_only: bool = True,
    encoder_handoff_consumer: bool = True,
    encoder_external_tensor_handles: bool = True,
    encoder_encoded_media_ref: bool = True,
    mrope_handoff: bool = True,
    multimodal_pd: bool = False,
    max_beam_width: int = 4,
    disagg_max_beam_width: int = 4,
    gen_first_first_token_logprobs: bool = True,
    extra_keys: tuple[str, ...] = ("disagg.vendor.route_hint", "disagg.vendor.priority_tier"),
    require_mac: bool = True,
) -> _CAP.Capabilities:
    caps = _CAP.Capabilities(
        model=_CAP.ModelCapabilities(
            vocab_size=1024,
            max_seq_len=256,
            max_num_tokens=256,
            chunked_prefill=True,
            prompt_embeds=prompt_embeds,
        ),
        sampling=_CAP.SamplingCapabilities(
            max_num_sequences=4,
            temperature=_CAP.FloatParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=2.0
            ),
            repetition_penalty=_CAP.FloatParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0.1, max_value=2.0
            ),
            presence_penalty=_CAP.FloatParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=-2.0, max_value=2.0
            ),
            frequency_penalty=_CAP.FloatParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=-2.0, max_value=2.0
            ),
            no_repeat_ngram_size=_CAP.Uint32ParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0, max_value=16
            ),
            prompt_ignore_length=_CAP.Uint32ParamDomain(
                kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0, max_value=128
            ),
        ),
        stop=_CAP.StopCapabilities(bad_sequences=True),
        logprobs=_CAP.LogprobsCapabilities(
            max_top_k=5,
            prompt=_CAP.PromptLogprobsCapability(supported=True, max_top_k=5),
            modes=[_REQ.LOGPROBS_MODE_RAW],
        ),
        kv=_CAP.KvCapabilities(cache_salt=True),
    )
    if max_beam_width > 1:
        caps.beam.CopyFrom(
            _CAP.BeamCapabilities(
                max_beam_width=max_beam_width,
                width_array=True,
                length_penalty=_CAP.FloatParamDomain(
                    kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=4.0
                ),
                early_stopping=_CAP.Int32ParamDomain(
                    kind=_CAP.PARAM_DOMAIN_KIND_VALUES, values=[0, 1, 2]
                ),
                diversity_rate=_CAP.FloatParamDomain(
                    kind=_CAP.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=2.0
                ),
            )
        )
    d = caps.disagg
    d.phases.extend(phases)
    d.schedule_styles.extend(styles)
    d.transfer_backend = "nixl"
    d.instance_id = "ctx-v15-01"
    d.ctx_forces_single_token = True
    d.max_num_sequences = 1
    d.max_beam_width = disagg_max_beam_width
    d.gen_first_first_token_logprobs = gen_first_first_token_logprobs
    d.min_prompt_tail_tokens = min_prompt_tail_tokens
    d.prompt_embeds_handoff = prompt_embeds_handoff
    d.encoder_only = encoder_only
    d.encoder_handoff_consumer = encoder_handoff_consumer
    d.encoder_external_tensor_handles = encoder_external_tensor_handles
    d.encoder_encoded_media_ref = encoder_encoded_media_ref
    d.mrope_handoff = mrope_handoff
    d.multimodal_pd = multimodal_pd
    d.integrity.scheme = (
        _CAP.INTEGRITY_SCHEME_HMAC_SHA256 if require_mac else _CAP.INTEGRITY_SCHEME_NONE
    )
    if require_mac:
        d.integrity.key_ids.append("k-v15")
    if extra_keys:
        by_ns: dict[str, list[tuple[str, int]]] = {}
        for fq_key in extra_keys:
            ns, _, leaf = fq_key.rpartition(".")
            kind = (
                _C.TYPED_VALUE_KIND_I64 if leaf == "priority_tier" else _C.TYPED_VALUE_KIND_STRING
            )
            by_ns.setdefault(ns, []).append((leaf, kind))
        first_ns = next(iter(by_ns))
        d.extra.ext_namespace = first_ns
        for leaf, _ in by_ns[first_ns]:
            d.extra.entries.add(key=leaf, value=_C.TypedValue(bool_value=True))
        for ns, key_specs in by_ns.items():
            ns_msg = caps.ext.namespaces.add(ext_namespace=ns)
            for leaf, kind in key_specs:
                ns_msg.keys.add(key=leaf, kind=kind)
    return caps


def _signed_kv(
    *,
    req_id: int = 701,
    style: int = _C.SCHEDULE_STYLE_CONTEXT_FIRST,
    mac: bool = True,
    remote_tail_start: int | None = None,
    request_digest: bytes = b"",
    extra: _C.TypedExtension | None = None,
) -> tuple[_DA.SignedHandoff, _DA.KvHandoff]:
    kv = _DA.KvHandoff(
        disagg_request_id=req_id,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=style,
        ctx_endpoint="10.0.0.9:9001",
    )
    if remote_tail_start is not None:
        kv.remote_tail_start = remote_tail_start
    if request_digest:
        kv.request_digest = request_digest
        kv.digest_version = 1
    if extra is not None:
        kv.extra.CopyFrom(extra)
    if style == _C.SCHEDULE_STYLE_GENERATION_FIRST:
        ticket = _DA.RendezvousTicket(
            ctx_instance_id="ctx-v15-01",
            transfer_backend="nixl",
            endpoint="10.0.0.9:9001",
        )
        if mac:
            ticket.key_id = "k-v15"
            ticket.mac = b"\xab" * 32
        kv.rendezvous_ticket.CopyFrom(ticket)
        return _DA.SignedHandoff(handoff_bytes=kv.SerializeToString()), kv
    if mac:
        return wire_codec.sign_handoff(kv, key=_KEY, key_id="k-v15"), kv
    return _DA.SignedHandoff(handoff_bytes=kv.SerializeToString()), kv


def _gen_dp(
    signed: _DA.SignedHandoff,
    *,
    req_id: int = 701,
    style: DisaggScheduleStyle = DisaggScheduleStyle.CONTEXT_FIRST,
    prompt_embeds: object | None = None,
) -> DisaggregatedParams:
    return DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=req_id,
        schedule_style=style,
        opaque_state=ho_m.wrap_signed_handoff_as_opaque_state(signed.SerializeToString()),
        prompt_embeds=prompt_embeds,
    )


def test_disagg_extra_control_fail_closed_and_observation_passthrough() -> None:
    # Deterministic encoding preserves raw-byte SignedHandoff.mac regardless of dict insertion order.
    ext_a = ho_m.encode_disagg_extra("disagg.vendor", {"priority_tier": 2, "route_hint": "rack-a"})
    ext_b = ho_m.encode_disagg_extra("disagg.vendor", {"route_hint": "rack-a", "priority_tier": 2})
    assert ext_a.SerializeToString() == ext_b.SerializeToString()
    ns, decoded = ho_m.decode_disagg_extra(ext_a)
    assert ns == "disagg.vendor" and decoded == {"priority_tier": 2, "route_hint": "rack-a"}

    # Non-disagg namespace rejected on encode.
    with pytest.raises(EngineValidationError) as bad_ns:
        ho_m.encode_disagg_extra("ext.vendor", {"k": 1})
    assert bad_ns.value.field == "disagg.extra"

    # Control direction: registered keys pass, unknown keys fail closed.
    cache = cap_m.CapabilityCache(_v15_caps())
    mapper = rm_m.RequestMapper(cache)
    sp = SamplingParams(end_id=2, max_tokens=8)
    dp_ctx = DisaggregatedParams(request_type="context_only", disagg_request_id=11)
    mapped = mapper.prepare_request(
        handle=1,
        prompt_token_ids=[10, 11, 12],
        sampling_params=sp,
        disaggregated_params=dp_ctx,
        disagg_extra=("disagg.vendor", {"route_hint": "rack-a"}),
    )
    assert mapped.request.disagg.HasField("extra")
    assert mapped.request.disagg.extra.ext_namespace == "disagg.vendor"

    with pytest.raises(EngineValidationError) as unk_ctl:
        mapper.prepare_request(
            handle=2,
            prompt_token_ids=[10, 11, 12],
            sampling_params=sp,
            disaggregated_params=dp_ctx,
            disagg_extra=("disagg.vendor", {"unknown_flag": True}),
        )
    assert unk_ctl.value.code == _C.ERROR_CODE_UNSUPPORTED

    # KvHandoff.extra unknown key also fails closed on generation_only.
    unk_kv_extra = ho_m.encode_disagg_extra("disagg.vendor", {"unregistered": 99})
    signed_unk, _ = _signed_kv(extra=unk_kv_extra)
    with pytest.raises(EngineValidationError) as unk_kv:
        mapper.prepare_request(
            handle=3,
            prompt_token_ids=[10, 11, 12],
            sampling_params=sp,
            disaggregated_params=_gen_dp(signed_unk),
        )
    assert unk_kv.value.code == _C.ERROR_CODE_UNSUPPORTED

    # Observation direction: DisaggLoadInfo.extra & DisServingRequestStats.extra pass through unknown keys.
    obs_ext = ho_m.encode_disagg_extra("disagg.obs", {"queue_depth": 7, "tags": ["a", "b"]})
    load = pb.control_pb2.LoadInfo(
        running_requests=2,
        queued_requests=1,
        disagg=pb.control_pb2.DisaggLoadInfo(accepted_context_only=5, extra=obs_ext),
    )
    snap = ctrl_m.parse_disagg_load_info(load)
    assert snap is not None and snap.accepted_context_only == 5
    assert hash(snap) == hash(ctrl_m.parse_disagg_load_info(load))
    load_dict = ctrl_m.load_info_proto_to_iteration_stat(load)
    assert load_dict["disaggLoadStats"]["extra"] == {
        "disagg.obs.queue_depth": 7,
        "disagg.obs.tags": ["a", "b"],
    }

    # Malformed duplicate observation keys are safely ignored rather than failing metrics polling.
    dup_ext = _C.TypedExtension(ext_namespace="disagg.obs")
    dup_ext.entries.add(key="k", value=_C.TypedValue(i64_value=1))
    dup_ext.entries.add(key="k", value=_C.TypedValue(i64_value=2))
    load_dup = pb.control_pb2.LoadInfo(
        disagg=pb.control_pb2.DisaggLoadInfo(accepted_context_only=3, extra=dup_ext)
    )
    snap_dup = ctrl_m.parse_disagg_load_info(load_dup)
    assert snap_dup == ctrl_m.DisaggLoadSnapshot(accepted_context_only=3)
    assert "extra" not in ctrl_m.load_info_proto_to_iteration_stat(load_dup)["disaggLoadStats"]

    stat = pb.stats_pb2.IterationStats(iter=1)
    rs = stat.request_stats.add(engine_request_id=9)
    rs.dis_serving.kv_transfer_ms = 1.5
    rs.dis_serving.kv_size_bytes = 4096
    rs.dis_serving.extra.CopyFrom(obs_ext)
    native_stat = ctrl_m.iteration_stats_proto_to_native(stat)
    dis_stats = native_stat["requestStats"][0]["disServingStats"]
    assert dis_stats["extra"] == {
        "namespace": "disagg.obs",
        "entries": {"queue_depth": 7, "tags": ["a", "b"]},
    }


def test_prompt_tail_auto_trimming_and_mutual_exclusions() -> None:
    prompt = list(range(10, 20))  # 10 tokens
    signed_ok, _ = _signed_kv(req_id=701)
    dp_ok = _gen_dp(signed_ok, req_id=701)
    sp_plain = SamplingParams(end_id=2, max_tokens=8)

    # Engine with min_prompt_tail_tokens=4 auto-trims long CONTEXT_FIRST prompts to last 4 tokens.
    cache_tail = cap_m.CapabilityCache(_v15_caps(min_prompt_tail_tokens=4))
    mapper_tail = rm_m.RequestMapper(cache_tail)
    mapped = mapper_tail.prepare_request(
        handle=1,
        prompt_token_ids=prompt,
        sampling_params=sp_plain,
        disaggregated_params=dp_ok,
    )
    assert list(mapped.request.prompt_tokens) == [16, 17, 18, 19]
    assert mapped.request.disagg.prompt_tail_omitted_tokens == 6

    # Auto-fallback to full prompt when any exclusion is active.
    signed_gf, _ = _signed_kv(req_id=702, style=_C.SCHEDULE_STYLE_GENERATION_FIRST)
    signed_rt, _ = _signed_kv(req_id=703, remote_tail_start=5)
    signed_dg, _ = _signed_kv(req_id=704, request_digest=b"\x01" * 32)
    exclusions = [
        (
            "gen_first",
            _gen_dp(signed_gf, req_id=702, style=DisaggScheduleStyle.GENERATION_FIRST),
            sp_plain,
        ),
        ("remote_tail", _gen_dp(signed_rt, req_id=703), sp_plain),
        ("request_digest", _gen_dp(signed_dg, req_id=704), sp_plain),
        ("rep_penalty", dp_ok, SamplingParams(end_id=2, max_tokens=8, repetition_penalty=1.2)),
        ("pres_penalty", dp_ok, SamplingParams(end_id=2, max_tokens=8, presence_penalty=0.5)),
        ("freq_penalty", dp_ok, SamplingParams(end_id=2, max_tokens=8, frequency_penalty=0.3)),
        ("no_repeat", dp_ok, SamplingParams(end_id=2, max_tokens=8, no_repeat_ngram_size=3)),
        ("prompt_ignore", dp_ok, SamplingParams(end_id=2, max_tokens=8, prompt_ignore_length=2)),
        (
            "beam",
            dp_ok,
            SamplingParams(end_id=2, max_tokens=8, use_beam_search=True, best_of=2, n=2),
        ),
        ("prompt_lp", dp_ok, SamplingParams(end_id=2, max_tokens=8, prompt_logprobs=1)),
        ("bad_words", dp_ok, SamplingParams(end_id=2, max_tokens=8, bad_token_ids=[3, 4])),
    ]
    for label, dp_case, sp_case in exclusions:
        res = mapper_tail.prepare_request(
            handle=10,
            prompt_token_ids=prompt,
            sampling_params=sp_case,
            disaggregated_params=dp_case,
        )
        assert list(res.request.prompt_tokens) == prompt, f"{label} should fall back to full prompt"
        assert res.request.disagg.prompt_tail_omitted_tokens == 0, label

    # Explicit prompt_tail_tokens rejected when engine sets min_prompt_tail_tokens=0 or tail < min.
    cache_no_tail = cap_m.CapabilityCache(_v15_caps(min_prompt_tail_tokens=0))
    mapper_no_tail = rm_m.RequestMapper(cache_no_tail)
    with pytest.raises(EngineValidationError) as no_tail_exc:
        mapper_no_tail.prepare_request(
            handle=20,
            prompt_token_ids=prompt,
            sampling_params=sp_plain,
            disaggregated_params=dp_ok,
            prompt_tail_tokens=4,
        )
    assert no_tail_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    assert no_tail_exc.value.field == "disagg.prompt_tail_omitted_tokens"

    with pytest.raises(EngineValidationError) as too_short_exc:
        mapper_tail.prepare_request(
            handle=21,
            prompt_token_ids=prompt,
            sampling_params=sp_plain,
            disaggregated_params=dp_ok,
            prompt_tail_tokens=2,
        )
    assert too_short_exc.value.field == "disagg.prompt_tail_omitted_tokens"


def _nixl_handle(
    *, shape: tuple[int, ...] = (4, 16), dtype: str = "torch.float16"
) -> dict[str, object]:
    elem_bytes = 2 if dtype in ("torch.float16", "torch.bfloat16") else 8
    size = 1
    for dim in shape:
        size *= dim
    return {
        "transport": "nixl",
        "dtype": dtype,
        "shape": list(shape),
        "strides": [shape[1], 1] if len(shape) == 2 else [1],
        "byte_size": size * elem_bytes,
        "agent_name": "enc-agent-0",
        "endpoint": "10.0.0.2:7000",
        "xfer_descriptor": b"nixl-xfer-desc",
        "lease_id": "lease-001",
    }


def test_encoder_disagg_dual_track_and_mrope_handoff() -> None:
    # validate_server_role accepts encoder / encoder_only iff PHASE_ENCODER_ONLY + disagg.encoder_only.
    caps_enc = _v15_caps()
    cap_m.validate_server_role(caps_enc, "encoder")
    cap_m.validate_server_role(caps_enc, "encoder_only")
    caps_no_enc = _v15_caps(encoder_only=False)
    with pytest.raises(EngineStartupError):
        cap_m.validate_server_role(caps_no_enc, "encoder")

    cache = cap_m.CapabilityCache(caps_enc)
    mapper = rm_m.RequestMapper(cache)
    sp = SamplingParams(end_id=2, max_tokens=4)

    # PHASE_ENCODER_ONLY request mapping & capability check (explicit phase + encoder-role mapper).
    mapped_enc = mapper.prepare_request(
        handle=1,
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        phase=_C.PHASE_ENCODER_ONLY,
        disaggregated_params=DisaggregatedParams(disagg_request_id=91),
    )
    assert mapped_enc.phase == int(_C.PHASE_ENCODER_ONLY)
    assert mapped_enc.request.disagg.request_id == 91
    enc_role_mapper = rm_m.RequestMapper(cache, default_phase=int(_C.PHASE_ENCODER_ONLY))
    mapped_enc_role = enc_role_mapper.prepare_request(
        handle=1, prompt_token_ids=[1, 2, 3], sampling_params=sp
    )
    assert mapped_enc_role.phase == int(_C.PHASE_ENCODER_ONLY)
    with pytest.raises(EngineValidationError) as no_enc_exc:
        rm_m.RequestMapper(cap_m.CapabilityCache(caps_no_enc)).prepare_request(
            handle=2,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            phase=_C.PHASE_ENCODER_ONLY,
        )
    assert no_enc_exc.value.code == _C.ERROR_CODE_PHASE_NOT_SUPPORTED

    # Track 1 (ExternalTensorHandle + mRoPE handles + hashes + layout) + Track 2 (EncodedMediaRef).
    emb_h = _nixl_handle(shape=(4, 16), dtype="torch.float16")
    mrope_ids_h = _nixl_handle(shape=(3, 8), dtype="torch.int64")
    mrope_del_h = _nixl_handle(shape=(1, 1), dtype="torch.int64")
    layout = MultimodalInputLayout(
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        multimodal_positions=[2],
        multimodal_lengths=[4],
        multimodal_embedding_lengths=[4],
    )
    mm_hashes = [[1, -2, 3, -4, 5, -6, 7, -8]]
    dp_ep = DisaggregatedParams(
        request_type="context_only",
        disagg_request_id=92,
        multimodal_embedding_handles=[emb_h],
        multimodal_hashes=mm_hashes,
        multimodal_input_layout=layout,
        mrope_position_ids_handle=mrope_ids_h,
        mrope_position_deltas_handle=mrope_del_h,
    )
    signed_enc = ho_m.encode_signed_encoder_handoff(
        dp_ep,
        encoded_media_refs=[b"opaque-vision-ref-1"],
        signing_key=_KEY,
        signing_key_id="k-v15",
    )
    assert signed_enc is not None and len(signed_enc.mac) == 32 and signed_enc.key_id == "k-v15"

    # Under HMAC_SHA256 (require_mac=True), an unsigned encoder handoff fails closed,
    # while forwarding a signed SignedEncoderHandoff succeeds on both CONTEXT_ONLY (E -> P)
    # and PHASE_AGGREGATED (E -> PD, orthogonal to KV-only Request.disagg).
    with pytest.raises(EngineValidationError) as unsigned_exc:
        mapper.prepare_request(
            handle=3,
            prompt_token_ids=[1, 2, 3, 4, 5, 6],
            sampling_params=sp,
            disaggregated_params=dp_ep,
            encoded_media_refs=[b"opaque-vision-ref-1"],
        )
    assert unsigned_exc.value.code == _C.ERROR_CODE_HANDOFF_INVALID
    assert unsigned_exc.value.field == "encoder_handoff"

    mapped_ep = mapper.prepare_request(
        handle=3,
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        sampling_params=sp,
        disaggregated_params=DisaggregatedParams(request_type="context_only", disagg_request_id=92),
        signed_encoder_handoff=signed_enc,
    )
    assert mapped_ep.request.HasField("encoder_handoff")
    assert mapped_ep.request.encoder_handoff == signed_enc

    # E -> aggregated PD consumer (PHASE_AGGREGATED with top-level Request.encoder_handoff,
    # Request.disagg remains unset!).
    mapped_agg_ep = mapper.prepare_request(
        handle=4,
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        disaggregated_params=DisaggregatedParams(request_type="context_and_generation"),
        signed_encoder_handoff=signed_enc,
    )
    assert mapped_agg_ep.phase == int(_C.PHASE_AGGREGATED)
    assert not mapped_agg_ep.request.HasField("disagg")
    assert mapped_agg_ep.request.HasField("encoder_handoff")
    assert mapped_agg_ep.request.encoder_handoff == signed_enc

    # INTEGRITY_SCHEME_NONE allows unsigned freshly encoded top-level Request.encoder_handoff.
    mapper_none = rm_m.RequestMapper(cap_m.CapabilityCache(_v15_caps(require_mac=False)))
    mapped_ep_none = mapper_none.prepare_request(
        handle=40,
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        sampling_params=sp,
        disaggregated_params=dp_ep,
        encoded_media_refs=[b"opaque-vision-ref-1"],
    )
    assert mapped_ep_none.request.HasField("encoder_handoff")
    assert mapped_ep_none.request.encoder_handoff.mac == b""

    # Request.encoder_handoff forbidden on PHASE_ENCODER_ONLY and PHASE_GENERATION_ONLY.
    with pytest.raises(EngineValidationError) as enc_phase_exc:
        mapper.prepare_request(
            handle=41,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            phase=_C.PHASE_ENCODER_ONLY,
            signed_encoder_handoff=signed_enc,
        )
    assert enc_phase_exc.value.code == _C.ERROR_CODE_INVALID_ARGUMENT
    assert enc_phase_exc.value.field == "encoder_handoff"

    # Capability gates reject Track 1 / Track 2 when disabled.
    cache_no_t1 = cap_m.CapabilityCache(_v15_caps(encoder_external_tensor_handles=False))
    with pytest.raises(EngineValidationError) as t1_exc:
        rm_m.RequestMapper(cache_no_t1).prepare_request(
            handle=5,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            disaggregated_params=DisaggregatedParams(request_type="context_only"),
            signed_encoder_handoff=signed_enc,
        )
    assert t1_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    cache_no_t2 = cap_m.CapabilityCache(
        _v15_caps(encoder_encoded_media_ref=False, require_mac=False)
    )
    with pytest.raises(EngineValidationError) as t2_exc:
        rm_m.RequestMapper(cache_no_t2).prepare_request(
            handle=6,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            disaggregated_params=DisaggregatedParams(request_type="context_only"),
            encoded_media_refs=[b"opaque-vision-ref-2"],
        )
    assert t2_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # FrameDecoder + decode_encoder_response + verbatim SignedEncoderHandoff forwarding.
    assert fd_m.finish_reason_to_str(_C.FINISH_REASON_ENCODER_DONE) == "stop"
    enc_extra = _OUT.RowExtra(encoder_handoff=signed_enc)
    enc_row = wire_codec.FrameRow(
        handle=1,
        tokens=[],
        finish=_C.FINISH_REASON_ENCODER_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=enc_extra,
    )
    frame_msg = wire_codec.encode_frame([enc_row], frame_seq=1)
    decoded_rows = fd_m.FrameDecoder().decode(frame_msg)
    assert len(decoded_rows) == 1 and decoded_rows[0].encoder_handoff == signed_enc

    enc_rsp = ho_m.decode_encoder_response(_C.FINISH_REASON_ENCODER_DONE, row_extra=enc_extra)
    assert enc_rsp.disaggregated_params.request_type is None
    assert enc_rsp.disaggregated_params.multimodal_hashes == mm_hashes
    assert enc_rsp.disaggregated_params.multimodal_input_layout == layout
    assert enc_rsp.disaggregated_params.multimodal_embedding_handles == [emb_h]
    assert enc_rsp.disaggregated_params.mrope_position_ids_handle == mrope_ids_h
    assert enc_rsp.disaggregated_params.mrope_position_deltas_handle == mrope_del_h
    assert enc_rsp.encoded_media_refs == (b"opaque-vision-ref-1",)
    assert enc_rsp.signed_encoder_handoff == signed_enc
    enc_ho = enc_rsp.encoder_handoff
    assert enc_ho is not None

    # Legacy v1.3 RowExtra.mm_embedding_handles fallback on ENCODER_DONE.
    legacy_extra = _OUT.RowExtra(mm_embedding_handles=[enc_ho.embedding_handles[0]])
    legacy_rsp = ho_m.decode_encoder_response(_C.FINISH_REASON_ENCODER_DONE, row_extra=legacy_extra)
    assert legacy_rsp.disaggregated_params.multimodal_embedding_handles == [emb_h]
    assert legacy_rsp.signed_encoder_handoff is not None

    # Inline MultimodalHandoff mRoPE tensors roundtrip via decode_context_response.
    mrope_ids_arr = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=np.int64)
    mrope_del_arr = np.array([[1]], dtype=np.int64)
    kv_mrope = _DA.KvHandoff(
        disagg_request_id=95,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[42],
        multimodal=_DA.MultimodalHandoff(
            positions=[2],
            lengths=[4],
            mrope_position_ids=wire_codec.tensor_to_inline_tensor(mrope_ids_arr),
            mrope_position_deltas=wire_codec.tensor_to_inline_tensor(mrope_del_arr),
        ),
        encoder=enc_ho,
    )
    signed_mrope = wire_codec.sign_handoff(kv_mrope, key=_KEY, key_id="k-v15")
    ctx_res = ho_m.decode_context_response(
        _C.FINISH_REASON_CONTEXT_DONE,
        row_extra=_OUT.RowExtra(handoff=signed_mrope),
        prefer_torch=False,
        peer_protocol_minor=5,
    )
    assert np.array_equal(ctx_res.mrope_position_ids, mrope_ids_arr)
    assert np.array_equal(ctx_res.mrope_position_deltas, mrope_del_arr)
    assert ctx_res.encoded_media_refs == (b"opaque-vision-ref-1",)
    assert ctx_res.disaggregated_params.multimodal_positions == [2]
    assert ctx_res.disaggregated_params.multimodal_lengths == [4]

    # Capability gate rejects inline mRoPE KvHandoff when mrope_handoff=False and multimodal_pd=False.
    cache_no_mrope = cap_m.CapabilityCache(_v15_caps(mrope_handoff=False, multimodal_pd=False))
    with pytest.raises(EngineValidationError) as mrope_exc:
        rm_m.RequestMapper(cache_no_mrope).prepare_request(
            handle=7,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            disaggregated_params=_gen_dp(signed_mrope, req_id=95),
        )
    assert mrope_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG


def test_prompt_embeds_general_and_disagg_identity_handoff() -> None:
    embeds = torch.randn(3, 8, dtype=torch.float16)
    prompt_ids, pe = build_prompt_embeds([10, 11, 12, 13], embeds, [True, False, True, True])
    sp = SamplingParams(end_id=2, max_tokens=4)

    cache = cap_m.CapabilityCache(_v15_caps(min_prompt_tail_tokens=2))
    mapper = rm_m.RequestMapper(cache)

    # Aggregated request populates Request.prompt_embeds and derives cache_salt.
    agg = mapper.prepare_request(
        handle=1,
        prompt_token_ids=prompt_ids,
        sampling_params=sp,
        prompt_embeds=pe,
        cache_salt="user-salt",
    )
    assert agg.request.HasField("prompt_embeds")
    assert agg.request.prompt_embeds.hidden_size == 8
    assert agg.request.prompt_embeds.digest == pe.digest
    assert list(agg.request.prompt_embeds.positions) == [0, 2, 3]
    assert agg.request.kv.cache_salt == prompt_embeds_cache_salt("user-salt", pe.digest)

    # Plain request whose user cache_salt starts with the derived namespace is escaped.
    plain = mapper.prepare_request(
        handle=2,
        prompt_token_ids=prompt_ids,
        sampling_params=sp,
        cache_salt="prompt_embeds.v1:forged",
    )
    assert plain.request.kv.cache_salt == plain_cache_salt("prompt_embeds.v1:forged")
    assert plain.request.kv.cache_salt != "prompt_embeds.v1:forged"

    # Context-only request requires both model.prompt_embeds and disagg.prompt_embeds_handoff.
    dp_ctx = DisaggregatedParams(request_type="context_only", disagg_request_id=801)
    ctx_req = mapper.prepare_request(
        handle=3,
        prompt_token_ids=prompt_ids,
        sampling_params=sp,
        disaggregated_params=dp_ctx,
        prompt_embeds=pe,
    )
    assert ctx_req.request.HasField("prompt_embeds")

    cache_no_pe = cap_m.CapabilityCache(_v15_caps(prompt_embeds=False))
    with pytest.raises(EngineValidationError) as no_pe_exc:
        rm_m.RequestMapper(cache_no_pe).prepare_request(
            handle=4, prompt_token_ids=prompt_ids, sampling_params=sp, prompt_embeds=pe
        )
    assert no_pe_exc.value.code == _C.ERROR_CODE_UNSUPPORTED

    cache_no_dpe = cap_m.CapabilityCache(_v15_caps(prompt_embeds_handoff=False))
    with pytest.raises(EngineValidationError) as no_dpe_exc:
        rm_m.RequestMapper(cache_no_dpe).prepare_request(
            handle=5,
            prompt_token_ids=prompt_ids,
            sampling_params=sp,
            disaggregated_params=dp_ctx,
            prompt_embeds=pe,
        )
    assert no_dpe_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # Identity-only PromptEmbeds is rejected on aggregated/context_only, accepted on generation_only.
    pe_ident = pe.identity_only()
    with pytest.raises(EngineValidationError) as id_only_exc:
        mapper.prepare_request(
            handle=6, prompt_token_ids=prompt_ids, sampling_params=sp, prompt_embeds=pe_ident
        )
    assert id_only_exc.value.field == "prompt_embeds"

    kv_pe = _DA.KvHandoff(
        disagg_request_id=801,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[99],
        prompt_embeds_identity=_DA.PromptEmbedsIdentity(
            positions=[0, 2, 3],
            hidden_size=8,
            dtype=_C.DTYPE_F16,
            row_digests=pe.row_digests,
            digest=pe.digest,
            identity_version=1,
        ),
    )
    signed_pe = wire_codec.sign_handoff(kv_pe, key=_KEY, key_id="k-v15")
    decoded_ctx = ho_m.decode_context_response(
        _C.FINISH_REASON_CONTEXT_DONE,
        row_extra=_OUT.RowExtra(handoff=signed_pe),
        peer_protocol_minor=5,
    )
    decoded_pe = decoded_ctx.disaggregated_params.prompt_embeds
    assert decoded_pe is not None
    assert decoded_pe.embeds is None and decoded_pe.prefillable is False
    assert decoded_pe.digest == pe_ident.digest
    assert decoded_pe.row_digests == pe_ident.row_digests
    assert decoded_pe.hidden_size == pe_ident.hidden_size
    assert decoded_pe.dtype == pe_ident.dtype
    assert torch.equal(decoded_pe.positions, pe_ident.positions)

    gen_req = mapper.prepare_request(
        handle=7,
        prompt_token_ids=prompt_ids,
        sampling_params=sp,
        disaggregated_params=_gen_dp(signed_pe, req_id=801, prompt_embeds=pe_ident),
    )
    assert not gen_req.request.HasField("prompt_embeds")
    assert gen_req.request.kv.cache_salt == prompt_embeds_cache_salt(None, pe.digest)
    # Prompt-tail auto-trimming falls back to full prompt when prompt_embeds_identity is present.
    assert list(gen_req.request.prompt_tokens) == prompt_ids
    assert gen_req.request.disagg.prompt_tail_omitted_tokens == 0


def test_top_logprob_rank_presence_and_cross_minor_compatibility() -> None:
    # Encode mixed shapes: explicit rank=0, rank=None, non-contiguous rank=7/42, scalar float, empty dict.
    per_beam_input: list[object] = [
        {
            50: make_logprob(logprob=-0.1, rank=0),
            60: make_logprob(logprob=-0.9, rank=None),
            70: make_logprob(logprob=-2.5, rank=7),
        },
        [{80: make_logprob(logprob=-0.2, rank=1), 90: make_logprob(logprob=-3.0, rank=42)}],
        -0.75,
        {},
    ]
    encoded = ho_m.encode_first_token_logprobs(per_beam_input, first_gen_tokens=[50, 80, 100, 101])
    assert len(encoded) == 4
    assert encoded[0].topk[0].HasField("rank") and encoded[0].topk[0].rank == 0
    assert not encoded[0].topk[1].HasField("rank")
    assert encoded[0].topk[2].HasField("rank") and encoded[0].topk[2].rank == 7

    kv = _DA.KvHandoff(
        disagg_request_id=901,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[50, 80, 100, 101],
        first_gen_logprobs=encoded,
    )
    signed = wire_codec.sign_handoff(kv, key=_KEY, key_id="k-v15")

    # v1.5 peer: explicit proto3 presence distinguishes rank=None, rank=0, rank=7, rank=42.
    res_v15 = ho_m.decode_context_response(
        _C.FINISH_REASON_CONTEXT_DONE,
        row_extra=_OUT.RowExtra(handoff=signed),
        peer_protocol_minor=5,
    )
    lps_v15 = res_v15.disaggregated_params.first_gen_log_probs
    assert lps_v15 is not None and len(lps_v15) == 4
    beam0 = lps_v15[0]
    assert isinstance(beam0, dict)
    assert beam0[50].rank == 0 and beam0[60].rank is None and beam0[70].rank == 7
    beam1 = lps_v15[1]
    assert isinstance(beam1, dict) and beam1[80].rank == 1 and beam1[90].rank == 42
    assert lps_v15[2] == pytest.approx(-0.75)
    assert lps_v15[3] == {}

    # v1.4 / v1.1 peer: unset TopLogprob.rank falls back to legacy 1-based positional rank,
    # while explicit rank (if set) is still honored.
    for old_minor in (None, 1, 2, 4):
        res_old = ho_m.decode_context_response(
            _C.FINISH_REASON_CONTEXT_DONE,
            row_extra=_OUT.RowExtra(handoff=signed),
            peer_protocol_minor=old_minor,
        )
        old_beam0 = res_old.disaggregated_params.first_gen_log_probs[0]
        assert isinstance(old_beam0, dict)
        assert old_beam0[50].rank == 0
        assert old_beam0[60].rank == 2  # positional fallback (position=2)
        assert old_beam0[70].rank == 7


def test_disagg_beam_search_gating_and_proxy_v15_dispatch() -> None:
    cache = cap_m.CapabilityCache(_v15_caps(max_beam_width=4, disagg_max_beam_width=4))
    mapper = rm_m.RequestMapper(cache)
    sp_beam = SamplingParams(
        end_id=2,
        max_tokens=8,
        use_beam_search=True,
        best_of=4,
        n=2,
        beam_width_array=[2, 4],
        length_penalty=1.2,
        early_stopping=1,
        beam_search_diversity_rate=0.5,
    )
    # Aggregated and CONTEXT_ONLY / GENERATION_ONLY beam_width=4 succeed when advertised.
    agg_beam = mapper.prepare_request(handle=1, prompt_token_ids=[1, 2, 3], sampling_params=sp_beam)
    assert agg_beam.request.sampling.use_beam_search is True
    assert agg_beam.request.sampling.beam_width == 4
    assert agg_beam.request.sampling.num_return_beams == 2
    assert agg_beam.request.sampling.num_sequences == 1
    assert list(agg_beam.request.sampling.beam_width_array) == [2, 4]
    assert agg_beam.request.sampling.length_penalty == pytest.approx(1.2)
    assert agg_beam.request.sampling.early_stopping == 1
    assert agg_beam.request.sampling.beam_search_diversity_rate == pytest.approx(0.5)

    dp_ctx = DisaggregatedParams(request_type="context_only", disagg_request_id=950)
    ctx_beam = mapper.prepare_request(
        handle=2, prompt_token_ids=[1, 2, 3], sampling_params=sp_beam, disaggregated_params=dp_ctx
    )
    assert ctx_beam.request.sampling.beam_width == 4

    # GENERATION_FIRST beam > 1 requires disagg.gen_first_first_token_logprobs=True.
    dp_ctx_gf = dataclasses.replace(dp_ctx, schedule_style=DisaggScheduleStyle.GENERATION_FIRST)
    mapper.prepare_request(
        handle=3,
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp_beam,
        disaggregated_params=dp_ctx_gf,
    )
    cache_no_gf_lp = cap_m.CapabilityCache(
        _v15_caps(max_beam_width=4, disagg_max_beam_width=4, gen_first_first_token_logprobs=False)
    )
    with pytest.raises(EngineValidationError) as gf_beam_exc:
        rm_m.RequestMapper(cache_no_gf_lp).prepare_request(
            handle=4,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp_beam,
            disaggregated_params=dp_ctx_gf,
        )
    assert gf_beam_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # beam_width > disagg.max_beam_width rejected in disagg; n > 1 stays rejected in disagg.
    cache_disagg_beam2 = cap_m.CapabilityCache(_v15_caps(max_beam_width=4, disagg_max_beam_width=2))
    with pytest.raises(EngineValidationError) as db_exc:
        rm_m.RequestMapper(cache_disagg_beam2).prepare_request(
            handle=5,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp_beam,
            disaggregated_params=dp_ctx,
        )
    assert db_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    sp_n2 = SamplingParams(
        end_id=2, max_tokens=8, n=2, best_of=2, temperature=0.8, use_beam_search=False
    )
    with pytest.raises(EngineValidationError) as n2_exc:
        mapper.prepare_request(
            handle=6, prompt_token_ids=[1, 2, 3], sampling_params=sp_n2, disaggregated_params=dp_ctx
        )
    assert n2_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # Proxy-level checks: _validate_frame_row_bounds with beam_width_array and _decode_encoder_row.
    proxy = GenerationExecutorGrpcProxy.__new__(GenerationExecutorGrpcProxy)
    proxy._capabilities = cache
    proxy._session = SimpleNamespace(state=SimpleNamespace(version_minor=5))
    proxy._frag_states = {}
    beam_gen_res = SimpleNamespace(sampling_params=sp_beam)
    beam_row = wire_codec.FrameRow(
        handle=1,
        tokens=[5],
        finish=_C.FINISH_REASON_NOT_FINISHED,
        row_flags=0,
        seq=3,
        replace_from=0,
    )
    proxy._validate_frame_row_bounds(beam_row, beam_gen_res)

    emb_h = _nixl_handle()
    signed_enc = ho_m.encode_signed_encoder_handoff(
        DisaggregatedParams(
            multimodal_embedding_handles=[emb_h],
            multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8]],
        ),
        encoded_media_refs=[b"opaque-proxy-ref"],
        signing_key=_KEY,
        signing_key_id="k-v15",
    )
    assert signed_enc is not None
    enc_row = wire_codec.FrameRow(
        handle=10,
        tokens=[],
        finish=_C.FINISH_REASON_ENCODER_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=_OUT.RowExtra(encoder_handoff=signed_enc),
    )
    enc_gen_res = SimpleNamespace(signed_encoder_handoff=None, encoded_media_refs=None)
    row_errors: list[tuple[int, Exception]] = []
    enc_batch = proxy._decode_encoder_row(
        enc_row, frame_seq=1, row_errors=row_errors, gen_res=enc_gen_res
    )
    assert row_errors == [] and len(enc_batch) == 1
    enc_res = enc_batch[0].result
    assert enc_res is not None
    assert isinstance(enc_res.context_phase_params, DisaggregatedParams)
    assert enc_res.context_phase_params.request_type is None
    assert enc_res.context_phase_params.multimodal_embedding_handles == [emb_h]
    assert enc_res.context_phase_params.multimodal_hashes == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert enc_res.mm_embedding_handles is None  # avoids clobbering multimodal_hashes in result.py
    assert enc_gen_res.signed_encoder_handoff == signed_enc
    assert enc_gen_res.encoded_media_refs == (b"opaque-proxy-ref",)

    # Proxy _decode_context_row forwards negotiated minor=5 + mRoPE tensors + v1.4 prompt_embeds fallback.
    embeds = torch.randn(2, 8, dtype=torch.float16)
    _, pe = build_prompt_embeds([1, 2, 3], embeds, [True, False, True])
    mrope_ids_arr = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
    kv_ctx = _DA.KvHandoff(
        disagg_request_id=951,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[50],
        first_gen_logprobs=ho_m.encode_first_token_logprobs(
            [{50: make_logprob(logprob=-0.1, rank=0), 60: make_logprob(logprob=-1.0, rank=None)}],
            first_gen_tokens=[50],
        ),
        multimodal=_DA.MultimodalHandoff(
            mrope_position_ids=wire_codec.tensor_to_inline_tensor(mrope_ids_arr)
        ),
    )
    signed_ctx = wire_codec.sign_handoff(kv_ctx, key=_KEY, key_id="k-v15")
    ctx_row = wire_codec.FrameRow(
        handle=11,
        tokens=[],
        finish=_C.FINISH_REASON_CONTEXT_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=_OUT.RowExtra(handoff=signed_ctx),
    )
    ctx_gen_res = SimpleNamespace(
        sampling_params=SamplingParams(end_id=2, max_tokens=4),
        _generation_request=SimpleNamespace(prompt_embeds=pe),
    )
    ctx_errors: list[tuple[int, Exception]] = []
    ctx_batch = proxy._decode_context_row(
        ctx_row, frame_seq=2, gen_res=ctx_gen_res, row_errors=ctx_errors
    )
    assert ctx_errors == [] and len(ctx_batch) == 1
    ctx_step = ctx_batch[0].result
    assert ctx_step is not None
    ctx_pe = ctx_step.context_phase_params.prompt_embeds
    assert ctx_pe is not None
    assert ctx_pe.embeds is None and ctx_pe.digest == pe.digest
    assert torch.equal(ctx_pe.positions, pe.positions)
    assert ctx_step.context_phase_params.first_gen_log_probs[0][50].rank == 0
    assert ctx_step.context_phase_params.first_gen_log_probs[0][60].rank is None
    assert torch.equal(ctx_step.mrope_position_ids, torch.from_numpy(mrope_ids_arr))

    # Reject ENCODER_DONE for non-encoder request via _decode_encoder_row / decode_encoder_response.
    with pytest.raises(EngineProtocolError):
        ho_m.decode_encoder_response(_C.FINISH_REASON_CONTEXT_DONE, row_extra=enc_row.extra)


def _register_stub_request(
    stub: GenerationExecutorGrpcProxy,
    cid: int,
    sp: SamplingParams,
    *,
    phase: int | None = None,
    handoff_key: tuple[str, int] | None = None,
) -> GenerationResult:
    req = GenerationRequest(prompt_token_ids=[1, 2, 3], sampling_params=sp)
    req.set_id(cid)
    res = GenerationResult(req, executor=stub)
    stub._results[cid] = res
    stub._handle_to_client[cid] = cid
    stub._client_to_handle[cid] = cid
    stub._client_session_gen[cid] = stub._session_gen
    if phase is not None:
        stub._handoff_tracker().register(cid, phase, handoff_key, can_release_gen_key=False)
    return res


def test_prompt_tail_output_options_and_phase_validation() -> None:
    """Verify prompt-tail exclusions on OutputOptions/stop/encoder and phase validation."""
    sp = SamplingParams(end_id=2, max_tokens=8)
    prompt = list(range(10, 20))
    signed_ok, _ = _signed_kv(req_id=710)
    dp_ok = _gen_dp(signed_ok, req_id=710)
    caps_tail = _v15_caps(min_prompt_tail_tokens=4)
    caps_tail.outputs.context_logits = True
    caps_tail.metrics.perf = True
    caps_tail.stop.max_sequences = 8
    caps_tail.stop.max_sequence_len = 16
    mapper_tail = rm_m.RequestMapper(cap_m.CapabilityCache(caps_tail))

    mapped_lp = mapper_tail.prepare_request(
        handle=1,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(
            end_id=2, max_tokens=8, logprobs=1, return_perf_metrics=True
        ),
        disaggregated_params=dp_ok,
    )
    assert mapped_lp.request.HasField("output")
    assert list(mapped_lp.request.prompt_tokens) == [16, 17, 18, 19]
    assert mapped_lp.request.disagg.prompt_tail_omitted_tokens == 6

    req_ctx_logits = pb.request_pb2.Request()
    req_ctx_logits.CopyFrom(mapped_lp.request)
    req_ctx_logits.output.tensors.context_logits = True
    with pytest.raises(EngineValidationError) as ctx_logits_exc:
        cap_m.CapabilityCache(caps_tail).validate_request(req_ctx_logits)
    assert ctx_logits_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG
    assert cap_m.prompt_tail_exclusion_reason(req_ctx_logits, None) is not None

    mapped_long_stop = mapper_tail.prepare_request(
        handle=3,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(end_id=2, max_tokens=8, stop_token_ids=[30, 31, 32, 33, 34]),
        disaggregated_params=dp_ok,
    )
    assert mapped_long_stop.request.disagg.prompt_tail_omitted_tokens == 6
    req_long_stop = pb.request_pb2.Request()
    req_long_stop.CopyFrom(mapped_lp.request)
    req_long_stop.stop.sequences.add(tokens=[1, 2, 3, 4, 5])
    with pytest.raises(EngineValidationError) as stop_tail_exc:
        cap_m.CapabilityCache(caps_tail).validate_request(req_long_stop)
    assert stop_tail_exc.value.code == _C.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    kv_with_enc = _DA.KvHandoff(
        disagg_request_id=711,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        encoder=_DA.EncoderHandoff(
            encoded_media_refs=[_DA.EncodedMediaRef(opaque_state=b"ref-tail")]
        ),
    )
    signed_kv_enc = wire_codec.sign_handoff(kv_with_enc, key=_KEY, key_id="k-v15")
    mapped_enc_kv = mapper_tail.prepare_request(
        handle=4,
        prompt_token_ids=prompt,
        sampling_params=sp,
        disaggregated_params=_gen_dp(signed_kv_enc, req_id=711),
    )
    assert list(mapped_enc_kv.request.prompt_tokens) == prompt
    assert mapped_enc_kv.request.disagg.prompt_tail_omitted_tokens == 0

    signed_enc = ho_m.encode_signed_encoder_handoff(
        encoded_media_refs=[b"opaque-ref"],
        signing_key=_KEY,
        signing_key_id="k-v15",
    )
    assert signed_enc is not None
    with pytest.raises(EngineValidationError) as gen_enc_exc:
        mapper_tail.prepare_request(
            handle=5,
            prompt_token_ids=prompt,
            sampling_params=sp,
            disaggregated_params=dp_ok,
            signed_encoder_handoff=signed_enc,
        )
    assert gen_enc_exc.value.field == "encoder_handoff"
    with pytest.raises(EngineValidationError) as bad_phase_exc:
        mapper_tail.prepare_request(
            handle=6, prompt_token_ids=[1, 2, 3], sampling_params=sp, phase=99
        )
    assert bad_phase_exc.value.code == _C.ERROR_CODE_PHASE_NOT_SUPPORTED
    with pytest.raises(EngineValidationError):
        mapper_tail.prepare_request(
            handle=7,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            phase=_C.PHASE_CONTEXT_ONLY,
        )


def test_observation_extra_lossless_freeze_and_control_field_allowlist() -> None:
    """Verify lossless observation container freezing and disagg.* error field allowlisting."""
    sp = SamplingParams(end_id=2, max_tokens=8)
    obs_ext = ho_m.encode_disagg_extra(
        "disagg.obs",
        {
            "pairs": [[1, 2], [3, 4]],
            "dup_pairs": [["k", 1], ["k", 2]],
            "empty_map": {},
            "raw": b"\x01\x02",
        },
        expected_kinds={
            "pairs": _C.TYPED_VALUE_KIND_JSON,
            "dup_pairs": _C.TYPED_VALUE_KIND_JSON,
            "empty_map": _C.TYPED_VALUE_KIND_JSON,
            "raw": _C.TYPED_VALUE_KIND_BYTES,
        },
    )
    load_obs = pb.control_pb2.LoadInfo(disagg=pb.control_pb2.DisaggLoadInfo(extra=obs_ext))
    snap_obs = ctrl_m.parse_disagg_load_info(load_obs)
    assert snap_obs is not None and hash(snap_obs) == hash(ctrl_m.parse_disagg_load_info(load_obs))
    obs_dict = ctrl_m.load_info_proto_to_iteration_stat(load_obs)["disaggLoadStats"]["extra"]
    assert obs_dict["disagg.obs.pairs"] == [[1, 2], [3, 4]]
    assert obs_dict["disagg.obs.dup_pairs"] == [["k", 1], ["k", 2]]
    assert obs_dict["disagg.obs.empty_map"] == {}
    assert obs_dict["disagg.obs.raw"] == "AQI="

    deep_ext = _C.TypedExtension(ext_namespace="disagg.obs")
    deep_ext.entries.add(key="deep", value=_C.TypedValue(json="[" * 40 + "]" * 40))
    assert (
        ctrl_m.parse_disagg_load_info(
            pb.control_pb2.LoadInfo(disagg=pb.control_pb2.DisaggLoadInfo(extra=deep_ext))
        )
        == ctrl_m.DisaggLoadSnapshot()
    )
    bad_ns_ext = _C.TypedExtension(ext_namespace="vendor.obs")
    bad_ns_ext.entries.add(key="k", value=_C.TypedValue(i64_value=1))
    assert (
        ctrl_m.parse_disagg_load_info(
            pb.control_pb2.LoadInfo(disagg=pb.control_pb2.DisaggLoadInfo(extra=bad_ns_ext))
        )
        == ctrl_m.DisaggLoadSnapshot()
    )

    caps_ext = _v15_caps()
    ns_msg = caps_ext.ext.namespaces[0]
    ns_msg.keys.add(key="ids", kind=_C.TYPED_VALUE_KIND_I64_LIST)
    ns_msg.keys.add(key="cfg", kind=_C.TYPED_VALUE_KIND_JSON)
    caps_ext.ext.max_bytes = 64
    ext_mapper = rm_m.RequestMapper(cap_m.CapabilityCache(caps_ext))
    mapped_empty_list = ext_mapper.prepare_request(
        handle=8,
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        disaggregated_params=DisaggregatedParams(request_type="context_only", disagg_request_id=88),
        disagg_extra=("disagg.vendor", {"ids": []}),
    )
    assert mapped_empty_list.request.disagg.extra.entries[0].value.WhichOneof("value") == "i64_list"
    with pytest.raises(EngineValidationError) as unk_field_exc:
        ext_mapper.prepare_request(
            handle=9,
            prompt_token_ids=[1, 2, 3],
            sampling_params=sp,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=89
            ),
            disagg_extra=("disagg.vendor", {"unknown_flag": True}),
        )
    assert unk_field_exc.value.field == "disagg.vendor.unknown_flag"
    bad_entries: dict[object, object] = {1: "a", "b": 2}
    with pytest.raises(EngineValidationError):
        ho_m.encode_disagg_extra("disagg.vendor", cast("Mapping[str, object]", bad_entries))


def test_encoder_reconnect_integrity_mirror_and_prompt_embeds_isolation() -> None:
    """Verify encoder reconnect/integrity, signed mirror forwarding, and PromptEmbeds isolation."""
    sp = SamplingParams(end_id=2, max_tokens=8)
    signed_ok, _ = _signed_kv(req_id=710)
    mapper = rm_m.RequestMapper(cap_m.CapabilityCache(_v15_caps(min_prompt_tail_tokens=4)))

    enc_only_caps = _v15_caps(phases=(_C.PHASE_ENCODER_ONLY,))
    enc_only_caps.model.name = "enc-model"
    enc_only_caps.model.architecture = "EncModel"
    enc_only_caps.tokenizer.vocab_size = 1024
    enc_only_caps.tokenizer.files_sha256 = b"\x11" * 32
    enc_only_caps.disagg.ClearField("kv_layout")
    enc_only_caps.disagg.transfer_backend = ""
    cap_m.validate_server_role(enc_only_caps, "mm_encoder")
    cap_m.validate_reconnect_compatibility(enc_only_caps, enc_only_caps, expected_role="encoder")
    cap_m.validate_reconnect_compatibility(enc_only_caps, enc_only_caps)

    bad_enc_caps = _CAP.Capabilities()
    bad_enc_caps.CopyFrom(enc_only_caps)
    bad_enc_caps.disagg.integrity.ClearField("key_ids")
    with pytest.raises(EngineStartupError):
        cap_m.validate_server_role(bad_enc_caps, "encoder")

    # Aggregated E -> PD consumer reconnect rejects integrity downgrade or disjoint key_ids.
    agg_epd_prev = _v15_caps(phases=(_C.PHASE_AGGREGATED,), require_mac=True)
    agg_epd_prev.disagg.transfer_backend = ""
    agg_epd_prev.disagg.encoder_only = False
    agg_epd_downgrade = _CAP.Capabilities()
    agg_epd_downgrade.CopyFrom(agg_epd_prev)
    agg_epd_downgrade.disagg.integrity.scheme = _CAP.INTEGRITY_SCHEME_NONE
    agg_epd_downgrade.disagg.integrity.ClearField("key_ids")
    with pytest.raises(EngineStartupError):
        cap_m.validate_reconnect_compatibility(agg_epd_prev, agg_epd_downgrade)
    agg_epd_disjoint = _CAP.Capabilities()
    agg_epd_disjoint.CopyFrom(agg_epd_prev)
    agg_epd_disjoint.disagg.integrity.key_ids[:] = ["k-other"]
    with pytest.raises(EngineStartupError):
        cap_m.validate_reconnect_compatibility(agg_epd_prev, agg_epd_disjoint)

    # SignedEncoderHandoff mirror forwarding succeeds on exact match and rejects conflicting mirrors.
    emb_h = _nixl_handle()
    dp_mirror = DisaggregatedParams(
        multimodal_embedding_handles=[emb_h],
        multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8]],
    )
    signed_mirror = ho_m.encode_signed_encoder_handoff(
        dp_mirror,
        encoded_media_refs=[b"opaque-mirror"],
        signing_key=_KEY,
        signing_key_id="k-v15",
    )
    assert signed_mirror is not None
    forwarded = ho_m.encode_signed_encoder_handoff(
        dp_mirror,
        encoded_media_refs=[b"opaque-mirror"],
        signed_encoder_handoff=signed_mirror,
    )
    assert forwarded == signed_mirror
    with pytest.raises(EngineValidationError):
        ho_m.encode_signed_encoder_handoff(
            dp_mirror,
            encoded_media_refs=[b"tampered-ref"],
            signed_encoder_handoff=signed_mirror,
        )

    # Hashless EncoderHandoff decoded into DisaggregatedParams (auto-generated hashes) and
    # native handles without explicit host_id roundtrip cleanly through mirror forwarding.
    host_free_shm = {
        "method_key": 2,
        "tensor_size": [2, 4],
        "tensor_stride": [4, 1],
        "tensor_storage_offset": 0,
        "manager_handle": "bWdy",
        "storage_handle": "c3Rn",
        "storage_size": 8,
        "storage_dtype": "torch.float16",
    }
    hashless_ho = _DA.EncoderHandoff(
        embedding_handles=[tensor_handles.encode_external_tensor_handle(host_free_shm)]
    )
    signed_hashless = wire_codec.sign_encoder_handoff(hashless_ho, key=_KEY, key_id="k-v15")
    decoded_hashless = ho_m.decode_encoder_response(
        _C.FINISH_REASON_ENCODER_DONE,
        row_extra=_OUT.RowExtra(encoder_handoff=signed_hashless),
        integrity_scheme=_CAP.INTEGRITY_SCHEME_HMAC_SHA256,
        allowed_key_ids=("k-v15",),
    )
    assert decoded_hashless.disaggregated_params.multimodal_hashes is not None
    assert (
        ho_m.encode_signed_encoder_handoff(
            decoded_hashless.disaggregated_params,
            signed_encoder_handoff=signed_hashless,
        )
        == signed_hashless
    )
    assert (
        ho_m.encode_signed_encoder_handoff(
            DisaggregatedParams(multimodal_embedding_handles=[host_free_shm]),
            signed_encoder_handoff=signed_hashless,
        )
        == signed_hashless
    )
    with pytest.raises(EngineValidationError):
        ho_m.encode_signed_encoder_handoff(
            DisaggregatedParams(
                multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]],
            ),
            signed_encoder_handoff=signed_hashless,
        )

    mismatched_ho = _DA.EncoderHandoff(has_empty_embedding_handles=True)
    with pytest.raises(EngineProtocolError):
        ho_m.decode_encoder_response(
            _C.FINISH_REASON_ENCODER_DONE,
            row_extra=_OUT.RowExtra(encoder_handoff=wire_codec.sign_encoder_handoff(mismatched_ho)),
        )
    legacy_empty = _OUT.RowExtra(has_empty_mm_embedding_handles=True)
    legacy_empty_rsp = ho_m.decode_encoder_response(
        _C.FINISH_REASON_ENCODER_DONE,
        row_extra=legacy_empty,
        integrity_scheme=_CAP.INTEGRITY_SCHEME_NONE,
    )
    assert legacy_empty_rsp.disaggregated_params.multimodal_embedding_handles == []
    with pytest.raises(EngineProtocolError):
        ho_m.decode_encoder_response(
            _C.FINISH_REASON_ENCODER_DONE,
            row_extra=legacy_empty,
            integrity_scheme=_CAP.INTEGRITY_SCHEME_HMAC_SHA256,
            allowed_key_ids=("k-v15",),
        )
    with pytest.raises(EngineProtocolError):
        ho_m.decode_encoder_response(
            _C.FINISH_REASON_ENCODER_DONE,
            row_extra=_OUT.RowExtra(encoder_handoff=_DA.SignedEncoderHandoff()),
        )

    # PromptEmbeds isolation: opaque_state-only salt, truncation guard, and direct request validation.
    embeds = torch.randn(2, 8, dtype=torch.float16)
    pe_ids, pe = build_prompt_embeds([10, 11, 12], embeds, [True, False, True])
    kv_pe = _DA.KvHandoff(
        disagg_request_id=812,
        ctx_instance_id="ctx-v15-01",
        transfer_backend="nixl",
        schedule_style=_C.SCHEDULE_STYLE_CONTEXT_FIRST,
        prompt_embeds_identity=_DA.PromptEmbedsIdentity(
            positions=[0, 2],
            hidden_size=8,
            dtype=_C.DTYPE_F16,
            row_digests=pe.row_digests,
            digest=pe.digest,
            identity_version=1,
        ),
    )
    signed_kv_pe = wire_codec.sign_handoff(kv_pe, key=_KEY, key_id="k-v15")
    gen_opaque_only = mapper.prepare_request(
        handle=11,
        prompt_token_ids=pe_ids,
        sampling_params=sp,
        disaggregated_params=_gen_dp(signed_kv_pe, req_id=812, prompt_embeds=None),
    )
    assert gen_opaque_only.request.kv.cache_salt == prompt_embeds_cache_salt(None, pe.digest)
    # opaque_state-only generation_only also rejects truncate_prompt_tokens.
    with pytest.raises(EngineValidationError) as opaque_trunc_exc:
        mapper.prepare_request(
            handle=12,
            prompt_token_ids=pe_ids,
            sampling_params=SamplingParams(end_id=2, max_tokens=8, truncate_prompt_tokens=2),
            disaggregated_params=_gen_dp(signed_kv_pe, req_id=812, prompt_embeds=None),
        )
    assert opaque_trunc_exc.value.field == "truncate_prompt_tokens"
    with pytest.raises(EngineValidationError) as forge_exc:
        mapper.prepare_request(
            handle=13,
            prompt_token_ids=pe_ids,
            sampling_params=sp,
            disaggregated_params=_gen_dp(signed_ok, req_id=710, prompt_embeds=pe.identity_only()),
        )
    assert forge_exc.value.field == "prompt_embeds"
    with pytest.raises(EngineValidationError) as trunc_exc:
        mapper.prepare_request(
            handle=14,
            prompt_token_ids=pe_ids,
            sampling_params=SamplingParams(end_id=2, max_tokens=8, truncate_prompt_tokens=2),
            prompt_embeds=pe,
        )
    assert trunc_exc.value.field == "truncate_prompt_tokens"

    caps_no_salt = _v15_caps()
    caps_no_salt.kv.cache_salt = False
    mapped_no_salt = rm_m.RequestMapper(cap_m.CapabilityCache(caps_no_salt)).prepare_request(
        handle=15, prompt_token_ids=pe_ids, sampling_params=sp, prompt_embeds=pe
    )
    assert not mapped_no_salt.request.kv.HasField("cache_salt")
    bad_pe_req = pb.request_pb2.Request()
    bad_pe_req.CopyFrom(mapped_no_salt.request)
    bad_pe_req.prompt_embeds.digest = "0" * 64
    with pytest.raises(EngineValidationError):
        cap_m.CapabilityCache(caps_no_salt).validate_request(bad_pe_req)
    bad_loc_req = pb.request_pb2.Request()
    bad_loc_req.CopyFrom(mapped_no_salt.request)
    bad_loc_req.prompt_embeds.embeds.shm.name = "/dev/shm/evil"
    with pytest.raises(EngineValidationError):
        cap_m.CapabilityCache(caps_no_salt).validate_request(bad_loc_req)
    # Direct PHASE_GENERATION_ONLY Request carrying Request.prompt_embeds fails validation.
    gen_pe_direct = pb.request_pb2.Request()
    gen_pe_direct.CopyFrom(gen_opaque_only.request)
    gen_pe_direct.prompt_embeds.CopyFrom(mapped_no_salt.request.prompt_embeds)
    with pytest.raises(EngineValidationError) as gen_pe_direct_exc:
        cap_m.CapabilityCache(_v15_caps()).validate_request(gen_pe_direct)
    assert gen_pe_direct_exc.value.field == "prompt_embeds"

    # PromptEmbeds.external_embeds accepts valid torch_shm/nixl handles and rejects local/mismatched dtype/shape.
    ext_pe_base = pb.request_pb2.Request()
    ext_pe_base.CopyFrom(mapped_no_salt.request)
    ext_pe_base.kv.cache_salt = prompt_embeds_cache_salt(None, pe.digest)
    ext_pe_base.prompt_embeds.ClearField("embeds")
    shm_ext = tensor_handles.encode_external_tensor_handle(
        {
            "method_key": 2,
            "tensor_size": [2, 8],
            "tensor_stride": [8, 1],
            "tensor_storage_offset": 0,
            "manager_handle": "bWdy",
            "storage_handle": "c3Rn",
            "storage_size": 16,
            "storage_dtype": "torch.float16",
        }
    )
    ext_pe_base.prompt_embeds.external_embeds.CopyFrom(shm_ext)
    cap_m.CapabilityCache(_v15_caps()).validate_request(ext_pe_base)

    nixl_pe_req = pb.request_pb2.Request()
    nixl_pe_req.CopyFrom(ext_pe_base)
    nixl_pe_req.prompt_embeds.external_embeds.CopyFrom(
        tensor_handles.encode_external_tensor_handle(
            {
                "transport": "nixl",
                "dtype": "torch.float16",
                "shape": [2, 8],
                "strides": [8, 1],
                "byte_size": 32,
                "agent_name": "enc-0",
                "endpoint": "tcp://127.0.0.1:9001",
                "xfer_descriptor": b"desc-pe",
                "lease_id": "lease-pe",
            }
        )
    )
    cap_m.CapabilityCache(_v15_caps()).validate_request(nixl_pe_req)

    local_pe_req = pb.request_pb2.Request()
    local_pe_req.CopyFrom(ext_pe_base)
    local_pe_req.prompt_embeds.external_embeds.CopyFrom(
        tensor_handles.encode_external_tensor_handle(
            {"method_key": 3, "local_token": 7, "producer_pid": os.getpid()}
        )
    )
    with pytest.raises(EngineValidationError) as local_pe_exc:
        cap_m.CapabilityCache(_v15_caps()).validate_request(local_pe_req)
    assert local_pe_exc.value.field == "prompt_embeds"

    wrong_dtype_pe_req = pb.request_pb2.Request()
    wrong_dtype_pe_req.CopyFrom(ext_pe_base)
    wrong_dtype_pe_req.prompt_embeds.external_embeds.dtype = _C.DTYPE_BF16
    with pytest.raises(EngineValidationError) as dtype_pe_exc:
        cap_m.CapabilityCache(_v15_caps()).validate_request(wrong_dtype_pe_req)
    assert dtype_pe_exc.value.field == "prompt_embeds"

    wrong_shape_pe_req = pb.request_pb2.Request()
    wrong_shape_pe_req.CopyFrom(ext_pe_base)
    wrong_shape_pe_req.prompt_embeds.external_embeds.shape[:] = [2, 4]
    with pytest.raises(EngineValidationError) as shape_pe_exc:
        cap_m.CapabilityCache(_v15_caps()).validate_request(wrong_shape_pe_req)
    assert shape_pe_exc.value.field == "prompt_embeds"

    # Proxy _decode_context_row accepts prompt_embeds submitted via disaggregated_params.prompt_embeds.
    proxy = GenerationExecutorGrpcProxy.__new__(GenerationExecutorGrpcProxy)
    proxy._capabilities = cap_m.CapabilityCache(_v15_caps())
    proxy._session = SimpleNamespace(state=SimpleNamespace(version_minor=5))
    proxy._frag_states = {}
    ctx_row_pe = wire_codec.FrameRow(
        handle=16,
        tokens=[],
        finish=_C.FINISH_REASON_CONTEXT_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=_OUT.RowExtra(handoff=signed_kv_pe),
    )
    gen_res_dp_pe = SimpleNamespace(
        sampling_params=sp,
        _generation_request=SimpleNamespace(
            prompt_embeds=None,
            disaggregated_params=DisaggregatedParams(request_type="context_only", prompt_embeds=pe),
        ),
        encoded_media_refs=None,
    )
    ctx_errors: list[tuple[int, Exception]] = []
    ctx_batch = proxy._decode_context_row(
        ctx_row_pe, frame_seq=1, gen_res=gen_res_dp_pe, row_errors=ctx_errors
    )
    assert ctx_errors == [] and len(ctx_batch) == 1
    assert ctx_batch[0].result.context_phase_params.prompt_embeds.digest == pe.digest


def test_frame_decoder_beam_replace_and_proxy_row_extra_isolation() -> None:
    """Verify FrameDecoder per-handle beam replace_from and proxy RowExtra / multi-beam handling."""
    sp = SamplingParams(end_id=2, max_tokens=8)
    signed_ok, _ = _signed_kv(req_id=710)
    signed_enc = ho_m.encode_signed_encoder_handoff(
        encoded_media_refs=[b"opaque-ref"],
        signing_key=_KEY,
        signing_key_id="k-v15",
    )
    assert signed_enc is not None

    dec = fd_m.FrameDecoder(accumulate_tokens=True)
    beam_row0 = wire_codec.FrameRow(
        handle=77, tokens=[10, 11], finish=_C.FINISH_REASON_NOT_FINISHED, row_flags=0, seq=0
    )
    beam_row1 = wire_codec.FrameRow(
        handle=77,
        tokens=[20],
        finish=_C.FINISH_REASON_END_ID,
        row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
        seq=0,
        replace_from=1,
    )
    with pytest.raises(EngineProtocolError):
        dec.decode(wire_codec.encode_frame([beam_row1], frame_seq=1))
    dec.register_beam_handle(77)
    out0 = dec.decode(wire_codec.encode_frame([beam_row0], frame_seq=1))
    out1 = dec.decode(wire_codec.encode_frame([beam_row1], frame_seq=2))
    assert out0[0].all_token_ids == [10, 11]
    assert out1[0].all_token_ids == [10, 20]
    assert out1[0].replace_from == 1

    proxy = GenerationExecutorGrpcProxy.__new__(GenerationExecutorGrpcProxy)
    proxy._capabilities = cap_m.CapabilityCache(
        _v15_caps(max_beam_width=4, disagg_max_beam_width=4)
    )
    proxy._session = SimpleNamespace(state=SimpleNamespace(version_minor=5))
    proxy._frag_states = {}
    bad_enc_with_kv = wire_codec.FrameRow(
        handle=20,
        tokens=[],
        finish=_C.FINISH_REASON_ENCODER_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=_OUT.RowExtra(handoff=signed_ok, encoder_handoff=signed_enc),
    )
    with pytest.raises(EngineProtocolError):
        proxy._decode_encoder_row(bad_enc_with_kv, frame_seq=1, row_errors=[])
    bad_ctx_legacy = wire_codec.FrameRow(
        handle=21,
        tokens=[],
        finish=_C.FINISH_REASON_CONTEXT_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        seq=0,
        extra=_OUT.RowExtra(handoff=signed_ok, has_empty_mm_embedding_handles=True),
    )
    with pytest.raises(EngineProtocolError):
        proxy._decode_context_row(bad_ctx_legacy, frame_seq=1, gen_res=None, row_errors=[])

    stub = _make_stub_proxy()
    stub._capabilities = cap_m.CapabilityCache(_v15_caps(max_beam_width=4, disagg_max_beam_width=4))
    stub._session = SimpleNamespace(
        state=SimpleNamespace(version_minor=5), cancel=lambda *a, **kw: None
    )
    sp_beam2 = SamplingParams(end_id=2, max_tokens=8, use_beam_search=True, best_of=2, n=2)
    res_mb = _register_stub_request(
        stub, 301, sp_beam2, phase=int(_C.PHASE_CONTEXT_ONLY), handoff_key=("ctx-v15-01", 710)
    )
    mb_row0 = wire_codec.FrameRow(
        handle=301,
        seq=0,
        tokens=[],
        finish=_C.FINISH_REASON_CONTEXT_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_HAS_EXTRA,
        extra=_OUT.RowExtra(handoff=signed_ok),
    )
    mb_row1 = wire_codec.FrameRow(
        handle=301,
        seq=1,
        tokens=[],
        finish=_C.FINISH_REASON_CONTEXT_DONE,
        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
        | wire_codec.ROW_FLAG_SEQ_FINAL
        | wire_codec.ROW_FLAG_REQUEST_DONE,
    )
    stub._on_frame_rows(1, [mb_row0, mb_row1])
    out_mb = res_mb.result(timeout=5.0)
    assert out_mb.error is None
    assert out_mb.disaggregated_params is not None
    assert out_mb.disaggregated_params.disagg_request_id == 710

    res_enc_bad = _register_stub_request(stub, 302, sp, phase=int(_C.PHASE_ENCODER_ONLY))
    stub._on_frame_rows(
        2,
        [
            wire_codec.FrameRow(
                handle=302,
                seq=0,
                tokens=[5],
                finish=_C.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE,
            )
        ],
    )
    assert res_enc_bad.result(timeout=5.0).error is not None

    res_leg_bad = _register_stub_request(stub, 303, sp)
    stub._on_frame_rows(
        3,
        [
            wire_codec.FrameRow(
                handle=303,
                seq=0,
                tokens=[5],
                finish=_C.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE
                | wire_codec.ROW_FLAG_HAS_EXTRA,
                extra=_OUT.RowExtra(has_empty_mm_embedding_handles=True),
            )
        ],
    )
    assert res_leg_bad.result(timeout=5.0).error is not None
