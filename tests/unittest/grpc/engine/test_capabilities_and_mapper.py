# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Capabilities (CAP-01..CAP-21), ParamDomain validation, and RequestMapper."""

from __future__ import annotations

import enum
import importlib
import json
import logging
import sys
import types
from pathlib import Path

import pytest
from conftest import FakeLLM, make_basic_request, run_async

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.grpc.engine.blob_store import BlobStore
from tensorrt_llm.grpc.engine.capabilities import (
    CapabilitiesBuilder,
    build_capabilities,
    build_session_limits,
    filter_capabilities_for_minor,
    validate_request,
)
from tensorrt_llm.grpc.engine.control_servicer import LoraRegistry
from tensorrt_llm.grpc.engine.request_mapper import map_request

pytestmark = pytest.mark.cpu_only


def test_capabilities_all_21_groups_populated(tmp_path: Path) -> None:
    # Create a real tokenizer.json & generation_config.json for CAP-02 hashing.
    (tmp_path / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [2, 99]}', encoding="utf-8")

    ext_ns = [
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.io",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="video.num_frames",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_I64,
                )
            ],
        ),
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.processor",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="do_resize",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_BOOL,
                )
            ],
        ),
    ]
    add_outputs = [
        pb.capabilities_pb2.AdditionalOutputSpec(
            name="hidden_ctx",
            axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT,
            dtype=pb.common_pb2.DTYPE_F32,
        ),
        pb.capabilities_pb2.AdditionalOutputSpec(
            name="hidden_gen",
            axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION,
            dtype=pb.common_pb2.DTYPE_F32,
        ),
    ]
    kv_sources = [
        pb.capabilities_pb2.KvEventSourceInfo(
            transport="zmq",
            encoding="msgpack",
            schema_version=1,
            endpoint="tcp://127.0.0.1:5557",
            topic="kv",
            dp_rank=0,
        )
    ]

    llm = FakeLLM(
        vocab_size=1000,
        max_seq_len=512,
        max_beam_width=4,
        enable_attention_dp=True,
        tp=2,
        is_encoder_decoder=True,
        model_dir=str(tmp_path),
    )
    llm.args.return_perf_metrics = True
    caps = CapabilitiesBuilder(
        llm,
        model_name="qwen3-vl-test",
        served_names=["qwen3-vl-test", "alias-1"],
        instance_id="inst-42",
        additional_outputs=add_outputs,
        extension_namespaces=ext_ns,
        kv_event_sources=kv_sources,
        enable_shm=True,
        enable_cuda_ipc=True,
        admin_capabilities={
            "profile": True,
            "sleep_wakeup": True,
            "truncate_kv": True,
            "memory_report": True,
        },
    ).build()

    # CAP-01
    assert caps.model.name == "qwen3-vl-test"
    assert list(caps.model.served_names) == ["qwen3-vl-test", "alias-1"]
    assert caps.model.vocab_size == 1000
    assert caps.model.max_seq_len == 512
    assert caps.model.is_encoder_decoder is True
    assert set(caps.model.eos_token_ids) == {2, 99}
    assert caps.model.bos_token_id == 1

    # CAP-02
    assert caps.tokenizer.vocab_size == 1000
    assert len(caps.tokenizer.files_sha256) == 32
    assert list(caps.tokenizer.eos_token_ids) == [2, 99]

    # CAP-03
    assert caps.sampling.max_num_sequences == 16
    assert caps.sampling.logit_bias.supported is True
    assert caps.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE

    # CAP-04
    assert caps.beam.max_beam_width == 4
    assert caps.beam.beam_width.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert caps.beam.beam_width.min_value == 1
    assert caps.beam.beam_width.max_value == 4
    assert caps.beam.width_array is True

    # CAP-05
    assert caps.stop.max_sequences == 64
    assert caps.stop.bad_sequences is True

    # CAP-06
    assert caps.logprobs.max_top_k == 100
    assert caps.logprobs.rank is True
    assert caps.logprobs.prompt.supported is True
    assert len(caps.logprobs.modes) == 2

    # CAP-07
    assert caps.outputs.context_logits is True
    assert caps.outputs.generation_logits is True
    assert caps.outputs.encoder_output is True
    assert caps.outputs.routed_experts is True
    assert len(caps.outputs.additional_names) == 2

    # CAP-08..11
    assert caps.metrics.perf is True
    assert caps.metrics.time_breakdown is True
    assert caps.metrics.iteration_stats is True
    assert "custom_bias" in caps.proc.registered_names
    assert len(caps.guided.kinds) == 6
    assert caps.lora.supported is True
    assert caps.lora.max_loras == 8

    # CAP-12 (including v1.1 P-3; io_option_keys / processor_option_keys live in CAP-20 ext only)
    assert caps.mm.image_routing_version == 1
    assert pb.request_pb2.MULTIMODAL_MODE_MEDIA in caps.mm.modes
    assert pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED in caps.mm.modes
    assert pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB in caps.mm.media_sources
    assert "io_option_keys" not in caps.mm.DESCRIPTOR.fields_by_name
    assert "processor_option_keys" not in caps.mm.DESCRIPTOR.fields_by_name

    # CAP-13..14 (including v1.1 P-4)
    assert caps.sched.priority.supported is True
    assert caps.sched.priority.effective is True
    assert caps.sched.dp_targeting is True
    assert caps.sched.agent_hierarchy is True
    assert caps.sched.subagent_affinity is True
    assert caps.kv.tokens_per_block == 32
    assert caps.kv.total_blocks == 1024
    assert caps.kv.host_blocks == 256
    assert len(caps.kv.events.sources) == 1
    assert caps.kv.events.sources[0].endpoint == "tcp://127.0.0.1:5557"

    # CAP-15 (trtllm-engine native disagg semantics)
    assert caps.disagg.instance_id == "inst-42"
    assert caps.disagg.integrity.scheme == pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
    assert caps.disagg.supports_release is False
    assert caps.disagg.max_num_sequences == 1
    assert caps.disagg.max_beam_width == 4
    assert caps.disagg.ctx_forces_single_token is True
    assert caps.disagg.transfer_backend == "nixl"
    assert caps.disagg.handoff_ttl_ms == 60_000
    assert set(caps.disagg.phases) == {
        pb.common_pb2.PHASE_AGGREGATED,
        pb.common_pb2.PHASE_CONTEXT_ONLY,
        pb.common_pb2.PHASE_GENERATION_ONLY,
    }

    # CAP-16..21
    assert caps.parallel.tp == 2
    assert caps.parallel.attention_dp_enabled is True
    assert pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in caps.tensor.deliveries
    assert pb.common_pb2.TENSOR_DELIVERY_SHM in caps.tensor.deliveries
    assert pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH in caps.tensor.deliveries
    assert caps.trace.engine_spans is True
    assert caps.admin.profile is True
    assert caps.admin.sleep_wakeup is True
    assert caps.admin.truncate_kv is True
    assert caps.admin.memory_report is True
    assert caps.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_NONE

    # Minor 0 filter strips v1.1 P-3 and P-4.
    caps_v10 = filter_capabilities_for_minor(caps, 0)
    assert caps_v10.mm.image_routing_version == 0
    assert len(caps_v10.kv.events.sources) == 0


def test_one_model_speculation_tightens_sampling_domains() -> None:
    llm = FakeLLM(enable_one_model_spec=True)
    caps = build_capabilities(llm)
    assert caps.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL
    assert caps.spec.max_draft_len == 3
    assert caps.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    assert (
        caps.sampling.repetition_penalty.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    )
    assert caps.sampling.logit_bias.supported is False
    assert caps.stop.min_tokens.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert not caps.logprobs.HasField("max_top_k")

    # Non-default min_p rejected with UNSUPPORTED.
    req_bad = make_basic_request(sampling=pb.request_pb2.SamplingParams(min_p=0.1))
    err = validate_request(req_bad, caps)
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err.field == "sampling.min_p"

    # No-effect value min_p=0.0 accepted.
    req_ok = make_basic_request(sampling=pb.request_pb2.SamplingParams(min_p=0.0))
    assert validate_request(req_ok, caps) is None


def test_validate_request_gates(tmp_path: Path) -> None:
    llm = FakeLLM(disagg_backend="nixl", max_seq_len=64, max_beam_width=1)
    caps = build_capabilities(llm)
    limits = build_session_limits(capabilities=caps)
    lora_reg = LoraRegistry(max_loras=4)
    lora_reg.load(10, "a10", "/tmp/a10", pb.common_pb2.LORA_FORMAT_HF)

    # Explicit Request.handle presence: unset handle rejected, handle=0 accepted.
    req_no_handle = make_basic_request(handle=None)
    assert not req_no_handle.HasField("handle")
    err_no_handle = validate_request(req_no_handle, caps, limits)
    assert err_no_handle is not None
    assert err_no_handle.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err_no_handle.field == "handle"

    req_handle_zero = make_basic_request(handle=0)
    assert req_handle_zero.HasField("handle") and req_handle_zero.handle == 0
    assert validate_request(req_handle_zero, caps, limits) is None

    # Missing stop.end_id -> INVALID_ARGUMENT
    req_no_end = pb.request_pb2.Request(
        handle=1, prompt_tokens=[1, 2], stop=pb.request_pb2.StopParams()
    )
    err = validate_request(req_no_end, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "stop.end_id"

    # Prompt >= max_seq_len -> CONTEXT_TOO_LONG
    req_long = make_basic_request(prompt_tokens=[1] * 64)
    err = validate_request(req_long, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG

    # Disagg n>1 -> UNSUPPORTED_IN_DISAGG
    req_disagg_n2 = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    err = validate_request(req_disagg_n2, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # CONTEXT_ONLY without schedule_style -> INVALID_ARGUMENT
    req_ctx_nostyle = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(),
    )
    err = validate_request(req_ctx_nostyle, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "disagg.schedule_style"

    # Duplicate active disagg_request_id -> ALREADY_EXISTS with RETRY_SCOPE_NEW_DISAGG_ID
    req_ctx_dup = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=123456,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    err = validate_request(req_ctx_dup, caps, limits, active_disagg_ids={123456})
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_ALREADY_EXISTS
    assert err.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    # Disagg unavailable when cache_transceiver_config is None
    caps_no_disagg = build_capabilities(FakeLLM(disagg_backend=None))
    err = validate_request(req_ctx_dup, caps_no_disagg, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE

    # Unregistered extension key -> UNSUPPORTED
    req_ext = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            io_options=wire_codec.dict_to_typed_extension("mm.io", {"video.unknown": 1}),
        )
    )
    err = validate_request(req_ext, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert "mm.io.video.unknown" in err.field or err.field == "mm.io"

    # Unregistered logits processor -> UNSUPPORTED
    req_lp = make_basic_request(logits_processors=["does_not_exist"])
    err = validate_request(req_lp, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err.field == "logits_processors"

    # Unloaded LoRA without path -> LORA_NOT_LOADED; conflicting path -> LORA_CONFLICT
    req_lora_missing = make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=99))
    err = validate_request(req_lora_missing, caps, limits, lora_registry=lora_reg)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED

    req_lora_conflict = make_basic_request(
        lora=pb.request_pb2.LoraRef(adapter_id=10, path="/tmp/different")
    )
    err = validate_request(req_lora_conflict, caps, limits, lora_registry=lora_reg)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_LORA_CONFLICT

    # allowed_lora_dir enforcement: path inside allowlist passes, path outside rejected.
    lora_root = tmp_path / "allowed_loras"
    lora_sub = lora_root / "adapter_ok"
    lora_sub.mkdir(parents=True)
    outside_lora = tmp_path / "outside_lora"
    outside_lora.mkdir()
    lora_reg_sandbox = LoraRegistry(max_loras=4, allowed_lora_dir=str(lora_root))

    req_lora_ok = make_basic_request(
        lora=pb.request_pb2.LoraRef(adapter_id=20, name="ok", path=str(lora_sub))
    )
    assert validate_request(req_lora_ok, caps, limits, lora_registry=lora_reg_sandbox) is None

    req_lora_escape = make_basic_request(
        lora=pb.request_pb2.LoraRef(adapter_id=21, name="bad", path=str(outside_lora))
    )
    err_escape = validate_request(req_lora_escape, caps, limits, lora_registry=lora_reg_sandbox)
    assert err_escape is not None
    assert err_escape.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert "lora" in err_escape.field

    # Unknown protobuf field -> UNSUPPORTED
    # Tag 999 varint = ((999 << 3) | 0) = 7992 -> varint bytes b'\xb8\x3e\x01'
    raw_req = make_basic_request().SerializeToString() + b"\xb8\x3e\x01"
    req_unknown = pb.request_pb2.Request()
    req_unknown.ParseFromString(raw_req)
    err = validate_request(req_unknown, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED


def test_preprocessed_model_input_scalar_kinds_validation_and_mapping() -> None:
    """ModelInput supports v1.1 scalar branches (bool, i64, f64, string) and maps them cleanly."""
    llm = FakeLLM(modalities=("image", "video"))
    caps = build_capabilities(llm)

    req_scalars = make_basic_request(
        handle=301,
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(path="flag.use_aspect", bool_value=True),
                pb.request_pb2.ModelInput(path="meta.frame_count", i64_value=16),
                pb.request_pb2.ModelInput(path="meta.fps", f64_value=2.5),
                pb.request_pb2.ModelInput(path="meta.layout", string_value="grid"),
            ],
        ),
    )
    assert validate_request(req_scalars, caps) is None
    mapped = map_request(req_scalars, caps)
    assert mapped.multimodal_input is not None
    assert mapped.multimodal_input.model_inputs == {
        "flag.use_aspect": True,
        "meta.frame_count": 16,
        "meta.fps": 2.5,
        "meta.layout": "grid",
    }

    # When Capabilities.mm.model_input_names registers explicit scalar kinds, mismatches are rejected.
    caps_strict = pb.capabilities_pb2.Capabilities()
    caps_strict.CopyFrom(caps)
    caps_strict.mm.model_input_names.extend(
        [
            pb.capabilities_pb2.ModelInputSpec(
                path="flag.use_aspect", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BOOL
            ),
            pb.capabilities_pb2.ModelInputSpec(
                path="meta.frame_count", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64
            ),
            pb.capabilities_pb2.ModelInputSpec(
                path="meta.fps", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64
            ),
            pb.capabilities_pb2.ModelInputSpec(
                path="meta.layout", kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_STRING
            ),
        ]
    )
    assert validate_request(req_scalars, caps_strict) is None

    req_wrong_kind = make_basic_request(
        handle=302,
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(path="meta.frame_count", string_value="not-an-int"),
            ],
        ),
    )
    err_kind = validate_request(req_wrong_kind, caps_strict)
    assert err_kind is not None
    assert err_kind.code in (
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
    )


def test_request_mapper_all_19_fields() -> None:
    llm = FakeLLM(enable_attention_dp=True, tp=2, is_encoder_decoder=True, max_seq_len=100)
    llm.args.return_perf_metrics = True
    ext_ns = [
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.io",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="image.max_size", kind=pb.common_pb2.TYPED_VALUE_KIND_I64
                )
            ],
        ),
    ]
    caps = CapabilitiesBuilder(llm, extension_namespaces=ext_ns).build()
    store = BlobStore()
    media_loc = store.put_blob(7, b"fake-jpeg-bytes")
    lora_reg = LoraRegistry(max_loras=4)
    lora_reg.load(5, "adapter5", "/models/lora5", pb.common_pb2.LORA_FORMAT_HF)

    req = make_basic_request(
        handle=77,
        request_id="full-19-req",
        prompt_tokens=[10, 20, 30, 40],
        encoder_input_tokens=[5, 6],
        max_tokens=500,  # exceeds derived 100 - 4 = 96 -> clamped
        queue_age_us=12500,
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    blob=media_loc,
                    mime_type="image/jpeg",
                    uuid="img-u1",
                    placeholder_index=0,
                )
            ],
            io_options=wire_codec.dict_to_typed_extension("mm.io", {"image.max_size": 1024}),
        ),
        sampling=pb.request_pb2.SamplingParams(
            num_sequences=1,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            min_p=0.05,
            seed=42,
            repetition_penalty=1.1,
            presence_penalty=0.2,
            frequency_penalty=0.3,
            logit_bias=[
                pb.request_pb2.LogitBias(token_id=7, bias=2.5),
                pb.request_pb2.LogitBias(token_id=8, bias=-3.0),
            ],
            logprobs_mode=pb.request_pb2.LOGPROBS_MODE_PROCESSED,
        ),
        output=pb.request_pb2.OutputOptions(
            logprobs=3,
            logprob_rank=True,
            prompt_logprobs=2,
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
                encoder_output=True,
                routed_experts=True,
            ),
            metrics=pb.request_pb2.MetricsRequest(
                perf=True, time_breakdown=True, decoding_stats=True
            ),
            return_expanded_prompt=True,
        ),
        logits_processors=["custom_bias"],
        guided=pb.request_pb2.GuidedDecoding(
            choice=pb.request_pb2.ChoiceList(choices=["yes", "no"])
        ),
        lora=pb.request_pb2.LoraRef(adapter_id=5),
        sched=pb.request_pb2.SchedulingParams(
            priority=0.8,
            attention_dp_rank=1,
            attention_dp_relax=False,
            agent_hierarchy=[pb.request_pb2.AgentHierarchyNode(agent_type="root", node_id=1)],
            conversation_id="conv-1",
        ),
        kv=pb.request_pb2.KvParams(
            cache_salt="salt-1",
            retention=pb.request_pb2.KvRetention(
                ranges=[
                    pb.request_pb2.TokenRangeRetention(token_start=0, token_end=4, priority=80)
                ],
                decode_priority=50,
            ),
            hints=pb.request_pb2.KvHints(
                protocol_version="0.1",
                message_id="m1",
                extra_fields=json.dumps({"top_extra": "kept"}).encode("utf-8"),
                actions=[
                    pb.request_pb2.KvHintAction(
                        action_id="a1",
                        action_type="pin",
                        action_version="1",
                        payload=json.dumps({"ttl": 10}).encode("utf-8"),
                        extra_fields=json.dumps({"action_extra": 7}).encode("utf-8"),
                    )
                ],
            ),
        ),
        trace=pb.request_pb2.TraceContext(traceparent="00-abc-def-01", tracestate="nv=1"),
    )

    assert (
        validate_request(req, caps, blob_store=store, session_id=7, lora_registry=lora_reg) is None
    )
    mapped = map_request(req, caps, blob_store=store, lora_registry=lora_reg, session_id=7)

    assert mapped.effective_max_tokens == 96
    assert mapped.max_tokens_clamped is True
    assert mapped.encoder_input_tokens == [5, 6]
    assert mapped.priority == pytest.approx(0.8)
    assert mapped.scheduling_params.attention_dp_rank == 1
    assert mapped.scheduling_params.attention_dp_relax is False
    assert mapped.scheduling_params.agent_hierarchy == [("root", 1)]
    assert mapped.conversation_params.conversation_id == "conv-1"
    assert mapped.cache_salt == "salt-1"
    assert mapped.kv_cache_retention_config.decode_retention_priority == 50
    if isinstance(mapped.kv_hints, dict):
        assert mapped.kv_hints["message_id"] == "m1"
        assert mapped.kv_hints["top_extra"] == "kept"
        assert mapped.kv_hints["actions"][0]["action_extra"] == 7
    else:
        assert mapped.kv_hints is not None
        assert mapped.kv_hints.message_id == "m1"
        dumped = mapped.kv_hints.model_dump()
        assert dumped["top_extra"] == "kept"
        assert dumped["actions"][0]["action_extra"] == 7
    assert mapped.trace_headers == {"traceparent": "00-abc-def-01", "tracestate": "nv=1"}
    assert mapped.lora_request.lora_path == "/models/lora5"
    assert mapped.multimodal_input is not None
    assert mapped.multimodal_input.media_items[0]["source"] == b"fake-jpeg-bytes"
    assert mapped.multimodal_input.io_options == {"image.max_size": 1024}
    assert mapped.registered_logits_processors == ["custom_bias"]
    assert mapped.sampling_params.embedding_bias == ((7, 2.5), (8, -3.0))
    if hasattr(mapped.sampling_params, "logit_bias_sparse"):
        assert mapped.sampling_params.logit_bias_sparse == {7: 2.5, 8: -3.0}
    mode_val = mapped.sampling_params.logprobs_mode
    assert (mode_val.value if hasattr(mode_val, "value") else mode_val) == "processed"


def test_security_and_correctness_validation_gates(tmp_path: Path) -> None:
    """Verify URL scheme, SHM/CUDA_IPC gating, KV offload sandbox, and handoff fail-closed rules."""
    llm = FakeLLM(disagg_backend="nixl", modalities=("image", "video"))
    caps = CapabilitiesBuilder(
        llm, model_name="m-sec", enable_shm=False, enable_cuda_ipc=False
    ).build()

    # file:// and bare paths rejected in MediaItem.url.
    for bad_url in ("file:///etc/passwd", "/etc/passwd", "ftp://example.com/a.jpg"):
        req_media = make_basic_request(
            mm=pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                media=[
                    pb.request_pb2.MediaItem(
                        modality=pb.common_pb2.MODALITY_IMAGE,
                        url=bad_url,
                    )
                ],
            )
        )
        err = validate_request(req_media, caps)
        assert err is not None
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT

    # Unnegotiated shm and cuda_ipc rejected in validate_request.
    req_shm = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(
                    path="image.pixel_values",
                    tensor=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[2],
                        shm=pb.common_pb2.ShmLocation(name="seg_ok", offset=0, size=8),
                    ),
                )
            ],
        )
    )
    err_shm = validate_request(req_shm, caps)
    assert err_shm is not None and err_shm.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    req_ipc = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(
                    path="image.pixel_values",
                    tensor=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[2],
                        cuda_ipc=pb.common_pb2.CudaIpcLocation(
                            mem_handle=b"\x01" * 64, offset=0, size=8
                        ),
                    ),
                )
            ],
        )
    )
    err_ipc = validate_request(req_ipc, caps)
    assert err_ipc is not None and err_ipc.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    # kv.retention.transfer_mode GDS / POSIX_DEBUG_FALLBACK & arbitrary directory rejected.
    req_kv_dir = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory=str(tmp_path),
            )
        )
    )
    err_kv = validate_request(req_kv_dir, caps, allowed_kv_offload_dir=None)
    assert err_kv is not None
    # Contained subdir allowed when allowed_kv_offload_dir configured.
    sub = tmp_path / "allowed"
    sub.mkdir()
    req_kv_ok = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory=str(sub),
            )
        )
    )
    assert validate_request(req_kv_ok, caps, allowed_kv_offload_dir=str(tmp_path)) is None
    # Escape outside allowed_kv_offload_dir rejected.
    req_kv_esc = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory="/etc",
            )
        )
    )
    assert validate_request(req_kv_esc, caps, allowed_kv_offload_dir=str(tmp_path)) is not None

    # Non-empty mac when INTEGRITY_SCHEME_NONE rejected fail-closed.
    kv_h = pb.disagg_pb2.KvHandoff(disagg_request_id=99, ctx_endpoint="127.0.0.1:8000")
    req_mac = make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=99,
            handoff=pb.disagg_pb2.SignedHandoff(
                handoff_bytes=kv_h.SerializeToString(), key_id="k1", mac=b"forged"
            ),
        ),
    )
    err_mac = validate_request(req_mac, caps)
    assert err_mac is not None and err_mac.code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID

    # GENERATION_ONLY falls back to dp.schedule_style when handoff.schedule_style is UNSPECIFIED.
    req_gen = make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=99,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_h.SerializeToString()),
        ),
    )
    assert validate_request(req_gen, caps) is None
    mapped_gen = map_request(req_gen, caps)
    assert mapped_gen.disaggregated_params is not None
    assert int(mapped_gen.disaggregated_params.schedule_style) == 1


def test_multimodal_mode_isolation_and_engine_url_scheme_rejection() -> None:
    """PREPROCESSED rejects mm.media, MEDIA rejects preprocessed fields, and engine rejects non-http(s) URLs."""
    from tensorrt_llm.grpc.engine.request_mapper import MappedMultimodalInput
    from tensorrt_llm.grpc.engine.session_servicer import _decode_media_items_for_llm

    llm = FakeLLM(modalities=("image", "video"))
    caps = CapabilitiesBuilder(llm, model_name="m-mm").build()

    # PREPROCESSED with mm.media must be rejected in validate_request.
    req_preproc_with_media = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    url="file:///etc/passwd",
                )
            ],
        )
    )
    err = validate_request(req_preproc_with_media, caps)
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "mm.media"

    # Even if map_request is called directly, PREPROCESSED ignores mm.media.
    mapped_preproc = map_request(req_preproc_with_media, caps)
    assert mapped_preproc.multimodal_input is not None
    assert mapped_preproc.multimodal_input.media_items == []

    # MEDIA with embeddings, model_inputs, items, or item_metadata must be rejected.
    inline_tensor = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[1],
        inline_bytes=b"\x00\x00\x00\x00",
    )
    for extra_kw in (
        {"embeddings": [pb.request_pb2.PrecomputedEmbedding(item_index=0, tensor=inline_tensor)]},
        {"model_inputs": [pb.request_pb2.ModelInput(path="image.pv", tensor=inline_tensor)]},
        {"items": [pb.request_pb2.MultimodalItem(hash=b"\x01" * 32, position=0, length=1)]},
        {
            "item_metadata": pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)]
            )
        },
    ):
        req_media_mixed = make_basic_request(
            mm=pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                **extra_kw,
            )
        )
        err_m = validate_request(req_media_mixed, caps)
        assert err_m is not None
        assert err_m.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT

        # Direct map_request in MEDIA mode ignores preprocessed fields.
        mapped_m = map_request(req_media_mixed, caps)
        assert mapped_m.multimodal_input is not None
        assert mapped_m.multimodal_input.embeddings == {}
        assert mapped_m.multimodal_input.model_inputs == {}
        assert mapped_m.multimodal_input.items == []
        assert mapped_m.multimodal_input.item_metadata is None

    # _decode_media_items_for_llm rejects any non-http(s) URL on engine side.
    for bad_url in ("file:///etc/passwd", "/etc/passwd", "ftp://example.com/a.jpg", ""):
        mm_bad = MappedMultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            media_items=[
                {
                    "modality": "image",
                    "source_kind": "url",
                    "source": bad_url,
                    "mime_type": "image/jpeg",
                    "uuid": None,
                    "placeholder_index": 0,
                }
            ],
        )
        with pytest.raises(ValueError, match="only http/https media URLs are permitted"):
            run_async(_decode_media_items_for_llm(mm_bad, llm))

    # Malformed SHM traversal name in validate_request returns INVALID_ARGUMENT.
    caps_shm = CapabilitiesBuilder(llm, model_name="m-shm", enable_shm=True).build()
    req_bad_shm = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(
                    path="image.pv",
                    tensor=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[2],
                        shm=pb.common_pb2.ShmLocation(name="../etc/passwd", offset=0, size=8),
                    ),
                )
            ],
        )
    )
    err_shm = validate_request(req_bad_shm, caps_shm)
    assert err_shm is not None
    assert err_shm.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT


def _import_real_sampling_params(monkeypatch: pytest.MonkeyPatch) -> type[object]:
    """Import real SamplingParams even on CPU runners without torch/pydantic/bindings."""
    try:
        from tensorrt_llm.sampling_params import SamplingParams as RealSamplingParams

        return RealSamplingParams
    except (ImportError, ModuleNotFoundError):
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = object  # type: ignore[attr-defined]
        pydantic_stub = types.ModuleType("pydantic")

        class _BaseModel:
            pass

        pydantic_stub.BaseModel = _BaseModel  # type: ignore[attr-defined]
        strenum_stub = types.ModuleType("strenum")

        class _StrEnum(str, enum.Enum):
            pass

        strenum_stub.StrEnum = _StrEnum  # type: ignore[attr-defined]
        bindings_pkg = types.ModuleType("tensorrt_llm.bindings")
        executor_stub = types.ModuleType("tensorrt_llm.bindings.executor")
        executor_stub.SamplingConfig = object  # type: ignore[attr-defined]
        executor_stub.OutputConfig = object  # type: ignore[attr-defined]
        executor_stub.GuidedDecodingParams = object  # type: ignore[attr-defined]
        bindings_pkg.executor = executor_stub  # type: ignore[attr-defined]
        logger_stub = types.ModuleType("tensorrt_llm.logger")
        logger_stub.logger = logging.getLogger("test_sampling_params")  # type: ignore[attr-defined]

        for mod_name, mod_obj in (
            ("torch", torch_stub),
            ("pydantic", pydantic_stub),
            ("strenum", strenum_stub),
            ("tensorrt_llm.bindings", bindings_pkg),
            ("tensorrt_llm.bindings.executor", executor_stub),
            ("tensorrt_llm.logger", logger_stub),
        ):
            if mod_name not in sys.modules:
                monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        monkeypatch.delitem(sys.modules, "tensorrt_llm.sampling_params", raising=False)
        sp_mod = importlib.import_module("tensorrt_llm.sampling_params")
        return sp_mod.SamplingParams


def test_multi_token_stop_and_bad_words_produce_native_sampling_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-token stop/bad words produce real SamplingParams without stop=[''] validation errors."""
    real_sp_cls = _import_real_sampling_params(monkeypatch)

    llm = FakeLLM()
    caps = build_capabilities(llm)
    req = make_basic_request(
        stop=pb.request_pb2.StopParams(
            end_id=2,
            max_tokens=16,
            sequences=[
                pb.common_pb2.TokenSeq(tokens=[9]),
                pb.common_pb2.TokenSeq(tokens=[10, 11]),
                pb.common_pb2.TokenSeq(tokens=[12, 13, 14]),
            ],
            bad_sequences=[
                pb.common_pb2.TokenSeq(tokens=[20]),
                pb.common_pb2.TokenSeq(tokens=[21, 22]),
            ],
        )
    )
    assert validate_request(req, caps) is None
    mapped = map_request(req, caps)
    sp = mapped.sampling_params
    assert isinstance(sp, real_sp_cls)
    assert sp.stop is None
    assert sp.bad is None
    assert sp._get_stop_words() == [[9], [10, 11], [12, 13, 14]]
    assert sp._get_bad_words() == [[20], [21, 22]]

    # Genuine validation error in SamplingParams must propagate instead of silently falling back.
    from tensorrt_llm.grpc.engine.request_mapper import _try_make_native_sampling_params

    with pytest.raises(ValueError, match="temperature"):
        _try_make_native_sampling_params(max_tokens=8, temperature=-1.0)


def test_subagent_affinity_unconditional_validation_rules() -> None:
    """Trusted-channel subagent_affinity_id enforces non-empty trimmed IDs and PHASE_CONTEXT_ONLY."""
    llm = FakeLLM(disagg_backend="nixl", enable_attention_dp=True)
    caps = build_capabilities(llm)

    # Valid CONTEXT_ONLY request with trimmed parent_id and conversation_id passes without HMAC.
    req_ok = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=101,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
        sched=pb.request_pb2.SchedulingParams(
            conversation_id="child-1",
            subagent_affinity_id="parent-1",
        ),
    )
    assert validate_request(req_ok, caps) is None
    mapped = map_request(req_ok, caps)
    assert mapped.scheduling_params.subagent_affinity_id == "parent-1"
    assert mapped.conversation_params.conversation_id == "child-1"

    # 1) Empty or untrimmed subagent_affinity_id rejected.
    for bad_parent in ("", "   ", " parent-1", "parent-1 "):
        req_bad_parent = make_basic_request(
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            disagg=pb.request_pb2.DisaggParams(
                request_id=102,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            ),
            sched=pb.request_pb2.SchedulingParams(
                conversation_id="child-1",
                subagent_affinity_id=bad_parent,
            ),
        )
        err = validate_request(req_bad_parent, caps)
        assert err is not None
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert err.field == "sched.subagent_affinity_id"

    # 2) Missing, empty, or untrimmed conversation_id rejected.
    for bad_conv in (None, "", "   ", " child-1", "child-1 "):
        sched_kw: dict[str, str] = {"subagent_affinity_id": "parent-1"}
        if bad_conv is not None:
            sched_kw["conversation_id"] = bad_conv
        req_bad_conv = make_basic_request(
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            disagg=pb.request_pb2.DisaggParams(
                request_id=103,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            ),
            sched=pb.request_pb2.SchedulingParams(**sched_kw),
        )
        err = validate_request(req_bad_conv, caps)
        assert err is not None
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert err.field == "sched.conversation_id"

    # 3) Non-CONTEXT_ONLY phase rejected.
    req_agg = make_basic_request(
        phase=pb.common_pb2.PHASE_AGGREGATED,
        sched=pb.request_pb2.SchedulingParams(
            conversation_id="child-1",
            subagent_affinity_id="parent-1",
        ),
    )
    err = validate_request(req_agg, caps)
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "sched.subagent_affinity_id"


def test_ignore_eos_with_stop_sequences_preserves_stop_words_and_pad_id() -> None:
    """ignore_eos=True with stop.sequences suppresses end_id (-1) without clearing stop_words."""
    llm = FakeLLM()
    caps = build_capabilities(llm)

    # Case 1: ignore_eos=True + stop.sequences -> SamplingParams(end_id=-1, ignore_eos=False, pad_id=orig)
    req_both = make_basic_request(
        stop=pb.request_pb2.StopParams(
            end_id=2,
            max_tokens=16,
            ignore_eos=True,
            sequences=[
                pb.common_pb2.TokenSeq(tokens=[9]),
                pb.common_pb2.TokenSeq(tokens=[10, 11]),
            ],
        )
    )
    assert validate_request(req_both, caps) is None
    mapped = map_request(req_both, caps)
    assert mapped.end_id == 2
    assert mapped.pad_id == 2
    assert mapped.ignore_eos is True
    assert mapped.stop_sequences == [[9], [10, 11]]
    assert mapped.sampling_params.end_id == -1
    assert mapped.sampling_params.pad_id == 2
    assert mapped.sampling_params.ignore_eos is False
    assert mapped.sampling_params.stop_token_ids == [9]
    assert mapped.sampling_params._stop_word_ids == [[10, 11]]

    # Case 2: ignore_eos=True WITHOUT stop.sequences keeps end_id and ignore_eos=True.
    req_only_ignore = make_basic_request(
        stop=pb.request_pb2.StopParams(
            end_id=2,
            pad_id=5,
            max_tokens=16,
            ignore_eos=True,
        )
    )
    mapped2 = map_request(req_only_ignore, caps)
    assert mapped2.sampling_params.end_id == 2
    assert mapped2.sampling_params.pad_id == 5
    assert mapped2.sampling_params.ignore_eos is True


def test_sampling_defaults_and_request_provided_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitted sampling fields get CAP-03 defaults without implicit greedy or suppressing gen_config."""
    real_sp_cls = _import_real_sampling_params(monkeypatch)

    llm = FakeLLM()
    caps = build_capabilities(llm)

    # 1) Request with req.sampling completely omitted -> defaults populated, not greedy, provided=set().
    req_no_sampling = make_basic_request()
    assert not req_no_sampling.HasField("sampling")
    mapped_omitted = map_request(req_no_sampling, caps)
    sp_omitted = mapped_omitted.sampling_params
    assert isinstance(sp_omitted, real_sp_cls)
    assert sp_omitted.temperature == pytest.approx(1.0)
    assert sp_omitted.top_p == pytest.approx(1.0)
    assert sp_omitted.top_k == 0
    assert sp_omitted._greedy_decoding is False
    assert sp_omitted._request_provided_fields == frozenset()
    # generation_config="auto" must still be able to override the materialized defaults.
    sp_omitted._apply_generation_config_defaults({"temperature": 0.6, "top_p": 0.9, "top_k": 20})
    assert sp_omitted.temperature == pytest.approx(0.6)
    assert sp_omitted.top_p == pytest.approx(0.9)
    assert sp_omitted.top_k == 20

    # 2) Default OpenAI n > 1 request (temperature/top_p/top_k omitted) must succeed (not fail greedy check).
    req_n2 = make_basic_request(sampling=pb.request_pb2.SamplingParams(num_sequences=2))
    assert validate_request(req_n2, caps) is None
    mapped_n2 = map_request(req_n2, caps)
    sp_n2 = mapped_n2.sampling_params
    assert isinstance(sp_n2, real_sp_cls)
    assert sp_n2.n == 2 and sp_n2.best_of == 2
    assert sp_n2._greedy_decoding is False
    assert sp_n2._request_provided_fields == frozenset()

    # 3) Explicit wire fields (including repetition_penalty / min_p) are preserved against generation_config.
    req_explicit = make_basic_request(
        sampling=pb.request_pb2.SamplingParams(
            temperature=0.3,
            repetition_penalty=1.2,
            min_p=0.05,
        )
    )
    sp_explicit = map_request(req_explicit, caps).sampling_params
    assert sp_explicit._request_provided_fields == frozenset(
        {"temperature", "repetition_penalty", "min_p"}
    )
    sp_explicit._apply_generation_config_defaults(
        {"temperature": 0.8, "top_p": 0.95, "repetition_penalty": 1.05, "min_p": 0.1}
    )
    assert sp_explicit.temperature == pytest.approx(0.3)
    assert sp_explicit.repetition_penalty == pytest.approx(1.2)
    assert sp_explicit.min_p == pytest.approx(0.05)
    assert sp_explicit.top_p == pytest.approx(0.95)


def test_default_admin_capabilities_all_false_and_time_breakdown_gated() -> None:
    """CAP-19 AdminCapabilities default all False; CAP-08 time_breakdown tracks return_perf_metrics."""
    llm = FakeLLM(enable_admin=True)
    assert llm.args.return_perf_metrics is False
    caps = build_capabilities(llm)

    assert caps.admin.profile is False
    assert caps.admin.sleep_wakeup is False
    assert caps.admin.update_weights is False
    assert caps.admin.reset_prefix_cache is False
    assert caps.admin.truncate_kv is False
    assert caps.admin.memory_status is False
    assert caps.admin.memory_report is False

    assert caps.metrics.time_breakdown is False
    assert caps.metrics.forced_perf is False

    # Requesting time_breakdown when disabled returns UNSUPPORTED.
    req_tb = make_basic_request(
        output=pb.request_pb2.OutputOptions(
            metrics=pb.request_pb2.MetricsRequest(time_breakdown=True)
        )
    )
    err = validate_request(req_tb, caps)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err.field == "output.metrics.time_breakdown"

    # video.fps in CAP-20 mm.io is F64 so both float (2.0 / 0.5) and int (2) fps pass.
    from tensorrt_llm.grpc.engine.capabilities import _DEFAULT_MM_IO_KEYS

    mm_io_kinds = {key: kind for _mod, key, kind in _DEFAULT_MM_IO_KEYS}
    assert mm_io_kinds["video.fps"] == pb.common_pb2.TYPED_VALUE_KIND_F64

    # Standard mm.io keys are registered automatically when multimodal modalities exist.
    mm_io_ext_kinds = {
        k.key: int(k.kind)
        for ns in caps.ext.namespaces
        if ns.ext_namespace == "mm.io"
        for k in ns.keys
    }
    req_mm_io = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            io_options=wire_codec.dict_to_typed_extension(
                "mm.io",
                {"video.num_frames": 8, "video.fps": 2, "video.extract_audio": True},
                key_kinds=mm_io_ext_kinds,
            ),
        )
    )
    assert validate_request(req_mm_io, caps) is None
    req_mm_io_float = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            io_options=wire_codec.dict_to_typed_extension(
                "mm.io",
                {"video.fps": 0.5},
                key_kinds=mm_io_ext_kinds,
            ),
        )
    )
    assert validate_request(req_mm_io_float, caps) is None


def test_forced_perf_enables_server_time_breakdown_when_supported() -> None:
    """When CAP-08 advertises forced_perf=True and time_breakdown=True, map_request enables want_time_breakdown."""
    llm = FakeLLM()
    llm.args.return_perf_metrics = True
    caps = build_capabilities(llm)
    assert caps.metrics.forced_perf is True
    assert caps.metrics.time_breakdown is True

    req = make_basic_request()
    mapped = map_request(req, caps)
    assert mapped.want_perf is True
    assert mapped.want_time_breakdown is True


def test_timedelta_to_us_float_seconds_precision() -> None:
    """_timedelta_to_us converts float seconds to exact microseconds without truncating to int seconds."""
    from datetime import timedelta

    from tensorrt_llm.grpc.engine._output_builder import _timedelta_to_us

    assert _timedelta_to_us(0.00125) == 1250
    assert _timedelta_to_us(1.5) == 1_500_000
    assert _timedelta_to_us(0.0) == 0
    assert _timedelta_to_us(timedelta(seconds=0.0025)) == 2500
    assert _timedelta_to_us(42) == 42
    assert _timedelta_to_us(-0.5) is None
    assert _timedelta_to_us(float("nan")) is None
    assert _timedelta_to_us(float("inf")) is None
    assert _timedelta_to_us(True) is None
    assert _timedelta_to_us(None) is None


def test_symlinked_lora_path_outside_allowed_dir_rejected_consistently(tmp_path: Path) -> None:
    """Symlinked LoRA path escaping allowed_lora_dir is rejected by validate_request and check_path_conflict."""
    allowed_dir = tmp_path / "allowed_loras"
    inside_dir = allowed_dir / "adapter_v1"
    inside_dir.mkdir(parents=True)
    inside_symlink = allowed_dir / "adapter_v1_link"
    inside_symlink.symlink_to(inside_dir)

    outside_dir = tmp_path / "outside_loras"
    outside_dir.mkdir()
    escape_symlink = allowed_dir / "escape_link"
    escape_symlink.symlink_to(outside_dir)

    llm = FakeLLM(lora_max=4)
    caps = CapabilitiesBuilder(llm, model_name="m-lora-symlink").build()
    registry = LoraRegistry(max_loras=4, allowed_lora_dir=str(allowed_dir))
    registry.load(1, "v1", str(inside_dir))

    # 1) Symlink staying inside allowed_lora_dir pointing to the bound target matches without conflict.
    req_ok = make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=1, path=str(inside_symlink)))
    assert (
        validate_request(
            req_ok,
            caps,
            lora_registry=registry,
            allowed_lora_dir=str(allowed_dir),
        )
        is None
    )
    assert registry.check_path_conflict(1, str(inside_symlink)) is None

    # 2) Symlink escaping allowed_lora_dir is rejected in validate_request (both for an existing
    #    adapter_id and a brand-new adapter_id) and rejected/flagged by check_path_conflict.
    for adapter_id in (1, 2):
        req_escape = make_basic_request(
            lora=pb.request_pb2.LoraRef(adapter_id=adapter_id, path=str(escape_symlink))
        )
        err = validate_request(
            req_escape,
            caps,
            lora_registry=registry,
            allowed_lora_dir=str(allowed_dir),
        )
        assert err is not None
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert err.field == "lora.path"

    # check_path_conflict must also reject/flag the escaping symlink for bound adapter_id=1
    # (and does not mistakenly treat it as matching the bound path).
    conflict_msg = registry.check_path_conflict(1, str(escape_symlink))
    assert conflict_msg is not None

    # Direct registry.load with the escaping symlink must also raise ValueError.
    with pytest.raises(ValueError, match="allowed_lora_dir"):
        registry.load(2, "escape", str(escape_symlink))


def test_malformed_media_urls_and_whitespace_lora_dir_normalization() -> None:
    """Malformed IPv6/port/empty-host media URLs reject cleanly; blank allowed_lora_dir normalizes to None."""
    llm = FakeLLM(modalities=("image", "video"), lora_max=4)
    caps = CapabilitiesBuilder(llm, model_name="m-mm-url").build()

    bad_urls = [
        "http://[invalid",
        "https://example.com:99999/img.png",
        "http:///no-host.png",
        "http://example.com/a\x00b.png",
        "file:///etc/passwd",
    ]
    for bad_url in bad_urls:
        req = make_basic_request(
            mm=pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                media=[
                    pb.request_pb2.MediaItem(
                        modality=pb.common_pb2.MODALITY_IMAGE,
                        url=bad_url,
                    )
                ],
            )
        )
        err = validate_request(req, caps)
        assert err is not None, f"expected rejection for {bad_url!r}"
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
        assert err.field == "mm.media"

    # Valid http(s) URL passes syntax/scheme gate.
    ok_req = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    url="https://example.com:8443/img.png",
                )
            ],
        )
    )
    assert validate_request(ok_req, caps) is None

    # Blank/whitespace allowed_lora_dir normalizes to None consistently with env-var parsing.
    req_lora = make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=1, path="/loras/v1"))
    assert validate_request(req_lora, caps, allowed_lora_dir="   ") is None
