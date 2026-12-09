# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Capabilities (CAP-01..CAP-21), ParamDomain validation, and RequestMapper."""

from __future__ import annotations

import enum
import importlib
import importlib.util
import json
import logging
import sys
import types
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Protocol, runtime_checkable

import pytest
from google.protobuf.message import Message as ProtoMessage


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_executor_grpc_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("conftest.py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_local_conftest = _load_local_conftest()
FakeLLM = _local_conftest.FakeLLM
make_basic_request = _local_conftest.make_basic_request
run_async = _local_conftest.run_async

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import wire_codec  # noqa: E402
from tensorrt_llm.executor.grpc.blob_store import BlobStore  # noqa: E402
from tensorrt_llm.executor.grpc.capabilities import (  # noqa: E402
    CapabilitiesBuilder,
    build_capabilities,
    build_session_limits,
    collect_oov_mm_placeholder_token_ids,
    filter_capabilities_for_minor,
    get_unservable_generation_defaults,
    resolve_effective_session_blob_quota,
    validate_request,
)
from tensorrt_llm.executor.grpc.control_servicer import LoraRegistry  # noqa: E402
from tensorrt_llm.executor.grpc.request_mapper import map_request  # noqa: E402

pytestmark = pytest.mark.cpu_only


@runtime_checkable
class _ModelDumpable(Protocol):
    """Protocol for Pydantic-style objects exposing ``model_dump``."""

    def model_dump(self) -> dict[str, object]: ...


def _make_stub_module(name: str, **attrs: object) -> types.ModuleType:
    """Create a stub module populated with dynamic attributes."""
    mod = types.ModuleType(name)
    for attr_name, attr_value in attrs.items():
        setattr(mod, attr_name, attr_value)
    return mod


def _kv_hints_as_dict(kv_hints: object) -> dict[str, object]:
    """Normalize mapped ``kv_hints`` (plain dict or Pydantic model) into a dict."""
    assert kv_hints is not None
    if isinstance(kv_hints, dict):
        return kv_hints
    assert isinstance(kv_hints, _ModelDumpable)
    return kv_hints.model_dump()


def _copy_caps(caps: ProtoMessage) -> ProtoMessage:
    """Return a mutable deep copy of a ``Capabilities`` protobuf."""
    copied = pb.capabilities_pb2.Capabilities()
    copied.CopyFrom(caps)
    return copied


def _assert_rejected(
    req: ProtoMessage,
    caps: ProtoMessage,
    expected_code: int | tuple[int, ...],
    *,
    expected_field: str | None = None,
    expected_retry_scope: int | None = None,
    limits: ProtoMessage | None = None,
    blob_store: object | None = None,
    session_id: int = 0,
    lora_registry: object | None = None,
    active_disagg_ids: set[int] | None = None,
    negotiated_deliveries: Sequence[int] | None = None,
    allowed_kv_offload_dir: str | None = None,
    allowed_lora_dir: str | None = None,
    max_seq_len_counts_whole_sequence: bool = False,
    oov_mm_placeholder_token_ids: AbstractSet[int] | None = None,
    msg: str = "",
) -> ProtoMessage:
    """Assert that ``validate_request`` rejects ``req`` with the expected error metadata."""
    err = validate_request(
        req,
        caps,
        limits,
        blob_store=blob_store,
        session_id=session_id,
        lora_registry=lora_registry,
        active_disagg_ids=active_disagg_ids,
        negotiated_deliveries=negotiated_deliveries,
        allowed_kv_offload_dir=allowed_kv_offload_dir,
        allowed_lora_dir=allowed_lora_dir,
        max_seq_len_counts_whole_sequence=max_seq_len_counts_whole_sequence,
        oov_mm_placeholder_token_ids=oov_mm_placeholder_token_ids,
    )
    assert err is not None, msg or "expected request rejection"
    if isinstance(expected_code, tuple):
        assert err.code in expected_code, msg
    else:
        assert err.code == expected_code, msg
    if expected_field is not None:
        assert err.field == expected_field, msg
    if expected_retry_scope is not None:
        assert err.retry_scope == expected_retry_scope, msg
    return err


def _make_media_request(
    *,
    url: str | None = None,
    modality: int = pb.common_pb2.MODALITY_IMAGE,
    io_options: ProtoMessage | None = None,
    **extra_mm: object,
) -> ProtoMessage:
    """Build a ``MULTIMODAL_MODE_MEDIA`` request with optional media item or extra fields."""
    mm_kw: dict[str, object] = {"mode": pb.request_pb2.MULTIMODAL_MODE_MEDIA}
    if url is not None:
        mm_kw["media"] = [pb.request_pb2.MediaItem(modality=modality, url=url)]
    if io_options is not None:
        mm_kw["io_options"] = io_options
    mm_kw.update(extra_mm)
    return make_basic_request(mm=pb.request_pb2.MultimodalInput(**mm_kw))


def _make_preprocessed_request(
    *,
    handle: int = 1,
    model_inputs: list[ProtoMessage] | None = None,
    items: list[ProtoMessage] | None = None,
    item_metadata: ProtoMessage | None = None,
    media: list[ProtoMessage] | None = None,
) -> ProtoMessage:
    """Build a ``MULTIMODAL_MODE_PREPROCESSED`` request."""
    mm_kw: dict[str, object] = {"mode": pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED}
    if model_inputs is not None:
        mm_kw["model_inputs"] = model_inputs
    if items is not None:
        mm_kw["items"] = items
    if item_metadata is not None:
        mm_kw["item_metadata"] = item_metadata
    if media is not None:
        mm_kw["media"] = media
    return make_basic_request(handle=handle, mm=pb.request_pb2.MultimodalInput(**mm_kw))


def _make_tensor_model_input(
    path: str,
    *,
    dtype: int = pb.common_pb2.DTYPE_F32,
    shape: list[int] | None = None,
    **loc_kw: object,
) -> ProtoMessage:
    """Build a ``ModelInput`` wrapping a ``TensorRef`` at the given location."""
    return pb.request_pb2.ModelInput(
        path=path,
        tensor=pb.common_pb2.TensorRef(
            dtype=dtype,
            shape=shape if shape is not None else [2],
            **loc_kw,
        ),
    )


def _make_gen_only_request(
    handoff: ProtoMessage | bytes,
    *,
    request_id: int = 900,
    schedule_style: int | None = None,
    prefill_usage: ProtoMessage | None = None,
    **req_kw: object,
) -> ProtoMessage:
    """Build a ``PHASE_GENERATION_ONLY`` request carrying a signed or raw ``KvHandoff``."""
    if isinstance(handoff, bytes):
        signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=handoff)
    elif isinstance(handoff, pb.disagg_pb2.SignedHandoff):
        signed = handoff
    else:
        signed = pb.disagg_pb2.SignedHandoff(handoff_bytes=handoff.SerializeToString())
    disagg_kw: dict[str, object] = {"request_id": request_id, "handoff": signed}
    if schedule_style is not None:
        disagg_kw["schedule_style"] = schedule_style
    if prefill_usage is not None:
        disagg_kw["prefill_usage"] = prefill_usage
    return make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(**disagg_kw),
        **req_kw,
    )


def _lp_rank(val: object) -> tuple[float, int | None]:
    """Extract ``(logprob, rank)`` from either a dict entry or a logprob object."""
    if isinstance(val, dict):
        return float(val["logprob"]), val["rank"]
    return float(getattr(val, "logprob")), getattr(val, "rank")


def _build_disagg_mapper_caps() -> ProtoMessage:
    """Build disagg-enabled capabilities with CUDA IPC and sample additional outputs."""
    llm = FakeLLM(disagg_backend="nixl", max_seq_len=64, modalities=("image",))
    return CapabilitiesBuilder(
        llm,
        enable_cuda_ipc=True,
        additional_outputs=[
            pb.capabilities_pb2.AdditionalOutputSpec(
                name="h1",
                axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT,
                dtype=pb.common_pb2.DTYPE_F32,
            ),
            pb.capabilities_pb2.AdditionalOutputSpec(
                name="h2",
                axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION,
                dtype=pb.common_pb2.DTYPE_F32,
            ),
        ],
    ).build()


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

    # CAP-04 (PyExecutor admission requires beam_width == max_beam_width; top_p_decay disabled under beam)
    assert caps.beam.max_beam_width == 4
    assert caps.beam.beam_width.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
    assert list(caps.beam.beam_width.values) == [4]
    assert caps.beam.beam_width.default_value == 4
    assert caps.beam.width_array is True
    assert caps.sampling.top_p_decay.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert caps.sampling.top_p_min.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert caps.sampling.top_p_reset_ids.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED

    # CAP-05
    assert caps.stop.max_sequences == 64
    assert caps.stop.bad_sequences is True
    assert caps.stop.max_bad_sequence_len == 128

    # CAP-06 (beam search restricts generation logprobs.max_top_k to 0)
    assert caps.logprobs.HasField("max_top_k")
    assert caps.logprobs.max_top_k == 0
    assert caps.logprobs.rank is True
    assert caps.logprobs.prompt.supported is True
    assert len(caps.logprobs.modes) == 2

    # CAP-07 (encoder_output stays False until RequestOutput exposes it)
    assert caps.outputs.context_logits is True
    assert caps.outputs.generation_logits is True
    assert caps.outputs.encoder_output is False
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

    # CAP-12 (image_routing_version; io_option_keys / processor_option_keys live in CAP-20 ext only)
    assert caps.mm.image_routing_version == 1
    assert pb.request_pb2.MULTIMODAL_MODE_MEDIA in caps.mm.modes
    assert pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED in caps.mm.modes
    assert pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB in caps.mm.media_sources
    assert "io_option_keys" not in caps.mm.DESCRIPTOR.fields_by_name
    assert "processor_option_keys" not in caps.mm.DESCRIPTOR.fields_by_name

    # CAP-13..14 (scheduling capabilities and KV cache / KV event discovery sources)
    assert caps.sched.priority.supported is True
    assert caps.sched.priority.effective is True
    assert caps.sched.dp_targeting is True
    assert caps.sched.agent_hierarchy is True
    assert caps.sched.subagent_affinity is True
    assert caps.sched.queue_age is False
    assert caps.disagg.queue_age is True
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

    # Minor 0 filter strips minor-1 multimodal image routing and KV event discovery sources.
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
    _assert_rejected(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(min_p=0.1)),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.min_p",
    )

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
    _assert_rejected(
        req_no_handle,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="handle",
        limits=limits,
    )

    req_handle_zero = make_basic_request(handle=0)
    assert req_handle_zero.HasField("handle") and req_handle_zero.handle == 0
    assert validate_request(req_handle_zero, caps, limits) is None

    # Missing stop.end_id -> INVALID_ARGUMENT
    _assert_rejected(
        pb.request_pb2.Request(handle=1, prompt_tokens=[1, 2], stop=pb.request_pb2.StopParams()),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="stop.end_id",
        limits=limits,
    )

    # Prompt >= max_seq_len -> CONTEXT_TOO_LONG
    _assert_rejected(
        make_basic_request(prompt_tokens=[1] * 64),
        caps,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        limits=limits,
    )

    # Disagg n>1 -> UNSUPPORTED_IN_DISAGG
    _assert_rejected(
        make_basic_request(
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            sampling=pb.request_pb2.SamplingParams(num_sequences=2),
            disagg=pb.request_pb2.DisaggParams(
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
            ),
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        limits=limits,
    )

    # CONTEXT_ONLY without schedule_style -> INVALID_ARGUMENT
    _assert_rejected(
        make_basic_request(
            phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
            disagg=pb.request_pb2.DisaggParams(),
        ),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="disagg.schedule_style",
        limits=limits,
    )

    # Duplicate active disagg_request_id -> ALREADY_EXISTS with RETRY_SCOPE_NEW_DISAGG_ID
    req_ctx_dup = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=123456,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    _assert_rejected(
        req_ctx_dup,
        caps,
        pb.common_pb2.ERROR_CODE_ALREADY_EXISTS,
        expected_retry_scope=pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID,
        limits=limits,
        active_disagg_ids={123456},
    )

    # Disagg unavailable when cache_transceiver_config is None
    caps_no_disagg = build_capabilities(FakeLLM(disagg_backend=None))
    _assert_rejected(
        req_ctx_dup,
        caps_no_disagg,
        pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE,
        limits=limits,
    )

    # Unregistered extension key -> UNSUPPORTED
    req_ext = _make_media_request(
        io_options=wire_codec.dict_to_typed_extension("mm.io", {"video.unknown": 1})
    )
    err_ext = _assert_rejected(
        req_ext,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        limits=limits,
    )
    assert "mm.io.video.unknown" in err_ext.field or err_ext.field == "mm.io"

    # Unregistered logits processor -> UNSUPPORTED
    _assert_rejected(
        make_basic_request(logits_processors=["does_not_exist"]),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="logits_processors",
        limits=limits,
    )

    # Unloaded LoRA without path -> LORA_NOT_LOADED; conflicting path -> LORA_CONFLICT
    _assert_rejected(
        make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=99)),
        caps,
        pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
        limits=limits,
        lora_registry=lora_reg,
    )
    _assert_rejected(
        make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=10, path="/tmp/different")),
        caps,
        pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
        limits=limits,
        lora_registry=lora_reg,
    )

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

    err_escape = _assert_rejected(
        make_basic_request(
            lora=pb.request_pb2.LoraRef(adapter_id=21, name="bad", path=str(outside_lora))
        ),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        limits=limits,
        lora_registry=lora_reg_sandbox,
    )
    assert "lora" in err_escape.field

    # Unknown protobuf field -> UNSUPPORTED
    # Tag 999 varint = ((999 << 3) | 0) = 7992 -> varint bytes b'\xb8\x3e\x01'
    raw_req = make_basic_request().SerializeToString() + b"\xb8\x3e\x01"
    req_unknown = pb.request_pb2.Request()
    req_unknown.ParseFromString(raw_req)
    _assert_rejected(
        req_unknown,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        limits=limits,
    )


def test_preprocessed_model_input_scalar_kinds_validation_and_mapping() -> None:
    """ModelInput supports scalar branches (bool, i64, f64, string) and maps them cleanly."""
    llm = FakeLLM(modalities=("image", "video"))
    caps = build_capabilities(llm)

    req_scalars = _make_preprocessed_request(
        handle=301,
        model_inputs=[
            pb.request_pb2.ModelInput(path="flag.use_aspect", bool_value=True),
            pb.request_pb2.ModelInput(path="meta.frame_count", i64_value=16),
            pb.request_pb2.ModelInput(path="meta.fps", f64_value=2.5),
            pb.request_pb2.ModelInput(path="meta.layout", string_value="grid"),
        ],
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
    caps_strict = _copy_caps(caps)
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

    req_wrong_kind = _make_preprocessed_request(
        handle=302,
        model_inputs=[
            pb.request_pb2.ModelInput(path="meta.frame_count", string_value="not-an-int"),
        ],
    )
    _assert_rejected(
        req_wrong_kind,
        caps_strict,
        (
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        ),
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
                encoder_output=False,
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

    def _custom_bias_proc(
        req_id: int, logits: object, token_ids: object, stream: object, client_id: object
    ) -> None:
        del req_id, logits, token_ids, stream, client_id

    assert (
        validate_request(req, caps, blob_store=store, session_id=7, lora_registry=lora_reg) is None
    )
    mapped = map_request(
        req,
        caps,
        blob_store=store,
        lora_registry=lora_reg,
        logits_processor_registry={"custom_bias": _custom_bias_proc},
        session_id=7,
    )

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
    hints_dict = _kv_hints_as_dict(mapped.kv_hints)
    assert hints_dict["message_id"] == "m1"
    assert hints_dict["top_extra"] == "kept"
    hint_actions = hints_dict["actions"]
    assert isinstance(hint_actions, list)
    assert hint_actions[0]["action_extra"] == 7
    if not isinstance(mapped.kv_hints, dict):
        assert mapped.kv_hints.message_id == "m1"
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
        _assert_rejected(
            _make_media_request(url=bad_url),
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        )

    # Unnegotiated shm and cuda_ipc rejected in validate_request.
    _assert_rejected(
        _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pixel_values",
                    shm=pb.common_pb2.ShmLocation(name="seg_ok", offset=0, size=8),
                )
            ]
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
    )
    _assert_rejected(
        _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pixel_values",
                    cuda_ipc=pb.common_pb2.CudaIpcLocation(
                        mem_handle=b"\x01" * 64, offset=0, size=8
                    ),
                )
            ]
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
    )

    # kv.retention.transfer_mode GDS / POSIX_DEBUG_FALLBACK & arbitrary directory rejected.
    def _kv_offload_req(directory: str) -> ProtoMessage:
        return make_basic_request(
            kv=pb.request_pb2.KvParams(
                retention=pb.request_pb2.KvRetention(
                    decode_priority=35,
                    transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                    directory=directory,
                )
            )
        )

    _assert_rejected(
        _kv_offload_req(str(tmp_path)),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="kv.retention.transfer_mode",
        allowed_kv_offload_dir=None,
    )
    # Contained subdir allowed when allowed_kv_offload_dir configured.
    sub = tmp_path / "allowed"
    sub.mkdir()
    assert (
        validate_request(_kv_offload_req(str(sub)), caps, allowed_kv_offload_dir=str(tmp_path))
        is None
    )
    # Escape outside allowed_kv_offload_dir rejected.
    _assert_rejected(
        _kv_offload_req("/etc"),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="kv.retention.directory",
        allowed_kv_offload_dir=str(tmp_path),
    )

    # Non-empty mac when INTEGRITY_SCHEME_NONE rejected fail-closed.
    kv_h = pb.disagg_pb2.KvHandoff(disagg_request_id=99, ctx_endpoint="127.0.0.1:8000")
    req_mac = _make_gen_only_request(
        pb.disagg_pb2.SignedHandoff(
            handoff_bytes=kv_h.SerializeToString(), key_id="k1", mac=b"forged"
        ),
        request_id=99,
    )
    _assert_rejected(req_mac, caps, pb.common_pb2.ERROR_CODE_HANDOFF_INVALID)

    # GENERATION_ONLY falls back to dp.schedule_style when handoff.schedule_style is UNSPECIFIED.
    req_gen = _make_gen_only_request(
        kv_h,
        request_id=99,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
    )
    assert validate_request(req_gen, caps) is None
    mapped_gen = map_request(req_gen, caps)
    assert mapped_gen.disaggregated_params is not None
    assert int(mapped_gen.disaggregated_params.schedule_style) == 1


def test_multimodal_mode_isolation_and_engine_url_scheme_rejection() -> None:
    """PREPROCESSED rejects mm.media, MEDIA rejects preprocessed fields, and engine rejects non-http(s) URLs."""
    from tensorrt_llm.executor.grpc.request_mapper import MappedMultimodalInput
    from tensorrt_llm.executor.grpc.session_servicer import _decode_media_items_for_llm

    llm = FakeLLM(modalities=("image", "video"))
    caps = CapabilitiesBuilder(llm, model_name="m-mm").build()

    # PREPROCESSED with mm.media must be rejected in validate_request.
    req_preproc_with_media = _make_preprocessed_request(
        media=[
            pb.request_pb2.MediaItem(
                modality=pb.common_pb2.MODALITY_IMAGE,
                url="file:///etc/passwd",
            )
        ]
    )
    _assert_rejected(
        req_preproc_with_media,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.media",
    )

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
        req_media_mixed = _make_media_request(**extra_kw)
        _assert_rejected(req_media_mixed, caps, pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)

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
        with pytest.raises(
            ValueError,
            match="only http/https media URLs are permitted|must be a non-empty NUL-free http/https URL",
        ):
            run_async(_decode_media_items_for_llm(mm_bad, llm))

    # Malformed SHM traversal name in validate_request returns INVALID_ARGUMENT.
    caps_shm = CapabilitiesBuilder(llm, model_name="m-shm", enable_shm=True).build()
    req_bad_shm = _make_preprocessed_request(
        model_inputs=[
            _make_tensor_model_input(
                "image.pv",
                shm=pb.common_pb2.ShmLocation(name="../etc/passwd", offset=0, size=8),
            )
        ]
    )
    _assert_rejected(req_bad_shm, caps_shm, pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)


def _import_real_sampling_params(monkeypatch: pytest.MonkeyPatch) -> type[object]:
    """Import real SamplingParams even on CPU runners without torch/pydantic/bindings.

    When stub dependencies are installed to import ``tensorrt_llm.sampling_params``,
    both ``sys.modules`` entries and parent package attribute bindings are scoped via
    ``monkeypatch`` so stub-bound modules cannot leak to subsequent tests.
    """
    try:
        from tensorrt_llm.sampling_params import SamplingParams as RealSamplingParams

        return RealSamplingParams
    except (ImportError, ModuleNotFoundError):

        class _BaseModel:
            pass

        class _StrEnum(str, enum.Enum):
            pass

        parent_pkg = sys.modules.get("tensorrt_llm")
        executor_stub = _make_stub_module(
            "tensorrt_llm.bindings.executor",
            SamplingConfig=object,
            OutputConfig=object,
            GuidedDecodingParams=object,
        )
        bindings_stub = _make_stub_module("tensorrt_llm.bindings", executor=executor_stub)
        logger_stub = _make_stub_module(
            "tensorrt_llm.logger", logger=logging.getLogger("test_sampling_params")
        )
        stubs = (
            ("torch", _make_stub_module("torch", Tensor=object)),
            ("pydantic", _make_stub_module("pydantic", BaseModel=_BaseModel)),
            ("strenum", _make_stub_module("strenum", StrEnum=_StrEnum)),
            ("tensorrt_llm.bindings", bindings_stub),
            ("tensorrt_llm.bindings.executor", executor_stub),
            ("tensorrt_llm.logger", logger_stub),
        )
        for mod_name, mod_obj in stubs:
            if sys.modules.get(mod_name) is None:
                monkeypatch.setitem(sys.modules, mod_name, mod_obj)
                if parent_pkg is not None and mod_name.startswith("tensorrt_llm."):
                    sub_attr = mod_name.split(".", 2)[1]
                    if mod_name == f"tensorrt_llm.{sub_attr}":
                        monkeypatch.setitem(vars(parent_pkg), sub_attr, mod_obj)

        # Remove any partially cached entry before importing against temporary stubs, then
        # register monkeypatch undo records AFTER import succeeds so monkeypatch.undo()
        # cleanly removes or restores both sys.modules and parent package attribute bindings.
        had_sp_mod = "tensorrt_llm.sampling_params" in sys.modules
        orig_sp_mod = sys.modules.get("tensorrt_llm.sampling_params")
        had_sp_attr = parent_pkg is not None and "sampling_params" in vars(parent_pkg)
        orig_sp_attr = (
            vars(parent_pkg).get("sampling_params")
            if (parent_pkg is not None and had_sp_attr)
            else None
        )

        sys.modules.pop("tensorrt_llm.sampling_params", None)
        if parent_pkg is not None and "sampling_params" in vars(parent_pkg):
            delattr(parent_pkg, "sampling_params")

        try:
            sp_mod = importlib.import_module("tensorrt_llm.sampling_params")
        except BaseException:
            sys.modules.pop("tensorrt_llm.sampling_params", None)
            if had_sp_mod and orig_sp_mod is not None:
                sys.modules["tensorrt_llm.sampling_params"] = orig_sp_mod
            if parent_pkg is not None:
                if had_sp_attr:
                    setattr(parent_pkg, "sampling_params", orig_sp_attr)
                elif "sampling_params" in vars(parent_pkg):
                    delattr(parent_pkg, "sampling_params")
            raise

        # Register clean rollback with monkeypatch:
        # temporarily restore the original pre-import state, then re-apply sp_mod through
        # monkeypatch.setitem(vars(parent_pkg), ...) rather than monkeypatch.setattr(parent_pkg, ...)
        # so pytest does not invoke tensorrt_llm.__getattr__ lazy import when recording undo state.
        sys.modules.pop("tensorrt_llm.sampling_params", None)
        if had_sp_mod and orig_sp_mod is not None:
            sys.modules["tensorrt_llm.sampling_params"] = orig_sp_mod
        monkeypatch.setitem(sys.modules, "tensorrt_llm.sampling_params", sp_mod)

        if parent_pkg is not None:
            pkg_dict = vars(parent_pkg)
            if had_sp_attr:
                pkg_dict["sampling_params"] = orig_sp_attr
            else:
                pkg_dict.pop("sampling_params", None)
            monkeypatch.setitem(pkg_dict, "sampling_params", sp_mod)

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
    assert sp._stop_word_ids is None
    assert sp._bad_word_ids is None
    assert sp._explicit_stop_word_ids == [[10, 11], [12, 13, 14]]
    assert sp._explicit_bad_word_ids == [[21, 22]]
    assert sp._get_stop_words() == [[9], [10, 11], [12, 13, 14]]
    assert sp._get_bad_words() == [[20], [21, 22]]

    # Stale string caches must not leak when stop/bad are cleared back to None.
    sp_reuse = real_sp_cls(stop="END", bad="BAD")
    sp_reuse._stop_word_ids = [[99, 100]]
    sp_reuse._bad_word_ids = [[77, 78]]
    sp_reuse.stop = None
    sp_reuse.bad = None
    assert sp_reuse._get_stop_words() == []
    assert sp_reuse._get_bad_words() == []

    # Genuine validation error in SamplingParams must propagate instead of silently falling back.
    from tensorrt_llm.executor.grpc.request_mapper import _try_make_native_sampling_params

    with pytest.raises(ValueError, match="temperature"):
        _try_make_native_sampling_params(max_tokens=8, temperature=-1.0)


def test_subagent_affinity_unconditional_validation_rules() -> None:
    """Trusted-channel subagent_affinity_id accepts trimmed CONTEXT_ONLY IDs and rejects other phases."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", enable_attention_dp=True))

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

    # Non-CONTEXT_ONLY phase rejected.
    req_agg = make_basic_request(
        phase=pb.common_pb2.PHASE_AGGREGATED,
        sched=pb.request_pb2.SchedulingParams(
            conversation_id="child-1",
            subagent_affinity_id="parent-1",
        ),
    )
    _assert_rejected(
        req_agg,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sched.subagent_affinity_id",
    )


@pytest.mark.parametrize(
    "bad_parent",
    ["", "   ", " parent-1", "parent-1 "],
    ids=["empty", "whitespace", "leading_space", "trailing_space"],
)
def test_subagent_affinity_invalid_parent_id_rejected(bad_parent: str) -> None:
    """Empty or untrimmed subagent_affinity_id is rejected on sched.subagent_affinity_id."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", enable_attention_dp=True))
    req = make_basic_request(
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
    _assert_rejected(
        req,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sched.subagent_affinity_id",
    )


@pytest.mark.parametrize(
    "bad_conv",
    [None, "", "   ", " child-1", "child-1 "],
    ids=["missing", "empty", "whitespace", "leading_space", "trailing_space"],
)
def test_subagent_affinity_invalid_conversation_id_rejected(bad_conv: str | None) -> None:
    """Missing, empty, or untrimmed conversation_id is rejected when subagent_affinity_id is set."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", enable_attention_dp=True))
    sched_kw: dict[str, str] = {"subagent_affinity_id": "parent-1"}
    if bad_conv is not None:
        sched_kw["conversation_id"] = bad_conv
    req = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=103,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
        sched=pb.request_pb2.SchedulingParams(**sched_kw),
    )
    _assert_rejected(
        req,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sched.conversation_id",
    )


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
    assert mapped.sampling_params._original_end_id == 2
    assert mapped.sampling_params.pad_id == 2
    assert mapped.sampling_params.ignore_eos is False
    assert mapped.sampling_params.stop_token_ids == [9]
    assert mapped.sampling_params._explicit_stop_word_ids == [[10, 11]]
    assert mapped.sampling_params._stop_word_ids is None

    # end_id=0 (falsy int) is preserved in _original_end_id as well.
    req_zero_eos = make_basic_request(
        stop=pb.request_pb2.StopParams(
            end_id=0,
            max_tokens=16,
            ignore_eos=True,
            sequences=[pb.common_pb2.TokenSeq(tokens=[9])],
        )
    )
    mapped_zero = map_request(req_zero_eos, caps)
    assert mapped_zero.sampling_params.end_id == -1
    assert mapped_zero.sampling_params._original_end_id == 0
    assert mapped_zero.sampling_params.pad_id == 0
    assert mapped_zero.sampling_params.ignore_eos is False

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
    assert mapped2.sampling_params._original_end_id is None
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
    _assert_rejected(
        make_basic_request(
            output=pb.request_pb2.OutputOptions(
                metrics=pb.request_pb2.MetricsRequest(time_breakdown=True)
            )
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.metrics.time_breakdown",
    )

    # video.fps in CAP-20 mm.io is F64 so both float (2.0 / 0.5) and int (2) fps pass.
    from tensorrt_llm.executor.grpc.capabilities import _DEFAULT_MM_IO_KEYS

    mm_io_kinds = {key: kind for _mod, key, kind in _DEFAULT_MM_IO_KEYS}
    assert mm_io_kinds["video.fps"] == pb.common_pb2.TYPED_VALUE_KIND_F64

    # Standard mm.io keys are registered automatically when multimodal modalities exist.
    mm_io_ext_kinds = {
        k.key: int(k.kind)
        for ns in caps.ext.namespaces
        if ns.ext_namespace == "mm.io"
        for k in ns.keys
    }
    req_mm_io = _make_media_request(
        io_options=wire_codec.dict_to_typed_extension(
            "mm.io",
            {"video.num_frames": 8, "video.fps": 2, "video.extract_audio": True},
            key_kinds=mm_io_ext_kinds,
        )
    )
    assert validate_request(req_mm_io, caps) is None
    req_mm_io_float = _make_media_request(
        io_options=wire_codec.dict_to_typed_extension(
            "mm.io",
            {"video.fps": 0.5},
            key_kinds=mm_io_ext_kinds,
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


@pytest.mark.parametrize(
    ("raw_value", "expected_us"),
    [
        (0.00125, 1250),
        (1.5, 1_500_000),
        (0.0, 0),
        (timedelta(seconds=0.0025), 2500),
        (42, 42),
        (-0.5, None),
        (float("nan"), None),
        (float("inf"), None),
        (True, None),
        (None, None),
    ],
)
def test_timedelta_to_us_float_seconds_precision(
    raw_value: object,
    expected_us: int | None,
) -> None:
    """_timedelta_to_us converts float seconds to exact microseconds without truncating to int seconds."""
    from tensorrt_llm.executor.grpc._output_builder import _timedelta_to_us

    assert _timedelta_to_us(raw_value) == expected_us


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
        _assert_rejected(
            make_basic_request(
                lora=pb.request_pb2.LoraRef(adapter_id=adapter_id, path=str(escape_symlink))
            ),
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="lora.path",
            lora_registry=registry,
            allowed_lora_dir=str(allowed_dir),
        )

    # check_path_conflict must also reject/flag the escaping symlink for bound adapter_id=1
    # (and does not mistakenly treat it as matching the bound path).
    conflict_msg = registry.check_path_conflict(1, str(escape_symlink))
    assert conflict_msg is not None

    # Direct registry.load with the escaping symlink must also raise ValueError.
    with pytest.raises(ValueError, match="allowed_lora_dir"):
        registry.load(2, "escape", str(escape_symlink))


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://[invalid",
        "https://example.com:99999/img.png",
        "http:///no-host.png",
        "http://example.com/a\x00b.png",
        "file:///etc/passwd",
    ],
    ids=["bad_ipv6", "port_out_of_range", "missing_host", "nul_byte", "file_scheme"],
)
def test_malformed_media_urls_rejected(bad_url: str) -> None:
    """Malformed IPv6, out-of-range port, empty-host, NUL, and file:// media URLs reject cleanly."""
    caps = CapabilitiesBuilder(
        FakeLLM(modalities=("image", "video"), lora_max=4), model_name="m-mm-url"
    ).build()
    _assert_rejected(
        _make_media_request(url=bad_url),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.media",
        msg=f"expected rejection for {bad_url!r}",
    )


def test_valid_media_url_and_whitespace_lora_dir_normalization() -> None:
    """Valid http(s) media URLs pass syntax/scheme checks and blank allowed_lora_dir normalizes to None."""
    caps = CapabilitiesBuilder(
        FakeLLM(modalities=("image", "video"), lora_max=4), model_name="m-mm-url"
    ).build()

    assert (
        validate_request(_make_media_request(url="https://example.com:8443/img.png"), caps) is None
    )

    # Blank/whitespace allowed_lora_dir normalizes to None consistently with env-var parsing.
    req_lora = make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=1, path="/loras/v1"))
    assert validate_request(req_lora, caps, allowed_lora_dir="   ") is None


def test_cap04_beam_domain_and_cap06_beam_logprobs_and_beam_width_array() -> None:
    """CAP-04 advertises VALUES{max_beam_width}; CAP-06 caps logprobs at 0 under beam; beam_width_array folds."""
    llm = FakeLLM(max_beam_width=4)
    caps = build_capabilities(llm)

    # CAP-04 VALUES{4} & top_p_decay/top_p_min/top_p_reset_ids disabled under beam.
    assert caps.beam.beam_width.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES
    assert list(caps.beam.beam_width.values) == [4]
    assert caps.beam.beam_width.default_value == 4
    assert caps.sampling.top_p_decay.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert caps.sampling.top_p_min.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert caps.sampling.top_p_reset_ids.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED

    # CAP-06 logprobs.max_top_k == 0 under beam search.
    assert caps.logprobs.HasField("max_top_k")
    assert caps.logprobs.max_top_k == 0

    # Omitting sampling or passing beam_width=2 (< max_beam_width=4) is rejected.
    _assert_rejected(
        make_basic_request(),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.beam_width",
    )
    _assert_rejected(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(beam_width=2)),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.beam_width",
    )

    # beam_width_array=[2, 4] folds effective beam_width to 4 (matching VALUES{4}) and maps cleanly.
    req_bwa = make_basic_request(
        sampling=pb.request_pb2.SamplingParams(beam_width_array=[2, 4]),
    )
    assert validate_request(req_bwa, caps) is None
    mapped_bwa = map_request(req_bwa, caps)
    assert mapped_bwa.beam_width == 4
    assert mapped_bwa.num_return_beams == 4
    assert mapped_bwa.sampling_params.use_beam_search is True
    assert mapped_bwa.sampling_params.best_of == 4
    assert mapped_bwa.sampling_params.n == 4
    assert mapped_bwa.sampling_params.beam_width_array == [2, 4]

    # beam_width_array=[2, 4] + num_sequences=2 rejected as beam + n>1 conflict.
    _assert_rejected(
        make_basic_request(
            sampling=pb.request_pb2.SamplingParams(beam_width_array=[2, 4], num_sequences=2),
        ),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sampling.num_sequences",
    )

    # beam_width_array whose max is 2 (< VALUES{4}) is rejected on sampling.beam_width.
    _assert_rejected(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(beam_width_array=[1, 2])),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.beam_width",
    )

    # Under beam search, output.logprobs=0 passes while output.logprobs=1 is rejected.
    req_lp0 = make_basic_request(
        sampling=pb.request_pb2.SamplingParams(beam_width=4),
        output=pb.request_pb2.OutputOptions(logprobs=0),
    )
    assert validate_request(req_lp0, caps) is None
    _assert_rejected(
        make_basic_request(
            sampling=pb.request_pb2.SamplingParams(beam_width=4),
            output=pb.request_pb2.OutputOptions(logprobs=1),
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.logprobs",
    )

    # Non-beam engine retains logprobs.max_top_k == 100 and supports top_p_decay.
    caps_no_beam = build_capabilities(FakeLLM(max_beam_width=1))
    assert caps_no_beam.logprobs.max_top_k == 100
    assert caps_no_beam.sampling.top_p_decay.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE


def test_cap07_cap09_and_speculative_decoding_capabilities() -> None:
    """CAP-07 defaults context_logits=True on TorchLlmArgs; one-model spec gates logits/procs/bad_words."""
    # Default FakeLLM has no gather_context_logits attr on args -> CAP-07 context_logits=True.
    llm_default = FakeLLM()
    assert not hasattr(llm_default.args, "gather_context_logits")
    caps_default = build_capabilities(llm_default)
    assert caps_default.outputs.context_logits is True
    assert caps_default.outputs.generation_logits is True
    assert caps_default.disagg.first_gen_logits is True
    assert list(caps_default.proc.registered_names) == ["custom_bias", "boost_json"]

    # One-model speculation disables context_logits, generation_logits, first_gen_logits, and proc names.
    llm_one = FakeLLM(enable_one_model_spec=True)
    caps_one = build_capabilities(llm_one)
    assert caps_one.outputs.context_logits is False
    assert caps_one.outputs.generation_logits is False
    assert caps_one.disagg.first_gen_logits is False
    assert list(caps_one.proc.registered_names) == []
    assert caps_one.stop.bad_sequences is False
    assert caps_one.stop.max_bad_sequence_len == 0

    # One-model spec with fused advanced sampling + enable_penalty=True unlocks min_p, penalties, and
    # bad_sequences capped at 16 tokens (and max_draft_len=None falls back to num_nextn_predict_layers).
    llm_one_pen = FakeLLM(enable_one_model_spec=True)
    llm_one_pen.args.speculative_config.max_draft_len = None
    llm_one_pen.args.speculative_config.num_nextn_predict_layers = 4
    llm_one_pen.args.speculative_config.advanced_sampling_mode.is_fused = True
    llm_one_pen.args.speculative_config.enable_penalty = True
    caps_one_pen = build_capabilities(llm_one_pen)
    assert caps_one_pen.spec.max_draft_len == 4
    assert caps_one_pen.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert (
        caps_one_pen.sampling.repetition_penalty.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    )
    assert caps_one_pen.sampling.logit_bias.supported is False
    assert caps_one_pen.sampling.logit_bias.max_entries == 0
    _assert_rejected(
        make_basic_request(
            sampling=pb.request_pb2.SamplingParams(
                logit_bias=[pb.request_pb2.LogitBias(token_id=1, bias=0.5)]
            )
        ),
        caps_one_pen,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.logit_bias",
    )
    assert caps_one_pen.stop.bad_sequences is True
    assert caps_one_pen.stop.max_bad_sequence_len == 16

    # Bad word length <= 16 passes, length 17 rejected by max_bad_sequence_len.
    req_bw_ok = make_basic_request(
        stop=pb.request_pb2.StopParams(
            end_id=2,
            max_tokens=8,
            bad_sequences=[pb.common_pb2.TokenSeq(tokens=[5] * 16)],
        )
    )
    assert validate_request(req_bw_ok, caps_one_pen) is None
    _assert_rejected(
        make_basic_request(
            stop=pb.request_pb2.StopParams(
                end_id=2,
                max_tokens=8,
                bad_sequences=[pb.common_pb2.TokenSeq(tokens=[5] * 17)],
            )
        ),
        caps_one_pen,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="stop.bad_sequences",
    )

    # NGRAM drafter maps to TWO_MODEL and disables top_p_decay/top_p_min/top_p_reset_ids.
    llm_ngram = FakeLLM()
    llm_ngram.args.speculative_config = types.SimpleNamespace(
        mode="ngram",
        max_draft_len=5,
    )
    caps_ngram = build_capabilities(llm_ngram)
    assert caps_ngram.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_TWO_MODEL
    assert caps_ngram.spec.max_draft_len == 5
    assert caps_ngram.sampling.top_p_decay.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert caps_ngram.sampling.top_p_min.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert (
        caps_ngram.sampling.top_p_reset_ids.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    )

    # SAVE_HIDDEN_STATES maps to SPECULATIVE_MODE_NONE with max_draft_len=0.
    llm_shs = FakeLLM()
    llm_shs.args.speculative_config = types.SimpleNamespace(
        mode="save_hidden_states",
        max_draft_len=4,
    )
    caps_shs = build_capabilities(llm_shs)
    assert caps_shs.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_NONE
    assert caps_shs.spec.max_draft_len == 0


def test_cap14_kv_events_discovery_hash_algo_and_image_routing() -> None:
    """CAP-14 resolves endpoint_addr (IPv4/IPv6), streaming vs buffered mode/hash_algo, and VLM routing."""
    # 1) Buffered mode (kv_events_streaming=False): KV_EVENTS_MODE_BOTH, buffer_max=1024, auto -> v1_block_key.
    llm_buf = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    caps_buf = build_capabilities(llm_buf)
    assert caps_buf.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH
    assert caps_buf.kv.events.buffer_max == 1024
    assert caps_buf.kv.hash_algo == "v1_block_key"

    # Explicit kv_cache_event_hash_algo in buffered V2 mode is preserved.
    llm_buf.args.kv_cache_config.kv_cache_event_hash_algo = "v2_sha256_64"
    assert build_capabilities(llm_buf).kv.hash_algo == "v2_sha256_64"

    # 2) Streaming mode (kv_events_streaming=True): KV_EVENTS_MODE_NONE, buffer_max=0, hash_algo=v2_sha256_64,
    #    and discovery endpoint_addr (both IPv4 and IPv6) resolves into KvEventSourceInfo.endpoint.
    llm_stream = FakeLLM(kv_events_enabled=True, kv_events_streaming=True, disagg_backend=None)
    llm_stream._executor.get_openengine_discovery = lambda: {
        "sources": [
            {
                "transport": "zmq",
                "encoding": "msgpack",
                "schema_version": 1,
                "endpoint_addr": {"protocol": "tcp", "host": "10.0.0.5", "port": 5557},
                "topic": "kv",
                "data_parallel_rank": 0,
            },
            {
                "transport": "zmq",
                "encoding": "msgpack",
                "schema_version": 1,
                "endpoint_addr": {"protocol": "tcp", "host": "2001:db8::1", "port": 5558},
                "topic": "kv",
                "dp_rank": 1,
            },
        ]
    }
    caps_stream = build_capabilities(llm_stream)
    assert caps_stream.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_NONE
    assert caps_stream.kv.events.buffer_max == 0
    assert caps_stream.kv.hash_algo == "v2_sha256_64"
    assert len(caps_stream.kv.events.sources) == 2
    assert caps_stream.kv.events.sources[0].endpoint == "tcp://10.0.0.5:5557"
    assert caps_stream.kv.events.sources[0].dp_rank == 0
    assert caps_stream.kv.events.sources[1].endpoint == "tcp://[2001:db8::1]:5558"
    assert caps_stream.kv.events.sources[1].dp_rank == 1

    # 3) Empty cache_transceiver_config(backend=None) means disagg disabled; _image_routing_version uses
    #    top-level class model_type for composite VLM configs and requires publisher=="zmq".
    class _CompositeQwen3VlConfig:
        model_type = "qwen3_vl"

        def __init__(self) -> None:
            # Simulates an HF composite config whose __getattr__ delegates to text_config.
            self.text_config = types.SimpleNamespace(model_type="qwen3")

    llm_vlm = FakeLLM(
        disagg_backend=None,
        modalities=("image", "video"),
        kv_events_enabled=True,
        kv_events_streaming=True,
    )
    llm_vlm.image_routing_version = None  # Let CapabilitiesBuilder compute from config.
    llm_vlm.args.cache_transceiver_config = types.SimpleNamespace(backend=None)
    llm_vlm._hf_model_config = _CompositeQwen3VlConfig()
    caps_vlm = build_capabilities(llm_vlm)
    assert caps_vlm.disagg.transfer_backend == ""
    assert list(caps_vlm.disagg.phases) == [pb.common_pb2.PHASE_AGGREGATED]
    assert caps_vlm.mm.image_routing_version == 1

    # Switching publisher away from "zmq" disables image_routing_version.
    llm_vlm.args.kv_cache_config.kv_events_config.publisher = "null"
    assert build_capabilities(llm_vlm).mm.image_routing_version == 0


def test_cap18_trace_otlp_endpoint_and_cap19_admin_pairing() -> None:
    """CAP-18 tracks otlp_traces_endpoint; CAP-19 requires paired methods and supports real LLM paths."""
    llm_no_trace = FakeLLM(otlp_traces_endpoint=None)
    assert build_capabilities(llm_no_trace).trace.engine_spans is False

    llm_trace = FakeLLM(otlp_traces_endpoint="http://127.0.0.1:4318")
    assert build_capabilities(llm_trace).trace.engine_spans is True

    # CAP-19: missing stop_profile disables profile (all() pairing).
    llm_half_prof = FakeLLM(enable_admin=True)
    delattr(llm_half_prof, "stop_profile")
    caps_half = CapabilitiesBuilder(
        llm_half_prof,
        admin_capabilities={"profile": True, "sleep_wakeup": True},
    ).build()
    assert caps_half.admin.profile is False
    assert caps_half.admin.sleep_wakeup is True

    # CAP-19: release+resume without sleep_config disables sleep_wakeup.
    llm_no_sleep_cfg = FakeLLM(enable_admin=True)
    llm_no_sleep_cfg.args.sleep_config = None
    caps_no_sleep = CapabilitiesBuilder(
        llm_no_sleep_cfg,
        admin_capabilities={"sleep_wakeup": True},
    ).build()
    assert caps_no_sleep.admin.sleep_wakeup is False

    # CAP-19: update_weights/reset_prefix_cache via collective_rpc+ray_worker_extension_cls,
    # and truncate_kv via executor.resource_governor_queue even without direct methods.
    llm_indirect = FakeLLM(enable_admin=True)
    for attr in ("update_weights", "reset_prefix_cache", "truncate_kv_cache"):
        delattr(llm_indirect, attr)
    caps_indirect = CapabilitiesBuilder(
        llm_indirect,
        admin_capabilities={
            "update_weights": True,
            "reset_prefix_cache": True,
            "truncate_kv": True,
        },
    ).build()
    assert caps_indirect.admin.update_weights is True
    assert caps_indirect.admin.reset_prefix_cache is True
    assert caps_indirect.admin.truncate_kv is True

    # Clearing ray_worker_extension_cls and resource_governor_queue turns those off.
    llm_indirect.args.ray_worker_extension_cls = None
    llm_indirect._executor.resource_governor_queue = None
    caps_disabled = CapabilitiesBuilder(
        llm_indirect,
        admin_capabilities={
            "update_weights": True,
            "reset_prefix_cache": True,
            "truncate_kv": True,
        },
    ).build()
    assert caps_disabled.admin.update_weights is False
    assert caps_disabled.admin.reset_prefix_cache is False
    assert caps_disabled.admin.truncate_kv is False


@pytest.mark.parametrize(
    ("req_kw", "expected_field"),
    [
        ({"encoder_input_tokens": [100]}, "encoder_input_tokens"),
        ({"end_id": 100}, "stop.end_id"),
        ({"stop": pb.request_pb2.StopParams(end_id=2, pad_id=100)}, "stop.pad_id"),
        (
            {
                "stop": pb.request_pb2.StopParams(
                    end_id=2, sequences=[pb.common_pb2.TokenSeq(tokens=[1, 100])]
                )
            },
            "stop.sequences",
        ),
        (
            {
                "stop": pb.request_pb2.StopParams(
                    end_id=2, bad_sequences=[pb.common_pb2.TokenSeq(tokens=[1, 100])]
                )
            },
            "stop.bad_sequences",
        ),
    ],
    ids=["encoder_input_tokens", "end_id", "pad_id", "stop_sequences", "bad_sequences"],
)
def test_vocab_bounds_rejects_out_of_range_token_ids(
    req_kw: dict[str, object],
    expected_field: str,
) -> None:
    """Out-of-vocab token IDs are rejected across encoder inputs and stop/bad word fields."""
    caps = build_capabilities(
        FakeLLM(vocab_size=100, is_encoder_decoder=True, modalities=("image",))
    )
    limits = build_session_limits(capabilities=caps)
    _assert_rejected(
        make_basic_request(**req_kw),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field=expected_field,
        limits=limits,
        msg=f"expected vocab rejection on {expected_field}",
    )


def test_multimodal_none_preprocessed_and_tensor_ref_checks() -> None:
    """Validate MM NONE stray fields, PREPROCESSED invariants, and TensorRef metadata checks."""
    llm = FakeLLM(vocab_size=100, is_encoder_decoder=True, modalities=("image",))
    caps = build_capabilities(llm)
    limits = build_session_limits(capabilities=caps)

    # Stray MM fields under MULTIMODAL_MODE_NONE rejected.
    req_none_stray = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_NONE,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    url="https://example.com/a.png",
                )
            ],
        )
    )
    _assert_rejected(
        req_none_stray,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm",
        limits=limits,
    )

    # PREPROCESSED: mismatched run_positions / run_lengths rejected.
    req_runs = _make_preprocessed_request(
        items=[
            pb.request_pb2.MultimodalItem(
                hash=b"\x01" * 32,
                run_positions=[0, 5],
                run_lengths=[4],
            )
        ]
    )
    _assert_rejected(
        req_runs,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.items",
        limits=limits,
    )

    # PREPROCESSED: ModelInputSpec dtype & rank enforcement, plus TensorRef byte-length & BlobStore meta checks.
    caps_strict = _copy_caps(caps)
    caps_strict.mm.max_items = 2
    caps_strict.mm.model_input_names.append(
        pb.capabilities_pb2.ModelInputSpec(
            path="image.pv",
            kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR,
            dtype=pb.common_pb2.DTYPE_F32,
            rank=2,
        )
    )

    # Exceeding cap_mm.max_items rejected.
    req_too_many = _make_preprocessed_request(
        items=[
            pb.request_pb2.MultimodalItem(hash=bytes([i]) * 32, position=i, length=1)
            for i in range(3)
        ]
    )
    _assert_rejected(
        req_too_many,
        caps_strict,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.items",
        limits=limits,
    )

    # Wrong dtype or rank against ModelInputSpec rejected with UNSUPPORTED.
    _assert_rejected(
        _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pv",
                    dtype=pb.common_pb2.DTYPE_I32,
                    shape=[1, 2],
                    inline_bytes=b"\x00" * 8,
                )
            ]
        ),
        caps_strict,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        limits=limits,
    )
    _assert_rejected(
        _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pv",
                    dtype=pb.common_pb2.DTYPE_F32,
                    shape=[2],
                    inline_bytes=b"\x00" * 8,
                )
            ]
        ),
        caps_strict,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        limits=limits,
    )

    # Inline bytes size mismatch against shape*itemsize rejected.
    _assert_rejected(
        _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pv",
                    dtype=pb.common_pb2.DTYPE_F32,
                    shape=[1, 2],
                    inline_bytes=b"\x00" * 4,
                )
            ]
        ),
        caps_strict,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        limits=limits,
    )

    # BlobStore metadata-only lookup (get_blob_meta) validates size & digest without calling get_bytes.
    store = BlobStore()
    good_blob = store.put_blob(11, b"\x00" * 8)

    class _MetaOnlyStore:
        def __init__(self, inner: BlobStore) -> None:
            self._inner = inner
            self.meta_calls = 0

        def get_blob_meta(self, blob_id: int, *, session_id: int | None = None) -> tuple[int, str]:
            self.meta_calls += 1
            return self._inner.get_blob_meta(blob_id, session_id=session_id)

        def get_bytes(self, blob_id: int, *, session_id: int | None = None) -> bytes:
            raise AssertionError("validate_request must use get_blob_meta, not get_bytes")

    meta_store = _MetaOnlyStore(store)
    req_blob_ok = _make_preprocessed_request(
        model_inputs=[
            _make_tensor_model_input(
                "image.pv",
                dtype=pb.common_pb2.DTYPE_F32,
                shape=[1, 2],
                blob=good_blob,
            )
        ]
    )
    assert (
        validate_request(req_blob_ok, caps_strict, limits, blob_store=meta_store, session_id=11)
        is None
    )
    assert meta_store.meta_calls == 1

    # Tampered blob digest rejected.
    bad_digest_blob = pb.common_pb2.BlobLocation()
    bad_digest_blob.CopyFrom(good_blob)
    bad_digest_blob.digest = b"\xff" * 32
    req_bad_digest = _make_preprocessed_request(
        model_inputs=[
            _make_tensor_model_input(
                "image.pv",
                dtype=pb.common_pb2.DTYPE_F32,
                shape=[1, 2],
                blob=bad_digest_blob,
            )
        ]
    )
    _assert_rejected(
        req_bad_digest,
        caps_strict,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        limits=limits,
        blob_store=meta_store,
        session_id=11,
    )


def test_unknown_kv_transfer_mode_rejected_in_validation_and_mapping() -> None:
    """Unknown KvTransferMode enum values are rejected by both validate_request and map_request."""
    caps = _build_disagg_mapper_caps()
    req_bad_tmode = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(decode_priority=50, transfer_mode=99)
        )
    )
    _assert_rejected(
        req_bad_tmode,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="kv.retention.transfer_mode",
    )
    with pytest.raises(ValueError, match="transfer_mode"):
        map_request(req_bad_tmode, caps)


def test_disagg_handoff_ctx_usage_mrope_engine_state_and_effective_max_tokens() -> None:
    """Disagg mapping emits UsageInfo ctx_usage, honors mRoPE/engine_state, and enforces max_tokens."""
    caps = _build_disagg_mapper_caps()

    mrope_ids = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_I32,
        shape=[3, 4],
        data=b"\x01\x00\x00\x00" * 12,
    )
    mrope_deltas = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_I32,
        shape=[1, 1],
        data=b"\x02\x00\x00\x00",
    )
    kv_ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=777,
        ctx_endpoint="127.0.0.1:9000",
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=12, clamped=True),
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[1],
            lengths=[2],
            mrope_position_ids=mrope_ids,
            mrope_position_deltas=mrope_deltas,
        ),
    )
    req_gen = _make_gen_only_request(
        kv_ho,
        request_id=777,
        prefill_usage=pb.common_pb2.PrefillUsage(prompt_tokens=4, cached_tokens=2),
        prompt_tokens=[10, 20, 30, 40],
        max_tokens=30,
    )
    assert validate_request(req_gen, caps) is None
    mapped_gen = map_request(req_gen, caps)
    assert mapped_gen.effective_max_tokens == 12
    assert mapped_gen.max_tokens_clamped is True
    assert mapped_gen.sampling_params.max_tokens == 12
    dp_mapped = mapped_gen.disaggregated_params
    assert dp_mapped is not None
    assert dp_mapped.ctx_usage == {
        "prompt_tokens": 4,
        "completion_tokens": 0,
        "total_tokens": 4,
        "prompt_tokens_details": {"cached_tokens": 2},
    }
    assert dp_mapped.multimodal_positions == [1]
    assert dp_mapped.multimodal_lengths == [2]
    assert dp_mapped.mrope_position_ids_handle is not None
    assert dp_mapped.mrope_position_deltas_handle is not None

    # handoff.engine_state is rejected when uses_engine_state=False and accepted when True.
    kv_ho_eng = pb.disagg_pb2.KvHandoff()
    kv_ho_eng.CopyFrom(kv_ho)
    kv_ho_eng.engine_state = b"opaque-eng-state"
    req_gen_eng = _make_gen_only_request(
        kv_ho_eng,
        request_id=777,
        prefill_usage=pb.common_pb2.PrefillUsage(prompt_tokens=4, cached_tokens=2),
        prompt_tokens=[10, 20, 30, 40],
        max_tokens=30,
    )
    assert caps.disagg.uses_engine_state is False
    _assert_rejected(
        req_gen_eng,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        expected_field="disagg.handoff",
    )

    caps_eng_state = _copy_caps(caps)
    caps_eng_state.disagg.uses_engine_state = True
    assert validate_request(req_gen_eng, caps_eng_state) is None
    mapped_gen_eng = map_request(req_gen_eng, caps_eng_state)
    dp_mapped_eng = mapped_gen_eng.disaggregated_params
    assert dp_mapped_eng is not None
    if hasattr(dp_mapped_eng, "engine_state"):
        assert dp_mapped_eng.engine_state == b"opaque-eng-state"

    # Handoff effective_max_tokens exceeding local derived limit (64 - 4 = 60) -> PEER_INCOMPATIBLE / ValueError.
    kv_ho_big = pb.disagg_pb2.KvHandoff(
        disagg_request_id=778,
        ctx_endpoint="127.0.0.1:9000",
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=61, clamped=False),
    )
    req_gen_big = _make_gen_only_request(
        kv_ho_big,
        request_id=778,
        prompt_tokens=[10, 20, 30, 40],
    )
    _assert_rejected(
        req_gen_big,
        caps,
        pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
        expected_field="stop.max_tokens",
    )
    with pytest.raises(ValueError, match="effective_max_tokens"):
        map_request(req_gen_big, caps)

    # Partial mRoPE (ids without deltas) rejected by map_request.
    kv_ho_partial_mrope = pb.disagg_pb2.KvHandoff(
        disagg_request_id=779,
        ctx_endpoint="127.0.0.1:9000",
        multimodal=pb.disagg_pb2.MultimodalHandoff(mrope_position_ids=mrope_ids),
    )
    req_partial_mrope = _make_gen_only_request(kv_ho_partial_mrope, request_id=779)
    with pytest.raises(ValueError, match="mrope_position_ids"):
        map_request(req_partial_mrope, caps)


def test_kv_hints_extra_fields_precedence_admission_and_malformed_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kv.hints extra_fields cannot clobber typed fields, honors None admission, and rejects bad JSON."""
    caps = _build_disagg_mapper_caps()
    req_hints = make_basic_request(
        kv=pb.request_pb2.KvParams(
            hints=pb.request_pb2.KvHints(
                protocol_version="0.1",
                message_id="real-msg-id",
                extra_fields=json.dumps(
                    {
                        "protocol_version": "spoofed",
                        "message_id": "spoofed-id",
                        "actions": [],
                        "custom_top": 123,
                    }
                ).encode("utf-8"),
                actions=[
                    pb.request_pb2.KvHintAction(
                        action_id="a1",
                        action_type="pin",
                        action_version="1",
                        payload=json.dumps({"ttl": 5}).encode("utf-8"),
                        extra_fields=json.dumps(
                            {
                                "action_id": "spoofed-a",
                                "action_type": "evict",
                                "payload": {"ttl": 999},
                                "custom_act": True,
                            }
                        ).encode("utf-8"),
                    )
                ],
            )
        )
    )
    mapped_hints = map_request(req_hints, caps)
    hints_dict = _kv_hints_as_dict(mapped_hints.kv_hints)
    assert hints_dict["protocol_version"] == "0.1"
    assert hints_dict["message_id"] == "real-msg-id"
    assert hints_dict["custom_top"] == 123
    actions_list = hints_dict["actions"]
    assert isinstance(actions_list, list) and len(actions_list) == 1
    assert actions_list[0]["action_id"] == "a1"
    assert actions_list[0]["action_type"] == "pin"
    assert actions_list[0]["payload"] == {"ttl": 5}
    assert actions_list[0]["custom_act"] is True

    # When admit_kv_hints rejects an envelope by returning None, map_request honors None.
    kv_hints_pkg = _make_stub_module("tensorrt_llm.kv_hints")
    kv_hints_proto = _make_stub_module(
        "tensorrt_llm.kv_hints.protocol", admit_kv_hints=lambda _env: None
    )
    monkeypatch.setitem(sys.modules, "tensorrt_llm.kv_hints", kv_hints_pkg)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.kv_hints.protocol", kv_hints_proto)
    assert map_request(req_hints, caps).kv_hints is None
    monkeypatch.delitem(sys.modules, "tensorrt_llm.kv_hints.protocol")
    monkeypatch.delitem(sys.modules, "tensorrt_llm.kv_hints")

    req_bad_hints_json = make_basic_request(
        kv=pb.request_pb2.KvParams(
            hints=pb.request_pb2.KvHints(
                protocol_version="0.1",
                message_id="m-bad",
                extra_fields=b"{not-json",
            )
        )
    )
    with pytest.raises(ValueError, match="kv.hints.extra_fields"):
        map_request(req_bad_hints_json, caps)


def test_logits_processors_registry_lookup_and_batched_flag() -> None:
    """Unregistered logits processors raise ValueError; callable keeps batched=False; 'default' enables it."""
    caps = _build_disagg_mapper_caps()
    req_lp_missing = make_basic_request(logits_processors=["custom_bias"])
    with pytest.raises(ValueError, match="logits_processor_registry"):
        map_request(req_lp_missing, caps)

    def _per_req_proc(
        req_id: int, logits: object, token_ids: object, stream: object, client_id: object
    ) -> None:
        del req_id, logits, token_ids, stream, client_id

    mapped_per_req = map_request(
        req_lp_missing, caps, logits_processor_registry={"custom_bias": _per_req_proc}
    )
    assert mapped_per_req.sampling_params.logits_processor is _per_req_proc
    assert mapped_per_req.sampling_params.apply_batched_logits_processor is False

    req_lp_default = make_basic_request(logits_processors=["default"])
    mapped_batched = map_request(req_lp_default, caps)
    assert mapped_batched.sampling_params.apply_batched_logits_processor is True


def test_cuda_ipc_tensor_ref_short_circuits_before_blob_store_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA IPC zero-copy tensor resolution short-circuits before BlobStore.resolve_tensor_ref_bytes."""
    import tensorrt_llm.executor.grpc.request_mapper as rm_mod

    caps = _build_disagg_mapper_caps()
    sentinel_gpu_tensor = object()
    ipc_calls: list[int] = []

    def _fake_open_cuda_ipc(ref: object, *, max_bytes: int) -> object:
        del ref
        ipc_calls.append(max_bytes)
        return sentinel_gpu_tensor

    class _NoResolveBlobStore(BlobStore):
        def resolve_tensor_ref_bytes(
            self, *args: object, **kwargs: object
        ) -> tuple[int, list[int], bytes]:
            raise AssertionError("CUDA IPC must short-circuit before resolve_tensor_ref_bytes")

    monkeypatch.setattr(rm_mod, "_open_cuda_ipc_ref", _fake_open_cuda_ipc)
    ipc_store = _NoResolveBlobStore(enable_cuda_ipc=True)
    req_ipc = _make_preprocessed_request(
        model_inputs=[
            _make_tensor_model_input(
                "image.pixel_values",
                cuda_ipc=pb.common_pb2.CudaIpcLocation(mem_handle=b"\x01" * 64, offset=0, size=8),
            )
        ]
    )
    assert validate_request(req_ipc, caps) is None
    mapped_ipc = map_request(req_ipc, caps, blob_store=ipc_store)
    assert mapped_ipc.multimodal_input is not None
    assert mapped_ipc.multimodal_input.model_inputs["image.pixel_values"] is sentinel_gpu_tensor
    assert len(ipc_calls) == 1


def test_additional_outputs_deduplication_and_zero_logprobs_simple_format() -> None:
    """additional_outputs are deduplicated preserving order and logprobs==0 sets simple_format flags."""
    caps = _build_disagg_mapper_caps()
    req_dedup = make_basic_request(
        output=pb.request_pb2.OutputOptions(
            logprobs=0,
            logprob_rank=False,
            prompt_logprobs=0,
            prompt_logprob_rank=False,
            tensors=pb.request_pb2.TensorOutputRequest(
                additional_context=["h1", "h1", "h2"],
                additional_generation=["h2", "h1", "h2"],
            ),
        )
    )
    mapped_dedup = map_request(req_dedup, caps)
    assert mapped_dedup.want_additional_context == ["h1", "h2"]
    assert mapped_dedup.want_additional_generation == ["h2", "h1"]
    assert mapped_dedup.sampling_params.additional_model_outputs == ["h1", "h2"]
    assert getattr(mapped_dedup.sampling_params, "logprobs_simple_format", None) is True
    assert getattr(mapped_dedup.sampling_params, "prompt_logprobs_simple_format", None) is True


def test_cap19_sleep_config_none_hides_sleep_wakeup_and_memory_status() -> None:
    """CAP-19 gates legacy sleep/wakeup and memory_status on sleep_config presence."""
    llm = FakeLLM(enable_admin=True)
    llm.args.sleep_config = None
    # Attach legacy sleep/wakeup hooks on both llm and executor to verify neither bypasses sleep_config.
    llm.sleep = lambda *a, **kw: None
    llm.wakeup = lambda *a, **kw: None
    llm._executor.sleep = lambda *a, **kw: None
    llm._executor.wakeup = lambda *a, **kw: None
    llm._executor.sleep_async = lambda *a, **kw: None
    llm._executor.wakeup_async = lambda *a, **kw: None

    caps = CapabilitiesBuilder(
        llm,
        admin_capabilities={
            "sleep_wakeup": True,
            "memory_status": True,
            "memory_report": True,
        },
    ).build()
    assert caps.admin.sleep_wakeup is False
    assert caps.admin.memory_status is False
    assert caps.admin.memory_report is True

    # Restoring sleep_config re-enables both sleep_wakeup and memory_status.
    llm.args.sleep_config = types.SimpleNamespace(restore_modes={})
    caps_enabled = CapabilitiesBuilder(
        llm,
        admin_capabilities={"sleep_wakeup": True, "memory_status": True},
    ).build()
    assert caps_enabled.admin.sleep_wakeup is True
    assert caps_enabled.admin.memory_status is True

    # Duck-typed args without a sleep_config attribute still allow legacy sleep/wakeup and memory_status.
    delattr(llm.args, "sleep_config")
    delattr(llm, "release")
    delattr(llm, "resume")
    caps_legacy = CapabilitiesBuilder(
        llm,
        admin_capabilities={"sleep_wakeup": True, "memory_status": True},
    ).build()
    assert caps_legacy.admin.sleep_wakeup is True
    assert caps_legacy.admin.memory_status is True


def test_auto_decoding_config_disables_one_model_edit_pass() -> None:
    """AutoDecodingConfig (spec_dec_mode.name=='AUTO' with is_sa()==False) disables edit pass."""

    def _make_spec_cfg(
        name: str, *, use_one_engine: bool, max_draft_len: int | None
    ) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            spec_dec_mode=types.SimpleNamespace(
                name=name,
                is_none=lambda: False,
                is_save_hidden_states=lambda: False,
                use_one_engine=lambda: use_one_engine,
                has_spec_drafter=lambda: False,
                is_sa=lambda: False,
            ),
            max_draft_len=max_draft_len,
            enable_penalty=True,
            advanced_sampling_mode=types.SimpleNamespace(
                skips_top_k=False,
                skips_top_p=False,
                is_fused=True,
            ),
        )

    llm_auto = FakeLLM()
    llm_auto.args.speculative_config = _make_spec_cfg(
        "AUTO", use_one_engine=False, max_draft_len=None
    )
    caps_auto = build_capabilities(llm_auto)
    assert caps_auto.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL
    assert caps_auto.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert (
        caps_auto.sampling.repetition_penalty.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    )
    assert caps_auto.sampling.logit_bias.supported is False
    assert caps_auto.stop.bad_sequences is False
    assert caps_auto.stop.max_bad_sequence_len == 0

    # Non-AUTO/non-SA one-model spec with is_sa()==False and enable_penalty=True still supports edit pass.
    llm_mtp = FakeLLM()
    llm_mtp.args.speculative_config = _make_spec_cfg("MTP", use_one_engine=True, max_draft_len=3)
    caps_mtp = build_capabilities(llm_mtp)
    assert caps_mtp.sampling.repetition_penalty.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert caps_mtp.sampling.logit_bias.supported is False
    assert caps_mtp.sampling.logit_bias.max_entries == 0
    assert caps_mtp.stop.bad_sequences is True
    assert caps_mtp.stop.max_bad_sequence_len == 16


def test_cap14_kv_events_live_authoritative_auto_v1_fallback_and_null_publisher() -> None:
    """CAP-14 treats live kvEventsEnabled as authoritative, handles 'auto' V1 fallback and null publisher."""
    # 1) Live kvEventsEnabled=False overrides config kv_events_config; unresolved 'auto' falls back to V1.
    llm_live_v1 = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_live_v1.args.kv_cache_config.use_kv_cache_manager_v2 = "auto"
    llm_live_v1.args.kv_cache_config.event_buffer_max_size = 512
    llm_live_v1.args.kv_cache_config.kv_events_config = types.SimpleNamespace(
        enable_kv_cache_events=True,
        publisher="zmq",
    )
    llm_live_v1.args.kv_cache_config.kv_cache_event_hash_algo = "v2_sha256_64"
    caps_live_v1 = build_capabilities(llm_live_v1)
    assert caps_live_v1.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH
    assert caps_live_v1.kv.events.buffer_max == 512
    assert caps_live_v1.kv.hash_algo == "v1_block_key"

    # 2) Live kvEventsEnabled=True with unresolved 'auto' proves V2 streaming active.
    llm_live_v2 = FakeLLM(kv_events_enabled=True, kv_events_streaming=True)
    llm_live_v2.args.kv_cache_config.use_kv_cache_manager_v2 = "auto"
    llm_live_v2.args.kv_cache_config.event_buffer_max_size = 512
    caps_live_v2 = build_capabilities(llm_live_v2)
    assert caps_live_v2.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_NONE
    assert caps_live_v2.kv.events.buffer_max == 0
    assert caps_live_v2.kv.hash_algo == "v2_sha256_64"

    # 3) Empty live kv_cap_dict + V2 + publisher=='null' still suppresses buffered events and skips discovery.
    discovery_calls: list[int] = []

    def _fail_discovery() -> dict[str, object]:
        discovery_calls.append(1)
        return {"sources": [{"transport": "zmq", "endpoint": "tcp://127.0.0.1:5557"}]}

    llm_null_pub = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_null_pub._executor.get_kv_cache_capacity = lambda: {}
    llm_null_pub._executor.get_openengine_discovery = _fail_discovery
    llm_null_pub.args.kv_cache_config.use_kv_cache_manager_v2 = True
    llm_null_pub.args.kv_cache_config.event_buffer_max_size = 512
    llm_null_pub.args.kv_cache_config.kv_events_config = types.SimpleNamespace(
        enable_kv_cache_events=True,
        publisher="null",
    )
    caps_null_pub = build_capabilities(llm_null_pub)
    assert caps_null_pub.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_NONE
    assert caps_null_pub.kv.events.buffer_max == 0
    assert caps_null_pub.kv.hash_algo == "v2_sha256_64"
    assert list(caps_null_pub.kv.events.sources) == []
    assert discovery_calls == []

    # 4) Empty live kv_cap_dict + use_kv_cache_manager_v2=='auto' falls back conservatively to V1 buffered.
    llm_empty_auto = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_empty_auto._executor.get_kv_cache_capacity = lambda: {}
    llm_empty_auto.args.kv_cache_config.use_kv_cache_manager_v2 = "auto"
    llm_empty_auto.args.kv_cache_config.event_buffer_max_size = 256
    llm_empty_auto.args.kv_cache_config.kv_events_config = types.SimpleNamespace(
        enable_kv_cache_events=True,
        publisher="zmq",
    )
    caps_empty_auto = build_capabilities(llm_empty_auto)
    assert caps_empty_auto.kv.events.mode == pb.capabilities_pb2.KV_EVENTS_MODE_BOTH
    assert caps_empty_auto.kv.events.buffer_max == 256
    assert caps_empty_auto.kv.hash_algo == "v1_block_key"


def test_disagg_gen_only_expanded_prompt_capacity_and_min_max_tokens() -> None:
    """GEN_ONLY validates expanded_prompt_tokens, avoids clamping <=0 remaining to 1, and takes min max_tokens."""
    llm = FakeLLM(disagg_backend="nixl", vocab_size=100, max_seq_len=16, max_num_tokens=10)
    llm.args.enable_chunked_prefill = False
    caps = build_capabilities(llm)

    # 1) expanded_prompt_tokens reaching max_seq_len (remaining <= 0) is rejected (not clamped to 1).
    ho_too_long = pb.disagg_pb2.KvHandoff(
        disagg_request_id=801,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1] * 16),
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=1, clamped=False),
    )
    req_too_long = _make_gen_only_request(
        ho_too_long, request_id=801, prompt_tokens=[1, 2], max_tokens=4
    )
    _assert_rejected(
        req_too_long,
        caps,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        expected_field="disagg.handoff",
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        map_request(req_too_long, caps)

    # 2) expanded_prompt_tokens with out-of-vocab token rejected with HANDOFF_INVALID.
    ho_bad_tok = pb.disagg_pb2.KvHandoff(
        disagg_request_id=802,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 100]),
    )
    _assert_rejected(
        _make_gen_only_request(ho_bad_tok, request_id=802, prompt_tokens=[1, 2]),
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.handoff",
    )

    # 3) PHASE_GENERATION_ONLY with max_num_tokens < expanded_prompt_tokens < max_seq_len and
    # chunked_prefill=False is accepted (matching BaseLLM._check_arguments: decode workers do not
    # run prefill), whereas PHASE_AGGREGATED / PHASE_CONTEXT_ONLY remain rejected.
    ho_over_num = pb.disagg_pb2.KvHandoff(
        disagg_request_id=803,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1] * 11),
    )
    req_over_num = _make_gen_only_request(ho_over_num, request_id=803, prompt_tokens=[1, 2])
    assert validate_request(req_over_num, caps) is None
    mapped_over_num = map_request(req_over_num, caps)
    assert len(mapped_over_num.prompt_tokens) == 11

    for prefill_phase, disagg_param in (
        (pb.common_pb2.PHASE_AGGREGATED, None),
        (pb.common_pb2.PHASE_CONTEXT_ONLY, pb.request_pb2.DisaggParams(request_id=806)),
    ):
        _assert_rejected(
            make_basic_request(
                phase=prefill_phase,
                prompt_tokens=[1] * 11,
                disagg=disagg_param,
            ),
            caps,
            pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
            expected_field="prompt_tokens",
        )

    # 4) Valid expanded_prompt_tokens replaces prompt_tokens and honors min(ho_max, req_max).
    ho_valid = pb.disagg_pb2.KvHandoff(
        disagg_request_id=804,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[10, 20, 30, 40, 50, 60]),
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=8, clamped=True),
    )
    req_smaller_stop = _make_gen_only_request(
        ho_valid, request_id=804, prompt_tokens=[1, 2], max_tokens=3
    )
    assert validate_request(req_smaller_stop, caps) is None
    mapped_smaller = map_request(req_smaller_stop, caps)
    assert mapped_smaller.prompt_tokens == [10, 20, 30, 40, 50, 60]
    assert mapped_smaller.effective_max_tokens == 3
    assert mapped_smaller.max_tokens_clamped is False
    assert mapped_smaller.sampling_params.max_tokens == 3

    # Larger stop.max_tokens keeps handoff.effective_max_tokens and its clamped flag.
    req_larger_stop = _make_gen_only_request(
        ho_valid, request_id=804, prompt_tokens=[1, 2], max_tokens=10
    )
    assert validate_request(req_larger_stop, caps) is None
    mapped_larger = map_request(req_larger_stop, caps)
    assert mapped_larger.prompt_tokens == [10, 20, 30, 40, 50, 60]
    assert mapped_larger.effective_max_tokens == 8
    assert mapped_larger.max_tokens_clamped is True
    assert mapped_larger.sampling_params.max_tokens == 8

    # ho_max exceeding max_seq_len - len(expanded_prompt_tokens) = 16 - 6 = 10 -> PEER_INCOMPATIBLE.
    ho_exceeds = pb.disagg_pb2.KvHandoff(
        disagg_request_id=805,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[10, 20, 30, 40, 50, 60]),
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=11, clamped=False),
    )
    req_exceeds = _make_gen_only_request(
        ho_exceeds, request_id=805, prompt_tokens=[1, 2], max_tokens=2
    )
    _assert_rejected(
        req_exceeds,
        caps,
        pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
        expected_field="stop.max_tokens",
    )
    with pytest.raises(ValueError, match="effective_max_tokens"):
        map_request(req_exceeds, caps)

    # 5) Output-tensor quota estimate uses min(ho_max, stop.max_tokens) instead of ho_max alone.
    class _QuotaSpyStore:
        def __init__(self, limit_bytes: int) -> None:
            self.limit_bytes = limit_bytes
            self.checked_bytes: list[int] = []

        def check_quota(self, session_id: int, size_bytes: int) -> bool:
            del session_id
            self.checked_bytes.append(size_bytes)
            return size_bytes <= self.limit_bytes

    # est_bytes = min(8, 3) * vocab(100) * 4 = 1200 B; with ho_max=8 alone it would be 3200 B.
    limits_zero_inline = build_session_limits(
        capabilities=caps, overrides={"max_inline_tensor_bytes": 0}
    )
    spy_store = _QuotaSpyStore(limit_bytes=2000)
    req_quota = _make_gen_only_request(
        ho_valid,
        request_id=804,
        prompt_tokens=[1, 2],
        max_tokens=3,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    assert validate_request(req_quota, caps, limits_zero_inline, blob_store=spy_store) is None
    assert spy_store.checked_bytes == [1200]

    # 6) Direct map_request on AGGREGATED with prompt_tokens reaching max_seq_len raises ValueError.
    req_agg_full = make_basic_request(prompt_tokens=[1] * 16, max_tokens=2)
    with pytest.raises(ValueError, match="max_seq_len"):
        map_request(req_agg_full, caps)


def test_kv_handoff_cap15_gates_unknown_fields_and_inline_tensors() -> None:
    """KvHandoff rejects unknown fields, unsupported CAP-15 gates, and malformed InlineTensors."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", modalities=("image",)))

    # 1) Unknown protobuf field inside KvHandoff -> UNSUPPORTED.
    # Tag 999 varint = ((999 << 3) | 0) = 7992 -> b"\xb8\x3e\x01".
    base_ho = pb.disagg_pb2.KvHandoff(disagg_request_id=900, ctx_endpoint="127.0.0.1:9000")
    _assert_rejected(
        _make_gen_only_request(base_ho.SerializeToString() + b"\xb8\x3e\x01"),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="disagg.handoff",
    )

    # 2) handoff.schedule_style not in CAP-15 schedule_styles -> UNSUPPORTED.
    caps_ctx_only_style = _copy_caps(caps)
    del caps_ctx_only_style.disagg.schedule_styles[:]
    caps_ctx_only_style.disagg.schedule_styles.append(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST)
    ho_gen_first = pb.disagg_pb2.KvHandoff(
        disagg_request_id=901,
        ctx_endpoint="127.0.0.1:9000",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
    )
    _assert_rejected(
        _make_gen_only_request(ho_gen_first, request_id=901),
        caps_ctx_only_style,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="disagg.handoff",
    )

    # 3) handoff.first_gen_logits gated by CAP-15 first_gen_logits and validated as InlineTensor.
    good_logits = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[2],
        data=b"\x00" * 8,
    )
    bad_logits_len = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[2],
        data=b"\x00" * 4,
    )
    bad_logits_dtype = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_UNSPECIFIED,
        shape=[2],
        data=b"\x00" * 8,
    )
    ho_logits = pb.disagg_pb2.KvHandoff(
        disagg_request_id=902,
        ctx_endpoint="127.0.0.1:9000",
        first_gen_logits=[good_logits],
    )
    assert validate_request(_make_gen_only_request(ho_logits, request_id=902), caps) is None

    caps_no_fgl = _copy_caps(caps)
    caps_no_fgl.disagg.first_gen_logits = False
    _assert_rejected(
        _make_gen_only_request(ho_logits, request_id=902),
        caps_no_fgl,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        expected_field="disagg.handoff",
    )

    for bad_t in (bad_logits_len, bad_logits_dtype):
        ho_bad_fgl = pb.disagg_pb2.KvHandoff(
            disagg_request_id=903,
            ctx_endpoint="127.0.0.1:9000",
            first_gen_logits=[bad_t],
        )
        _assert_rejected(
            _make_gen_only_request(ho_bad_fgl, request_id=903),
            caps,
            pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
            expected_field="disagg.handoff",
        )

    # 4) handoff.multimodal gated by CAP-15 multimodal_pd and validates mRoPE InlineTensors.
    mrope_ok = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_I32,
        shape=[1, 2],
        data=b"\x01\x00\x00\x00" * 2,
    )
    mrope_bad = pb.common_pb2.InlineTensor(
        dtype=pb.common_pb2.DTYPE_I32,
        shape=[1, 2],
        data=b"\x01\x00\x00\x00",
    )
    ho_mm_ok = pb.disagg_pb2.KvHandoff(
        disagg_request_id=904,
        ctx_endpoint="127.0.0.1:9000",
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[0],
            lengths=[2],
            mrope_position_ids=mrope_ok,
            mrope_position_deltas=mrope_ok,
        ),
    )
    assert validate_request(_make_gen_only_request(ho_mm_ok, request_id=904), caps) is None

    caps_no_mmpd = _copy_caps(caps)
    caps_no_mmpd.disagg.multimodal_pd = False
    _assert_rejected(
        _make_gen_only_request(ho_mm_ok, request_id=904),
        caps_no_mmpd,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
        expected_field="disagg.handoff",
    )

    ho_mm_bad_mrope = pb.disagg_pb2.KvHandoff(
        disagg_request_id=905,
        ctx_endpoint="127.0.0.1:9000",
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[0],
            lengths=[2],
            mrope_position_ids=mrope_ok,
            mrope_position_deltas=mrope_bad,
        ),
    )
    _assert_rejected(
        _make_gen_only_request(ho_mm_bad_mrope, request_id=905),
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.handoff",
    )


@pytest.mark.parametrize(
    "bad_item",
    [
        pytest.param(
            pb.request_pb2.MultimodalItem(hash=b"\x01" * 16, position=0, length=4),
            id="short_hash",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItem(hash=b"\x01" * 32, position=0, length=0),
            id="length_zero",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItem(hash=b"\x01" * 32, position=0x7FFFFFFF, length=1),
            id="position_plus_length_overflow",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItem(
                hash=b"\x01" * 32,
                position=0,
                length=4,
                run_positions=[0, 2],
                run_lengths=[4, 0],
            ),
            id="non_positive_run_length",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItem(
                hash=b"\x01" * 32,
                position=0,
                length=4,
                run_positions=[4, 2],
                run_lengths=[2, 2],
            ),
            id="unordered_or_overlapping_runs",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItem(
                hash=b"\x01" * 32,
                position=0,
                length=5,
                run_positions=[0, 3],
                run_lengths=[2, 2],
            ),
            id="run_length_sum_mismatch",
        ),
    ],
)
def test_preprocessed_mm_items_invalid_invariants_rejected(bad_item: ProtoMessage) -> None:
    """PREPROCESSED rejects mm.items violating length, overflow, or segmented run invariants."""
    caps = build_capabilities(FakeLLM(modalities=("image", "video")))
    _assert_rejected(
        _make_preprocessed_request(items=[bad_item]),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.items",
    )


@pytest.mark.parametrize(
    "bad_metadata",
    [
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="", index=0)],
            ),
            id="empty_modality",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[
                    pb.request_pb2.MultimodalItemRef(modality="image", index=0),
                    pb.request_pb2.MultimodalItemRef(modality="image", index=2),
                ],
            ),
            id="non_contiguous_indices",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                encoder_token_lengths=pb.common_pb2.U32List(values=[4, 4]),
            ),
            id="encoder_token_lengths_count_mismatch",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                encoder_token_lengths=pb.common_pb2.U32List(values=[0]),
            ),
            id="encoder_token_length_zero",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                output_embedding_lengths=pb.common_pb2.U32List(values=[4, 4]),
            ),
            id="output_embedding_lengths_count_mismatch",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                partitions=[pb.request_pb2.MultimodalPartition(modality="image", field="")],
            ),
            id="partition_empty_field",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                partitions=[
                    pb.request_pb2.MultimodalPartition(modality="video", field="video.pixel_values")
                ],
            ),
            id="partition_absent_modality",
        ),
        pytest.param(
            pb.request_pb2.MultimodalItemMetadata(
                item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                partitions=[
                    pb.request_pb2.MultimodalPartition(
                        modality="image",
                        field="image.pixel_values",
                        item_lengths=[2, 2],
                    )
                ],
            ),
            id="partition_item_lengths_count_mismatch",
        ),
    ],
)
def test_preprocessed_item_metadata_invalid_invariants_rejected(
    bad_metadata: ProtoMessage,
) -> None:
    """PREPROCESSED rejects mm.item_metadata violating ref, token-length, or partition invariants."""
    caps = build_capabilities(FakeLLM(modalities=("image", "video")))
    _assert_rejected(
        _make_preprocessed_request(item_metadata=bad_metadata),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="mm.item_metadata",
    )


def test_preprocessed_mm_items_and_item_metadata_valid_cases_accepted() -> None:
    """PREPROCESSED accepts valid segmented mm.items and complete mm.item_metadata."""
    caps = build_capabilities(FakeLLM(modalities=("image", "video")))

    req_good_item = _make_preprocessed_request(
        items=[
            pb.request_pb2.MultimodalItem(
                hash=b"\x01" * 32,
                position=0,
                length=4,
                run_positions=[0, 5],
                run_lengths=[2, 2],
            )
        ]
    )
    assert validate_request(req_good_item, caps) is None

    req_good_md = _make_preprocessed_request(
        item_metadata=pb.request_pb2.MultimodalItemMetadata(
            item_refs=[
                pb.request_pb2.MultimodalItemRef(modality="image", index=0),
                pb.request_pb2.MultimodalItemRef(modality="image", index=1),
            ],
            encoder_token_lengths=pb.common_pb2.U32List(values=[16, 16]),
            output_embedding_lengths=pb.common_pb2.U32List(values=[8, 8]),
            partitions=[
                pb.request_pb2.MultimodalPartition(
                    modality="image",
                    field="image.pixel_values",
                    item_axis=0,
                    item_lengths=[1, 1],
                )
            ],
        )
    )
    assert validate_request(req_good_md, caps) is None


def test_disagg_first_gen_logprobs_simple_format_and_topk_ranks() -> None:
    """GEN_ONLY decodes first_gen_logprobs as scalar floats in simple_format and ranked dicts otherwise."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", max_seq_len=64))

    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=950,
        ctx_endpoint="127.0.0.1:9000",
        first_gen_tokens=[42],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=42,
                logprob=-0.25,
                rank=0,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=7, logprob=-0.10),
                    pb.disagg_pb2.TopLogprob(token_id=42, logprob=-0.25),
                    pb.disagg_pb2.TopLogprob(token_id=9, logprob=-0.80),
                ],
            )
        ],
    )
    ho_bytes = ho.SerializeToString()

    # 1) logprobs=0 + logprob_rank=False (non-beam) -> simple_format unwrapped scalar float.
    req_simple = _make_gen_only_request(
        ho_bytes,
        request_id=950,
        output=pb.request_pb2.OutputOptions(logprobs=0, logprob_rank=False),
    )
    assert validate_request(req_simple, caps) is None
    mapped_simple = map_request(req_simple, caps)
    assert mapped_simple.disaggregated_params is not None
    assert mapped_simple.disaggregated_params.first_gen_log_probs == [pytest.approx(-0.25)]
    assert isinstance(mapped_simple.disaggregated_params.first_gen_log_probs[0], float)

    # 2) logprobs=2 + logprob_rank=True -> dict with sampled token first and 1-based positional ranks.
    req_ranked = _make_gen_only_request(
        ho_bytes,
        request_id=950,
        output=pb.request_pb2.OutputOptions(logprobs=2, logprob_rank=True),
    )
    assert validate_request(req_ranked, caps) is None
    mapped_ranked = map_request(req_ranked, caps)
    assert mapped_ranked.disaggregated_params is not None
    fgl = mapped_ranked.disaggregated_params.first_gen_log_probs
    assert isinstance(fgl, list) and len(fgl) == 1
    beam0 = fgl[0]
    assert isinstance(beam0, dict)
    assert list(beam0.keys()) == [42, 7, 9]

    lp_42, rk_42 = _lp_rank(beam0[42])
    lp_7, rk_7 = _lp_rank(beam0[7])
    lp_9, rk_9 = _lp_rank(beam0[9])
    assert lp_42 == pytest.approx(-0.25) and rk_42 == 2
    assert lp_7 == pytest.approx(-0.10) and rk_7 == 1
    assert lp_9 == pytest.approx(-0.80) and rk_9 == 3

    # 3) logprobs=2 + logprob_rank=False -> still preserves handoff ranks & positions internally
    # so tie ordering and narrower generation-leg top-k slicing remain exact (extract_token_logprobs
    # omits the rank column on output when want_rank=False).
    req_unranked_topk = _make_gen_only_request(
        ho_bytes,
        request_id=950,
        output=pb.request_pb2.OutputOptions(logprobs=2, logprob_rank=False),
    )
    assert validate_request(req_unranked_topk, caps) is None
    mapped_unranked_topk = map_request(req_unranked_topk, caps)
    assert mapped_unranked_topk.disaggregated_params is not None
    fgl_unranked = mapped_unranked_topk.disaggregated_params.first_gen_log_probs
    assert isinstance(fgl_unranked, list) and len(fgl_unranked) == 1
    beam0_unranked = fgl_unranked[0]
    assert isinstance(beam0_unranked, dict)
    assert list(beam0_unranked.keys()) == [42, 7, 9]
    assert _lp_rank(beam0_unranked[42]) == (pytest.approx(-0.25), 2)
    assert _lp_rank(beam0_unranked[7]) == (pytest.approx(-0.10), 1)
    assert _lp_rank(beam0_unranked[9]) == (pytest.approx(-0.80), 3)


def test_disagg_first_gen_logprobs_unranked_single_entry_and_output_builder_roundtrip() -> None:
    """Unranked single-entry handoff keeps rank=None and omits synthetic 1-entry topk."""
    from tensorrt_llm.executor.grpc._output_builder import build_signed_handoff
    from tensorrt_llm.executor.grpc.request_mapper import _decode_first_gen_logprobs

    # (a) _output_builder must not emit synthetic 1-entry topk for unranked sampled-only dict,
    # and decode must not fabricate rank=1 (even if a single-entry topk arrives over the wire).
    out_disagg_unranked = types.SimpleNamespace(
        disagg_request_id=951,
        ctx_info_endpoint="127.0.0.1:9000",
        first_gen_tokens=[42],
        first_gen_log_probs=[{42: {"logprob": -0.35, "rank": None}}],
    )
    signed_unranked = build_signed_handoff(
        out_disagg_unranked,
        ctx_instance_id="ctx-1",
        transfer_backend="nixl",
    )
    ho_unranked = pb.disagg_pb2.KvHandoff()
    ho_unranked.ParseFromString(signed_unranked.handoff_bytes)
    assert len(ho_unranked.first_gen_logprobs) == 1
    flp_unranked = ho_unranked.first_gen_logprobs[0]
    assert flp_unranked.token_id == 42
    assert flp_unranked.logprob == pytest.approx(-0.35)
    assert flp_unranked.rank == 0
    assert list(flp_unranked.topk) == []

    # Decoding beam-search handoff with rank=0 (empty or synthetic 1-entry topk) keeps rank=None.
    caps_beam = build_capabilities(FakeLLM(disagg_backend="nixl", max_seq_len=64, max_beam_width=2))
    req_beam = _make_gen_only_request(
        signed_unranked,
        request_id=951,
        sampling=pb.request_pb2.SamplingParams(beam_width=2),
        output=pb.request_pb2.OutputOptions(logprobs=0, logprob_rank=True),
    )
    assert validate_request(req_beam, caps_beam) is None
    mapped_beam = map_request(req_beam, caps_beam)
    assert mapped_beam.disaggregated_params is not None
    beam_fgl = mapped_beam.disaggregated_params.first_gen_log_probs
    assert isinstance(beam_fgl, list) and len(beam_fgl) == 1
    assert isinstance(beam_fgl[0], dict)
    assert _lp_rank(beam_fgl[0][42]) == (pytest.approx(-0.35), None)

    ho_synthetic_single = pb.disagg_pb2.KvHandoff(
        disagg_request_id=952,
        ctx_endpoint="127.0.0.1:9000",
        first_gen_tokens=[42],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=42,
                logprob=-0.35,
                rank=0,
                topk=[pb.disagg_pb2.TopLogprob(token_id=42, logprob=-0.35)],
            )
        ],
    )
    decoded_single = _decode_first_gen_logprobs(
        ho_synthetic_single.first_gen_logprobs,
        simple_format=False,
    )
    assert isinstance(decoded_single[0], dict)
    assert decoded_single[0][42]["logprob"] == pytest.approx(-0.35)
    assert decoded_single[0][42]["rank"] is None

    # (b) Genuine top-k roundtrips ranks via build_signed_handoff -> decode regardless of
    # output.logprob_rank, and extract_token_logprobs omits the rank column when want_rank=False
    # while preserving exact-tie order and narrower generation-leg k slicing.
    from tensorrt_llm.executor.grpc._output_builder import extract_token_logprobs

    out_disagg_ranked = types.SimpleNamespace(
        disagg_request_id=953,
        ctx_info_endpoint="127.0.0.1:9000",
        first_gen_tokens=[42],
        first_gen_log_probs=[
            {
                42: {"logprob": -0.25, "rank": 2},
                7: {"logprob": -0.10, "rank": 1},
                9: {"logprob": -0.80, "rank": 3},
            }
        ],
    )
    signed_ranked = build_signed_handoff(
        out_disagg_ranked,
        ctx_instance_id="ctx-1",
        transfer_backend="nixl",
    )
    ho_ranked = pb.disagg_pb2.KvHandoff()
    ho_ranked.ParseFromString(signed_ranked.handoff_bytes)
    assert ho_ranked.first_gen_logprobs[0].rank == 2
    assert [int(c.token_id) for c in ho_ranked.first_gen_logprobs[0].topk] == [7, 42, 9]

    decoded_ranked = _decode_first_gen_logprobs(
        ho_ranked.first_gen_logprobs,
        simple_format=False,
    )
    assert isinstance(decoded_ranked[0], dict)
    assert list(decoded_ranked[0].keys()) == [42, 7, 9]
    assert decoded_ranked[0][42] == {"logprob": pytest.approx(-0.25), "rank": 2}
    assert decoded_ranked[0][7] == {"logprob": pytest.approx(-0.10), "rank": 1}
    assert decoded_ranked[0][9] == {"logprob": pytest.approx(-0.80), "rank": 3}

    # (c) Exact-tie ordering: context ordered [A=10 (rank 1), T=20 (rank 2)] with equal logprobs.
    # Decoding preserves ranks even when logprob_rank=False, so extract_token_logprobs emits
    # [A, T] (matching context) while omitting the rank column.
    ho_tie = pb.disagg_pb2.KvHandoff(
        disagg_request_id=954,
        ctx_endpoint="127.0.0.1:9000",
        first_gen_tokens=[20],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=20,
                logprob=-0.5,
                rank=2,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.5),
                    pb.disagg_pb2.TopLogprob(token_id=20, logprob=-0.5),
                ],
            )
        ],
    )
    decoded_tie = _decode_first_gen_logprobs(ho_tie.first_gen_logprobs, simple_format=False)
    assert isinstance(decoded_tie[0], dict)
    assert decoded_tie[0][10]["rank"] == 1
    assert decoded_tie[0][20]["rank"] == 2
    _lp_s, lp_r_false, lp_topk_false = extract_token_logprobs(
        [20], decoded_tie, want_top_k=2, want_rank=False
    )
    _lp_s2, lp_r_true, lp_topk_true = extract_token_logprobs(
        [20], decoded_tie, want_top_k=2, want_rank=True
    )
    assert lp_r_false is None
    assert lp_r_true == [2]
    assert lp_topk_false is not None and lp_topk_true is not None
    assert [tid for tid, _ in lp_topk_false[0]] == [10, 20]
    assert [tid for tid, _ in lp_topk_true[0]] == [10, 20]

    # (d) Context k=2 ([T=20 rank 1, A=10 rank 2]) with generation k=1 and logprob_rank=False:
    # keeping rank=1 on T ensures lp_topk slices to [T] instead of dropping T in favor of A.
    ho_k2 = pb.disagg_pb2.KvHandoff(
        disagg_request_id=955,
        ctx_endpoint="127.0.0.1:9000",
        first_gen_tokens=[20],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=20,
                logprob=-0.2,
                rank=1,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=20, logprob=-0.2),
                    pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.6),
                ],
            )
        ],
    )
    decoded_k2 = _decode_first_gen_logprobs(ho_k2.first_gen_logprobs, simple_format=False)
    _, lp_r_k1_false, lp_topk_k1_false = extract_token_logprobs(
        [20], decoded_k2, want_top_k=1, want_rank=False
    )
    _, lp_r_k1_true, lp_topk_k1_true = extract_token_logprobs(
        [20], decoded_k2, want_top_k=1, want_rank=True
    )
    assert lp_r_k1_false is None
    assert lp_r_k1_true == [1]
    assert lp_topk_k1_false is not None and lp_topk_k1_true is not None
    assert [tid for tid, _ in lp_topk_k1_false[0]] == [20]
    assert [tid for tid, _ in lp_topk_k1_true[0]] == [20]


def test_prompt_tail_request_trim_blocker_blocks_pretokenized_bad_word_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_trim_blocker blocks trimming for explicit token sequences, not stale string caches."""
    real_sp_cls = _import_real_sampling_params(monkeypatch)
    # Import prompt_tail cleanly even on CPU runners without compiled bindings.
    if "tensorrt_llm.disaggregated_params" not in sys.modules:

        class _DisaggScheduleStyle(enum.IntEnum):
            CONTEXT_FIRST = 0
            GENERATION_FIRST = 1

        disagg_mod = _make_stub_module(
            "tensorrt_llm.disaggregated_params",
            DisaggScheduleStyle=_DisaggScheduleStyle,
        )
        monkeypatch.setitem(sys.modules, "tensorrt_llm.disaggregated_params", disagg_mod)
    if "tensorrt_llm.executor" not in sys.modules:
        repo_root = Path(__file__).resolve().parents[4]
        exec_pkg = types.ModuleType("tensorrt_llm.executor")
        exec_pkg.__path__ = [str(repo_root / "tensorrt_llm" / "executor")]
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor", exec_pkg)
    prompt_tail_mod = importlib.import_module("tensorrt_llm.executor.prompt_tail")

    sp = real_sp_cls()
    sp._explicit_bad_word_ids = [[1, 2]]
    assert sp.bad is None
    assert sp.bad_token_ids is None

    req = types.SimpleNamespace(
        disaggregated_params=types.SimpleNamespace(
            request_type="generation_only",
            schedule_style=None,
            remote_tail_start=None,
            multimodal_positions=None,
            multimodal_embedding_handles=None,
            multimodal_hashes=None,
        ),
        multimodal_params=None,
        encoder_input_token_ids=None,
        sampling_params=sp,
    )
    blocker = prompt_tail_mod.request_trim_blocker(req, tail=8)
    assert blocker is not None
    assert "bad" in blocker.lower()

    # Stale string-derived _bad_word_ids after clearing bad=None must NOT block trimming.
    sp_cleared = real_sp_cls()
    sp_cleared._bad_word_ids = [[1, 2]]
    assert sp_cleared.bad is None
    req_cleared = types.SimpleNamespace(
        disaggregated_params=req.disaggregated_params,
        multimodal_params=None,
        encoder_input_token_ids=None,
        sampling_params=sp_cleared,
    )
    assert prompt_tail_mod.request_trim_blocker(req_cleared, tail=8) is None


def test_streaming_beam_generation_logits_rejected() -> None:
    """streaming=True + beam_width > 1 + output.tensors.generation_logits is rejected."""
    caps = build_capabilities(FakeLLM(max_beam_width=2))

    req_bad = make_basic_request(
        streaming=True,
        sampling=pb.request_pb2.SamplingParams(beam_width=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    _assert_rejected(
        req_bad,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.generation_logits",
    )

    # Non-streaming beam generation_logits remains allowed.
    req_non_stream = make_basic_request(
        streaming=False,
        sampling=pb.request_pb2.SamplingParams(beam_width=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    assert validate_request(req_non_stream, caps) is None

    # Streaming non-beam generation_logits remains allowed.
    caps_no_beam = build_capabilities(FakeLLM(max_beam_width=1))
    req_stream_single = make_basic_request(
        streaming=True,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    assert validate_request(req_stream_single, caps_no_beam) is None


def test_cap18_tracing_override_and_runtime_module_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit tracing_enabled overrides args, and loaded llmapi.tracing is probed without import."""
    llm_with_endpoint = FakeLLM(otlp_traces_endpoint="http://127.0.0.1:4318")
    llm_without_endpoint = FakeLLM(otlp_traces_endpoint=None)

    # Explicit tracing_enabled=False prevents false-positive engine_spans when init_tracer failed.
    assert (
        CapabilitiesBuilder(llm_with_endpoint, tracing_enabled=False).build().trace.engine_spans
        is False
    )
    # Explicit tracing_enabled=True advertises spans even when args.otlp_traces_endpoint is None.
    assert (
        CapabilitiesBuilder(llm_without_endpoint, tracing_enabled=True).build().trace.engine_spans
        is True
    )

    # Direct callers (tracing_enabled=None) still observe loaded llmapi.tracing.is_tracing_enabled().
    stub_tracing = _make_stub_module("tensorrt_llm.llmapi.tracing", is_tracing_enabled=lambda: True)
    monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.tracing", stub_tracing)
    assert CapabilitiesBuilder(llm_without_endpoint).build().trace.engine_spans is True


def test_mapped_sampling_params_explicit_stop_and_bad_word_helpers() -> None:
    """MappedSamplingParams exposes _get_stop_words/_get_bad_words for explicit token sequences."""
    from tensorrt_llm.executor.grpc.request_mapper import MappedSamplingParams

    sp = MappedSamplingParams(
        stop_token_ids=[5],
        bad_token_ids=[6],
        _stop_word_ids=[[99, 100]],
        _bad_word_ids=[[88, 89]],
        _explicit_stop_word_ids=[[10, 11]],
        _explicit_bad_word_ids=[[20, 21]],
    )
    # Stale _stop_word_ids/_bad_word_ids are ignored when stop/bad strings are None.
    assert sp._get_stop_words() == [[5], [10, 11]]
    assert sp._get_bad_words() == [[6], [20, 21]]

    sp.stop = ["STOP"]
    sp.bad = ["BAD"]
    assert sp._get_stop_words() == [[5], [99, 100], [10, 11]]
    assert sp._get_bad_words() == [[6], [88, 89], [20, 21]]


def test_streaming_output_tensors_require_blob_fetch_delivery() -> None:
    """Streaming generation_logits/additional_generation reject INLINE-only delivery at admission."""
    llm = FakeLLM()
    caps = CapabilitiesBuilder(
        llm,
        additional_outputs=[
            pb.capabilities_pb2.AdditionalOutputSpec(
                name="gen_hidden",
                axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION,
                dtype=pb.common_pb2.DTYPE_F32,
            ),
        ],
    ).build()
    inline_only = [pb.common_pb2.TENSOR_DELIVERY_INLINE]
    with_blob = [
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ]

    req_stream_logits = make_basic_request(
        streaming=True,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    req_stream_add_gen = make_basic_request(
        streaming=True,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(additional_generation=["gen_hidden"]),
        ),
    )
    req_nonstream_logits = make_basic_request(
        streaming=False,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True),
        ),
    )
    req_nonstream_add_gen = make_basic_request(
        streaming=False,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(additional_generation=["gen_hidden"]),
        ),
    )

    # INLINE-only negotiated deliveries reject streaming generation tensors at admission.
    _assert_rejected(
        req_stream_logits,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.generation_logits",
        negotiated_deliveries=inline_only,
    )
    _assert_rejected(
        req_stream_add_gen,
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.additional_generation",
        negotiated_deliveries=inline_only,
    )

    # Capabilities lacking BLOB_FETCH also reject streaming generation tensors even when
    # negotiated_deliveries is omitted.
    caps_inline_only = _copy_caps(caps)
    del caps_inline_only.tensor.deliveries[:]
    caps_inline_only.tensor.deliveries.append(pb.common_pb2.TENSOR_DELIVERY_INLINE)
    _assert_rejected(
        req_stream_logits,
        caps_inline_only,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.generation_logits",
    )
    _assert_rejected(
        req_stream_add_gen,
        caps_inline_only,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.additional_generation",
    )

    # Streaming requests with BLOB_FETCH negotiated succeed.
    assert validate_request(req_stream_logits, caps, negotiated_deliveries=with_blob) is None
    assert validate_request(req_stream_add_gen, caps, negotiated_deliveries=with_blob) is None

    # Non-streaming inline output tensors remain valid under INLINE-only delivery.
    assert validate_request(req_nonstream_logits, caps, negotiated_deliveries=inline_only) is None
    assert validate_request(req_nonstream_add_gen, caps, negotiated_deliveries=inline_only) is None
    assert validate_request(req_nonstream_logits, caps_inline_only) is None
    assert validate_request(req_nonstream_add_gen, caps_inline_only) is None


def test_gen_only_disagg_request_id_cannot_substitute_absent_handoff_id() -> None:
    """PHASE_GENERATION_ONLY rejects nonzero disagg.request_id when handoff.disagg_request_id is 0."""
    caps = build_capabilities(FakeLLM(disagg_backend="nixl", max_seq_len=64))

    # 1) Handoff omits disagg_request_id (0) while Request.disagg supplies nonzero request_id.
    ho_zero = pb.disagg_pb2.KvHandoff(disagg_request_id=0, ctx_endpoint="127.0.0.1:9000")
    req_mismatch_zero = _make_gen_only_request(ho_zero, request_id=4242)
    _assert_rejected(
        req_mismatch_zero,
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.request_id",
    )
    with pytest.raises(ValueError, match="handoff.disagg_request_id"):
        map_request(req_mismatch_zero, caps)

    # 2) Nonzero mismatch between disagg.request_id and handoff.disagg_request_id is also rejected.
    ho_nonzero = pb.disagg_pb2.KvHandoff(disagg_request_id=1001, ctx_endpoint="127.0.0.1:9000")
    req_mismatch_nonzero = _make_gen_only_request(ho_nonzero, request_id=1002)
    _assert_rejected(
        req_mismatch_nonzero,
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.request_id",
    )
    with pytest.raises(ValueError, match="handoff.disagg_request_id"):
        map_request(req_mismatch_nonzero, caps)

    # 3) Matching nonzero IDs remain valid.
    req_match = _make_gen_only_request(ho_nonzero, request_id=1001)
    assert validate_request(req_match, caps) is None
    mapped_match = map_request(req_match, caps)
    assert mapped_match.disaggregated_params is not None
    assert mapped_match.disaggregated_params.disagg_request_id == 1001

    # 4) Valid case where only handoff supplies disagg_request_id (disagg.request_id unset).
    req_handoff_only = make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=ho_nonzero.SerializeToString()),
        ),
    )
    assert validate_request(req_handoff_only, caps) is None
    mapped_ho_only = map_request(req_handoff_only, caps)
    assert mapped_ho_only.disaggregated_params is not None
    assert mapped_ho_only.disaggregated_params.disagg_request_id == 1001


def test_queue_age_capability_and_phase_gating() -> None:
    """CAP-13 sched.queue_age is False on aggregated/context paths while disagg gen-only honors queue_age_us."""
    caps_agg = build_capabilities(FakeLLM(disagg_backend=None))
    assert caps_agg.sched.queue_age is False
    assert caps_agg.disagg.queue_age is False

    # Aggregated request with queue_age_us is rejected when sched.queue_age is False.
    req_agg_qa = make_basic_request(queue_age_us=12500)
    _assert_rejected(
        req_agg_qa,
        caps_agg,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="queue_age_us",
    )

    caps_disagg = build_capabilities(FakeLLM(disagg_backend="nixl", max_seq_len=64))
    assert caps_disagg.sched.queue_age is False
    assert caps_disagg.disagg.queue_age is True

    # Aggregated and CONTEXT_ONLY reject queue_age_us even on a disagg-capable engine.
    _assert_rejected(
        req_agg_qa,
        caps_disagg,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="queue_age_us",
    )
    req_ctx_qa = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        queue_age_us=5000,
        disagg=pb.request_pb2.DisaggParams(
            request_id=7001,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    _assert_rejected(
        req_ctx_qa,
        caps_disagg,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="queue_age_us",
    )

    # PHASE_GENERATION_ONLY accepts queue_age_us when disagg.queue_age is True and maps orig_elapsed_s.
    ho = pb.disagg_pb2.KvHandoff(disagg_request_id=7002, ctx_endpoint="127.0.0.1:9000")
    req_gen_qa = _make_gen_only_request(ho, request_id=7002, queue_age_us=12500)
    assert validate_request(req_gen_qa, caps_disagg) is None
    mapped_gen = map_request(req_gen_qa, caps_disagg)
    assert mapped_gen.disaggregated_params is not None
    assert mapped_gen.disaggregated_params.orig_elapsed_s == pytest.approx(0.0125)

    # PHASE_GENERATION_ONLY rejects queue_age_us when disagg.queue_age is False.
    caps_no_disagg_qa = _copy_caps(caps_disagg)
    caps_no_disagg_qa.disagg.queue_age = False
    _assert_rejected(
        req_gen_qa,
        caps_no_disagg_qa,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="queue_age_us",
    )


def test_import_real_sampling_params_restores_sys_modules_and_parent_attr() -> None:
    """Stub-backed _import_real_sampling_params cleans up sys.modules and parent attr on teardown."""
    parent_pkg = sys.modules.get("tensorrt_llm")
    had_sp = "tensorrt_llm.sampling_params" in sys.modules
    orig_sp = sys.modules.get("tensorrt_llm.sampling_params")
    had_attr = parent_pkg is not None and "sampling_params" in vars(parent_pkg)
    orig_attr = (
        vars(parent_pkg).get("sampling_params") if (parent_pkg is not None and had_attr) else None
    )

    # Only run the stub-restoration check when real SamplingParams cannot already be imported
    # (or force a clean unimported state inside a nested MonkeyPatch).
    with pytest.MonkeyPatch.context() as outer_mp:
        outer_mp.delitem(sys.modules, "tensorrt_llm.sampling_params", raising=False)
        if parent_pkg is not None and "sampling_params" in vars(parent_pkg):
            outer_mp.delitem(vars(parent_pkg), "sampling_params", raising=False)
        # Force the stub fallback path deterministically by blocking torch and bindings.
        outer_mp.setitem(sys.modules, "torch", None)
        outer_mp.setitem(sys.modules, "tensorrt_llm.bindings", None)
        outer_mp.setitem(sys.modules, "tensorrt_llm.bindings.executor", None)
        if parent_pkg is not None and "bindings" in vars(parent_pkg):
            outer_mp.delitem(vars(parent_pkg), "bindings", raising=False)

        with pytest.MonkeyPatch.context() as inner_mp:
            sp_cls = _import_real_sampling_params(inner_mp)
            assert sp_cls.__name__ == "SamplingParams"
            assert "tensorrt_llm.sampling_params" in sys.modules
            assert isinstance(sys.modules.get("tensorrt_llm.bindings"), types.ModuleType)

        # After inner_mp teardown, stub-bound tensorrt_llm.sampling_params and bindings must not
        # remain cached (check __dict__ directly so tensorrt_llm.__getattr__ lazy loader is not
        # re-triggered when checking absence of the attribute).
        assert "tensorrt_llm.sampling_params" not in sys.modules
        assert sys.modules.get("tensorrt_llm.bindings") is None
        if parent_pkg is not None:
            assert "sampling_params" not in vars(parent_pkg)
            assert "bindings" not in vars(parent_pkg)

    assert ("tensorrt_llm.sampling_params" in sys.modules) == had_sp
    if had_sp:
        assert sys.modules["tensorrt_llm.sampling_params"] is orig_sp
    if parent_pkg is not None:
        assert ("sampling_params" in vars(parent_pkg)) == had_attr
        if had_attr:
            assert vars(parent_pkg)["sampling_params"] is orig_attr


def test_build_session_limits_clamps_progress_interval_below_stall_timeout() -> None:
    """build_session_limits enforces progress_interval_ms < session_stall_timeout_ms when both > 0."""
    # Progress interval strictly greater than stall timeout is clamped below stall timeout.
    lim_gt = build_session_limits(
        overrides={"session_stall_timeout_ms": 1000, "progress_interval_ms": 1500}
    )
    assert lim_gt.session_stall_timeout_ms == 1000
    assert 0 < lim_gt.progress_interval_ms < lim_gt.session_stall_timeout_ms
    assert lim_gt.progress_interval_ms == 250

    # Progress interval equal to stall timeout is also clamped strictly below stall timeout.
    lim_eq = build_session_limits(
        overrides={"session_stall_timeout_ms": 1000, "progress_interval_ms": 1000}
    )
    assert lim_eq.session_stall_timeout_ms == 1000
    assert 0 < lim_eq.progress_interval_ms < lim_eq.session_stall_timeout_ms
    assert lim_eq.progress_interval_ms == 250

    # Lowering stall timeout alone below the default progress_interval_ms (5000) clamps progress.
    lim_default_progress = build_session_limits(overrides={"session_stall_timeout_ms": 80})
    assert lim_default_progress.session_stall_timeout_ms == 80
    assert 0 < lim_default_progress.progress_interval_ms < 80
    assert lim_default_progress.progress_interval_ms == 20

    # Smallest stall timeout with a valid positive progress interval (2 ms -> 1 ms).
    lim_two = build_session_limits(
        overrides={"session_stall_timeout_ms": 2, "progress_interval_ms": 2}
    )
    assert lim_two.session_stall_timeout_ms == 2
    assert lim_two.progress_interval_ms == 1

    # stall_timeout_ms == 1 has no positive int strictly less than 1 -> cleared to 0 (default).
    lim_one = build_session_limits(
        overrides={"session_stall_timeout_ms": 1, "progress_interval_ms": 10}
    )
    assert lim_one.session_stall_timeout_ms == 1
    assert lim_one.progress_interval_ms == 0

    # Valid progress_interval_ms strictly below session_stall_timeout_ms is preserved unchanged.
    lim_valid = build_session_limits(
        overrides={"session_stall_timeout_ms": 1000, "progress_interval_ms": 200}
    )
    assert lim_valid.session_stall_timeout_ms == 1000
    assert lim_valid.progress_interval_ms == 200

    # Zero progress_interval_ms (host default) and zero stall_timeout_ms (disabled) are preserved.
    lim_zero_prog = build_session_limits(
        overrides={"session_stall_timeout_ms": 1000, "progress_interval_ms": 0}
    )
    assert lim_zero_prog.progress_interval_ms == 0
    lim_zero_stall = build_session_limits(
        overrides={"session_stall_timeout_ms": 0, "progress_interval_ms": 5000}
    )
    assert lim_zero_stall.session_stall_timeout_ms == 0
    assert lim_zero_stall.progress_interval_ms == 5000


def test_output_tensor_quota_evaluates_inline_limit_per_tensor() -> None:
    """Two non-streaming tensors each <= max_inline_tensor_bytes fit inline and do not require blob quota."""
    # vocab_size=8192 -> 4 tokens * 8192 * 4 = 131072 B (128 KiB) per tensor; combined 256 KiB > 192 KiB.
    llm = FakeLLM(vocab_size=8192, max_seq_len=64)
    caps = build_capabilities(llm)
    limits = build_session_limits(overrides={"max_inline_tensor_bytes": 192 * 1024})
    tiny_store = BlobStore(session_quota_bytes=1024, host_quota_bytes=1024, enable_shm=False)
    req_both = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=4,
        streaming=False,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
            )
        ),
    )
    inline_first = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    )
    assert (
        validate_request(
            req_both,
            caps,
            limits,
            blob_store=tiny_store,
            session_id=1,
            negotiated_deliveries=inline_first,
        )
        is None
    )

    # Streaming generation_logits always requires BLOB_FETCH and therefore still checks blob quota.
    req_stream = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=4,
        streaming=True,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
            )
        ),
    )
    err = validate_request(
        req_stream,
        caps,
        limits,
        blob_store=tiny_store,
        session_id=1,
        negotiated_deliveries=inline_first,
    )
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_OVERLOADED
    assert err.field == "output.tensors"

    # Two sequences each producing a 128 KiB non-streaming generation_logits tensor fit inline
    # individually under the 192 KiB inline limit even though their combined size (256 KiB) exceeds it.
    req_two_seq_inline = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=4,
        streaming=False,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True)
        ),
    )
    assert (
        validate_request(
            req_two_seq_inline,
            caps,
            limits,
            blob_store=tiny_store,
            session_id=1,
            negotiated_deliveries=inline_first,
        )
        is None
    )

    # Streaming 2-sequence generation_logits still requires BLOB_FETCH for every sequence.
    req_two_seq_stream = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=4,
        streaming=True,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True)
        ),
    )
    _assert_rejected(
        req_two_seq_stream,
        caps,
        pb.common_pb2.ERROR_CODE_OVERLOADED,
        expected_field="output.tensors",
        limits=limits,
        blob_store=tiny_store,
        session_id=1,
        negotiated_deliveries=inline_first,
    )

    # When each individual sequence exceeds the 192 KiB inline limit (8 * 8192 * 4 = 256 KiB),
    # non-streaming generation_logits is charged to blob quota and rejected.
    req_two_seq_over = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=8,
        streaming=False,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(generation_logits=True)
        ),
    )
    _assert_rejected(
        req_two_seq_over,
        caps,
        pb.common_pb2.ERROR_CODE_OVERLOADED,
        expected_field="output.tensors",
        limits=limits,
        blob_store=tiny_store,
        session_id=1,
        negotiated_deliveries=inline_first,
    )


def test_media_request_recompute_effective_max_tokens_metadata() -> None:
    """MEDIA non-GEN_ONLY requests record recomputation inputs and export _derive_effective_max_tokens."""
    from tensorrt_llm.executor.grpc.request_mapper import _derive_effective_max_tokens

    llm = FakeLLM(disagg_backend="nixl", max_seq_len=4096, modalities=("image",))
    llm.args.context_parallel_size = 2
    caps = build_capabilities(llm)

    # 1) AGGREGATED MEDIA request with omitted max_tokens -> recompute_effective_max_tokens=True.
    req_media_omit = pb.request_pb2.Request(
        handle=1,
        request_id="media-omit",
        prompt_tokens=[1] * 20,
        phase=pb.common_pb2.PHASE_AGGREGATED,
        stop=pb.request_pb2.StopParams(end_id=2),
        mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA),
    )
    mapped_omit = map_request(req_media_omit, caps)
    assert mapped_omit.recompute_effective_max_tokens is True
    assert mapped_omit.requested_max_tokens is None
    assert mapped_omit.max_seq_len == 4096
    assert mapped_omit.cp_size_for_max_seq_len == 2

    # Recomputing after MEDIA expansion (20 -> 1220 tokens) yields the tightened budget.
    recomp_max, recomp_clamped, _ = _derive_effective_max_tokens(
        1220,
        cp_size=mapped_omit.cp_size_for_max_seq_len,
        max_seq_len=mapped_omit.max_seq_len,
        req_max_tokens=mapped_omit.requested_max_tokens,
    )
    assert recomp_max == 4096 - (1220 // 2)
    assert recomp_clamped is False

    # With max_seq_len_counts_whole_sequence=True, cp_size_for_max_seq_len is 1.
    mapped_whole = map_request(
        req_media_omit,
        caps,
        max_seq_len_counts_whole_sequence=True,
    )
    assert mapped_whole.recompute_effective_max_tokens is True
    assert mapped_whole.cp_size_for_max_seq_len == 1
    recomp_whole, _, _ = _derive_effective_max_tokens(
        1220,
        cp_size=mapped_whole.cp_size_for_max_seq_len,
        max_seq_len=mapped_whole.max_seq_len,
        req_max_tokens=mapped_whole.requested_max_tokens,
    )
    assert recomp_whole == 4096 - 1220

    # 2) CONTEXT_ONLY MEDIA request with explicit max_tokens -> recompute=True, requested preserved.
    req_ctx_media = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        max_tokens=3000,
        disagg=pb.request_pb2.DisaggParams(
            request_id=701,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
        mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA),
    )
    mapped_ctx = map_request(req_ctx_media, caps, max_seq_len_counts_whole_sequence=True)
    assert mapped_ctx.recompute_effective_max_tokens is True
    assert mapped_ctx.requested_max_tokens == 3000
    assert mapped_ctx.max_seq_len == 4096
    assert mapped_ctx.cp_size_for_max_seq_len == 1
    recomp_ctx, recomp_ctx_clamped, _ = _derive_effective_max_tokens(
        1220,
        cp_size=mapped_ctx.cp_size_for_max_seq_len,
        max_seq_len=mapped_ctx.max_seq_len,
        req_max_tokens=mapped_ctx.requested_max_tokens,
    )
    assert recomp_ctx == 4096 - 1220
    assert recomp_ctx_clamped is True

    # 3) Non-MEDIA and GEN_ONLY requests do NOT enable recompute_effective_max_tokens.
    mapped_plain = map_request(make_basic_request(max_tokens=64), caps)
    assert mapped_plain.recompute_effective_max_tokens is False
    assert mapped_plain.requested_max_tokens == 64

    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=702,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1] * 20),
    )
    req_gen_media = _make_gen_only_request(
        ho,
        request_id=702,
        mm=pb.request_pb2.MultimodalInput(mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA),
    )
    mapped_gen = map_request(req_gen_media, caps)
    assert mapped_gen.recompute_effective_max_tokens is False


def test_client_input_shm_rejects_engine_output_prefix() -> None:
    """Client SHM references using engine-output prefix trtllm_se_out_ are rejected."""
    llm = FakeLLM(modalities=("image",))
    caps = CapabilitiesBuilder(llm, enable_shm=True).build()
    store = BlobStore(enable_shm=True)

    for bad_name in ("trtllm_se_out_abc123", "/trtllm_se_out_abc123"):
        req_mi = _make_preprocessed_request(
            model_inputs=[
                _make_tensor_model_input(
                    "image.pv",
                    dtype=pb.common_pb2.DTYPE_F32,
                    shape=[2],
                    shm=pb.common_pb2.ShmLocation(name=bad_name, offset=0, size=8),
                )
            ]
        )
        _assert_rejected(
            req_mi,
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="mm.model_inputs['image.pv']",
        )
        with pytest.raises(ValueError, match="trtllm_se_out_"):
            map_request(req_mi, caps, blob_store=store)
        with pytest.raises(ValueError, match="trtllm_se_out_"):
            map_request(req_mi, caps, blob_store=None)

        req_emb = make_basic_request(
            mm=pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
                embeddings=[
                    pb.request_pb2.PrecomputedEmbedding(
                        item_index=0,
                        tensor=pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_F32,
                            shape=[2],
                            shm=pb.common_pb2.ShmLocation(name=bad_name, offset=0, size=8),
                        ),
                    )
                ],
            )
        )
        _assert_rejected(
            req_emb,
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="mm.embeddings[0]",
        )
        with pytest.raises(ValueError, match="trtllm_se_out_"):
            map_request(req_emb, caps, blob_store=store)

    # Regular client input SHM prefix remains valid at admission.
    req_ok = _make_preprocessed_request(
        model_inputs=[
            _make_tensor_model_input(
                "image.pv",
                dtype=pb.common_pb2.DTYPE_F32,
                shape=[2],
                shm=pb.common_pb2.ShmLocation(name="trtllm_se_client_ok", offset=0, size=8),
            )
        ]
    )
    assert validate_request(req_ok, caps) is None


def test_cap14_v2_sha256_advertises_v2_sha256_64() -> None:
    """CAP-14 advertises v2_sha256_64 for V2+v2_sha256, keeping v1_block_key for V1/auto."""
    llm_v2 = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_v2.args.kv_cache_config.use_kv_cache_manager_v2 = True
    llm_v2.args.kv_cache_config.kv_cache_event_hash_algo = "v2_sha256"
    assert build_capabilities(llm_v2).kv.hash_algo == "v2_sha256_64"

    llm_v1 = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_v1.args.kv_cache_config.use_kv_cache_manager_v2 = False
    llm_v1.args.kv_cache_config.kv_cache_event_hash_algo = "v2_sha256"
    assert build_capabilities(llm_v1).kv.hash_algo == "v1_block_key"

    llm_auto = FakeLLM(kv_events_enabled=True, kv_events_streaming=False)
    llm_auto.args.kv_cache_config.use_kv_cache_manager_v2 = "auto"
    llm_auto.args.kv_cache_config.kv_cache_event_hash_algo = "v2_sha256"
    assert build_capabilities(llm_auto).kv.hash_algo == "v1_block_key"


def test_cap11_lora_max_loras_cuda_graph_fallback() -> None:
    """CAP-11 lora.max_loras uses explicit limit, 8 when unset with CUDA graphs, else 0."""
    # Explicit max_loras takes precedence regardless of CUDA graph setting.
    llm_explicit = FakeLLM(lora_max=4)
    llm_explicit.args.cuda_graph_config = types.SimpleNamespace(max_batch_size=32)
    assert build_capabilities(llm_explicit).lora.max_loras == 4

    # Unset max_loras with CUDA graphs enabled -> 8.
    llm_cg = FakeLLM()
    llm_cg.args.lora_config = types.SimpleNamespace(max_loras=None, lora_ckpt_source="hf")
    llm_cg.args.cuda_graph_config = types.SimpleNamespace(max_batch_size=32)
    assert build_capabilities(llm_cg).lora.max_loras == 8

    # Unset max_loras with legacy use_cuda_graph=True (no cuda_graph_config attr) -> 8.
    llm_legacy_cg = FakeLLM()
    llm_legacy_cg.args.lora_config = types.SimpleNamespace(max_loras=None, lora_ckpt_source="hf")
    if hasattr(llm_legacy_cg.args, "cuda_graph_config"):
        delattr(llm_legacy_cg.args, "cuda_graph_config")
    llm_legacy_cg.args.use_cuda_graph = True
    assert build_capabilities(llm_legacy_cg).lora.max_loras == 8

    # Unset max_loras with CUDA graphs disabled -> 0 (unbounded).
    llm_unbounded = FakeLLM()
    llm_unbounded.args.lora_config = types.SimpleNamespace(max_loras=None, lora_ckpt_source="hf")
    llm_unbounded.args.cuda_graph_config = None
    assert build_capabilities(llm_unbounded).lora.max_loras == 0

    # LoRA disabled -> supported=False, max_loras=0 even with CUDA graphs enabled.
    llm_no_lora = FakeLLM()
    llm_no_lora.args.lora_config = None
    llm_no_lora.args.cuda_graph_config = types.SimpleNamespace(max_batch_size=32)
    caps_no_lora = build_capabilities(llm_no_lora)
    assert caps_no_lora.lora.supported is False
    assert caps_no_lora.lora.max_loras == 0


def test_mm_io_forbids_format_and_device_keys() -> None:
    """format/device keys are removed from defaults and rejected in operator, preference, and request paths."""
    from tensorrt_llm.executor.grpc.capabilities import _DEFAULT_MM_IO_KEYS

    default_keys = {key for _mod, key, _kind in _DEFAULT_MM_IO_KEYS}
    assert default_keys.isdisjoint({"image.format", "image.device", "video.format", "video.device"})

    # 1) Requests attempting to override image/video format or device are rejected UNSUPPORTED.
    llm = FakeLLM(modalities=("image", "video"))
    caps = build_capabilities(llm)
    for forbidden_key, val in (
        ("image.device", "cuda:0"),
        ("image.format", "pt"),
        ("video.device", "cuda:1"),
        ("video.format", "np"),
    ):
        req_bad = _make_media_request(
            io_options=wire_codec.dict_to_typed_extension("mm.io", {forbidden_key: val})
        )
        _assert_rejected(
            req_bad,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            expected_field=f"mm.io.{forbidden_key}",
        )
        with pytest.raises(ValueError, match="not allowed"):
            map_request(req_bad, caps)

    # 2) Operator-registered mm.io namespace rejecting 'audio.device' even when followed by a valid key.
    bad_ext_ns = [
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.io",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="audio.device",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_STRING,
                ),
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="audio.sample_rate",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_I64,
                ),
            ],
        )
    ]
    with pytest.raises(ValueError, match="audio\\.device"):
        CapabilitiesBuilder(llm, extension_namespaces=bad_ext_ns).build()

    # 3) Input processor preferred media_io_kwargs carrying format/device fail at build time.
    llm_bad_pref = FakeLLM(modalities=("image", "video"))
    llm_bad_pref.input_processor = types.SimpleNamespace(
        supported_modalities=("image", "video"),
        get_preferred_media_io_kwargs=lambda: {
            "image": {"device": "cuda:0"},
            "video": {"num_frames": 8},
        },
    )
    with pytest.raises(ValueError, match="image\\.device"):
        build_capabilities(llm_bad_pref)

    # Permitted preferred media_io_kwargs succeed.
    llm_ok_pref = FakeLLM(modalities=("image", "video"))
    llm_ok_pref.input_processor = types.SimpleNamespace(
        supported_modalities=("image", "video"),
        get_preferred_media_io_kwargs=lambda: {"video": {"num_frames": 8}},
    )
    assert build_capabilities(llm_ok_pref).mm.modalities


def test_engine_config_max_seq_len_and_whole_sequence_divisor() -> None:
    """CapabilitiesBuilder prefers get_engine_config() and threads whole-sequence divisor consistently."""
    # 1) Rope-scaled / worker-resolved max_seq_len overrides args and HF config in a single call.
    calls: list[int] = []

    def _get_cfg() -> dict[str, object]:
        calls.append(1)
        return {"max_seq_len": 16, "max_seq_len_counts_whole_sequence": True}

    llm = FakeLLM(disagg_backend="nixl", max_seq_len=64, max_num_tokens=10)
    llm.args.context_parallel_size = 2
    llm.args.enable_chunked_prefill = False
    llm._hf_model_config = types.SimpleNamespace(max_position_embeddings=4096)
    llm._executor.get_engine_config = _get_cfg

    builder = CapabilitiesBuilder(llm)
    caps = builder.build()
    assert len(calls) == 1
    assert caps.model.max_seq_len == 16
    assert builder.max_seq_len_counts_whole_sequence is True

    # With whole-sequence=True and cp=2, max_seq_len=16 uses divisor 1 while max_num_tokens=10 keeps cp=2.
    req_len16 = make_basic_request(prompt_tokens=[1] * 16, max_tokens=2)
    _assert_rejected(
        req_len16,
        caps,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        expected_field="prompt_tokens",
        max_seq_len_counts_whole_sequence=True,
    )
    # Without whole-sequence (divisor cp=2), len=16 has eff=8 < 16 and eff=8 <= 10 -> accepted.
    assert validate_request(req_len16, caps, max_seq_len_counts_whole_sequence=False) is None

    # Prompt len=15: 15 < 16 (whole-seq max_seq_len) AND 15 // 2 = 7 <= 10 (per-rank max_num_tokens) -> accepted.
    req_len15 = make_basic_request(prompt_tokens=[1] * 15, max_tokens=4)
    assert validate_request(req_len15, caps, max_seq_len_counts_whole_sequence=True) is None
    mapped_len15 = map_request(req_len15, caps, max_seq_len_counts_whole_sequence=True)
    assert mapped_len15.effective_max_tokens == 1
    assert mapped_len15.max_tokens_clamped is True
    assert mapped_len15.cp_size_for_max_seq_len == 1

    # Prompt len=22 exceeds max_num_tokens=10 even with cp=2 (22 // 2 = 11 > 10).
    llm_big_seq = FakeLLM(max_seq_len=64, max_num_tokens=10)
    llm_big_seq.args.context_parallel_size = 2
    llm_big_seq.args.enable_chunked_prefill = False
    caps_big_seq = build_capabilities(llm_big_seq)
    _assert_rejected(
        make_basic_request(prompt_tokens=[1] * 22, max_tokens=2),
        caps_big_seq,
        pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
        expected_field="prompt_tokens",
        max_seq_len_counts_whole_sequence=True,
    )

    # Disagg GEN_ONLY handoff checks also apply divisor 1 when max_seq_len_counts_whole_sequence=True.
    ho_over = pb.disagg_pb2.KvHandoff(
        disagg_request_id=950,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1] * 12),
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=5, clamped=False),
    )
    _assert_rejected(
        _make_gen_only_request(ho_over, request_id=950, prompt_tokens=[1, 2], max_tokens=4),
        caps,
        pb.common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
        expected_field="stop.max_tokens",
        max_seq_len_counts_whole_sequence=True,
    )
    assert (
        validate_request(
            _make_gen_only_request(ho_over, request_id=950, prompt_tokens=[1, 2], max_tokens=4),
            caps,
            max_seq_len_counts_whole_sequence=False,
        )
        is None
    )

    # 2) Fallback when get_engine_config raises preserves args/HF probing.
    llm_err = FakeLLM(max_seq_len=2048)

    def _boom() -> dict[str, object]:
        raise RuntimeError("rpc timeout")

    llm_err._executor.get_engine_config = _boom
    builder_err = CapabilitiesBuilder(llm_err)
    caps_err = builder_err.build()
    assert caps_err.model.max_seq_len == 2048
    assert builder_err.max_seq_len_counts_whole_sequence is False


def test_cap15_disagg_timeout_null_clamp_and_gen_max_wait() -> None:
    """CAP-15 distinguishes missing vs explicit None timeout, clamps uint32, and sets gen_max_wait_ms."""
    uint32_max = 0xFFFFFFFF

    # Missing kv_transfer_timeout_ms -> default 60_000, gen_max_wait_ms = 0xFFFFFFFF.
    llm_missing = FakeLLM(disagg_backend="nixl")
    llm_missing.args.cache_transceiver_config = types.SimpleNamespace(backend="nixl")
    caps_missing = build_capabilities(llm_missing)
    assert caps_missing.disagg.handoff_ttl_ms == 60_000
    assert caps_missing.disagg.kv_transfer_timeout_ms == 60_000
    assert caps_missing.disagg.gen_max_wait_ms == uint32_max

    # Explicit kv_transfer_timeout_ms=None -> unbounded 0xFFFFFFFF.
    llm_none = FakeLLM(disagg_backend="nixl")
    llm_none.args.cache_transceiver_config = types.SimpleNamespace(
        backend="nixl",
        kv_transfer_timeout_ms=None,
    )
    caps_none = build_capabilities(llm_none)
    assert caps_none.disagg.handoff_ttl_ms == uint32_max
    assert caps_none.disagg.kv_transfer_timeout_ms == uint32_max
    assert caps_none.disagg.gen_max_wait_ms == uint32_max

    # Huge value (> uint32_max) clamps cleanly without protobuf overflow; <= 0 clamps to 1.
    llm_huge = FakeLLM(disagg_backend="nixl")
    llm_huge.args.cache_transceiver_config = types.SimpleNamespace(
        backend="nixl",
        kv_transfer_timeout_ms=10_000_000_000,
    )
    caps_huge = build_capabilities(llm_huge)
    assert caps_huge.disagg.handoff_ttl_ms == uint32_max
    assert caps_huge.disagg.kv_transfer_timeout_ms == uint32_max
    assert caps_huge.disagg.gen_max_wait_ms == uint32_max

    llm_zero = FakeLLM(disagg_backend="nixl")
    llm_zero.args.cache_transceiver_config = types.SimpleNamespace(
        backend="nixl",
        kv_transfer_timeout_ms=0,
    )
    caps_zero = build_capabilities(llm_zero)
    assert caps_zero.disagg.handoff_ttl_ms == 1
    assert caps_zero.disagg.kv_transfer_timeout_ms == 1
    assert caps_zero.disagg.gen_max_wait_ms == uint32_max

    # Disagg disabled -> all timing fields are 0.
    caps_off = build_capabilities(FakeLLM(disagg_backend=None))
    assert caps_off.disagg.handoff_ttl_ms == 0
    assert caps_off.disagg.kv_transfer_timeout_ms == 0
    assert caps_off.disagg.gen_max_wait_ms == 0


def test_cap03_generation_config_auto_populates_default_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When generation_config=='auto', advertised sampling/beam default_value reflects model defaults."""
    explicit_vals: dict[str, object] = {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "no_repeat_ngram_size": 3,
        "length_penalty": 0.8,
        "early_stopping": False,
    }

    # 1) generation_config == "auto" on beam-enabled model populates all matching domains.
    llm_auto = FakeLLM(max_beam_width=4)
    llm_auto.args.generation_config = "auto"
    llm_auto._generation_config_explicit_values = dict(explicit_vals)
    caps_auto = build_capabilities(llm_auto)
    assert caps_auto.sampling.temperature.default_value == pytest.approx(0.6)
    assert caps_auto.sampling.top_p.default_value == pytest.approx(0.95)
    assert caps_auto.sampling.top_k.default_value == 20
    assert caps_auto.sampling.min_p.default_value == pytest.approx(0.05)
    assert caps_auto.sampling.repetition_penalty.default_value == pytest.approx(1.1)
    assert caps_auto.sampling.no_repeat_ngram_size.default_value == 3
    assert caps_auto.beam.length_penalty.default_value == pytest.approx(0.8)
    assert caps_auto.beam.early_stopping.default_value == 0

    # 2) When generation_config is not "auto", standard defaults stay untouched.
    llm_off = FakeLLM(max_beam_width=4)
    llm_off.args.generation_config = None
    llm_off._generation_config_explicit_values = dict(explicit_vals)
    caps_off = build_capabilities(llm_off)
    assert caps_off.sampling.temperature.default_value == pytest.approx(1.0)
    assert caps_off.sampling.top_p.default_value == pytest.approx(1.0)
    assert caps_off.sampling.top_k.default_value == 0
    assert caps_off.sampling.repetition_penalty.default_value == pytest.approx(1.0)

    # 3) One-model spec + null/unsupported entries do not fail startup, preserve NO_EFFECT_ONLY
    # neutral domains (so explicit overrides succeed), log a single startup warning, and record
    # unservable defaults for pre-admission validate_request enforcement.
    llm_one = FakeLLM(enable_one_model_spec=True)
    llm_one.args.speculative_config.advanced_sampling_mode.skips_top_k = True
    llm_one.args.speculative_config.advanced_sampling_mode.skips_top_p = True
    llm_one.args.generation_config = "auto"
    llm_one._generation_config_explicit_values = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 40,
        "min_p": 0.1,
        "repetition_penalty": 1.2,
        "no_repeat_ngram_size": 4,
        "early_stopping": "never",
        "length_penalty": None,
    }
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tensorrt_llm.executor.grpc.capabilities"):
        builder_one = CapabilitiesBuilder(llm_one)
        caps_one = builder_one.build()
    assert caps_one.sampling.temperature.default_value == pytest.approx(0.7)
    assert caps_one.sampling.top_k.default_value == 0
    assert caps_one.sampling.top_p.default_value == pytest.approx(1.0)
    assert caps_one.sampling.min_p.default_value == pytest.approx(0.0)
    assert caps_one.sampling.repetition_penalty.default_value == pytest.approx(1.0)
    assert (
        caps_one.sampling.no_repeat_ngram_size.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    )
    assert list(caps_one.sampling.no_repeat_ngram_size.values) == [0]
    assert caps_one.sampling.no_repeat_ngram_size.default_value == 0
    assert not caps_one.beam.early_stopping.HasField("default_value")
    assert caps_one.beam.length_penalty.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    assert list(caps_one.beam.length_penalty.values) == [pytest.approx(0.0)]
    assert caps_one.beam.length_penalty.default_value == pytest.approx(0.0)

    unservable_fields = {d.field_name for d in builder_one.unservable_generation_defaults}
    assert unservable_fields == {"repetition_penalty", "min_p", "no_repeat_ngram_size"}
    warning_records = [r for r in caplog.records if "generation_config.json" in r.getMessage()]
    assert len(warning_records) == 1

    # Requests omitting sampling altogether or omitting any unservable default are rejected
    # before admission naming the field, generation_config.json, and neutral override value.
    err_no_sampling = validate_request(make_basic_request(), caps_one)
    assert err_no_sampling is not None
    assert err_no_sampling.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err_no_sampling.field == "sampling.repetition_penalty"
    assert "generation_config.json" in err_no_sampling.message
    assert "1.0" in err_no_sampling.message

    # Cloned/filtered capabilities (e.g. SessionService.Stream) still enforce the defaults.
    caps_one_filtered = filter_capabilities_for_minor(caps_one, pb.PROTOCOL_MINOR)
    err_filtered = validate_request(
        make_basic_request(
            sampling=pb.request_pb2.SamplingParams(repetition_penalty=1.0, min_p=0.0)
        ),
        caps_one_filtered,
    )
    assert err_filtered is not None
    assert err_filtered.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err_filtered.field == "sampling.no_repeat_ngram_size"
    assert "generation_config.json" in err_filtered.message
    assert "0" in err_filtered.message

    # Explicitly overriding all unservable defaults with their neutral values is admitted.
    req_override_ok = make_basic_request(
        sampling=pb.request_pb2.SamplingParams(
            repetition_penalty=1.0,
            min_p=0.0,
            no_repeat_ngram_size=0,
        )
    )
    assert validate_request(req_override_ok, caps_one) is None
    assert validate_request(req_override_ok, caps_one_filtered) is None


def test_tr2_14_unservable_generation_config_defaults_validation_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TR2-14: validate_request rejects omitted unservable top_p/length_penalty/greedy defaults."""
    # 1) top_p == 0.0 and length_penalty < 0.0 on a standard non-beam deploy.
    llm_bad_vals = FakeLLM(max_beam_width=1)
    llm_bad_vals.args.generation_config = "auto"
    llm_bad_vals._generation_config_explicit_values = {
        "top_p": 0.0,
        "length_penalty": -0.5,
    }
    caps_bad = build_capabilities(llm_bad_vals)

    err_top_p = validate_request(make_basic_request(), caps_bad)
    assert err_top_p is not None
    assert err_top_p.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err_top_p.field == "sampling.top_p"
    assert "generation_config.json" in err_top_p.message
    assert "1.0" in err_top_p.message

    err_lp = validate_request(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(top_p=1.0)),
        caps_bad,
    )
    assert err_lp is not None
    assert err_lp.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err_lp.field == "sampling.length_penalty"
    assert "generation_config.json" in err_lp.message
    assert "0.0" in err_lp.message

    # Explicit neutral overrides pass validation (length_penalty=0.0 accepted via NO_EFFECT_ONLY).
    assert (
        validate_request(
            make_basic_request(
                sampling=pb.request_pb2.SamplingParams(top_p=1.0, length_penalty=0.0)
            ),
            caps_bad,
        )
        is None
    )

    # 2) Explicit greedy default (temperature=0.0 or top_k=1) with num_sequences > 1.
    monkeypatch.delenv("TLLM_ALLOW_N_GREEDY_DECODING", raising=False)
    llm_greedy = FakeLLM(disagg_backend="nixl")
    llm_greedy.args.generation_config = "auto"
    llm_greedy._generation_config_explicit_values = {"temperature": 0.0, "top_k": 1}
    caps_greedy = build_capabilities(llm_greedy)

    # Single sequence (n=1) is allowed without overriding.
    assert validate_request(make_basic_request(), caps_greedy) is None

    # Aggregated n > 1 omitting temperature/top_k is rejected before admission.
    err_greedy_n = validate_request(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(num_sequences=2)),
        caps_greedy,
    )
    assert err_greedy_n is not None
    assert err_greedy_n.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err_greedy_n.field == "sampling.temperature"
    assert "generation_config.json" in err_greedy_n.message
    assert "1.0" in err_greedy_n.message

    # Overriding both greedy defaults with neutral values allows aggregated n > 1.
    assert (
        validate_request(
            make_basic_request(
                sampling=pb.request_pb2.SamplingParams(num_sequences=2, temperature=1.0, top_k=0)
            ),
            caps_greedy,
        )
        is None
    )

    # Disaggregated phase (CONTEXT_ONLY with n=1) is unaffected by the n>1 greedy rule.
    req_ctx = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    assert validate_request(req_ctx, caps_greedy) is None

    # Setting TLLM_ALLOW_N_GREEDY_DECODING=1 permits aggregated n > 1 with greedy defaults.
    monkeypatch.setenv("TLLM_ALLOW_N_GREEDY_DECODING", "1")
    assert (
        validate_request(
            make_basic_request(sampling=pb.request_pb2.SamplingParams(num_sequences=2)),
            caps_greedy,
        )
        is None
    )


def test_num_return_beams_rejected_without_beam_search() -> None:
    """sampling.num_return_beams is rejected when beam search is not active."""
    caps_no_beam = build_capabilities(FakeLLM(max_beam_width=1))
    _assert_rejected(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(num_return_beams=1)),
        caps_no_beam,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sampling.num_return_beams",
    )

    caps_beam = build_capabilities(FakeLLM(max_beam_width=4))
    req_ok = make_basic_request(
        sampling=pb.request_pb2.SamplingParams(beam_width=4, num_return_beams=2)
    )
    assert validate_request(req_ok, caps_beam) is None


def test_kv_hints_json_validation_at_admission() -> None:
    """kv.hints extra_fields and action payload/extra_fields must be valid UTF-8 JSON objects."""
    caps = build_capabilities(FakeLLM())

    req_valid = make_basic_request(
        kv=pb.request_pb2.KvParams(
            hints=pb.request_pb2.KvHints(
                protocol_version="0.1",
                message_id="m-ok",
                extra_fields=b'{"k": 1}',
                actions=[
                    pb.request_pb2.KvHintAction(
                        action_id="a1",
                        action_type="pin",
                        action_version="1",
                        payload=b"",
                        extra_fields=b'{"x": true}',
                    )
                ],
            )
        )
    )
    assert validate_request(req_valid, caps) is None

    invalid_hints_cases = [
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-bad-utf8",
            extra_fields=b"\xff\xfe",
        ),
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-bad-json",
            extra_fields=b"{not-json",
        ),
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-non-obj",
            extra_fields=b"[1, 2]",
        ),
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-bad-payload-json",
            actions=[
                pb.request_pb2.KvHintAction(
                    action_id="a1",
                    action_type="pin",
                    action_version="1",
                    payload=b"{broken",
                )
            ],
        ),
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-bad-payload-non-obj",
            actions=[
                pb.request_pb2.KvHintAction(
                    action_id="a1",
                    action_type="pin",
                    action_version="1",
                    payload=b'"scalar"',
                )
            ],
        ),
        pb.request_pb2.KvHints(
            protocol_version="0.1",
            message_id="m-bad-act-extra",
            actions=[
                pb.request_pb2.KvHintAction(
                    action_id="a1",
                    action_type="pin",
                    action_version="1",
                    payload=b"{}",
                    extra_fields=b"123",
                )
            ],
        ),
    ]
    for bad_hints in invalid_hints_cases:
        _assert_rejected(
            make_basic_request(kv=pb.request_pb2.KvParams(hints=bad_hints)),
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="kv.hints",
        )


def test_top_p_reset_ids_bounded_by_vocab_size() -> None:
    """sampling.top_p_reset_ids domain max_value and pre-admission validation enforce [0, vocab_size)."""
    caps = build_capabilities(FakeLLM(vocab_size=100))
    dom = caps.sampling.top_p_reset_ids
    assert dom.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert dom.min_value == 0
    assert dom.HasField("max_value")
    assert dom.max_value == 99

    assert (
        validate_request(
            make_basic_request(sampling=pb.request_pb2.SamplingParams(top_p_reset_ids=0)),
            caps,
        )
        is None
    )
    assert (
        validate_request(
            make_basic_request(sampling=pb.request_pb2.SamplingParams(top_p_reset_ids=99)),
            caps,
        )
        is None
    )
    for bad_id in (-1, 100, 500):
        _assert_rejected(
            make_basic_request(sampling=pb.request_pb2.SamplingParams(top_p_reset_ids=bad_id)),
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="sampling.top_p_reset_ids",
        )

    # Even if a custom capabilities snapshot advertises RANGE without max_value, vocab_size still bounds it.
    caps_no_max = pb.capabilities_pb2.Capabilities()
    caps_no_max.CopyFrom(caps)
    caps_no_max.sampling.top_p_reset_ids.ClearField("max_value")
    _assert_rejected(
        make_basic_request(sampling=pb.request_pb2.SamplingParams(top_p_reset_ids=100)),
        caps_no_max,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="sampling.top_p_reset_ids",
    )

    # When top_p_reset_ids is unsupported (beam engine), UNSUPPORTED takes precedence.
    caps_beam = build_capabilities(FakeLLM(max_beam_width=4, vocab_size=100))
    _assert_rejected(
        make_basic_request(
            sampling=pb.request_pb2.SamplingParams(beam_width=4, top_p_reset_ids=500)
        ),
        caps_beam,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="sampling.top_p_reset_ids",
    )


def test_http_media_url_rejects_ascii_control_chars() -> None:
    """MediaItem.url rejects ASCII control characters before urlparse strips them."""
    caps = build_capabilities(FakeLLM(modalities=("image",)))
    assert validate_request(_make_media_request(url="https://example.com/a.jpg"), caps) is None

    for bad_url in (
        "https://example.com/\r\nX-Injected: 1",
        "https://example.com/a\t.jpg",
        "https://example.com/a\n.jpg",
        "https://example.com/a\r.jpg",
        "https://example.com/a\x00.jpg",
        "https://example.com/a\x1f.jpg",
        "https://example.com/a\x7f.jpg",
        "\thttps://example.com/a.jpg",
    ):
        _assert_rejected(
            _make_media_request(url=bad_url),
            caps,
            pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            expected_field="mm.media",
        )


def test_encoder_output_capability_false_and_rejected_for_enc_dec() -> None:
    """CAP-07 advertises encoder_output=False even for enc-dec models and rejects requests for it."""
    caps = build_capabilities(FakeLLM(is_encoder_decoder=True))
    assert caps.model.is_encoder_decoder is True
    assert caps.outputs.encoder_output is False

    _assert_rejected(
        make_basic_request(
            output=pb.request_pb2.OutputOptions(
                tensors=pb.request_pb2.TensorOutputRequest(encoder_output=True)
            )
        ),
        caps,
        pb.common_pb2.ERROR_CODE_UNSUPPORTED,
        expected_field="output.tensors.encoder_output",
    )


def test_cuda_ipc_input_quota_aligns_with_unlimited_session_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RequestMapper passes BlobStore._max_shm_bytes() (None or host quota) when session_quota_bytes=0."""
    from tensorrt_llm.executor.grpc import request_mapper as rm_mod

    seen_max_bytes: list[int | None] = []

    def _fake_open_ipc(ref: object, *, max_bytes: int | None = None) -> object:
        del ref
        seen_max_bytes.append(max_bytes)
        return "opened-tensor"

    monkeypatch.setattr(rm_mod, "_open_cuda_ipc_ref", _fake_open_ipc)
    ref = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F16,
        shape=[1],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=0,
            mem_handle=b"\x01" * 64,
            offset=0,
            size=300 * 1024 * 1024,
        ),
    )

    store_host_cap = BlobStore(
        session_quota_bytes=0,
        host_quota_bytes=512 * 1024 * 1024,
        enable_cuda_ipc=True,
    )
    assert (
        rm_mod._decode_tensor_payload(
            ref, blob_store=store_host_cap, session_id=1, allow_cuda_ipc=True
        )
        == "opened-tensor"
    )
    assert seen_max_bytes[-1] == 512 * 1024 * 1024

    store_unlimited = BlobStore(
        session_quota_bytes=0,
        host_quota_bytes=0,
        enable_cuda_ipc=True,
    )
    assert (
        rm_mod._decode_tensor_payload(
            ref, blob_store=store_unlimited, session_id=1, allow_cuda_ipc=True
        )
        == "opened-tensor"
    )
    assert seen_max_bytes[-1] is None


def test_lr2_04_unlimited_blob_quotas_preserved_in_capabilities() -> None:
    """Capabilities and SessionLimits advertise the same effective per-session blob quota."""
    default_host = 2 * 1024 * 1024 * 1024

    # 1) Both session and host quotas 0 -> both Capabilities and SessionLimits advertise 0.
    store_unlim = BlobStore(session_quota_bytes=0, host_quota_bytes=0, enable_shm=False)
    try:
        caps = build_capabilities(FakeLLM(), blob_store=store_unlim)
        limits = build_session_limits(capabilities=caps)
        assert caps.tensor.session_blob_quota_bytes == 0
        assert caps.tensor.host_blob_quota_bytes == 0
        assert limits.session_blob_quota_bytes == 0
    finally:
        store_unlim.release_all()

    # 2) session=0 with default 2 GiB host quota -> both advertise 2 GiB.
    store_sess_zero = BlobStore(session_quota_bytes=0, enable_shm=False)
    try:
        caps = build_capabilities(FakeLLM(), blob_store=store_sess_zero)
        limits = build_session_limits(capabilities=caps)
        assert caps.tensor.session_blob_quota_bytes == default_host
        assert caps.tensor.host_blob_quota_bytes == default_host
        assert limits.session_blob_quota_bytes == default_host
    finally:
        store_sess_zero.release_all()

    # 3) host_quota < session_quota -> both advertise host_quota.
    store_host_smaller = BlobStore(
        session_quota_bytes=64 * 1024 * 1024,
        host_quota_bytes=16 * 1024 * 1024,
        enable_shm=False,
    )
    try:
        caps = build_capabilities(FakeLLM(), blob_store=store_host_smaller)
        limits = build_session_limits(capabilities=caps)
        assert caps.tensor.session_blob_quota_bytes == 16 * 1024 * 1024
        assert caps.tensor.host_blob_quota_bytes == 16 * 1024 * 1024
        assert limits.session_blob_quota_bytes == 16 * 1024 * 1024
    finally:
        store_host_smaller.release_all()

    # 4) build_session_limits ignores session_blob_quota_bytes in overrides.
    limits_override = build_session_limits(
        capabilities=caps,
        overrides={"session_blob_quota_bytes": 999_999_999, "max_submit_batch": 64},
    )
    assert limits_override.session_blob_quota_bytes == 16 * 1024 * 1024
    assert limits_override.max_submit_batch == 64

    # Direct helper checks.
    assert resolve_effective_session_blob_quota(0, 0) == 0
    assert resolve_effective_session_blob_quota(0, 4096) == 4096
    assert resolve_effective_session_blob_quota(4096, 0) == 4096
    assert resolve_effective_session_blob_quota(8192, 4096) == 4096
    assert resolve_effective_session_blob_quota(2048, 4096) == 2048


def test_lr2_05_batched_logits_processor_advertises_default_batched() -> None:
    """batched_logits_processor advertises both default_batched and default in CAP-09."""
    llm = FakeLLM()
    llm.registered_logits_processors = []
    llm.args.batched_logits_processor = object()
    caps = build_capabilities(llm)
    assert "default_batched" in caps.proc.registered_names
    assert "default" in caps.proc.registered_names

    req = make_basic_request(handle=1, prompt_tokens=[1, 2])
    req.logits_processors.append("default_batched")
    assert validate_request(req, caps) is None
    mapped = map_request(req, caps)
    assert mapped.sampling_params.apply_batched_logits_processor is True


def test_cr3_02_kv_hints_json_recursion_error_rejected_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decoder RecursionError in kv.hints returns INVALID_ARGUMENT instead of escaping."""
    import json

    caps = build_capabilities(FakeLLM())
    req = make_basic_request(handle=1, prompt_tokens=[1, 2])
    req.kv.hints.protocol_version = "0.1"
    req.kv.hints.extra_fields = b'{"a": 1}'

    def _boom(_text: str) -> object:
        raise RecursionError("maximum recursion depth exceeded while decoding JSON")

    monkeypatch.setattr(json, "loads", _boom)
    err = validate_request(req, caps)
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "kv.hints"


def test_multimodal_oov_placeholder_tokens_allowed_at_declared_spans_only() -> None:
    """OOV multimodal placeholder IDs (>= vocab_size) are allowed only from model allowlist."""

    class _TensorLike:
        def __init__(self, values: list[object]) -> None:
            self._values = values

        def tolist(self) -> list[object]:
            return list(self._values)

    class _OovFakeInputProcessor:
        def __init__(self) -> None:
            self.tllm_multimodal_token_id = 1001
            self._tllm_multimodal_token_id = 1002

        def get_mm_token_ids(self) -> _TensorLike:
            # Mix in-vocab, bool, out-of-int32, and valid OOV IDs.
            return _TensorLike([50, 1000, True, 0x80000000])

    llm = FakeLLM(vocab_size=100, max_seq_len=64, disagg_backend="nixl", modalities=("image",))
    llm.input_processor = _OovFakeInputProcessor()
    caps = build_capabilities(llm)
    allowed_oov = collect_oov_mm_placeholder_token_ids(llm, int(caps.model.vocab_size))
    assert allowed_oov == frozenset({1000, 1001, 1002})

    # Empty allowlist rejects ALL OOV IDs, even with embeddings or declared spans.
    emb_tensor = pb.common_pb2.TensorRef(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=[1, 2],
        inline_bytes=b"\x00" * 8,
    )
    req_emb_int32max = make_basic_request(
        prompt_tokens=[1, 2147483647, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            embeddings=[pb.request_pb2.PrecomputedEmbedding(item_index=0, tensor=emb_tensor)],
        ),
    )
    _assert_rejected(
        req_emb_int32max,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
    )

    # 1) PREPROCESSED prompt_tokens: allowlisted OOV IDs inside mm.items span [1, 3) accepted.
    req_ok = make_basic_request(
        prompt_tokens=[1, 1000, 1001, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[
                pb.request_pb2.MultimodalItem(
                    hash=b"\x01" * 32,
                    position=1,
                    length=2,
                )
            ],
        ),
    )
    # Without allowlist, rejected.
    _assert_rejected(
        req_ok,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
    )
    # With model allowlist, accepted.
    assert validate_request(req_ok, caps, oov_mm_placeholder_token_ids=allowed_oov) is None

    # Non-allowlisted OOV ID (e.g. 2147483647 or 1999) inside span or with embeddings is rejected.
    req_arbitrary_in_span = make_basic_request(
        prompt_tokens=[1, 2147483647, 1001, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[
                pb.request_pb2.MultimodalItem(
                    hash=b"\x01" * 32,
                    position=1,
                    length=2,
                )
            ],
        ),
    )
    _assert_rejected(
        req_arbitrary_in_span,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
        oov_mm_placeholder_token_ids=allowed_oov,
    )
    _assert_rejected(
        req_emb_int32max,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
        oov_mm_placeholder_token_ids=allowed_oov,
    )

    # Allowlisted OOV ID with embeddings and no declared mm.items spans is accepted anywhere.
    req_emb_ok = make_basic_request(
        prompt_tokens=[1, 1000, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            embeddings=[pb.request_pb2.PrecomputedEmbedding(item_index=0, tensor=emb_tensor)],
        ),
    )
    assert validate_request(req_emb_ok, caps, oov_mm_placeholder_token_ids=allowed_oov) is None

    # Allowlisted OOV token outside declared mm.items span [1, 3) is still rejected.
    req_bad_pos = make_basic_request(
        prompt_tokens=[1000, 1000, 1001, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[
                pb.request_pb2.MultimodalItem(
                    hash=b"\x01" * 32,
                    position=1,
                    length=2,
                )
            ],
        ),
    )
    _assert_rejected(
        req_bad_pos,
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
        oov_mm_placeholder_token_ids=allowed_oov,
    )

    # Plain text request without multimodal still rejects even allowlisted OOV token IDs.
    _assert_rejected(
        make_basic_request(prompt_tokens=[1, 1000, 2]),
        caps,
        pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        expected_field="prompt_tokens",
        oov_mm_placeholder_token_ids=allowed_oov,
    )

    # 2) GEN_ONLY handoff: allowlisted OOV IDs accepted anywhere on generation leg (sparse layout),
    #    non-allowlisted OOV IDs rejected with HANDOFF_INVALID, out-of-range spans rejected.
    ho_mm_sparse_ok = pb.disagg_pb2.KvHandoff(
        disagg_request_id=980,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 1000, 2, 1002]),
        multimodal=pb.disagg_pb2.MultimodalHandoff(positions=[1], lengths=[1]),
    )
    assert (
        validate_request(
            _make_gen_only_request(ho_mm_sparse_ok, request_id=980, prompt_tokens=[1, 2]),
            caps,
            oov_mm_placeholder_token_ids=allowed_oov,
        )
        is None
    )
    # Without allowlist, same handoff is rejected.
    _assert_rejected(
        _make_gen_only_request(ho_mm_sparse_ok, request_id=980, prompt_tokens=[1, 2]),
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.handoff",
    )

    # Non-allowlisted OOV token in handoff.expanded_prompt_tokens is rejected with HANDOFF_INVALID.
    ho_mm_bad_tid = pb.disagg_pb2.KvHandoff(
        disagg_request_id=981,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 1000, 2147483647, 2]),
        multimodal=pb.disagg_pb2.MultimodalHandoff(positions=[1], lengths=[2]),
    )
    _assert_rejected(
        _make_gen_only_request(ho_mm_bad_tid, request_id=981, prompt_tokens=[1, 2]),
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.handoff",
        oov_mm_placeholder_token_ids=allowed_oov,
    )

    # Out-of-range handoff.multimodal span against expanded_prompt_tokens is rejected.
    ho_mm_oob_span = pb.disagg_pb2.KvHandoff(
        disagg_request_id=982,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 1000, 2]),
        multimodal=pb.disagg_pb2.MultimodalHandoff(positions=[2], lengths=[4]),
    )
    _assert_rejected(
        _make_gen_only_request(ho_mm_oob_span, request_id=982, prompt_tokens=[1, 2]),
        caps,
        pb.common_pb2.ERROR_CODE_HANDOFF_INVALID,
        expected_field="disagg.handoff",
        oov_mm_placeholder_token_ids=allowed_oov,
    )


def test_oov_mm_placeholder_rejects_prompt_logprobs_and_no_repeat_ngram() -> None:
    """Models with OOV MM placeholders reject prompt_logprobs and effective no_repeat_ngram_size > 0."""
    allowed_oov = frozenset({1000})
    llm = FakeLLM(vocab_size=100, max_seq_len=64, disagg_backend="nixl", modalities=("image",))
    caps = build_capabilities(llm)

    # Probe resilience: get_mm_token_ids raising or returning None yields empty frozenset.
    class _BrokenProc:
        def get_mm_token_ids(self) -> object:
            raise RuntimeError("boom")

    llm._executor.input_processor = _BrokenProc()
    assert collect_oov_mm_placeholder_token_ids(llm, 100) == frozenset()

    ho_ok = pb.disagg_pb2.KvHandoff(
        disagg_request_id=985,
        ctx_endpoint="127.0.0.1:9000",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 1000, 2]),
        multimodal=pb.disagg_pb2.MultimodalHandoff(positions=[1], lengths=[1]),
    )
    ho_text = pb.disagg_pb2.KvHandoff(
        disagg_request_id=986,
        ctx_endpoint="127.0.0.1:9000",
    )
    ho_preproc_gen = pb.disagg_pb2.KvHandoff(
        disagg_request_id=987,
        ctx_endpoint="127.0.0.1:9000",
    )
    media_req = _make_media_request(url="https://example.com/img.png")
    preproc_req = make_basic_request(
        prompt_tokens=[1, 1000, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[pb.request_pb2.MultimodalItem(hash=b"\x01" * 32, position=1, length=1)],
        ),
    )
    gen_only_req = _make_gen_only_request(ho_ok, request_id=985, prompt_tokens=[1, 2])
    text_gen_only_req = _make_gen_only_request(ho_text, request_id=986, prompt_tokens=[1, 2, 3])
    preproc_gen_only_req = _make_gen_only_request(
        ho_preproc_gen,
        request_id=987,
        prompt_tokens=[1, 1000, 2],
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            items=[pb.request_pb2.MultimodalItem(hash=b"\x01" * 32, position=1, length=1)],
        ),
    )

    # 1) prompt_logprobs (including 0) rejected on MEDIA/PREPROCESSED with UNSUPPORTED under OOV
    #    allowlist, and rejected on every GENERATION_ONLY leg (multimodal or text-only) with
    #    UNSUPPORTED_IN_DISAGG.
    for base_req in (media_req, preproc_req):
        r = pb.request_pb2.Request()
        r.CopyFrom(base_req)
        r.output.prompt_logprobs = 0
        _assert_rejected(
            r,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            expected_field="output.prompt_logprobs",
            oov_mm_placeholder_token_ids=allowed_oov,
        )
        # Same request is allowed when model has no OOV placeholder IDs (in-vocab prompt only).
        if base_req is media_req:
            assert validate_request(r, caps, oov_mm_placeholder_token_ids=frozenset()) is None

    for base_gen_req in (gen_only_req, text_gen_only_req):
        r_gen = pb.request_pb2.Request()
        r_gen.CopyFrom(base_gen_req)
        r_gen.output.prompt_logprobs = 0
        _assert_rejected(
            r_gen,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            expected_field="output.prompt_logprobs",
            oov_mm_placeholder_token_ids=allowed_oov,
        )

    # 2) Explicit no_repeat_ngram_size > 0 rejected on MEDIA, PREPROCESSED (including
    #    PREPROCESSED GENERATION_ONLY), and GENERATION_ONLY with handoff.multimodal; explicit 0
    #    allowed. Text-only GENERATION_ONLY with no_repeat_ngram_size=3 is accepted.
    for base_req in (media_req, preproc_req, preproc_gen_only_req, gen_only_req):
        r_bad = pb.request_pb2.Request()
        r_bad.CopyFrom(base_req)
        r_bad.sampling.no_repeat_ngram_size = 3
        _assert_rejected(
            r_bad,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            expected_field="sampling.no_repeat_ngram_size",
            oov_mm_placeholder_token_ids=allowed_oov,
        )
        r_zero = pb.request_pb2.Request()
        r_zero.CopyFrom(base_req)
        r_zero.sampling.no_repeat_ngram_size = 0
        assert validate_request(r_zero, caps, oov_mm_placeholder_token_ids=allowed_oov) is None

    r_text_gen_nr = pb.request_pb2.Request()
    r_text_gen_nr.CopyFrom(text_gen_only_req)
    r_text_gen_nr.sampling.no_repeat_ngram_size = 3
    assert validate_request(r_text_gen_nr, caps, oov_mm_placeholder_token_ids=allowed_oov) is None

    # 3) Advertised generation_config default no_repeat_ngram_size > 0 rejects omitted field
    #    on MEDIA/PREPROCESSED/handoff.multimodal GENERATION_ONLY (with explicit 0 override),
    #    while text-only GENERATION_ONLY is accepted.
    llm_default_nr = FakeLLM(
        vocab_size=100, max_seq_len=64, disagg_backend="nixl", modalities=("image",)
    )
    llm_default_nr.args.generation_config = "auto"
    llm_default_nr._generation_config_explicit_values = {"no_repeat_ngram_size": 4}
    caps_default_nr = build_capabilities(llm_default_nr)
    assert caps_default_nr.sampling.no_repeat_ngram_size.default_value == 4
    for base_req in (media_req, preproc_req, preproc_gen_only_req, gen_only_req):
        _assert_rejected(
            base_req,
            caps_default_nr,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED,
            expected_field="sampling.no_repeat_ngram_size",
            oov_mm_placeholder_token_ids=allowed_oov,
        )
        r_override = pb.request_pb2.Request()
        r_override.CopyFrom(base_req)
        r_override.sampling.no_repeat_ngram_size = 0
        assert (
            validate_request(r_override, caps_default_nr, oov_mm_placeholder_token_ids=allowed_oov)
            is None
        )
    assert (
        validate_request(
            text_gen_only_req, caps_default_nr, oov_mm_placeholder_token_ids=allowed_oov
        )
        is None
    )

    # 4) Text-only AGGREGATED request is unaffected by OOV placeholder allowlist.
    text_req = make_basic_request(prompt_tokens=[1, 2, 3])
    text_req.output.prompt_logprobs = 0
    text_req.sampling.no_repeat_ngram_size = 3
    assert validate_request(text_req, caps, oov_mm_placeholder_token_ids=allowed_oov) is None


def test_generation_only_rejects_prompt_logprobs_without_oov_allowlist() -> None:
    """Every PHASE_GENERATION_ONLY request rejects output.prompt_logprobs even without OOV allowlist."""
    llm = FakeLLM(vocab_size=100, max_seq_len=64, disagg_backend="nixl", modalities=())
    caps = build_capabilities(llm)
    assert caps.logprobs.prompt.supported is True

    ho = pb.disagg_pb2.KvHandoff(disagg_request_id=990, ctx_endpoint="127.0.0.1:9000")
    for top_k in (0, 2):
        gen_req = _make_gen_only_request(
            ho,
            request_id=990,
            prompt_tokens=[1, 2, 3],
            output=pb.request_pb2.OutputOptions(prompt_logprobs=top_k),
        )
        _assert_rejected(
            gen_req,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            expected_field="output.prompt_logprobs",
            oov_mm_placeholder_token_ids=frozenset(),
        )
        _assert_rejected(
            gen_req,
            caps,
            pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
            expected_field="output.prompt_logprobs",
            oov_mm_placeholder_token_ids=None,
        )

    # Context-only and aggregated legs continue to accept output.prompt_logprobs.
    ctx_req = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        prompt_tokens=[1, 2, 3],
        max_tokens=1,
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
        output=pb.request_pb2.OutputOptions(prompt_logprobs=2),
    )
    assert validate_request(ctx_req, caps) is None
    agg_req = make_basic_request(
        prompt_tokens=[1, 2, 3],
        output=pb.request_pb2.OutputOptions(prompt_logprobs=2),
    )
    assert validate_request(agg_req, caps) is None


def test_unservable_generation_defaults_identity_cache_and_clone_lru() -> None:
    """Identity-checked pinned cache + bounded clone LRU prevent address reuse and sig clobbering."""
    from tensorrt_llm.executor.grpc import capabilities as cap_mod

    assert not hasattr(cap_mod, "_UNSERVABLE_GEN_DEFAULTS_REFS")
    assert not hasattr(cap_mod, "_discard_unservable_generation_defaults")

    # (a) CapabilitiesBuilder.build() pins even empty defaults () and enforces exact object identity.
    llm_empty = FakeLLM(max_beam_width=1)
    caps_empty = CapabilitiesBuilder(llm_empty).build()
    assert get_unservable_generation_defaults(caps_empty) == ()
    with cap_mod._UNSERVABLE_GEN_DEFAULTS_LOCK:
        pinned_empty = cap_mod._UNSERVABLE_GEN_DEFAULTS_BY_ID.get(id(caps_empty))
    assert pinned_empty is not None
    assert pinned_empty[0] is caps_empty
    assert pinned_empty[1] == ()

    # Reused-address / mismatched-identity entry must never be returned for a different object.
    sentinel_default = cap_mod.UnservableGenerationDefault(
        field_name="top_p",
        configured_value=0.0,
        neutral_value=1.0,
        reason="stale sentinel",
    )
    unattached_caps = pb.capabilities_pb2.Capabilities()
    unattached_id = id(unattached_caps)
    with cap_mod._UNSERVABLE_GEN_DEFAULTS_LOCK:
        cap_mod._UNSERVABLE_GEN_DEFAULTS_BY_ID[unattached_id] = (
            caps_empty,
            (sentinel_default,),
        )
        cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_LRU[unattached_id] = (
            caps_empty,
            (sentinel_default,),
        )
    try:
        assert get_unservable_generation_defaults(unattached_caps) == ()
    finally:
        with cap_mod._UNSERVABLE_GEN_DEFAULTS_LOCK:
            cap_mod._UNSERVABLE_GEN_DEFAULTS_BY_ID.pop(unattached_id, None)
            cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.pop(unattached_id, None)

    # (b) Snapshots sharing identical capability signature but distinct generation_config do not
    #     clobber each other in lookup or validate_request.
    llm_a = FakeLLM(max_beam_width=1)
    llm_a.args.generation_config = "auto"
    llm_a._generation_config_explicit_values = {"top_p": 0.0}
    caps_a = CapabilitiesBuilder(llm_a).build()

    llm_b = FakeLLM(max_beam_width=1)
    llm_b.args.generation_config = "auto"
    llm_b._generation_config_explicit_values = {}
    caps_b = CapabilitiesBuilder(llm_b).build()

    llm_c = FakeLLM(max_beam_width=1)
    llm_c.args.generation_config = "auto"
    llm_c._generation_config_explicit_values = {"length_penalty": -0.5}
    caps_c = CapabilitiesBuilder(llm_c).build()

    sig_a = cap_mod._capabilities_default_signature(caps_a)
    assert sig_a is not None
    assert sig_a == cap_mod._capabilities_default_signature(caps_b)
    assert sig_a == cap_mod._capabilities_default_signature(caps_c)

    assert [d.field_name for d in get_unservable_generation_defaults(caps_a)] == ["top_p"]
    assert get_unservable_generation_defaults(caps_b) == ()
    assert [d.field_name for d in get_unservable_generation_defaults(caps_c)] == ["length_penalty"]

    err_a = validate_request(make_basic_request(), caps_a)
    assert err_a is not None and err_a.field == "sampling.top_p"
    assert validate_request(make_basic_request(), caps_b) is None
    err_c = validate_request(make_basic_request(), caps_c)
    assert err_c is not None and err_c.field == "sampling.length_penalty"

    # (c) filter_capabilities_for_minor preserves per-snapshot defaults in the bounded LRU
    #     without leaking entries into _UNSERVABLE_GEN_DEFAULTS_BY_ID.
    clone_a = filter_capabilities_for_minor(caps_a, 0)
    clone_b = filter_capabilities_for_minor(caps_b, 0)
    clone_c = filter_capabilities_for_minor(caps_c, 0)
    assert [d.field_name for d in get_unservable_generation_defaults(clone_a)] == ["top_p"]
    assert get_unservable_generation_defaults(clone_b) == ()
    assert [d.field_name for d in get_unservable_generation_defaults(clone_c)] == ["length_penalty"]

    with cap_mod._UNSERVABLE_GEN_DEFAULTS_LOCK:
        pinned_count_before = len(cap_mod._UNSERVABLE_GEN_DEFAULTS_BY_ID)
    last_clone = clone_a
    for _ in range(cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_MAX + 32):
        last_clone = filter_capabilities_for_minor(caps_a, 0)
    with cap_mod._UNSERVABLE_GEN_DEFAULTS_LOCK:
        assert len(cap_mod._UNSERVABLE_GEN_DEFAULTS_BY_ID) == pinned_count_before
        assert (
            len(cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_LRU)
            <= cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_MAX
        )
        last_entry = cap_mod._UNSERVABLE_GEN_DEFAULTS_CLONES_LRU.get(id(last_clone))
    assert last_entry is not None
    assert last_entry[0] is last_clone
    assert [d.field_name for d in get_unservable_generation_defaults(last_clone)] == ["top_p"]


def test_output_tensor_quota_rounds_cuda_ipc_exports_to_2mib() -> None:
    """CUDA_IPC-negotiated requests charge 2 MiB-rounded units in pre-admission quota estimation."""
    two_mib = 2 * 1024 * 1024
    # vocab_size=32768 -> 4 tokens * 32768 * 4 = 524288 B (512 KiB).
    llm = FakeLLM(vocab_size=32768, max_seq_len=64)
    caps = build_capabilities(llm, enable_cuda_ipc=True)
    limits = build_session_limits(overrides={"max_inline_tensor_bytes": 256 * 1024})

    class _QuotaSpyStore:
        def __init__(self, limit_bytes: int) -> None:
            self.limit_bytes = limit_bytes
            self.checked_bytes: list[int] = []

        def check_quota(self, session_id: int, size_bytes: int) -> bool:
            del session_id
            self.checked_bytes.append(size_bytes)
            return size_bytes <= self.limit_bytes

    req_ctx = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=1,
        streaming=False,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(context_logits=True)
        ),
    )

    # 1) CUDA_IPC first charges 2 MiB for a 512 KiB context_logits tensor.
    spy_ipc = _QuotaSpyStore(limit_bytes=two_mib)
    assert (
        validate_request(
            req_ctx,
            caps,
            limits,
            blob_store=spy_ipc,
            session_id=1,
            negotiated_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
        )
        is None
    )
    assert spy_ipc.checked_bytes == [two_mib]

    tight_store = BlobStore(
        session_quota_bytes=two_mib - 1,
        host_quota_bytes=4 * two_mib,
        enable_shm=False,
        enable_cuda_ipc=True,
    )
    _assert_rejected(
        req_ctx,
        caps,
        pb.common_pb2.ERROR_CODE_OVERLOADED,
        expected_field="output.tensors",
        expected_retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
        limits=limits,
        blob_store=tight_store,
        session_id=1,
        negotiated_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
    )
    exact_store = BlobStore(
        session_quota_bytes=two_mib,
        host_quota_bytes=4 * two_mib,
        enable_shm=False,
        enable_cuda_ipc=True,
    )
    assert (
        validate_request(
            req_ctx,
            caps,
            limits,
            blob_store=exact_store,
            session_id=1,
            negotiated_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ),
        )
        is None
    )

    # 2) Non-CUDA_IPC delivery still charges exact 512 KiB bytes.
    spy_blob = _QuotaSpyStore(limit_bytes=two_mib)
    assert (
        validate_request(
            req_ctx,
            caps,
            limits,
            blob_store=spy_blob,
            session_id=1,
            negotiated_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ),
        )
        is None
    )
    assert spy_blob.checked_bytes == [512 * 1024]

    # 3) Non-streaming generation_logits rounds each per-sequence export to 2 MiB; streaming
    #    generation_logits uses BLOB_FETCH and keeps exact bytes while context_logits rounds to 2 MiB.
    req_multi_gen = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=1,
        streaming=False,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
            )
        ),
    )
    spy_multi = _QuotaSpyStore(limit_bytes=4 * two_mib)
    assert (
        validate_request(
            req_multi_gen,
            caps,
            limits,
            blob_store=spy_multi,
            session_id=1,
            negotiated_deliveries=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,),
        )
        is None
    )
    assert spy_multi.checked_bytes == [3 * two_mib]

    req_stream_both = make_basic_request(
        prompt_tokens=[1, 2, 3, 4],
        max_tokens=1,
        streaming=True,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
            )
        ),
    )
    spy_stream = _QuotaSpyStore(limit_bytes=4 * two_mib)
    assert (
        validate_request(
            req_stream_both,
            caps,
            limits,
            blob_store=spy_stream,
            session_id=1,
            negotiated_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ),
        )
        is None
    )
    assert spy_stream.checked_bytes == [two_mib + 128 * 1024]

    # 4) INLINE -> CUDA_IPC still delivers tensors <= max_inline_tensor_bytes inline (0 quota)
    #    and charges 2 MiB when spilling to CUDA_IPC.
    req_small_inline = make_basic_request(
        prompt_tokens=[1],
        max_tokens=1,
        streaming=False,
        output=pb.request_pb2.OutputOptions(
            tensors=pb.request_pb2.TensorOutputRequest(context_logits=True)
        ),
    )
    spy_inline_ipc = _QuotaSpyStore(limit_bytes=4 * two_mib)
    assert (
        validate_request(
            req_small_inline,
            caps,
            limits,
            blob_store=spy_inline_ipc,
            session_id=1,
            negotiated_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
            ),
        )
        is None
    )
    assert spy_inline_ipc.checked_bytes == []
    assert (
        validate_request(
            req_ctx,
            caps,
            limits,
            blob_store=spy_inline_ipc,
            session_id=1,
            negotiated_deliveries=(
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC,
            ),
        )
        is None
    )
    assert spy_inline_ipc.checked_bytes == [two_mib]
