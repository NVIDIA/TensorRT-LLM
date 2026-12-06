# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for CapabilityCache, Handoff (18 HTTP fields), and RequestMapper."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import datetime
import importlib.util
import os
import pickle
import struct
import sys
import tempfile
import types
from pathlib import Path

import pytest
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.llmapi.engine_client.grpc import handoff as handoff_mod
from tensorrt_llm.llmapi.engine_client.grpc import request_mapper as rm_mod
from tensorrt_llm.llmapi.engine_client.grpc.blobs import BlobClient, TensorData, encode_tensor_raw
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import (
    CapabilityCache,
    check_param_domain,
    compute_local_tokenizer_fingerprint,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineStartupError
from tensorrt_llm.llmapi.engine_client.grpc.handoff import (
    ClientDisaggregatedParams,
    ClientScheduleStyle,
    disaggregated_params_to_proto,
    signed_handoff_to_disaggregated_params,
    signed_handoff_to_http_dict,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    MappedRequest,
    PendingBlobUpload,
    RequestMapper,
    _materialize_logit_bias,
)


def _load_local_conftest() -> types.ModuleType:
    name = "_trtllm_engine_grpc_client_conftest"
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
MockTokenizer = _local_conftest.MockTokenizer
make_full_capabilities = _local_conftest.make_full_capabilities

pytestmark = pytest.mark.cpu_only


@dataclasses.dataclass
class FakeGuided:
    json: object = None
    json_object: bool = False
    regex: str | None = None
    grammar: str | None = None
    structural_tag: str | None = None
    choice: list[str] | None = None


@dataclasses.dataclass
class FakeSamplingParams:
    end_id: int | None = None
    pad_id: int | None = None
    max_tokens: int | None = 32
    min_tokens: int | None = None
    bad: object = None
    bad_token_ids: list[int] | None = None
    stop: object = None
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    embedding_bias: object = None
    logits_processor: object = None
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    beam_width_array: list[int] | None = None
    logprobs_mode: str = "raw"
    top_k: int | None = None
    top_p: float | None = None
    top_p_min: float | None = None
    top_p_reset_ids: int | None = None
    top_p_decay: float | None = None
    seed: int | None = None
    temperature: float | None = None
    beam_search_diversity_rate: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    prompt_ignore_length: int | None = None
    length_penalty: float | None = None
    early_stopping: int | None = None
    no_repeat_ngram_size: int | None = None
    min_p: float | None = None
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs_simple_format: bool = False
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_perf_metrics: bool = False
    return_routed_experts: bool = False
    additional_model_outputs: list[str] | None = None
    guided_decoding: object = None
    thinking_token_budget: int | None = None
    _thinking_start_token_ids: list[int] | None = None
    _thinking_end_token_ids: list[int] | None = None
    ignore_eos: bool = False
    detokenize: bool = True
    add_special_tokens: bool = True
    truncate_prompt_tokens: int | None = None
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True


# ============================================================================
# CapabilityCache & ParamDomain & TokenizerFingerprint tests
# ============================================================================


def test_param_domain_kinds() -> None:
    with pytest.raises(ValueError, match="not supported"):
        check_param_domain(
            "sampling.min_p",
            0.1,
            pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
            ),
            is_float=True,
        )

    dom = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    check_param_domain("sampling.top_p", 0.5, dom, is_float=True)
    check_param_domain("sampling.top_p", 1.0, dom, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("sampling.top_p", 0.0, dom, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("sampling.top_p", 1.1, dom, is_float=True)

    vdom = pb.capabilities_pb2.Uint32ParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES, values=[1, 4]
    )
    check_param_domain("sampling.beam_width", 4, vdom)
    with pytest.raises(ValueError, match="not accepted"):
        check_param_domain("sampling.beam_width", 2, vdom)

    ndom = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, default_value=1.0
    )
    check_param_domain("sampling.repetition_penalty", 1.0, ndom, is_float=True)
    with pytest.raises(ValueError, match="no-effect"):
        check_param_domain("sampling.repetition_penalty", 1.2, ndom, is_float=True)


def test_capabilities_ext_namespaces_and_explicit_handle_presence() -> None:
    """Verify CapabilityCache reads ext.namespaces and requires explicit Request.handle presence."""
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)

    # Reads CAP-20 ext.namespaces
    assert (
        cache.validate_typed_extension(
            wire_codec.dict_to_typed_extension("mm.io", {"video.num_frames": 8}), "mm.io"
        )
        is None
    )
    with pytest.raises(ValueError, match="not supported"):
        cache.validate_typed_extension(
            wire_codec.dict_to_typed_extension("mm.io", {"video.bad_key": 1}), "mm.io"
        )

    # Explicit handle presence: unset handle fails; handle=0 is explicitly present and accepted
    req_no_handle = pb.request_pb2.Request(
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    assert not req_no_handle.HasField("handle")
    with pytest.raises(ValueError, match="handle"):
        cache.validate_request(req_no_handle)

    req_zero_handle = pb.request_pb2.Request(
        handle=0,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
    )
    assert req_zero_handle.HasField("handle")
    cache.validate_request(req_zero_handle)


def test_tokenizer_fingerprint_match_mismatch_and_separate_dirs() -> None:
    tok = MockTokenizer()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        p = root / "single"
        p.mkdir()
        (p / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
        (p / "generation_config.json").write_text('{"eos_token_id": [2, 15]}', encoding="utf-8")
        fp = compute_local_tokenizer_fingerprint(tok, p)
        assert fp.vocab_size == len(tok)
        assert fp.eos_token_ids == (2, 15)
        assert fp.bos_token_id == 1
        assert len(fp.files_sha256) == 32

        caps = make_full_capabilities(
            vocab_size=fp.vocab_size,
            eos_token_ids=list(fp.eos_token_ids),
            bos_token_id=fp.bos_token_id,
            files_sha256=fp.files_sha256,
        )
        cache = CapabilityCache(caps)
        assert cache.check_tokenizer_fingerprint(tok, p, strict=True) == []

        (p / "tokenizer.json").write_text('{"version": "2.0"}', encoding="utf-8")
        with pytest.raises(EngineStartupError, match="files_sha256"):
            cache.check_tokenizer_fingerprint(tok, p, strict=True)

        # Separate tokenizer_dir vs model_dir
        tok_dir = root / "tok"
        mdl_dir = root / "mdl"
        tok_dir.mkdir()
        mdl_dir.mkdir()
        (tok_dir / "tokenizer.json").write_text('{"version": "tok-custom"}', encoding="utf-8")
        (mdl_dir / "tokenizer.json").write_text('{"version": "mdl-old"}', encoding="utf-8")
        (mdl_dir / "generation_config.json").write_text(
            '{"eos_token_id": [2, 15]}', encoding="utf-8"
        )
        fp_sep = compute_local_tokenizer_fingerprint(tok, mdl_dir, tokenizer_dir=tok_dir)
        fp_tok_only = compute_local_tokenizer_fingerprint(tok, tok_dir)
        assert fp_sep.eos_token_ids == (2, 15)
        assert fp_sep.files_sha256 == fp_tok_only.files_sha256
        assert fp_tok_only.eos_token_ids == (2,)


def test_lora_incremental_cache_sync_and_conflict() -> None:
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    a1 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=7, name="sql", path="/loras/sql", format=pb.common_pb2.LORA_FORMAT_HF
    )
    cache.sync_loras([a1])
    assert 7 in cache.loaded_loras

    a2 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=8, name="code", path="/loras/code", format=pb.common_pb2.LORA_FORMAT_HF
    )
    cache.apply_lora_set_changed(pb.common_pb2.LoraSetChanged(added=[a2], removed=[7]))
    assert 7 not in cache.loaded_loras
    assert 8 in cache.loaded_loras

    req = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path="/loras/other"),
    )
    with pytest.raises(ValueError, match="LoRA conflict"):
        cache.validate_request(req)


# ============================================================================
# Handoff bidirectional round-trip tests (native 18 HTTP fields)
# ============================================================================


def test_handoff_roundtrip_context_first_all_18_native_fields() -> None:
    """KvHandoff <-> 18 native HTTP fields works without modifying openai_protocol.DisaggregatedParams."""
    raw_logits = struct.pack("<4f", 0.1, -0.2, 0.3, 1.5)
    raw_mrope_ids = struct.pack("<6q", 0, 1, 2, 0, 1, 2)
    raw_mrope_deltas = struct.pack("<2q", 3, -1)

    orig_kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=(1 << 41) + 99,
        ctx_instance_id="ctx-0",
        ctx_engine_request_id=4242,
        ctx_dp_rank=0,
        ctx_endpoint="10.20.30.40:8888",
        transfer_backend="nixl",
        opaque_state=b"\x01\x02\x03opaque-state",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10, 12],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=10,
                logprob=-0.25,
                rank=1,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.25),
                    pb.disagg_pb2.TopLogprob(token_id=11, logprob=-1.5),
                ],
            ),
            pb.disagg_pb2.FirstTokenLogprob(token_id=12, logprob=-0.5, rank=2),
        ],
        first_gen_logits=[
            pb.common_pb2.InlineTensor(dtype=pb.common_pb2.DTYPE_F32, shape=[1, 4], data=raw_logits)
        ],
        draft_tokens=[11, 13],
        remote_tail_start=5,
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[1, 4],
            lengths=[2, 3],
            mrope_position_ids=pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_I64, shape=[2, 3], data=raw_mrope_ids
            ),
            mrope_position_deltas=pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_I64, shape=[1, 2], data=raw_mrope_deltas
            ),
        ),
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 10, 11, 12, 13]),
    )
    signed = wire_codec.sign_handoff(orig_kv, key=None, key_id="")
    assert signed.mac == b""
    prefill_usage = pb.common_pb2.PrefillUsage(prompt_tokens=10, cached_tokens=4)

    native = signed_handoff_to_disaggregated_params(signed, prefill_usage=prefill_usage)
    assert native.request_type == "context_only"
    assert native.disagg_request_id == (1 << 41) + 99
    assert native.ctx_request_id == 4242
    assert native.ctx_dp_rank == 0
    assert native.ctx_info_endpoint == "10.20.30.40:8888"
    assert native.opaque_state == b"\x01\x02\x03opaque-state"
    assert native.first_gen_tokens == [10, 12]
    assert native.draft_tokens == [11, 13]
    assert native.remote_tail_start == 5
    assert native.multimodal_positions == [1, 4]
    assert native.multimodal_lengths == [2, 3]
    assert native.ctx_usage["prompt_tokens"] == 10
    assert native.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 4
    assert len(native.first_gen_log_probs) == 2
    assert 10 in native.first_gen_log_probs[0]
    assert native.first_gen_log_probs[0][10].logprob == pytest.approx(-0.25)
    assert native.first_gen_log_probs[0][10].rank == 1
    assert len(native.first_gen_logits) == 1
    assert encode_tensor_raw(native.mrope_position_ids) == (
        pb.common_pb2.DTYPE_I64,
        [2, 3],
        raw_mrope_ids,
    )
    assert encode_tensor_raw(native.mrope_position_deltas) == (
        pb.common_pb2.DTYPE_I64,
        [1, 2],
        raw_mrope_deltas,
    )
    assert native.expanded_prompt_tokens == [1, 10, 11, 12, 13]

    # Native 18-field HTTP dict conversion (no signed_handoff_b64)
    http_dict = signed_handoff_to_http_dict(signed, prefill_usage=prefill_usage)
    assert "signed_handoff_b64" not in http_dict
    assert http_dict["ctx_dp_rank"] == 0
    assert http_dict["encoded_opaque_state"] == base64.b64encode(
        b"\x01\x02\x03opaque-state"
    ).decode("ascii")
    assert http_dict["remote_tail_start"] == 5

    # Round-trip back to GENERATION_ONLY without requiring engine_handoff_attributes on HTTP protocol
    gen_params = ClientDisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=native.first_gen_tokens,
        first_gen_log_probs=native.first_gen_log_probs,
        first_gen_logits=native.first_gen_logits,
        ctx_request_id=native.ctx_request_id,
        opaque_state=native.opaque_state,
        draft_tokens=native.draft_tokens,
        disagg_request_id=native.disagg_request_id,
        ctx_dp_rank=native.ctx_dp_rank,
        ctx_info_endpoint=native.ctx_info_endpoint,
        schedule_style=native.schedule_style,
        ctx_usage=native.ctx_usage,
        remote_tail_start=native.remote_tail_start,
        multimodal_positions=native.multimodal_positions,
        multimodal_lengths=native.multimodal_lengths,
        mrope_position_ids=native.mrope_position_ids,
        mrope_position_deltas=native.mrope_position_deltas,
        expanded_prompt_tokens=native.expanded_prompt_tokens,
    )
    phase, dp = disaggregated_params_to_proto(
        gen_params, transfer_backend="nixl", ctx_instance_id="ctx-0"
    )
    assert phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp is not None
    assert dp.request_id == (1 << 41) + 99
    assert dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    assert dp.handoff.mac == b""
    assert dp.prefill_usage.prompt_tokens == 10
    assert dp.prefill_usage.cached_tokens == 4

    rt_kv = pb.disagg_pb2.KvHandoff()
    rt_kv.ParseFromString(dp.handoff.handoff_bytes)
    assert rt_kv.disagg_request_id == orig_kv.disagg_request_id
    assert rt_kv.ctx_engine_request_id == orig_kv.ctx_engine_request_id
    assert rt_kv.HasField("ctx_dp_rank") and rt_kv.ctx_dp_rank == 0
    assert rt_kv.ctx_endpoint == orig_kv.ctx_endpoint
    assert rt_kv.opaque_state == orig_kv.opaque_state
    assert list(rt_kv.first_gen_tokens) == [10, 12]
    assert list(rt_kv.draft_tokens) == [11, 13]
    assert rt_kv.remote_tail_start == 5
    assert list(rt_kv.multimodal.positions) == [1, 4]
    assert list(rt_kv.multimodal.lengths) == [2, 3]
    assert rt_kv.multimodal.mrope_position_ids.data == raw_mrope_ids
    assert rt_kv.multimodal.mrope_position_deltas.data == raw_mrope_deltas
    assert rt_kv.first_gen_logits[0].data == raw_logits
    assert rt_kv.first_gen_logprobs[0].token_id == 10
    assert rt_kv.first_gen_logprobs[0].logprob == pytest.approx(-0.25)
    assert list(rt_kv.expanded_prompt_tokens.tokens) == [1, 10, 11, 12, 13]


def test_handoff_generation_first_signed_verify_and_picklable_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx_params = ClientDisaggregatedParams(
        request_type="context_only",
        disagg_request_id=(1 << 42) + 7,
        schedule_style=ClientScheduleStyle.GENERATION_FIRST,
    )
    phase, dp = disaggregated_params_to_proto(ctx_params)
    assert phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert dp is not None
    assert dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert dp.request_id == (1 << 42) + 7

    gen_params = ClientDisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=(1 << 42) + 7,
        ctx_info_endpoint="10.0.0.2:7777",
        schedule_style=ClientScheduleStyle.GENERATION_FIRST,
        first_gen_tokens=[11],
        first_gen_log_probs=[
            {"10": {"logprob": -0.25, "rank": 1}, "11": {"logprob": -0.75, "rank": 2}}
        ],
    )
    phase2, dp2 = disaggregated_params_to_proto(gen_params, transfer_backend="nixl")
    assert phase2 == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp2 is not None
    kv2 = pb.disagg_pb2.KvHandoff()
    kv2.ParseFromString(dp2.handoff.handoff_bytes)
    assert kv2.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert not kv2.HasField("ctx_dp_rank")
    assert kv2.ctx_endpoint == "10.0.0.2:7777"
    assert kv2.first_gen_logprobs[0].token_id == 11
    assert kv2.first_gen_logprobs[0].logprob == pytest.approx(-0.75)

    # Signed handoff verification
    key = b"super-secret-32-bytes-test-key!!"
    signed = wire_codec.sign_handoff(kv2, key=key, key_id="k1")
    unpacked = signed_handoff_to_disaggregated_params(
        signed, verify_keys={"k1": key}, require_signature=True
    )
    assert unpacked.disagg_request_id == (1 << 42) + 7
    with pytest.raises(ValueError, match="HMAC"):
        signed_handoff_to_disaggregated_params(
            signed, verify_keys={"k1": b"wrong-key"}, require_signature=True
        )

    # Picklable _ExtendedDisaggregatedParams subclass round-trip across fresh process state
    @dataclasses.dataclass(slots=True, kw_only=True)
    class _StubNativeDisaggParams:
        request_type: str | None = None
        disagg_request_id: int | None = None
        opaque_state: bytes | None = None

    fake_mod = types.ModuleType("tensorrt_llm.disaggregated_params")
    fake_mod.DisaggregatedParams = _StubNativeDisaggParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tensorrt_llm.disaggregated_params", fake_mod)
    monkeypatch.setattr(handoff_mod, "_ExtendedDisaggregatedParams", None)
    try:
        p1 = handoff_mod._make_disagg_params(
            request_type="context_only",
            disagg_request_id=7,
            opaque_state=b"abc",
            encoded_opaque_state="YWJj",
            return_prompt_token_ids_b64=True,
            resolved_thinking=True,
        )
        p2 = handoff_mod._make_disagg_params(request_type="context_only", disagg_request_id=8)
        assert type(p1) is type(p2)
        payload = pickle.dumps(p1)
        monkeypatch.setattr(handoff_mod, "_ExtendedDisaggregatedParams", None)
        rt = pickle.loads(payload)
        assert isinstance(rt, _StubNativeDisaggParams)
        assert dataclasses.asdict(rt) == dataclasses.asdict(p1)
    finally:
        monkeypatch.setattr(handoff_mod, "_ExtendedDisaggregatedParams", None)


# ============================================================================
# RequestMapper tests (all fields, scalar ModelInput, logit_bias, security)
# ============================================================================


def test_request_mapper_all_fields_scalar_model_inputs_and_ignore_eos() -> None:
    tok = MockTokenizer()
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok, extra_eos_token_ids=[2])

    @dataclasses.dataclass
    class FakeLora:
        lora_int_id: int = 42
        lora_name: str = "adapter_a"
        lora_path: str = "/models/lora_a"
        lora_ckpt_source: str = "hf"

    @dataclasses.dataclass
    class FakeSched:
        attention_dp_rank: int = 1
        attention_dp_relax: bool = False
        agent_hierarchy: list[tuple[str, int]] = dataclasses.field(
            default_factory=lambda: [("root", 0), ("sub", 3)]
        )

    @dataclasses.dataclass
    class FakeRetentionRange:
        token_start: int = 0
        token_end: int | None = 16
        priority: int = 80
        duration_ms: object = datetime.timedelta(milliseconds=1250)

    @dataclasses.dataclass
    class FakeRetention:
        token_range_retention_configs: list[object] = dataclasses.field(
            default_factory=lambda: [FakeRetentionRange()]
        )
        decode_retention_priority: int = 40
        decode_duration_ms: object = datetime.timedelta(seconds=5, milliseconds=500)
        transfer_mode: str = "dram"

    sp = FakeSamplingParams(
        max_tokens=64,
        min_tokens=2,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        top_p_decay=0.9,
        top_p_min=0.1,
        top_p_reset_ids=10,
        min_p=0.05,
        seed=123456,
        repetition_penalty=1.1,
        presence_penalty=0.2,
        frequency_penalty=0.3,
        prompt_ignore_length=4,
        no_repeat_ngram_size=3,
        stop=["STOP"],
        stop_token_ids=[15],
        bad=["foo"],
        bad_token_ids=[17],
        logprobs=5,
        prompt_logprobs=3,
        logprobs_mode="processed",
        return_context_logits=True,
        return_generation_logits=True,
        return_encoder_output=True,
        return_routed_experts=True,
        additional_model_outputs=["ctx_hidden", "gen_hidden"],
        return_perf_metrics=True,
        guided_decoding=FakeGuided(json={"type": "object"}),
        thinking_token_budget=128,
        _thinking_start_token_ids=[18],
        _thinking_end_token_ids=[19],
        embedding_bias=[0.0, 0.0, 0.5, 0.0],
    )

    mapped = asyncio.run(
        mapper.map_request(
            handle=11,
            request_id="req-all-fields",
            prompt_token_ids=[1, 10, 11, 12],
            encoder_input_tokens=[1, 16, 17],
            sampling_params=sp,
            streaming=True,
            queue_age_us=2500,
            lora_request=FakeLora(),
            cache_salt="salt-abc",
            kv_cache_retention_config=FakeRetention(),
            kv_hints={
                "protocol_version": "0.1",
                "message_id": "m-1",
                "actions": [
                    {
                        "action_id": "a-1",
                        "action_type": "pin",
                        "action_version": "1",
                        "payload": {"ttl": 10},
                        "extra_field": True,
                    }
                ],
                "top_extra": "kept",
            },
            conversation_params="conv-99",
            scheduling_params=FakeSched(),
            priority=0.8,
            trace_headers={
                "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
                "tracestate": "k=v",
            },
            logit_bias={"10": 1.5},
            logits_processor_names=["my_batch_proc"],
            multimodal_input={
                "mode": "media",
                "media": [
                    {"modality": "image", "url": "https://example.com/cat.png", "uuid": "img-u1"}
                ],
                "io_options": {"video": {"num_frames": 8}, "image": {"resize": True}},
                "processor_options": {"do_rescale": False},
            },
            return_expanded_prompt=True,
            return_time_breakdown=True,
            return_decoding_stats=True,
        )
    )
    r = mapped.request
    assert r.HasField("handle") and r.handle == 11
    assert r.request_id == "req-all-fields"
    assert list(r.prompt_tokens) == [1, 10, 11, 12]
    assert list(r.encoder_input_tokens) == [1, 16, 17]
    assert r.phase == pb.common_pb2.PHASE_AGGREGATED
    assert r.streaming is True
    assert r.queue_age_us == 2500
    assert r.mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
    assert len(r.mm.media) == 1 and r.mm.media[0].uuid == "img-u1"
    assert wire_codec.typed_extension_to_dict(r.mm.io_options) == {
        "image.resize": True,
        "video.num_frames": 8,
    }
    assert wire_codec.typed_extension_to_dict(r.mm.processor_options) == {"do_rescale": False}
    assert r.sampling.temperature == pytest.approx(0.7)
    assert r.sampling.top_k == 50
    assert r.sampling.min_p == pytest.approx(0.05)
    assert r.sampling.seed == 123456
    assert r.sampling.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_PROCESSED
    lb_map = {e.token_id: e.bias for e in r.sampling.logit_bias}
    assert lb_map == {2: pytest.approx(0.5), 10: pytest.approx(1.5)}
    assert r.stop.end_id == 2
    assert r.stop.pad_id == 0
    assert r.stop.max_tokens == 64
    assert r.stop.min_tokens == 2
    assert [list(s.tokens) for s in r.stop.sequences] == [[15], [14]]
    assert [list(s.tokens) for s in r.stop.bad_sequences] == [[17], [16]]
    assert r.output.logprobs == 5
    assert r.output.prompt_logprobs == 3
    assert r.output.tensors.context_logits is True
    assert r.output.tensors.generation_logits is True
    assert r.output.tensors.encoder_output is True
    assert r.output.tensors.routed_experts is True
    assert list(r.output.tensors.additional_context) == ["ctx_hidden"]
    assert list(r.output.tensors.additional_generation) == ["gen_hidden"]
    assert r.output.metrics.perf is True
    assert r.output.metrics.time_breakdown is True
    assert r.output.metrics.decoding_stats is True
    assert r.output.return_expanded_prompt is True
    assert mapped.thinking_budget_spec is not None
    assert mapped.thinking_budget_spec.budget == 128
    assert mapped.thinking_budget_spec.start_tokens == (18,)
    assert mapped.thinking_budget_spec.end_tokens == (19,)
    assert list(r.logits_processors) == ["my_batch_proc"]
    assert r.guided.WhichOneof("kind") == "json_schema"
    assert r.lora.adapter_id == 42 and r.lora.path == "/models/lora_a"
    assert r.sched.priority == pytest.approx(0.8)
    assert r.sched.attention_dp_rank == 1
    assert r.sched.attention_dp_relax is False
    assert [(n.agent_type, n.node_id) for n in r.sched.agent_hierarchy] == [("root", 0), ("sub", 3)]
    assert r.sched.conversation_id == "conv-99"
    assert r.kv.cache_salt == "salt-abc"
    assert r.kv.retention.decode_priority == 40
    assert r.kv.retention.decode_duration_ms == 5500
    assert r.kv.retention.ranges[0].duration_ms == 1250
    assert r.kv.hints.protocol_version == "0.1"
    assert r.kv.hints.extra_fields == b'{"top_extra":"kept"}'
    assert r.kv.hints.actions[0].extra_fields == b'{"extra_field":true}'
    assert r.trace.traceparent.startswith("00-4bf92f35")

    # Scalar ModelInput branches (bool_value / i64_value / f64_value / string_value) + tensor/i64_list
    px = TensorData(pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    emb = TensorData(pb.common_pb2.DTYPE_F32, (1, 4), struct.pack("<4f", 0.1, 0.2, 0.3, 0.4))
    m_pre = asyncio.run(
        mapper.map_request(
            handle=12,
            prompt_token_ids=[10, 11, 12],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "preprocessed",
                "items": [{"hash": b"h" * 32, "uuid": "u-1", "position": 1, "length": 2}],
                "model_inputs": {
                    "image.pixel_values": px,
                    "image.grid_thw": [1, 2, 2],
                    "video.fps": 2.5,
                    "image.is_cropped": True,
                    "image.tile_count": 4,
                    "image.layout": "nhwc",
                },
                "embeddings": [{"item_index": 0, "tensor": emb}],
            },
        )
    )
    mi_by_path = {mi.path: mi for mi in m_pre.request.mm.model_inputs}
    assert mi_by_path["image.pixel_values"].WhichOneof("value") == "tensor"
    assert mi_by_path["image.grid_thw"].WhichOneof("value") == "i64_list"
    assert mi_by_path["video.fps"].WhichOneof("value") == "f64_value"
    assert mi_by_path["video.fps"].f64_value == pytest.approx(2.5)
    assert mi_by_path["image.is_cropped"].WhichOneof("value") == "bool_value"
    assert mi_by_path["image.is_cropped"].bool_value is True
    assert mi_by_path["image.tile_count"].WhichOneof("value") == "i64_value"
    assert mi_by_path["image.tile_count"].i64_value == 4
    assert mi_by_path["image.layout"].WhichOneof("value") == "string_value"
    assert mi_by_path["image.layout"].string_value == "nhwc"

    # ignore_eos=True clears stop.sequences on wire
    sp_ign = FakeSamplingParams(stop=["STOP"], stop_token_ids=[15], ignore_eos=True)
    m_ign = asyncio.run(
        mapper.map_request(handle=13, prompt_token_ids=[10], sampling_params=sp_ign)
    )
    assert m_ign.request.stop.ignore_eos is True
    assert len(m_ign.request.stop.sequences) == 0


def test_request_mapper_guided_kinds_rejections_and_logit_bias() -> None:
    tok = MockTokenizer()
    cache = CapabilityCache(make_full_capabilities())
    mapper = RequestMapper(cache, tokenizer=tok)

    for g_obj, expected_kind in [
        (FakeGuided(json={"type": "string"}), "json_schema"),
        (FakeGuided(json_object=True), "json_object"),
        (FakeGuided(regex="[a-z]+"), "regex"),
        (FakeGuided(grammar="root ::= 'a'"), "ebnf_grammar"),
        (FakeGuided(structural_tag='{"type":"tag"}'), "structural_tag"),
        (FakeGuided(choice=["yes", "no"]), "choice"),
    ]:
        m = asyncio.run(
            mapper.map_request(
                handle=1,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(guided_decoding=g_obj),
            )
        )
        assert m.request.guided.WhichOneof("kind") == expected_kind

    with pytest.raises(ValueError, match="callable logits_processor"):
        asyncio.run(
            mapper.map_request(
                handle=2,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(logits_processor=lambda *a: None),
            )
        )
    with pytest.raises(ValueError, match="deprecated"):
        asyncio.run(
            mapper.map_request(
                handle=3,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(),
                prompt_adapter_request={"id": 1},
            )
        )
    with pytest.raises(ValueError, match="protocol_version"):
        asyncio.run(
            mapper.map_request(
                handle=4,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(),
                kv_hints={"protocol_version": "9.9", "message_id": "m", "actions": []},
            )
        )

    # Sparse/dict/dense logit_bias materialization
    assert [
        (e.token_id, e.bias) for e in _materialize_logit_bias(None, ((10, 1.5), (2, -3.25)))
    ] == [
        (2, pytest.approx(-3.25)),
        (10, pytest.approx(1.5)),
    ]
    assert [
        (e.token_id, e.bias)
        for e in _materialize_logit_bias({"10": -5.0, "12": 1.0}, ((2, 0.5), (10, 2.0)))
    ] == [
        (2, pytest.approx(0.5)),
        (10, pytest.approx(-5.0)),
        (12, pytest.approx(1.0)),
    ]
    with pytest.raises(ValueError, match="finite"):
        _materialize_logit_bias(None, ((1, float("nan")),))


def test_request_mapper_disagg_rules_local_media_guard_and_upload_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = MockTokenizer()
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)

    # 1) Generation-only handoff validation rules
    def _make_req(dp_style: int, kv: ProtoMessage) -> ProtoMessage:
        return pb.request_pb2.Request(
            handle=1,
            prompt_tokens=[1, 10],
            phase=pb.common_pb2.PHASE_GENERATION_ONLY,
            stop=pb.request_pb2.StopParams(end_id=2),
            disagg=pb.request_pb2.DisaggParams(
                request_id=77,
                schedule_style=dp_style,
                handoff=wire_codec.sign_handoff(kv),
            ),
        )

    kv_gf = pb.disagg_pb2.KvHandoff(
        disagg_request_id=77,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        ctx_endpoint="10.0.0.1:9001",
        transfer_backend="nixl",
    )
    cache.validate_request(_make_req(pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST, kv_gf))

    kv_empty = pb.disagg_pb2.KvHandoff(
        disagg_request_id=77, schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    )
    with pytest.raises(ValueError, match="first_gen_tokens"):
        cache.validate_request(_make_req(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST, kv_empty))

    caps_bench = make_full_capabilities()
    caps_bench.disagg.benchmark_gen_only = True
    CapabilityCache(caps_bench).validate_request(
        _make_req(pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST, kv_empty)
    )

    # 2) Local media symlink escape guard (TRTLLM_MEDIA_ALLOWED_INPUT_DIR)
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    ok_file = allowed_dir / "img.bin"
    ok_file.write_bytes(b"hello-media")
    secret_file = outside_dir / "secret.bin"
    secret_file.write_bytes(b"top-secret")

    monkeypatch.delenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", raising=False)
    monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_LOCAL_PATH", str(allowed_dir))
    with pytest.raises(ValueError, match="TRTLLM_MEDIA_ALLOWED_INPUT_DIR"):
        rm_mod._open_allowed_local_media_fallback(str(ok_file))

    monkeypatch.delenv("TRTLLM_MEDIA_ALLOWED_LOCAL_PATH", raising=False)
    monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(allowed_dir))
    fd = rm_mod._open_allowed_local_media_fallback(str(ok_file))
    try:
        assert os.read(fd, 64) == b"hello-media"
    finally:
        os.close(fd)

    escape_link = allowed_dir / "escape.bin"
    escape_link.symlink_to(secret_file)
    with pytest.raises(ValueError, match="Local media paths are not accepted"):
        rm_mod._open_allowed_local_media_fallback(str(escape_link))

    # 3) SHM cleanup on validation failure + upload rollback on mid-upload error
    unlinked: list[str] = []
    monkeypatch.setattr(wire_codec, "unlink_shm", lambda loc: unlinked.append(str(loc.name)))
    monkeypatch.setattr(
        wire_codec,
        "write_shm_bytes",
        lambda raw: pb.common_pb2.ShmLocation(name="trtllm_eng_test_leak", offset=0, size=len(raw)),
    )
    blob_client = BlobClient(None)
    caps_strict = make_full_capabilities()
    caps_strict.tensor.max_inline_bytes = 8
    strict_mapper = RequestMapper(
        CapabilityCache(caps_strict), blob_client=blob_client, tokenizer=tok, prefer_shm=True
    )
    big_tensor = TensorData(pb.common_pb2.DTYPE_F32, (2, 4), b"\x00" * 32)
    with pytest.raises(ValueError, match="not registered"):
        strict_mapper.prepare_request(
            handle=55,
            prompt_token_ids=[1, 10],
            multimodal_input={"mode": "preprocessed", "model_inputs": {"bad_path": big_tensor}},
            max_request_bytes=1024 * 1024,
        )
    assert 55 not in blob_client._owned_shm_by_handle
    assert "trtllm_eng_test_leak" in unlinked

    async def _check_upload_rollback() -> None:
        released_ids: list[int] = []
        upload_calls = 0

        class _FlakyBlobClient(BlobClient):
            async def upload_blob(self, data: bytes, **_kw: object) -> ProtoMessage:
                nonlocal upload_calls
                upload_calls += 1
                if upload_calls == 1:
                    return pb.common_pb2.BlobLocation(blob_id=901, size=len(data))
                raise RuntimeError("upload 2 failed")

            async def release_blobs(self, *, blob_ids: object = (), **_kw: object) -> int:
                assert isinstance(blob_ids, (list, tuple, set))
                released_ids.extend(int(b) for b in blob_ids)
                return len(released_ids)

        flaky = _FlakyBlobClient(None)
        m = RequestMapper(cache, blob_client=flaky, tokenizer=tok)
        dummy_mapped = MappedRequest(
            request=pb.request_pb2.Request(handle=70, prompt_tokens=[1]),
            stop_sequence_entries=[],
            tensor_keepalives=[],
        )
        pending = [
            PendingBlobUpload(raw=b"aaa", attach=lambda _loc: None),
            PendingBlobUpload(raw=b"bbb", attach=lambda _loc: None),
        ]
        with pytest.raises(RuntimeError, match="upload 2 failed"):
            await m.complete_request_uploads(dummy_mapped, pending, validate=False)
        assert released_ids == [901]

    asyncio.run(_check_upload_rollback())


# ============================================================================
# Cluster 1 regression tests (P10, P13, P14, P15, P21, P22, P26, P33, P34, P6)
# ============================================================================


def test_p21_context_only_preserves_caller_max_tokens() -> None:
    tok = MockTokenizer()
    mapper = RequestMapper(CapabilityCache(make_full_capabilities()), tokenizer=tok)
    dp = ClientDisaggregatedParams(request_type="context_only")
    mapped = asyncio.run(
        mapper.map_request(
            handle=21,
            prompt_token_ids=[1, 10, 11],
            sampling_params=FakeSamplingParams(max_tokens=128),
            disaggregated_params=dp,
        )
    )
    assert mapped.request.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert mapped.request.stop.max_tokens == 128

    # When caller leaves max_tokens unset, do not force max_tokens=1 either.
    mapped_unset = asyncio.run(
        mapper.map_request(
            handle=22,
            prompt_token_ids=[1, 10, 11],
            sampling_params=FakeSamplingParams(max_tokens=None),
            disaggregated_params=dp,
        )
    )
    assert mapped_unset.request.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert not mapped_unset.request.stop.HasField("max_tokens")


def test_p22_signed_handoff_byte_identical_roundtrip_and_transfer_backend() -> None:
    secret = b"ctx-signing-secret-key-0123456789"
    ticket = pb.disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-node-7",
        transfer_backend="ucx",
        endpoint="10.1.2.3:9090",
        issued_at_unix_ms=1700000000000,
        ttl_ms=60000,
        key_id="k-prod-1",
        mac=b"\xab" * 32,
    )
    kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=4242,
        ctx_instance_id="ctx-node-7",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        transfer_backend="ucx",
        opaque_state=b"opaque-kv-state",
        first_gen_tokens=[10],
        ctx_dp_rank=2,
        ctx_endpoint="10.1.2.3:9090",
        request_digest=b"digest-bytes-1234",
        digest_version=3,
        expires_after_ms=60000,
        effective_max_tokens=pb.disagg_pb2.EffectiveMaxTokens(value=256, clamped=True),
        rendezvous_ticket=ticket,
    )
    signed = wire_codec.sign_handoff(kv, key=secret, key_id="k-prod-1")
    assert signed.mac
    assert signed.key_id == "k-prod-1"

    params = signed_handoff_to_disaggregated_params(signed)
    assert params.signed_handoff_bytes == signed.SerializeToString()
    assert params.transfer_backend == "ucx"
    assert params.ctx_instance_id == "ctx-node-7"
    assert params.request_digest == b"digest-bytes-1234"
    assert params.digest_version == 3
    assert params.expires_after_ms == 60000
    assert params.effective_max_tokens == 256
    assert params.effective_max_tokens_clamped is True
    assert params.rendezvous_ticket == ticket.SerializeToString()

    # Re-mapping to proto with a DIFFERENT gen engine transfer_backend must keep
    # the original SignedHandoff bytes, MAC, key_id, and ctx transfer_backend intact.
    gen_params = dataclasses.replace(params, request_type="generation_only")
    phase, disagg_proto = disaggregated_params_to_proto(
        gen_params, transfer_backend="nixl", ctx_instance_id="gen-node-override"
    )
    assert phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert disagg_proto is not None
    assert disagg_proto.handoff.SerializeToString() == signed.SerializeToString()
    assert disagg_proto.handoff.mac == signed.mac
    assert disagg_proto.handoff.key_id == "k-prod-1"
    kv_out = wire_codec.verify_and_unpack_handoff(
        disagg_proto.handoff, keys={"k-prod-1": secret}, require_signature=True
    )
    assert kv_out.transfer_backend == "ucx"
    assert kv_out.ctx_instance_id == "ctx-node-7"
    assert kv_out.request_digest == b"digest-bytes-1234"
    assert kv_out.digest_version == 3
    assert kv_out.expires_after_ms == 60000
    assert kv_out.effective_max_tokens.value == 256
    assert kv_out.effective_max_tokens.clamped is True
    assert kv_out.rendezvous_ticket.SerializeToString() == ticket.SerializeToString()

    # HTTP JSON dict roundtrip (stripped of Python object attrs) must ALSO preserve SignedHandoff
    # via engine_handoff_attributes without exposing top-level signed_handoff_b64.
    http_dict = signed_handoff_to_http_dict(signed)
    assert "signed_handoff_b64" not in http_dict
    http_params = ClientDisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=list(http_dict["first_gen_tokens"]),  # type: ignore[arg-type]
        ctx_request_id=int(http_dict["ctx_request_id"]),  # type: ignore[arg-type]
        opaque_state=base64.b64decode(str(http_dict["encoded_opaque_state"])),
        engine_handoff_attributes=str(http_dict["engine_handoff_attributes"]),
    )
    _, disagg_from_http = disaggregated_params_to_proto(http_params, transfer_backend="nixl")
    assert disagg_from_http is not None
    assert disagg_from_http.handoff.SerializeToString() == signed.SerializeToString()
    wire_codec.verify_and_unpack_handoff(
        disagg_from_http.handoff, keys={"k-prod-1": secret}, require_signature=True
    )

    # Field-only rebuild (no original signed bytes) must prefer ctx transfer_backend over fallback.
    plain_ctx = ClientDisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=99,
        first_gen_tokens=[10],
        transfer_backend="ucx",
        ctx_instance_id="ctx-manual",
        request_digest=b"abcd",
        digest_version=2,
        expires_after_ms=1234,
        effective_max_tokens=50,
        effective_max_tokens_clamped=True,
        rendezvous_ticket=ticket.SerializeToString(),
    )
    _, disagg_rebuilt = disaggregated_params_to_proto(plain_ctx, transfer_backend="nixl")
    assert disagg_rebuilt is not None
    kv_rebuilt = wire_codec.verify_and_unpack_handoff(disagg_rebuilt.handoff)
    assert kv_rebuilt.transfer_backend == "ucx"
    assert kv_rebuilt.ctx_instance_id == "ctx-manual"
    assert kv_rebuilt.request_digest == b"abcd"
    assert kv_rebuilt.digest_version == 2
    assert kv_rebuilt.expires_after_ms == 1234
    assert kv_rebuilt.effective_max_tokens.value == 50
    assert kv_rebuilt.effective_max_tokens.clamped is True
    assert kv_rebuilt.rendezvous_ticket.SerializeToString() == ticket.SerializeToString()


def test_p26_handoff_bf16_logits_to_fp16_and_mm_span_guards() -> None:
    # BF16 representations of [1.5, -2.0, 0.0, 1e30] (upper 16 bits of IEEE float32).
    f32_vals = [1.5, -2.0, 0.0, 1e30]
    bf16_raw = b"".join(struct.pack("<f", v)[2:4] for v in f32_vals)
    kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=88,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        first_gen_logits=[
            pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_BF16,
                shape=[1, 4],
                data=bf16_raw,
            )
        ],
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[1, 5],
            lengths=[4],  # mismatched length -> must not pass invalid spans
        ),
    )
    signed = wire_codec.sign_handoff(kv)
    http_dict = signed_handoff_to_http_dict(signed)
    logits_list = http_dict["first_gen_logits"]
    assert isinstance(logits_list, list) and len(logits_list) == 1
    assert logits_list[0]["dtype"] == "float16"
    assert logits_list[0]["shape"] == [1, 4]
    fp16_decoded = struct.unpack("<4e", base64.b64decode(str(logits_list[0]["data"])))
    assert fp16_decoded[0] == pytest.approx(1.5)
    assert fp16_decoded[1] == pytest.approx(-2.0)
    assert fp16_decoded[2] == pytest.approx(0.0)
    assert fp16_decoded[3] == float("inf")
    assert http_dict["multimodal_positions"] is None
    assert http_dict["multimodal_lengths"] is None

    params = signed_handoff_to_disaggregated_params(signed)
    assert params.multimodal_positions is None
    assert params.multimodal_lengths is None

    # Empty multimodal spans must also map to None rather than empty lists.
    kv_empty_mm = pb.disagg_pb2.KvHandoff(
        disagg_request_id=89,
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10],
        multimodal=pb.disagg_pb2.MultimodalHandoff(),
    )
    params_empty = signed_handoff_to_disaggregated_params(wire_codec.sign_handoff(kv_empty_mm))
    assert params_empty.multimodal_positions is None
    assert params_empty.multimodal_lengths is None


def test_p33_metrics_perf_default_and_explicit_queue_age_and_conversation_id() -> None:
    tok = MockTokenizer()
    caps = make_full_capabilities()
    caps.metrics.perf = False
    caps.sched.queue_age = False
    caps.sched.conversation_id = False
    cache = CapabilityCache(caps)

    # Default return_perf_metrics_default=True must NOT trigger perf validation error when unsupported.
    mapper = RequestMapper(cache, tokenizer=tok, return_perf_metrics_default=True)
    mapped = asyncio.run(
        mapper.map_request(
            handle=33, prompt_token_ids=[1, 10], sampling_params=FakeSamplingParams()
        )
    )
    assert not (mapped.request.HasField("output") and mapped.request.output.metrics.perf)

    # Explicit per-request return_perf_metrics=True MUST be rejected when caps.metrics.perf is False.
    with pytest.raises(ValueError, match="output.metrics.perf"):
        asyncio.run(
            mapper.map_request(
                handle=34,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(return_perf_metrics=True),
            )
        )

    # Explicit queue_age_us must be populated and rejected (not silently dropped).
    with pytest.raises(ValueError, match="queue_age_us"):
        asyncio.run(
            mapper.map_request(
                handle=35,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                queue_age_us=500,
            )
        )

    # Explicit conversation_id must be populated and rejected (not silently dropped).
    with pytest.raises(ValueError, match="conversation_id"):
        asyncio.run(
            mapper.map_request(
                handle=36,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                conversation_params="conv-123",
            )
        )


def test_p34_capabilities_parity_fail_closed_and_validation_rules() -> None:
    # 1) Missing submessages fail closed.
    empty_cache = CapabilityCache(pb.capabilities_pb2.Capabilities())
    with pytest.raises(ValueError, match="encoder_input_tokens"):
        empty_cache.validate_request(
            pb.request_pb2.Request(handle=1, prompt_tokens=[1], encoder_input_tokens=[2])
        )
    with pytest.raises(ValueError, match="stop.min_tokens"):
        empty_cache.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2, min_tokens=4),
            )
        )
    with pytest.raises(ValueError, match="sampling.temperature"):
        empty_cache.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(temperature=0.5),
            )
        )

    # 2) PHASE_AGGREGATED validated against caps.disagg.phases.
    caps_gen_only = make_full_capabilities()
    caps_gen_only.disagg.ClearField("phases")
    caps_gen_only.disagg.phases.append(pb.common_pb2.PHASE_GENERATION_ONLY)
    with pytest.raises(ValueError, match="phase="):
        CapabilityCache(caps_gen_only).validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                phase=pb.common_pb2.PHASE_AGGREGATED,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
        )

    # 3) Non-UNSPECIFIED logprobs_mode rejected when caps.logprobs.modes is empty.
    caps_no_lp_modes = make_full_capabilities()
    caps_no_lp_modes.logprobs.ClearField("modes")
    with pytest.raises(ValueError, match="logprobs_mode"):
        CapabilityCache(caps_no_lp_modes).validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(
                    logprobs_mode=pb.request_pb2.LOGPROBS_MODE_RAW
                ),
            )
        )
    # Default RequestMapper with FakeSamplingParams(logprobs_mode="raw") must still succeed
    # when caps.logprobs.modes is empty (no explicit logprobs requested).
    m_no_modes = RequestMapper(CapabilityCache(caps_no_lp_modes), tokenizer=MockTokenizer())
    res_no_modes = asyncio.run(
        m_no_modes.map_request(
            handle=2, prompt_token_ids=[1, 10], sampling_params=FakeSamplingParams()
        )
    )
    assert res_no_modes.request.sampling.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED

    # 4) chunked_prefill=False rejects eff_prompt > max_num_tokens.
    caps_no_chunk = make_full_capabilities()
    caps_no_chunk.model.chunked_prefill = False
    caps_no_chunk.model.max_num_tokens = 4
    with pytest.raises(ValueError, match="without chunked_prefill"):
        CapabilityCache(caps_no_chunk).validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1, 2, 3, 4, 5],
                stop=pb.request_pb2.StopParams(end_id=2),
            )
        )

    # 5) logit_bias vocab_size and [-100, 100] bounds.
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    with pytest.raises(ValueError, match="outside"):
        cache.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(
                    logit_bias=[pb.request_pb2.LogitBias(token_id=999999, bias=1.0)]
                ),
            )
        )
    with pytest.raises(ValueError, match="-100, 100"):
        cache.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(
                    logit_bias=[pb.request_pb2.LogitBias(token_id=5, bias=150.0)]
                ),
            )
        )
    with pytest.raises(ValueError, match="-100, 100"):
        _materialize_logit_bias(None, ((5, -101.0),))

    # 6) attention_dp_relax, attention_dp_rank < attention_dp_size, and num_sequences == 1.
    caps_dp = make_full_capabilities()
    caps_dp.parallel.attention_dp_size = 2
    caps_dp.sched.dp_targeting = True
    cache_dp = CapabilityCache(caps_dp)
    with pytest.raises(ValueError, match="attention_dp_rank"):
        cache_dp.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sched=pb.request_pb2.SchedulingParams(attention_dp_rank=2),
            )
        )
    with pytest.raises(ValueError, match="num_sequences > 1"):
        cache_dp.validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(num_sequences=2),
                sched=pb.request_pb2.SchedulingParams(attention_dp_rank=0),
            )
        )
    caps_no_dp = make_full_capabilities()
    caps_no_dp.sched.dp_targeting = False
    with pytest.raises(ValueError, match="attention_dp_relax"):
        CapabilityCache(caps_no_dp).validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sched=pb.request_pb2.SchedulingParams(attention_dp_relax=True),
            )
        )

    # 7) beam_width validated even when domain kind == UNSUPPORTED.
    caps_no_beam = make_full_capabilities()
    caps_no_beam.beam.beam_width.kind = pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    with pytest.raises(ValueError, match="sampling.beam_width"):
        CapabilityCache(caps_no_beam).validate_request(
            pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[1],
                stop=pb.request_pb2.StopParams(end_id=2),
                sampling=pb.request_pb2.SamplingParams(beam_width=2),
            )
        )


def test_p14_p6_p13_session_limits_media_guards_preprocessed_mm_and_kv_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = MockTokenizer()

    # 1) SessionLimits.max_inline_tensor_bytes tightens inline threshold.
    caps = make_full_capabilities()
    caps.tensor.max_inline_bytes = 1024 * 1024
    cache = CapabilityCache(caps)
    blob_client = BlobClient(None)
    mapper = RequestMapper(cache, blob_client=blob_client, tokenizer=tok)
    mapper.set_session_limits(pb.session_pb2.SessionLimits(max_inline_tensor_bytes=16))

    media_bytes = b"\x89PNG" + b"\x00" * 32
    mapped, pending = mapper.prepare_request(
        handle=61,
        prompt_token_ids=[1, 10],
        sampling_params=FakeSamplingParams(),
        multimodal_input={"mode": "media", "media": [{"modality": "image", "data": media_bytes}]},
    )
    assert len(pending) == 1
    assert mapped.request.mm.media[0].WhichOneof("source") == "blob"

    # 2) MEDIA_SOURCE_KIND_BLOB not advertised -> reject oversized media instead of creating blob.
    caps_no_blob = make_full_capabilities()
    caps_no_blob.mm.ClearField("media_sources")
    caps_no_blob.mm.media_sources.append(pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA)
    mapper_no_blob = RequestMapper(
        CapabilityCache(caps_no_blob),
        blob_client=blob_client,
        tokenizer=tok,
        max_inline_tensor_bytes=16,
    )
    with pytest.raises(ValueError, match="MEDIA_SOURCE_KIND_BLOB"):
        mapper_no_blob.prepare_request(
            handle=62,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "data": media_bytes}],
            },
        )

    # 3) SEC-04: data: URL validation (non-base64 rejected locally, invalid b64 -> ValueError,
    #    oversized base64 rejected BEFORE b64decode).
    with pytest.raises(ValueError, match="base64-encoded"):
        mapper.prepare_request(
            handle=63,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "url": "data:image/png,not-base64"}],
            },
        )
    with pytest.raises(ValueError, match="Invalid base64"):
        mapper.prepare_request(
            handle=64,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "url": "data:image/png;base64,!!!notb64!!!"}],
            },
        )
    monkeypatch.setattr(rm_mod, "_MAX_LOCAL_MEDIA_BYTES", 12)
    b64_called = False
    orig_b64decode = rm_mod.base64.b64decode

    def _spy_b64decode(*a: object, **kw: object) -> bytes:
        nonlocal b64_called
        b64_called = True
        return orig_b64decode(*a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(rm_mod.base64, "b64decode", _spy_b64decode)
    oversized_b64 = base64.b64encode(b"x" * 64).decode("ascii")
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        mapper.prepare_request(
            handle=65,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "media",
                "media": [{"modality": "image", "url": f"data:image/png;base64,{oversized_b64}"}],
            },
        )
    assert not b64_called

    # 3b) Malformed IPv6 / out-of-range port / empty-host HTTP(S) URLs rejected cleanly.
    for bad_url in (
        "http://[invalid",
        "https://example.com:99999/img.png",
        "http:///no-host.png",
        "http://example.com/a\x00b.png",
    ):
        with pytest.raises(ValueError):
            mapper.prepare_request(
                handle=66,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                multimodal_input={
                    "mode": "media",
                    "media": [{"modality": "image", "url": bad_url}],
                },
            )
        with pytest.raises(ValueError):
            cache.validate_request(
                pb.request_pb2.Request(
                    handle=67,
                    prompt_tokens=[1],
                    stop=pb.request_pb2.StopParams(end_id=2),
                    mm=pb.request_pb2.MultimodalInput(
                        mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                        media=[
                            pb.request_pb2.MediaItem(
                                modality=pb.common_pb2.MODALITY_IMAGE,
                                url=bad_url,
                            )
                        ],
                    ),
                )
            )

    # 4) P6-part: real TRT-LLM input_processor outputs (multimodal_data + MultimodalInput dataclass).
    @dataclasses.dataclass
    class _FakePartition:
        item_axis: int | None = 0
        item_lengths: list[int] = dataclasses.field(default_factory=lambda: [2])

    @dataclasses.dataclass
    class _FakeItemMeta:
        item_refs: list[tuple[str, int]] = dataclasses.field(default_factory=lambda: [("image", 0)])
        encoder_token_lengths: list[int] = dataclasses.field(default_factory=lambda: [4])
        output_embedding_lengths: list[int] = dataclasses.field(default_factory=lambda: [2])
        input_partitions: dict[str, dict[str, _FakePartition]] = dataclasses.field(
            default_factory=lambda: {"image": {"pixel_values": _FakePartition()}}
        )

    @dataclasses.dataclass
    class _FakeMMInput:
        multimodal_hashes: list[list[int]]
        multimodal_positions: list[int]
        multimodal_lengths: list[int]
        multimodal_uuids: list[str | None] | None = None
        multimodal_item_run_cu_offsets: list[int] | None = None
        multimodal_run_positions: list[int] | None = None
        multimodal_run_lengths: list[int] | None = None

    mm_obj = _FakeMMInput(
        multimodal_hashes=[[1, -2, 3, 4, 5, 6, 7, 8]],
        multimodal_positions=[2],
        multimodal_lengths=[4],
        multimodal_uuids=["img-uuid-0"],
        multimodal_item_run_cu_offsets=[0, 2],
        multimodal_run_positions=[2, 4],
        multimodal_run_lengths=[2, 2],
    )
    px = TensorData(pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    mapper_full = RequestMapper(cache, tokenizer=tok)
    mapped_mm, _ = mapper_full.prepare_request(
        handle=66,
        prompt_token_ids=[1, 10, 11, 12, 13, 14, 15],
        sampling_params=FakeSamplingParams(),
        multimodal_input={
            "multimodal_data": {
                "image": {"pixel_values": px, "grid_thw": [1, 2, 2]},
                "multimodal_encoder_item_metadata": _FakeItemMeta(),
            },
            "multimodal_input": mm_obj,
        },
    )
    assert mapped_mm.request.mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    assert len(mapped_mm.request.mm.items) == 1
    item0 = mapped_mm.request.mm.items[0]
    assert len(item0.hash) == 32
    assert struct.unpack("<8i", item0.hash) == (1, -2, 3, 4, 5, 6, 7, 8)
    assert item0.position == 2 and item0.length == 4
    assert item0.uuid == "img-uuid-0"
    assert list(item0.run_positions) == [2, 4]
    assert list(item0.run_lengths) == [2, 2]
    mi_paths = {mi.path: mi for mi in mapped_mm.request.mm.model_inputs}
    assert "image.pixel_values" in mi_paths
    assert "image.grid_thw" in mi_paths
    assert mapped_mm.request.mm.HasField("item_metadata")
    assert mapped_mm.request.mm.item_metadata.partitions[0].field == "pixel_values"

    # 5) P13-part: kv_retention.transfer_mode integer values (0/1/2) & unknown rejection.
    for raw_mode, expected in [
        (0, pb.request_pb2.KV_TRANSFER_MODE_DRAM),
        (1, pb.request_pb2.KV_TRANSFER_MODE_GDS),
        (2, pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK),
        ("gds", pb.request_pb2.KV_TRANSFER_MODE_GDS),
        ("POSIX_DEBUG_FALLBACK", pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK),
    ]:
        ret_obj = types.SimpleNamespace(decode_retention_priority=50, transfer_mode=raw_mode)
        m_ret, _ = mapper_full.prepare_request(
            handle=67,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            kv_cache_retention_config=ret_obj,
        )
        assert m_ret.request.kv.retention.transfer_mode == expected

    for bad_mode in (3, -1, True, "unknown_mode"):
        ret_bad = types.SimpleNamespace(decode_retention_priority=50, transfer_mode=bad_mode)
        with pytest.raises(ValueError, match="transfer_mode"):
            mapper_full.prepare_request(
                handle=68,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                kv_cache_retention_config=ret_bad,
            )


def test_p15_sampling_params_records_logprobs_mode() -> None:
    try:
        from tensorrt_llm.sampling_params import _RECORDED_REQUEST_FIELDS

        recorded = set(_RECORDED_REQUEST_FIELDS)
    except ImportError:
        import ast

        src_path = Path(__file__).resolve().parents[5] / "tensorrt_llm" / "sampling_params.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        recorded = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_RECORDED_REQUEST_FIELDS":
                        for sub in ast.walk(node.value):
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                                recorded.add(sub.value)
    assert "logprobs_mode" in recorded


def test_subagent_affinity_id_cross_phase_and_capability_validation() -> None:
    """Validate sched.subagent_affinity_id mapping and validation across phases."""
    tok = MockTokenizer()
    caps = make_full_capabilities()
    caps.sched.subagent_affinity = True
    caps.sched.conversation_id = True
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok)

    @dataclasses.dataclass
    class _Sched:
        subagent_affinity_id: str | None = None

    # 1) PHASE_AGGREGATED attaches subagent_affinity_id in mapper and CapabilityCache rejects it.
    with pytest.raises(ValueError, match="PHASE_CONTEXT_ONLY"):
        mapper.prepare_request(
            handle=101,
            prompt_token_ids=[1, 10],
            scheduling_params=_Sched(subagent_affinity_id="parent-1"),
            conversation_params="conv-1",
        )
    # Without validation, verify RequestMapper attaches subagent_affinity_id on PHASE_AGGREGATED.
    agg_mapped, _ = mapper.prepare_request(
        handle=102,
        prompt_token_ids=[1, 10],
        scheduling_params=_Sched(subagent_affinity_id="parent-1"),
        conversation_params="conv-1",
        validate=False,
    )
    assert agg_mapped.request.phase == pb.common_pb2.PHASE_AGGREGATED
    assert agg_mapped.request.sched.subagent_affinity_id == "parent-1"

    # 2) PHASE_CONTEXT_ONLY validates trimmed parent id and required conversation_id.
    ctx_dp = ClientDisaggregatedParams(request_type="context_only", disagg_request_id=10)
    with pytest.raises(ValueError, match="trimmed"):
        mapper.prepare_request(
            handle=103,
            prompt_token_ids=[1, 10],
            disaggregated_params=ctx_dp,
            scheduling_params=_Sched(subagent_affinity_id="  padded "),
            conversation_params="conv-1",
        )
    with pytest.raises(ValueError, match="trimmed"):
        mapper.prepare_request(
            handle=104,
            prompt_token_ids=[1, 10],
            disaggregated_params=ctx_dp,
            scheduling_params=_Sched(subagent_affinity_id="   "),
            conversation_params="conv-1",
        )
    with pytest.raises(ValueError, match="conversation_id"):
        mapper.prepare_request(
            handle=105,
            prompt_token_ids=[1, 10],
            disaggregated_params=ctx_dp,
            scheduling_params=_Sched(subagent_affinity_id="parent-1"),
        )
    with pytest.raises(ValueError, match="conversation_id"):
        mapper.prepare_request(
            handle=106,
            prompt_token_ids=[1, 10],
            disaggregated_params=ctx_dp,
            scheduling_params=_Sched(subagent_affinity_id="parent-1"),
            conversation_params="  padded-conv ",
        )

    ok_mapped, _ = mapper.prepare_request(
        handle=107,
        prompt_token_ids=[1, 10],
        disaggregated_params=ctx_dp,
        scheduling_params=_Sched(subagent_affinity_id="parent-1"),
        conversation_params="conv-1",
    )
    assert ok_mapped.request.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert ok_mapped.request.sched.subagent_affinity_id == "parent-1"
    assert ok_mapped.request.sched.conversation_id == "conv-1"

    # 3) PHASE_GENERATION_ONLY skips attaching subagent_affinity_id even when provided.
    gen_dp = ClientDisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=10,
        first_gen_tokens=[10],
        opaque_state=b"kv",
    )
    gen_mapped, _ = mapper.prepare_request(
        handle=108,
        prompt_token_ids=[1, 10],
        disaggregated_params=gen_dp,
        scheduling_params=_Sched(subagent_affinity_id="parent-1"),
        conversation_params="conv-1",
    )
    assert gen_mapped.request.phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert not gen_mapped.request.sched.HasField("subagent_affinity_id")
    assert gen_mapped.request.sched.conversation_id == "conv-1"

    # 4) Capability gate rejects subagent_affinity_id when engine declares subagent_affinity=False.
    caps_unsupported = make_full_capabilities()
    caps_unsupported.sched.subagent_affinity = False
    caps_unsupported.sched.conversation_id = True
    mapper_unsupported = RequestMapper(CapabilityCache(caps_unsupported), tokenizer=tok)
    with pytest.raises(ValueError, match="sched.subagent_affinity_id is not supported"):
        mapper_unsupported.prepare_request(
            handle=109,
            prompt_token_ids=[1, 10],
            disaggregated_params=ctx_dp,
            scheduling_params=_Sched(subagent_affinity_id="parent-1"),
            conversation_params="conv-1",
        )


def test_implicit_orig_elapsed_s_queue_age_and_forced_perf_semantics() -> None:
    """Validate implicit orig_elapsed_s queue_age skipping and forced_perf consistency."""
    tok = MockTokenizer()
    gen_dp = ClientDisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=42,
        first_gen_tokens=[10],
        opaque_state=b"kv",
        orig_elapsed_s=0.25,
    )

    # 1) PHASE_GENERATION_ONLY with orig_elapsed_s + caps.sched.queue_age=False skips queue_age_us.
    caps_no_qa = make_full_capabilities()
    caps_no_qa.sched.queue_age = False
    mapper_no_qa = RequestMapper(CapabilityCache(caps_no_qa), tokenizer=tok)
    mapped_implicit = asyncio.run(
        mapper_no_qa.map_request(
            handle=201,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            disaggregated_params=gen_dp,
        )
    )
    assert mapped_implicit.request.phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert not mapped_implicit.request.HasField("queue_age_us")

    # Explicit queue_age_us is still attached and rejected when caps.sched.queue_age=False.
    with pytest.raises(ValueError, match="queue_age_us"):
        asyncio.run(
            mapper_no_qa.map_request(
                handle=202,
                prompt_token_ids=[1, 10],
                sampling_params=FakeSamplingParams(),
                disaggregated_params=gen_dp,
                queue_age_us=500,
            )
        )

    # When caps.sched.queue_age=True, implicit orig_elapsed_s still populates queue_age_us.
    caps_with_qa = make_full_capabilities()
    caps_with_qa.sched.queue_age = True
    mapper_with_qa = RequestMapper(CapabilityCache(caps_with_qa), tokenizer=tok)
    mapped_with_qa = asyncio.run(
        mapper_with_qa.map_request(
            handle=203,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
            disaggregated_params=gen_dp,
        )
    )
    assert mapped_with_qa.request.HasField("queue_age_us")
    assert mapped_with_qa.request.queue_age_us == 250_000

    # 2) caps.metrics.perf=False + caps.metrics.forced_perf=True allows explicit
    #    return_perf_metrics=True and stays consistent with want_tb / return_perf_metrics_default.
    caps_forced_perf = make_full_capabilities()
    caps_forced_perf.metrics.perf = False
    caps_forced_perf.metrics.forced_perf = True
    caps_forced_perf.metrics.time_breakdown = True
    cache_forced_perf = CapabilityCache(caps_forced_perf)

    mapper_forced = RequestMapper(cache_forced_perf, tokenizer=tok)
    mapped_explicit_perf = asyncio.run(
        mapper_forced.map_request(
            handle=204,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(return_perf_metrics=True),
        )
    )
    assert mapped_explicit_perf.request.output.metrics.perf is True
    assert mapped_explicit_perf.request.output.metrics.time_breakdown is True

    # Default return_perf_metrics_default=True also treats forced_perf as perf-supported.
    mapper_forced_default = RequestMapper(
        cache_forced_perf, tokenizer=tok, return_perf_metrics_default=True
    )
    mapped_default_perf = asyncio.run(
        mapper_forced_default.map_request(
            handle=205,
            prompt_token_ids=[1, 10],
            sampling_params=FakeSamplingParams(),
        )
    )
    assert mapped_default_perf.request.output.metrics.perf is True
    assert mapped_default_perf.request.output.metrics.time_breakdown is True

    # Direct CapabilityCache validation accepts perf=True under forced_perf=True, and rejects when both False.
    req_perf = pb.request_pb2.Request(
        handle=206,
        prompt_tokens=[1, 10],
        stop=pb.request_pb2.StopParams(end_id=2),
        output=pb.request_pb2.OutputOptions(metrics=pb.request_pb2.MetricsRequest(perf=True)),
    )
    cache_forced_perf.validate_request(req_perf)

    caps_neither = make_full_capabilities()
    caps_neither.metrics.perf = False
    caps_neither.metrics.forced_perf = False
    with pytest.raises(ValueError, match="output.metrics.perf"):
        CapabilityCache(caps_neither).validate_request(req_perf)
